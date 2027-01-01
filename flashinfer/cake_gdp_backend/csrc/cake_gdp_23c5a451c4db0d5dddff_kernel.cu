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




union MmaSmemDesc {
    uint64_t u64;
    uint32_t u32[2];
};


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




__device__ __forceinline__ float approx_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}


__device__ __forceinline__ void mul_f32x2_noftz_inplace(float2* a, float2 b) {
    asm("mul.rn.f32x2 %0, %0, %1;"
        : "+l"(*(unsigned long long*)a) : "l"(*(unsigned long long*)&b));
}

__device__ __forceinline__ float2 sub_f32x2(float2 a, float2 b) {
    float2 r;
    asm("sub.rn.ftz.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(unsigned long long*)&a), "l"(*(unsigned long long*)&b));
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


__device__ __forceinline__ void tma_store_3d(
    const void *tmap, int x, int y, int z, unsigned smem_addr) {
    asm volatile(
        "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group"
        " [%0, {%1, %2, %3}], [%4];"
        :: "l"(tmap), "r"(x), "r"(y), "r"(z), "r"(smem_addr) : "memory");
}


__device__ __forceinline__ void cp_async_bulk_gmem2smem(
    unsigned smem_addr, const void* gmem_ptr, unsigned bytes, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
        " [%0], [%1], %2, [%3];"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(bytes), "r"(mbar_addr)
        : "memory");
}


__device__ __forceinline__ void tcgen05_commit(int mbar_addr) {
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one"
        ".shared::cluster.b64 [%0];"
        :: "r"(mbar_addr) : "memory");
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


__device__ __forceinline__ uint32_t make_warp_uniform(uint32_t val) {
    uint32_t result;
    asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1f, 0xFFFFFFFF;"
        : "=r"(result) : "r"(val));
    return result;
}

extern "C" {

__global__ __launch_bounds__(384, LAUNCH_MIN_BLOCKS) void
kernel_cake_gdp_23c5a451c4db0d5dddff(const __grid_constant__ CUtensorMap Q, const __grid_constant__ CUtensorMap K, const __grid_constant__ CUtensorMap V, __nv_bfloat16* __restrict__ O, const __grid_constant__ CUtensorMap Omap, uint8_t* __restrict__ tmap_ws, float* __restrict__ gate, float* __restrict__ beta, int* __restrict__ cu_seqlens, int* __restrict__ items, float* __restrict__ initial_state, float* __restrict__ output_state, long long state_stride_slot, float scale, int num_items, int total_tokens, int num_heads, int num_householder, int flags, uint8_t* __restrict__ split_ws, int num_seqs, uint8_t* __restrict__ tws, uint8_t* __restrict__ cws, int tcap)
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
    #define kq_full_addr (mbar_base + 0)
    #define kq_empty_addr (mbar_base + 32)
    #define v_full_addr (mbar_base + 64)
    #define v_empty_addr (mbar_base + 80)
    #define gate_full_addr (mbar_base + 96)
    #define gate_empty_cg0_addr (mbar_base + 128)
    #define gate_empty_cg1_addr (mbar_base + 160)
    #define acc_ready_addr (mbar_base + 192)
    #define acc_done_addr (mbar_base + 208)
    #define tinv_ready_addr (mbar_base + 224)
    #define tinv_empty_addr (mbar_base + 248)
    #define a_ready_addr (mbar_base + 272)
    #define a_empty_addr (mbar_base + 296)
    #define tinv_ready_w_addr (mbar_base + 320)
    #define tinv_empty_w_addr (mbar_base + 344)
    #define a_ready_w_addr (mbar_base + 368)
    #define a_empty_w_addr (mbar_base + 392)
    #define merge_full_addr (mbar_base + 416)
    #define img_ready_addr (mbar_base + 432)
    #define ks_full_addr (mbar_base + 440)
    #define y_ready_addr (mbar_base + 448)
    #define u_full_addr (mbar_base + 456)
    #define uimg_ready_addr (mbar_base + 464)
    #define du_ready_addr (mbar_base + 472)
    #define state_full_addr (mbar_base + 480)
    #define qs_full_addr (mbar_base + 488)
    #define qs_scaled_addr (mbar_base + 496)
    #define o_full_addr (mbar_base + 504)
    #define o_empty_addr (mbar_base + 512)
    #define o_stage_ready_addr (mbar_base + 520)
    #define o_stage_empty_addr (mbar_base + 528)
    #define zimg_lo_ready_addr (mbar_base + 536)
    #define zimg_hi_ready_addr (mbar_base + 544)
    #define zks_lo_full_addr (mbar_base + 552)
    #define zks_hi_full_addr (mbar_base + 560)
    #define zy_lo_ready_addr (mbar_base + 568)
    #define zy_hi_ready_addr (mbar_base + 576)
    #define zu_lo_full_addr (mbar_base + 584)
    #define zu_hi_full_addr (mbar_base + 592)
    #define zuimg_lo_ready_addr (mbar_base + 600)
    #define zuimg_hi_ready_addr (mbar_base + 608)
    #define zdu_lo_ready_addr (mbar_base + 616)
    #define zdu_hi_ready_addr (mbar_base + 624)
    #define zstate_lo_full_addr (mbar_base + 632)
    #define zstate_hi_full_addr (mbar_base + 640)
    #define zqs_lo_full_addr (mbar_base + 648)
    #define zqs_hi_full_addr (mbar_base + 656)
    #define zqs_lo_scaled_addr (mbar_base + 664)
    #define zqs_hi_scaled_addr (mbar_base + 672)
    #define zo_full_addr (mbar_base + 680)
    #define zo_empty_addr (mbar_base + 688)
    #define zc_stage_ready_addr (mbar_base + 696)
    #define zc_stage_empty_addr (mbar_base + 704)
    #define zt_ifull_addr (mbar_base + 712)
    #define zt_afull_addr (mbar_base + 728)
    #define zc_cfull_addr (mbar_base + 736)
    #define zc_xfull_addr (mbar_base + 760)
    #define zc_xfree_addr (mbar_base + 768)
    #define zc_afull_addr (mbar_base + 776)
    #define zc_aempty_addr (mbar_base + 792)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    __nv_bfloat16* smem_kq = reinterpret_cast<__nv_bfloat16*>(smem_raw + 1024);
    const int smem_kq_addr = smem + 1024;
    __nv_bfloat16* smem_kq_mn = reinterpret_cast<__nv_bfloat16*>(smem_raw + 1024);
    const int smem_kq_mn_addr = smem + 1024;
    __nv_bfloat16* smem_k = reinterpret_cast<__nv_bfloat16*>(smem_raw + 1024);
    const int smem_k_addr = smem + 1024;
    __nv_bfloat16* smem_k_mn = reinterpret_cast<__nv_bfloat16*>(smem_raw + 1024);
    const int smem_k_mn_addr = smem + 1024;
    __nv_bfloat16* smem_q = reinterpret_cast<__nv_bfloat16*>(smem_raw + 17408);
    const int smem_q_addr = smem + 17408;
    __nv_bfloat16* smem_kq_h = reinterpret_cast<__nv_bfloat16*>(smem_raw + 1024);
    const int smem_kq_h_addr = smem + 1024;
    __nv_bfloat16* smem_kq_mn_h = reinterpret_cast<__nv_bfloat16*>(smem_raw + 1024);
    const int smem_kq_mn_h_addr = smem + 1024;
    __nv_bfloat16* smem_v = reinterpret_cast<__nv_bfloat16*>(smem_raw + 132096);
    const int smem_v_addr = smem + 132096;
    __nv_bfloat16* smem_tinv = reinterpret_cast<__nv_bfloat16*>(smem_raw + 148480);
    const int smem_tinv_addr = smem + 148480;
    __nv_bfloat16* smem_tinv_mn = reinterpret_cast<__nv_bfloat16*>(smem_raw + 148480);
    const int smem_tinv_mn_addr = smem + 148480;
    __nv_bfloat16* smem_a = reinterpret_cast<__nv_bfloat16*>(smem_raw + 173056);
    const int smem_a_addr = smem + 173056;
    __nv_bfloat16* smem_o = reinterpret_cast<__nv_bfloat16*>(smem_raw + 197632);
    const int smem_o_addr = smem + 197632;
    __nv_bfloat16* smem_c = reinterpret_cast<__nv_bfloat16*>(smem_raw + 216064);
    const int smem_c_addr = smem + 216064;
    __nv_bfloat16* smem_zt_ih = reinterpret_cast<__nv_bfloat16*>(smem_raw + 2048);
    const int smem_zt_ih_addr = smem + 2048;
    __nv_bfloat16* smem_zt_il = reinterpret_cast<__nv_bfloat16*>(smem_raw + 34816);
    const int smem_zt_il_addr = smem + 34816;
    __nv_bfloat16* smem_zt_xh = reinterpret_cast<__nv_bfloat16*>(smem_raw + 133120);
    const int smem_zt_xh_addr = smem + 133120;
    __nv_bfloat16* smem_zt_xl = reinterpret_cast<__nv_bfloat16*>(smem_raw + 141312);
    const int smem_zt_xl_addr = smem + 141312;
    __nv_bfloat16* smem_zc_c = reinterpret_cast<__nv_bfloat16*>(smem_raw + 2048);
    const int smem_zc_c_addr = smem + 2048;
    __nv_bfloat16* smem_zc_xh = reinterpret_cast<__nv_bfloat16*>(smem_raw + 149504);
    const int smem_zc_xh_addr = smem + 149504;
    __nv_bfloat16* smem_zc_xl = reinterpret_cast<__nv_bfloat16*>(smem_raw + 165888);
    const int smem_zc_xl_addr = smem + 165888;
    __nv_bfloat16* smem_x = reinterpret_cast<__nv_bfloat16*>(smem_raw + 218112);
    const int smem_x_addr = smem + 218112;
    __nv_bfloat16* smem_x_mn = reinterpret_cast<__nv_bfloat16*>(smem_raw + 218112);
    const int smem_x_mn_addr = smem + 218112;
    float* smem_cs = reinterpret_cast<float*>(smem_raw + 205824);
    const int smem_cs_addr = smem + 205824;
    float* smem_blk = reinterpret_cast<float*>(smem_raw + 206848);
    const int smem_blk_addr = smem + 206848;
    float* smem_beta = reinterpret_cast<float*>(smem_raw + 207872);
    const int smem_beta_addr = smem + 207872;
    float* smem_ct = reinterpret_cast<float*>(smem_raw + 208896);
    const int smem_ct_addr = smem + 208896;
    unsigned int* smem_dump = reinterpret_cast<unsigned int*>(smem_raw + 216064);
    const int smem_dump_addr = smem + 216064;
    int* smem_scan = reinterpret_cast<int*>(smem_raw + 209920);
    const int smem_scan_addr = smem + 209920;
    int* smem_zx = reinterpret_cast<int*>(smem_raw + 209936);
    const int smem_zx_addr = smem + 209936;
    float* smem_ecs = reinterpret_cast<float*>(smem_raw + 209952);
    const int smem_ecs_addr = smem + 209952;
    float* smem_edec = reinterpret_cast<float*>(smem_raw + 210976);
    const int smem_edec_addr = smem + 210976;
    float* smem_ect = reinterpret_cast<float*>(smem_raw + 212000);
    const int smem_ect_addr = smem + 212000;
    float* smem_eics = reinterpret_cast<float*>(smem_raw + 213024);
    const int smem_eics_addr = smem + 213024;
    float* smem_eib = reinterpret_cast<float*>(smem_raw + 214048);
    const int smem_eib_addr = smem + 214048;

    // Kernel setup ops
    int num_hh = 3;
    if (reinterpret_cast<unsigned int*>(tmap_ws)[(long long)num_bids * 32ll] == 0) {
        return;
    }
    if (tid == 0) {
        smem_scan[0] = 0;
    }

    // Mbarrier init (101 barriers at smem_raw[0..808))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // --- pipeline 'kq_pipe' ---
            // kq_full: 4 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            mbarrier_init(smem + 8, 1);
            mbarrier_init(smem + 16, 1);
            mbarrier_init(smem + 24, 1);
            // kq_empty: 4 barriers, init_count=1
            mbarrier_init(smem + 32, 1);
            mbarrier_init(smem + 40, 1);
            mbarrier_init(smem + 48, 1);
            mbarrier_init(smem + 56, 1);
            // --- pipeline 'v_pipe' ---
            // v_full: 2 barriers, init_count=1
            mbarrier_init(smem + 64, 1);
            mbarrier_init(smem + 72, 1);
            // v_empty: 2 barriers, init_count=128
            mbarrier_init(smem + 80, 128);
            mbarrier_init(smem + 88, 128);
            // --- pipeline 'gate_pipe' ---
            // gate_full: 4 barriers, init_count=32
            mbarrier_init(smem + 96, 32);
            mbarrier_init(smem + 104, 32);
            mbarrier_init(smem + 112, 32);
            mbarrier_init(smem + 120, 32);
            // gate_empty_cg0: 4 barriers, init_count=128
            mbarrier_init(smem + 128, 128);
            mbarrier_init(smem + 136, 128);
            mbarrier_init(smem + 144, 128);
            mbarrier_init(smem + 152, 128);
            // gate_empty_cg1: 4 barriers, init_count=128
            mbarrier_init(smem + 160, 128);
            mbarrier_init(smem + 168, 128);
            mbarrier_init(smem + 176, 128);
            mbarrier_init(smem + 184, 128);
            // --- pipeline 'acc_pipe' ---
            // acc_ready: 2 barriers, init_count=1
            mbarrier_init(smem + 192, 1);
            mbarrier_init(smem + 200, 1);
            // acc_done: 2 barriers, init_count=64
            mbarrier_init(smem + 208, 64);
            mbarrier_init(smem + 216, 64);
            // --- pipeline 'tinv_pipe' ---
            // tinv_ready: 3 barriers, init_count=128
            mbarrier_init(smem + 224, 128);
            mbarrier_init(smem + 232, 128);
            mbarrier_init(smem + 240, 128);
            // tinv_empty: 3 barriers, init_count=1
            mbarrier_init(smem + 248, 1);
            mbarrier_init(smem + 256, 1);
            mbarrier_init(smem + 264, 1);
            // --- pipeline 'a_pipe' ---
            // a_ready: 3 barriers, init_count=64
            mbarrier_init(smem + 272, 64);
            mbarrier_init(smem + 280, 64);
            mbarrier_init(smem + 288, 64);
            // a_empty: 3 barriers, init_count=1
            mbarrier_init(smem + 296, 1);
            mbarrier_init(smem + 304, 1);
            mbarrier_init(smem + 312, 1);
            // --- pipeline 'tinv_pipe_w' ---
            // tinv_ready_w: 3 barriers, init_count=1
            mbarrier_init(smem + 320, 1);
            mbarrier_init(smem + 328, 1);
            mbarrier_init(smem + 336, 1);
            // tinv_empty_w: 3 barriers, init_count=1
            mbarrier_init(smem + 344, 1);
            mbarrier_init(smem + 352, 1);
            mbarrier_init(smem + 360, 1);
            // --- pipeline 'a_pipe_w' ---
            // a_ready_w: 3 barriers, init_count=1
            mbarrier_init(smem + 368, 1);
            mbarrier_init(smem + 376, 1);
            mbarrier_init(smem + 384, 1);
            // a_empty_w: 3 barriers, init_count=1
            mbarrier_init(smem + 392, 1);
            mbarrier_init(smem + 400, 1);
            mbarrier_init(smem + 408, 1);
            // merge_full: 2 barriers, init_count=1
            mbarrier_init(smem + 416, 1);
            mbarrier_init(smem + 424, 1);
            // img_ready: 1 barriers, init_count=128
            mbarrier_init(smem + 432, 128);
            // ks_full: 1 barriers, init_count=1
            mbarrier_init(smem + 440, 1);
            // y_ready: 1 barriers, init_count=128
            mbarrier_init(smem + 448, 128);
            // u_full: 1 barriers, init_count=1
            mbarrier_init(smem + 456, 1);
            // uimg_ready: 1 barriers, init_count=128
            mbarrier_init(smem + 464, 128);
            // du_ready: 1 barriers, init_count=128
            mbarrier_init(smem + 472, 128);
            // state_full: 1 barriers, init_count=1
            mbarrier_init(smem + 480, 1);
            // qs_full: 1 barriers, init_count=1
            mbarrier_init(smem + 488, 1);
            // qs_scaled: 1 barriers, init_count=128
            mbarrier_init(smem + 496, 128);
            // o_full: 1 barriers, init_count=1
            mbarrier_init(smem + 504, 1);
            // o_empty: 1 barriers, init_count=128
            mbarrier_init(smem + 512, 128);
            // o_stage_ready: 1 barriers, init_count=128
            mbarrier_init(smem + 520, 128);
            // o_stage_empty: 1 barriers, init_count=32
            mbarrier_init(smem + 528, 32);
            // zimg_lo_ready: 1 barriers, init_count=128
            mbarrier_init(smem + 536, 128);
            // zimg_hi_ready: 1 barriers, init_count=128
            mbarrier_init(smem + 544, 128);
            // zks_lo_full: 1 barriers, init_count=1
            mbarrier_init(smem + 552, 1);
            // zks_hi_full: 1 barriers, init_count=1
            mbarrier_init(smem + 560, 1);
            // zy_lo_ready: 1 barriers, init_count=128
            mbarrier_init(smem + 568, 128);
            // zy_hi_ready: 1 barriers, init_count=128
            mbarrier_init(smem + 576, 128);
            // zu_lo_full: 1 barriers, init_count=1
            mbarrier_init(smem + 584, 1);
            // zu_hi_full: 1 barriers, init_count=1
            mbarrier_init(smem + 592, 1);
            // zuimg_lo_ready: 1 barriers, init_count=128
            mbarrier_init(smem + 600, 128);
            // zuimg_hi_ready: 1 barriers, init_count=128
            mbarrier_init(smem + 608, 128);
            // zdu_lo_ready: 1 barriers, init_count=128
            mbarrier_init(smem + 616, 128);
            // zdu_hi_ready: 1 barriers, init_count=128
            mbarrier_init(smem + 624, 128);
            // zstate_lo_full: 1 barriers, init_count=1
            mbarrier_init(smem + 632, 1);
            // zstate_hi_full: 1 barriers, init_count=1
            mbarrier_init(smem + 640, 1);
            // zqs_lo_full: 1 barriers, init_count=1
            mbarrier_init(smem + 648, 1);
            // zqs_hi_full: 1 barriers, init_count=1
            mbarrier_init(smem + 656, 1);
            // zqs_lo_scaled: 1 barriers, init_count=128
            mbarrier_init(smem + 664, 128);
            // zqs_hi_scaled: 1 barriers, init_count=128
            mbarrier_init(smem + 672, 128);
            // zo_full: 1 barriers, init_count=1
            mbarrier_init(smem + 680, 1);
            // zo_empty: 1 barriers, init_count=256
            mbarrier_init(smem + 688, 256);
            // zc_stage_ready: 1 barriers, init_count=256
            mbarrier_init(smem + 696, 256);
            // zc_stage_empty: 1 barriers, init_count=32
            mbarrier_init(smem + 704, 32);
            // --- pipeline 'zt_i_pipe' ---
            // zt_ifull: 2 barriers, init_count=1
            mbarrier_init(smem + 712, 1);
            mbarrier_init(smem + 720, 1);
            // zt_afull: 1 barriers, init_count=1
            mbarrier_init(smem + 728, 1);
            // --- pipeline 'zc_c_pipe' ---
            // zc_cfull: 3 barriers, init_count=1
            mbarrier_init(smem + 736, 1);
            mbarrier_init(smem + 744, 1);
            mbarrier_init(smem + 752, 1);
            // --- pipeline 'zc_x_pipe' ---
            // zc_xfull: 1 barriers, init_count=1
            mbarrier_init(smem + 760, 1);
            // zc_xfree: 1 barriers, init_count=1
            mbarrier_init(smem + 768, 1);
            // --- pipeline 'zc_a_pipe' ---
            // zc_afull: 2 barriers, init_count=1
            mbarrier_init(smem + 776, 1);
            mbarrier_init(smem + 784, 1);
            // zc_aempty: 2 barriers, init_count=128
            mbarrier_init(smem + 792, 128);
            mbarrier_init(smem + 800, 128);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();

    // TMEM alloc (512 columns, 512 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 808);
    if (warp == 10) {
        int _tmem_hold = smem + 808;
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(512) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const unsigned int taddr = tmem_addr_storage[0];
    const unsigned int tmem_state = taddr;
    const unsigned int tmem_o = taddr + 128;
    const unsigned int tmem_img = taddr + 192;
    const unsigned int tmem_acc = taddr + 256;
    const unsigned int tmem_ks = taddr + 384;
    const unsigned int tmem_y = taddr + 448;
    const unsigned int tmem_du = taddr + 480;
    const unsigned int tmem_y_w = taddr + 192;
    const unsigned int tmem_zc_hi = taddr + 256;
    const unsigned int tmem_zimg_hi = taddr + 320;
    const unsigned int tmem_zks_hi = taddr + 448;
    const unsigned int tmem_zs_hi = taddr + 256;
    const unsigned int tmem_zdu_hi = taddr + 448;
    const unsigned int tmem_zt = taddr;
    const unsigned int tmem_zc = taddr + 128;

    // Kernel post-init ops
    if (warp >= 8 && warp <= 11) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    }

    // ---- Role: cg0 ----
    if (warp <= 3) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
        { // cg0_main
            int warp_id_in_role = warp - 0;
            int warp0 = warp_id_in_role;
            int half0 = warp0 / 2;
            int sub0 = warp0 & 1;
            int tid64_0 = sub0 * 32 + lane;
            unsigned int g_cur0 = 0;
            unsigned int tinv_cur0 = 0;
            unsigned int a_cur0 = 0;
            unsigned int acc_cur0 = 0;
            asm volatile("barrier.sync 3, 384;" ::: "memory");
            int zk0 = ((((smem_scan[0] == 0) ? (unsigned int)bid : (unsigned int)num_items) < (unsigned int)num_items) ? smem_zx[0] : 0);
            unsigned int _phase_acc_ready = 0;
            unsigned int _phase_gate_full = 0;
            unsigned int _phase_tinv_empty = 1;
            unsigned int _phase_a_empty = 1;
            #pragma unroll 1
            for (unsigned int it0 = ((smem_scan[0] == 0) ? (unsigned int)bid : (unsigned int)num_items); it0 < num_items; it0 += num_bids) {
                int w0 = 0;
                int xh = 0;
                int seq = items[(int)it0 * 4];
                int head = items[(int)it0 * 4 + 1];
                head = head & 65535;
                int cut = items[(int)it0 * 4 + 2];
                int span = items[(int)it0 * 4 + 3];
                int rs = cu_seqlens[seq];
                int re = cu_seqlens[seq + 1];
                int start = ((rs < 0) ? 0 : ((rs > total_tokens) ? total_tokens : rs));
                int end = ((re < start) ? start : ((re > total_tokens) ? total_tokens : re));
                int tok0 = start + cut * 64;
                int tokend = start + (cut + span) * 64;
                tokend = ((end < tokend) ? end : tokend);
                int start_tok = tok0;
                int cstart = 0;
                int abs0 = cut * num_hh;
                int nch = span * num_hh;
                int nch_v = ((tokend - tok0) * num_hh + 63) / 64;
                nch_v = ((tokend <= tok0) ? 0 : nch_v);
                nch = ((nch_v < nch) ? nch_v : nch);
                int wstart = 0;
                int owns_end = ((tokend >= end) ? 1 : 0);
                int npairs0 = (nch + 1) / 2;
                int blk0c = cstart / num_hh;
                int cb0c = cstart - blk0c * num_hh;
                #pragma unroll 1
                for (int p0 = 0; p0 < npairs0; p0++) {
                    int i00 = p0 * 2;
                    int has_m1_0 = ((i00 + 1 < nch) ? 1 : 0);
                    int blk00 = blk0c;
                    int cb00 = cb0c;
                    int blk01 = ((cb0c == num_hh - 1) ? blk0c + 1 : blk0c);
                    int cb01 = ((cb0c == num_hh - 1) ? 0 : cb0c + 1);
                    int vt00 = tokend - (start_tok + blk00 * 64);
                    vt00 = ((vt00 > 64) ? 64 : ((vt00 < 0) ? 0 : vt00));
                    int vt01 = tokend - (start_tok + blk01 * 64);
                    vt01 = ((vt01 > 64) ? 64 : ((vt01 < 0) ? 0 : vt01));
                    unsigned int acc_cur01 = ((acc_cur0 + 1 < 2) ? acc_cur0 + 1 : (unsigned int)0);
                    unsigned int g_cur01 = ((g_cur0 + 1 < 4) ? g_cur0 + 1 : (unsigned int)0);
                    unsigned int tinv_cur01 = ((tinv_cur0 + 1 < 3) ? tinv_cur0 + 1 : (unsigned int)0);
                    unsigned int a_cur01 = ((a_cur0 + 1 < 3) ? a_cur0 + 1 : (unsigned int)0);
                    mbarrier_wait(acc_ready_addr + (acc_cur0) * 8, _phase_acc_ready);
                    if (has_m1_0 != 0) {
                        mbarrier_wait(acc_ready_addr + (((acc_cur0 + 1 < 2) ? acc_cur0 + 1 : (unsigned int)0)) * 8, ((acc_cur0 + 1 < 2) ? _phase_acc_ready : _phase_acc_ready ^ 1));
                    }
                    mbarrier_wait(gate_full_addr + (g_cur0) * 8, _phase_gate_full);
                    if (has_m1_0 != 0) {
                        mbarrier_wait(gate_full_addr + (((g_cur0 + 1 < 4) ? g_cur0 + 1 : (unsigned int)0)) * 8, ((g_cur0 + 1 < 4) ? _phase_gate_full : _phase_gate_full ^ 1));
                    }
                    int gbase00 = g_cur0 * 64;
                    int gbase01 = g_cur01 * 64;
                    mbarrier_wait(tinv_empty_addr + (tinv_cur0) * 8, _phase_tinv_empty);
                    if (has_m1_0 != 0) {
                        mbarrier_wait(tinv_empty_addr + (((tinv_cur0 + 1 < 3) ? tinv_cur0 + 1 : (unsigned int)0)) * 8, ((tinv_cur0 + 1 < 3) ? _phase_tinv_empty : _phase_tinv_empty ^ 1));
                    }
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    unsigned int tinv_st00 = smem_tinv_addr + tinv_cur0 * 8192;
                    unsigned int tinv_st01 = smem_tinv_addr + tinv_cur01 * 8192;
                    int own_present0 = ((half0 == 0 || has_m1_0 != 0) ? 1 : 0);
                    unsigned int inv_base0 = ((own_present0 != 0) ? ((half0 == 0) ? tinv_st00 : tinv_st01) : smem_x_addr);
                    int kk_gb0 = ((half0 == 0) ? gbase00 : ((has_m1_0 != 0) ? gbase01 : gbase00));
                    unsigned int kk_cols0 = 256 + 64 * ((half0 == 0) ? acc_cur0 : acc_cur01);
                    int sepk_ok0 = ((smem_ct[kk_gb0 + 63] >= -100.0f) ? 1 : 0);
                    if (sepk_ok0 != 0) {
                        #pragma unroll
                        for (int khs0 = 0; khs0 < 2; khs0++) {
                            int q7_lane_quad = lane & 3;
                            int q7_stsm_row = sub0 * 32 + khs0 * 16 + (lane & 7) + (lane & 8);
                            int q7_stsm_col = (lane & 16) / 2;
                            alignas(8) float kq7[32];
                            asm volatile(
                                "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&kq7[0])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[1])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[2])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[3])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[4])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[5])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[6])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[7])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[8])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[9])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[10])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[11])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[12])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[13])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[14])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[15])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[16])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[17])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[18])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[19])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[20])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[21])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[22])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[23])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[24])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[25])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[26])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[27])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[28])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[29])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[30])), "=r"(*reinterpret_cast<uint32_t*>(&kq7[31]))
                                : "r"(taddr + kk_cols0 + (unsigned int)(warp0 * 32 + khs0 * 16 << 16)));
                            int q7_i0 = sub0 * 32 + khs0 * 16 + lane / 4;
                            int q7_i1 = q7_i0 + 8;
                            float q7_r0 = smem_ecs[kk_gb0 + q7_i0];
                            float q7_r1 = smem_ecs[kk_gb0 + q7_i1];
                            int q7_d0 = q7_i0 - q7_lane_quad * 2;
                            int q7_d1 = q7_i1 - q7_lane_quad * 2;
                            alignas(8) unsigned int q7_cw[16];
                            #pragma unroll
                            for (int q7_k = 0; q7_k < 8; q7_k++) {
                                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&q7_cw[q7_k * 2])), "=r"(*reinterpret_cast<uint32_t*>(&q7_cw[(q7_k * 2) + 1]))
                                    : "r"(smem_eics_addr + (unsigned int)((kk_gb0 + q7_k * 8 + q7_lane_quad * 2) * 4)));
                            }
                            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                            alignas(8) float lq7[32];
                            #pragma unroll
                            for (int q7_q = 0; q7_q < 16; q7_q++) {
                                float q7_r = (((q7_q & 1) != 0) ? q7_r1 : q7_r0);
                                int q7_d = (((q7_q & 1) != 0) ? q7_d1 : q7_d0);
                                float2 _f32x2_mul_a_0 = make_float2(kq7[q7_q * 2], kq7[q7_q * 2 + 1]);
                                float2 _f32x2_mul_b_1 = make_float2(__uint_as_float(q7_cw[q7_q / 2 * 2]), __uint_as_float(q7_cw[q7_q / 2 * 2 + 1]));
                                float2 q7_m;
                                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&q7_m) : "l"(*(const unsigned long long*)&_f32x2_mul_a_0), "l"(*(const unsigned long long*)&_f32x2_mul_b_1));
                                float2 _f32x2_mul_b_2 = make_float2(q7_r, q7_r);
                                float2 q7_l;
                                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&q7_l) : "l"(*(const unsigned long long*)&q7_m), "l"(*(const unsigned long long*)&_f32x2_mul_b_2));
                                lq7[q7_q * 2] = ((q7_q / 2 * 8 < q7_d) ? q7_l.x : 0.0f);
                                lq7[q7_q * 2 + 1] = ((q7_q / 2 * 8 + 1 < q7_d) ? q7_l.y : 0.0f);
                            }
                            #pragma unroll
                            for (int q7_w = 0; q7_w < 4; q7_w++) {
                                alignas(8) unsigned int lq7b[4];
                                #pragma unroll
                                for (int _lp = 0; _lp < 4; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2((lq7 + q7_w * 8)[_lp*2 + 0], (lq7 + q7_w * 8)[_lp*2+1 + 0]));
                                    lq7b[_lp] = *(uint32_t*)&_bf2;
                                }
                                unsigned int q7_addr = inv_base0 + (unsigned int)(q7_stsm_row * 128 + (((q7_w * 16 + q7_stsm_col) * 2 >> 4 ^ q7_stsm_row & 7) << 4) + ((q7_w * 16 + q7_stsm_col) * 2 & 15));
                                uint32_t _stmatrix_addr_3 = static_cast<uint32_t>((unsigned long long)q7_addr);
                                asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                                    :: "r"(_stmatrix_addr_3), "r"(*reinterpret_cast<const uint32_t*>(&lq7b[0])), "r"(*reinterpret_cast<const uint32_t*>(&lq7b[1])), "r"(*reinterpret_cast<const uint32_t*>(&lq7b[2])), "r"(*reinterpret_cast<const uint32_t*>(&lq7b[3]))
                                    : "memory");
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int khf0 = 0; khf0 < 2; khf0++) {
                            int kkb_lane_quad = lane & 3;
                            int kkb_lane_row = lane / 4;
                            int kkb_stsm_row = sub0 * 32 + khf0 * 16 + (lane & 7) + (lane & 8);
                            int kkb_stsm_col = (lane & 16) / 2;
                            alignas(8) float kk[32];
                            asm volatile(
                                "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&kk[0])), "=r"(*reinterpret_cast<uint32_t*>(&kk[1])), "=r"(*reinterpret_cast<uint32_t*>(&kk[2])), "=r"(*reinterpret_cast<uint32_t*>(&kk[3])), "=r"(*reinterpret_cast<uint32_t*>(&kk[4])), "=r"(*reinterpret_cast<uint32_t*>(&kk[5])), "=r"(*reinterpret_cast<uint32_t*>(&kk[6])), "=r"(*reinterpret_cast<uint32_t*>(&kk[7])), "=r"(*reinterpret_cast<uint32_t*>(&kk[8])), "=r"(*reinterpret_cast<uint32_t*>(&kk[9])), "=r"(*reinterpret_cast<uint32_t*>(&kk[10])), "=r"(*reinterpret_cast<uint32_t*>(&kk[11])), "=r"(*reinterpret_cast<uint32_t*>(&kk[12])), "=r"(*reinterpret_cast<uint32_t*>(&kk[13])), "=r"(*reinterpret_cast<uint32_t*>(&kk[14])), "=r"(*reinterpret_cast<uint32_t*>(&kk[15])), "=r"(*reinterpret_cast<uint32_t*>(&kk[16])), "=r"(*reinterpret_cast<uint32_t*>(&kk[17])), "=r"(*reinterpret_cast<uint32_t*>(&kk[18])), "=r"(*reinterpret_cast<uint32_t*>(&kk[19])), "=r"(*reinterpret_cast<uint32_t*>(&kk[20])), "=r"(*reinterpret_cast<uint32_t*>(&kk[21])), "=r"(*reinterpret_cast<uint32_t*>(&kk[22])), "=r"(*reinterpret_cast<uint32_t*>(&kk[23])), "=r"(*reinterpret_cast<uint32_t*>(&kk[24])), "=r"(*reinterpret_cast<uint32_t*>(&kk[25])), "=r"(*reinterpret_cast<uint32_t*>(&kk[26])), "=r"(*reinterpret_cast<uint32_t*>(&kk[27])), "=r"(*reinterpret_cast<uint32_t*>(&kk[28])), "=r"(*reinterpret_cast<uint32_t*>(&kk[29])), "=r"(*reinterpret_cast<uint32_t*>(&kk[30])), "=r"(*reinterpret_cast<uint32_t*>(&kk[31]))
                                : "r"(taddr + kk_cols0 + (unsigned int)(warp0 * 32 + khf0 * 16 << 16)));
                            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                            int kkb_i0 = sub0 * 32 + khf0 * 16 + kkb_lane_row;
                            int kkb_i1 = kkb_i0 + 8;
                            float kkb_cs_i0 = smem_cs[kk_gb0 + kkb_i0];
                            float kkb_cs_i1 = smem_cs[kk_gb0 + kkb_i1];
                            float kkb_b_i0 = smem_beta[kk_gb0 + kkb_i0];
                            float kkb_b_i1 = smem_beta[kk_gb0 + kkb_i1];
                            alignas(8) float lt[32];
                            #pragma unroll
                            for (int jk = 0; jk < 32; jk++) {
                                int kkb_jc = jk / 4 * 8 + kkb_lane_quad * 2 + (jk & 1);
                                int kkb_hi = (jk & 3) / 2;
                                int kkb_ir = ((kkb_hi != 0) ? kkb_i1 : kkb_i0);
                                float kkb_cs = ((kkb_hi != 0) ? kkb_cs_i1 : kkb_cs_i0);
                                float kkb_b = ((kkb_hi != 0) ? kkb_b_i1 : kkb_b_i0);
                                float kkb_cs_j = smem_cs[kk_gb0 + kkb_jc];
                                kkb_b = smem_beta[kk_gb0 + kkb_jc];
                                float _exp2_4 = approx_exp2(kkb_cs - kkb_cs_j);
                                lt[jk] = ((kkb_jc < kkb_ir) ? kk[jk] * _exp2_4 * kkb_b : 0.0f);
                            }
                            #pragma unroll
                            for (int rk = 0; rk < 4; rk++) {
                                alignas(8) unsigned int ltb[4];
                                #pragma unroll
                                for (int _lp = 0; _lp < 4; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2((lt + rk * 8)[_lp*2 + 0], (lt + rk * 8)[_lp*2+1 + 0]));
                                    ltb[_lp] = *(uint32_t*)&_bf2;
                                }
                                unsigned int kkb_addr = inv_base0 + (unsigned int)(kkb_stsm_row * 128 + (((rk * 16 + kkb_stsm_col) * 2 >> 4 ^ kkb_stsm_row & 7) << 4) + ((rk * 16 + kkb_stsm_col) * 2 & 15));
                                uint32_t _stmatrix_addr_5 = static_cast<uint32_t>((unsigned long long)kkb_addr);
                                asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                                    :: "r"(_stmatrix_addr_5), "r"(*reinterpret_cast<const uint32_t*>(&ltb[0])), "r"(*reinterpret_cast<const uint32_t*>(&ltb[1])), "r"(*reinterpret_cast<const uint32_t*>(&ltb[2])), "r"(*reinterpret_cast<const uint32_t*>(&ltb[3]))
                                    : "memory");
                            }
                        }
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    asm volatile("barrier.sync 2, 128;" ::: "memory");
                    int gj_blk = tid64_0 / 8;
                    int gj_lane_in = lane & 7;
                    int gj_col0 = gj_blk * 8;
                    int gj_row = tid64_0;
                    alignas(8) unsigned int gj_words[4];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&gj_words[0])), "=r"(*reinterpret_cast<uint32_t*>(&gj_words[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&gj_words[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&gj_words[(0) + 3]))
                        : "r"(inv_base0 + (unsigned int)(gj_row * 128 + ((gj_col0 * 2 >> 4 ^ gj_row & 7) << 4) + (gj_col0 * 2 & 15))));
                    alignas(8) float gj_v[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&gj_v[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(gj_words[_pair]) << 16);
                        (&gj_v[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(gj_words[_pair]) & 0xffff0000u);
                    }
                    #pragma unroll
                    for (int gj_c = 0; gj_c < 8; gj_c++) {
                        gj_v[gj_c] = ((gj_lane_in == gj_c) ? 1.0f : ((gj_lane_in < gj_c) ? 0.0f : gj_v[gj_c]));
                    }
                    int gj_sub = lane - gj_lane_in;
                    float gj_scale_0 = -gj_v[0];
                    if (gj_lane_in > 0) {
                        gj_v[0] = gj_scale_0;
                    }
                    float gj_scale_1 = -gj_v[1];
                    float gj_piv_0 = __shfl_sync(0xFFFFFFFF, gj_v[0], gj_sub + 1);
                    if (gj_lane_in > 1) {
                        gj_v[0] = __fmaf_rn(gj_scale_1, gj_piv_0, gj_v[0]);
                    }
                    if (gj_lane_in > 1) {
                        gj_v[1] = gj_scale_1;
                    }
                    float gj_scale_2 = -gj_v[2];
                    float gj_piv_1 = __shfl_sync(0xFFFFFFFF, gj_v[0], gj_sub + 2);
                    if (gj_lane_in > 2) {
                        gj_v[0] = __fmaf_rn(gj_scale_2, gj_piv_1, gj_v[0]);
                    }
                    float gj_piv_2 = __shfl_sync(0xFFFFFFFF, gj_v[1], gj_sub + 2);
                    if (gj_lane_in > 2) {
                        gj_v[1] = __fmaf_rn(gj_scale_2, gj_piv_2, gj_v[1]);
                    }
                    if (gj_lane_in > 2) {
                        gj_v[2] = gj_scale_2;
                    }
                    float gj_scale_3 = -gj_v[3];
                    float gj_piv_3 = __shfl_sync(0xFFFFFFFF, gj_v[0], gj_sub + 3);
                    if (gj_lane_in > 3) {
                        gj_v[0] = __fmaf_rn(gj_scale_3, gj_piv_3, gj_v[0]);
                    }
                    float gj_piv_4 = __shfl_sync(0xFFFFFFFF, gj_v[1], gj_sub + 3);
                    if (gj_lane_in > 3) {
                        gj_v[1] = __fmaf_rn(gj_scale_3, gj_piv_4, gj_v[1]);
                    }
                    float gj_piv_5 = __shfl_sync(0xFFFFFFFF, gj_v[2], gj_sub + 3);
                    if (gj_lane_in > 3) {
                        gj_v[2] = __fmaf_rn(gj_scale_3, gj_piv_5, gj_v[2]);
                    }
                    if (gj_lane_in > 3) {
                        gj_v[3] = gj_scale_3;
                    }
                    float gj_scale_4 = -gj_v[4];
                    float gj_piv_6 = __shfl_sync(0xFFFFFFFF, gj_v[0], gj_sub + 4);
                    if (gj_lane_in > 4) {
                        gj_v[0] = __fmaf_rn(gj_scale_4, gj_piv_6, gj_v[0]);
                    }
                    float gj_piv_7 = __shfl_sync(0xFFFFFFFF, gj_v[1], gj_sub + 4);
                    if (gj_lane_in > 4) {
                        gj_v[1] = __fmaf_rn(gj_scale_4, gj_piv_7, gj_v[1]);
                    }
                    float gj_piv_8 = __shfl_sync(0xFFFFFFFF, gj_v[2], gj_sub + 4);
                    if (gj_lane_in > 4) {
                        gj_v[2] = __fmaf_rn(gj_scale_4, gj_piv_8, gj_v[2]);
                    }
                    float gj_piv_9 = __shfl_sync(0xFFFFFFFF, gj_v[3], gj_sub + 4);
                    if (gj_lane_in > 4) {
                        gj_v[3] = __fmaf_rn(gj_scale_4, gj_piv_9, gj_v[3]);
                    }
                    if (gj_lane_in > 4) {
                        gj_v[4] = gj_scale_4;
                    }
                    float gj_scale_5 = -gj_v[5];
                    float gj_piv_10 = __shfl_sync(0xFFFFFFFF, gj_v[0], gj_sub + 5);
                    if (gj_lane_in > 5) {
                        gj_v[0] = __fmaf_rn(gj_scale_5, gj_piv_10, gj_v[0]);
                    }
                    float gj_piv_11 = __shfl_sync(0xFFFFFFFF, gj_v[1], gj_sub + 5);
                    if (gj_lane_in > 5) {
                        gj_v[1] = __fmaf_rn(gj_scale_5, gj_piv_11, gj_v[1]);
                    }
                    float gj_piv_12 = __shfl_sync(0xFFFFFFFF, gj_v[2], gj_sub + 5);
                    if (gj_lane_in > 5) {
                        gj_v[2] = __fmaf_rn(gj_scale_5, gj_piv_12, gj_v[2]);
                    }
                    float gj_piv_13 = __shfl_sync(0xFFFFFFFF, gj_v[3], gj_sub + 5);
                    if (gj_lane_in > 5) {
                        gj_v[3] = __fmaf_rn(gj_scale_5, gj_piv_13, gj_v[3]);
                    }
                    float gj_piv_14 = __shfl_sync(0xFFFFFFFF, gj_v[4], gj_sub + 5);
                    if (gj_lane_in > 5) {
                        gj_v[4] = __fmaf_rn(gj_scale_5, gj_piv_14, gj_v[4]);
                    }
                    if (gj_lane_in > 5) {
                        gj_v[5] = gj_scale_5;
                    }
                    float gj_scale_6 = -gj_v[6];
                    float gj_piv_15 = __shfl_sync(0xFFFFFFFF, gj_v[0], gj_sub + 6);
                    if (gj_lane_in > 6) {
                        gj_v[0] = __fmaf_rn(gj_scale_6, gj_piv_15, gj_v[0]);
                    }
                    float gj_piv_16 = __shfl_sync(0xFFFFFFFF, gj_v[1], gj_sub + 6);
                    if (gj_lane_in > 6) {
                        gj_v[1] = __fmaf_rn(gj_scale_6, gj_piv_16, gj_v[1]);
                    }
                    float gj_piv_17 = __shfl_sync(0xFFFFFFFF, gj_v[2], gj_sub + 6);
                    if (gj_lane_in > 6) {
                        gj_v[2] = __fmaf_rn(gj_scale_6, gj_piv_17, gj_v[2]);
                    }
                    float gj_piv_18 = __shfl_sync(0xFFFFFFFF, gj_v[3], gj_sub + 6);
                    if (gj_lane_in > 6) {
                        gj_v[3] = __fmaf_rn(gj_scale_6, gj_piv_18, gj_v[3]);
                    }
                    float gj_piv_19 = __shfl_sync(0xFFFFFFFF, gj_v[4], gj_sub + 6);
                    if (gj_lane_in > 6) {
                        gj_v[4] = __fmaf_rn(gj_scale_6, gj_piv_19, gj_v[4]);
                    }
                    float gj_piv_20 = __shfl_sync(0xFFFFFFFF, gj_v[5], gj_sub + 6);
                    if (gj_lane_in > 6) {
                        gj_v[5] = __fmaf_rn(gj_scale_6, gj_piv_20, gj_v[5]);
                    }
                    if (gj_lane_in > 6) {
                        gj_v[6] = gj_scale_6;
                    }
                    alignas(8) unsigned int gj_out[4];
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(gj_v[_lp*2 + 0], gj_v[_lp*2+1 + 0]));
                        gj_out[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(inv_base0 + (unsigned int)(gj_row * 128 + ((gj_col0 * 2 >> 4 ^ gj_row & 7) << 4) + (gj_col0 * 2 & 15))), "r"(gj_out[0]), "r"(gj_out[1]), "r"(gj_out[2]), "r"(gj_out[3]) : "memory");
                    __syncwarp();
                    #pragma unroll
                    for (int l1b0 = 0; l1b0 < 2; l1b0++) {
                        int l1_r = lane & 7;
                        alignas(8) unsigned int l1_d[2];
                        alignas(8) unsigned int l1_c[1];
                        alignas(8) float l1_t[4];
                        alignas(8) unsigned int l1_tp[2];
                        alignas(8) unsigned int l1_a[1];
                        alignas(8) float l1_o[4];
                        alignas(8) unsigned int l1_op[2];
                        asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n"
                            : "=r"(l1_d[0])
                            : "r"(inv_base0 + (unsigned int)((sub0 * 32 + l1b0 * 16 + 8 + l1_r) * 128 + (((sub0 * 32 + l1b0 * 16 + 8) * 2 >> 4 ^ sub0 * 32 + l1b0 * 16 + 8 + l1_r & 7) << 4) + ((sub0 * 32 + l1b0 * 16 + 8) * 2 & 15)))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n"
                            : "=r"(l1_d[1])
                            : "r"(inv_base0 + (unsigned int)((sub0 * 32 + l1b0 * 16 + 8 + l1_r) * 128 + (((sub0 * 32 + l1b0 * 16 + 8) * 2 >> 4 ^ sub0 * 32 + l1b0 * 16 + 8 + l1_r & 7) << 4) + ((sub0 * 32 + l1b0 * 16 + 8) * 2 & 15)))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {%0}, [%1];\n"
                            : "=r"(l1_c[0])
                            : "r"(inv_base0 + (unsigned int)((sub0 * 32 + l1b0 * 16 + 8 + l1_r) * 128 + (((sub0 * 32 + l1b0 * 16) * 2 >> 4 ^ sub0 * 32 + l1b0 * 16 + 8 + l1_r & 7) << 4) + ((sub0 * 32 + l1b0 * 16) * 2 & 15)))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
                            : "=f"(l1_t[0]), "=f"(l1_t[1]), "=f"(l1_t[2]), "=f"(l1_t[3])
                            : "r"(l1_d[0]), "r"(l1_d[1]), "r"(l1_c[0]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                        const float2 _scale2_6 = {-1.0f, -1.0f};
                        #pragma unroll
                        for (int _ls = 0; _ls < 2; _ls++)
                            mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(l1_t)[_ls], _scale2_6);
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(l1_t[_lp*2 + 0], l1_t[_lp*2+1 + 0]));
                            l1_tp[_lp] = *(uint32_t*)&_bf2;
                        }
                        asm volatile("ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {%0}, [%1];\n"
                            : "=r"(l1_a[0])
                            : "r"(inv_base0 + (unsigned int)((sub0 * 32 + l1b0 * 16 + l1_r) * 128 + (((sub0 * 32 + l1b0 * 16) * 2 >> 4 ^ sub0 * 32 + l1b0 * 16 + l1_r & 7) << 4) + ((sub0 * 32 + l1b0 * 16) * 2 & 15)))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
                            : "=f"(l1_o[0]), "=f"(l1_o[1]), "=f"(l1_o[2]), "=f"(l1_o[3])
                            : "r"(l1_tp[0]), "r"(l1_tp[1]), "r"(l1_a[0]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(l1_o[_lp*2 + 0], l1_o[_lp*2+1 + 0]));
                            l1_op[_lp] = *(uint32_t*)&_bf2;
                        }
                        __syncwarp();
                        uint32_t _stmatrix_addr_7 = static_cast<uint32_t>((unsigned long long)(inv_base0 + (unsigned int)((sub0 * 32 + l1b0 * 16 + 8 + l1_r) * 128 + (((sub0 * 32 + l1b0 * 16) * 2 >> 4 ^ sub0 * 32 + l1b0 * 16 + 8 + l1_r & 7) << 4) + ((sub0 * 32 + l1b0 * 16) * 2 & 15))));
                        asm volatile("stmatrix.sync.aligned.m8n8.x1.shared.b16 [%0], {%1};\n"
                            :: "r"(_stmatrix_addr_7), "r"(*reinterpret_cast<const uint32_t*>(&l1_op[0]))
                            : "memory");
                    }
                    __syncwarp();
                    int l2_row = lane & 15;
                    int l2_col = lane / 16 * 8;
                    alignas(8) unsigned int l2_d[4];
                    alignas(8) unsigned int l2_c[4];
                    alignas(8) float l2_t[8];
                    alignas(8) unsigned int l2_tp[4];
                    alignas(8) unsigned int l2_a[4];
                    alignas(8) float l2_o[8];
                    alignas(8) unsigned int l2_op[4];
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(l2_d[0]), "=r"(l2_d[1]), "=r"(l2_d[2]), "=r"(l2_d[3])
                        : "r"(inv_base0 + (unsigned int)((sub0 * 32 + 16 + l2_row) * 128 + (((sub0 * 32 + 16 + l2_col) * 2 >> 4 ^ sub0 * 32 + 16 + l2_row & 7) << 4) + ((sub0 * 32 + 16 + l2_col) * 2 & 15)))
                        : "memory");
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(l2_c[0]), "=r"(l2_c[1]), "=r"(l2_c[2]), "=r"(l2_c[3])
                        : "r"(inv_base0 + (unsigned int)((sub0 * 32 + 16 + l2_row) * 128 + (((sub0 * 32 + l2_col) * 2 >> 4 ^ sub0 * 32 + 16 + l2_row & 7) << 4) + ((sub0 * 32 + l2_col) * 2 & 15)))
                        : "memory");
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(l2_t[0]), "=f"(l2_t[1]), "=f"(l2_t[2]), "=f"(l2_t[3])
                        : "r"(l2_d[0]), "r"(l2_d[1]), "r"(l2_d[2]), "r"(l2_d[3]), "r"(l2_c[0]), "r"(l2_c[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(l2_t[4]), "=f"(l2_t[(4) + 1]), "=f"(l2_t[(4) + 2]), "=f"(l2_t[(4) + 3])
                        : "r"(l2_d[0]), "r"(l2_d[1]), "r"(l2_d[2]), "r"(l2_d[3]), "r"(l2_c[2]), "r"(l2_c[(2) + 1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                    const float2 _scale2_8 = {-1.0f, -1.0f};
                    #pragma unroll
                    for (int _ls = 0; _ls < 4; _ls++)
                        mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(l2_t)[_ls], _scale2_8);
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(l2_t[_lp*2 + 0], l2_t[_lp*2+1 + 0]));
                        l2_tp[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(l2_a[0]), "=r"(l2_a[1]), "=r"(l2_a[2]), "=r"(l2_a[3])
                        : "r"(inv_base0 + (unsigned int)((sub0 * 32 + l2_row) * 128 + (((sub0 * 32 + l2_col) * 2 >> 4 ^ sub0 * 32 + l2_row & 7) << 4) + ((sub0 * 32 + l2_col) * 2 & 15)))
                        : "memory");
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(l2_o[0]), "=f"(l2_o[1]), "=f"(l2_o[2]), "=f"(l2_o[3])
                        : "r"(l2_tp[0]), "r"(l2_tp[1]), "r"(l2_tp[2]), "r"(l2_tp[3]), "r"(l2_a[0]), "r"(l2_a[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(l2_o[4]), "=f"(l2_o[(4) + 1]), "=f"(l2_o[(4) + 2]), "=f"(l2_o[(4) + 3])
                        : "r"(l2_tp[0]), "r"(l2_tp[1]), "r"(l2_tp[2]), "r"(l2_tp[3]), "r"(l2_a[2]), "r"(l2_a[(2) + 1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(l2_o[_lp*2 + 0], l2_o[_lp*2+1 + 0]));
                        l2_op[_lp] = *(uint32_t*)&_bf2;
                    }
                    __syncwarp();
                    uint32_t _stmatrix_addr_9 = static_cast<uint32_t>((unsigned long long)(inv_base0 + (unsigned int)((sub0 * 32 + 16 + l2_row) * 128 + (((sub0 * 32 + l2_col) * 2 >> 4 ^ sub0 * 32 + 16 + l2_row & 7) << 4) + ((sub0 * 32 + l2_col) * 2 & 15))));
                    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                        :: "r"(_stmatrix_addr_9), "r"(*reinterpret_cast<const uint32_t*>(&l2_op[0])), "r"(*reinterpret_cast<const uint32_t*>(&l2_op[1])), "r"(*reinterpret_cast<const uint32_t*>(&l2_op[2])), "r"(*reinterpret_cast<const uint32_t*>(&l2_op[3]))
                        : "memory");
                    asm volatile("barrier.sync 2, 128;" ::: "memory");
                    int f3_row = lane & 15;
                    int f3_col = lane / 16 * 8;
                    int f3_rd = 32 + sub0 * 16 + f3_row;
                    alignas(8) unsigned int f3_d[8];
                    alignas(8) unsigned int f3_c[16];
                    alignas(8) float f3_t[16];
                    alignas(8) unsigned int f3_tp[8];
                    alignas(8) unsigned int f3_a[16];
                    alignas(8) float f3_o[16];
                    alignas(8) unsigned int f3_op[8];
                    #pragma unroll
                    for (int f3_vs = 0; f3_vs < 2; f3_vs++) {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(f3_d[f3_vs * 4]), "=r"(f3_d[f3_vs * 4 + 1]), "=r"(f3_d[f3_vs * 4 + 2]), "=r"(f3_d[f3_vs * 4 + 3])
                            : "r"(inv_base0 + (unsigned int)(f3_rd * 128 + (((32 + f3_vs * 16 + f3_col) * 2 >> 4 ^ f3_rd & 7) << 4) + ((32 + f3_vs * 16 + f3_col) * 2 & 15)))
                            : "memory");
                    }
                    #pragma unroll
                    for (int f3_cs = 0; f3_cs < 4; f3_cs++) {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(f3_c[f3_cs * 4]), "=r"(f3_c[f3_cs * 4 + 1]), "=r"(f3_c[f3_cs * 4 + 2]), "=r"(f3_c[f3_cs * 4 + 3])
                            : "r"(inv_base0 + (unsigned int)((32 + f3_cs / 2 * 16 + f3_row) * 128 + ((((f3_cs & 1) * 16 + f3_col) * 2 >> 4 ^ 32 + f3_cs / 2 * 16 + f3_row & 7) << 4) + (((f3_cs & 1) * 16 + f3_col) * 2 & 15)))
                            : "memory");
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(f3_t[0]), "=f"(f3_t[1]), "=f"(f3_t[2]), "=f"(f3_t[3])
                        : "r"(f3_d[0]), "r"(f3_d[1]), "r"(f3_d[2]), "r"(f3_d[3]), "r"(f3_c[0]), "r"(f3_c[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(f3_t[4]), "=f"(f3_t[(4) + 1]), "=f"(f3_t[(4) + 2]), "=f"(f3_t[(4) + 3])
                        : "r"(f3_d[0]), "r"(f3_d[1]), "r"(f3_d[2]), "r"(f3_d[3]), "r"(f3_c[2]), "r"(f3_c[(2) + 1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(f3_t[8]), "=f"(f3_t[(8) + 1]), "=f"(f3_t[(8) + 2]), "=f"(f3_t[(8) + 3])
                        : "r"(f3_d[0]), "r"(f3_d[1]), "r"(f3_d[2]), "r"(f3_d[3]), "r"(f3_c[4]), "r"(f3_c[(4) + 1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(f3_t[12]), "=f"(f3_t[(12) + 1]), "=f"(f3_t[(12) + 2]), "=f"(f3_t[(12) + 3])
                        : "r"(f3_d[0]), "r"(f3_d[1]), "r"(f3_d[2]), "r"(f3_d[3]), "r"(f3_c[6]), "r"(f3_c[(6) + 1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(f3_t[0]), "+f"(f3_t[1]), "+f"(f3_t[2]), "+f"(f3_t[3])
                        : "r"(f3_d[4]), "r"(f3_d[(4) + 1]), "r"(f3_d[(4) + 2]), "r"(f3_d[(4) + 3]), "r"(f3_c[8]), "r"(f3_c[(8) + 1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(f3_t[4]), "+f"(f3_t[(4) + 1]), "+f"(f3_t[(4) + 2]), "+f"(f3_t[(4) + 3])
                        : "r"(f3_d[4]), "r"(f3_d[(4) + 1]), "r"(f3_d[(4) + 2]), "r"(f3_d[(4) + 3]), "r"(f3_c[10]), "r"(f3_c[(10) + 1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(f3_t[8]), "+f"(f3_t[(8) + 1]), "+f"(f3_t[(8) + 2]), "+f"(f3_t[(8) + 3])
                        : "r"(f3_d[4]), "r"(f3_d[(4) + 1]), "r"(f3_d[(4) + 2]), "r"(f3_d[(4) + 3]), "r"(f3_c[12]), "r"(f3_c[(12) + 1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(f3_t[12]), "+f"(f3_t[(12) + 1]), "+f"(f3_t[(12) + 2]), "+f"(f3_t[(12) + 3])
                        : "r"(f3_d[4]), "r"(f3_d[(4) + 1]), "r"(f3_d[(4) + 2]), "r"(f3_d[(4) + 3]), "r"(f3_c[14]), "r"(f3_c[(14) + 1]));
                    const float2 _scale2_10 = {-1.0f, -1.0f};
                    #pragma unroll
                    for (int _ls = 0; _ls < 8; _ls++)
                        mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(f3_t)[_ls], _scale2_10);
                    #pragma unroll
                    for (int _lp = 0; _lp < 8; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(f3_t[_lp*2 + 0], f3_t[_lp*2+1 + 0]));
                        f3_tp[_lp] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int f3_as = 0; f3_as < 4; f3_as++) {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(f3_a[f3_as * 4]), "=r"(f3_a[f3_as * 4 + 1]), "=r"(f3_a[f3_as * 4 + 2]), "=r"(f3_a[f3_as * 4 + 3])
                            : "r"(inv_base0 + (unsigned int)((f3_as / 2 * 16 + f3_row) * 128 + ((((f3_as & 1) * 16 + f3_col) * 2 >> 4 ^ f3_as / 2 * 16 + f3_row & 7) << 4) + (((f3_as & 1) * 16 + f3_col) * 2 & 15)))
                            : "memory");
                    }
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(f3_o[0]), "=f"(f3_o[1]), "=f"(f3_o[2]), "=f"(f3_o[3])
                        : "r"(f3_tp[0]), "r"(f3_tp[1]), "r"(f3_tp[2]), "r"(f3_tp[3]), "r"(f3_a[0]), "r"(f3_a[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(f3_o[4]), "=f"(f3_o[(4) + 1]), "=f"(f3_o[(4) + 2]), "=f"(f3_o[(4) + 3])
                        : "r"(f3_tp[0]), "r"(f3_tp[1]), "r"(f3_tp[2]), "r"(f3_tp[3]), "r"(f3_a[2]), "r"(f3_a[(2) + 1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(f3_o[8]), "=f"(f3_o[(8) + 1]), "=f"(f3_o[(8) + 2]), "=f"(f3_o[(8) + 3])
                        : "r"(f3_tp[0]), "r"(f3_tp[1]), "r"(f3_tp[2]), "r"(f3_tp[3]), "r"(f3_a[4]), "r"(f3_a[(4) + 1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(f3_o[12]), "=f"(f3_o[(12) + 1]), "=f"(f3_o[(12) + 2]), "=f"(f3_o[(12) + 3])
                        : "r"(f3_tp[0]), "r"(f3_tp[1]), "r"(f3_tp[2]), "r"(f3_tp[3]), "r"(f3_a[6]), "r"(f3_a[(6) + 1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(f3_o[0]), "+f"(f3_o[1]), "+f"(f3_o[2]), "+f"(f3_o[3])
                        : "r"(f3_tp[4]), "r"(f3_tp[(4) + 1]), "r"(f3_tp[(4) + 2]), "r"(f3_tp[(4) + 3]), "r"(f3_a[8]), "r"(f3_a[(8) + 1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(f3_o[4]), "+f"(f3_o[(4) + 1]), "+f"(f3_o[(4) + 2]), "+f"(f3_o[(4) + 3])
                        : "r"(f3_tp[4]), "r"(f3_tp[(4) + 1]), "r"(f3_tp[(4) + 2]), "r"(f3_tp[(4) + 3]), "r"(f3_a[10]), "r"(f3_a[(10) + 1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(f3_o[8]), "+f"(f3_o[(8) + 1]), "+f"(f3_o[(8) + 2]), "+f"(f3_o[(8) + 3])
                        : "r"(f3_tp[4]), "r"(f3_tp[(4) + 1]), "r"(f3_tp[(4) + 2]), "r"(f3_tp[(4) + 3]), "r"(f3_a[12]), "r"(f3_a[(12) + 1]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(f3_o[12]), "+f"(f3_o[(12) + 1]), "+f"(f3_o[(12) + 2]), "+f"(f3_o[(12) + 3])
                        : "r"(f3_tp[4]), "r"(f3_tp[(4) + 1]), "r"(f3_tp[(4) + 2]), "r"(f3_tp[(4) + 3]), "r"(f3_a[14]), "r"(f3_a[(14) + 1]));
                    #pragma unroll
                    for (int _lp = 0; _lp < 8; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(f3_o[_lp*2 + 0], f3_o[_lp*2+1 + 0]));
                        f3_op[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile("barrier.sync 2, 128;" ::: "memory");
                    uint32_t _stmatrix_addr_11 = static_cast<uint32_t>((unsigned long long)(inv_base0 + (unsigned int)(f3_rd * 128 + ((f3_col * 2 >> 4 ^ f3_rd & 7) << 4) + (f3_col * 2 & 15))));
                    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                        :: "r"(_stmatrix_addr_11), "r"(*reinterpret_cast<const uint32_t*>(&f3_op[0])), "r"(*reinterpret_cast<const uint32_t*>(&f3_op[1])), "r"(*reinterpret_cast<const uint32_t*>(&f3_op[2])), "r"(*reinterpret_cast<const uint32_t*>(&f3_op[3]))
                        : "memory");
                    uint32_t _stmatrix_addr_12 = static_cast<uint32_t>((unsigned long long)(inv_base0 + (unsigned int)(f3_rd * 128 + (((16 + f3_col) * 2 >> 4 ^ f3_rd & 7) << 4) + ((16 + f3_col) * 2 & 15))));
                    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                        :: "r"(_stmatrix_addr_12), "r"(*reinterpret_cast<const uint32_t*>(&f3_op[4])), "r"(*reinterpret_cast<const uint32_t*>(&f3_op[5])), "r"(*reinterpret_cast<const uint32_t*>(&f3_op[6])), "r"(*reinterpret_cast<const uint32_t*>(&f3_op[7]))
                        : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    mbarrier_arrive(tinv_ready_addr + (tinv_cur0) * 8);
                    if (has_m1_0 != 0) {
                        mbarrier_arrive(tinv_ready_addr + (((tinv_cur0 + 1 < 3) ? tinv_cur0 + 1 : (unsigned int)0)) * 8);
                    }
                    int a_m0 = 1 - half0;
                    int do_a0 = ((a_m0 == 0 || has_m1_0 != 0) ? 1 : 0);
                    unsigned int a_slot0 = ((a_m0 != 0) ? a_cur01 : a_cur0);
                    unsigned int a_acc_slot0 = ((a_m0 != 0) ? acc_cur01 : acc_cur0);
                    if (do_a0 != 0) {
                        const bool _selected_wait_cond_13 = a_m0 != 0;
                        mbarrier_wait((_selected_wait_cond_13 ? (a_empty_addr + (((a_cur0 + 1 < 3) ? a_cur0 + 1 : (unsigned int)0)) * 8) : (a_empty_addr + (a_cur0) * 8)), (_selected_wait_cond_13 ? (((a_cur0 + 1 < 3) ? _phase_a_empty : _phase_a_empty ^ 1)) : (_phase_a_empty)));
                    }
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    alignas(8) float qa3[32];
                    alignas(8) float qb3[32];
                    if (do_a0 != 0) {
                        unsigned int a_cols3 = 256 + 64 * a_acc_slot0;
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&qa3[0])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[1])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[2])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[3])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[4])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[5])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[6])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[7])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[8])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[9])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[10])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[11])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[12])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[13])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[14])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[15])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[16])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[17])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[18])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[19])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[20])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[21])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[22])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[23])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[24])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[25])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[26])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[27])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[28])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[29])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[30])), "=r"(*reinterpret_cast<uint32_t*>(&qa3[31]))
                            : "r"(taddr + a_cols3 + (unsigned int)(warp0 * 32 << 16)));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&qb3[0])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[1])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[2])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[3])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[4])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[5])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[6])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[7])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[8])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[9])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[10])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[11])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[12])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[13])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[14])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[15])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[16])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[17])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[18])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[19])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[20])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[21])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[22])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[23])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[24])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[25])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[26])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[27])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[28])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[29])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[30])), "=r"(*reinterpret_cast<uint32_t*>(&qb3[31]))
                            : "r"(taddr + a_cols3 + (unsigned int)(warp0 * 32 + 16 << 16)));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    }
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    if (do_a0 != 0) {
                        if (a_m0 != 0) {
                            mbarrier_arrive(acc_done_addr + (((acc_cur0 + 1 < 2) ? acc_cur0 + 1 : (unsigned int)0)) * 8);
                        } else {
                            mbarrier_arrive(acc_done_addr + (acc_cur0) * 8);
                        }
                    }
                    if (do_a0 != 0) {
                        unsigned int a_dst3s = smem_a_addr + a_slot0 * 8192;
                        int a_gb3s = ((a_m0 != 0) ? gbase01 : gbase00);
                        int sepa_ok0 = ((smem_ct[a_gb3s + 63] >= -100.0f) ? 1 : 0);
                        #pragma unroll 1
                        for (int ah3s = 0; ah3s < 2; ah3s++) {
                            if (sepa_ok0 != 0) {
                                int s7_lane_quad = lane & 3;
                                int s7_stsm_row = sub0 * 32 + ah3s * 16 + (lane & 7) + (lane & 8);
                                int s7_stsm_col = (lane & 16) / 2;
                                int s7_t0 = sub0 * 32 + ah3s * 16 + lane / 4;
                                int s7_t1 = s7_t0 + 8;
                                float s7_r0 = smem_ect[a_gb3s + s7_t0];
                                float s7_r1 = smem_ect[a_gb3s + s7_t1];
                                int s7_e0 = s7_t0 * num_hh + num_hh - 1 - ((a_m0 != 0) ? cb01 : cb00) * 64 - s7_lane_quad * 2;
                                int s7_e1 = s7_t1 * num_hh + num_hh - 1 - ((a_m0 != 0) ? cb01 : cb00) * 64 - s7_lane_quad * 2;
                                s7_e0 = ((s7_t0 < ((a_m0 != 0) ? vt01 : vt00)) ? s7_e0 : -1);
                                s7_e1 = ((s7_t1 < ((a_m0 != 0) ? vt01 : vt00)) ? s7_e1 : -1);
                                alignas(8) unsigned int s7_bw[16];
                                #pragma unroll
                                for (int s7_k = 0; s7_k < 8; s7_k++) {
                                    asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                                        : "=r"(*reinterpret_cast<uint32_t*>(&s7_bw[s7_k * 2])), "=r"(*reinterpret_cast<uint32_t*>(&s7_bw[(s7_k * 2) + 1]))
                                        : "r"(smem_eib_addr + (unsigned int)((a_gb3s + s7_k * 8 + s7_lane_quad * 2) * 4)));
                                }
                                alignas(8) float st7[32];
                                #pragma unroll
                                for (int s7_q = 0; s7_q < 16; s7_q++) {
                                    int s7_e = (((s7_q & 1) != 0) ? s7_e1 : s7_e0);
                                    float s7_r = (((s7_q & 1) != 0) ? s7_r1 : s7_r0);
                                    float2 _f32x2_mul_a_14 = make_float2(qa3[s7_q * 2], qa3[s7_q * 2 + 1]);
                                    float2 _f32x2_mul_b_15 = make_float2(__uint_as_float(s7_bw[s7_q / 2 * 2]), __uint_as_float(s7_bw[s7_q / 2 * 2 + 1]));
                                    float2 s7_m;
                                    asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&s7_m) : "l"(*(const unsigned long long*)&_f32x2_mul_a_14), "l"(*(const unsigned long long*)&_f32x2_mul_b_15));
                                    float2 _f32x2_mul_b_16 = make_float2(s7_r, s7_r);
                                    float2 s7_v;
                                    asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&s7_v) : "l"(*(const unsigned long long*)&s7_m), "l"(*(const unsigned long long*)&_f32x2_mul_b_16));
                                    st7[s7_q * 2] = ((s7_q / 2 * 8 <= s7_e) ? s7_v.x : 0.0f);
                                    st7[s7_q * 2 + 1] = ((s7_q / 2 * 8 + 1 <= s7_e) ? s7_v.y : 0.0f);
                                }
                                #pragma unroll
                                for (int s7_w = 0; s7_w < 4; s7_w++) {
                                    alignas(8) unsigned int st7b[4];
                                    #pragma unroll
                                    for (int _lp = 0; _lp < 4; _lp++) {
                                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2((st7 + s7_w * 8)[_lp*2 + 0], (st7 + s7_w * 8)[_lp*2+1 + 0]));
                                        st7b[_lp] = *(uint32_t*)&_bf2;
                                    }
                                    unsigned int s7_addr = a_dst3s + (unsigned int)(s7_stsm_row * 128 + (((s7_w * 16 + s7_stsm_col) * 2 >> 4 ^ s7_stsm_row & 7) << 4) + ((s7_w * 16 + s7_stsm_col) * 2 & 15));
                                    uint32_t _stmatrix_addr_17 = static_cast<uint32_t>((unsigned long long)s7_addr);
                                    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                                        :: "r"(_stmatrix_addr_17), "r"(*reinterpret_cast<const uint32_t*>(&st7b[0])), "r"(*reinterpret_cast<const uint32_t*>(&st7b[1])), "r"(*reinterpret_cast<const uint32_t*>(&st7b[2])), "r"(*reinterpret_cast<const uint32_t*>(&st7b[3]))
                                        : "memory");
                                }
                            } else {
                                int a7_lane_quad = lane & 3;
                                int a7_stsm_row = sub0 * 32 + ah3s * 16 + (lane & 7) + (lane & 8);
                                int a7_stsm_col = (lane & 16) / 2;
                                int a7_t0 = sub0 * 32 + ah3s * 16 + lane / 4;
                                int a7_t1 = a7_t0 + 8;
                                float a7_ct0 = smem_ct[a_gb3s + a7_t0];
                                float a7_ct1 = smem_ct[a_gb3s + a7_t1];
                                int a7_e0 = a7_t0 * num_hh + num_hh - 1 - ((a_m0 != 0) ? cb01 : cb00) * 64 - a7_lane_quad * 2;
                                int a7_e1 = a7_t1 * num_hh + num_hh - 1 - ((a_m0 != 0) ? cb01 : cb00) * 64 - a7_lane_quad * 2;
                                a7_e0 = ((a7_t0 < ((a_m0 != 0) ? vt01 : vt00)) ? a7_e0 : -1);
                                a7_e1 = ((a7_t1 < ((a_m0 != 0) ? vt01 : vt00)) ? a7_e1 : -1);
                                alignas(8) unsigned int a7_bw[16];
                                #pragma unroll
                                for (int a7_k = 0; a7_k < 8; a7_k++) {
                                    asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                                        : "=r"(*reinterpret_cast<uint32_t*>(&a7_bw[a7_k * 2])), "=r"(*reinterpret_cast<uint32_t*>(&a7_bw[(a7_k * 2) + 1]))
                                        : "r"(smem_blk_addr + (unsigned int)((a_gb3s + a7_k * 8 + a7_lane_quad * 2) * 4)));
                                }
                                alignas(8) float a7_x[32];
                                #pragma unroll
                                for (int a7_p = 0; a7_p < 16; a7_p++) {
                                    float a7_ct = (((a7_p & 1) != 0) ? a7_ct1 : a7_ct0);
                                    float2 a7_d = sub_f32x2(make_float2(a7_ct, a7_ct), make_float2(__uint_as_float(a7_bw[a7_p / 2 * 2]), __uint_as_float(a7_bw[a7_p / 2 * 2 + 1])));
                                    float _exp2_18 = approx_exp2(a7_d.x);
                                    a7_x[a7_p * 2] = _exp2_18;
                                    float _exp2_19 = approx_exp2(a7_d.y);
                                    a7_x[a7_p * 2 + 1] = _exp2_19;
                                }
                                float2 a7_sc = make_float2(scale, scale);
                                alignas(8) float at7[32];
                                #pragma unroll
                                for (int a7_q = 0; a7_q < 16; a7_q++) {
                                    int a7_e = (((a7_q & 1) != 0) ? a7_e1 : a7_e0);
                                    float2 _f32x2_mul_a_20 = make_float2(qa3[a7_q * 2], qa3[a7_q * 2 + 1]);
                                    float2 _f32x2_mul_b_21 = make_float2(a7_x[a7_q * 2], a7_x[a7_q * 2 + 1]);
                                    float2 a7_m;
                                    asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&a7_m) : "l"(*(const unsigned long long*)&_f32x2_mul_a_20), "l"(*(const unsigned long long*)&_f32x2_mul_b_21));
                                    float2 a7_v;
                                    asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&a7_v) : "l"(*(const unsigned long long*)&a7_m), "l"(*(const unsigned long long*)&a7_sc));
                                    at7[a7_q * 2] = ((a7_q / 2 * 8 <= a7_e) ? a7_v.x : 0.0f);
                                    at7[a7_q * 2 + 1] = ((a7_q / 2 * 8 + 1 <= a7_e) ? a7_v.y : 0.0f);
                                }
                                #pragma unroll
                                for (int a7_r = 0; a7_r < 4; a7_r++) {
                                    alignas(8) unsigned int at7b[4];
                                    #pragma unroll
                                    for (int _lp = 0; _lp < 4; _lp++) {
                                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2((at7 + a7_r * 8)[_lp*2 + 0], (at7 + a7_r * 8)[_lp*2+1 + 0]));
                                        at7b[_lp] = *(uint32_t*)&_bf2;
                                    }
                                    unsigned int a7_addr = a_dst3s + (unsigned int)(a7_stsm_row * 128 + (((a7_r * 16 + a7_stsm_col) * 2 >> 4 ^ a7_stsm_row & 7) << 4) + ((a7_r * 16 + a7_stsm_col) * 2 & 15));
                                    uint32_t _stmatrix_addr_22 = static_cast<uint32_t>((unsigned long long)a7_addr);
                                    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                                        :: "r"(_stmatrix_addr_22), "r"(*reinterpret_cast<const uint32_t*>(&at7b[0])), "r"(*reinterpret_cast<const uint32_t*>(&at7b[1])), "r"(*reinterpret_cast<const uint32_t*>(&at7b[2])), "r"(*reinterpret_cast<const uint32_t*>(&at7b[3]))
                                        : "memory");
                                }
                            }
                            #pragma unroll
                            for (int j3s = 0; j3s < 32; j3s++) {
                                qa3[j3s] = qb3[j3s];
                            }
                        }
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    }
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    if (do_a0 != 0) {
                        if (a_m0 != 0) {
                            mbarrier_arrive(a_ready_addr + (((a_cur0 + 1 < 3) ? a_cur0 + 1 : (unsigned int)0)) * 8);
                        } else {
                            mbarrier_arrive(a_ready_addr + (a_cur0) * 8);
                        }
                    }
                    mbarrier_arrive(gate_empty_cg0_addr + (g_cur0) * 8);
                    g_cur0 += 1;
                    if (g_cur0 == 4) { g_cur0 = 0; _phase_gate_full ^= 1; }
                    tinv_cur0 += 1;
                    if (tinv_cur0 == 3) { tinv_cur0 = 0; _phase_tinv_empty ^= 1; }
                    a_cur0 += 1;
                    if (a_cur0 == 3) { a_cur0 = 0; _phase_a_empty ^= 1; }
                    acc_cur0 += 1;
                    if (acc_cur0 == 2) { acc_cur0 = 0; _phase_acc_ready ^= 1; }
                    if (has_m1_0 != 0) {
                        mbarrier_arrive(gate_empty_cg0_addr + (g_cur0) * 8);
                        g_cur0 += 1;
                        if (g_cur0 == 4) { g_cur0 = 0; _phase_gate_full ^= 1; }
                        tinv_cur0 += 1;
                        if (tinv_cur0 == 3) { tinv_cur0 = 0; _phase_tinv_empty ^= 1; }
                        a_cur0 += 1;
                        if (a_cur0 == 3) { a_cur0 = 0; _phase_a_empty ^= 1; }
                        acc_cur0 += 1;
                        if (acc_cur0 == 2) { acc_cur0 = 0; _phase_acc_ready ^= 1; }
                    }
                    blk0c = ((cb01 == num_hh - 1) ? blk01 + 1 : blk01);
                    cb0c = ((cb01 == num_hh - 1) ? 0 : cb01 + 1);
                }
                if ((nch & 1) != 0) {
                    mbarrier_wait(acc_ready_addr + (acc_cur0) * 8, _phase_acc_ready);
                    asm volatile("barrier.sync 2, 128;" ::: "memory");
                    if (half0 == 0) {
                        mbarrier_arrive(acc_done_addr + (acc_cur0) * 8);
                    }
                    acc_cur0 += 1;
                    if (acc_cur0 == 2) { acc_cur0 = 0; _phase_acc_ready ^= 1; }
                }
            }
            unsigned int _phase_zstate_lo_full_0 = 0;
            unsigned int _phase_zks_lo_full_0 = 0;
            unsigned int _phase_zu_lo_full_0 = 0;
            unsigned int _phase_zqs_lo_full_0 = 0;
            unsigned int _phase_zo_full_0 = 0;
            unsigned int _phase_zc_stage_empty_0 = 1;
            if (zk0 != 0) {
                asm volatile("tcgen05.fence::before_thread_sync;");
                asm volatile("barrier.sync 4, 384;" ::: "memory");
                asm volatile("tcgen05.fence::after_thread_sync;");
                int lane_quad0 = lane & 3;
                int row_top0 = warp0 * 16 + lane / 4;
                int mtx0 = lane / 8;
                int row_in_mtx0 = lane & 7;
                int rl16_0 = warp0 * 32 + 16 << 16;
                int rl0_0 = warp0 * 32 << 16;
                #pragma unroll 1
                for (unsigned int it0_1 = ((smem_scan[0] == 0) ? (unsigned int)bid : (unsigned int)num_items); it0_1 < num_items; it0_1 += num_bids) {
                    int xh_1 = 0;
                    int seq_1 = items[(int)it0_1 * 4];
                    int head_1 = items[(int)it0_1 * 4 + 1];
                    head_1 = head_1 & 65535;
                    int cut_1 = items[(int)it0_1 * 4 + 2];
                    int span_1 = items[(int)it0_1 * 4 + 3];
                    int rs_1 = cu_seqlens[seq_1];
                    int re_1 = cu_seqlens[seq_1 + 1];
                    int start_1 = ((rs_1 < 0) ? 0 : ((rs_1 > total_tokens) ? total_tokens : rs_1));
                    int end_1 = ((re_1 < start_1) ? start_1 : ((re_1 > total_tokens) ? total_tokens : re_1));
                    int tok0_1 = start_1 + cut_1 * 64;
                    int tokend_1 = start_1 + (cut_1 + span_1) * 64;
                    tokend_1 = ((end_1 < tokend_1) ? end_1 : tokend_1);
                    int start_tok_1 = tok0_1;
                    int cstart_1 = 0;
                    int abs0_1 = cut_1 * num_hh;
                    int nch_1 = span_1 * num_hh;
                    int nch_v_1 = ((tokend_1 - tok0_1) * num_hh + 63) / 64;
                    nch_v_1 = ((tokend_1 <= tok0_1) ? 0 : nch_v_1);
                    nch_1 = ((nch_v_1 < nch_1) ? nch_v_1 : nch_1);
                    int wstart_1 = 0;
                    int owns_end_1 = ((tokend_1 >= end_1) ? 1 : 0);
                    alignas(8) float sfr_0[32];
                    int srow_0 = row_top0;
                    int scol_0 = lane_quad0 * 2;
                    sfr_0[0] = ((srow_0 == scol_0) ? 1.0f : 0.0f);
                    int srow_1 = row_top0;
                    int scol_1 = lane_quad0 * 2 + 1;
                    sfr_0[1] = ((srow_1 == scol_1) ? 1.0f : 0.0f);
                    int srow_2 = row_top0 + 8;
                    int scol_2 = lane_quad0 * 2;
                    sfr_0[2] = ((srow_2 == scol_2) ? 1.0f : 0.0f);
                    int srow_3 = row_top0 + 8;
                    int scol_3 = lane_quad0 * 2 + 1;
                    sfr_0[3] = ((srow_3 == scol_3) ? 1.0f : 0.0f);
                    int srow_4 = row_top0;
                    int scol_4 = lane_quad0 * 2 + 8;
                    sfr_0[4] = ((srow_4 == scol_4) ? 1.0f : 0.0f);
                    int srow_5 = row_top0;
                    int scol_5 = lane_quad0 * 2 + 9;
                    sfr_0[5] = ((srow_5 == scol_5) ? 1.0f : 0.0f);
                    int srow_6 = row_top0 + 8;
                    int scol_6 = lane_quad0 * 2 + 8;
                    sfr_0[6] = ((srow_6 == scol_6) ? 1.0f : 0.0f);
                    int srow_7 = row_top0 + 8;
                    int scol_7 = lane_quad0 * 2 + 9;
                    sfr_0[7] = ((srow_7 == scol_7) ? 1.0f : 0.0f);
                    int srow_8 = row_top0;
                    int scol_8 = lane_quad0 * 2 + 16;
                    sfr_0[8] = ((srow_8 == scol_8) ? 1.0f : 0.0f);
                    int srow_9 = row_top0;
                    int scol_9 = lane_quad0 * 2 + 17;
                    sfr_0[9] = ((srow_9 == scol_9) ? 1.0f : 0.0f);
                    int srow_10 = row_top0 + 8;
                    int scol_10 = lane_quad0 * 2 + 16;
                    sfr_0[10] = ((srow_10 == scol_10) ? 1.0f : 0.0f);
                    int srow_11 = row_top0 + 8;
                    int scol_11 = lane_quad0 * 2 + 17;
                    sfr_0[11] = ((srow_11 == scol_11) ? 1.0f : 0.0f);
                    int srow_12 = row_top0;
                    int scol_12 = lane_quad0 * 2 + 24;
                    sfr_0[12] = ((srow_12 == scol_12) ? 1.0f : 0.0f);
                    int srow_13 = row_top0;
                    int scol_13 = lane_quad0 * 2 + 25;
                    sfr_0[13] = ((srow_13 == scol_13) ? 1.0f : 0.0f);
                    int srow_14 = row_top0 + 8;
                    int scol_14 = lane_quad0 * 2 + 24;
                    sfr_0[14] = ((srow_14 == scol_14) ? 1.0f : 0.0f);
                    int srow_15 = row_top0 + 8;
                    int scol_15 = lane_quad0 * 2 + 25;
                    sfr_0[15] = ((srow_15 == scol_15) ? 1.0f : 0.0f);
                    int srow_16 = row_top0;
                    int scol_16 = lane_quad0 * 2 + 32;
                    sfr_0[16] = ((srow_16 == scol_16) ? 1.0f : 0.0f);
                    int srow_17 = row_top0;
                    int scol_17 = lane_quad0 * 2 + 33;
                    sfr_0[17] = ((srow_17 == scol_17) ? 1.0f : 0.0f);
                    int srow_18 = row_top0 + 8;
                    int scol_18 = lane_quad0 * 2 + 32;
                    sfr_0[18] = ((srow_18 == scol_18) ? 1.0f : 0.0f);
                    int srow_19 = row_top0 + 8;
                    int scol_19 = lane_quad0 * 2 + 33;
                    sfr_0[19] = ((srow_19 == scol_19) ? 1.0f : 0.0f);
                    int srow_20 = row_top0;
                    int scol_20 = lane_quad0 * 2 + 40;
                    sfr_0[20] = ((srow_20 == scol_20) ? 1.0f : 0.0f);
                    int srow_21 = row_top0;
                    int scol_21 = lane_quad0 * 2 + 41;
                    sfr_0[21] = ((srow_21 == scol_21) ? 1.0f : 0.0f);
                    int srow_22 = row_top0 + 8;
                    int scol_22 = lane_quad0 * 2 + 40;
                    sfr_0[22] = ((srow_22 == scol_22) ? 1.0f : 0.0f);
                    int srow_23 = row_top0 + 8;
                    int scol_23 = lane_quad0 * 2 + 41;
                    sfr_0[23] = ((srow_23 == scol_23) ? 1.0f : 0.0f);
                    int srow_24 = row_top0;
                    int scol_24 = lane_quad0 * 2 + 48;
                    sfr_0[24] = ((srow_24 == scol_24) ? 1.0f : 0.0f);
                    int srow_25 = row_top0;
                    int scol_25 = lane_quad0 * 2 + 49;
                    sfr_0[25] = ((srow_25 == scol_25) ? 1.0f : 0.0f);
                    int srow_26 = row_top0 + 8;
                    int scol_26 = lane_quad0 * 2 + 48;
                    sfr_0[26] = ((srow_26 == scol_26) ? 1.0f : 0.0f);
                    int srow_27 = row_top0 + 8;
                    int scol_27 = lane_quad0 * 2 + 49;
                    sfr_0[27] = ((srow_27 == scol_27) ? 1.0f : 0.0f);
                    int srow_28 = row_top0;
                    int scol_28 = lane_quad0 * 2 + 56;
                    sfr_0[28] = ((srow_28 == scol_28) ? 1.0f : 0.0f);
                    int srow_29 = row_top0;
                    int scol_29 = lane_quad0 * 2 + 57;
                    sfr_0[29] = ((srow_29 == scol_29) ? 1.0f : 0.0f);
                    int srow_30 = row_top0 + 8;
                    int scol_30 = lane_quad0 * 2 + 56;
                    sfr_0[30] = ((srow_30 == scol_30) ? 1.0f : 0.0f);
                    int srow_31 = row_top0 + 8;
                    int scol_31 = lane_quad0 * 2 + 57;
                    sfr_0[31] = ((srow_31 == scol_31) ? 1.0f : 0.0f);
                    int ss_addr_0 = taddr + (unsigned int)rl16_0 + 0;
                    asm volatile(
                        "tcgen05.st.sync.aligned.16x256b.x8.b32"
                        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};"
                        :: "r"(ss_addr_0), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[0])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[1])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[2])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[3])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[4])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[5])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[6])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[7])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[8])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[9])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[10])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[11])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[12])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[13])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[14])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[15])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[16])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[17])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[18])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[19])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[20])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[21])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[22])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[23])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[24])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[25])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[26])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[27])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[28])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[29])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[30])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_0[31])));
                    alignas(8) float sfr_1[32];
                    int srow_32 = row_top0;
                    int scol_32 = lane_quad0 * 2 + 64;
                    sfr_1[0] = ((srow_32 == scol_32) ? 1.0f : 0.0f);
                    int srow_33 = row_top0;
                    int scol_33 = lane_quad0 * 2 + 65;
                    sfr_1[1] = ((srow_33 == scol_33) ? 1.0f : 0.0f);
                    int srow_34 = row_top0 + 8;
                    int scol_34 = lane_quad0 * 2 + 64;
                    sfr_1[2] = ((srow_34 == scol_34) ? 1.0f : 0.0f);
                    int srow_35 = row_top0 + 8;
                    int scol_35 = lane_quad0 * 2 + 65;
                    sfr_1[3] = ((srow_35 == scol_35) ? 1.0f : 0.0f);
                    int srow_36 = row_top0;
                    int scol_36 = lane_quad0 * 2 + 72;
                    sfr_1[4] = ((srow_36 == scol_36) ? 1.0f : 0.0f);
                    int srow_37 = row_top0;
                    int scol_37 = lane_quad0 * 2 + 73;
                    sfr_1[5] = ((srow_37 == scol_37) ? 1.0f : 0.0f);
                    int srow_38 = row_top0 + 8;
                    int scol_38 = lane_quad0 * 2 + 72;
                    sfr_1[6] = ((srow_38 == scol_38) ? 1.0f : 0.0f);
                    int srow_39 = row_top0 + 8;
                    int scol_39 = lane_quad0 * 2 + 73;
                    sfr_1[7] = ((srow_39 == scol_39) ? 1.0f : 0.0f);
                    int srow_40 = row_top0;
                    int scol_40 = lane_quad0 * 2 + 80;
                    sfr_1[8] = ((srow_40 == scol_40) ? 1.0f : 0.0f);
                    int srow_41 = row_top0;
                    int scol_41 = lane_quad0 * 2 + 81;
                    sfr_1[9] = ((srow_41 == scol_41) ? 1.0f : 0.0f);
                    int srow_42 = row_top0 + 8;
                    int scol_42 = lane_quad0 * 2 + 80;
                    sfr_1[10] = ((srow_42 == scol_42) ? 1.0f : 0.0f);
                    int srow_43 = row_top0 + 8;
                    int scol_43 = lane_quad0 * 2 + 81;
                    sfr_1[11] = ((srow_43 == scol_43) ? 1.0f : 0.0f);
                    int srow_44 = row_top0;
                    int scol_44 = lane_quad0 * 2 + 88;
                    sfr_1[12] = ((srow_44 == scol_44) ? 1.0f : 0.0f);
                    int srow_45 = row_top0;
                    int scol_45 = lane_quad0 * 2 + 89;
                    sfr_1[13] = ((srow_45 == scol_45) ? 1.0f : 0.0f);
                    int srow_46 = row_top0 + 8;
                    int scol_46 = lane_quad0 * 2 + 88;
                    sfr_1[14] = ((srow_46 == scol_46) ? 1.0f : 0.0f);
                    int srow_47 = row_top0 + 8;
                    int scol_47 = lane_quad0 * 2 + 89;
                    sfr_1[15] = ((srow_47 == scol_47) ? 1.0f : 0.0f);
                    int srow_48 = row_top0;
                    int scol_48 = lane_quad0 * 2 + 96;
                    sfr_1[16] = ((srow_48 == scol_48) ? 1.0f : 0.0f);
                    int srow_49 = row_top0;
                    int scol_49 = lane_quad0 * 2 + 97;
                    sfr_1[17] = ((srow_49 == scol_49) ? 1.0f : 0.0f);
                    int srow_50 = row_top0 + 8;
                    int scol_50 = lane_quad0 * 2 + 96;
                    sfr_1[18] = ((srow_50 == scol_50) ? 1.0f : 0.0f);
                    int srow_51 = row_top0 + 8;
                    int scol_51 = lane_quad0 * 2 + 97;
                    sfr_1[19] = ((srow_51 == scol_51) ? 1.0f : 0.0f);
                    int srow_52 = row_top0;
                    int scol_52 = lane_quad0 * 2 + 104;
                    sfr_1[20] = ((srow_52 == scol_52) ? 1.0f : 0.0f);
                    int srow_53 = row_top0;
                    int scol_53 = lane_quad0 * 2 + 105;
                    sfr_1[21] = ((srow_53 == scol_53) ? 1.0f : 0.0f);
                    int srow_54 = row_top0 + 8;
                    int scol_54 = lane_quad0 * 2 + 104;
                    sfr_1[22] = ((srow_54 == scol_54) ? 1.0f : 0.0f);
                    int srow_55 = row_top0 + 8;
                    int scol_55 = lane_quad0 * 2 + 105;
                    sfr_1[23] = ((srow_55 == scol_55) ? 1.0f : 0.0f);
                    int srow_56 = row_top0;
                    int scol_56 = lane_quad0 * 2 + 112;
                    sfr_1[24] = ((srow_56 == scol_56) ? 1.0f : 0.0f);
                    int srow_57 = row_top0;
                    int scol_57 = lane_quad0 * 2 + 113;
                    sfr_1[25] = ((srow_57 == scol_57) ? 1.0f : 0.0f);
                    int srow_58 = row_top0 + 8;
                    int scol_58 = lane_quad0 * 2 + 112;
                    sfr_1[26] = ((srow_58 == scol_58) ? 1.0f : 0.0f);
                    int srow_59 = row_top0 + 8;
                    int scol_59 = lane_quad0 * 2 + 113;
                    sfr_1[27] = ((srow_59 == scol_59) ? 1.0f : 0.0f);
                    int srow_60 = row_top0;
                    int scol_60 = lane_quad0 * 2 + 120;
                    sfr_1[28] = ((srow_60 == scol_60) ? 1.0f : 0.0f);
                    int srow_61 = row_top0;
                    int scol_61 = lane_quad0 * 2 + 121;
                    sfr_1[29] = ((srow_61 == scol_61) ? 1.0f : 0.0f);
                    int srow_62 = row_top0 + 8;
                    int scol_62 = lane_quad0 * 2 + 120;
                    sfr_1[30] = ((srow_62 == scol_62) ? 1.0f : 0.0f);
                    int srow_63 = row_top0 + 8;
                    int scol_63 = lane_quad0 * 2 + 121;
                    sfr_1[31] = ((srow_63 == scol_63) ? 1.0f : 0.0f);
                    int ss_addr_1 = taddr + (unsigned int)rl16_0 + 64;
                    asm volatile(
                        "tcgen05.st.sync.aligned.16x256b.x8.b32"
                        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};"
                        :: "r"(ss_addr_1), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[0])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[1])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[2])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[3])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[4])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[5])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[6])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[7])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[8])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[9])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[10])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[11])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[12])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[13])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[14])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[15])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[16])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[17])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[18])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[19])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[20])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[21])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[22])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[23])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[24])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[25])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[26])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[27])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[28])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[29])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[30])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_1[31])));
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    int sblk0 = cstart_1 / num_hh;
                    int scb0 = cstart_1 - sblk0 * num_hh;
                    #pragma unroll 1
                    for (int c0 = 0; c0 < nch_1; c0++) {
                        int shead0 = ((c0 == 0 || scb0 == 0) ? 1 : 0);
                        int slast0 = ((scb0 == num_hh - 1 || c0 == nch_1 - 1) ? 1 : 0);
                        int svt0 = tokend_1 - (start_tok_1 + sblk0 * 64);
                        svt0 = ((svt0 > 64) ? 64 : ((svt0 < 0) ? 0 : svt0));
                        mbarrier_wait(gate_full_addr + (g_cur0) * 8, _phase_gate_full);
                        int sgb0 = g_cur0 * 64;
                        float scs63 = smem_cs[sgb0 + 63];
                        float sgam = approx_exp2(scs63);
                        if (c0 > 0) {
                            mbarrier_wait(zstate_lo_full_addr, _phase_zstate_lo_full_0);
                            _phase_zstate_lo_full_0 ^= 1;
                        }
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        alignas(8) float s1a_0[32];
                        alignas(8) float s1b_0[32];
                        int s1_s_0 = taddr + (unsigned int)rl16_0 + 0;
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[1])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[2])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[3])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[5])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[6])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[7])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[8])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[9])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[10])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[11])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[12])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[13])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[14])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[15])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[16])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[17])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[18])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[19])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[20])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[21])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[22])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[23])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[24])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[25])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[26])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[27])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[28])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[29])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[30])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[31]))
                            : "r"(s1_s_0));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[1])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[2])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[3])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[5])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[6])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[7])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[8])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[9])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[10])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[11])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[12])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[13])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[14])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[15])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[16])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[17])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[18])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[19])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[20])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[21])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[22])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[23])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[24])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[25])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[26])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[27])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[28])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[29])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[30])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[31]))
                            : "r"(s1_s_0 + 64));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        alignas(8) unsigned int s1ab_0[16];
                        alignas(8) unsigned int s1bb_0[16];
                        #pragma unroll
                        for (int _lp = 0; _lp < 16; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(s1a_0[_lp*2 + 0], s1a_0[_lp*2+1 + 0]));
                            s1ab_0[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 16; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(s1b_0[_lp*2 + 0], s1b_0[_lp*2+1 + 0]));
                            s1bb_0[_lp] = *(uint32_t*)&_bf2;
                        }
                        int s1_i_0 = taddr + (unsigned int)rl16_0 + 192;
                        asm volatile(
                            "tcgen05.st.sync.aligned.16x128b.x8.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                            :: "r"(s1_i_0), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_0[0])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_0[1])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_0[2])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_0[3])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_0[4])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_0[5])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_0[6])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_0[7])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_0[8])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_0[9])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_0[10])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_0[11])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_0[12])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_0[13])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_0[14])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_0[15])));
                        asm volatile(
                            "tcgen05.st.sync.aligned.16x128b.x8.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                            :: "r"(s1_i_0 + 32), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_0[0])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_0[1])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_0[2])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_0[3])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_0[4])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_0[5])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_0[6])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_0[7])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_0[8])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_0[9])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_0[10])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_0[11])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_0[12])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_0[13])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_0[14])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_0[15])));
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        mbarrier_arrive(zimg_lo_ready_addr);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[1])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[2])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[3])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[5])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[6])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[7])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[8])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[9])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[10])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[11])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[12])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[13])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[14])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[15])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[16])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[17])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[18])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[19])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[20])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[21])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[22])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[23])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[24])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[25])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[26])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[27])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[28])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[29])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[30])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_0[31]))
                            : "r"(s1_s_0));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[1])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[2])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[3])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[5])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[6])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[7])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[8])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[9])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[10])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[11])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[12])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[13])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[14])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[15])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[16])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[17])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[18])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[19])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[20])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[21])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[22])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[23])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[24])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[25])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[26])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[27])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[28])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[29])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[30])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_0[31]))
                            : "r"(s1_s_0 + 64));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        const float2 _scale2_23 = {sgam, sgam};
                        #pragma unroll
                        for (int _ls = 0; _ls < 16; _ls++)
                            mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(s1a_0)[_ls], _scale2_23);
                        const float2 _scale2_24 = {sgam, sgam};
                        #pragma unroll
                        for (int _ls = 0; _ls < 16; _ls++)
                            mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(s1b_0)[_ls], _scale2_24);
                        asm volatile(
                            "tcgen05.st.sync.aligned.16x256b.x8.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};"
                            :: "r"(s1_s_0), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[0])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[1])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[2])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[3])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[4])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[5])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[6])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[7])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[8])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[9])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[10])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[11])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[12])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[13])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[14])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[15])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[16])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[17])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[18])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[19])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[20])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[21])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[22])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[23])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[24])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[25])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[26])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[27])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[28])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[29])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[30])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_0[31])));
                        asm volatile(
                            "tcgen05.st.sync.aligned.16x256b.x8.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};"
                            :: "r"(s1_s_0 + 64), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[0])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[1])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[2])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[3])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[4])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[5])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[6])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[7])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[8])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[9])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[10])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[11])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[12])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[13])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[14])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[15])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[16])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[17])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[18])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[19])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[20])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[21])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[22])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[23])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[24])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[25])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[26])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[27])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[28])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[29])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[30])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_0[31])));
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        alignas(8) unsigned int sew[16];
                        #pragma unroll
                        for (int sk8 = 0; sk8 < 8; sk8++) {
                            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&sew[sk8 * 2])), "=r"(*reinterpret_cast<uint32_t*>(&sew[(sk8 * 2) + 1]))
                                : "r"(smem_ecs_addr + (unsigned int)((sgb0 + sk8 * 8 + lane_quad0 * 2) * 4)));
                        }
                        mbarrier_wait(zks_lo_full_addr, _phase_zks_lo_full_0);
                        _phase_zks_lo_full_0 ^= 1;
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        alignas(8) float s2_0[32];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&s2_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[1])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[2])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[3])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[5])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[6])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[7])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[8])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[9])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[10])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[11])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[12])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[13])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[14])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[15])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[16])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[17])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[18])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[19])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[20])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[21])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[22])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[23])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[24])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[25])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[26])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[27])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[28])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[29])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[30])), "=r"(*reinterpret_cast<uint32_t*>(&s2_0[31]))
                            : "r"(taddr + (unsigned int)rl16_0 + 384));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        #pragma unroll
                        for (int sp2_0 = 0; sp2_0 < 16; sp2_0++) {
                            float2 _f32x2_mul_a_25 = make_float2(s2_0[sp2_0 * 2], s2_0[sp2_0 * 2 + 1]);
                            float2 _f32x2_mul_b_26 = make_float2(__uint_as_float(sew[sp2_0 / 2 * 2]), __uint_as_float(sew[sp2_0 / 2 * 2 + 1]));
                            float2 ske_0;
                            asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ske_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_25), "l"(*(const unsigned long long*)&_f32x2_mul_b_26));
                            s2_0[sp2_0 * 2] = ske_0.x;
                            s2_0[sp2_0 * 2 + 1] = ske_0.y;
                        }
                        alignas(8) unsigned int s2b_0[16];
                        #pragma unroll
                        for (int _lp = 0; _lp < 16; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(s2_0[_lp*2 + 0], s2_0[_lp*2+1 + 0]));
                            s2b_0[_lp] = *(uint32_t*)&_bf2;
                        }
                        alignas(8) unsigned int s2y_0[16];
                        #pragma unroll
                        for (int sp3_0 = 0; sp3_0 < 16; sp3_0++) {
                            uint32_t syw_0;
                            asm volatile("sub.rn.bf16x2 %0, %1, %2;" : "=r"(syw_0) : "r"(0), "r"(s2b_0[sp3_0]));
                            s2y_0[sp3_0] = syw_0;
                        }
                        asm volatile(
                            "tcgen05.st.sync.aligned.16x128b.x8.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                            :: "r"(taddr + (unsigned int)rl16_0 + 192), "r"(*reinterpret_cast<const uint32_t*>(&s2y_0[0])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_0[1])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_0[2])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_0[3])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_0[4])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_0[5])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_0[6])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_0[7])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_0[8])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_0[9])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_0[10])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_0[11])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_0[12])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_0[13])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_0[14])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_0[15])));
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        mbarrier_arrive(zy_lo_ready_addr);
                        alignas(8) unsigned int sbw[16];
                        alignas(8) unsigned int sdw[16];
                        #pragma unroll
                        for (int sk83 = 0; sk83 < 8; sk83++) {
                            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&sbw[sk83 * 2])), "=r"(*reinterpret_cast<uint32_t*>(&sbw[(sk83 * 2) + 1]))
                                : "r"(smem_beta_addr + (unsigned int)((sgb0 + sk83 * 8 + lane_quad0 * 2) * 4)));
                            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&sdw[sk83 * 2])), "=r"(*reinterpret_cast<uint32_t*>(&sdw[(sk83 * 2) + 1]))
                                : "r"(smem_edec_addr + (unsigned int)((sgb0 + sk83 * 8 + lane_quad0 * 2) * 4)));
                        }
                        mbarrier_wait(zu_lo_full_addr, _phase_zu_lo_full_0);
                        _phase_zu_lo_full_0 ^= 1;
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        alignas(8) float su3_0[32];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&su3_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[1])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[2])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[3])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[5])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[6])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[7])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[8])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[9])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[10])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[11])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[12])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[13])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[14])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[15])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[16])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[17])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[18])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[19])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[20])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[21])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[22])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[23])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[24])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[25])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[26])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[27])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[28])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[29])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[30])), "=r"(*reinterpret_cast<uint32_t*>(&su3_0[31]))
                            : "r"(taddr + (unsigned int)rl16_0 + 384));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        #pragma unroll
                        for (int sp4_0 = 0; sp4_0 < 16; sp4_0++) {
                            float2 _f32x2_mul_a_27 = make_float2(su3_0[sp4_0 * 2], su3_0[sp4_0 * 2 + 1]);
                            float2 _f32x2_mul_b_28 = make_float2(__uint_as_float(sbw[sp4_0 / 2 * 2]), __uint_as_float(sbw[sp4_0 / 2 * 2 + 1]));
                            float2 sub2_0;
                            asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&sub2_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_27), "l"(*(const unsigned long long*)&_f32x2_mul_b_28));
                            su3_0[sp4_0 * 2] = sub2_0.x;
                            su3_0[sp4_0 * 2 + 1] = sub2_0.y;
                        }
                        alignas(8) unsigned int suib_0[16];
                        #pragma unroll
                        for (int _lp = 0; _lp < 16; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(su3_0[_lp*2 + 0], su3_0[_lp*2+1 + 0]));
                            suib_0[_lp] = *(uint32_t*)&_bf2;
                        }
                        asm volatile(
                            "tcgen05.st.sync.aligned.16x128b.x8.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                            :: "r"(taddr + (unsigned int)rl16_0 + 192), "r"(*reinterpret_cast<const uint32_t*>(&suib_0[0])), "r"(*reinterpret_cast<const uint32_t*>(&suib_0[1])), "r"(*reinterpret_cast<const uint32_t*>(&suib_0[2])), "r"(*reinterpret_cast<const uint32_t*>(&suib_0[3])), "r"(*reinterpret_cast<const uint32_t*>(&suib_0[4])), "r"(*reinterpret_cast<const uint32_t*>(&suib_0[5])), "r"(*reinterpret_cast<const uint32_t*>(&suib_0[6])), "r"(*reinterpret_cast<const uint32_t*>(&suib_0[7])), "r"(*reinterpret_cast<const uint32_t*>(&suib_0[8])), "r"(*reinterpret_cast<const uint32_t*>(&suib_0[9])), "r"(*reinterpret_cast<const uint32_t*>(&suib_0[10])), "r"(*reinterpret_cast<const uint32_t*>(&suib_0[11])), "r"(*reinterpret_cast<const uint32_t*>(&suib_0[12])), "r"(*reinterpret_cast<const uint32_t*>(&suib_0[13])), "r"(*reinterpret_cast<const uint32_t*>(&suib_0[14])), "r"(*reinterpret_cast<const uint32_t*>(&suib_0[15])));
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        mbarrier_arrive(zuimg_lo_ready_addr);
                        if (shead0 != 0) {
                            alignas(8) unsigned int sew5_0[16];
                            #pragma unroll
                            for (int sk85_0 = 0; sk85_0 < 8; sk85_0++) {
                                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&sew5_0[sk85_0 * 2])), "=r"(*reinterpret_cast<uint32_t*>(&sew5_0[(sk85_0 * 2) + 1]))
                                    : "r"(smem_ect_addr + (unsigned int)((sgb0 + sk85_0 * 8 + lane_quad0 * 2) * 4)));
                            }
                            mbarrier_wait(zqs_lo_full_addr, _phase_zqs_lo_full_0);
                            _phase_zqs_lo_full_0 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            alignas(8) float soq_0[32];
                            int sq_a_0 = taddr + (unsigned int)rl16_0 + 128;
                            asm volatile(
                                "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&soq_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[1])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[2])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[3])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[5])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[6])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[7])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[8])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[9])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[10])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[11])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[12])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[13])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[14])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[15])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[16])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[17])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[18])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[19])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[20])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[21])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[22])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[23])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[24])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[25])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[26])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[27])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[28])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[29])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[30])), "=r"(*reinterpret_cast<uint32_t*>(&soq_0[31]))
                                : "r"(sq_a_0));
                            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                            #pragma unroll
                            for (int sp7_0 = 0; sp7_0 < 16; sp7_0++) {
                                float2 _f32x2_mul_a_29 = make_float2(soq_0[sp7_0 * 2], soq_0[sp7_0 * 2 + 1]);
                                float2 _f32x2_mul_b_30 = make_float2(__uint_as_float(sew5_0[sp7_0 / 2 * 2]), __uint_as_float(sew5_0[sp7_0 / 2 * 2 + 1]));
                                float2 soq2_0;
                                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&soq2_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_29), "l"(*(const unsigned long long*)&_f32x2_mul_b_30));
                                soq_0[sp7_0 * 2] = soq2_0.x;
                                soq_0[sp7_0 * 2 + 1] = soq2_0.y;
                            }
                            if (svt0 < 64) {
                                #pragma unroll
                                for (int sj1w_0 = 0; sj1w_0 < 32; sj1w_0++) {
                                    int stcw_0 = sj1w_0 / 4 * 8 + lane_quad0 * 2 + (sj1w_0 & 1);
                                    soq_0[sj1w_0] = ((stcw_0 < svt0) ? soq_0[sj1w_0] : 0.0f);
                                }
                            }
                            asm volatile(
                                "tcgen05.st.sync.aligned.16x256b.x8.b32"
                                " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};"
                                :: "r"(sq_a_0), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[0])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[1])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[2])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[3])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[4])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[5])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[6])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[7])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[8])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[9])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[10])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[11])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[12])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[13])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[14])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[15])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[16])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[17])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[18])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[19])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[20])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[21])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[22])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[23])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[24])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[25])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[26])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[27])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[28])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[29])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[30])), "r"(*reinterpret_cast<const uint32_t*>(&soq_0[31])));
                            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                            asm volatile("tcgen05.fence::before_thread_sync;");
                            mbarrier_arrive(zqs_lo_scaled_addr);
                        }
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        alignas(8) float sw3_0[32];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[1])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[2])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[3])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[5])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[6])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[7])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[8])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[9])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[10])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[11])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[12])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[13])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[14])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[15])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[16])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[17])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[18])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[19])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[20])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[21])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[22])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[23])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[24])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[25])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[26])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[27])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[28])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[29])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[30])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_0[31]))
                            : "r"(taddr + (unsigned int)rl16_0 + 384));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        #pragma unroll
                        for (int sp5_0 = 0; sp5_0 < 16; sp5_0++) {
                            float2 _f32x2_mul_a_31 = make_float2(sw3_0[sp5_0 * 2], sw3_0[sp5_0 * 2 + 1]);
                            float2 _f32x2_mul_b_32 = make_float2(__uint_as_float(sbw[sp5_0 / 2 * 2]), __uint_as_float(sbw[sp5_0 / 2 * 2 + 1]));
                            float2 sdu1_0;
                            asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&sdu1_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_31), "l"(*(const unsigned long long*)&_f32x2_mul_b_32));
                            float2 _f32x2_mul_b_33 = make_float2(__uint_as_float(sdw[sp5_0 / 2 * 2]), __uint_as_float(sdw[sp5_0 / 2 * 2 + 1]));
                            float2 sdu2_0;
                            asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&sdu2_0) : "l"(*(const unsigned long long*)&sdu1_0), "l"(*(const unsigned long long*)&_f32x2_mul_b_33));
                            sw3_0[sp5_0 * 2] = sdu2_0.x;
                            sw3_0[sp5_0 * 2 + 1] = sdu2_0.y;
                        }
                        alignas(8) unsigned int sdub_0[16];
                        #pragma unroll
                        for (int _lp = 0; _lp < 16; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(sw3_0[_lp*2 + 0], sw3_0[_lp*2+1 + 0]));
                            sdub_0[_lp] = *(uint32_t*)&_bf2;
                        }
                        asm volatile(
                            "tcgen05.st.sync.aligned.16x128b.x8.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                            :: "r"(taddr + (unsigned int)rl16_0 + 384), "r"(*reinterpret_cast<const uint32_t*>(&sdub_0[0])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_0[1])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_0[2])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_0[3])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_0[4])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_0[5])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_0[6])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_0[7])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_0[8])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_0[9])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_0[10])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_0[11])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_0[12])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_0[13])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_0[14])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_0[15])));
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        mbarrier_arrive(zdu_lo_ready_addr);
                        if (slast0 != 0) {
                            mbarrier_wait(zo_full_addr, _phase_zo_full_0);
                            _phase_zo_full_0 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            alignas(8) float so_lo[32];
                            alignas(8) float so_hi[32];
                            asm volatile(
                                "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&so_lo[0])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[1])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[2])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[3])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[4])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[5])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[6])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[7])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[8])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[9])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[10])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[11])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[12])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[13])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[14])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[15])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[16])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[17])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[18])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[19])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[20])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[21])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[22])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[23])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[24])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[25])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[26])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[27])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[28])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[29])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[30])), "=r"(*reinterpret_cast<uint32_t*>(&so_lo[31]))
                                : "r"(taddr + (unsigned int)rl16_0 + 128));
                            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                            asm volatile("tcgen05.fence::before_thread_sync;");
                            mbarrier_arrive(zo_empty_addr);
                            mbarrier_wait(zc_stage_empty_addr, _phase_zc_stage_empty_0);
                            _phase_zc_stage_empty_0 ^= 1;
                            alignas(8) unsigned int soob_0[16];
                            #pragma unroll
                            for (int _lp = 0; _lp < 16; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(so_lo[_lp*2 + 0], so_lo[_lp*2+1 + 0]));
                                soob_0[_lp] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int stg_0 = 0; stg_0 < 4; stg_0++) {
                                int sv_base_0 = warp0 * 16 + (mtx0 & 1) * 8;
                                int stok_0 = stg_0 * 16 + mtx0 / 2 * 8 + row_in_mtx0;
                                unsigned int sc_st_0 = smem_c_addr + 0 + (unsigned int)(stok_0 * 128 + sv_base_0 * 2 ^ (stok_0 * 128 + sv_base_0 * 2 >> 7 & 7) << 4);
                                uint32_t _stmatrix_addr_34 = static_cast<uint32_t>((unsigned long long)sc_st_0);
                                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                                    :: "r"(_stmatrix_addr_34), "r"(*reinterpret_cast<const uint32_t*>(&soob_0[stg_0 * 4])), "r"(*reinterpret_cast<const uint32_t*>(&soob_0[stg_0 * 4 + 1])), "r"(*reinterpret_cast<const uint32_t*>(&soob_0[stg_0 * 4 + 2])), "r"(*reinterpret_cast<const uint32_t*>(&soob_0[stg_0 * 4 + 3]))
                                    : "memory");
                            }
                            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                            mbarrier_arrive(zc_stage_ready_addr);
                        }
                        mbarrier_arrive(gate_empty_cg0_addr + (g_cur0) * 8);
                        g_cur0 += 1;
                        if (g_cur0 == 4) { g_cur0 = 0; _phase_gate_full ^= 1; }
                        scb0 = scb0 + 1;
                        if (scb0 == num_hh) {
                            scb0 = 0;
                            sblk0 = sblk0 + 1;
                        }
                    }
                    long long sst0 = (long long)num_items * (long long)tcap * 4096ll + (long long)it0_1 * 24576ll;
                    mbarrier_wait(zstate_lo_full_addr, _phase_zstate_lo_full_0);
                    _phase_zstate_lo_full_0 ^= 1;
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    #pragma unroll
                    for (int half2 = 0; half2 < 2; half2++) {
                        int fs_addr = taddr + (unsigned int)rl16_0 + (unsigned int)(half2 * 64);
                        alignas(8) float fsr[32];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&fsr[0])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[1])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[2])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[3])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[4])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[5])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[6])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[7])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[8])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[9])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[10])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[11])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[12])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[13])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[14])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[15])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[16])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[17])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[18])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[19])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[20])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[21])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[22])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[23])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[24])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[25])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[26])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[27])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[28])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[29])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[30])), "=r"(*reinterpret_cast<uint32_t*>(&fsr[31]))
                            : "r"(fs_addr));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        #pragma unroll
                        for (int group2 = 0; group2 < 8; group2++) {
                            int j2_0 = row_top0;
                            long long w2_0 = sst0 + 8192ll + (long long)(half2 * 4096 + j2_0 * 32 + ((group2 ^ j2_0 & 7) << 2) + lane_quad0);
                            alignas(8) unsigned int hw2_0[1];
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2((fsr + group2 * 4)[_lp*2 + 0], (fsr + group2 * 4)[_lp*2+1 + 0]));
                                hw2_0[_lp] = *(uint32_t*)&_bf2;
                            }
                            alignas(8) float hf2_0[2];
                            #pragma unroll
                            for (int _pair = 0; _pair < 1; _pair++) {
                                (&hf2_0[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(hw2_0[_pair]) << 16);
                                (&hf2_0[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(hw2_0[_pair]) & 0xffff0000u);
                            }
                            hf2_0[0] = fsr[group2 * 4] - hf2_0[0];
                            hf2_0[1] = fsr[group2 * 4 + 1] - hf2_0[1];
                            alignas(8) unsigned int lw2_0[1];
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(hf2_0[_lp*2 + 0], hf2_0[_lp*2+1 + 0]));
                                lw2_0[_lp] = *(uint32_t*)&_bf2;
                            }
                            *(reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws) + w2_0) + (0)) = hw2_0[0];
                            *(reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws) + (w2_0 + 8192ll)) + (0)) = lw2_0[0];
                            int j2_1 = row_top0 + 8;
                            long long w2_1 = sst0 + 8192ll + (long long)(half2 * 4096 + j2_1 * 32 + ((group2 ^ j2_1 & 7) << 2) + lane_quad0);
                            alignas(8) unsigned int hw2_1[1];
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2((fsr + (group2 * 4 + 2))[_lp*2 + 0], (fsr + (group2 * 4 + 2))[_lp*2+1 + 0]));
                                hw2_1[_lp] = *(uint32_t*)&_bf2;
                            }
                            alignas(8) float hf2_1[2];
                            #pragma unroll
                            for (int _pair = 0; _pair < 1; _pair++) {
                                (&hf2_1[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(hw2_1[_pair]) << 16);
                                (&hf2_1[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(hw2_1[_pair]) & 0xffff0000u);
                            }
                            hf2_1[0] = fsr[group2 * 4 + 2] - hf2_1[0];
                            hf2_1[1] = fsr[group2 * 4 + 2 + 1] - hf2_1[1];
                            alignas(8) unsigned int lw2_1[1];
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(hf2_1[_lp*2 + 0], hf2_1[_lp*2+1 + 0]));
                                lw2_1[_lp] = *(uint32_t*)&_bf2;
                            }
                            *(reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws) + w2_1) + (0)) = hw2_1[0];
                            *(reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws) + (w2_1 + 8192ll)) + (0)) = lw2_1[0];
                        }
                    }
                    asm volatile("barrier.sync 2, 128;" ::: "memory");
                    if (warp0 == 0 && lane == 0) {
                        __threadfence();
                        asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (num_items * tcap * 4096 + num_items * 24576 + (int)it0_1))), "r"(static_cast<unsigned int>(1)) : "memory");
                    }
                    asm volatile("tcgen05.fence::before_thread_sync;");
                }
            }
            asm volatile("barrier.arrive 7, 256;" ::: "memory");
            asm volatile("barrier.arrive 6, 288;" ::: "memory");
            // The issuer releases both producer rings asynchronously. Slots
            // before the next write cursor use the opposite empty parity.
            #pragma unroll 1
            for (unsigned int s = 0; s < 3; ++s) {
                mbarrier_wait(tinv_empty_addr + s * 8, _phase_tinv_empty ^ (s < tinv_cur0));
                mbarrier_wait(a_empty_addr + s * 8, _phase_a_empty ^ (s < a_cur0));
            }
        }
    }
    // ---- Role: cg1 ----
    if (warp >= 4 && warp <= 7) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
        { // cg1_main
            int warp_id_in_role_1 = warp - 4;
            int warp1 = warp_id_in_role_1;
            int row_base1 = warp1 * 32 << 16;
            int lane_quad1 = lane & 3;
            int lane_row1 = lane / 4;
            int row_top1 = warp1 * 16 + lane_row1;
            int mtx1 = lane / 8;
            int row_in_mtx1 = lane & 7;
            unsigned int g_cur1 = 0;
            unsigned int v_cur1 = 0;
            if (warp1 == 0 && lane == 0) {
                int zp_lo = (int)bid;
                int zp_hi = num_items;
                int zp_k = 0;
                if (zp_lo < zp_hi) {
                    zp_k = items[zp_lo * 4 + 1] >> 30 & 1;
                }
                smem_zx[0] = zp_k;
                smem_zx[1] = items[num_items * 4 + num_seqs + 2 + 0];
                smem_zx[2] = items[num_items * 4 + num_seqs + 2 + 0 + 3];
            }
            asm volatile("barrier.sync 3, 384;" ::: "memory");
            int zk1 = ((((smem_scan[0] == 0) ? (unsigned int)bid : (unsigned int)num_items) < (unsigned int)num_items) ? smem_zx[0] : 0);
            unsigned int _phase_gate_full_1 = 0;
            unsigned int _phase_state_full_0 = 0;
            unsigned int _phase_v_full = 0;
            unsigned int _phase_ks_full_0 = 0;
            unsigned int _phase_u_full_0 = 0;
            unsigned int _phase_qs_full_0 = 0;
            unsigned int _phase_o_full_0 = 0;
            unsigned int _phase_o_stage_empty_0 = 1;
            #pragma unroll 1
            for (unsigned int it1 = ((smem_scan[0] == 0) ? (unsigned int)bid : (unsigned int)num_items); it1 < num_items; it1 += num_bids) {
                int w1 = 0;
                int xh_2 = 0;
                int seq_2 = items[(int)it1 * 4];
                int head_2 = items[(int)it1 * 4 + 1];
                head_2 = head_2 & 65535;
                int cut_2 = items[(int)it1 * 4 + 2];
                int span_2 = items[(int)it1 * 4 + 3];
                int rs_2 = cu_seqlens[seq_2];
                int re_2 = cu_seqlens[seq_2 + 1];
                int start_2 = ((rs_2 < 0) ? 0 : ((rs_2 > total_tokens) ? total_tokens : rs_2));
                int end_2 = ((re_2 < start_2) ? start_2 : ((re_2 > total_tokens) ? total_tokens : re_2));
                int tok0_2 = start_2 + cut_2 * 64;
                int tokend_2 = start_2 + (cut_2 + span_2) * 64;
                tokend_2 = ((end_2 < tokend_2) ? end_2 : tokend_2);
                int start_tok_2 = tok0_2;
                int cstart_2 = 0;
                int abs0_2 = cut_2 * num_hh;
                int nch_2 = span_2 * num_hh;
                int nch_v_2 = ((tokend_2 - tok0_2) * num_hh + 63) / 64;
                nch_v_2 = ((tokend_2 <= tok0_2) ? 0 : nch_v_2);
                nch_2 = ((nch_v_2 < nch_2) ? nch_v_2 : nch_2);
                int wstart_2 = 0;
                int owns_end_2 = ((tokend_2 >= end_2) ? 1 : 0);
                long long head_off1 = (long long)seq_2 * state_stride_slot + (long long)head_2 * 8192ll;
                int seed_init1 = ((abs0_2 == 0 && (flags & 1) != 0) ? 1 : 0);
                if (zk1 != 0) {
                    seed_init1 = 0;
                }
                #pragma unroll
                for (int half = 0; half < 2; half++) {
                    alignas(8) float frag[32];
                    frag[0] = 0.0f;
                    frag[1] = 0.0f;
                    frag[2] = 0.0f;
                    frag[3] = 0.0f;
                    frag[4] = 0.0f;
                    frag[5] = 0.0f;
                    frag[6] = 0.0f;
                    frag[7] = 0.0f;
                    frag[8] = 0.0f;
                    frag[9] = 0.0f;
                    frag[10] = 0.0f;
                    frag[11] = 0.0f;
                    frag[12] = 0.0f;
                    frag[13] = 0.0f;
                    frag[14] = 0.0f;
                    frag[15] = 0.0f;
                    frag[16] = 0.0f;
                    frag[17] = 0.0f;
                    frag[18] = 0.0f;
                    frag[19] = 0.0f;
                    frag[20] = 0.0f;
                    frag[21] = 0.0f;
                    frag[22] = 0.0f;
                    frag[23] = 0.0f;
                    frag[24] = 0.0f;
                    frag[25] = 0.0f;
                    frag[26] = 0.0f;
                    frag[27] = 0.0f;
                    frag[28] = 0.0f;
                    frag[29] = 0.0f;
                    frag[30] = 0.0f;
                    frag[31] = 0.0f;
                    if (seed_init1 != 0) {
                        long long base_top = head_off1 + (long long)row_top1 * 128ll;
                        long long base_bot = base_top + 1024ll;
                        #pragma unroll
                        for (int group = 0; group < 8; group++) {
                            int col_pair = half * 64 + group * 8 + lane_quad1 * 2;
                            {
                                float2 _v2_0 = *reinterpret_cast<const float2*>(initial_state + base_top + (long long)col_pair);
                                frag[group * 4] = _v2_0.x;
                                frag[group * 4 + 1] = _v2_0.y;
                            }
                            {
                                float2 _v2_1 = *reinterpret_cast<const float2*>(initial_state + base_bot + (long long)col_pair);
                                frag[group * 4 + 2] = _v2_1.x;
                                frag[group * 4 + 2 + 1] = _v2_1.y;
                            }
                        }
                    }
                    int seed_addr = taddr + (unsigned int)row_base1 + (unsigned int)(half * 64);
                    asm volatile(
                        "tcgen05.st.sync.aligned.16x256b.x8.b32"
                        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};"
                        :: "r"(seed_addr), "r"(*reinterpret_cast<const uint32_t*>(&frag[0])), "r"(*reinterpret_cast<const uint32_t*>(&frag[1])), "r"(*reinterpret_cast<const uint32_t*>(&frag[2])), "r"(*reinterpret_cast<const uint32_t*>(&frag[3])), "r"(*reinterpret_cast<const uint32_t*>(&frag[4])), "r"(*reinterpret_cast<const uint32_t*>(&frag[5])), "r"(*reinterpret_cast<const uint32_t*>(&frag[6])), "r"(*reinterpret_cast<const uint32_t*>(&frag[7])), "r"(*reinterpret_cast<const uint32_t*>(&frag[8])), "r"(*reinterpret_cast<const uint32_t*>(&frag[9])), "r"(*reinterpret_cast<const uint32_t*>(&frag[10])), "r"(*reinterpret_cast<const uint32_t*>(&frag[11])), "r"(*reinterpret_cast<const uint32_t*>(&frag[12])), "r"(*reinterpret_cast<const uint32_t*>(&frag[13])), "r"(*reinterpret_cast<const uint32_t*>(&frag[14])), "r"(*reinterpret_cast<const uint32_t*>(&frag[15])), "r"(*reinterpret_cast<const uint32_t*>(&frag[16])), "r"(*reinterpret_cast<const uint32_t*>(&frag[17])), "r"(*reinterpret_cast<const uint32_t*>(&frag[18])), "r"(*reinterpret_cast<const uint32_t*>(&frag[19])), "r"(*reinterpret_cast<const uint32_t*>(&frag[20])), "r"(*reinterpret_cast<const uint32_t*>(&frag[21])), "r"(*reinterpret_cast<const uint32_t*>(&frag[22])), "r"(*reinterpret_cast<const uint32_t*>(&frag[23])), "r"(*reinterpret_cast<const uint32_t*>(&frag[24])), "r"(*reinterpret_cast<const uint32_t*>(&frag[25])), "r"(*reinterpret_cast<const uint32_t*>(&frag[26])), "r"(*reinterpret_cast<const uint32_t*>(&frag[27])), "r"(*reinterpret_cast<const uint32_t*>(&frag[28])), "r"(*reinterpret_cast<const uint32_t*>(&frag[29])), "r"(*reinterpret_cast<const uint32_t*>(&frag[30])), "r"(*reinterpret_cast<const uint32_t*>(&frag[31])));
                }
                asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                int blk1c = cstart_2 / num_hh;
                int cb1c = cstart_2 - blk1c * num_hh;
                #pragma unroll 1
                for (int c1 = 0; c1 < nch_2; c1++) {
                    int blk1 = blk1c;
                    int cb1 = cb1c;
                    int is_head1 = ((c1 == 0 || cb1 == 0) ? 1 : 0);
                    int last_in_blk1 = ((cb1 == num_hh - 1 || c1 == nch_2 - 1) ? 1 : 0);
                    int write1 = ((blk1 * num_hh >= wstart_2) ? 1 : 0);
                    int tok0_blk1 = start_tok_2 + blk1 * 64;
                    int vt1 = tokend_2 - tok0_blk1;
                    vt1 = ((vt1 > 64) ? 64 : ((vt1 < 0) ? 0 : vt1));
                    int vr1 = vt1 * num_hh - cb1 * 64;
                    vr1 = ((vr1 > 64) ? 64 : ((vr1 < 0) ? 0 : vr1));
                    mbarrier_wait(gate_full_addr + (g_cur1) * 8, _phase_gate_full_1);
                    int gbase1 = g_cur1 * 64;
                    float cs63 = smem_cs[gbase1 + 63];
                    if (c1 > 0) {
                        mbarrier_wait(state_full_addr, _phase_state_full_0);
                        _phase_state_full_0 ^= 1;
                    }
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int st_addr0 = taddr + (unsigned int)row_base1;
                    int st_addr1 = st_addr0 + 64;
                    alignas(8) float s0[32];
                    alignas(8) float s1[32];
                    asm volatile(
                        "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&s0[0])), "=r"(*reinterpret_cast<uint32_t*>(&s0[1])), "=r"(*reinterpret_cast<uint32_t*>(&s0[2])), "=r"(*reinterpret_cast<uint32_t*>(&s0[3])), "=r"(*reinterpret_cast<uint32_t*>(&s0[4])), "=r"(*reinterpret_cast<uint32_t*>(&s0[5])), "=r"(*reinterpret_cast<uint32_t*>(&s0[6])), "=r"(*reinterpret_cast<uint32_t*>(&s0[7])), "=r"(*reinterpret_cast<uint32_t*>(&s0[8])), "=r"(*reinterpret_cast<uint32_t*>(&s0[9])), "=r"(*reinterpret_cast<uint32_t*>(&s0[10])), "=r"(*reinterpret_cast<uint32_t*>(&s0[11])), "=r"(*reinterpret_cast<uint32_t*>(&s0[12])), "=r"(*reinterpret_cast<uint32_t*>(&s0[13])), "=r"(*reinterpret_cast<uint32_t*>(&s0[14])), "=r"(*reinterpret_cast<uint32_t*>(&s0[15])), "=r"(*reinterpret_cast<uint32_t*>(&s0[16])), "=r"(*reinterpret_cast<uint32_t*>(&s0[17])), "=r"(*reinterpret_cast<uint32_t*>(&s0[18])), "=r"(*reinterpret_cast<uint32_t*>(&s0[19])), "=r"(*reinterpret_cast<uint32_t*>(&s0[20])), "=r"(*reinterpret_cast<uint32_t*>(&s0[21])), "=r"(*reinterpret_cast<uint32_t*>(&s0[22])), "=r"(*reinterpret_cast<uint32_t*>(&s0[23])), "=r"(*reinterpret_cast<uint32_t*>(&s0[24])), "=r"(*reinterpret_cast<uint32_t*>(&s0[25])), "=r"(*reinterpret_cast<uint32_t*>(&s0[26])), "=r"(*reinterpret_cast<uint32_t*>(&s0[27])), "=r"(*reinterpret_cast<uint32_t*>(&s0[28])), "=r"(*reinterpret_cast<uint32_t*>(&s0[29])), "=r"(*reinterpret_cast<uint32_t*>(&s0[30])), "=r"(*reinterpret_cast<uint32_t*>(&s0[31]))
                        : "r"(st_addr0));
                    asm volatile(
                        "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&s1[0])), "=r"(*reinterpret_cast<uint32_t*>(&s1[1])), "=r"(*reinterpret_cast<uint32_t*>(&s1[2])), "=r"(*reinterpret_cast<uint32_t*>(&s1[3])), "=r"(*reinterpret_cast<uint32_t*>(&s1[4])), "=r"(*reinterpret_cast<uint32_t*>(&s1[5])), "=r"(*reinterpret_cast<uint32_t*>(&s1[6])), "=r"(*reinterpret_cast<uint32_t*>(&s1[7])), "=r"(*reinterpret_cast<uint32_t*>(&s1[8])), "=r"(*reinterpret_cast<uint32_t*>(&s1[9])), "=r"(*reinterpret_cast<uint32_t*>(&s1[10])), "=r"(*reinterpret_cast<uint32_t*>(&s1[11])), "=r"(*reinterpret_cast<uint32_t*>(&s1[12])), "=r"(*reinterpret_cast<uint32_t*>(&s1[13])), "=r"(*reinterpret_cast<uint32_t*>(&s1[14])), "=r"(*reinterpret_cast<uint32_t*>(&s1[15])), "=r"(*reinterpret_cast<uint32_t*>(&s1[16])), "=r"(*reinterpret_cast<uint32_t*>(&s1[17])), "=r"(*reinterpret_cast<uint32_t*>(&s1[18])), "=r"(*reinterpret_cast<uint32_t*>(&s1[19])), "=r"(*reinterpret_cast<uint32_t*>(&s1[20])), "=r"(*reinterpret_cast<uint32_t*>(&s1[21])), "=r"(*reinterpret_cast<uint32_t*>(&s1[22])), "=r"(*reinterpret_cast<uint32_t*>(&s1[23])), "=r"(*reinterpret_cast<uint32_t*>(&s1[24])), "=r"(*reinterpret_cast<uint32_t*>(&s1[25])), "=r"(*reinterpret_cast<uint32_t*>(&s1[26])), "=r"(*reinterpret_cast<uint32_t*>(&s1[27])), "=r"(*reinterpret_cast<uint32_t*>(&s1[28])), "=r"(*reinterpret_cast<uint32_t*>(&s1[29])), "=r"(*reinterpret_cast<uint32_t*>(&s1[30])), "=r"(*reinterpret_cast<uint32_t*>(&s1[31]))
                        : "r"(st_addr1));
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    alignas(8) unsigned int s0b[16];
                    alignas(8) unsigned int s1b[16];
                    #pragma unroll
                    for (int _lp = 0; _lp < 16; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(s0[_lp*2 + 0], s0[_lp*2+1 + 0]));
                        s0b[_lp] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 16; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(s1[_lp*2 + 0], s1[_lp*2+1 + 0]));
                        s1b[_lp] = *(uint32_t*)&_bf2;
                    }
                    int img_addr0 = taddr + 192 + (unsigned int)row_base1;
                    int img_addr1 = img_addr0 + 32;
                    asm volatile(
                        "tcgen05.st.sync.aligned.16x128b.x8.b32"
                        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                        :: "r"(img_addr0), "r"(*reinterpret_cast<const uint32_t*>(&s0b[0])), "r"(*reinterpret_cast<const uint32_t*>(&s0b[1])), "r"(*reinterpret_cast<const uint32_t*>(&s0b[2])), "r"(*reinterpret_cast<const uint32_t*>(&s0b[3])), "r"(*reinterpret_cast<const uint32_t*>(&s0b[4])), "r"(*reinterpret_cast<const uint32_t*>(&s0b[5])), "r"(*reinterpret_cast<const uint32_t*>(&s0b[6])), "r"(*reinterpret_cast<const uint32_t*>(&s0b[7])), "r"(*reinterpret_cast<const uint32_t*>(&s0b[8])), "r"(*reinterpret_cast<const uint32_t*>(&s0b[9])), "r"(*reinterpret_cast<const uint32_t*>(&s0b[10])), "r"(*reinterpret_cast<const uint32_t*>(&s0b[11])), "r"(*reinterpret_cast<const uint32_t*>(&s0b[12])), "r"(*reinterpret_cast<const uint32_t*>(&s0b[13])), "r"(*reinterpret_cast<const uint32_t*>(&s0b[14])), "r"(*reinterpret_cast<const uint32_t*>(&s0b[15])));
                    asm volatile(
                        "tcgen05.st.sync.aligned.16x128b.x8.b32"
                        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                        :: "r"(img_addr1), "r"(*reinterpret_cast<const uint32_t*>(&s1b[0])), "r"(*reinterpret_cast<const uint32_t*>(&s1b[1])), "r"(*reinterpret_cast<const uint32_t*>(&s1b[2])), "r"(*reinterpret_cast<const uint32_t*>(&s1b[3])), "r"(*reinterpret_cast<const uint32_t*>(&s1b[4])), "r"(*reinterpret_cast<const uint32_t*>(&s1b[5])), "r"(*reinterpret_cast<const uint32_t*>(&s1b[6])), "r"(*reinterpret_cast<const uint32_t*>(&s1b[7])), "r"(*reinterpret_cast<const uint32_t*>(&s1b[8])), "r"(*reinterpret_cast<const uint32_t*>(&s1b[9])), "r"(*reinterpret_cast<const uint32_t*>(&s1b[10])), "r"(*reinterpret_cast<const uint32_t*>(&s1b[11])), "r"(*reinterpret_cast<const uint32_t*>(&s1b[12])), "r"(*reinterpret_cast<const uint32_t*>(&s1b[13])), "r"(*reinterpret_cast<const uint32_t*>(&s1b[14])), "r"(*reinterpret_cast<const uint32_t*>(&s1b[15])));
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    mbarrier_arrive(img_ready_addr);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    asm volatile(
                        "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&s0[0])), "=r"(*reinterpret_cast<uint32_t*>(&s0[1])), "=r"(*reinterpret_cast<uint32_t*>(&s0[2])), "=r"(*reinterpret_cast<uint32_t*>(&s0[3])), "=r"(*reinterpret_cast<uint32_t*>(&s0[4])), "=r"(*reinterpret_cast<uint32_t*>(&s0[5])), "=r"(*reinterpret_cast<uint32_t*>(&s0[6])), "=r"(*reinterpret_cast<uint32_t*>(&s0[7])), "=r"(*reinterpret_cast<uint32_t*>(&s0[8])), "=r"(*reinterpret_cast<uint32_t*>(&s0[9])), "=r"(*reinterpret_cast<uint32_t*>(&s0[10])), "=r"(*reinterpret_cast<uint32_t*>(&s0[11])), "=r"(*reinterpret_cast<uint32_t*>(&s0[12])), "=r"(*reinterpret_cast<uint32_t*>(&s0[13])), "=r"(*reinterpret_cast<uint32_t*>(&s0[14])), "=r"(*reinterpret_cast<uint32_t*>(&s0[15])), "=r"(*reinterpret_cast<uint32_t*>(&s0[16])), "=r"(*reinterpret_cast<uint32_t*>(&s0[17])), "=r"(*reinterpret_cast<uint32_t*>(&s0[18])), "=r"(*reinterpret_cast<uint32_t*>(&s0[19])), "=r"(*reinterpret_cast<uint32_t*>(&s0[20])), "=r"(*reinterpret_cast<uint32_t*>(&s0[21])), "=r"(*reinterpret_cast<uint32_t*>(&s0[22])), "=r"(*reinterpret_cast<uint32_t*>(&s0[23])), "=r"(*reinterpret_cast<uint32_t*>(&s0[24])), "=r"(*reinterpret_cast<uint32_t*>(&s0[25])), "=r"(*reinterpret_cast<uint32_t*>(&s0[26])), "=r"(*reinterpret_cast<uint32_t*>(&s0[27])), "=r"(*reinterpret_cast<uint32_t*>(&s0[28])), "=r"(*reinterpret_cast<uint32_t*>(&s0[29])), "=r"(*reinterpret_cast<uint32_t*>(&s0[30])), "=r"(*reinterpret_cast<uint32_t*>(&s0[31]))
                        : "r"(st_addr0));
                    asm volatile(
                        "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&s1[0])), "=r"(*reinterpret_cast<uint32_t*>(&s1[1])), "=r"(*reinterpret_cast<uint32_t*>(&s1[2])), "=r"(*reinterpret_cast<uint32_t*>(&s1[3])), "=r"(*reinterpret_cast<uint32_t*>(&s1[4])), "=r"(*reinterpret_cast<uint32_t*>(&s1[5])), "=r"(*reinterpret_cast<uint32_t*>(&s1[6])), "=r"(*reinterpret_cast<uint32_t*>(&s1[7])), "=r"(*reinterpret_cast<uint32_t*>(&s1[8])), "=r"(*reinterpret_cast<uint32_t*>(&s1[9])), "=r"(*reinterpret_cast<uint32_t*>(&s1[10])), "=r"(*reinterpret_cast<uint32_t*>(&s1[11])), "=r"(*reinterpret_cast<uint32_t*>(&s1[12])), "=r"(*reinterpret_cast<uint32_t*>(&s1[13])), "=r"(*reinterpret_cast<uint32_t*>(&s1[14])), "=r"(*reinterpret_cast<uint32_t*>(&s1[15])), "=r"(*reinterpret_cast<uint32_t*>(&s1[16])), "=r"(*reinterpret_cast<uint32_t*>(&s1[17])), "=r"(*reinterpret_cast<uint32_t*>(&s1[18])), "=r"(*reinterpret_cast<uint32_t*>(&s1[19])), "=r"(*reinterpret_cast<uint32_t*>(&s1[20])), "=r"(*reinterpret_cast<uint32_t*>(&s1[21])), "=r"(*reinterpret_cast<uint32_t*>(&s1[22])), "=r"(*reinterpret_cast<uint32_t*>(&s1[23])), "=r"(*reinterpret_cast<uint32_t*>(&s1[24])), "=r"(*reinterpret_cast<uint32_t*>(&s1[25])), "=r"(*reinterpret_cast<uint32_t*>(&s1[26])), "=r"(*reinterpret_cast<uint32_t*>(&s1[27])), "=r"(*reinterpret_cast<uint32_t*>(&s1[28])), "=r"(*reinterpret_cast<uint32_t*>(&s1[29])), "=r"(*reinterpret_cast<uint32_t*>(&s1[30])), "=r"(*reinterpret_cast<uint32_t*>(&s1[31]))
                        : "r"(st_addr1));
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    float gamma1 = approx_exp2(cs63);
                    const float2 _scale2_2 = {gamma1, gamma1};
                    #pragma unroll
                    for (int _ls = 0; _ls < 16; _ls++)
                        mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(s0)[_ls], _scale2_2);
                    const float2 _scale2_3 = {gamma1, gamma1};
                    #pragma unroll
                    for (int _ls = 0; _ls < 16; _ls++)
                        mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(s1)[_ls], _scale2_3);
                    asm volatile(
                        "tcgen05.st.sync.aligned.16x256b.x8.b32"
                        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};"
                        :: "r"(st_addr0), "r"(*reinterpret_cast<const uint32_t*>(&s0[0])), "r"(*reinterpret_cast<const uint32_t*>(&s0[1])), "r"(*reinterpret_cast<const uint32_t*>(&s0[2])), "r"(*reinterpret_cast<const uint32_t*>(&s0[3])), "r"(*reinterpret_cast<const uint32_t*>(&s0[4])), "r"(*reinterpret_cast<const uint32_t*>(&s0[5])), "r"(*reinterpret_cast<const uint32_t*>(&s0[6])), "r"(*reinterpret_cast<const uint32_t*>(&s0[7])), "r"(*reinterpret_cast<const uint32_t*>(&s0[8])), "r"(*reinterpret_cast<const uint32_t*>(&s0[9])), "r"(*reinterpret_cast<const uint32_t*>(&s0[10])), "r"(*reinterpret_cast<const uint32_t*>(&s0[11])), "r"(*reinterpret_cast<const uint32_t*>(&s0[12])), "r"(*reinterpret_cast<const uint32_t*>(&s0[13])), "r"(*reinterpret_cast<const uint32_t*>(&s0[14])), "r"(*reinterpret_cast<const uint32_t*>(&s0[15])), "r"(*reinterpret_cast<const uint32_t*>(&s0[16])), "r"(*reinterpret_cast<const uint32_t*>(&s0[17])), "r"(*reinterpret_cast<const uint32_t*>(&s0[18])), "r"(*reinterpret_cast<const uint32_t*>(&s0[19])), "r"(*reinterpret_cast<const uint32_t*>(&s0[20])), "r"(*reinterpret_cast<const uint32_t*>(&s0[21])), "r"(*reinterpret_cast<const uint32_t*>(&s0[22])), "r"(*reinterpret_cast<const uint32_t*>(&s0[23])), "r"(*reinterpret_cast<const uint32_t*>(&s0[24])), "r"(*reinterpret_cast<const uint32_t*>(&s0[25])), "r"(*reinterpret_cast<const uint32_t*>(&s0[26])), "r"(*reinterpret_cast<const uint32_t*>(&s0[27])), "r"(*reinterpret_cast<const uint32_t*>(&s0[28])), "r"(*reinterpret_cast<const uint32_t*>(&s0[29])), "r"(*reinterpret_cast<const uint32_t*>(&s0[30])), "r"(*reinterpret_cast<const uint32_t*>(&s0[31])));
                    asm volatile(
                        "tcgen05.st.sync.aligned.16x256b.x8.b32"
                        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};"
                        :: "r"(st_addr1), "r"(*reinterpret_cast<const uint32_t*>(&s1[0])), "r"(*reinterpret_cast<const uint32_t*>(&s1[1])), "r"(*reinterpret_cast<const uint32_t*>(&s1[2])), "r"(*reinterpret_cast<const uint32_t*>(&s1[3])), "r"(*reinterpret_cast<const uint32_t*>(&s1[4])), "r"(*reinterpret_cast<const uint32_t*>(&s1[5])), "r"(*reinterpret_cast<const uint32_t*>(&s1[6])), "r"(*reinterpret_cast<const uint32_t*>(&s1[7])), "r"(*reinterpret_cast<const uint32_t*>(&s1[8])), "r"(*reinterpret_cast<const uint32_t*>(&s1[9])), "r"(*reinterpret_cast<const uint32_t*>(&s1[10])), "r"(*reinterpret_cast<const uint32_t*>(&s1[11])), "r"(*reinterpret_cast<const uint32_t*>(&s1[12])), "r"(*reinterpret_cast<const uint32_t*>(&s1[13])), "r"(*reinterpret_cast<const uint32_t*>(&s1[14])), "r"(*reinterpret_cast<const uint32_t*>(&s1[15])), "r"(*reinterpret_cast<const uint32_t*>(&s1[16])), "r"(*reinterpret_cast<const uint32_t*>(&s1[17])), "r"(*reinterpret_cast<const uint32_t*>(&s1[18])), "r"(*reinterpret_cast<const uint32_t*>(&s1[19])), "r"(*reinterpret_cast<const uint32_t*>(&s1[20])), "r"(*reinterpret_cast<const uint32_t*>(&s1[21])), "r"(*reinterpret_cast<const uint32_t*>(&s1[22])), "r"(*reinterpret_cast<const uint32_t*>(&s1[23])), "r"(*reinterpret_cast<const uint32_t*>(&s1[24])), "r"(*reinterpret_cast<const uint32_t*>(&s1[25])), "r"(*reinterpret_cast<const uint32_t*>(&s1[26])), "r"(*reinterpret_cast<const uint32_t*>(&s1[27])), "r"(*reinterpret_cast<const uint32_t*>(&s1[28])), "r"(*reinterpret_cast<const uint32_t*>(&s1[29])), "r"(*reinterpret_cast<const uint32_t*>(&s1[30])), "r"(*reinterpret_cast<const uint32_t*>(&s1[31])));
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    mbarrier_wait(v_full_addr + (v_cur1) * 8, _phase_v_full);
                    alignas(8) unsigned int vwh[16];
                    unsigned int v_stage_addrh = smem_v_addr + (unsigned int)(v_cur1 * 8192);
                    #pragma unroll
                    for (int q4h = 0; q4h < 4; q4h++) {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(vwh[q4h * 4]), "=r"(vwh[q4h * 4 + 1]), "=r"(vwh[q4h * 4 + 2]), "=r"(vwh[q4h * 4 + 3])
                            : "r"(v_stage_addrh + (unsigned int)(((q4h * 2 + mtx1 / 2) * 8 + row_in_mtx1) * 128 + (((warp1 * 16 + (mtx1 & 1) * 8) * 2 >> 4 ^ (q4h * 2 + mtx1 / 2) * 8 + row_in_mtx1 & 7) << 4) + ((warp1 * 16 + (mtx1 & 1) * 8) * 2 & 15)))
                            : "memory");
                    }
                    alignas(8) unsigned int ewh[16];
                    #pragma unroll
                    for (int k8h = 0; k8h < 8; k8h++) {
                        asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&ewh[k8h * 2])), "=r"(*reinterpret_cast<uint32_t*>(&ewh[(k8h * 2) + 1]))
                            : "r"(smem_ecs_addr + (unsigned int)((gbase1 + k8h * 8 + lane_quad1 * 2) * 4)));
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    mbarrier_wait(ks_full_addr, _phase_ks_full_0);
                    _phase_ks_full_0 ^= 1;
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int ks_addr = taddr + 384 + (unsigned int)row_base1;
                    int y_addr = taddr + 448 + (unsigned int)row_base1;
                    alignas(8) unsigned int yb[16];
                    alignas(8) float yv[32];
                    alignas(8) float ksh[32];
                    asm volatile(
                        "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ksh[0])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[1])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[2])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[3])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[4])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[5])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[6])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[7])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[8])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[9])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[10])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[11])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[12])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[13])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[14])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[15])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[16])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[17])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[18])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[19])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[20])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[21])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[22])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[23])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[24])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[25])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[26])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[27])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[28])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[29])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[30])), "=r"(*reinterpret_cast<uint32_t*>(&ksh[31]))
                        : "r"(ks_addr));
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    #pragma unroll
                    for (int p2h = 0; p2h < 16; p2h++) {
                        float2 _f32x2_mul_a_4 = make_float2(ksh[p2h * 2], ksh[p2h * 2 + 1]);
                        float2 _f32x2_mul_b_5 = make_float2(__uint_as_float(ewh[p2h / 2 * 2]), __uint_as_float(ewh[p2h / 2 * 2 + 1]));
                        float2 kseh;
                        asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&kseh) : "l"(*(const unsigned long long*)&_f32x2_mul_a_4), "l"(*(const unsigned long long*)&_f32x2_mul_b_5));
                        ksh[p2h * 2] = kseh.x;
                        ksh[p2h * 2 + 1] = kseh.y;
                    }
                    alignas(8) unsigned int ksbh[16];
                    #pragma unroll
                    for (int _lp = 0; _lp < 16; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ksh[_lp*2 + 0], ksh[_lp*2+1 + 0]));
                        ksbh[_lp] = *(uint32_t*)&_bf2;
                    }
                    alignas(8) float ksrh[32];
                    #pragma unroll
                    for (int p3p = 0; p3p < 16; p3p++) {
                        uint32_t ypw;
                        asm volatile("sub.rn.bf16x2 %0, %1, %2;" : "=r"(ypw) : "r"(vwh[p3p]), "r"(ksbh[p3p]));
                        yb[p3p] = ypw;
                    }
                    asm volatile(
                        "tcgen05.st.sync.aligned.16x128b.x8.b32"
                        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                        :: "r"(y_addr), "r"(*reinterpret_cast<const uint32_t*>(&yb[0])), "r"(*reinterpret_cast<const uint32_t*>(&yb[1])), "r"(*reinterpret_cast<const uint32_t*>(&yb[2])), "r"(*reinterpret_cast<const uint32_t*>(&yb[3])), "r"(*reinterpret_cast<const uint32_t*>(&yb[4])), "r"(*reinterpret_cast<const uint32_t*>(&yb[5])), "r"(*reinterpret_cast<const uint32_t*>(&yb[6])), "r"(*reinterpret_cast<const uint32_t*>(&yb[7])), "r"(*reinterpret_cast<const uint32_t*>(&yb[8])), "r"(*reinterpret_cast<const uint32_t*>(&yb[9])), "r"(*reinterpret_cast<const uint32_t*>(&yb[10])), "r"(*reinterpret_cast<const uint32_t*>(&yb[11])), "r"(*reinterpret_cast<const uint32_t*>(&yb[12])), "r"(*reinterpret_cast<const uint32_t*>(&yb[13])), "r"(*reinterpret_cast<const uint32_t*>(&yb[14])), "r"(*reinterpret_cast<const uint32_t*>(&yb[15])));
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    mbarrier_arrive(y_ready_addr);
                    mbarrier_arrive(v_empty_addr + (v_cur1) * 8);
                    v_cur1 += 1;
                    if (v_cur1 == 2) { v_cur1 = 0; _phase_v_full ^= 1; }
                    alignas(8) unsigned int bw3[16];
                    alignas(8) unsigned int dw3[16];
                    mbarrier_wait(u_full_addr, _phase_u_full_0);
                    _phase_u_full_0 ^= 1;
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    #pragma unroll
                    for (int k83w = 0; k83w < 8; k83w++) {
                        asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&bw3[k83w * 2])), "=r"(*reinterpret_cast<uint32_t*>(&bw3[(k83w * 2) + 1]))
                            : "r"(smem_beta_addr + (unsigned int)((gbase1 + k83w * 8 + lane_quad1 * 2) * 4)));
                        asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&dw3[k83w * 2])), "=r"(*reinterpret_cast<uint32_t*>(&dw3[(k83w * 2) + 1]))
                            : "r"(smem_edec_addr + (unsigned int)((gbase1 + k83w * 8 + lane_quad1 * 2) * 4)));
                    }
                    alignas(8) float uu[32];
                    asm volatile(
                        "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&uu[0])), "=r"(*reinterpret_cast<uint32_t*>(&uu[1])), "=r"(*reinterpret_cast<uint32_t*>(&uu[2])), "=r"(*reinterpret_cast<uint32_t*>(&uu[3])), "=r"(*reinterpret_cast<uint32_t*>(&uu[4])), "=r"(*reinterpret_cast<uint32_t*>(&uu[5])), "=r"(*reinterpret_cast<uint32_t*>(&uu[6])), "=r"(*reinterpret_cast<uint32_t*>(&uu[7])), "=r"(*reinterpret_cast<uint32_t*>(&uu[8])), "=r"(*reinterpret_cast<uint32_t*>(&uu[9])), "=r"(*reinterpret_cast<uint32_t*>(&uu[10])), "=r"(*reinterpret_cast<uint32_t*>(&uu[11])), "=r"(*reinterpret_cast<uint32_t*>(&uu[12])), "=r"(*reinterpret_cast<uint32_t*>(&uu[13])), "=r"(*reinterpret_cast<uint32_t*>(&uu[14])), "=r"(*reinterpret_cast<uint32_t*>(&uu[15])), "=r"(*reinterpret_cast<uint32_t*>(&uu[16])), "=r"(*reinterpret_cast<uint32_t*>(&uu[17])), "=r"(*reinterpret_cast<uint32_t*>(&uu[18])), "=r"(*reinterpret_cast<uint32_t*>(&uu[19])), "=r"(*reinterpret_cast<uint32_t*>(&uu[20])), "=r"(*reinterpret_cast<uint32_t*>(&uu[21])), "=r"(*reinterpret_cast<uint32_t*>(&uu[22])), "=r"(*reinterpret_cast<uint32_t*>(&uu[23])), "=r"(*reinterpret_cast<uint32_t*>(&uu[24])), "=r"(*reinterpret_cast<uint32_t*>(&uu[25])), "=r"(*reinterpret_cast<uint32_t*>(&uu[26])), "=r"(*reinterpret_cast<uint32_t*>(&uu[27])), "=r"(*reinterpret_cast<uint32_t*>(&uu[28])), "=r"(*reinterpret_cast<uint32_t*>(&uu[29])), "=r"(*reinterpret_cast<uint32_t*>(&uu[30])), "=r"(*reinterpret_cast<uint32_t*>(&uu[31]))
                        : "r"(ks_addr));
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    #pragma unroll
                    for (int p4u = 0; p4u < 16; p4u++) {
                        float2 _f32x2_mul_a_6 = make_float2(uu[p4u * 2], uu[p4u * 2 + 1]);
                        float2 _f32x2_mul_b_7 = make_float2(__uint_as_float(bw3[p4u / 2 * 2]), __uint_as_float(bw3[p4u / 2 * 2 + 1]));
                        float2 ub2;
                        asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ub2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_6), "l"(*(const unsigned long long*)&_f32x2_mul_b_7));
                        uu[p4u * 2] = ub2.x;
                        uu[p4u * 2 + 1] = ub2.y;
                    }
                    alignas(8) unsigned int ub[16];
                    #pragma unroll
                    for (int _lp = 0; _lp < 16; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(uu[_lp*2 + 0], uu[_lp*2+1 + 0]));
                        ub[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile(
                        "tcgen05.st.sync.aligned.16x128b.x8.b32"
                        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                        :: "r"(y_addr), "r"(*reinterpret_cast<const uint32_t*>(&ub[0])), "r"(*reinterpret_cast<const uint32_t*>(&ub[1])), "r"(*reinterpret_cast<const uint32_t*>(&ub[2])), "r"(*reinterpret_cast<const uint32_t*>(&ub[3])), "r"(*reinterpret_cast<const uint32_t*>(&ub[4])), "r"(*reinterpret_cast<const uint32_t*>(&ub[5])), "r"(*reinterpret_cast<const uint32_t*>(&ub[6])), "r"(*reinterpret_cast<const uint32_t*>(&ub[7])), "r"(*reinterpret_cast<const uint32_t*>(&ub[8])), "r"(*reinterpret_cast<const uint32_t*>(&ub[9])), "r"(*reinterpret_cast<const uint32_t*>(&ub[10])), "r"(*reinterpret_cast<const uint32_t*>(&ub[11])), "r"(*reinterpret_cast<const uint32_t*>(&ub[12])), "r"(*reinterpret_cast<const uint32_t*>(&ub[13])), "r"(*reinterpret_cast<const uint32_t*>(&ub[14])), "r"(*reinterpret_cast<const uint32_t*>(&ub[15])));
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    mbarrier_arrive(uimg_ready_addr);
                    #pragma unroll
                    for (int p5 = 0; p5 < 16; p5++) {
                        float2 _f32x2_mul_a_8 = make_float2(uu[p5 * 2], uu[p5 * 2 + 1]);
                        float2 _f32x2_mul_b_9 = make_float2(__uint_as_float(dw3[p5 / 2 * 2]), __uint_as_float(dw3[p5 / 2 * 2 + 1]));
                        float2 du2;
                        asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&du2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_8), "l"(*(const unsigned long long*)&_f32x2_mul_b_9));
                        uu[p5 * 2] = du2.x;
                        uu[p5 * 2 + 1] = du2.y;
                    }
                    alignas(8) unsigned int dub[16];
                    #pragma unroll
                    for (int _lp = 0; _lp < 16; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(uu[_lp*2 + 0], uu[_lp*2+1 + 0]));
                        dub[_lp] = *(uint32_t*)&_bf2;
                    }
                    asm volatile(
                        "tcgen05.st.sync.aligned.16x128b.x8.b32"
                        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                        :: "r"(taddr + 480 + (unsigned int)row_base1), "r"(*reinterpret_cast<const uint32_t*>(&dub[0])), "r"(*reinterpret_cast<const uint32_t*>(&dub[1])), "r"(*reinterpret_cast<const uint32_t*>(&dub[2])), "r"(*reinterpret_cast<const uint32_t*>(&dub[3])), "r"(*reinterpret_cast<const uint32_t*>(&dub[4])), "r"(*reinterpret_cast<const uint32_t*>(&dub[5])), "r"(*reinterpret_cast<const uint32_t*>(&dub[6])), "r"(*reinterpret_cast<const uint32_t*>(&dub[7])), "r"(*reinterpret_cast<const uint32_t*>(&dub[8])), "r"(*reinterpret_cast<const uint32_t*>(&dub[9])), "r"(*reinterpret_cast<const uint32_t*>(&dub[10])), "r"(*reinterpret_cast<const uint32_t*>(&dub[11])), "r"(*reinterpret_cast<const uint32_t*>(&dub[12])), "r"(*reinterpret_cast<const uint32_t*>(&dub[13])), "r"(*reinterpret_cast<const uint32_t*>(&dub[14])), "r"(*reinterpret_cast<const uint32_t*>(&dub[15])));
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    mbarrier_arrive(du_ready_addr);
                    if (is_head1 != 0) {
                        alignas(8) unsigned int ew5[16];
                        #pragma unroll
                        for (int k85 = 0; k85 < 8; k85++) {
                            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&ew5[k85 * 2])), "=r"(*reinterpret_cast<uint32_t*>(&ew5[(k85 * 2) + 1]))
                                : "r"(smem_ect_addr + (unsigned int)((gbase1 + k85 * 8 + lane_quad1 * 2) * 4)));
                        }
                        mbarrier_wait(qs_full_addr, _phase_qs_full_0);
                        _phase_qs_full_0 ^= 1;
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int o_addr = taddr + 128 + (unsigned int)row_base1;
                        alignas(8) float oq[32];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&oq[0])), "=r"(*reinterpret_cast<uint32_t*>(&oq[1])), "=r"(*reinterpret_cast<uint32_t*>(&oq[2])), "=r"(*reinterpret_cast<uint32_t*>(&oq[3])), "=r"(*reinterpret_cast<uint32_t*>(&oq[4])), "=r"(*reinterpret_cast<uint32_t*>(&oq[5])), "=r"(*reinterpret_cast<uint32_t*>(&oq[6])), "=r"(*reinterpret_cast<uint32_t*>(&oq[7])), "=r"(*reinterpret_cast<uint32_t*>(&oq[8])), "=r"(*reinterpret_cast<uint32_t*>(&oq[9])), "=r"(*reinterpret_cast<uint32_t*>(&oq[10])), "=r"(*reinterpret_cast<uint32_t*>(&oq[11])), "=r"(*reinterpret_cast<uint32_t*>(&oq[12])), "=r"(*reinterpret_cast<uint32_t*>(&oq[13])), "=r"(*reinterpret_cast<uint32_t*>(&oq[14])), "=r"(*reinterpret_cast<uint32_t*>(&oq[15])), "=r"(*reinterpret_cast<uint32_t*>(&oq[16])), "=r"(*reinterpret_cast<uint32_t*>(&oq[17])), "=r"(*reinterpret_cast<uint32_t*>(&oq[18])), "=r"(*reinterpret_cast<uint32_t*>(&oq[19])), "=r"(*reinterpret_cast<uint32_t*>(&oq[20])), "=r"(*reinterpret_cast<uint32_t*>(&oq[21])), "=r"(*reinterpret_cast<uint32_t*>(&oq[22])), "=r"(*reinterpret_cast<uint32_t*>(&oq[23])), "=r"(*reinterpret_cast<uint32_t*>(&oq[24])), "=r"(*reinterpret_cast<uint32_t*>(&oq[25])), "=r"(*reinterpret_cast<uint32_t*>(&oq[26])), "=r"(*reinterpret_cast<uint32_t*>(&oq[27])), "=r"(*reinterpret_cast<uint32_t*>(&oq[28])), "=r"(*reinterpret_cast<uint32_t*>(&oq[29])), "=r"(*reinterpret_cast<uint32_t*>(&oq[30])), "=r"(*reinterpret_cast<uint32_t*>(&oq[31]))
                            : "r"(o_addr));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        #pragma unroll
                        for (int p7 = 0; p7 < 16; p7++) {
                            float2 _f32x2_mul_a_10 = make_float2(oq[p7 * 2], oq[p7 * 2 + 1]);
                            float2 _f32x2_mul_b_11 = make_float2(__uint_as_float(ew5[p7 / 2 * 2]), __uint_as_float(ew5[p7 / 2 * 2 + 1]));
                            float2 oq2;
                            asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&oq2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_10), "l"(*(const unsigned long long*)&_f32x2_mul_b_11));
                            oq[p7 * 2] = oq2.x;
                            oq[p7 * 2 + 1] = oq2.y;
                        }
                        if (vt1 < 64) {
                            #pragma unroll
                            for (int j1w = 0; j1w < 32; j1w++) {
                                int tcolw = j1w / 4 * 8 + lane_quad1 * 2 + (j1w & 1);
                                oq[j1w] = ((tcolw < vt1) ? oq[j1w] : 0.0f);
                            }
                        }
                        asm volatile(
                            "tcgen05.st.sync.aligned.16x256b.x8.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};"
                            :: "r"(o_addr), "r"(*reinterpret_cast<const uint32_t*>(&oq[0])), "r"(*reinterpret_cast<const uint32_t*>(&oq[1])), "r"(*reinterpret_cast<const uint32_t*>(&oq[2])), "r"(*reinterpret_cast<const uint32_t*>(&oq[3])), "r"(*reinterpret_cast<const uint32_t*>(&oq[4])), "r"(*reinterpret_cast<const uint32_t*>(&oq[5])), "r"(*reinterpret_cast<const uint32_t*>(&oq[6])), "r"(*reinterpret_cast<const uint32_t*>(&oq[7])), "r"(*reinterpret_cast<const uint32_t*>(&oq[8])), "r"(*reinterpret_cast<const uint32_t*>(&oq[9])), "r"(*reinterpret_cast<const uint32_t*>(&oq[10])), "r"(*reinterpret_cast<const uint32_t*>(&oq[11])), "r"(*reinterpret_cast<const uint32_t*>(&oq[12])), "r"(*reinterpret_cast<const uint32_t*>(&oq[13])), "r"(*reinterpret_cast<const uint32_t*>(&oq[14])), "r"(*reinterpret_cast<const uint32_t*>(&oq[15])), "r"(*reinterpret_cast<const uint32_t*>(&oq[16])), "r"(*reinterpret_cast<const uint32_t*>(&oq[17])), "r"(*reinterpret_cast<const uint32_t*>(&oq[18])), "r"(*reinterpret_cast<const uint32_t*>(&oq[19])), "r"(*reinterpret_cast<const uint32_t*>(&oq[20])), "r"(*reinterpret_cast<const uint32_t*>(&oq[21])), "r"(*reinterpret_cast<const uint32_t*>(&oq[22])), "r"(*reinterpret_cast<const uint32_t*>(&oq[23])), "r"(*reinterpret_cast<const uint32_t*>(&oq[24])), "r"(*reinterpret_cast<const uint32_t*>(&oq[25])), "r"(*reinterpret_cast<const uint32_t*>(&oq[26])), "r"(*reinterpret_cast<const uint32_t*>(&oq[27])), "r"(*reinterpret_cast<const uint32_t*>(&oq[28])), "r"(*reinterpret_cast<const uint32_t*>(&oq[29])), "r"(*reinterpret_cast<const uint32_t*>(&oq[30])), "r"(*reinterpret_cast<const uint32_t*>(&oq[31])));
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        mbarrier_arrive(qs_scaled_addr);
                    }
                    if (last_in_blk1 != 0) {
                        mbarrier_wait(o_full_addr, _phase_o_full_0);
                        _phase_o_full_0 ^= 1;
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int o_addr2 = taddr + 128 + (unsigned int)row_base1;
                        alignas(8) float oo[32];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&oo[0])), "=r"(*reinterpret_cast<uint32_t*>(&oo[1])), "=r"(*reinterpret_cast<uint32_t*>(&oo[2])), "=r"(*reinterpret_cast<uint32_t*>(&oo[3])), "=r"(*reinterpret_cast<uint32_t*>(&oo[4])), "=r"(*reinterpret_cast<uint32_t*>(&oo[5])), "=r"(*reinterpret_cast<uint32_t*>(&oo[6])), "=r"(*reinterpret_cast<uint32_t*>(&oo[7])), "=r"(*reinterpret_cast<uint32_t*>(&oo[8])), "=r"(*reinterpret_cast<uint32_t*>(&oo[9])), "=r"(*reinterpret_cast<uint32_t*>(&oo[10])), "=r"(*reinterpret_cast<uint32_t*>(&oo[11])), "=r"(*reinterpret_cast<uint32_t*>(&oo[12])), "=r"(*reinterpret_cast<uint32_t*>(&oo[13])), "=r"(*reinterpret_cast<uint32_t*>(&oo[14])), "=r"(*reinterpret_cast<uint32_t*>(&oo[15])), "=r"(*reinterpret_cast<uint32_t*>(&oo[16])), "=r"(*reinterpret_cast<uint32_t*>(&oo[17])), "=r"(*reinterpret_cast<uint32_t*>(&oo[18])), "=r"(*reinterpret_cast<uint32_t*>(&oo[19])), "=r"(*reinterpret_cast<uint32_t*>(&oo[20])), "=r"(*reinterpret_cast<uint32_t*>(&oo[21])), "=r"(*reinterpret_cast<uint32_t*>(&oo[22])), "=r"(*reinterpret_cast<uint32_t*>(&oo[23])), "=r"(*reinterpret_cast<uint32_t*>(&oo[24])), "=r"(*reinterpret_cast<uint32_t*>(&oo[25])), "=r"(*reinterpret_cast<uint32_t*>(&oo[26])), "=r"(*reinterpret_cast<uint32_t*>(&oo[27])), "=r"(*reinterpret_cast<uint32_t*>(&oo[28])), "=r"(*reinterpret_cast<uint32_t*>(&oo[29])), "=r"(*reinterpret_cast<uint32_t*>(&oo[30])), "=r"(*reinterpret_cast<uint32_t*>(&oo[31]))
                            : "r"(o_addr2));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        mbarrier_arrive(o_empty_addr);
                        if (write1 != 0) {
                            mbarrier_wait(o_stage_empty_addr, _phase_o_stage_empty_0);
                            _phase_o_stage_empty_0 ^= 1;
                            alignas(8) unsigned int oob[16];
                            #pragma unroll
                            for (int _lp = 0; _lp < 16; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(oo[_lp*2 + 0], oo[_lp*2+1 + 0]));
                                oob[_lp] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int tg = 0; tg < 4; tg++) {
                                int v_base = warp1 * 16 + (mtx1 & 1) * 8;
                                int tok = tg * 16 + mtx1 / 2 * 8 + row_in_mtx1;
                                unsigned int o_st = smem_o_addr + (unsigned int)(tok * 128 + v_base * 2 ^ (tok * 128 + v_base * 2 >> 7 & 7) << 4);
                                uint32_t _stmatrix_addr_12 = static_cast<uint32_t>((unsigned long long)o_st);
                                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                                    :: "r"(_stmatrix_addr_12), "r"(*reinterpret_cast<const uint32_t*>(&oob[tg * 4])), "r"(*reinterpret_cast<const uint32_t*>(&oob[tg * 4 + 1])), "r"(*reinterpret_cast<const uint32_t*>(&oob[tg * 4 + 2])), "r"(*reinterpret_cast<const uint32_t*>(&oob[tg * 4 + 3]))
                                    : "memory");
                            }
                            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                            mbarrier_arrive(o_stage_ready_addr);
                        }
                    }
                    mbarrier_arrive(gate_empty_cg1_addr + (g_cur1) * 8);
                    g_cur1 += 1;
                    if (g_cur1 == 4) { g_cur1 = 0; _phase_gate_full_1 ^= 1; }
                    cb1c = cb1c + 1;
                    if (cb1c == num_hh) {
                        cb1c = 0;
                        blk1c = blk1c + 1;
                    }
                }
                mbarrier_wait(state_full_addr, _phase_state_full_0);
                _phase_state_full_0 ^= 1;
                asm volatile("tcgen05.fence::after_thread_sync;");
                int zw1 = zk1 | items[(int)it1 * 4 + 1] >> 29 & 1;
                if (owns_end_2 != 0 && (flags & 2) != 0) {
                    if (zw1 == 0) {
                        long long fs_top = head_off1 + (long long)row_top1 * 128ll;
                        long long fs_bot = fs_top + 1024ll;
                        #pragma unroll
                        for (int half2_1 = 0; half2_1 < 2; half2_1++) {
                            int fs_addr_1 = taddr + (unsigned int)row_base1 + (unsigned int)(half2_1 * 64);
                            alignas(8) float fsr_1[32];
                            asm volatile(
                                "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[1])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[2])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[3])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[5])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[6])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[7])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[8])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[9])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[10])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[11])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[12])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[13])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[14])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[15])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[16])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[17])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[18])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[19])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[20])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[21])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[22])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[23])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[24])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[25])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[26])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[27])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[28])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[29])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[30])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_1[31]))
                                : "r"(fs_addr_1));
                            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                            #pragma unroll
                            for (int group2_1 = 0; group2_1 < 8; group2_1++) {
                                int col_pair2 = half2_1 * 64 + group2_1 * 8 + lane_quad1 * 2;
                                {
                                    float2 _v2 = make_float2(fsr_1[group2_1 * 4 + 0], fsr_1[group2_1 * 4 + 1]);
                                    *reinterpret_cast<float2*>((output_state + (fs_top + (long long)col_pair2)) + 0) = _v2;
                                }
                                {
                                    float2 _v2 = make_float2(fsr_1[group2_1 * 4 + 2 + 0], fsr_1[group2_1 * 4 + 2 + 1]);
                                    *reinterpret_cast<float2*>((output_state + (fs_bot + (long long)col_pair2)) + 0) = _v2;
                                }
                            }
                        }
                    }
                }
                if (zw1 != 0) {
                    long long zst1 = (long long)num_items * (long long)tcap * 4096ll + (long long)it1 * 24576ll;
                    long long fs_top_1 = zst1 + (long long)row_top1 * 128ll;
                    long long fs_bot_1 = fs_top_1 + 1024ll;
                    #pragma unroll
                    for (int half2_2 = 0; half2_2 < 2; half2_2++) {
                        int fs_addr_2 = taddr + (unsigned int)row_base1 + (unsigned int)(half2_2 * 64);
                        alignas(8) float fsr_2[32];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[1])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[2])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[3])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[4])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[5])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[6])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[7])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[8])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[9])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[10])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[11])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[12])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[13])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[14])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[15])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[16])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[17])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[18])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[19])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[20])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[21])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[22])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[23])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[24])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[25])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[26])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[27])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[28])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[29])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[30])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_2[31]))
                            : "r"(fs_addr_2));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        #pragma unroll
                        for (int group2_2 = 0; group2_2 < 8; group2_2++) {
                            int col_pair2_1 = half2_2 * 64 + group2_2 * 8 + lane_quad1 * 2;
                            {
                                float2 _v2 = make_float2(fsr_2[group2_2 * 4 + 0], fsr_2[group2_2 * 4 + 1]);
                                *reinterpret_cast<float2*>((reinterpret_cast<float*>(cws) + (fs_top_1 + (long long)col_pair2_1)) + 0) = _v2;
                            }
                            {
                                float2 _v2 = make_float2(fsr_2[group2_2 * 4 + 2 + 0], fsr_2[group2_2 * 4 + 2 + 1]);
                                *reinterpret_cast<float2*>((reinterpret_cast<float*>(cws) + (fs_bot_1 + (long long)col_pair2_1)) + 0) = _v2;
                            }
                        }
                    }
                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                    if (warp1 == 0 && lane == 0) {
                        __threadfence();
                        asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (num_items * tcap * 4096 + num_items * 24576 + (int)it1))), "r"(static_cast<unsigned int>(1)) : "memory");
                    }
                }
                asm volatile("tcgen05.fence::before_thread_sync;");
            }
            unsigned int _phase_zstate_hi_full_0 = 0;
            unsigned int _phase_zks_hi_full_0 = 0;
            unsigned int _phase_zu_hi_full_0 = 0;
            unsigned int _phase_zqs_hi_full_0 = 0;
            unsigned int _phase_zo_full_0_1 = 0;
            unsigned int _phase_zc_stage_empty_0_1 = 1;
            if (zk1 != 0) {
                asm volatile("tcgen05.fence::before_thread_sync;");
                asm volatile("barrier.sync 4, 384;" ::: "memory");
                asm volatile("tcgen05.fence::after_thread_sync;");
                int lane_quad0_y = lane & 3;
                int row_top0_y = warp1 * 16 + lane / 4;
                int mtx0_y = lane / 8;
                int row_in_mtx0_y = lane & 7;
                int rl16_0_y = warp1 * 32 + 16 << 16;
                int rl0_0_y = warp1 * 32 << 16;
                #pragma unroll 1
                for (unsigned int it0_y = ((smem_scan[0] == 0) ? (unsigned int)bid : (unsigned int)num_items); it0_y < num_items; it0_y += num_bids) {
                    int xh_3 = 0;
                    int seq_3 = items[(int)it0_y * 4];
                    int head_3 = items[(int)it0_y * 4 + 1];
                    head_3 = head_3 & 65535;
                    int cut_3 = items[(int)it0_y * 4 + 2];
                    int span_3 = items[(int)it0_y * 4 + 3];
                    int rs_3 = cu_seqlens[seq_3];
                    int re_3 = cu_seqlens[seq_3 + 1];
                    int start_3 = ((rs_3 < 0) ? 0 : ((rs_3 > total_tokens) ? total_tokens : rs_3));
                    int end_3 = ((re_3 < start_3) ? start_3 : ((re_3 > total_tokens) ? total_tokens : re_3));
                    int tok0_3 = start_3 + cut_3 * 64;
                    int tokend_3 = start_3 + (cut_3 + span_3) * 64;
                    tokend_3 = ((end_3 < tokend_3) ? end_3 : tokend_3);
                    int start_tok_3 = tok0_3;
                    int cstart_3 = 0;
                    int abs0_3 = cut_3 * num_hh;
                    int nch_3 = span_3 * num_hh;
                    int nch_v_3 = ((tokend_3 - tok0_3) * num_hh + 63) / 64;
                    nch_v_3 = ((tokend_3 <= tok0_3) ? 0 : nch_v_3);
                    nch_3 = ((nch_v_3 < nch_3) ? nch_v_3 : nch_3);
                    int wstart_3 = 0;
                    int owns_end_3 = ((tokend_3 >= end_3) ? 1 : 0);
                    alignas(8) float sfr_y_0[32];
                    int srow_y_0 = row_top0_y + 64;
                    int scol_y_0 = lane_quad0_y * 2;
                    sfr_y_0[0] = ((srow_y_0 == scol_y_0) ? 1.0f : 0.0f);
                    int srow_y_1 = row_top0_y + 64;
                    int scol_y_1 = lane_quad0_y * 2 + 1;
                    sfr_y_0[1] = ((srow_y_1 == scol_y_1) ? 1.0f : 0.0f);
                    int srow_y_2 = row_top0_y + 72;
                    int scol_y_2 = lane_quad0_y * 2;
                    sfr_y_0[2] = ((srow_y_2 == scol_y_2) ? 1.0f : 0.0f);
                    int srow_y_3 = row_top0_y + 72;
                    int scol_y_3 = lane_quad0_y * 2 + 1;
                    sfr_y_0[3] = ((srow_y_3 == scol_y_3) ? 1.0f : 0.0f);
                    int srow_y_4 = row_top0_y + 64;
                    int scol_y_4 = lane_quad0_y * 2 + 8;
                    sfr_y_0[4] = ((srow_y_4 == scol_y_4) ? 1.0f : 0.0f);
                    int srow_y_5 = row_top0_y + 64;
                    int scol_y_5 = lane_quad0_y * 2 + 9;
                    sfr_y_0[5] = ((srow_y_5 == scol_y_5) ? 1.0f : 0.0f);
                    int srow_y_6 = row_top0_y + 72;
                    int scol_y_6 = lane_quad0_y * 2 + 8;
                    sfr_y_0[6] = ((srow_y_6 == scol_y_6) ? 1.0f : 0.0f);
                    int srow_y_7 = row_top0_y + 72;
                    int scol_y_7 = lane_quad0_y * 2 + 9;
                    sfr_y_0[7] = ((srow_y_7 == scol_y_7) ? 1.0f : 0.0f);
                    int srow_y_8 = row_top0_y + 64;
                    int scol_y_8 = lane_quad0_y * 2 + 16;
                    sfr_y_0[8] = ((srow_y_8 == scol_y_8) ? 1.0f : 0.0f);
                    int srow_y_9 = row_top0_y + 64;
                    int scol_y_9 = lane_quad0_y * 2 + 17;
                    sfr_y_0[9] = ((srow_y_9 == scol_y_9) ? 1.0f : 0.0f);
                    int srow_y_10 = row_top0_y + 72;
                    int scol_y_10 = lane_quad0_y * 2 + 16;
                    sfr_y_0[10] = ((srow_y_10 == scol_y_10) ? 1.0f : 0.0f);
                    int srow_y_11 = row_top0_y + 72;
                    int scol_y_11 = lane_quad0_y * 2 + 17;
                    sfr_y_0[11] = ((srow_y_11 == scol_y_11) ? 1.0f : 0.0f);
                    int srow_y_12 = row_top0_y + 64;
                    int scol_y_12 = lane_quad0_y * 2 + 24;
                    sfr_y_0[12] = ((srow_y_12 == scol_y_12) ? 1.0f : 0.0f);
                    int srow_y_13 = row_top0_y + 64;
                    int scol_y_13 = lane_quad0_y * 2 + 25;
                    sfr_y_0[13] = ((srow_y_13 == scol_y_13) ? 1.0f : 0.0f);
                    int srow_y_14 = row_top0_y + 72;
                    int scol_y_14 = lane_quad0_y * 2 + 24;
                    sfr_y_0[14] = ((srow_y_14 == scol_y_14) ? 1.0f : 0.0f);
                    int srow_y_15 = row_top0_y + 72;
                    int scol_y_15 = lane_quad0_y * 2 + 25;
                    sfr_y_0[15] = ((srow_y_15 == scol_y_15) ? 1.0f : 0.0f);
                    int srow_y_16 = row_top0_y + 64;
                    int scol_y_16 = lane_quad0_y * 2 + 32;
                    sfr_y_0[16] = ((srow_y_16 == scol_y_16) ? 1.0f : 0.0f);
                    int srow_y_17 = row_top0_y + 64;
                    int scol_y_17 = lane_quad0_y * 2 + 33;
                    sfr_y_0[17] = ((srow_y_17 == scol_y_17) ? 1.0f : 0.0f);
                    int srow_y_18 = row_top0_y + 72;
                    int scol_y_18 = lane_quad0_y * 2 + 32;
                    sfr_y_0[18] = ((srow_y_18 == scol_y_18) ? 1.0f : 0.0f);
                    int srow_y_19 = row_top0_y + 72;
                    int scol_y_19 = lane_quad0_y * 2 + 33;
                    sfr_y_0[19] = ((srow_y_19 == scol_y_19) ? 1.0f : 0.0f);
                    int srow_y_20 = row_top0_y + 64;
                    int scol_y_20 = lane_quad0_y * 2 + 40;
                    sfr_y_0[20] = ((srow_y_20 == scol_y_20) ? 1.0f : 0.0f);
                    int srow_y_21 = row_top0_y + 64;
                    int scol_y_21 = lane_quad0_y * 2 + 41;
                    sfr_y_0[21] = ((srow_y_21 == scol_y_21) ? 1.0f : 0.0f);
                    int srow_y_22 = row_top0_y + 72;
                    int scol_y_22 = lane_quad0_y * 2 + 40;
                    sfr_y_0[22] = ((srow_y_22 == scol_y_22) ? 1.0f : 0.0f);
                    int srow_y_23 = row_top0_y + 72;
                    int scol_y_23 = lane_quad0_y * 2 + 41;
                    sfr_y_0[23] = ((srow_y_23 == scol_y_23) ? 1.0f : 0.0f);
                    int srow_y_24 = row_top0_y + 64;
                    int scol_y_24 = lane_quad0_y * 2 + 48;
                    sfr_y_0[24] = ((srow_y_24 == scol_y_24) ? 1.0f : 0.0f);
                    int srow_y_25 = row_top0_y + 64;
                    int scol_y_25 = lane_quad0_y * 2 + 49;
                    sfr_y_0[25] = ((srow_y_25 == scol_y_25) ? 1.0f : 0.0f);
                    int srow_y_26 = row_top0_y + 72;
                    int scol_y_26 = lane_quad0_y * 2 + 48;
                    sfr_y_0[26] = ((srow_y_26 == scol_y_26) ? 1.0f : 0.0f);
                    int srow_y_27 = row_top0_y + 72;
                    int scol_y_27 = lane_quad0_y * 2 + 49;
                    sfr_y_0[27] = ((srow_y_27 == scol_y_27) ? 1.0f : 0.0f);
                    int srow_y_28 = row_top0_y + 64;
                    int scol_y_28 = lane_quad0_y * 2 + 56;
                    sfr_y_0[28] = ((srow_y_28 == scol_y_28) ? 1.0f : 0.0f);
                    int srow_y_29 = row_top0_y + 64;
                    int scol_y_29 = lane_quad0_y * 2 + 57;
                    sfr_y_0[29] = ((srow_y_29 == scol_y_29) ? 1.0f : 0.0f);
                    int srow_y_30 = row_top0_y + 72;
                    int scol_y_30 = lane_quad0_y * 2 + 56;
                    sfr_y_0[30] = ((srow_y_30 == scol_y_30) ? 1.0f : 0.0f);
                    int srow_y_31 = row_top0_y + 72;
                    int scol_y_31 = lane_quad0_y * 2 + 57;
                    sfr_y_0[31] = ((srow_y_31 == scol_y_31) ? 1.0f : 0.0f);
                    int ss_addr_y_0 = taddr + (unsigned int)rl0_0_y + 256;
                    asm volatile(
                        "tcgen05.st.sync.aligned.16x256b.x8.b32"
                        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};"
                        :: "r"(ss_addr_y_0), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[0])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[1])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[2])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[3])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[4])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[5])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[6])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[7])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[8])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[9])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[10])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[11])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[12])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[13])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[14])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[15])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[16])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[17])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[18])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[19])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[20])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[21])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[22])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[23])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[24])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[25])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[26])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[27])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[28])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[29])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[30])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_0[31])));
                    alignas(8) float sfr_y_1[32];
                    int srow_y_32 = row_top0_y + 64;
                    int scol_y_32 = lane_quad0_y * 2 + 64;
                    sfr_y_1[0] = ((srow_y_32 == scol_y_32) ? 1.0f : 0.0f);
                    int srow_y_33 = row_top0_y + 64;
                    int scol_y_33 = lane_quad0_y * 2 + 65;
                    sfr_y_1[1] = ((srow_y_33 == scol_y_33) ? 1.0f : 0.0f);
                    int srow_y_34 = row_top0_y + 72;
                    int scol_y_34 = lane_quad0_y * 2 + 64;
                    sfr_y_1[2] = ((srow_y_34 == scol_y_34) ? 1.0f : 0.0f);
                    int srow_y_35 = row_top0_y + 72;
                    int scol_y_35 = lane_quad0_y * 2 + 65;
                    sfr_y_1[3] = ((srow_y_35 == scol_y_35) ? 1.0f : 0.0f);
                    int srow_y_36 = row_top0_y + 64;
                    int scol_y_36 = lane_quad0_y * 2 + 72;
                    sfr_y_1[4] = ((srow_y_36 == scol_y_36) ? 1.0f : 0.0f);
                    int srow_y_37 = row_top0_y + 64;
                    int scol_y_37 = lane_quad0_y * 2 + 73;
                    sfr_y_1[5] = ((srow_y_37 == scol_y_37) ? 1.0f : 0.0f);
                    int srow_y_38 = row_top0_y + 72;
                    int scol_y_38 = lane_quad0_y * 2 + 72;
                    sfr_y_1[6] = ((srow_y_38 == scol_y_38) ? 1.0f : 0.0f);
                    int srow_y_39 = row_top0_y + 72;
                    int scol_y_39 = lane_quad0_y * 2 + 73;
                    sfr_y_1[7] = ((srow_y_39 == scol_y_39) ? 1.0f : 0.0f);
                    int srow_y_40 = row_top0_y + 64;
                    int scol_y_40 = lane_quad0_y * 2 + 80;
                    sfr_y_1[8] = ((srow_y_40 == scol_y_40) ? 1.0f : 0.0f);
                    int srow_y_41 = row_top0_y + 64;
                    int scol_y_41 = lane_quad0_y * 2 + 81;
                    sfr_y_1[9] = ((srow_y_41 == scol_y_41) ? 1.0f : 0.0f);
                    int srow_y_42 = row_top0_y + 72;
                    int scol_y_42 = lane_quad0_y * 2 + 80;
                    sfr_y_1[10] = ((srow_y_42 == scol_y_42) ? 1.0f : 0.0f);
                    int srow_y_43 = row_top0_y + 72;
                    int scol_y_43 = lane_quad0_y * 2 + 81;
                    sfr_y_1[11] = ((srow_y_43 == scol_y_43) ? 1.0f : 0.0f);
                    int srow_y_44 = row_top0_y + 64;
                    int scol_y_44 = lane_quad0_y * 2 + 88;
                    sfr_y_1[12] = ((srow_y_44 == scol_y_44) ? 1.0f : 0.0f);
                    int srow_y_45 = row_top0_y + 64;
                    int scol_y_45 = lane_quad0_y * 2 + 89;
                    sfr_y_1[13] = ((srow_y_45 == scol_y_45) ? 1.0f : 0.0f);
                    int srow_y_46 = row_top0_y + 72;
                    int scol_y_46 = lane_quad0_y * 2 + 88;
                    sfr_y_1[14] = ((srow_y_46 == scol_y_46) ? 1.0f : 0.0f);
                    int srow_y_47 = row_top0_y + 72;
                    int scol_y_47 = lane_quad0_y * 2 + 89;
                    sfr_y_1[15] = ((srow_y_47 == scol_y_47) ? 1.0f : 0.0f);
                    int srow_y_48 = row_top0_y + 64;
                    int scol_y_48 = lane_quad0_y * 2 + 96;
                    sfr_y_1[16] = ((srow_y_48 == scol_y_48) ? 1.0f : 0.0f);
                    int srow_y_49 = row_top0_y + 64;
                    int scol_y_49 = lane_quad0_y * 2 + 97;
                    sfr_y_1[17] = ((srow_y_49 == scol_y_49) ? 1.0f : 0.0f);
                    int srow_y_50 = row_top0_y + 72;
                    int scol_y_50 = lane_quad0_y * 2 + 96;
                    sfr_y_1[18] = ((srow_y_50 == scol_y_50) ? 1.0f : 0.0f);
                    int srow_y_51 = row_top0_y + 72;
                    int scol_y_51 = lane_quad0_y * 2 + 97;
                    sfr_y_1[19] = ((srow_y_51 == scol_y_51) ? 1.0f : 0.0f);
                    int srow_y_52 = row_top0_y + 64;
                    int scol_y_52 = lane_quad0_y * 2 + 104;
                    sfr_y_1[20] = ((srow_y_52 == scol_y_52) ? 1.0f : 0.0f);
                    int srow_y_53 = row_top0_y + 64;
                    int scol_y_53 = lane_quad0_y * 2 + 105;
                    sfr_y_1[21] = ((srow_y_53 == scol_y_53) ? 1.0f : 0.0f);
                    int srow_y_54 = row_top0_y + 72;
                    int scol_y_54 = lane_quad0_y * 2 + 104;
                    sfr_y_1[22] = ((srow_y_54 == scol_y_54) ? 1.0f : 0.0f);
                    int srow_y_55 = row_top0_y + 72;
                    int scol_y_55 = lane_quad0_y * 2 + 105;
                    sfr_y_1[23] = ((srow_y_55 == scol_y_55) ? 1.0f : 0.0f);
                    int srow_y_56 = row_top0_y + 64;
                    int scol_y_56 = lane_quad0_y * 2 + 112;
                    sfr_y_1[24] = ((srow_y_56 == scol_y_56) ? 1.0f : 0.0f);
                    int srow_y_57 = row_top0_y + 64;
                    int scol_y_57 = lane_quad0_y * 2 + 113;
                    sfr_y_1[25] = ((srow_y_57 == scol_y_57) ? 1.0f : 0.0f);
                    int srow_y_58 = row_top0_y + 72;
                    int scol_y_58 = lane_quad0_y * 2 + 112;
                    sfr_y_1[26] = ((srow_y_58 == scol_y_58) ? 1.0f : 0.0f);
                    int srow_y_59 = row_top0_y + 72;
                    int scol_y_59 = lane_quad0_y * 2 + 113;
                    sfr_y_1[27] = ((srow_y_59 == scol_y_59) ? 1.0f : 0.0f);
                    int srow_y_60 = row_top0_y + 64;
                    int scol_y_60 = lane_quad0_y * 2 + 120;
                    sfr_y_1[28] = ((srow_y_60 == scol_y_60) ? 1.0f : 0.0f);
                    int srow_y_61 = row_top0_y + 64;
                    int scol_y_61 = lane_quad0_y * 2 + 121;
                    sfr_y_1[29] = ((srow_y_61 == scol_y_61) ? 1.0f : 0.0f);
                    int srow_y_62 = row_top0_y + 72;
                    int scol_y_62 = lane_quad0_y * 2 + 120;
                    sfr_y_1[30] = ((srow_y_62 == scol_y_62) ? 1.0f : 0.0f);
                    int srow_y_63 = row_top0_y + 72;
                    int scol_y_63 = lane_quad0_y * 2 + 121;
                    sfr_y_1[31] = ((srow_y_63 == scol_y_63) ? 1.0f : 0.0f);
                    int ss_addr_y_1 = taddr + (unsigned int)rl0_0_y + 320;
                    asm volatile(
                        "tcgen05.st.sync.aligned.16x256b.x8.b32"
                        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};"
                        :: "r"(ss_addr_y_1), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[0])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[1])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[2])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[3])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[4])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[5])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[6])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[7])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[8])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[9])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[10])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[11])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[12])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[13])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[14])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[15])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[16])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[17])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[18])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[19])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[20])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[21])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[22])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[23])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[24])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[25])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[26])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[27])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[28])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[29])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[30])), "r"(*reinterpret_cast<const uint32_t*>(&sfr_y_1[31])));
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    int sblk0_y = cstart_3 / num_hh;
                    int scb0_y = cstart_3 - sblk0_y * num_hh;
                    #pragma unroll 1
                    for (int c0_y = 0; c0_y < nch_3; c0_y++) {
                        int shead0_y = ((c0_y == 0 || scb0_y == 0) ? 1 : 0);
                        int slast0_y = ((scb0_y == num_hh - 1 || c0_y == nch_3 - 1) ? 1 : 0);
                        int svt0_y = tokend_3 - (start_tok_3 + sblk0_y * 64);
                        svt0_y = ((svt0_y > 64) ? 64 : ((svt0_y < 0) ? 0 : svt0_y));
                        mbarrier_wait(gate_full_addr + (g_cur1) * 8, _phase_gate_full_1);
                        int sgb0_y = g_cur1 * 64;
                        float scs63_y = smem_cs[sgb0_y + 63];
                        float sgam_y = approx_exp2(scs63_y);
                        if (c0_y > 0) {
                            mbarrier_wait(zstate_hi_full_addr, _phase_zstate_hi_full_0);
                            _phase_zstate_hi_full_0 ^= 1;
                        }
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        alignas(8) float s1a_y_0[32];
                        alignas(8) float s1b_y_0[32];
                        int s1_s_y_0 = taddr + (unsigned int)rl0_0_y + 256;
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[1])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[2])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[3])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[5])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[6])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[7])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[8])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[9])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[10])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[11])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[12])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[13])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[14])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[15])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[16])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[17])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[18])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[19])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[20])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[21])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[22])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[23])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[24])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[25])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[26])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[27])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[28])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[29])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[30])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[31]))
                            : "r"(s1_s_y_0));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[1])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[2])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[3])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[5])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[6])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[7])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[8])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[9])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[10])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[11])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[12])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[13])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[14])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[15])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[16])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[17])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[18])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[19])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[20])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[21])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[22])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[23])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[24])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[25])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[26])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[27])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[28])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[29])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[30])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[31]))
                            : "r"(s1_s_y_0 + 64));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        alignas(8) unsigned int s1ab_y_0[16];
                        alignas(8) unsigned int s1bb_y_0[16];
                        #pragma unroll
                        for (int _lp = 0; _lp < 16; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(s1a_y_0[_lp*2 + 0], s1a_y_0[_lp*2+1 + 0]));
                            s1ab_y_0[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 16; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(s1b_y_0[_lp*2 + 0], s1b_y_0[_lp*2+1 + 0]));
                            s1bb_y_0[_lp] = *(uint32_t*)&_bf2;
                        }
                        int s1_i_y_0 = taddr + (unsigned int)rl16_0_y + 320;
                        asm volatile(
                            "tcgen05.st.sync.aligned.16x128b.x8.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                            :: "r"(s1_i_y_0), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_y_0[0])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_y_0[1])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_y_0[2])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_y_0[3])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_y_0[4])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_y_0[5])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_y_0[6])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_y_0[7])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_y_0[8])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_y_0[9])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_y_0[10])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_y_0[11])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_y_0[12])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_y_0[13])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_y_0[14])), "r"(*reinterpret_cast<const uint32_t*>(&s1ab_y_0[15])));
                        asm volatile(
                            "tcgen05.st.sync.aligned.16x128b.x8.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                            :: "r"(s1_i_y_0 + 32), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_y_0[0])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_y_0[1])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_y_0[2])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_y_0[3])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_y_0[4])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_y_0[5])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_y_0[6])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_y_0[7])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_y_0[8])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_y_0[9])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_y_0[10])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_y_0[11])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_y_0[12])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_y_0[13])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_y_0[14])), "r"(*reinterpret_cast<const uint32_t*>(&s1bb_y_0[15])));
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        mbarrier_arrive(zimg_hi_ready_addr);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[1])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[2])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[3])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[5])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[6])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[7])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[8])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[9])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[10])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[11])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[12])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[13])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[14])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[15])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[16])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[17])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[18])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[19])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[20])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[21])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[22])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[23])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[24])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[25])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[26])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[27])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[28])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[29])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[30])), "=r"(*reinterpret_cast<uint32_t*>(&s1a_y_0[31]))
                            : "r"(s1_s_y_0));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[1])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[2])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[3])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[5])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[6])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[7])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[8])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[9])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[10])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[11])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[12])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[13])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[14])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[15])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[16])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[17])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[18])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[19])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[20])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[21])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[22])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[23])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[24])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[25])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[26])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[27])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[28])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[29])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[30])), "=r"(*reinterpret_cast<uint32_t*>(&s1b_y_0[31]))
                            : "r"(s1_s_y_0 + 64));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        const float2 _scale2_13 = {sgam_y, sgam_y};
                        #pragma unroll
                        for (int _ls = 0; _ls < 16; _ls++)
                            mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(s1a_y_0)[_ls], _scale2_13);
                        const float2 _scale2_14 = {sgam_y, sgam_y};
                        #pragma unroll
                        for (int _ls = 0; _ls < 16; _ls++)
                            mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(s1b_y_0)[_ls], _scale2_14);
                        asm volatile(
                            "tcgen05.st.sync.aligned.16x256b.x8.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};"
                            :: "r"(s1_s_y_0), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[0])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[1])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[2])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[3])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[4])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[5])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[6])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[7])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[8])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[9])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[10])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[11])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[12])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[13])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[14])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[15])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[16])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[17])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[18])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[19])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[20])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[21])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[22])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[23])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[24])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[25])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[26])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[27])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[28])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[29])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[30])), "r"(*reinterpret_cast<const uint32_t*>(&s1a_y_0[31])));
                        asm volatile(
                            "tcgen05.st.sync.aligned.16x256b.x8.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};"
                            :: "r"(s1_s_y_0 + 64), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[0])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[1])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[2])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[3])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[4])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[5])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[6])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[7])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[8])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[9])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[10])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[11])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[12])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[13])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[14])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[15])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[16])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[17])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[18])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[19])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[20])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[21])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[22])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[23])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[24])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[25])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[26])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[27])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[28])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[29])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[30])), "r"(*reinterpret_cast<const uint32_t*>(&s1b_y_0[31])));
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        alignas(8) unsigned int sew_y[16];
                        #pragma unroll
                        for (int sk8_y = 0; sk8_y < 8; sk8_y++) {
                            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&sew_y[sk8_y * 2])), "=r"(*reinterpret_cast<uint32_t*>(&sew_y[(sk8_y * 2) + 1]))
                                : "r"(smem_ecs_addr + (unsigned int)((sgb0_y + sk8_y * 8 + lane_quad0_y * 2) * 4)));
                        }
                        mbarrier_wait(zks_hi_full_addr, _phase_zks_hi_full_0);
                        _phase_zks_hi_full_0 ^= 1;
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        alignas(8) float s2_y_0[32];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[1])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[2])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[3])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[5])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[6])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[7])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[8])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[9])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[10])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[11])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[12])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[13])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[14])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[15])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[16])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[17])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[18])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[19])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[20])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[21])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[22])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[23])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[24])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[25])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[26])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[27])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[28])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[29])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[30])), "=r"(*reinterpret_cast<uint32_t*>(&s2_y_0[31]))
                            : "r"(taddr + (unsigned int)rl16_0_y + 448));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        #pragma unroll
                        for (int sp2_y_0 = 0; sp2_y_0 < 16; sp2_y_0++) {
                            float2 _f32x2_mul_a_15 = make_float2(s2_y_0[sp2_y_0 * 2], s2_y_0[sp2_y_0 * 2 + 1]);
                            float2 _f32x2_mul_b_16 = make_float2(__uint_as_float(sew_y[sp2_y_0 / 2 * 2]), __uint_as_float(sew_y[sp2_y_0 / 2 * 2 + 1]));
                            float2 ske_y_0;
                            asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ske_y_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_15), "l"(*(const unsigned long long*)&_f32x2_mul_b_16));
                            s2_y_0[sp2_y_0 * 2] = ske_y_0.x;
                            s2_y_0[sp2_y_0 * 2 + 1] = ske_y_0.y;
                        }
                        alignas(8) unsigned int s2b_y_0[16];
                        #pragma unroll
                        for (int _lp = 0; _lp < 16; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(s2_y_0[_lp*2 + 0], s2_y_0[_lp*2+1 + 0]));
                            s2b_y_0[_lp] = *(uint32_t*)&_bf2;
                        }
                        alignas(8) unsigned int s2y_y_0[16];
                        #pragma unroll
                        for (int sp3_y_0 = 0; sp3_y_0 < 16; sp3_y_0++) {
                            uint32_t syw_y_0;
                            asm volatile("sub.rn.bf16x2 %0, %1, %2;" : "=r"(syw_y_0) : "r"(0), "r"(s2b_y_0[sp3_y_0]));
                            s2y_y_0[sp3_y_0] = syw_y_0;
                        }
                        asm volatile(
                            "tcgen05.st.sync.aligned.16x128b.x8.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                            :: "r"(taddr + (unsigned int)rl16_0_y + 320), "r"(*reinterpret_cast<const uint32_t*>(&s2y_y_0[0])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_y_0[1])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_y_0[2])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_y_0[3])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_y_0[4])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_y_0[5])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_y_0[6])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_y_0[7])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_y_0[8])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_y_0[9])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_y_0[10])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_y_0[11])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_y_0[12])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_y_0[13])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_y_0[14])), "r"(*reinterpret_cast<const uint32_t*>(&s2y_y_0[15])));
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        mbarrier_arrive(zy_hi_ready_addr);
                        alignas(8) unsigned int sbw_y[16];
                        alignas(8) unsigned int sdw_y[16];
                        #pragma unroll
                        for (int sk83_y = 0; sk83_y < 8; sk83_y++) {
                            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&sbw_y[sk83_y * 2])), "=r"(*reinterpret_cast<uint32_t*>(&sbw_y[(sk83_y * 2) + 1]))
                                : "r"(smem_beta_addr + (unsigned int)((sgb0_y + sk83_y * 8 + lane_quad0_y * 2) * 4)));
                            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&sdw_y[sk83_y * 2])), "=r"(*reinterpret_cast<uint32_t*>(&sdw_y[(sk83_y * 2) + 1]))
                                : "r"(smem_edec_addr + (unsigned int)((sgb0_y + sk83_y * 8 + lane_quad0_y * 2) * 4)));
                        }
                        mbarrier_wait(zu_hi_full_addr, _phase_zu_hi_full_0);
                        _phase_zu_hi_full_0 ^= 1;
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        alignas(8) float su3_y_0[32];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[1])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[2])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[3])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[5])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[6])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[7])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[8])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[9])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[10])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[11])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[12])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[13])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[14])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[15])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[16])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[17])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[18])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[19])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[20])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[21])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[22])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[23])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[24])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[25])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[26])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[27])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[28])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[29])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[30])), "=r"(*reinterpret_cast<uint32_t*>(&su3_y_0[31]))
                            : "r"(taddr + (unsigned int)rl16_0_y + 448));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        #pragma unroll
                        for (int sp4_y_0 = 0; sp4_y_0 < 16; sp4_y_0++) {
                            float2 _f32x2_mul_a_17 = make_float2(su3_y_0[sp4_y_0 * 2], su3_y_0[sp4_y_0 * 2 + 1]);
                            float2 _f32x2_mul_b_18 = make_float2(__uint_as_float(sbw_y[sp4_y_0 / 2 * 2]), __uint_as_float(sbw_y[sp4_y_0 / 2 * 2 + 1]));
                            float2 sub2_y_0;
                            asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&sub2_y_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_17), "l"(*(const unsigned long long*)&_f32x2_mul_b_18));
                            su3_y_0[sp4_y_0 * 2] = sub2_y_0.x;
                            su3_y_0[sp4_y_0 * 2 + 1] = sub2_y_0.y;
                        }
                        alignas(8) unsigned int suib_y_0[16];
                        #pragma unroll
                        for (int _lp = 0; _lp < 16; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(su3_y_0[_lp*2 + 0], su3_y_0[_lp*2+1 + 0]));
                            suib_y_0[_lp] = *(uint32_t*)&_bf2;
                        }
                        asm volatile(
                            "tcgen05.st.sync.aligned.16x128b.x8.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                            :: "r"(taddr + (unsigned int)rl16_0_y + 320), "r"(*reinterpret_cast<const uint32_t*>(&suib_y_0[0])), "r"(*reinterpret_cast<const uint32_t*>(&suib_y_0[1])), "r"(*reinterpret_cast<const uint32_t*>(&suib_y_0[2])), "r"(*reinterpret_cast<const uint32_t*>(&suib_y_0[3])), "r"(*reinterpret_cast<const uint32_t*>(&suib_y_0[4])), "r"(*reinterpret_cast<const uint32_t*>(&suib_y_0[5])), "r"(*reinterpret_cast<const uint32_t*>(&suib_y_0[6])), "r"(*reinterpret_cast<const uint32_t*>(&suib_y_0[7])), "r"(*reinterpret_cast<const uint32_t*>(&suib_y_0[8])), "r"(*reinterpret_cast<const uint32_t*>(&suib_y_0[9])), "r"(*reinterpret_cast<const uint32_t*>(&suib_y_0[10])), "r"(*reinterpret_cast<const uint32_t*>(&suib_y_0[11])), "r"(*reinterpret_cast<const uint32_t*>(&suib_y_0[12])), "r"(*reinterpret_cast<const uint32_t*>(&suib_y_0[13])), "r"(*reinterpret_cast<const uint32_t*>(&suib_y_0[14])), "r"(*reinterpret_cast<const uint32_t*>(&suib_y_0[15])));
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        mbarrier_arrive(zuimg_hi_ready_addr);
                        if (shead0_y != 0) {
                            alignas(8) unsigned int sew5_y_0[16];
                            #pragma unroll
                            for (int sk85_y_0 = 0; sk85_y_0 < 8; sk85_y_0++) {
                                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&sew5_y_0[sk85_y_0 * 2])), "=r"(*reinterpret_cast<uint32_t*>(&sew5_y_0[(sk85_y_0 * 2) + 1]))
                                    : "r"(smem_ect_addr + (unsigned int)((sgb0_y + sk85_y_0 * 8 + lane_quad0_y * 2) * 4)));
                            }
                            mbarrier_wait(zqs_hi_full_addr, _phase_zqs_hi_full_0);
                            _phase_zqs_hi_full_0 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            alignas(8) float soq_y_0[32];
                            int sq_a_y_0 = taddr + (unsigned int)rl16_0_y + 256;
                            asm volatile(
                                "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[1])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[2])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[3])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[5])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[6])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[7])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[8])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[9])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[10])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[11])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[12])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[13])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[14])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[15])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[16])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[17])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[18])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[19])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[20])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[21])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[22])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[23])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[24])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[25])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[26])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[27])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[28])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[29])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[30])), "=r"(*reinterpret_cast<uint32_t*>(&soq_y_0[31]))
                                : "r"(sq_a_y_0));
                            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                            #pragma unroll
                            for (int sp7_y_0 = 0; sp7_y_0 < 16; sp7_y_0++) {
                                float2 _f32x2_mul_a_19 = make_float2(soq_y_0[sp7_y_0 * 2], soq_y_0[sp7_y_0 * 2 + 1]);
                                float2 _f32x2_mul_b_20 = make_float2(__uint_as_float(sew5_y_0[sp7_y_0 / 2 * 2]), __uint_as_float(sew5_y_0[sp7_y_0 / 2 * 2 + 1]));
                                float2 soq2_y_0;
                                asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&soq2_y_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_19), "l"(*(const unsigned long long*)&_f32x2_mul_b_20));
                                soq_y_0[sp7_y_0 * 2] = soq2_y_0.x;
                                soq_y_0[sp7_y_0 * 2 + 1] = soq2_y_0.y;
                            }
                            if (svt0_y < 64) {
                                #pragma unroll
                                for (int sj1w_y_0 = 0; sj1w_y_0 < 32; sj1w_y_0++) {
                                    int stcw_y_0 = sj1w_y_0 / 4 * 8 + lane_quad0_y * 2 + (sj1w_y_0 & 1);
                                    soq_y_0[sj1w_y_0] = ((stcw_y_0 < svt0_y) ? soq_y_0[sj1w_y_0] : 0.0f);
                                }
                            }
                            asm volatile(
                                "tcgen05.st.sync.aligned.16x256b.x8.b32"
                                " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};"
                                :: "r"(sq_a_y_0), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[0])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[1])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[2])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[3])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[4])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[5])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[6])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[7])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[8])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[9])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[10])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[11])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[12])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[13])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[14])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[15])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[16])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[17])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[18])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[19])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[20])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[21])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[22])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[23])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[24])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[25])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[26])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[27])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[28])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[29])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[30])), "r"(*reinterpret_cast<const uint32_t*>(&soq_y_0[31])));
                            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                            asm volatile("tcgen05.fence::before_thread_sync;");
                            mbarrier_arrive(zqs_hi_scaled_addr);
                        }
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        alignas(8) float sw3_y_0[32];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[1])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[2])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[3])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[5])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[6])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[7])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[8])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[9])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[10])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[11])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[12])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[13])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[14])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[15])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[16])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[17])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[18])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[19])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[20])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[21])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[22])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[23])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[24])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[25])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[26])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[27])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[28])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[29])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[30])), "=r"(*reinterpret_cast<uint32_t*>(&sw3_y_0[31]))
                            : "r"(taddr + (unsigned int)rl16_0_y + 448));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        #pragma unroll
                        for (int sp5_y_0 = 0; sp5_y_0 < 16; sp5_y_0++) {
                            float2 _f32x2_mul_a_21 = make_float2(sw3_y_0[sp5_y_0 * 2], sw3_y_0[sp5_y_0 * 2 + 1]);
                            float2 _f32x2_mul_b_22 = make_float2(__uint_as_float(sbw_y[sp5_y_0 / 2 * 2]), __uint_as_float(sbw_y[sp5_y_0 / 2 * 2 + 1]));
                            float2 sdu1_y_0;
                            asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&sdu1_y_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_21), "l"(*(const unsigned long long*)&_f32x2_mul_b_22));
                            float2 _f32x2_mul_b_23 = make_float2(__uint_as_float(sdw_y[sp5_y_0 / 2 * 2]), __uint_as_float(sdw_y[sp5_y_0 / 2 * 2 + 1]));
                            float2 sdu2_y_0;
                            asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&sdu2_y_0) : "l"(*(const unsigned long long*)&sdu1_y_0), "l"(*(const unsigned long long*)&_f32x2_mul_b_23));
                            sw3_y_0[sp5_y_0 * 2] = sdu2_y_0.x;
                            sw3_y_0[sp5_y_0 * 2 + 1] = sdu2_y_0.y;
                        }
                        alignas(8) unsigned int sdub_y_0[16];
                        #pragma unroll
                        for (int _lp = 0; _lp < 16; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(sw3_y_0[_lp*2 + 0], sw3_y_0[_lp*2+1 + 0]));
                            sdub_y_0[_lp] = *(uint32_t*)&_bf2;
                        }
                        asm volatile(
                            "tcgen05.st.sync.aligned.16x128b.x8.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                            :: "r"(taddr + (unsigned int)rl0_0_y + 448), "r"(*reinterpret_cast<const uint32_t*>(&sdub_y_0[0])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_y_0[1])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_y_0[2])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_y_0[3])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_y_0[4])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_y_0[5])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_y_0[6])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_y_0[7])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_y_0[8])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_y_0[9])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_y_0[10])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_y_0[11])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_y_0[12])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_y_0[13])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_y_0[14])), "r"(*reinterpret_cast<const uint32_t*>(&sdub_y_0[15])));
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        mbarrier_arrive(zdu_hi_ready_addr);
                        if (slast0_y != 0) {
                            mbarrier_wait(zo_full_addr, _phase_zo_full_0_1);
                            _phase_zo_full_0_1 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            alignas(8) float so_lo_y[32];
                            alignas(8) float so_hi_y[32];
                            asm volatile(
                                "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[0])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[1])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[2])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[3])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[4])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[5])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[6])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[7])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[8])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[9])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[10])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[11])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[12])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[13])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[14])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[15])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[16])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[17])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[18])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[19])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[20])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[21])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[22])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[23])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[24])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[25])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[26])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[27])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[28])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[29])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[30])), "=r"(*reinterpret_cast<uint32_t*>(&so_hi_y[31]))
                                : "r"(taddr + (unsigned int)rl16_0_y + 256));
                            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                            asm volatile("tcgen05.fence::before_thread_sync;");
                            mbarrier_arrive(zo_empty_addr);
                            mbarrier_wait(zc_stage_empty_addr, _phase_zc_stage_empty_0_1);
                            _phase_zc_stage_empty_0_1 ^= 1;
                            alignas(8) unsigned int soob_y_0[16];
                            #pragma unroll
                            for (int _lp = 0; _lp < 16; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(so_hi_y[_lp*2 + 0], so_hi_y[_lp*2+1 + 0]));
                                soob_y_0[_lp] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int stg_y_0 = 0; stg_y_0 < 4; stg_y_0++) {
                                int sv_base_y_0 = warp1 * 16 + (mtx0_y & 1) * 8;
                                int stok_y_0 = stg_y_0 * 16 + mtx0_y / 2 * 8 + row_in_mtx0_y;
                                unsigned int sc_st_y_0 = smem_c_addr + 8192 + (unsigned int)(stok_y_0 * 128 + sv_base_y_0 * 2 ^ (stok_y_0 * 128 + sv_base_y_0 * 2 >> 7 & 7) << 4);
                                uint32_t _stmatrix_addr_24 = static_cast<uint32_t>((unsigned long long)sc_st_y_0);
                                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                                    :: "r"(_stmatrix_addr_24), "r"(*reinterpret_cast<const uint32_t*>(&soob_y_0[stg_y_0 * 4])), "r"(*reinterpret_cast<const uint32_t*>(&soob_y_0[stg_y_0 * 4 + 1])), "r"(*reinterpret_cast<const uint32_t*>(&soob_y_0[stg_y_0 * 4 + 2])), "r"(*reinterpret_cast<const uint32_t*>(&soob_y_0[stg_y_0 * 4 + 3]))
                                    : "memory");
                            }
                            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                            mbarrier_arrive(zc_stage_ready_addr);
                        }
                        mbarrier_arrive(gate_empty_cg1_addr + (g_cur1) * 8);
                        g_cur1 += 1;
                        if (g_cur1 == 4) { g_cur1 = 0; _phase_gate_full_1 ^= 1; }
                        scb0_y = scb0_y + 1;
                        if (scb0_y == num_hh) {
                            scb0_y = 0;
                            sblk0_y = sblk0_y + 1;
                        }
                    }
                    long long sst0_y = (long long)num_items * (long long)tcap * 4096ll + (long long)it0_y * 24576ll;
                    mbarrier_wait(zstate_hi_full_addr, _phase_zstate_hi_full_0);
                    _phase_zstate_hi_full_0 ^= 1;
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    #pragma unroll
                    for (int half2_3 = 0; half2_3 < 2; half2_3++) {
                        int fs_addr_3 = taddr + (unsigned int)(rl0_0_y + 256) + (unsigned int)(half2_3 * 64);
                        alignas(8) float fsr_3[32];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[1])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[2])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[3])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[4])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[5])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[6])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[7])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[8])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[9])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[10])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[11])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[12])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[13])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[14])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[15])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[16])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[17])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[18])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[19])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[20])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[21])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[22])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[23])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[24])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[25])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[26])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[27])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[28])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[29])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[30])), "=r"(*reinterpret_cast<uint32_t*>(&fsr_3[31]))
                            : "r"(fs_addr_3));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        #pragma unroll
                        for (int group2_3 = 0; group2_3 < 8; group2_3++) {
                            int j2_2 = 64 + row_top0_y;
                            long long w2_2 = sst0_y + 8192ll + (long long)(half2_3 * 4096 + j2_2 * 32 + ((group2_3 ^ j2_2 & 7) << 2) + lane_quad0_y);
                            alignas(8) unsigned int hw2_2[1];
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2((fsr_3 + group2_3 * 4)[_lp*2 + 0], (fsr_3 + group2_3 * 4)[_lp*2+1 + 0]));
                                hw2_2[_lp] = *(uint32_t*)&_bf2;
                            }
                            alignas(8) float hf2_2[2];
                            #pragma unroll
                            for (int _pair = 0; _pair < 1; _pair++) {
                                (&hf2_2[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(hw2_2[_pair]) << 16);
                                (&hf2_2[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(hw2_2[_pair]) & 0xffff0000u);
                            }
                            hf2_2[0] = fsr_3[group2_3 * 4] - hf2_2[0];
                            hf2_2[1] = fsr_3[group2_3 * 4 + 1] - hf2_2[1];
                            alignas(8) unsigned int lw2_2[1];
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(hf2_2[_lp*2 + 0], hf2_2[_lp*2+1 + 0]));
                                lw2_2[_lp] = *(uint32_t*)&_bf2;
                            }
                            *(reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws) + w2_2) + (0)) = hw2_2[0];
                            *(reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws) + (w2_2 + 8192ll)) + (0)) = lw2_2[0];
                            int j2_3 = 64 + row_top0_y + 8;
                            long long w2_3 = sst0_y + 8192ll + (long long)(half2_3 * 4096 + j2_3 * 32 + ((group2_3 ^ j2_3 & 7) << 2) + lane_quad0_y);
                            alignas(8) unsigned int hw2_3[1];
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2((fsr_3 + (group2_3 * 4 + 2))[_lp*2 + 0], (fsr_3 + (group2_3 * 4 + 2))[_lp*2+1 + 0]));
                                hw2_3[_lp] = *(uint32_t*)&_bf2;
                            }
                            alignas(8) float hf2_3[2];
                            #pragma unroll
                            for (int _pair = 0; _pair < 1; _pair++) {
                                (&hf2_3[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(hw2_3[_pair]) << 16);
                                (&hf2_3[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(hw2_3[_pair]) & 0xffff0000u);
                            }
                            hf2_3[0] = fsr_3[group2_3 * 4 + 2] - hf2_3[0];
                            hf2_3[1] = fsr_3[group2_3 * 4 + 2 + 1] - hf2_3[1];
                            alignas(8) unsigned int lw2_3[1];
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(hf2_3[_lp*2 + 0], hf2_3[_lp*2+1 + 0]));
                                lw2_3[_lp] = *(uint32_t*)&_bf2;
                            }
                            *(reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws) + w2_3) + (0)) = hw2_3[0];
                            *(reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws) + (w2_3 + 8192ll)) + (0)) = lw2_3[0];
                        }
                    }
                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                    if (warp1 == 0 && lane == 0) {
                        __threadfence();
                        asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (num_items * tcap * 4096 + num_items * 24576 + (int)it0_y))), "r"(static_cast<unsigned int>(1)) : "memory");
                    }
                    asm volatile("tcgen05.fence::before_thread_sync;");
                }
            }
            asm volatile("barrier.sync 7, 256;" ::: "memory");
            asm volatile("tcgen05.fence::after_thread_sync;");
            unsigned int _phase_zt_ifull = 0;
            unsigned int _phase_zt_afull_0 = 0;
            unsigned int _phase_zc_cfull = 0;
            unsigned int _phase_zc_aempty = 1;
            unsigned int _phase_zc_afull = 0;
            if (smem_scan[0] == 0 && smem_zx[1] != 0) {
                int zt_tt = num_items * 4 + num_seqs + 2 + 0;
                int zt_U = items[zt_tt];
                int zt_tc = zt_tt + 4 + 3 * zt_U;
                int zt_to = zt_tc + 4 * items[zt_tt + 2];
                int zt_role = items[zt_to + (int)num_bids + 1 + (int)bid];
                if (zt_role >= 0) {
                    int zh_w = tid - 128 >> 5;
                    int zh_tt = num_items * 4 + num_seqs + 2 + 0;
                    int zh_pm = items[zh_tt + 3];
                    int zh_s0 = items[zh_tt + 4 + 3 * (zt_role >> 8)];
                    int zh_z0 = items[zh_tt + 5 + 3 * (zt_role >> 8)];
                    int zh_P = items[zh_tt + 6 + 3 * (zt_role >> 8)];
                    int zh_seq = items[zh_s0 * 4];
                    int zh_head = items[zh_s0 * 4 + 1] & 65535;
                    int zh_v0 = (zt_role & 255) * 32;
                    long long zh_st = (long long)num_items * (long long)tcap * 4096ll;
                    float* zh_f = reinterpret_cast<float*>(cws);
                    long long zh_col = (long long)(zh_v0 * 128 + (tid - 128));
                    int zh_xf = num_items * tcap * 4096 + num_items * 24576 + num_items + (zt_role >> 8) * zh_pm;
                    int zh_lb = zh_tt + 4 + 3 * items[zh_tt] + 4 * items[zh_tt + 2] + 2 * (int)num_bids + 1 + (zt_role >> 8) * zh_pm;
                    unsigned int it_cur = 0;
                    alignas(8) float zh_x[32];
                    alignas(8) float zh_za[32];
                    alignas(8) float zh_zb[32];
                    if (zh_w == 0) {
                        if (lane == 0) {
                            {
                                unsigned int _poll_v_25;
                                const unsigned long long _poll_t0_25 = clock64();
                                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_poll_v_25) : "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (num_items * tcap * 4096 + num_items * 24576 + zh_z0))) : "memory");
                                while (_poll_v_25 < static_cast<unsigned int>(4)) {
                                    const unsigned long long _poll_now_25 = clock64();
                                    if (_poll_now_25 - _poll_t0_25 > 17179869184ull) {
                                        asm volatile("trap;" ::: "memory");
                                    }
                                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_poll_v_25) : "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (num_items * tcap * 4096 + num_items * 24576 + zh_z0))) : "memory");
                                }
                            }
                        }
                        if (lane == 31) {
                            {
                                unsigned int _poll_v_26;
                                const unsigned long long _poll_t0_26 = clock64();
                                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_poll_v_26) : "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (num_items * tcap * 4096 + num_items * 24576 + zh_s0))) : "memory");
                                while (_poll_v_26 < static_cast<unsigned int>(1)) {
                                    const unsigned long long _poll_now_26 = clock64();
                                    if (_poll_now_26 - _poll_t0_26 > 17179869184ull) {
                                        asm volatile("trap;" ::: "memory");
                                    }
                                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_poll_v_26) : "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (num_items * tcap * 4096 + num_items * 24576 + zh_s0))) : "memory");
                                }
                            }
                        }
                        __syncwarp();
                        if (elect_sync()) {
                            asm volatile("fence.proxy.async.global;" ::: "memory");
                            mbarrier_arrive_expect_tx(zt_ifull_addr + (it_cur) * 8, 65536);
                            cp_async_bulk_gmem2smem(smem_zt_ih_addr, reinterpret_cast<const void*>(cws + ((zh_st + (long long)zh_z0 * 24576ll) * 4ll + 32768ll)), 65536, zt_ifull_addr + (it_cur) * 8);
                        }
                    }
                    asm volatile("barrier.sync 5, 128;" ::: "memory");
                    long long zh_xw = zh_st + (long long)zh_s0 * 24576ll + zh_col;
                    long long zh_zw = zh_st + (long long)zh_z0 * 24576ll + zh_col;
                    #pragma unroll
                    for (int zh_j0 = 0; zh_j0 < 32; zh_j0++) {
                        {
                            zh_x[zh_j0] = *reinterpret_cast<const float*>(zh_f + (zh_xw + (long long)(zh_j0 * 128)));
                        }
                        {
                            zh_za[zh_j0] = *reinterpret_cast<const float*>(zh_f + (zh_zw + (long long)(zh_j0 * 128)));
                        }
                    }
                    int zh_ka = (tid - 128 >> 6) * 4096 + (tid - 128 & 7) * 2;
                    int zh_kc = (tid - 128 & 63) >> 3;
                    #pragma unroll 1
                    for (int zh_p0 = 1; zh_p0 < zh_P; zh_p0 += 2) {
                        int zh_p_0 = zh_p0;
                        if (zh_p_0 < zh_P) {
                            int zh_it_0 = zh_z0 + zh_p_0 - 1;
                            int zh_in_0 = items[zh_lb + zh_p_0];
                            unsigned int zh_xa_0 = smem_zt_xh_addr + (unsigned int)zh_ka;
                            #pragma unroll
                            for (int zh_j_0 = 0; zh_j_0 < 32; zh_j_0++) {
                                __nv_bfloat16 zh_hb_0 = zh_x[zh_j_0];
                                __nv_bfloat16 zh_lb_0 = zh_x[zh_j_0] - (float)zh_hb_0;
                                unsigned int zh_o_0 = zh_xa_0 + (unsigned int)(zh_j_0 * 128 + ((zh_kc ^ zh_j_0 & 7) << 4));
                                {
                                    __nv_bfloat16 _bval_27 = __float2bfloat16_rn(zh_hb_0);
                                    uint16_t _bits_27 = *(uint16_t*)&_bval_27;
                                    uint32_t _addr_27 = static_cast<uint32_t>(zh_o_0);
                                    asm volatile("st.shared.b16 [%0], %1;" :: "r"(_addr_27), "h"(_bits_27) : "memory");
                                }
                                {
                                    __nv_bfloat16 _bval_28 = __float2bfloat16_rn(zh_lb_0);
                                    uint16_t _bits_28 = *(uint16_t*)&_bval_28;
                                    uint32_t _addr_28 = static_cast<uint32_t>(zh_o_0 + 8192);
                                    asm volatile("st.shared.b16 [%0], %1;" :: "r"(_addr_28), "h"(_bits_28) : "memory");
                                }
                            }
                            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                            asm volatile("tcgen05.fence::before_thread_sync;");
                            asm volatile("barrier.sync 5, 128;" ::: "memory");
                            if (zh_w == 0) {
                                mbarrier_wait(zt_ifull_addr + (it_cur) * 8, _phase_zt_ifull);
                                asm volatile("tcgen05.fence::after_thread_sync;");
                                int zh_ah0_0 = make_warp_uniform(((((smem_zt_ih_addr) >> 4) & 0x3FFF) | 0x4000000) + (it_cur) * 4096);
                                int zh_ah1_0 = make_warp_uniform(((((smem_zt_ih_addr + 8192) >> 4) & 0x3FFF) | 0x4000000) + (it_cur) * 4096);
                                int zh_al0_0 = make_warp_uniform(((((smem_zt_il_addr) >> 4) & 0x3FFF) | 0x4000000) + (it_cur) * 4096);
                                int zh_al1_0 = make_warp_uniform(((((smem_zt_il_addr + 8192) >> 4) & 0x3FFF) | 0x4000000) + (it_cur) * 4096);
                                int zh_bh0_0 = make_warp_uniform((((smem_zt_xh_addr) >> 4) & 0x3FFF) + (0) * 1024);
                                int zh_bh1_0 = make_warp_uniform((((smem_zt_xh_addr + 4096) >> 4) & 0x3FFF) + (0) * 1024);
                                int zh_bl0_0 = make_warp_uniform((((smem_zt_xl_addr) >> 4) & 0x3FFF) + (0) * 1024);
                                int zh_bl1_0 = make_warp_uniform((((smem_zt_xl_addr + 4096) >> 4) & 0x3FFF) + (0) * 1024);
                                uint32_t _elected_29 = elect_sync();
                                asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 134775952;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(zh_ah0_0), "r"(zh_bh0_0), "r"(tmem_zt), "r"(0), "r"(_elected_29) : "memory");
                                asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 134775952;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(zh_ah1_0), "r"(zh_bh1_0), "r"(tmem_zt), "r"(1), "r"(_elected_29) : "memory");
                                asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 134775952;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(zh_al0_0), "r"(zh_bh0_0), "r"(tmem_zt), "r"(1), "r"(_elected_29) : "memory");
                                asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 134775952;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(zh_al1_0), "r"(zh_bh1_0), "r"(tmem_zt), "r"(1), "r"(_elected_29) : "memory");
                                asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 134775952;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(zh_ah0_0), "r"(zh_bl0_0), "r"(tmem_zt), "r"(1), "r"(_elected_29) : "memory");
                                asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 134775952;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(zh_ah1_0), "r"(zh_bl1_0), "r"(tmem_zt), "r"(1), "r"(_elected_29) : "memory");
                                tcgen05_commit_leader(zt_afull_addr, _elected_29);
                                if (zh_p_0 < zh_P - 1) {
                                    if (elect_sync()) {
                                        {
                                            unsigned int _poll_v_30;
                                            const unsigned long long _poll_t0_30 = clock64();
                                            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_poll_v_30) : "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (num_items * tcap * 4096 + num_items * 24576 + zh_in_0))) : "memory");
                                            while (_poll_v_30 < static_cast<unsigned int>(4)) {
                                                const unsigned long long _poll_now_30 = clock64();
                                                if (_poll_now_30 - _poll_t0_30 > 17179869184ull) {
                                                    asm volatile("trap;" ::: "memory");
                                                }
                                                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_poll_v_30) : "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (num_items * tcap * 4096 + num_items * 24576 + zh_in_0))) : "memory");
                                            }
                                        }
                                        asm volatile("fence.proxy.async.global;" ::: "memory");
                                        mbarrier_arrive_expect_tx(zt_ifull_addr + (((it_cur + 1 < 2) ? it_cur + 1 : (unsigned int)0)) * 8, 65536);
                                        cp_async_bulk_gmem2smem(smem_zt_ih_addr + ((it_cur + 1 < 2) ? it_cur + 1 : (unsigned int)0) * 65536, reinterpret_cast<const void*>(cws + ((zh_st + (long long)zh_in_0 * 24576ll) * 4ll + 32768ll)), 65536, zt_ifull_addr + (((it_cur + 1 < 2) ? it_cur + 1 : (unsigned int)0)) * 8);
                                    }
                                }
                            }
                            if (zh_w == 1) {
                                long long zh_xs_0 = ((long long)(num_items * tcap * 4096 + num_items * 24576 + (num_items + smem_zx[1] * smem_zx[2] + 1)) * 4ll + 1023ll) / 1024ll * 1024ll + ((long long)(zt_role >> 8) * (long long)items[num_items * 4 + num_seqs + 2 + 0 + 3] + (long long)zh_p_0) * 32768ll;
                                if (elect_sync()) {
                                    {
                                        void* _cpbulk_dst_31 = reinterpret_cast<void*>(cws + (zh_xs_0 + (long long)(zh_v0 * 128)));
                                        asm volatile(
                                            "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                                            :: "l"(_cpbulk_dst_31), "r"(smem_zt_xh_addr + 0), "r"((uint32_t)(4096))
                                            : "memory");
                                    }
                                    {
                                        void* _cpbulk_dst_32 = reinterpret_cast<void*>(cws + (zh_xs_0 + (long long)(8192 + zh_v0 * 128)));
                                        asm volatile(
                                            "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                                            :: "l"(_cpbulk_dst_32), "r"(smem_zt_xh_addr + 4096), "r"((uint32_t)(4096))
                                            : "memory");
                                    }
                                    {
                                        void* _cpbulk_dst_33 = reinterpret_cast<void*>(cws + (zh_xs_0 + (long long)(16384 + zh_v0 * 128)));
                                        asm volatile(
                                            "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                                            :: "l"(_cpbulk_dst_33), "r"(smem_zt_xh_addr + 8192), "r"((uint32_t)(4096))
                                            : "memory");
                                    }
                                    {
                                        void* _cpbulk_dst_34 = reinterpret_cast<void*>(cws + (zh_xs_0 + (long long)(24576 + zh_v0 * 128)));
                                        asm volatile(
                                            "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                                            :: "l"(_cpbulk_dst_34), "r"(smem_zt_xh_addr + 12288), "r"((uint32_t)(4096))
                                            : "memory");
                                    }
                                    asm volatile("cp.async.bulk.commit_group;");
                                }
                            }
                            if (zh_p_0 < zh_P - 1) {
                                if (zh_w != 0) {
                                    if (elect_sync()) {
                                        {
                                            unsigned int _poll_v_35;
                                            const unsigned long long _poll_t0_35 = clock64();
                                            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_poll_v_35) : "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (num_items * tcap * 4096 + num_items * 24576 + zh_in_0))) : "memory");
                                            while (_poll_v_35 < static_cast<unsigned int>(4)) {
                                                const unsigned long long _poll_now_35 = clock64();
                                                if (_poll_now_35 - _poll_t0_35 > 17179869184ull) {
                                                    asm volatile("trap;" ::: "memory");
                                                }
                                                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_poll_v_35) : "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (num_items * tcap * 4096 + num_items * 24576 + zh_in_0))) : "memory");
                                            }
                                        }
                                    }
                                }
                                __syncwarp();
                            }
                            if (zh_p_0 < zh_P - 1) {
                                long long zh_zw1_0 = zh_st + (long long)zh_in_0 * 24576ll + zh_col;
                                #pragma unroll
                                for (int zh_j1_0 = 0; zh_j1_0 < 32; zh_j1_0++) {
                                    {
                                        zh_zb[zh_j1_0] = *reinterpret_cast<const float*>(zh_f + (zh_zw1_0 + (long long)(zh_j1_0 * 128)));
                                    }
                                }
                            }
                            if (zh_w == 1) {
                                if (elect_sync()) {
                                    asm volatile("cp.async.bulk.wait_group 0;");
                                    asm volatile("fence.proxy.async.global;" ::: "memory");
                                    __threadfence();
                                    asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (zh_xf + zh_p_0))), "r"(static_cast<unsigned int>(1)) : "memory");
                                }
                            }
                            mbarrier_wait(zt_afull_addr, _phase_zt_afull_0);
                            _phase_zt_afull_0 ^= 1;
                            it_cur += 1;
                            if (it_cur == 2) { it_cur = 0; _phase_zt_ifull ^= 1; }
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            alignas(8) float zh_acc_0[32];
                            asm volatile(
                                "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                : "=f"(zh_acc_0[0]), "=f"(zh_acc_0[1]), "=f"(zh_acc_0[2]), "=f"(zh_acc_0[3]), "=f"(zh_acc_0[4]), "=f"(zh_acc_0[5]), "=f"(zh_acc_0[6]), "=f"(zh_acc_0[7]), "=f"(zh_acc_0[8]), "=f"(zh_acc_0[9]), "=f"(zh_acc_0[10]), "=f"(zh_acc_0[11]), "=f"(zh_acc_0[12]), "=f"(zh_acc_0[13]), "=f"(zh_acc_0[14]), "=f"(zh_acc_0[15]), "=f"(zh_acc_0[16]), "=f"(zh_acc_0[17]), "=f"(zh_acc_0[18]), "=f"(zh_acc_0[19]), "=f"(zh_acc_0[20]), "=f"(zh_acc_0[21]), "=f"(zh_acc_0[22]), "=f"(zh_acc_0[23]), "=f"(zh_acc_0[24]), "=f"(zh_acc_0[25]), "=f"(zh_acc_0[26]), "=f"(zh_acc_0[27]), "=f"(zh_acc_0[28]), "=f"(zh_acc_0[29]), "=f"(zh_acc_0[30]), "=f"(zh_acc_0[31])
                                : "r"(taddr + (unsigned int)(zh_w * 32 << 16)));
                            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                            asm volatile("tcgen05.fence::before_thread_sync;");
                            #pragma unroll
                            for (int zh_j2_0 = 0; zh_j2_0 < 32; zh_j2_0++) {
                                zh_x[zh_j2_0] = zh_acc_0[zh_j2_0] + zh_za[zh_j2_0];
                            }
                        }
                        int zh_p_1 = zh_p0 + 1;
                        if (zh_p_1 < zh_P) {
                            int zh_it_1 = zh_z0 + zh_p_1 - 1;
                            int zh_in_1 = items[zh_lb + zh_p_1];
                            unsigned int zh_xa_1 = smem_zt_xh_addr + (unsigned int)(16384 + zh_ka);
                            #pragma unroll
                            for (int zh_j_1 = 0; zh_j_1 < 32; zh_j_1++) {
                                __nv_bfloat16 zh_hb_1 = zh_x[zh_j_1];
                                __nv_bfloat16 zh_lb_1 = zh_x[zh_j_1] - (float)zh_hb_1;
                                unsigned int zh_o_1 = zh_xa_1 + (unsigned int)(zh_j_1 * 128 + ((zh_kc ^ zh_j_1 & 7) << 4));
                                {
                                    __nv_bfloat16 _bval_36 = __float2bfloat16_rn(zh_hb_1);
                                    uint16_t _bits_36 = *(uint16_t*)&_bval_36;
                                    uint32_t _addr_36 = static_cast<uint32_t>(zh_o_1);
                                    asm volatile("st.shared.b16 [%0], %1;" :: "r"(_addr_36), "h"(_bits_36) : "memory");
                                }
                                {
                                    __nv_bfloat16 _bval_37 = __float2bfloat16_rn(zh_lb_1);
                                    uint16_t _bits_37 = *(uint16_t*)&_bval_37;
                                    uint32_t _addr_37 = static_cast<uint32_t>(zh_o_1 + 8192);
                                    asm volatile("st.shared.b16 [%0], %1;" :: "r"(_addr_37), "h"(_bits_37) : "memory");
                                }
                            }
                            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                            asm volatile("tcgen05.fence::before_thread_sync;");
                            asm volatile("barrier.sync 5, 128;" ::: "memory");
                            if (zh_w == 0) {
                                mbarrier_wait(zt_ifull_addr + (it_cur) * 8, _phase_zt_ifull);
                                asm volatile("tcgen05.fence::after_thread_sync;");
                                int zh_ah0_1 = make_warp_uniform(((((smem_zt_ih_addr) >> 4) & 0x3FFF) | 0x4000000) + (it_cur) * 4096);
                                int zh_ah1_1 = make_warp_uniform(((((smem_zt_ih_addr + 8192) >> 4) & 0x3FFF) | 0x4000000) + (it_cur) * 4096);
                                int zh_al0_1 = make_warp_uniform(((((smem_zt_il_addr) >> 4) & 0x3FFF) | 0x4000000) + (it_cur) * 4096);
                                int zh_al1_1 = make_warp_uniform(((((smem_zt_il_addr + 8192) >> 4) & 0x3FFF) | 0x4000000) + (it_cur) * 4096);
                                int zh_bh0_1 = make_warp_uniform((((smem_zt_xh_addr) >> 4) & 0x3FFF) + (1) * 1024);
                                int zh_bh1_1 = make_warp_uniform((((smem_zt_xh_addr + 4096) >> 4) & 0x3FFF) + (1) * 1024);
                                int zh_bl0_1 = make_warp_uniform((((smem_zt_xl_addr) >> 4) & 0x3FFF) + (1) * 1024);
                                int zh_bl1_1 = make_warp_uniform((((smem_zt_xl_addr + 4096) >> 4) & 0x3FFF) + (1) * 1024);
                                uint32_t _elected_38 = elect_sync();
                                asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 134775952;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(zh_ah0_1), "r"(zh_bh0_1), "r"(tmem_zt), "r"(0), "r"(_elected_38) : "memory");
                                asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 134775952;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(zh_ah1_1), "r"(zh_bh1_1), "r"(tmem_zt), "r"(1), "r"(_elected_38) : "memory");
                                asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 134775952;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(zh_al0_1), "r"(zh_bh0_1), "r"(tmem_zt), "r"(1), "r"(_elected_38) : "memory");
                                asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 134775952;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(zh_al1_1), "r"(zh_bh1_1), "r"(tmem_zt), "r"(1), "r"(_elected_38) : "memory");
                                asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 134775952;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(zh_ah0_1), "r"(zh_bl0_1), "r"(tmem_zt), "r"(1), "r"(_elected_38) : "memory");
                                asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 134775952;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 128;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(zh_ah1_1), "r"(zh_bl1_1), "r"(tmem_zt), "r"(1), "r"(_elected_38) : "memory");
                                tcgen05_commit_leader(zt_afull_addr, _elected_38);
                                if (zh_p_1 < zh_P - 1) {
                                    if (elect_sync()) {
                                        {
                                            unsigned int _poll_v_39;
                                            const unsigned long long _poll_t0_39 = clock64();
                                            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_poll_v_39) : "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (num_items * tcap * 4096 + num_items * 24576 + zh_in_1))) : "memory");
                                            while (_poll_v_39 < static_cast<unsigned int>(4)) {
                                                const unsigned long long _poll_now_39 = clock64();
                                                if (_poll_now_39 - _poll_t0_39 > 17179869184ull) {
                                                    asm volatile("trap;" ::: "memory");
                                                }
                                                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_poll_v_39) : "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (num_items * tcap * 4096 + num_items * 24576 + zh_in_1))) : "memory");
                                            }
                                        }
                                        asm volatile("fence.proxy.async.global;" ::: "memory");
                                        mbarrier_arrive_expect_tx(zt_ifull_addr + (((it_cur + 1 < 2) ? it_cur + 1 : (unsigned int)0)) * 8, 65536);
                                        cp_async_bulk_gmem2smem(smem_zt_ih_addr + ((it_cur + 1 < 2) ? it_cur + 1 : (unsigned int)0) * 65536, reinterpret_cast<const void*>(cws + ((zh_st + (long long)zh_in_1 * 24576ll) * 4ll + 32768ll)), 65536, zt_ifull_addr + (((it_cur + 1 < 2) ? it_cur + 1 : (unsigned int)0)) * 8);
                                    }
                                }
                            }
                            if (zh_w == 1) {
                                long long zh_xs_1 = ((long long)(num_items * tcap * 4096 + num_items * 24576 + (num_items + smem_zx[1] * smem_zx[2] + 1)) * 4ll + 1023ll) / 1024ll * 1024ll + ((long long)(zt_role >> 8) * (long long)items[num_items * 4 + num_seqs + 2 + 0 + 3] + (long long)zh_p_1) * 32768ll;
                                if (elect_sync()) {
                                    {
                                        void* _cpbulk_dst_40 = reinterpret_cast<void*>(cws + (zh_xs_1 + (long long)(zh_v0 * 128)));
                                        asm volatile(
                                            "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                                            :: "l"(_cpbulk_dst_40), "r"(smem_zt_xh_addr + 16384), "r"((uint32_t)(4096))
                                            : "memory");
                                    }
                                    {
                                        void* _cpbulk_dst_41 = reinterpret_cast<void*>(cws + (zh_xs_1 + (long long)(8192 + zh_v0 * 128)));
                                        asm volatile(
                                            "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                                            :: "l"(_cpbulk_dst_41), "r"(smem_zt_xh_addr + 20480), "r"((uint32_t)(4096))
                                            : "memory");
                                    }
                                    {
                                        void* _cpbulk_dst_42 = reinterpret_cast<void*>(cws + (zh_xs_1 + (long long)(16384 + zh_v0 * 128)));
                                        asm volatile(
                                            "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                                            :: "l"(_cpbulk_dst_42), "r"(smem_zt_xh_addr + 24576), "r"((uint32_t)(4096))
                                            : "memory");
                                    }
                                    {
                                        void* _cpbulk_dst_43 = reinterpret_cast<void*>(cws + (zh_xs_1 + (long long)(24576 + zh_v0 * 128)));
                                        asm volatile(
                                            "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                                            :: "l"(_cpbulk_dst_43), "r"(smem_zt_xh_addr + 28672), "r"((uint32_t)(4096))
                                            : "memory");
                                    }
                                    asm volatile("cp.async.bulk.commit_group;");
                                }
                            }
                            if (zh_p_1 < zh_P - 1) {
                                if (zh_w != 0) {
                                    if (elect_sync()) {
                                        {
                                            unsigned int _poll_v_44;
                                            const unsigned long long _poll_t0_44 = clock64();
                                            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_poll_v_44) : "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (num_items * tcap * 4096 + num_items * 24576 + zh_in_1))) : "memory");
                                            while (_poll_v_44 < static_cast<unsigned int>(4)) {
                                                const unsigned long long _poll_now_44 = clock64();
                                                if (_poll_now_44 - _poll_t0_44 > 17179869184ull) {
                                                    asm volatile("trap;" ::: "memory");
                                                }
                                                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_poll_v_44) : "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (num_items * tcap * 4096 + num_items * 24576 + zh_in_1))) : "memory");
                                            }
                                        }
                                    }
                                }
                                __syncwarp();
                            }
                            if (zh_p_1 < zh_P - 1) {
                                long long zh_zw1_1 = zh_st + (long long)zh_in_1 * 24576ll + zh_col;
                                #pragma unroll
                                for (int zh_j1_1 = 0; zh_j1_1 < 32; zh_j1_1++) {
                                    {
                                        zh_za[zh_j1_1] = *reinterpret_cast<const float*>(zh_f + (zh_zw1_1 + (long long)(zh_j1_1 * 128)));
                                    }
                                }
                            }
                            if (zh_w == 1) {
                                if (elect_sync()) {
                                    asm volatile("cp.async.bulk.wait_group 0;");
                                    asm volatile("fence.proxy.async.global;" ::: "memory");
                                    __threadfence();
                                    asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (zh_xf + zh_p_1))), "r"(static_cast<unsigned int>(1)) : "memory");
                                }
                            }
                            mbarrier_wait(zt_afull_addr, _phase_zt_afull_0);
                            _phase_zt_afull_0 ^= 1;
                            it_cur += 1;
                            if (it_cur == 2) { it_cur = 0; _phase_zt_ifull ^= 1; }
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            alignas(8) float zh_acc_1[32];
                            asm volatile(
                                "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                : "=f"(zh_acc_1[0]), "=f"(zh_acc_1[1]), "=f"(zh_acc_1[2]), "=f"(zh_acc_1[3]), "=f"(zh_acc_1[4]), "=f"(zh_acc_1[5]), "=f"(zh_acc_1[6]), "=f"(zh_acc_1[7]), "=f"(zh_acc_1[8]), "=f"(zh_acc_1[9]), "=f"(zh_acc_1[10]), "=f"(zh_acc_1[11]), "=f"(zh_acc_1[12]), "=f"(zh_acc_1[13]), "=f"(zh_acc_1[14]), "=f"(zh_acc_1[15]), "=f"(zh_acc_1[16]), "=f"(zh_acc_1[17]), "=f"(zh_acc_1[18]), "=f"(zh_acc_1[19]), "=f"(zh_acc_1[20]), "=f"(zh_acc_1[21]), "=f"(zh_acc_1[22]), "=f"(zh_acc_1[23]), "=f"(zh_acc_1[24]), "=f"(zh_acc_1[25]), "=f"(zh_acc_1[26]), "=f"(zh_acc_1[27]), "=f"(zh_acc_1[28]), "=f"(zh_acc_1[29]), "=f"(zh_acc_1[30]), "=f"(zh_acc_1[31])
                                : "r"(taddr + (unsigned int)(zh_w * 32 << 16)));
                            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                            asm volatile("tcgen05.fence::before_thread_sync;");
                            #pragma unroll
                            for (int zh_j2_1 = 0; zh_j2_1 < 32; zh_j2_1++) {
                                zh_x[zh_j2_1] = zh_acc_1[zh_j2_1] + zh_zb[zh_j2_1];
                            }
                        }
                    }
                    if ((flags & 2) != 0) {
                        long long zh_fo = (long long)zh_seq * state_stride_slot + (long long)zh_head * 8192ll + zh_col;
                        #pragma unroll
                        for (int zh_j3 = 0; zh_j3 < 32; zh_j3++) {
                            *(reinterpret_cast<float*>(output_state + (zh_fo + (long long)(zh_j3 * 128))) + (0)) = zh_x[zh_j3];
                        }
                    }
                    asm volatile("barrier.sync 5, 128;" ::: "memory");
                }
                int zo_w = tid - 128 >> 5;
                int zo_pm = items[num_items * 4 + num_seqs + 2 + 0 + 3];
                int zo_ns = items[num_items * 4 + num_seqs + 2 + 0 + 1];
                int zo_xcb = num_items * tcap * 4096 + num_items * 24576 + num_items;
                long long zo_xs0 = ((long long)(num_items * tcap * 4096 + num_items * 24576 + (num_items + smem_zx[1] * smem_zx[2] + 1)) * 4ll + 1023ll) / 1024ll * 1024ll + (0ll * (long long)items[num_items * 4 + num_seqs + 2 + 0 + 3] + 0ll) * 32768ll;
                unsigned int cv_cur = 0;
                unsigned int co_cur = 0;
                unsigned int ad_cur = 0;
                int zo_nl = 0;
                int zo_ni = 0;
                int zo_live = ((warp_id_in_role_1 == 0) ? 1 : 0);
                int zo_si = 0;
                int zo_sl = 0;
                int zo_lup = -1;
                int zo_mup = -1;
                int zo_ka = -1;
                int zo_kb = -1;
                alignas(8) int zo_ma[4];
                alignas(8) int zo_mb[4];
                int zo_ta = 0;
                int zo_tb = 0;
                int zo_hwa = 0;
                int zo_hwb = 0;
                if (items[zt_to + (int)bid] < items[zt_to + (int)bid + 1]) {
                    {
                        zo_ma[0] = *reinterpret_cast<const int*>(items + (zt_tc + 4 * items[zt_to + (int)bid]));
                    }
                    {
                        zo_ma[1] = *reinterpret_cast<const int*>(items + (zt_tc + 4 * items[zt_to + (int)bid] + 1));
                    }
                    {
                        zo_ma[2] = *reinterpret_cast<const int*>(items + (zt_tc + 4 * items[zt_to + (int)bid] + 2));
                    }
                    {
                        zo_ma[3] = *reinterpret_cast<const int*>(items + (zt_tc + 4 * items[zt_to + (int)bid] + 3));
                    }
                    if (items[zt_to + (int)bid] + 1 < items[zt_to + (int)bid + 1]) {
                        {
                            zo_mb[0] = *reinterpret_cast<const int*>(items + (zt_tc + 4 * (items[zt_to + (int)bid] + 1)));
                        }
                        {
                            zo_mb[1] = *reinterpret_cast<const int*>(items + (zt_tc + 4 * (items[zt_to + (int)bid] + 1) + 1));
                        }
                        {
                            zo_mb[2] = *reinterpret_cast<const int*>(items + (zt_tc + 4 * (items[zt_to + (int)bid] + 1) + 2));
                        }
                        {
                            zo_mb[3] = *reinterpret_cast<const int*>(items + (zt_tc + 4 * (items[zt_to + (int)bid] + 1) + 3));
                        }
                    }
                    if (zo_w == 0) {
                        int zl_word = zo_ma[0];
                        int zl_u = zl_word >> 21;
                        int zl_nb = (zl_word >> 20 & 1) + 1;
                        int zl_p = zl_word >> 12 & 255;
                        int zl_up = zl_u << 8 | zl_p;
                        long long zl_ci = (long long)zo_ma[1];
                        int zl_tok = zo_ma[2];
                        int zl_hd = zo_ma[3] & 255;
                        int zl_new = ((zl_up != zo_lup) ? 1 : 0);
                        int zl_old = ((zo_lup >= 0) ? 1 : 0);
                        int zl_q = zl_u * zo_pm + zl_p;
                        unsigned int zl_cs = cv_cur;
                        if (elect_sync()) {
                            if (zl_new != 0) {
                                {
                                    unsigned int _poll_v_45;
                                    const unsigned long long _poll_t0_45 = clock64();
                                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_poll_v_45) : "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (zo_xcb + zl_q))) : "memory");
                                    while (_poll_v_45 < static_cast<unsigned int>((unsigned int)zo_ns)) {
                                        const unsigned long long _poll_now_45 = clock64();
                                        if (_poll_now_45 - _poll_t0_45 > 17179869184ull) {
                                            asm volatile("trap;" ::: "memory");
                                        }
                                        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_poll_v_45) : "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (zo_xcb + zl_q))) : "memory");
                                    }
                                }
                                asm volatile("fence.proxy.async.global;" ::: "memory");
                            }
                            mbarrier_arrive_expect_tx(zc_cfull_addr + (cv_cur) * 8, zl_nb * 24576);
                            if (0 < zl_nb) {
                                cp_async_bulk_gmem2smem(smem_zc_c_addr + zl_cs * 49152 + 0, reinterpret_cast<const void*>(cws + zl_ci * 16384ll), 8192, zc_cfull_addr + (cv_cur) * 8);
                                cp_async_bulk_gmem2smem(smem_zc_c_addr + zl_cs * 49152 + 16384, reinterpret_cast<const void*>(cws + (zl_ci * 16384ll + 8192ll)), 8192, zc_cfull_addr + (cv_cur) * 8);
                                tma_3d_gmem2smem(smem_zc_c_addr + zl_cs * 49152 + 32768, (&Omap), 0, zl_tok, zl_hd, zc_cfull_addr + (cv_cur) * 8);
                            }
                            if (1 < zl_nb) {
                                cp_async_bulk_gmem2smem(smem_zc_c_addr + zl_cs * 49152 + 8192, reinterpret_cast<const void*>(cws + (zl_ci + 1ll) * 16384ll), 8192, zc_cfull_addr + (cv_cur) * 8);
                                cp_async_bulk_gmem2smem(smem_zc_c_addr + zl_cs * 49152 + 24576, reinterpret_cast<const void*>(cws + ((zl_ci + 1ll) * 16384ll + 8192ll)), 8192, zc_cfull_addr + (cv_cur) * 8);
                                tma_3d_gmem2smem(smem_zc_c_addr + zl_cs * 49152 + 40960, (&Omap), 0, zl_tok + 64, zl_hd, zc_cfull_addr + (cv_cur) * 8);
                            }
                        }
                        if (zl_new != 0 && zl_old != 0) {
                            int _parity_zc_xfree = (int)((unsigned int)zo_nl % 2) ^ 1;
                            mbarrier_wait(zc_xfree_addr, _parity_zc_xfree);
                        }
                        if (elect_sync()) {
                            if (zl_new != 0) {
                                mbarrier_arrive_expect_tx(zc_xfull_addr, 32768);
                                cp_async_bulk_gmem2smem(smem_zc_xh_addr + 0 * 32768, reinterpret_cast<const void*>(cws + (zo_xs0 + (long long)zl_q * 32768ll)), 32768, zc_xfull_addr);
                            }
                        }
                        zo_ka = zl_up;
                        zo_nl += 1;
                        zo_lup = zo_ka;
                        int zo_s1 = ((items[zt_to + (int)bid] + 1 < items[zt_to + (int)bid + 1] && (zo_mb[0] >> 21 << 8 | zo_mb[0] >> 12 & 255) == zo_ka) ? 1 : 0);
                        if (zo_s1 != 0) {
                            int zl_word_0 = zo_mb[0];
                            int zl_u_0 = zl_word_0 >> 21;
                            int zl_nb_0 = (zl_word_0 >> 20 & 1) + 1;
                            int zl_p_0 = zl_word_0 >> 12 & 255;
                            int zl_up_0 = zl_u_0 << 8 | zl_p_0;
                            long long zl_ci_0 = (long long)zo_mb[1];
                            int zl_tok_0 = zo_mb[2];
                            int zl_hd_0 = zo_mb[3] & 255;
                            int zl_new_0 = ((zl_up_0 != zo_lup) ? 1 : 0);
                            int zl_old_0 = ((zo_lup >= 0) ? 1 : 0);
                            int zl_q_0 = zl_u_0 * zo_pm + zl_p_0;
                            unsigned int zl_cs_0 = ((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0);
                            if (elect_sync()) {
                                if (zl_new_0 != 0) {
                                    {
                                        unsigned int _poll_v_46;
                                        const unsigned long long _poll_t0_46 = clock64();
                                        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_poll_v_46) : "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (zo_xcb + zl_q_0))) : "memory");
                                        while (_poll_v_46 < static_cast<unsigned int>((unsigned int)zo_ns)) {
                                            const unsigned long long _poll_now_46 = clock64();
                                            if (_poll_now_46 - _poll_t0_46 > 17179869184ull) {
                                                asm volatile("trap;" ::: "memory");
                                            }
                                            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_poll_v_46) : "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (zo_xcb + zl_q_0))) : "memory");
                                        }
                                    }
                                    asm volatile("fence.proxy.async.global;" ::: "memory");
                                }
                                mbarrier_arrive_expect_tx(zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8, zl_nb_0 * 24576);
                                if (0 < zl_nb_0) {
                                    cp_async_bulk_gmem2smem(smem_zc_c_addr + zl_cs_0 * 49152 + 0, reinterpret_cast<const void*>(cws + zl_ci_0 * 16384ll), 8192, zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8);
                                    cp_async_bulk_gmem2smem(smem_zc_c_addr + zl_cs_0 * 49152 + 16384, reinterpret_cast<const void*>(cws + (zl_ci_0 * 16384ll + 8192ll)), 8192, zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8);
                                    tma_3d_gmem2smem(smem_zc_c_addr + zl_cs_0 * 49152 + 32768, (&Omap), 0, zl_tok_0, zl_hd_0, zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8);
                                }
                                if (1 < zl_nb_0) {
                                    cp_async_bulk_gmem2smem(smem_zc_c_addr + zl_cs_0 * 49152 + 8192, reinterpret_cast<const void*>(cws + (zl_ci_0 + 1ll) * 16384ll), 8192, zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8);
                                    cp_async_bulk_gmem2smem(smem_zc_c_addr + zl_cs_0 * 49152 + 24576, reinterpret_cast<const void*>(cws + ((zl_ci_0 + 1ll) * 16384ll + 8192ll)), 8192, zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8);
                                    tma_3d_gmem2smem(smem_zc_c_addr + zl_cs_0 * 49152 + 40960, (&Omap), 0, zl_tok_0 + 64, zl_hd_0, zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8);
                                }
                            }
                            if (zl_new_0 != 0 && zl_old_0 != 0) {
                                int _parity_zc_xfree_1 = (int)((unsigned int)zo_nl % 2) ^ 1;
                                mbarrier_wait(zc_xfree_addr, _parity_zc_xfree_1);
                            }
                            if (elect_sync()) {
                                if (zl_new_0 != 0) {
                                    mbarrier_arrive_expect_tx(zc_xfull_addr, 32768);
                                    cp_async_bulk_gmem2smem(smem_zc_xh_addr + 0 * 32768, reinterpret_cast<const void*>(cws + (zo_xs0 + (long long)zl_q_0 * 32768ll)), 32768, zc_xfull_addr);
                                }
                            }
                            zo_kb = zl_up_0;
                            zo_lup = zo_kb;
                        }
                        int zo_e0 = ((items[zt_to + (int)bid] + 1 < items[zt_to + (int)bid + 1] && zo_s1 == 0) ? 1 : 0);
                        int zm_new = ((zo_ka != zo_mup) ? 1 : 0);
                        mbarrier_wait(zc_cfull_addr + (cv_cur) * 8, _phase_zc_cfull);
                        if (zm_new != 0) {
                            int _parity_zc_xfull = (int)((unsigned int)zo_ni % 2);
                            mbarrier_wait(zc_xfull_addr, _parity_zc_xfull);
                        }
                        mbarrier_wait(zc_aempty_addr + (ad_cur) * 8, _phase_zc_aempty);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int zm_a = make_warp_uniform((((smem_zc_c_addr) >> 4) & 0x3FFF) + (cv_cur) * 3072);
                        int zm_bh = make_warp_uniform((((smem_zc_xh_addr) >> 4) & 0x3FFF) + (0) * 2048);
                        int zm_bl = make_warp_uniform((((smem_zc_xl_addr) >> 4) & 0x3FFF) + (0) * 2048);
                        if (elect_sync()) {
                            {
                                asm volatile(
                    "{\n\t"
                    ".reg .pred p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    ""
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 135267472;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 1018;\n\t"
                    "add.u32 blo, blo, 506;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(zm_a), "r"(zm_bh), "r"(tmem_zc), "r"(0) : "memory");
                                asm volatile(
                    "{\n\t"
                    ".reg .pred p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    ""
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 135267472;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 1018;\n\t"
                    "add.u32 blo, blo, 506;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(zm_a), "r"(zm_bl), "r"(tmem_zc), "r"(1) : "memory");
                            }
                            tcgen05_commit(zc_afull_addr + (ad_cur) * 8);
                            if (zo_e0 != 0) {
                                tcgen05_commit(zc_xfree_addr);
                            }
                        }
                        zo_mup = zo_ka;
                        zo_ni += zo_e0;
                        if (items[zt_to + (int)bid] + 1 < items[zt_to + (int)bid + 1] && zo_s1 == 0) {
                            int zl_word_1 = zo_mb[0];
                            int zl_u_1 = zl_word_1 >> 21;
                            int zl_nb_1 = (zl_word_1 >> 20 & 1) + 1;
                            int zl_p_1 = zl_word_1 >> 12 & 255;
                            int zl_up_1 = zl_u_1 << 8 | zl_p_1;
                            long long zl_ci_1 = (long long)zo_mb[1];
                            int zl_tok_1 = zo_mb[2];
                            int zl_hd_1 = zo_mb[3] & 255;
                            int zl_new_1 = ((zl_up_1 != zo_lup) ? 1 : 0);
                            int zl_old_1 = ((zo_lup >= 0) ? 1 : 0);
                            int zl_q_1 = zl_u_1 * zo_pm + zl_p_1;
                            unsigned int zl_cs_1 = ((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0);
                            if (elect_sync()) {
                                if (zl_new_1 != 0) {
                                    {
                                        unsigned int _poll_v_47;
                                        const unsigned long long _poll_t0_47 = clock64();
                                        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_poll_v_47) : "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (zo_xcb + zl_q_1))) : "memory");
                                        while (_poll_v_47 < static_cast<unsigned int>((unsigned int)zo_ns)) {
                                            const unsigned long long _poll_now_47 = clock64();
                                            if (_poll_now_47 - _poll_t0_47 > 17179869184ull) {
                                                asm volatile("trap;" ::: "memory");
                                            }
                                            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_poll_v_47) : "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (zo_xcb + zl_q_1))) : "memory");
                                        }
                                    }
                                    asm volatile("fence.proxy.async.global;" ::: "memory");
                                }
                                mbarrier_arrive_expect_tx(zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8, zl_nb_1 * 24576);
                                if (0 < zl_nb_1) {
                                    cp_async_bulk_gmem2smem(smem_zc_c_addr + zl_cs_1 * 49152 + 0, reinterpret_cast<const void*>(cws + zl_ci_1 * 16384ll), 8192, zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8);
                                    cp_async_bulk_gmem2smem(smem_zc_c_addr + zl_cs_1 * 49152 + 16384, reinterpret_cast<const void*>(cws + (zl_ci_1 * 16384ll + 8192ll)), 8192, zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8);
                                    tma_3d_gmem2smem(smem_zc_c_addr + zl_cs_1 * 49152 + 32768, (&Omap), 0, zl_tok_1, zl_hd_1, zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8);
                                }
                                if (1 < zl_nb_1) {
                                    cp_async_bulk_gmem2smem(smem_zc_c_addr + zl_cs_1 * 49152 + 8192, reinterpret_cast<const void*>(cws + (zl_ci_1 + 1ll) * 16384ll), 8192, zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8);
                                    cp_async_bulk_gmem2smem(smem_zc_c_addr + zl_cs_1 * 49152 + 24576, reinterpret_cast<const void*>(cws + ((zl_ci_1 + 1ll) * 16384ll + 8192ll)), 8192, zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8);
                                    tma_3d_gmem2smem(smem_zc_c_addr + zl_cs_1 * 49152 + 40960, (&Omap), 0, zl_tok_1 + 64, zl_hd_1, zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8);
                                }
                            }
                            if (zl_new_1 != 0 && zl_old_1 != 0) {
                                int _parity_zc_xfree_2 = (int)((unsigned int)zo_nl % 2) ^ 1;
                                mbarrier_wait(zc_xfree_addr, _parity_zc_xfree_2);
                            }
                            if (elect_sync()) {
                                if (zl_new_1 != 0) {
                                    mbarrier_arrive_expect_tx(zc_xfull_addr, 32768);
                                    cp_async_bulk_gmem2smem(smem_zc_xh_addr + 0 * 32768, reinterpret_cast<const void*>(cws + (zo_xs0 + (long long)zl_q_1 * 32768ll)), 32768, zc_xfull_addr);
                                }
                            }
                            zo_kb = zl_up_1;
                            zo_nl += 1;
                            zo_lup = zo_kb;
                        }
                    }
                    asm volatile("barrier.sync 5, 128;" ::: "memory");
                    mbarrier_wait(zc_cfull_addr + (cv_cur) * 8, _phase_zc_cfull);
                    cv_cur += 1;
                    if (cv_cur == 3) { cv_cur = 0; _phase_zc_cfull ^= 1; }
                    zo_ta = zo_ma[2];
                    zo_hwa = zo_ma[3];
                    if (items[zt_to + (int)bid] + 2 < items[zt_to + (int)bid + 1]) {
                        {
                            zo_ma[0] = *reinterpret_cast<const int*>(items + (zt_tc + 4 * (items[zt_to + (int)bid] + 2)));
                        }
                        {
                            zo_ma[1] = *reinterpret_cast<const int*>(items + (zt_tc + 4 * (items[zt_to + (int)bid] + 2) + 1));
                        }
                        {
                            zo_ma[2] = *reinterpret_cast<const int*>(items + (zt_tc + 4 * (items[zt_to + (int)bid] + 2) + 2));
                        }
                        {
                            zo_ma[3] = *reinterpret_cast<const int*>(items + (zt_tc + 4 * (items[zt_to + (int)bid] + 2) + 3));
                        }
                    }
                    #pragma unroll 1
                    for (int zo_i = items[zt_to + (int)bid]; zo_i < items[zt_to + (int)bid + 1]; zo_i += 2) {
                        if (zo_w == 0) {
                            zo_si = ((zo_i + 2 < items[zt_to + (int)bid + 1] && (zo_ma[0] >> 21 << 8 | zo_ma[0] >> 12 & 255) != zo_kb) ? 1 : 0);
                            zo_sl = ((zo_i + 2 < items[zt_to + (int)bid + 1] && (zo_ma[0] >> 21 << 8 | zo_ma[0] >> 12 & 255) != zo_lup) ? 1 : 0);
                            if (zo_i + 1 < items[zt_to + (int)bid + 1]) {
                                int zm_new_1 = ((zo_kb != zo_mup) ? 1 : 0);
                                mbarrier_wait(zc_cfull_addr + (cv_cur) * 8, _phase_zc_cfull);
                                if (zm_new_1 != 0) {
                                    int _parity_zc_xfull_1 = (int)((unsigned int)zo_ni % 2);
                                    mbarrier_wait(zc_xfull_addr, _parity_zc_xfull_1);
                                }
                                mbarrier_wait(zc_aempty_addr + (((ad_cur + 1 < 2) ? ad_cur + 1 : (unsigned int)0)) * 8, ((ad_cur + 1 < 2) ? _phase_zc_aempty : _phase_zc_aempty ^ 1));
                                asm volatile("tcgen05.fence::after_thread_sync;");
                                int zm_a_1 = make_warp_uniform((((smem_zc_c_addr) >> 4) & 0x3FFF) + (cv_cur) * 3072);
                                int zm_bh_1 = make_warp_uniform((((smem_zc_xh_addr) >> 4) & 0x3FFF) + (0) * 2048);
                                int zm_bl_1 = make_warp_uniform((((smem_zc_xl_addr) >> 4) & 0x3FFF) + (0) * 2048);
                                if (elect_sync()) {
                                    {
                                        asm volatile(
                    "{\n\t"
                    ".reg .pred p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    ""
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 135267472;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 1018;\n\t"
                    "add.u32 blo, blo, 506;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(zm_a_1), "r"(zm_bh_1), "r"((tmem_zc + (64))), "r"(0) : "memory");
                                        asm volatile(
                    "{\n\t"
                    ".reg .pred p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    ""
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 135267472;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 1018;\n\t"
                    "add.u32 blo, blo, 506;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(zm_a_1), "r"(zm_bl_1), "r"((tmem_zc + (64))), "r"(1) : "memory");
                                    }
                                    tcgen05_commit(zc_afull_addr + (((ad_cur + 1 < 2) ? ad_cur + 1 : (unsigned int)0)) * 8);
                                    if (zo_si != 0) {
                                        tcgen05_commit(zc_xfree_addr);
                                    }
                                }
                                zo_mup = zo_kb;
                            }
                            if (zo_i + 2 < items[zt_to + (int)bid + 1]) {
                                int zl_word_2 = zo_ma[0];
                                int zl_u_2 = zl_word_2 >> 21;
                                int zl_nb_2 = (zl_word_2 >> 20 & 1) + 1;
                                int zl_p_2 = zl_word_2 >> 12 & 255;
                                int zl_up_2 = zl_u_2 << 8 | zl_p_2;
                                long long zl_ci_2 = (long long)zo_ma[1];
                                int zl_tok_2 = zo_ma[2];
                                int zl_hd_2 = zo_ma[3] & 255;
                                int zl_new_2 = ((zl_up_2 != zo_lup) ? 1 : 0);
                                int zl_old_2 = ((zo_lup >= 0) ? 1 : 0);
                                int zl_q_2 = zl_u_2 * zo_pm + zl_p_2;
                                unsigned int zl_cs_2 = ((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0);
                                if (elect_sync()) {
                                    if (zl_new_2 != 0) {
                                        {
                                            unsigned int _poll_v_48;
                                            const unsigned long long _poll_t0_48 = clock64();
                                            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_poll_v_48) : "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (zo_xcb + zl_q_2))) : "memory");
                                            while (_poll_v_48 < static_cast<unsigned int>((unsigned int)zo_ns)) {
                                                const unsigned long long _poll_now_48 = clock64();
                                                if (_poll_now_48 - _poll_t0_48 > 17179869184ull) {
                                                    asm volatile("trap;" ::: "memory");
                                                }
                                                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_poll_v_48) : "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (zo_xcb + zl_q_2))) : "memory");
                                            }
                                        }
                                        asm volatile("fence.proxy.async.global;" ::: "memory");
                                    }
                                    mbarrier_arrive_expect_tx(zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8, zl_nb_2 * 24576);
                                    if (0 < zl_nb_2) {
                                        cp_async_bulk_gmem2smem(smem_zc_c_addr + zl_cs_2 * 49152 + 0, reinterpret_cast<const void*>(cws + zl_ci_2 * 16384ll), 8192, zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8);
                                        cp_async_bulk_gmem2smem(smem_zc_c_addr + zl_cs_2 * 49152 + 16384, reinterpret_cast<const void*>(cws + (zl_ci_2 * 16384ll + 8192ll)), 8192, zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8);
                                        tma_3d_gmem2smem(smem_zc_c_addr + zl_cs_2 * 49152 + 32768, (&Omap), 0, zl_tok_2, zl_hd_2, zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8);
                                    }
                                    if (1 < zl_nb_2) {
                                        cp_async_bulk_gmem2smem(smem_zc_c_addr + zl_cs_2 * 49152 + 8192, reinterpret_cast<const void*>(cws + (zl_ci_2 + 1ll) * 16384ll), 8192, zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8);
                                        cp_async_bulk_gmem2smem(smem_zc_c_addr + zl_cs_2 * 49152 + 24576, reinterpret_cast<const void*>(cws + ((zl_ci_2 + 1ll) * 16384ll + 8192ll)), 8192, zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8);
                                        tma_3d_gmem2smem(smem_zc_c_addr + zl_cs_2 * 49152 + 40960, (&Omap), 0, zl_tok_2 + 64, zl_hd_2, zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8);
                                    }
                                }
                                if (zl_new_2 != 0 && zl_old_2 != 0) {
                                    int _parity_zc_xfree_3 = (int)((unsigned int)zo_nl % 2) ^ 1;
                                    mbarrier_wait(zc_xfree_addr, _parity_zc_xfree_3);
                                }
                                if (elect_sync()) {
                                    if (zl_new_2 != 0) {
                                        mbarrier_arrive_expect_tx(zc_xfull_addr, 32768);
                                        cp_async_bulk_gmem2smem(smem_zc_xh_addr + 0 * 32768, reinterpret_cast<const void*>(cws + (zo_xs0 + (long long)zl_q_2 * 32768ll)), 32768, zc_xfull_addr);
                                    }
                                }
                                zo_ka = zl_up_2;
                                zo_lup = zo_ka;
                            }
                        }
                        zo_ni += zo_si * zo_live;
                        zo_nl += zo_sl * zo_live;
                        if (zo_i + 1 < items[zt_to + (int)bid + 1]) {
                            mbarrier_wait(zc_cfull_addr + (cv_cur) * 8, _phase_zc_cfull);
                            cv_cur += 1;
                            if (cv_cur == 3) { cv_cur = 0; _phase_zc_cfull ^= 1; }
                            zo_tb = zo_mb[2];
                            zo_hwb = zo_mb[3];
                        }
                        if (zo_i + 3 < items[zt_to + (int)bid + 1]) {
                            {
                                zo_mb[0] = *reinterpret_cast<const int*>(items + (zt_tc + 4 * (zo_i + 3)));
                            }
                            {
                                zo_mb[1] = *reinterpret_cast<const int*>(items + (zt_tc + 4 * (zo_i + 3) + 1));
                            }
                            {
                                zo_mb[2] = *reinterpret_cast<const int*>(items + (zt_tc + 4 * (zo_i + 3) + 2));
                            }
                            {
                                zo_mb[3] = *reinterpret_cast<const int*>(items + (zt_tc + 4 * (zo_i + 3) + 3));
                            }
                        }
                        int zd_w = tid - 128 >> 5;
                        int zd_nv = zo_hwa >> 8;
                        int zd_hd = zo_hwa & 255;
                        unsigned int zd_ob = smem_zc_c_addr + co_cur * 49152 + 32768;
                        int zd_r = tid - 128 & 63;
                        unsigned int zd_rb = zd_ob + (unsigned int)((tid - 128 >> 6) * 8192 + zd_r * 128);
                        mbarrier_wait(zc_afull_addr + (ad_cur) * 8, _phase_zc_afull);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int zd_ta = taddr + (unsigned int)(zd_w * 32 << 16) + 128;
                        alignas(8) float zd_a0[32];
                        alignas(8) float zd_a1[32];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(zd_a0[0]), "=f"(zd_a0[1]), "=f"(zd_a0[2]), "=f"(zd_a0[3]), "=f"(zd_a0[4]), "=f"(zd_a0[5]), "=f"(zd_a0[6]), "=f"(zd_a0[7]), "=f"(zd_a0[8]), "=f"(zd_a0[9]), "=f"(zd_a0[10]), "=f"(zd_a0[11]), "=f"(zd_a0[12]), "=f"(zd_a0[13]), "=f"(zd_a0[14]), "=f"(zd_a0[15]), "=f"(zd_a0[16]), "=f"(zd_a0[17]), "=f"(zd_a0[18]), "=f"(zd_a0[19]), "=f"(zd_a0[20]), "=f"(zd_a0[21]), "=f"(zd_a0[22]), "=f"(zd_a0[23]), "=f"(zd_a0[24]), "=f"(zd_a0[25]), "=f"(zd_a0[26]), "=f"(zd_a0[27]), "=f"(zd_a0[28]), "=f"(zd_a0[29]), "=f"(zd_a0[30]), "=f"(zd_a0[31])
                            : "r"(zd_ta));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(zd_a1[0]), "=f"(zd_a1[1]), "=f"(zd_a1[2]), "=f"(zd_a1[3]), "=f"(zd_a1[4]), "=f"(zd_a1[5]), "=f"(zd_a1[6]), "=f"(zd_a1[7]), "=f"(zd_a1[8]), "=f"(zd_a1[9]), "=f"(zd_a1[10]), "=f"(zd_a1[11]), "=f"(zd_a1[12]), "=f"(zd_a1[13]), "=f"(zd_a1[14]), "=f"(zd_a1[15]), "=f"(zd_a1[16]), "=f"(zd_a1[17]), "=f"(zd_a1[18]), "=f"(zd_a1[19]), "=f"(zd_a1[20]), "=f"(zd_a1[21]), "=f"(zd_a1[22]), "=f"(zd_a1[23]), "=f"(zd_a1[24]), "=f"(zd_a1[25]), "=f"(zd_a1[26]), "=f"(zd_a1[27]), "=f"(zd_a1[28]), "=f"(zd_a1[29]), "=f"(zd_a1[30]), "=f"(zd_a1[31])
                            : "r"(zd_ta + 32));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        if (tid - 128 < zd_nv) {
                            alignas(8) unsigned int zd_ow_0[16];
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_0[(0) + 3]))
                                : "r"(zd_rb + (unsigned int)((0 ^ zd_r & 7) << 4)));
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_0[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_0[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_0[(4) + 3]))
                                : "r"(zd_rb + (unsigned int)((1 ^ zd_r & 7) << 4)));
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_0[8])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_0[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_0[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_0[(8) + 3]))
                                : "r"(zd_rb + (unsigned int)((2 ^ zd_r & 7) << 4)));
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_0[12])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_0[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_0[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_0[(12) + 3]))
                                : "r"(zd_rb + (unsigned int)((3 ^ zd_r & 7) << 4)));
                            alignas(8) float zd_of_0[32];
                            #pragma unroll
                            for (int _pair = 0; _pair < 16; _pair++) {
                                (&zd_of_0[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(zd_ow_0[_pair]) << 16);
                                (&zd_of_0[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(zd_ow_0[_pair]) & 0xffff0000u);
                            }
                            zd_of_0[0] = zd_of_0[0] + ((1) ? zd_a0[0] : zd_a1[0]);
                            zd_of_0[1] = zd_of_0[1] + ((1) ? zd_a0[1] : zd_a1[1]);
                            zd_of_0[2] = zd_of_0[2] + ((1) ? zd_a0[2] : zd_a1[2]);
                            zd_of_0[3] = zd_of_0[3] + ((1) ? zd_a0[3] : zd_a1[3]);
                            zd_of_0[4] = zd_of_0[4] + ((1) ? zd_a0[4] : zd_a1[4]);
                            zd_of_0[5] = zd_of_0[5] + ((1) ? zd_a0[5] : zd_a1[5]);
                            zd_of_0[6] = zd_of_0[6] + ((1) ? zd_a0[6] : zd_a1[6]);
                            zd_of_0[7] = zd_of_0[7] + ((1) ? zd_a0[7] : zd_a1[7]);
                            zd_of_0[8] = zd_of_0[8] + ((1) ? zd_a0[8] : zd_a1[8]);
                            zd_of_0[9] = zd_of_0[9] + ((1) ? zd_a0[9] : zd_a1[9]);
                            zd_of_0[10] = zd_of_0[10] + ((1) ? zd_a0[10] : zd_a1[10]);
                            zd_of_0[11] = zd_of_0[11] + ((1) ? zd_a0[11] : zd_a1[11]);
                            zd_of_0[12] = zd_of_0[12] + ((1) ? zd_a0[12] : zd_a1[12]);
                            zd_of_0[13] = zd_of_0[13] + ((1) ? zd_a0[13] : zd_a1[13]);
                            zd_of_0[14] = zd_of_0[14] + ((1) ? zd_a0[14] : zd_a1[14]);
                            zd_of_0[15] = zd_of_0[15] + ((1) ? zd_a0[15] : zd_a1[15]);
                            zd_of_0[16] = zd_of_0[16] + ((1) ? zd_a0[16] : zd_a1[16]);
                            zd_of_0[17] = zd_of_0[17] + ((1) ? zd_a0[17] : zd_a1[17]);
                            zd_of_0[18] = zd_of_0[18] + ((1) ? zd_a0[18] : zd_a1[18]);
                            zd_of_0[19] = zd_of_0[19] + ((1) ? zd_a0[19] : zd_a1[19]);
                            zd_of_0[20] = zd_of_0[20] + ((1) ? zd_a0[20] : zd_a1[20]);
                            zd_of_0[21] = zd_of_0[21] + ((1) ? zd_a0[21] : zd_a1[21]);
                            zd_of_0[22] = zd_of_0[22] + ((1) ? zd_a0[22] : zd_a1[22]);
                            zd_of_0[23] = zd_of_0[23] + ((1) ? zd_a0[23] : zd_a1[23]);
                            zd_of_0[24] = zd_of_0[24] + ((1) ? zd_a0[24] : zd_a1[24]);
                            zd_of_0[25] = zd_of_0[25] + ((1) ? zd_a0[25] : zd_a1[25]);
                            zd_of_0[26] = zd_of_0[26] + ((1) ? zd_a0[26] : zd_a1[26]);
                            zd_of_0[27] = zd_of_0[27] + ((1) ? zd_a0[27] : zd_a1[27]);
                            zd_of_0[28] = zd_of_0[28] + ((1) ? zd_a0[28] : zd_a1[28]);
                            zd_of_0[29] = zd_of_0[29] + ((1) ? zd_a0[29] : zd_a1[29]);
                            zd_of_0[30] = zd_of_0[30] + ((1) ? zd_a0[30] : zd_a1[30]);
                            zd_of_0[31] = zd_of_0[31] + ((1) ? zd_a0[31] : zd_a1[31]);
                            alignas(8) unsigned int zd_ow2_0[16];
                            #pragma unroll
                            for (int _lp = 0; _lp < 16; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zd_of_0[_lp*2 + 0], zd_of_0[_lp*2+1 + 0]));
                                zd_ow2_0[_lp] = *(uint32_t*)&_bf2;
                            }
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(zd_rb + (unsigned int)((0 ^ zd_r & 7) << 4)), "r"(zd_ow2_0[0]), "r"(zd_ow2_0[1]), "r"(zd_ow2_0[2]), "r"(zd_ow2_0[3]) : "memory");
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(zd_rb + (unsigned int)((1 ^ zd_r & 7) << 4)), "r"(zd_ow2_0[4]), "r"(zd_ow2_0[5]), "r"(zd_ow2_0[6]), "r"(zd_ow2_0[7]) : "memory");
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(zd_rb + (unsigned int)((2 ^ zd_r & 7) << 4)), "r"(zd_ow2_0[8]), "r"(zd_ow2_0[9]), "r"(zd_ow2_0[10]), "r"(zd_ow2_0[11]) : "memory");
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(zd_rb + (unsigned int)((3 ^ zd_r & 7) << 4)), "r"(zd_ow2_0[12]), "r"(zd_ow2_0[13]), "r"(zd_ow2_0[14]), "r"(zd_ow2_0[15]) : "memory");
                        }
                        if (tid - 128 < zd_nv) {
                            alignas(8) unsigned int zd_ow_1[16];
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_1[(0) + 3]))
                                : "r"(zd_rb + (unsigned int)((4 ^ zd_r & 7) << 4)));
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_1[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_1[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_1[(4) + 3]))
                                : "r"(zd_rb + (unsigned int)((5 ^ zd_r & 7) << 4)));
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_1[8])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_1[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_1[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_1[(8) + 3]))
                                : "r"(zd_rb + (unsigned int)((6 ^ zd_r & 7) << 4)));
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_1[12])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_1[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_1[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_1[(12) + 3]))
                                : "r"(zd_rb + (unsigned int)((7 ^ zd_r & 7) << 4)));
                            alignas(8) float zd_of_1[32];
                            #pragma unroll
                            for (int _pair = 0; _pair < 16; _pair++) {
                                (&zd_of_1[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(zd_ow_1[_pair]) << 16);
                                (&zd_of_1[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(zd_ow_1[_pair]) & 0xffff0000u);
                            }
                            zd_of_1[0] = zd_of_1[0] + ((0) ? zd_a0[0] : zd_a1[0]);
                            zd_of_1[1] = zd_of_1[1] + ((0) ? zd_a0[1] : zd_a1[1]);
                            zd_of_1[2] = zd_of_1[2] + ((0) ? zd_a0[2] : zd_a1[2]);
                            zd_of_1[3] = zd_of_1[3] + ((0) ? zd_a0[3] : zd_a1[3]);
                            zd_of_1[4] = zd_of_1[4] + ((0) ? zd_a0[4] : zd_a1[4]);
                            zd_of_1[5] = zd_of_1[5] + ((0) ? zd_a0[5] : zd_a1[5]);
                            zd_of_1[6] = zd_of_1[6] + ((0) ? zd_a0[6] : zd_a1[6]);
                            zd_of_1[7] = zd_of_1[7] + ((0) ? zd_a0[7] : zd_a1[7]);
                            zd_of_1[8] = zd_of_1[8] + ((0) ? zd_a0[8] : zd_a1[8]);
                            zd_of_1[9] = zd_of_1[9] + ((0) ? zd_a0[9] : zd_a1[9]);
                            zd_of_1[10] = zd_of_1[10] + ((0) ? zd_a0[10] : zd_a1[10]);
                            zd_of_1[11] = zd_of_1[11] + ((0) ? zd_a0[11] : zd_a1[11]);
                            zd_of_1[12] = zd_of_1[12] + ((0) ? zd_a0[12] : zd_a1[12]);
                            zd_of_1[13] = zd_of_1[13] + ((0) ? zd_a0[13] : zd_a1[13]);
                            zd_of_1[14] = zd_of_1[14] + ((0) ? zd_a0[14] : zd_a1[14]);
                            zd_of_1[15] = zd_of_1[15] + ((0) ? zd_a0[15] : zd_a1[15]);
                            zd_of_1[16] = zd_of_1[16] + ((0) ? zd_a0[16] : zd_a1[16]);
                            zd_of_1[17] = zd_of_1[17] + ((0) ? zd_a0[17] : zd_a1[17]);
                            zd_of_1[18] = zd_of_1[18] + ((0) ? zd_a0[18] : zd_a1[18]);
                            zd_of_1[19] = zd_of_1[19] + ((0) ? zd_a0[19] : zd_a1[19]);
                            zd_of_1[20] = zd_of_1[20] + ((0) ? zd_a0[20] : zd_a1[20]);
                            zd_of_1[21] = zd_of_1[21] + ((0) ? zd_a0[21] : zd_a1[21]);
                            zd_of_1[22] = zd_of_1[22] + ((0) ? zd_a0[22] : zd_a1[22]);
                            zd_of_1[23] = zd_of_1[23] + ((0) ? zd_a0[23] : zd_a1[23]);
                            zd_of_1[24] = zd_of_1[24] + ((0) ? zd_a0[24] : zd_a1[24]);
                            zd_of_1[25] = zd_of_1[25] + ((0) ? zd_a0[25] : zd_a1[25]);
                            zd_of_1[26] = zd_of_1[26] + ((0) ? zd_a0[26] : zd_a1[26]);
                            zd_of_1[27] = zd_of_1[27] + ((0) ? zd_a0[27] : zd_a1[27]);
                            zd_of_1[28] = zd_of_1[28] + ((0) ? zd_a0[28] : zd_a1[28]);
                            zd_of_1[29] = zd_of_1[29] + ((0) ? zd_a0[29] : zd_a1[29]);
                            zd_of_1[30] = zd_of_1[30] + ((0) ? zd_a0[30] : zd_a1[30]);
                            zd_of_1[31] = zd_of_1[31] + ((0) ? zd_a0[31] : zd_a1[31]);
                            alignas(8) unsigned int zd_ow2_1[16];
                            #pragma unroll
                            for (int _lp = 0; _lp < 16; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zd_of_1[_lp*2 + 0], zd_of_1[_lp*2+1 + 0]));
                                zd_ow2_1[_lp] = *(uint32_t*)&_bf2;
                            }
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(zd_rb + (unsigned int)((4 ^ zd_r & 7) << 4)), "r"(zd_ow2_1[0]), "r"(zd_ow2_1[1]), "r"(zd_ow2_1[2]), "r"(zd_ow2_1[3]) : "memory");
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(zd_rb + (unsigned int)((5 ^ zd_r & 7) << 4)), "r"(zd_ow2_1[4]), "r"(zd_ow2_1[5]), "r"(zd_ow2_1[6]), "r"(zd_ow2_1[7]) : "memory");
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(zd_rb + (unsigned int)((6 ^ zd_r & 7) << 4)), "r"(zd_ow2_1[8]), "r"(zd_ow2_1[9]), "r"(zd_ow2_1[10]), "r"(zd_ow2_1[11]) : "memory");
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(zd_rb + (unsigned int)((7 ^ zd_r & 7) << 4)), "r"(zd_ow2_1[12]), "r"(zd_ow2_1[13]), "r"(zd_ow2_1[14]), "r"(zd_ow2_1[15]) : "memory");
                        }
                        __syncwarp();
                        int zd_c = lane & 7;
                        unsigned int* zd_o = reinterpret_cast<unsigned int*>(O);
                        int zd_rr_0 = zd_w * 32 + (lane >> 3);
                        if (zd_rr_0 < zd_nv) {
                            int zd_r2_0 = zd_rr_0 & 63;
                            alignas(8) unsigned int zd_v_0[4];
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&zd_v_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_0[(0) + 3]))
                                : "r"(zd_ob + (unsigned int)((zd_rr_0 >> 6) * 8192 + zd_r2_0 * 128 + ((zd_c ^ zd_r2_0 & 7) << 4))));
                            {
                                auto _gst_49 = zd_o + (((long long)(zo_ta + zd_rr_0) * (long long)num_heads + (long long)zd_hd) * 32ll + (long long)(zd_c * 4));
                                __builtin_assume(__isGlobal(_gst_49));
                                reinterpret_cast<int4*>(_gst_49)[0] = reinterpret_cast<int4*>(zd_v_0)[0];
                            }
                        }
                        int zd_rr_1 = zd_w * 32 + 4 + (lane >> 3);
                        if (zd_rr_1 < zd_nv) {
                            int zd_r2_1 = zd_rr_1 & 63;
                            alignas(8) unsigned int zd_v_1[4];
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&zd_v_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_1[(0) + 3]))
                                : "r"(zd_ob + (unsigned int)((zd_rr_1 >> 6) * 8192 + zd_r2_1 * 128 + ((zd_c ^ zd_r2_1 & 7) << 4))));
                            {
                                auto _gst_50 = zd_o + (((long long)(zo_ta + zd_rr_1) * (long long)num_heads + (long long)zd_hd) * 32ll + (long long)(zd_c * 4));
                                __builtin_assume(__isGlobal(_gst_50));
                                reinterpret_cast<int4*>(_gst_50)[0] = reinterpret_cast<int4*>(zd_v_1)[0];
                            }
                        }
                        int zd_rr_2 = zd_w * 32 + 8 + (lane >> 3);
                        if (zd_rr_2 < zd_nv) {
                            int zd_r2_2 = zd_rr_2 & 63;
                            alignas(8) unsigned int zd_v_2[4];
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&zd_v_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_2[(0) + 3]))
                                : "r"(zd_ob + (unsigned int)((zd_rr_2 >> 6) * 8192 + zd_r2_2 * 128 + ((zd_c ^ zd_r2_2 & 7) << 4))));
                            {
                                auto _gst_51 = zd_o + (((long long)(zo_ta + zd_rr_2) * (long long)num_heads + (long long)zd_hd) * 32ll + (long long)(zd_c * 4));
                                __builtin_assume(__isGlobal(_gst_51));
                                reinterpret_cast<int4*>(_gst_51)[0] = reinterpret_cast<int4*>(zd_v_2)[0];
                            }
                        }
                        int zd_rr_3 = zd_w * 32 + 12 + (lane >> 3);
                        if (zd_rr_3 < zd_nv) {
                            int zd_r2_3 = zd_rr_3 & 63;
                            alignas(8) unsigned int zd_v_3[4];
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&zd_v_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_3[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_3[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_3[(0) + 3]))
                                : "r"(zd_ob + (unsigned int)((zd_rr_3 >> 6) * 8192 + zd_r2_3 * 128 + ((zd_c ^ zd_r2_3 & 7) << 4))));
                            {
                                auto _gst_52 = zd_o + (((long long)(zo_ta + zd_rr_3) * (long long)num_heads + (long long)zd_hd) * 32ll + (long long)(zd_c * 4));
                                __builtin_assume(__isGlobal(_gst_52));
                                reinterpret_cast<int4*>(_gst_52)[0] = reinterpret_cast<int4*>(zd_v_3)[0];
                            }
                        }
                        int zd_rr_4 = zd_w * 32 + 16 + (lane >> 3);
                        if (zd_rr_4 < zd_nv) {
                            int zd_r2_4 = zd_rr_4 & 63;
                            alignas(8) unsigned int zd_v_4[4];
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&zd_v_4[0])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_4[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_4[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_4[(0) + 3]))
                                : "r"(zd_ob + (unsigned int)((zd_rr_4 >> 6) * 8192 + zd_r2_4 * 128 + ((zd_c ^ zd_r2_4 & 7) << 4))));
                            {
                                auto _gst_53 = zd_o + (((long long)(zo_ta + zd_rr_4) * (long long)num_heads + (long long)zd_hd) * 32ll + (long long)(zd_c * 4));
                                __builtin_assume(__isGlobal(_gst_53));
                                reinterpret_cast<int4*>(_gst_53)[0] = reinterpret_cast<int4*>(zd_v_4)[0];
                            }
                        }
                        int zd_rr_5 = zd_w * 32 + 20 + (lane >> 3);
                        if (zd_rr_5 < zd_nv) {
                            int zd_r2_5 = zd_rr_5 & 63;
                            alignas(8) unsigned int zd_v_5[4];
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&zd_v_5[0])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_5[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_5[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_5[(0) + 3]))
                                : "r"(zd_ob + (unsigned int)((zd_rr_5 >> 6) * 8192 + zd_r2_5 * 128 + ((zd_c ^ zd_r2_5 & 7) << 4))));
                            {
                                auto _gst_54 = zd_o + (((long long)(zo_ta + zd_rr_5) * (long long)num_heads + (long long)zd_hd) * 32ll + (long long)(zd_c * 4));
                                __builtin_assume(__isGlobal(_gst_54));
                                reinterpret_cast<int4*>(_gst_54)[0] = reinterpret_cast<int4*>(zd_v_5)[0];
                            }
                        }
                        int zd_rr_6 = zd_w * 32 + 24 + (lane >> 3);
                        if (zd_rr_6 < zd_nv) {
                            int zd_r2_6 = zd_rr_6 & 63;
                            alignas(8) unsigned int zd_v_6[4];
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&zd_v_6[0])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_6[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_6[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_6[(0) + 3]))
                                : "r"(zd_ob + (unsigned int)((zd_rr_6 >> 6) * 8192 + zd_r2_6 * 128 + ((zd_c ^ zd_r2_6 & 7) << 4))));
                            {
                                auto _gst_55 = zd_o + (((long long)(zo_ta + zd_rr_6) * (long long)num_heads + (long long)zd_hd) * 32ll + (long long)(zd_c * 4));
                                __builtin_assume(__isGlobal(_gst_55));
                                reinterpret_cast<int4*>(_gst_55)[0] = reinterpret_cast<int4*>(zd_v_6)[0];
                            }
                        }
                        int zd_rr_7 = zd_w * 32 + 28 + (lane >> 3);
                        if (zd_rr_7 < zd_nv) {
                            int zd_r2_7 = zd_rr_7 & 63;
                            alignas(8) unsigned int zd_v_7[4];
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&zd_v_7[0])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_7[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_7[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_7[(0) + 3]))
                                : "r"(zd_ob + (unsigned int)((zd_rr_7 >> 6) * 8192 + zd_r2_7 * 128 + ((zd_c ^ zd_r2_7 & 7) << 4))));
                            {
                                auto _gst_56 = zd_o + (((long long)(zo_ta + zd_rr_7) * (long long)num_heads + (long long)zd_hd) * 32ll + (long long)(zd_c * 4));
                                __builtin_assume(__isGlobal(_gst_56));
                                reinterpret_cast<int4*>(_gst_56)[0] = reinterpret_cast<int4*>(zd_v_7)[0];
                            }
                        }
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        mbarrier_arrive(zc_aempty_addr + (ad_cur) * 8);
                        ad_cur += 1;
                        if (ad_cur == 2) { ad_cur = 0; _phase_zc_aempty ^= 1; _phase_zc_afull ^= 1; }
                        co_cur += 1;
                        if (co_cur == 3) { co_cur = 0; }
                        if (zo_i + 1 < items[zt_to + (int)bid + 1]) {
                            if (zo_w == 0) {
                                zo_si = ((zo_i + 3 < items[zt_to + (int)bid + 1] && (zo_mb[0] >> 21 << 8 | zo_mb[0] >> 12 & 255) != zo_ka) ? 1 : 0);
                                zo_sl = ((zo_i + 3 < items[zt_to + (int)bid + 1] && (zo_mb[0] >> 21 << 8 | zo_mb[0] >> 12 & 255) != zo_lup) ? 1 : 0);
                                if (zo_i + 2 < items[zt_to + (int)bid + 1]) {
                                    int zm_new_2 = ((zo_ka != zo_mup) ? 1 : 0);
                                    mbarrier_wait(zc_cfull_addr + (cv_cur) * 8, _phase_zc_cfull);
                                    if (zm_new_2 != 0) {
                                        int _parity_zc_xfull_2 = (int)((unsigned int)zo_ni % 2);
                                        mbarrier_wait(zc_xfull_addr, _parity_zc_xfull_2);
                                    }
                                    mbarrier_wait(zc_aempty_addr + (((ad_cur + 1 < 2) ? ad_cur + 1 : (unsigned int)0)) * 8, ((ad_cur + 1 < 2) ? _phase_zc_aempty : _phase_zc_aempty ^ 1));
                                    asm volatile("tcgen05.fence::after_thread_sync;");
                                    int zm_a_2 = make_warp_uniform((((smem_zc_c_addr) >> 4) & 0x3FFF) + (cv_cur) * 3072);
                                    int zm_bh_2 = make_warp_uniform((((smem_zc_xh_addr) >> 4) & 0x3FFF) + (0) * 2048);
                                    int zm_bl_2 = make_warp_uniform((((smem_zc_xl_addr) >> 4) & 0x3FFF) + (0) * 2048);
                                    if (elect_sync()) {
                                        {
                                            asm volatile(
                    "{\n\t"
                    ".reg .pred p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    ""
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 135267472;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 1018;\n\t"
                    "add.u32 blo, blo, 506;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(zm_a_2), "r"(zm_bh_2), "r"(tmem_zc), "r"(0) : "memory");
                                            asm volatile(
                    "{\n\t"
                    ".reg .pred p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    ""
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 135267472;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 1018;\n\t"
                    "add.u32 blo, blo, 506;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(zm_a_2), "r"(zm_bl_2), "r"(tmem_zc), "r"(1) : "memory");
                                        }
                                        tcgen05_commit(zc_afull_addr + (((ad_cur + 1 < 2) ? ad_cur + 1 : (unsigned int)0)) * 8);
                                        if (zo_si != 0) {
                                            tcgen05_commit(zc_xfree_addr);
                                        }
                                    }
                                    zo_mup = zo_ka;
                                }
                                if (zo_i + 3 < items[zt_to + (int)bid + 1]) {
                                    int zl_word_3 = zo_mb[0];
                                    int zl_u_3 = zl_word_3 >> 21;
                                    int zl_nb_3 = (zl_word_3 >> 20 & 1) + 1;
                                    int zl_p_3 = zl_word_3 >> 12 & 255;
                                    int zl_up_3 = zl_u_3 << 8 | zl_p_3;
                                    long long zl_ci_3 = (long long)zo_mb[1];
                                    int zl_tok_3 = zo_mb[2];
                                    int zl_hd_3 = zo_mb[3] & 255;
                                    int zl_new_3 = ((zl_up_3 != zo_lup) ? 1 : 0);
                                    int zl_old_3 = ((zo_lup >= 0) ? 1 : 0);
                                    int zl_q_3 = zl_u_3 * zo_pm + zl_p_3;
                                    unsigned int zl_cs_3 = ((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0);
                                    if (elect_sync()) {
                                        if (zl_new_3 != 0) {
                                            {
                                                unsigned int _poll_v_57;
                                                const unsigned long long _poll_t0_57 = clock64();
                                                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_poll_v_57) : "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (zo_xcb + zl_q_3))) : "memory");
                                                while (_poll_v_57 < static_cast<unsigned int>((unsigned int)zo_ns)) {
                                                    const unsigned long long _poll_now_57 = clock64();
                                                    if (_poll_now_57 - _poll_t0_57 > 17179869184ull) {
                                                        asm volatile("trap;" ::: "memory");
                                                    }
                                                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_poll_v_57) : "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (zo_xcb + zl_q_3))) : "memory");
                                                }
                                            }
                                            asm volatile("fence.proxy.async.global;" ::: "memory");
                                        }
                                        mbarrier_arrive_expect_tx(zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8, zl_nb_3 * 24576);
                                        if (0 < zl_nb_3) {
                                            cp_async_bulk_gmem2smem(smem_zc_c_addr + zl_cs_3 * 49152 + 0, reinterpret_cast<const void*>(cws + zl_ci_3 * 16384ll), 8192, zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8);
                                            cp_async_bulk_gmem2smem(smem_zc_c_addr + zl_cs_3 * 49152 + 16384, reinterpret_cast<const void*>(cws + (zl_ci_3 * 16384ll + 8192ll)), 8192, zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8);
                                            tma_3d_gmem2smem(smem_zc_c_addr + zl_cs_3 * 49152 + 32768, (&Omap), 0, zl_tok_3, zl_hd_3, zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8);
                                        }
                                        if (1 < zl_nb_3) {
                                            cp_async_bulk_gmem2smem(smem_zc_c_addr + zl_cs_3 * 49152 + 8192, reinterpret_cast<const void*>(cws + (zl_ci_3 + 1ll) * 16384ll), 8192, zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8);
                                            cp_async_bulk_gmem2smem(smem_zc_c_addr + zl_cs_3 * 49152 + 24576, reinterpret_cast<const void*>(cws + ((zl_ci_3 + 1ll) * 16384ll + 8192ll)), 8192, zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8);
                                            tma_3d_gmem2smem(smem_zc_c_addr + zl_cs_3 * 49152 + 40960, (&Omap), 0, zl_tok_3 + 64, zl_hd_3, zc_cfull_addr + (((cv_cur + 1 < 3) ? cv_cur + 1 : (unsigned int)0)) * 8);
                                        }
                                    }
                                    if (zl_new_3 != 0 && zl_old_3 != 0) {
                                        int _parity_zc_xfree_4 = (int)((unsigned int)zo_nl % 2) ^ 1;
                                        mbarrier_wait(zc_xfree_addr, _parity_zc_xfree_4);
                                    }
                                    if (elect_sync()) {
                                        if (zl_new_3 != 0) {
                                            mbarrier_arrive_expect_tx(zc_xfull_addr, 32768);
                                            cp_async_bulk_gmem2smem(smem_zc_xh_addr + 0 * 32768, reinterpret_cast<const void*>(cws + (zo_xs0 + (long long)zl_q_3 * 32768ll)), 32768, zc_xfull_addr);
                                        }
                                    }
                                    zo_kb = zl_up_3;
                                    zo_lup = zo_kb;
                                }
                            }
                            zo_ni += zo_si * zo_live;
                            zo_nl += zo_sl * zo_live;
                            if (zo_i + 2 < items[zt_to + (int)bid + 1]) {
                                mbarrier_wait(zc_cfull_addr + (cv_cur) * 8, _phase_zc_cfull);
                                cv_cur += 1;
                                if (cv_cur == 3) { cv_cur = 0; _phase_zc_cfull ^= 1; }
                                zo_ta = zo_ma[2];
                                zo_hwa = zo_ma[3];
                            }
                            if (zo_i + 4 < items[zt_to + (int)bid + 1]) {
                                {
                                    zo_ma[0] = *reinterpret_cast<const int*>(items + (zt_tc + 4 * (zo_i + 4)));
                                }
                                {
                                    zo_ma[1] = *reinterpret_cast<const int*>(items + (zt_tc + 4 * (zo_i + 4) + 1));
                                }
                                {
                                    zo_ma[2] = *reinterpret_cast<const int*>(items + (zt_tc + 4 * (zo_i + 4) + 2));
                                }
                                {
                                    zo_ma[3] = *reinterpret_cast<const int*>(items + (zt_tc + 4 * (zo_i + 4) + 3));
                                }
                            }
                            int zd_w_0 = tid - 128 >> 5;
                            int zd_nv_0 = zo_hwb >> 8;
                            int zd_hd_0 = zo_hwb & 255;
                            unsigned int zd_ob_0 = smem_zc_c_addr + co_cur * 49152 + 32768;
                            int zd_r_0 = tid - 128 & 63;
                            unsigned int zd_rb_0 = zd_ob_0 + (unsigned int)((tid - 128 >> 6) * 8192 + zd_r_0 * 128);
                            mbarrier_wait(zc_afull_addr + (ad_cur) * 8, _phase_zc_afull);
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int zd_ta_0 = taddr + (unsigned int)(zd_w_0 * 32 << 16) + 192;
                            alignas(8) float zd_a0_0[32];
                            alignas(8) float zd_a1_0[32];
                            asm volatile(
                                "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                : "=f"(zd_a0_0[0]), "=f"(zd_a0_0[1]), "=f"(zd_a0_0[2]), "=f"(zd_a0_0[3]), "=f"(zd_a0_0[4]), "=f"(zd_a0_0[5]), "=f"(zd_a0_0[6]), "=f"(zd_a0_0[7]), "=f"(zd_a0_0[8]), "=f"(zd_a0_0[9]), "=f"(zd_a0_0[10]), "=f"(zd_a0_0[11]), "=f"(zd_a0_0[12]), "=f"(zd_a0_0[13]), "=f"(zd_a0_0[14]), "=f"(zd_a0_0[15]), "=f"(zd_a0_0[16]), "=f"(zd_a0_0[17]), "=f"(zd_a0_0[18]), "=f"(zd_a0_0[19]), "=f"(zd_a0_0[20]), "=f"(zd_a0_0[21]), "=f"(zd_a0_0[22]), "=f"(zd_a0_0[23]), "=f"(zd_a0_0[24]), "=f"(zd_a0_0[25]), "=f"(zd_a0_0[26]), "=f"(zd_a0_0[27]), "=f"(zd_a0_0[28]), "=f"(zd_a0_0[29]), "=f"(zd_a0_0[30]), "=f"(zd_a0_0[31])
                                : "r"(zd_ta_0));
                            asm volatile(
                                "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                : "=f"(zd_a1_0[0]), "=f"(zd_a1_0[1]), "=f"(zd_a1_0[2]), "=f"(zd_a1_0[3]), "=f"(zd_a1_0[4]), "=f"(zd_a1_0[5]), "=f"(zd_a1_0[6]), "=f"(zd_a1_0[7]), "=f"(zd_a1_0[8]), "=f"(zd_a1_0[9]), "=f"(zd_a1_0[10]), "=f"(zd_a1_0[11]), "=f"(zd_a1_0[12]), "=f"(zd_a1_0[13]), "=f"(zd_a1_0[14]), "=f"(zd_a1_0[15]), "=f"(zd_a1_0[16]), "=f"(zd_a1_0[17]), "=f"(zd_a1_0[18]), "=f"(zd_a1_0[19]), "=f"(zd_a1_0[20]), "=f"(zd_a1_0[21]), "=f"(zd_a1_0[22]), "=f"(zd_a1_0[23]), "=f"(zd_a1_0[24]), "=f"(zd_a1_0[25]), "=f"(zd_a1_0[26]), "=f"(zd_a1_0[27]), "=f"(zd_a1_0[28]), "=f"(zd_a1_0[29]), "=f"(zd_a1_0[30]), "=f"(zd_a1_0[31])
                                : "r"(zd_ta_0 + 32));
                            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                            asm volatile("tcgen05.fence::before_thread_sync;");
                            if (tid - 128 < zd_nv_0) {
                                alignas(8) unsigned int zd_ow_2[16];
                                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_2[(0) + 3]))
                                    : "r"(zd_rb_0 + (unsigned int)((0 ^ zd_r_0 & 7) << 4)));
                                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_2[4])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_2[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_2[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_2[(4) + 3]))
                                    : "r"(zd_rb_0 + (unsigned int)((1 ^ zd_r_0 & 7) << 4)));
                                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_2[8])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_2[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_2[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_2[(8) + 3]))
                                    : "r"(zd_rb_0 + (unsigned int)((2 ^ zd_r_0 & 7) << 4)));
                                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_2[12])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_2[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_2[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_2[(12) + 3]))
                                    : "r"(zd_rb_0 + (unsigned int)((3 ^ zd_r_0 & 7) << 4)));
                                alignas(8) float zd_of_2[32];
                                #pragma unroll
                                for (int _pair = 0; _pair < 16; _pair++) {
                                    (&zd_of_2[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(zd_ow_2[_pair]) << 16);
                                    (&zd_of_2[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(zd_ow_2[_pair]) & 0xffff0000u);
                                }
                                zd_of_2[0] = zd_of_2[0] + ((1) ? zd_a0_0[0] : zd_a1_0[0]);
                                zd_of_2[1] = zd_of_2[1] + ((1) ? zd_a0_0[1] : zd_a1_0[1]);
                                zd_of_2[2] = zd_of_2[2] + ((1) ? zd_a0_0[2] : zd_a1_0[2]);
                                zd_of_2[3] = zd_of_2[3] + ((1) ? zd_a0_0[3] : zd_a1_0[3]);
                                zd_of_2[4] = zd_of_2[4] + ((1) ? zd_a0_0[4] : zd_a1_0[4]);
                                zd_of_2[5] = zd_of_2[5] + ((1) ? zd_a0_0[5] : zd_a1_0[5]);
                                zd_of_2[6] = zd_of_2[6] + ((1) ? zd_a0_0[6] : zd_a1_0[6]);
                                zd_of_2[7] = zd_of_2[7] + ((1) ? zd_a0_0[7] : zd_a1_0[7]);
                                zd_of_2[8] = zd_of_2[8] + ((1) ? zd_a0_0[8] : zd_a1_0[8]);
                                zd_of_2[9] = zd_of_2[9] + ((1) ? zd_a0_0[9] : zd_a1_0[9]);
                                zd_of_2[10] = zd_of_2[10] + ((1) ? zd_a0_0[10] : zd_a1_0[10]);
                                zd_of_2[11] = zd_of_2[11] + ((1) ? zd_a0_0[11] : zd_a1_0[11]);
                                zd_of_2[12] = zd_of_2[12] + ((1) ? zd_a0_0[12] : zd_a1_0[12]);
                                zd_of_2[13] = zd_of_2[13] + ((1) ? zd_a0_0[13] : zd_a1_0[13]);
                                zd_of_2[14] = zd_of_2[14] + ((1) ? zd_a0_0[14] : zd_a1_0[14]);
                                zd_of_2[15] = zd_of_2[15] + ((1) ? zd_a0_0[15] : zd_a1_0[15]);
                                zd_of_2[16] = zd_of_2[16] + ((1) ? zd_a0_0[16] : zd_a1_0[16]);
                                zd_of_2[17] = zd_of_2[17] + ((1) ? zd_a0_0[17] : zd_a1_0[17]);
                                zd_of_2[18] = zd_of_2[18] + ((1) ? zd_a0_0[18] : zd_a1_0[18]);
                                zd_of_2[19] = zd_of_2[19] + ((1) ? zd_a0_0[19] : zd_a1_0[19]);
                                zd_of_2[20] = zd_of_2[20] + ((1) ? zd_a0_0[20] : zd_a1_0[20]);
                                zd_of_2[21] = zd_of_2[21] + ((1) ? zd_a0_0[21] : zd_a1_0[21]);
                                zd_of_2[22] = zd_of_2[22] + ((1) ? zd_a0_0[22] : zd_a1_0[22]);
                                zd_of_2[23] = zd_of_2[23] + ((1) ? zd_a0_0[23] : zd_a1_0[23]);
                                zd_of_2[24] = zd_of_2[24] + ((1) ? zd_a0_0[24] : zd_a1_0[24]);
                                zd_of_2[25] = zd_of_2[25] + ((1) ? zd_a0_0[25] : zd_a1_0[25]);
                                zd_of_2[26] = zd_of_2[26] + ((1) ? zd_a0_0[26] : zd_a1_0[26]);
                                zd_of_2[27] = zd_of_2[27] + ((1) ? zd_a0_0[27] : zd_a1_0[27]);
                                zd_of_2[28] = zd_of_2[28] + ((1) ? zd_a0_0[28] : zd_a1_0[28]);
                                zd_of_2[29] = zd_of_2[29] + ((1) ? zd_a0_0[29] : zd_a1_0[29]);
                                zd_of_2[30] = zd_of_2[30] + ((1) ? zd_a0_0[30] : zd_a1_0[30]);
                                zd_of_2[31] = zd_of_2[31] + ((1) ? zd_a0_0[31] : zd_a1_0[31]);
                                alignas(8) unsigned int zd_ow2_2[16];
                                #pragma unroll
                                for (int _lp = 0; _lp < 16; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zd_of_2[_lp*2 + 0], zd_of_2[_lp*2+1 + 0]));
                                    zd_ow2_2[_lp] = *(uint32_t*)&_bf2;
                                }
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(zd_rb_0 + (unsigned int)((0 ^ zd_r_0 & 7) << 4)), "r"(zd_ow2_2[0]), "r"(zd_ow2_2[1]), "r"(zd_ow2_2[2]), "r"(zd_ow2_2[3]) : "memory");
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(zd_rb_0 + (unsigned int)((1 ^ zd_r_0 & 7) << 4)), "r"(zd_ow2_2[4]), "r"(zd_ow2_2[5]), "r"(zd_ow2_2[6]), "r"(zd_ow2_2[7]) : "memory");
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(zd_rb_0 + (unsigned int)((2 ^ zd_r_0 & 7) << 4)), "r"(zd_ow2_2[8]), "r"(zd_ow2_2[9]), "r"(zd_ow2_2[10]), "r"(zd_ow2_2[11]) : "memory");
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(zd_rb_0 + (unsigned int)((3 ^ zd_r_0 & 7) << 4)), "r"(zd_ow2_2[12]), "r"(zd_ow2_2[13]), "r"(zd_ow2_2[14]), "r"(zd_ow2_2[15]) : "memory");
                            }
                            if (tid - 128 < zd_nv_0) {
                                alignas(8) unsigned int zd_ow_3[16];
                                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_3[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_3[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_3[(0) + 3]))
                                    : "r"(zd_rb_0 + (unsigned int)((4 ^ zd_r_0 & 7) << 4)));
                                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_3[4])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_3[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_3[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_3[(4) + 3]))
                                    : "r"(zd_rb_0 + (unsigned int)((5 ^ zd_r_0 & 7) << 4)));
                                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_3[8])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_3[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_3[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_3[(8) + 3]))
                                    : "r"(zd_rb_0 + (unsigned int)((6 ^ zd_r_0 & 7) << 4)));
                                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_3[12])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_3[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_3[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_ow_3[(12) + 3]))
                                    : "r"(zd_rb_0 + (unsigned int)((7 ^ zd_r_0 & 7) << 4)));
                                alignas(8) float zd_of_3[32];
                                #pragma unroll
                                for (int _pair = 0; _pair < 16; _pair++) {
                                    (&zd_of_3[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(zd_ow_3[_pair]) << 16);
                                    (&zd_of_3[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(zd_ow_3[_pair]) & 0xffff0000u);
                                }
                                zd_of_3[0] = zd_of_3[0] + ((0) ? zd_a0_0[0] : zd_a1_0[0]);
                                zd_of_3[1] = zd_of_3[1] + ((0) ? zd_a0_0[1] : zd_a1_0[1]);
                                zd_of_3[2] = zd_of_3[2] + ((0) ? zd_a0_0[2] : zd_a1_0[2]);
                                zd_of_3[3] = zd_of_3[3] + ((0) ? zd_a0_0[3] : zd_a1_0[3]);
                                zd_of_3[4] = zd_of_3[4] + ((0) ? zd_a0_0[4] : zd_a1_0[4]);
                                zd_of_3[5] = zd_of_3[5] + ((0) ? zd_a0_0[5] : zd_a1_0[5]);
                                zd_of_3[6] = zd_of_3[6] + ((0) ? zd_a0_0[6] : zd_a1_0[6]);
                                zd_of_3[7] = zd_of_3[7] + ((0) ? zd_a0_0[7] : zd_a1_0[7]);
                                zd_of_3[8] = zd_of_3[8] + ((0) ? zd_a0_0[8] : zd_a1_0[8]);
                                zd_of_3[9] = zd_of_3[9] + ((0) ? zd_a0_0[9] : zd_a1_0[9]);
                                zd_of_3[10] = zd_of_3[10] + ((0) ? zd_a0_0[10] : zd_a1_0[10]);
                                zd_of_3[11] = zd_of_3[11] + ((0) ? zd_a0_0[11] : zd_a1_0[11]);
                                zd_of_3[12] = zd_of_3[12] + ((0) ? zd_a0_0[12] : zd_a1_0[12]);
                                zd_of_3[13] = zd_of_3[13] + ((0) ? zd_a0_0[13] : zd_a1_0[13]);
                                zd_of_3[14] = zd_of_3[14] + ((0) ? zd_a0_0[14] : zd_a1_0[14]);
                                zd_of_3[15] = zd_of_3[15] + ((0) ? zd_a0_0[15] : zd_a1_0[15]);
                                zd_of_3[16] = zd_of_3[16] + ((0) ? zd_a0_0[16] : zd_a1_0[16]);
                                zd_of_3[17] = zd_of_3[17] + ((0) ? zd_a0_0[17] : zd_a1_0[17]);
                                zd_of_3[18] = zd_of_3[18] + ((0) ? zd_a0_0[18] : zd_a1_0[18]);
                                zd_of_3[19] = zd_of_3[19] + ((0) ? zd_a0_0[19] : zd_a1_0[19]);
                                zd_of_3[20] = zd_of_3[20] + ((0) ? zd_a0_0[20] : zd_a1_0[20]);
                                zd_of_3[21] = zd_of_3[21] + ((0) ? zd_a0_0[21] : zd_a1_0[21]);
                                zd_of_3[22] = zd_of_3[22] + ((0) ? zd_a0_0[22] : zd_a1_0[22]);
                                zd_of_3[23] = zd_of_3[23] + ((0) ? zd_a0_0[23] : zd_a1_0[23]);
                                zd_of_3[24] = zd_of_3[24] + ((0) ? zd_a0_0[24] : zd_a1_0[24]);
                                zd_of_3[25] = zd_of_3[25] + ((0) ? zd_a0_0[25] : zd_a1_0[25]);
                                zd_of_3[26] = zd_of_3[26] + ((0) ? zd_a0_0[26] : zd_a1_0[26]);
                                zd_of_3[27] = zd_of_3[27] + ((0) ? zd_a0_0[27] : zd_a1_0[27]);
                                zd_of_3[28] = zd_of_3[28] + ((0) ? zd_a0_0[28] : zd_a1_0[28]);
                                zd_of_3[29] = zd_of_3[29] + ((0) ? zd_a0_0[29] : zd_a1_0[29]);
                                zd_of_3[30] = zd_of_3[30] + ((0) ? zd_a0_0[30] : zd_a1_0[30]);
                                zd_of_3[31] = zd_of_3[31] + ((0) ? zd_a0_0[31] : zd_a1_0[31]);
                                alignas(8) unsigned int zd_ow2_3[16];
                                #pragma unroll
                                for (int _lp = 0; _lp < 16; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zd_of_3[_lp*2 + 0], zd_of_3[_lp*2+1 + 0]));
                                    zd_ow2_3[_lp] = *(uint32_t*)&_bf2;
                                }
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(zd_rb_0 + (unsigned int)((4 ^ zd_r_0 & 7) << 4)), "r"(zd_ow2_3[0]), "r"(zd_ow2_3[1]), "r"(zd_ow2_3[2]), "r"(zd_ow2_3[3]) : "memory");
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(zd_rb_0 + (unsigned int)((5 ^ zd_r_0 & 7) << 4)), "r"(zd_ow2_3[4]), "r"(zd_ow2_3[5]), "r"(zd_ow2_3[6]), "r"(zd_ow2_3[7]) : "memory");
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(zd_rb_0 + (unsigned int)((6 ^ zd_r_0 & 7) << 4)), "r"(zd_ow2_3[8]), "r"(zd_ow2_3[9]), "r"(zd_ow2_3[10]), "r"(zd_ow2_3[11]) : "memory");
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(zd_rb_0 + (unsigned int)((7 ^ zd_r_0 & 7) << 4)), "r"(zd_ow2_3[12]), "r"(zd_ow2_3[13]), "r"(zd_ow2_3[14]), "r"(zd_ow2_3[15]) : "memory");
                            }
                            __syncwarp();
                            int zd_c_0 = lane & 7;
                            unsigned int* zd_o_0 = reinterpret_cast<unsigned int*>(O);
                            int zd_rr_8 = zd_w_0 * 32 + (lane >> 3);
                            if (zd_rr_8 < zd_nv_0) {
                                int zd_r2_8 = zd_rr_8 & 63;
                                alignas(8) unsigned int zd_v_8[4];
                                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&zd_v_8[0])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_8[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_8[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_8[(0) + 3]))
                                    : "r"(zd_ob_0 + (unsigned int)((zd_rr_8 >> 6) * 8192 + zd_r2_8 * 128 + ((zd_c_0 ^ zd_r2_8 & 7) << 4))));
                                {
                                    auto _gst_58 = zd_o_0 + (((long long)(zo_tb + zd_rr_8) * (long long)num_heads + (long long)zd_hd_0) * 32ll + (long long)(zd_c_0 * 4));
                                    __builtin_assume(__isGlobal(_gst_58));
                                    reinterpret_cast<int4*>(_gst_58)[0] = reinterpret_cast<int4*>(zd_v_8)[0];
                                }
                            }
                            int zd_rr_9 = zd_w_0 * 32 + 4 + (lane >> 3);
                            if (zd_rr_9 < zd_nv_0) {
                                int zd_r2_9 = zd_rr_9 & 63;
                                alignas(8) unsigned int zd_v_9[4];
                                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&zd_v_9[0])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_9[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_9[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_9[(0) + 3]))
                                    : "r"(zd_ob_0 + (unsigned int)((zd_rr_9 >> 6) * 8192 + zd_r2_9 * 128 + ((zd_c_0 ^ zd_r2_9 & 7) << 4))));
                                {
                                    auto _gst_59 = zd_o_0 + (((long long)(zo_tb + zd_rr_9) * (long long)num_heads + (long long)zd_hd_0) * 32ll + (long long)(zd_c_0 * 4));
                                    __builtin_assume(__isGlobal(_gst_59));
                                    reinterpret_cast<int4*>(_gst_59)[0] = reinterpret_cast<int4*>(zd_v_9)[0];
                                }
                            }
                            int zd_rr_10 = zd_w_0 * 32 + 8 + (lane >> 3);
                            if (zd_rr_10 < zd_nv_0) {
                                int zd_r2_10 = zd_rr_10 & 63;
                                alignas(8) unsigned int zd_v_10[4];
                                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&zd_v_10[0])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_10[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_10[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_10[(0) + 3]))
                                    : "r"(zd_ob_0 + (unsigned int)((zd_rr_10 >> 6) * 8192 + zd_r2_10 * 128 + ((zd_c_0 ^ zd_r2_10 & 7) << 4))));
                                {
                                    auto _gst_60 = zd_o_0 + (((long long)(zo_tb + zd_rr_10) * (long long)num_heads + (long long)zd_hd_0) * 32ll + (long long)(zd_c_0 * 4));
                                    __builtin_assume(__isGlobal(_gst_60));
                                    reinterpret_cast<int4*>(_gst_60)[0] = reinterpret_cast<int4*>(zd_v_10)[0];
                                }
                            }
                            int zd_rr_11 = zd_w_0 * 32 + 12 + (lane >> 3);
                            if (zd_rr_11 < zd_nv_0) {
                                int zd_r2_11 = zd_rr_11 & 63;
                                alignas(8) unsigned int zd_v_11[4];
                                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&zd_v_11[0])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_11[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_11[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_11[(0) + 3]))
                                    : "r"(zd_ob_0 + (unsigned int)((zd_rr_11 >> 6) * 8192 + zd_r2_11 * 128 + ((zd_c_0 ^ zd_r2_11 & 7) << 4))));
                                {
                                    auto _gst_61 = zd_o_0 + (((long long)(zo_tb + zd_rr_11) * (long long)num_heads + (long long)zd_hd_0) * 32ll + (long long)(zd_c_0 * 4));
                                    __builtin_assume(__isGlobal(_gst_61));
                                    reinterpret_cast<int4*>(_gst_61)[0] = reinterpret_cast<int4*>(zd_v_11)[0];
                                }
                            }
                            int zd_rr_12 = zd_w_0 * 32 + 16 + (lane >> 3);
                            if (zd_rr_12 < zd_nv_0) {
                                int zd_r2_12 = zd_rr_12 & 63;
                                alignas(8) unsigned int zd_v_12[4];
                                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&zd_v_12[0])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_12[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_12[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_12[(0) + 3]))
                                    : "r"(zd_ob_0 + (unsigned int)((zd_rr_12 >> 6) * 8192 + zd_r2_12 * 128 + ((zd_c_0 ^ zd_r2_12 & 7) << 4))));
                                {
                                    auto _gst_62 = zd_o_0 + (((long long)(zo_tb + zd_rr_12) * (long long)num_heads + (long long)zd_hd_0) * 32ll + (long long)(zd_c_0 * 4));
                                    __builtin_assume(__isGlobal(_gst_62));
                                    reinterpret_cast<int4*>(_gst_62)[0] = reinterpret_cast<int4*>(zd_v_12)[0];
                                }
                            }
                            int zd_rr_13 = zd_w_0 * 32 + 20 + (lane >> 3);
                            if (zd_rr_13 < zd_nv_0) {
                                int zd_r2_13 = zd_rr_13 & 63;
                                alignas(8) unsigned int zd_v_13[4];
                                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&zd_v_13[0])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_13[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_13[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_13[(0) + 3]))
                                    : "r"(zd_ob_0 + (unsigned int)((zd_rr_13 >> 6) * 8192 + zd_r2_13 * 128 + ((zd_c_0 ^ zd_r2_13 & 7) << 4))));
                                {
                                    auto _gst_63 = zd_o_0 + (((long long)(zo_tb + zd_rr_13) * (long long)num_heads + (long long)zd_hd_0) * 32ll + (long long)(zd_c_0 * 4));
                                    __builtin_assume(__isGlobal(_gst_63));
                                    reinterpret_cast<int4*>(_gst_63)[0] = reinterpret_cast<int4*>(zd_v_13)[0];
                                }
                            }
                            int zd_rr_14 = zd_w_0 * 32 + 24 + (lane >> 3);
                            if (zd_rr_14 < zd_nv_0) {
                                int zd_r2_14 = zd_rr_14 & 63;
                                alignas(8) unsigned int zd_v_14[4];
                                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&zd_v_14[0])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_14[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_14[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_14[(0) + 3]))
                                    : "r"(zd_ob_0 + (unsigned int)((zd_rr_14 >> 6) * 8192 + zd_r2_14 * 128 + ((zd_c_0 ^ zd_r2_14 & 7) << 4))));
                                {
                                    auto _gst_64 = zd_o_0 + (((long long)(zo_tb + zd_rr_14) * (long long)num_heads + (long long)zd_hd_0) * 32ll + (long long)(zd_c_0 * 4));
                                    __builtin_assume(__isGlobal(_gst_64));
                                    reinterpret_cast<int4*>(_gst_64)[0] = reinterpret_cast<int4*>(zd_v_14)[0];
                                }
                            }
                            int zd_rr_15 = zd_w_0 * 32 + 28 + (lane >> 3);
                            if (zd_rr_15 < zd_nv_0) {
                                int zd_r2_15 = zd_rr_15 & 63;
                                alignas(8) unsigned int zd_v_15[4];
                                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&zd_v_15[0])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_15[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_15[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&zd_v_15[(0) + 3]))
                                    : "r"(zd_ob_0 + (unsigned int)((zd_rr_15 >> 6) * 8192 + zd_r2_15 * 128 + ((zd_c_0 ^ zd_r2_15 & 7) << 4))));
                                {
                                    auto _gst_65 = zd_o_0 + (((long long)(zo_tb + zd_rr_15) * (long long)num_heads + (long long)zd_hd_0) * 32ll + (long long)(zd_c_0 * 4));
                                    __builtin_assume(__isGlobal(_gst_65));
                                    reinterpret_cast<int4*>(_gst_65)[0] = reinterpret_cast<int4*>(zd_v_15)[0];
                                }
                            }
                            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                            mbarrier_arrive(zc_aempty_addr + (ad_cur) * 8);
                            ad_cur += 1;
                            if (ad_cur == 2) { ad_cur = 0; _phase_zc_aempty ^= 1; _phase_zc_afull ^= 1; }
                            co_cur += 1;
                            if (co_cur == 3) { co_cur = 0; }
                        }
                    }
                }
            }
            asm volatile("barrier.arrive 6, 288;" ::: "memory");
        }
    }
    // ---- Role: gate_w ----
    if (warp == 8) {
        { // gate_w_main
            unsigned int g_cur8 = 0;
            int lane8 = lane;
            int w8_cur = 0;
            int ord8 = 0;
            asm volatile("barrier.sync 3, 384;" ::: "memory");
            unsigned int zkg8 = (unsigned int)((((smem_scan[0] == 0) ? (unsigned int)bid : (unsigned int)num_items) < (unsigned int)num_items) ? smem_zx[0] : 0);
            unsigned int zng8 = ((zkg8 != 0) ? ((unsigned int)num_items - 1 - ((smem_scan[0] == 0) ? (unsigned int)bid : (unsigned int)num_items)) / (unsigned int)num_bids + 1 : 0);
            unsigned int zlog8 = ((zkg8 != 0) ? 0 : ((smem_scan[0] == 0) ? (unsigned int)bid : (unsigned int)num_items));
            unsigned int zhig8 = ((zkg8 != 0) ? zng8 * 2 : (unsigned int)num_items);
            unsigned int zstg8 = ((zkg8 != 0) ? 1 : (unsigned int)num_bids);
            unsigned int _phase_gate_empty_cg0 = 1;
            #pragma unroll 1
            for (unsigned int it8 = zlog8; it8 < zhig8; it8 += zstg8) {
                unsigned int zpg8 = ((zkg8 != 0 && it8 >= zng8) ? 1u : 0u);
                if (zkg8 != 0 && it8 == zng8) {
                    asm volatile("barrier.sync 4, 384;" ::: "memory");
                }
                unsigned int zig8 = ((zkg8 != 0) ? ((smem_scan[0] == 0) ? (unsigned int)bid : (unsigned int)num_items) + (it8 - zpg8 * zng8) * (unsigned int)num_bids : it8);
                int xh_4 = 0;
                int seq_4 = items[(int)zig8 * 4];
                int head_4 = items[(int)zig8 * 4 + 1];
                head_4 = head_4 & 65535;
                int cut_4 = items[(int)zig8 * 4 + 2];
                int span_4 = items[(int)zig8 * 4 + 3];
                int rs_4 = cu_seqlens[seq_4];
                int re_4 = cu_seqlens[seq_4 + 1];
                int start_4 = ((rs_4 < 0) ? 0 : ((rs_4 > total_tokens) ? total_tokens : rs_4));
                int end_4 = ((re_4 < start_4) ? start_4 : ((re_4 > total_tokens) ? total_tokens : re_4));
                int tok0_4 = start_4 + cut_4 * 64;
                int tokend_4 = start_4 + (cut_4 + span_4) * 64;
                tokend_4 = ((end_4 < tokend_4) ? end_4 : tokend_4);
                int start_tok_4 = tok0_4;
                int cstart_4 = 0;
                int abs0_4 = cut_4 * num_hh;
                int nch_4 = span_4 * num_hh;
                int nch_v_4 = ((tokend_4 - tok0_4) * num_hh + 63) / 64;
                nch_v_4 = ((tokend_4 <= tok0_4) ? 0 : nch_v_4);
                nch_4 = ((nch_v_4 < nch_4) ? nch_v_4 : nch_4);
                int wstart_4 = 0;
                int owns_end_4 = ((tokend_4 >= end_4) ? 1 : 0);
                float la = 0.0f;
                float lb = 0.0f;
                int vt8 = 0;
                #pragma unroll 1
                for (int i8 = 0; i8 < nch_4; i8++) {
                    int x8 = cstart_4 + i8;
                    int blk8 = x8 / num_hh;
                    int cb8 = x8 - blk8 * num_hh;
                    int tok0_blk8 = start_tok_4 + blk8 * 64;
                    if (i8 == 0 || cb8 == 0) {
                        vt8 = tokend_4 - tok0_blk8;
                        vt8 = ((vt8 > 64) ? 64 : ((vt8 < 0) ? 0 : vt8));
                        int ta = lane8;
                        int tb = lane8 + 32;
                        float ga = 1.0f;
                        float gb = 1.0f;
                        if (ta < vt8) {
                            ga = gate[(tok0_blk8 + ta) * num_heads + head_4];
                        }
                        if (tb < vt8) {
                            gb = gate[(tok0_blk8 + tb) * num_heads + head_4];
                        }
                        float _log2_0;
                        asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(_log2_0) : "f"(ga + 1e-10f));
                        la = ((ta < vt8) ? _log2_0 : 0.0f);
                        float _log2_1;
                        asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(_log2_1) : "f"(gb + 1e-10f));
                        lb = ((tb < vt8) ? _log2_1 : 0.0f);
                        float ua_0 = __shfl_up_sync(0xFFFFFFFF, la, 1, 32);
                        float ub8_0 = __shfl_up_sync(0xFFFFFFFF, lb, 1, 32);
                        if (lane8 >= 1) {
                            la = la + ua_0;
                            lb = lb + ub8_0;
                        }
                        float ua_1 = __shfl_up_sync(0xFFFFFFFF, la, 2, 32);
                        float ub8_1 = __shfl_up_sync(0xFFFFFFFF, lb, 2, 32);
                        if (lane8 >= 2) {
                            la = la + ua_1;
                            lb = lb + ub8_1;
                        }
                        float ua_2 = __shfl_up_sync(0xFFFFFFFF, la, 4, 32);
                        float ub8_2 = __shfl_up_sync(0xFFFFFFFF, lb, 4, 32);
                        if (lane8 >= 4) {
                            la = la + ua_2;
                            lb = lb + ub8_2;
                        }
                        float ua_3 = __shfl_up_sync(0xFFFFFFFF, la, 8, 32);
                        float ub8_3 = __shfl_up_sync(0xFFFFFFFF, lb, 8, 32);
                        if (lane8 >= 8) {
                            la = la + ua_3;
                            lb = lb + ub8_3;
                        }
                        float ua_4 = __shfl_up_sync(0xFFFFFFFF, la, 16, 32);
                        float ub8_4 = __shfl_up_sync(0xFFFFFFFF, lb, 16, 32);
                        if (lane8 >= 16) {
                            la = la + ua_4;
                            lb = lb + ub8_4;
                        }
                        float _shfl_sync_2;
                        asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xFFFFFFFF;" : "=f"(_shfl_sync_2) : "f"(la), "r"(31));
                        lb = lb + _shfl_sync_2;
                    }
                    int exp_row0_8 = start_tok_4 * num_hh + x8 * 64;
                    mbarrier_wait(gate_empty_cg0_addr + (g_cur8) * 8, _phase_gate_empty_cg0);
                    mbarrier_wait(gate_empty_cg1_addr + (g_cur8) * 8, _phase_gate_empty_cg0);
                    int gbase8 = g_cur8 * 64;
                    smem_ct[gbase8 + lane8] = la;
                    smem_ct[gbase8 + lane8 + 32] = lb;
                    __syncwarp();
                    float base8 = 0.0f;
                    if (cb8 > 0) {
                        base8 = smem_ct[gbase8 + (cb8 * 64 - 1) / num_hh];
                    }
                    int vr8 = vt8 * num_hh - cb8 * 64;
                    vr8 = ((vr8 > 64) ? 64 : ((vr8 < 0) ? 0 : vr8));
                    float cs63h8 = 0.0f;
                    cs63h8 = smem_ct[gbase8 + (cb8 * 64 + 63) / num_hh] - base8;
                    #pragma unroll
                    for (int hh = 0; hh < 2; hh++) {
                        int m8 = lane8 + hh * 32;
                        int tm8 = (cb8 * 64 + m8) / num_hh;
                        float bl8 = smem_ct[gbase8 + tm8];
                        float be8 = 0.0f;
                        if (m8 < vr8) {
                            be8 = beta[(exp_row0_8 + m8) * num_heads + head_4];
                        }
                        smem_blk[gbase8 + m8] = bl8;
                        smem_cs[gbase8 + m8] = bl8 - base8;
                        smem_beta[gbase8 + m8] = be8;
                        float cs_m8 = bl8 - base8;
                        float cs63_8 = cs63h8;
                        float ct_m8 = smem_ct[gbase8 + m8];
                        float _exp2_3 = approx_exp2(cs_m8);
                        smem_ecs[gbase8 + m8] = _exp2_3;
                        float _exp2_4_1 = approx_exp2(cs63_8 - cs_m8);
                        smem_edec[gbase8 + m8] = ((m8 < vr8) ? _exp2_4_1 : 0.0f);
                        float _exp2_5 = approx_exp2(ct_m8);
                        smem_ect[gbase8 + m8] = _exp2_5 * scale;
                        float _exp2_6 = approx_exp2(-cs_m8);
                        smem_eics[gbase8 + m8] = _exp2_6 * be8;
                        float _exp2_7 = approx_exp2(-bl8);
                        smem_eib[gbase8 + m8] = _exp2_7;
                    }
                    mbarrier_arrive(gate_full_addr + (g_cur8) * 8);
                    g_cur8 += 1;
                    if (g_cur8 == 4) { g_cur8 = 0; _phase_gate_empty_cg0 ^= 1; }
                }
                ord8 = ord8 + 1;
            }
        }
    }
    // ---- Role: tma_w ----
    if (warp == 9) {
        { // tma_w_main
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&Q))) : "memory");
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&K))) : "memory");
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&V))) : "memory");
            unsigned int kq_cur9 = 0;
            unsigned int v_cur9 = 0;
            unsigned int tinv_cur9 = 0;
            unsigned int a_cur9 = 0;
            asm volatile("barrier.sync 3, 384;" ::: "memory");
            unsigned int zk9 = (unsigned int)((((smem_scan[0] == 0) ? (unsigned int)bid : (unsigned int)num_items) < (unsigned int)num_items) ? smem_zx[0] : 0);
            unsigned int zn9 = ((zk9 != 0) ? ((unsigned int)num_items - 1 - ((smem_scan[0] == 0) ? (unsigned int)bid : (unsigned int)num_items)) / (unsigned int)num_bids + 1 : 0);
            unsigned int zlo9 = ((zk9 != 0) ? 0 : ((smem_scan[0] == 0) ? (unsigned int)bid : (unsigned int)num_items));
            unsigned int zhi9 = ((zk9 != 0) ? zn9 * 2 : (unsigned int)num_items);
            unsigned int zst9 = ((zk9 != 0) ? 1 : (unsigned int)num_bids);
            unsigned int _phase_kq_empty = 1;
            unsigned int _phase_v_empty = 1;
            unsigned int _phase_tinv_empty_w = 1;
            unsigned int _phase_a_empty_w = 1;
            #pragma unroll 1
            for (unsigned int it9 = zlo9; it9 < zhi9; it9 += zst9) {
                int w9 = 0;
                unsigned int zp9 = ((zk9 != 0 && it9 >= zn9) ? 1u : 0u);
                unsigned int zi9 = ((zk9 != 0) ? ((smem_scan[0] == 0) ? (unsigned int)bid : (unsigned int)num_items) + (it9 - zp9 * zn9) * (unsigned int)num_bids : it9);
                unsigned int zv9 = ((zp9 != 0 || zk9 == 0) ? 1u : 0u);
                zv9 = ((zp9 == 0) ? 1u : 0u);
                if (zk9 != 0 && it9 == zn9) {
                    asm volatile("barrier.sync 4, 384;" ::: "memory");
                }
                int xh_5 = 0;
                int seq_5 = items[(int)zi9 * 4];
                int head_5 = items[(int)zi9 * 4 + 1];
                head_5 = head_5 & 65535;
                int cut_5 = items[(int)zi9 * 4 + 2];
                int span_5 = items[(int)zi9 * 4 + 3];
                int rs_5 = cu_seqlens[seq_5];
                int re_5 = cu_seqlens[seq_5 + 1];
                int start_5 = ((rs_5 < 0) ? 0 : ((rs_5 > total_tokens) ? total_tokens : rs_5));
                int end_5 = ((re_5 < start_5) ? start_5 : ((re_5 > total_tokens) ? total_tokens : re_5));
                int tok0_5 = start_5 + cut_5 * 64;
                int tokend_5 = start_5 + (cut_5 + span_5) * 64;
                tokend_5 = ((end_5 < tokend_5) ? end_5 : tokend_5);
                int start_tok_5 = tok0_5;
                int cstart_5 = 0;
                int abs0_5 = cut_5 * num_hh;
                int nch_5 = span_5 * num_hh;
                int nch_v_5 = ((tokend_5 - tok0_5) * num_hh + 63) / 64;
                nch_v_5 = ((tokend_5 <= tok0_5) ? 0 : nch_v_5);
                nch_5 = ((nch_v_5 < nch_5) ? nch_v_5 : nch_5);
                int wstart_5 = 0;
                int owns_end_5 = ((tokend_5 >= end_5) ? 1 : 0);
                int blk9c = cstart_5 / num_hh;
                int cb9c = cstart_5 - blk9c * num_hh;
                #pragma unroll 1
                for (int i9 = 0; i9 < nch_5; i9++) {
                    int x9 = cstart_5 + i9;
                    int blk9 = blk9c;
                    int exp_row9 = start_tok_5 * num_hh + x9 * 64;
                    int tok_blk9 = start_tok_5 + blk9 * 64;
                    int m9 = i9 & 1;
                    mbarrier_wait_hint(kq_empty_addr + (kq_cur9) * 8, _phase_kq_empty, 10000000);
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(kq_full_addr + (kq_cur9) * 8, 32768);
                        #pragma unroll
                        for (int kh = 0; kh < 2; kh++) {
                            unsigned int k_dst9 = smem_kq_addr + kq_cur9 * 32768 + (unsigned int)(kh * 16384 + m9 * 8192);
                            unsigned int q_dst9 = smem_kq_addr + kq_cur9 * 32768 + (unsigned int)(kh * 16384 + (1 - m9) * 8192);
                            tma_3d_gmem2smem(k_dst9, (&K), kh * 64, exp_row9, head_5, kq_full_addr + (kq_cur9) * 8);
                            tma_3d_gmem2smem(q_dst9, (&Q), kh * 64, tok_blk9, head_5, kq_full_addr + (kq_cur9) * 8);
                            if (i9 + 1 < nch_5 && nch_5 >= 16) {
                                asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0, {%1, %2, %3}];" :: "l"((uint64_t)((&K))), "r"((int)(kh * 64)), "r"((int)(exp_row9 + 64)), "r"((int)(head_5)) : "memory");
                                if (x9 + 1 - (x9 + 1) / num_hh * num_hh == 0) {
                                    asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0, {%1, %2, %3}];" :: "l"((uint64_t)((&Q))), "r"((int)(kh * 64)), "r"((int)(start_tok_5 + (x9 + 1) / num_hh * 64)), "r"((int)(head_5)) : "memory");
                                }
                                if (kh == 0 && zv9 != 0) {
                                    asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0, {%1, %2, %3}];" :: "l"((uint64_t)((&V))), "r"((int)(0)), "r"((int)(exp_row9 + 64)), "r"((int)(head_5)) : "memory");
                                }
                            }
                        }
                    }
                    kq_cur9 += 1;
                    if (kq_cur9 == 4) { kq_cur9 = 0; _phase_kq_empty ^= 1; }
                    if (zv9 != 0) {
                        mbarrier_wait_hint(v_empty_addr + (v_cur9) * 8, _phase_v_empty, 10000000);
                        if (elect_sync()) {
                            mbarrier_arrive_expect_tx(v_full_addr + (v_cur9) * 8, 8192);
                            tma_3d_gmem2smem(smem_v_addr + v_cur9 * 8192, (&V), 0, exp_row9, head_5, v_full_addr + (v_cur9) * 8);
                        }
                        v_cur9 += 1;
                        if (v_cur9 == 2) { v_cur9 = 0; _phase_v_empty ^= 1; }
                    }
                    if (zp9 != 0) {
                        long long zt9 = ((long long)zi9 * (long long)tcap + (long long)i9) * 16384ll;
                        mbarrier_wait_hint(tinv_empty_w_addr + (tinv_cur9) * 8, _phase_tinv_empty_w, 10000000);
                        if (elect_sync()) {
                            mbarrier_arrive_expect_tx(tinv_ready_w_addr + (tinv_cur9) * 8, 8192);
                            cp_async_bulk_gmem2smem(smem_tinv_addr + tinv_cur9 * 8192, reinterpret_cast<const void*>(tws + zt9), 8192, tinv_ready_w_addr + (tinv_cur9) * 8);
                        }
                        tinv_cur9 += 1;
                        if (tinv_cur9 == 3) { tinv_cur9 = 0; _phase_tinv_empty_w ^= 1; }
                        mbarrier_wait_hint(a_empty_w_addr + (a_cur9) * 8, _phase_a_empty_w, 10000000);
                        if (elect_sync()) {
                            mbarrier_arrive_expect_tx(a_ready_w_addr + (a_cur9) * 8, 8192);
                            cp_async_bulk_gmem2smem(smem_a_addr + a_cur9 * 8192, reinterpret_cast<const void*>(tws + (zt9 + 8192ll)), 8192, a_ready_w_addr + (a_cur9) * 8);
                        }
                        a_cur9 += 1;
                        if (a_cur9 == 3) { a_cur9 = 0; _phase_a_empty_w ^= 1; }
                    }
                    cb9c = cb9c + 1;
                    if (cb9c == num_hh) {
                        cb9c = 0;
                        blk9c = blk9c + 1;
                    }
                }
            }
            // Finish all asynchronous K/Q releases before retiring their barriers.
            #pragma unroll 1
            for (unsigned int s = 0; s < 4; ++s) {
                mbarrier_wait(kq_empty_addr + s * 8, _phase_kq_empty ^ (s < kq_cur9));
            }
            // The workspace path advances its own T-inverse and A rings.
            #pragma unroll 1
            for (unsigned int s = 0; s < 3; ++s) {
                mbarrier_wait(tinv_empty_w_addr + s * 8, _phase_tinv_empty_w ^ (s < tinv_cur9));
                mbarrier_wait(a_empty_w_addr + s * 8, _phase_a_empty_w ^ (s < a_cur9));
            }
        }
    }
    // ---- Role: issuer ----
    if (warp == 10) {
        { // issuer_main
            unsigned int kq_cur10 = 0;
            unsigned int tinv_cur10 = 0;
            unsigned int a_cur10 = 0;
            unsigned int tinv_cur10w = 0;
            unsigned int a_cur10w = 0;
            unsigned int ad_cur10 = 0;
            unsigned int ar_cur10 = 0;
            asm volatile("barrier.sync 3, 384;" ::: "memory");
            int zk10 = ((((smem_scan[0] == 0) ? (unsigned int)bid : (unsigned int)num_items) < (unsigned int)num_items) ? smem_zx[0] : 0);
            unsigned int _phase_kq_full = 0;
            unsigned int _phase_acc_done = 1;
            unsigned int _phase_img_ready_0 = 0;
            unsigned int _phase_o_empty_0 = 1;
            unsigned int _phase_tinv_ready = 0;
            unsigned int _phase_y_ready_0 = 0;
            unsigned int _phase_du_ready_0 = 0;
            unsigned int _phase_a_ready = 0;
            unsigned int _phase_uimg_ready_0 = 0;
            unsigned int _phase_qs_scaled_0 = 0;
            #pragma unroll 1
            for (unsigned int it10 = ((smem_scan[0] == 0) ? (unsigned int)bid : (unsigned int)num_items); it10 < num_items; it10 += num_bids) {
                int w10 = 0;
                int xh_6 = 0;
                int seq_6 = items[(int)it10 * 4];
                int head_6 = items[(int)it10 * 4 + 1];
                head_6 = head_6 & 65535;
                int cut_6 = items[(int)it10 * 4 + 2];
                int span_6 = items[(int)it10 * 4 + 3];
                int rs_6 = cu_seqlens[seq_6];
                int re_6 = cu_seqlens[seq_6 + 1];
                int start_6 = ((rs_6 < 0) ? 0 : ((rs_6 > total_tokens) ? total_tokens : rs_6));
                int end_6 = ((re_6 < start_6) ? start_6 : ((re_6 > total_tokens) ? total_tokens : re_6));
                int tok0_6 = start_6 + cut_6 * 64;
                int tokend_6 = start_6 + (cut_6 + span_6) * 64;
                tokend_6 = ((end_6 < tokend_6) ? end_6 : tokend_6);
                int start_tok_6 = tok0_6;
                int cstart_6 = 0;
                int abs0_6 = cut_6 * num_hh;
                int nch_6 = span_6 * num_hh;
                int nch_v_6 = ((tokend_6 - tok0_6) * num_hh + 63) / 64;
                nch_v_6 = ((tokend_6 <= tok0_6) ? 0 : nch_v_6);
                nch_6 = ((nch_v_6 < nch_6) ? nch_v_6 : nch_6);
                int wstart_6 = 0;
                int owns_end_6 = ((tokend_6 >= end_6) ? 1 : 0);
                int cb10c = cstart_6 - cstart_6 / num_hh * num_hh;
                if (0 < nch_6) {
                    mbarrier_wait(kq_full_addr + (kq_cur10) * 8, _phase_kq_full);
                    mbarrier_wait(acc_done_addr + (ad_cur10) * 8, _phase_acc_done);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int a_lo = make_warp_uniform((((smem_kq_addr) >> 4) & 0x3FFF) + (kq_cur10) * 2048);
                    int bk_lo = make_warp_uniform((((smem_kq_addr) >> 4) & 0x3FFF) + (kq_cur10) * 2048);
                    uint32_t _elected_0 = elect_sync();
                    asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 135267472;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 1018;\n\t"
                    "add.u32 blo, blo, 1018;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(a_lo), "r"(bk_lo), "r"(tmem_acc), "r"(0), "r"(_elected_0) : "memory");
                    tcgen05_commit_leader(acc_ready_addr + (ar_cur10) * 8, _elected_0);
                    ad_cur10 += 1;
                    if (ad_cur10 == 2) { ad_cur10 = 0; _phase_acc_done ^= 1; }
                    ar_cur10 += 1;
                    if (ar_cur10 == 2) { ar_cur10 = 0; }
                }
                if (1 < nch_6) {
                    mbarrier_wait(kq_full_addr + (((kq_cur10 + 1 < 4) ? kq_cur10 + 1 : (unsigned int)0)) * 8, ((kq_cur10 + 1 < 4) ? _phase_kq_full : _phase_kq_full ^ 1));
                    mbarrier_wait(acc_done_addr + (ad_cur10) * 8, _phase_acc_done);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int a_lo_1 = make_warp_uniform((((smem_kq_addr) >> 4) & 0x3FFF) + (((kq_cur10 + 1 < 4) ? kq_cur10 + 1 : (unsigned int)0)) * 2048);
                    int bk_lo_1 = make_warp_uniform((((smem_kq_addr + 8192) >> 4) & 0x3FFF) + (((kq_cur10 + 1 < 4) ? kq_cur10 + 1 : (unsigned int)0)) * 2048);
                    uint32_t _elected_1 = elect_sync();
                    asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 135267472;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 1018;\n\t"
                    "add.u32 blo, blo, 1018;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(a_lo_1), "r"(bk_lo_1), "r"((tmem_acc + (64))), "r"(0), "r"(_elected_1) : "memory");
                    tcgen05_commit_leader(acc_ready_addr + (ar_cur10) * 8, _elected_1);
                    ad_cur10 += 1;
                    if (ad_cur10 == 2) { ad_cur10 = 0; _phase_acc_done ^= 1; }
                    ar_cur10 += 1;
                    if (ar_cur10 == 2) { ar_cur10 = 0; }
                }
                #pragma unroll 1
                for (int c10 = 0; c10 < nch_6; c10++) {
                    int cb10 = cb10c;
                    int m10 = c10 & 1;
                    int is_head10 = ((c10 == 0 || cb10 == 0) ? 1 : 0);
                    int last10 = ((cb10 == num_hh - 1 || c10 == nch_6 - 1) ? 1 : 0);
                    if (m10 != 0 && c10 + 2 < nch_6) {
                        mbarrier_wait(kq_full_addr + (((kq_cur10 + 2 >= 4) ? kq_cur10 + 2 - 4 : kq_cur10 + 2)) * 8, _phase_kq_full ^ (unsigned int)(kq_cur10 + 2 >= 4));
                        mbarrier_wait(acc_done_addr + (ad_cur10) * 8, _phase_acc_done);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int a_lo_2 = make_warp_uniform((((smem_kq_addr) >> 4) & 0x3FFF) + (((kq_cur10 + 2 >= 4) ? kq_cur10 + 2 - 4 : kq_cur10 + 2)) * 2048);
                        int bk_lo_2 = make_warp_uniform((((smem_kq_addr + 8192) >> 4) & 0x3FFF) + (((kq_cur10 + 2 >= 4) ? kq_cur10 + 2 - 4 : kq_cur10 + 2)) * 2048);
                        uint32_t _elected_2 = elect_sync();
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 135267472;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 1018;\n\t"
                    "add.u32 blo, blo, 1018;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(a_lo_2), "r"(bk_lo_2), "r"((tmem_acc + (64))), "r"(0), "r"(_elected_2) : "memory");
                        tcgen05_commit_leader(acc_ready_addr + (ar_cur10) * 8, _elected_2);
                        ad_cur10 += 1;
                        if (ad_cur10 == 2) { ad_cur10 = 0; _phase_acc_done ^= 1; }
                        ar_cur10 += 1;
                        if (ar_cur10 == 2) { ar_cur10 = 0; }
                    }
                    mbarrier_wait(img_ready_addr, _phase_img_ready_0);
                    _phase_img_ready_0 ^= 1;
                    mbarrier_wait(kq_full_addr + (kq_cur10) * 8, _phase_kq_full);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int k_lo10e = make_warp_uniform((((smem_kq_addr) >> 4) & 0x3FFF) + (kq_cur10) * 2048);
                    int k_lo10o = make_warp_uniform((((smem_kq_addr + 8192) >> 4) & 0x3FFF) + (kq_cur10) * 2048);
                    int kq_s10 = ((m10 != 0) ? kq_cur10 * 4 + 1 : kq_cur10 * 4);
                    int kq_t10 = ((m10 != 0) ? kq_cur10 * 4 : kq_cur10 * 4 + 1);
                    int k_lo10s = make_warp_uniform((((smem_kq_h_addr) >> 4) & 0x3FFF) + (kq_s10) * 512);
                    int q_lo10s = make_warp_uniform((((smem_kq_h_addr) >> 4) & 0x3FFF) + (kq_t10) * 512);
                    uint32_t _elected_3 = elect_sync();
                    asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, ta, id;\n\t"
                    ".reg .b64 db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 dhi, 0x40004040;\n\t"
                    "mov.b32 id, 68158608;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 1018;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_ks), "r"(k_lo10s), "r"(tmem_img), "r"(0), "r"(_elected_3) : "memory");
                    tcgen05_commit_leader(ks_full_addr, _elected_3);
                    if (is_head10 != 0) {
                        mbarrier_wait(o_empty_addr, _phase_o_empty_0);
                        _phase_o_empty_0 ^= 1;
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        uint32_t _elected_4 = elect_sync();
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, ta, id;\n\t"
                    ".reg .b64 db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 dhi, 0x40004040;\n\t"
                    "mov.b32 id, 68158608;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 1018;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_o), "r"(q_lo10s), "r"(tmem_img), "r"(0), "r"(_elected_4) : "memory");
                        tcgen05_commit_leader(qs_full_addr, _elected_4);
                    }
                    mbarrier_wait(tinv_ready_addr + (tinv_cur10) * 8, _phase_tinv_ready);
                    if (zk10 != 0) {
                        long long zt10z = ((long long)it10 * (long long)tcap + (long long)c10) * 16384ll;
                        if (elect_sync()) {
                            {
                                void* _cpbulk_dst_5 = reinterpret_cast<void*>(tws + zt10z);
                                asm volatile(
                                    "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                                    :: "l"(_cpbulk_dst_5), "r"(smem_tinv_addr + tinv_cur10 * 8192), "r"((uint32_t)(8192))
                                    : "memory");
                            }
                            asm volatile("cp.async.bulk.commit_group;");
                        }
                    }
                    mbarrier_wait(y_ready_addr, _phase_y_ready_0);
                    _phase_y_ready_0 ^= 1;
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int t_lo10 = make_warp_uniform((((smem_tinv_addr) >> 4) & 0x3FFF) + (tinv_cur10) * 512);
                    if (elect_sync()) {
                        asm volatile(
                    "{\n\t"
                    ".reg .pred p0, p1;\n\t"
                    ".reg .b32 dhi, blo, ta, id;\n\t"
                    ".reg .b64 db;\n\t"
                    ""
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 dhi, 0x40004040;\n\t"
                    "mov.b32 id, 68158608;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_ks), "r"(t_lo10), "r"(tmem_y), "r"(0) : "memory");
                        tcgen05_commit(u_full_addr);
                        if (zk10 != 0) {
                            asm volatile("cp.async.bulk.wait_group.read 0;");
                        }
                        tcgen05_commit(tinv_empty_addr + (tinv_cur10) * 8);
                    }
                    tinv_cur10 += 1;
                    if (tinv_cur10 == 3) { tinv_cur10 = 0; _phase_tinv_ready ^= 1; }
                    if (m10 == 0 && c10 + 2 < nch_6) {
                        mbarrier_wait(kq_full_addr + (((kq_cur10 + 2 >= 4) ? kq_cur10 + 2 - 4 : kq_cur10 + 2)) * 8, _phase_kq_full ^ (unsigned int)(kq_cur10 + 2 >= 4));
                        mbarrier_wait(acc_done_addr + (ad_cur10) * 8, _phase_acc_done);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int a_lo_3 = make_warp_uniform((((smem_kq_addr) >> 4) & 0x3FFF) + (((kq_cur10 + 2 >= 4) ? kq_cur10 + 2 - 4 : kq_cur10 + 2)) * 2048);
                        int bk_lo_3 = make_warp_uniform((((smem_kq_addr) >> 4) & 0x3FFF) + (((kq_cur10 + 2 >= 4) ? kq_cur10 + 2 - 4 : kq_cur10 + 2)) * 2048);
                        uint32_t _elected_6 = elect_sync();
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 135267472;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 1018;\n\t"
                    "add.u32 blo, blo, 1018;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(a_lo_3), "r"(bk_lo_3), "r"(tmem_acc), "r"(0), "r"(_elected_6) : "memory");
                        tcgen05_commit_leader(acc_ready_addr + (ar_cur10) * 8, _elected_6);
                        ad_cur10 += 1;
                        if (ad_cur10 == 2) { ad_cur10 = 0; _phase_acc_done ^= 1; }
                        ar_cur10 += 1;
                        if (ar_cur10 == 2) { ar_cur10 = 0; }
                    }
                    if (last10 == 0) {
                        mbarrier_wait(du_ready_addr, _phase_du_ready_0);
                        _phase_du_ready_0 ^= 1;
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int kmn_s10a = ((m10 != 0) ? kq_cur10 * 4 + 1 : kq_cur10 * 4);
                        int kmn_lo10a = make_warp_uniform(((((smem_kq_mn_h_addr) >> 4) & 0x3FFF) | 0x4000000) + (kmn_s10a) * 512);
                        uint32_t _elected_7 = elect_sync();
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, ta, id;\n\t"
                    ".reg .b64 db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 dhi, 0x40004040;\n\t"
                    "mov.b32 id, 69272720;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_state), "r"(kmn_lo10a), "r"(tmem_du), "r"(1), "r"(_elected_7) : "memory");
                        tcgen05_commit_leader(state_full_addr, _elected_7);
                        tcgen05_commit_leader(kq_empty_addr + (kq_cur10) * 8, _elected_7);
                        kq_cur10 += 1;
                        if (kq_cur10 == 4) { kq_cur10 = 0; _phase_kq_full ^= 1; }
                    }
                    if (zk10 != 0) {
                        mbarrier_wait(a_ready_addr + (a_cur10) * 8, _phase_a_ready);
                        long long zt10a = ((long long)it10 * (long long)tcap + (long long)c10) * 16384ll;
                        if (elect_sync()) {
                            {
                                void* _cpbulk_dst_8 = reinterpret_cast<void*>(tws + (zt10a + 8192ll));
                                asm volatile(
                                    "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                                    :: "l"(_cpbulk_dst_8), "r"(smem_a_addr + a_cur10 * 8192), "r"((uint32_t)(8192))
                                    : "memory");
                            }
                            asm volatile("cp.async.bulk.commit_group;");
                        }
                    }
                    mbarrier_wait(a_ready_addr + (a_cur10) * 8, _phase_a_ready);
                    mbarrier_wait(uimg_ready_addr, _phase_uimg_ready_0);
                    _phase_uimg_ready_0 ^= 1;
                    if (is_head10 != 0) {
                        mbarrier_wait(qs_scaled_addr, _phase_qs_scaled_0);
                        _phase_qs_scaled_0 ^= 1;
                    }
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int a_lo10o = make_warp_uniform((((smem_a_addr) >> 4) & 0x3FFF) + (a_cur10) * 512);
                    if (elect_sync()) {
                        asm volatile(
                    "{\n\t"
                    ".reg .pred p0, p1;\n\t"
                    ".reg .b32 dhi, blo, ta, id;\n\t"
                    ".reg .b64 db;\n\t"
                    ""
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 dhi, 0x40004040;\n\t"
                    "mov.b32 id, 68158608;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_o), "r"(a_lo10o), "r"(tmem_y), "r"(1) : "memory");
                        if (zk10 != 0) {
                            asm volatile("cp.async.bulk.wait_group.read 0;");
                        }
                        tcgen05_commit(a_empty_addr + (a_cur10) * 8);
                    }
                    a_cur10 += 1;
                    if (a_cur10 == 3) { a_cur10 = 0; _phase_a_ready ^= 1; }
                    if (last10 != 0) {
                        elect_commit(o_full_addr);
                    }
                    if (last10 != 0) {
                        mbarrier_wait(du_ready_addr, _phase_du_ready_0);
                        _phase_du_ready_0 ^= 1;
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int kmn_s10b = ((m10 != 0) ? kq_cur10 * 4 + 1 : kq_cur10 * 4);
                        int kmn_lo10b = make_warp_uniform(((((smem_kq_mn_h_addr) >> 4) & 0x3FFF) | 0x4000000) + (kmn_s10b) * 512);
                        uint32_t _elected_9 = elect_sync();
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, ta, id;\n\t"
                    ".reg .b64 db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 dhi, 0x40004040;\n\t"
                    "mov.b32 id, 69272720;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_state), "r"(kmn_lo10b), "r"(tmem_du), "r"(1), "r"(_elected_9) : "memory");
                        tcgen05_commit_leader(state_full_addr, _elected_9);
                        tcgen05_commit_leader(kq_empty_addr + (kq_cur10) * 8, _elected_9);
                        kq_cur10 += 1;
                        if (kq_cur10 == 4) { kq_cur10 = 0; _phase_kq_full ^= 1; }
                    }
                    cb10c = ((cb10c == num_hh - 1) ? 0 : cb10c + 1);
                }
                if ((nch_6 & 1) != 0) {
                    mbarrier_wait(acc_done_addr + (ad_cur10) * 8, _phase_acc_done);
                    elect_commit(acc_ready_addr + (ar_cur10) * 8);
                    ad_cur10 += 1;
                    if (ad_cur10 == 2) { ad_cur10 = 0; _phase_acc_done ^= 1; }
                    ar_cur10 += 1;
                    if (ar_cur10 == 2) { ar_cur10 = 0; }
                }
                if (nch_6 == 0) {
                    elect_commit(state_full_addr);
                }
            }
            if (zk10 != 0) {
                if (elect_sync()) {
                    asm volatile("cp.async.bulk.wait_group 0;");
                }
                asm volatile("tcgen05.fence::before_thread_sync;");
                asm volatile("barrier.sync 4, 384;" ::: "memory");
                asm volatile("tcgen05.fence::after_thread_sync;");
            }
            unsigned int _phase_zimg_lo_ready_0 = 0;
            unsigned int _phase_zo_empty_0 = 1;
            unsigned int _phase_zimg_hi_ready_0 = 0;
            unsigned int _phase_tinv_ready_w = 0;
            unsigned int _phase_zy_lo_ready_0 = 0;
            unsigned int _phase_zy_hi_ready_0 = 0;
            unsigned int _phase_a_ready_w = 0;
            unsigned int _phase_zuimg_lo_ready_0 = 0;
            unsigned int _phase_zqs_lo_scaled_0 = 0;
            unsigned int _phase_zdu_lo_ready_0 = 0;
            unsigned int _phase_zuimg_hi_ready_0 = 0;
            unsigned int _phase_zqs_hi_scaled_0 = 0;
            unsigned int _phase_zdu_hi_ready_0 = 0;
            if (zk10 != 0) {
                #pragma unroll 1
                for (unsigned int it10_1 = ((smem_scan[0] == 0) ? (unsigned int)bid : (unsigned int)num_items); it10_1 < num_items; it10_1 += num_bids) {
                    int xh_7 = 0;
                    int seq_7 = items[(int)it10_1 * 4];
                    int head_7 = items[(int)it10_1 * 4 + 1];
                    head_7 = head_7 & 65535;
                    int cut_7 = items[(int)it10_1 * 4 + 2];
                    int span_7 = items[(int)it10_1 * 4 + 3];
                    int rs_7 = cu_seqlens[seq_7];
                    int re_7 = cu_seqlens[seq_7 + 1];
                    int start_7 = ((rs_7 < 0) ? 0 : ((rs_7 > total_tokens) ? total_tokens : rs_7));
                    int end_7 = ((re_7 < start_7) ? start_7 : ((re_7 > total_tokens) ? total_tokens : re_7));
                    int tok0_7 = start_7 + cut_7 * 64;
                    int tokend_7 = start_7 + (cut_7 + span_7) * 64;
                    tokend_7 = ((end_7 < tokend_7) ? end_7 : tokend_7);
                    int start_tok_7 = tok0_7;
                    int cstart_7 = 0;
                    int abs0_7 = cut_7 * num_hh;
                    int nch_7 = span_7 * num_hh;
                    int nch_v_7 = ((tokend_7 - tok0_7) * num_hh + 63) / 64;
                    nch_v_7 = ((tokend_7 <= tok0_7) ? 0 : nch_v_7);
                    nch_7 = ((nch_v_7 < nch_7) ? nch_v_7 : nch_7);
                    int wstart_7 = 0;
                    int owns_end_7 = ((tokend_7 >= end_7) ? 1 : 0);
                    int scb10 = cstart_7 - cstart_7 / num_hh * num_hh;
                    #pragma unroll 1
                    for (int c10_1 = 0; c10_1 < nch_7; c10_1++) {
                        int m10_1 = c10_1 & 1;
                        int sh_10 = ((c10_1 == 0 || scb10 == 0) ? 1 : 0);
                        int sl_10 = ((scb10 == num_hh - 1 || c10_1 == nch_7 - 1) ? 1 : 0);
                        int kq_s10_1 = ((m10_1 != 0) ? kq_cur10 * 4 + 1 : kq_cur10 * 4);
                        int kq_t10_1 = ((m10_1 != 0) ? kq_cur10 * 4 : kq_cur10 * 4 + 1);
                        mbarrier_wait(kq_full_addr + (kq_cur10) * 8, _phase_kq_full);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int k_lo10s_1 = make_warp_uniform((((smem_kq_h_addr) >> 4) & 0x3FFF) + (kq_s10_1) * 512);
                        int q_lo10s_1 = make_warp_uniform((((smem_kq_h_addr) >> 4) & 0x3FFF) + (kq_t10_1) * 512);
                        mbarrier_wait(zimg_lo_ready_addr, _phase_zimg_lo_ready_0);
                        _phase_zimg_lo_ready_0 ^= 1;
                        if (sh_10 != 0) {
                            mbarrier_wait(zo_empty_addr, _phase_zo_empty_0);
                            _phase_zo_empty_0 ^= 1;
                        }
                        asm volatile("tcgen05.fence::after_thread_sync;");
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
                    "mov.b32 id, 68158608;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 1018;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"((tmem_ks + (1048576))), "r"(k_lo10s_1), "r"(tmem_img + 1048576), "r"(0) : "memory");
                        if (sh_10 != 0) {
                            uint32_t _elected_10 = elect_sync();
                            asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, ta, id;\n\t"
                    ".reg .b64 db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 dhi, 0x40004040;\n\t"
                    "mov.b32 id, 68158608;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 1018;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"((tmem_o + (1048576))), "r"(q_lo10s_1), "r"(tmem_img + 1048576), "r"(0), "r"(_elected_10) : "memory");
                            tcgen05_commit_leader(zqs_lo_full_addr, _elected_10);
                        }
                        elect_commit(zks_lo_full_addr);
                        mbarrier_wait(zimg_hi_ready_addr, _phase_zimg_hi_ready_0);
                        _phase_zimg_hi_ready_0 ^= 1;
                        asm volatile("tcgen05.fence::after_thread_sync;");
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
                    "mov.b32 id, 68158608;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 1018;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"((tmem_zks_hi + (1048576))), "r"(k_lo10s_1), "r"(tmem_zimg_hi + 1048576), "r"(0) : "memory");
                        if (sh_10 != 0) {
                            uint32_t _elected_11 = elect_sync();
                            asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, ta, id;\n\t"
                    ".reg .b64 db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 dhi, 0x40004040;\n\t"
                    "mov.b32 id, 68158608;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 1018;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"((tmem_zc_hi + (1048576))), "r"(q_lo10s_1), "r"(tmem_zimg_hi + 1048576), "r"(0), "r"(_elected_11) : "memory");
                            tcgen05_commit_leader(zqs_hi_full_addr, _elected_11);
                        }
                        elect_commit(zks_hi_full_addr);
                        mbarrier_wait(tinv_ready_w_addr + (tinv_cur10w) * 8, _phase_tinv_ready_w);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int t_lo10_1 = make_warp_uniform((((smem_tinv_addr) >> 4) & 0x3FFF) + (tinv_cur10w) * 512);
                        mbarrier_wait(zy_lo_ready_addr, _phase_zy_lo_ready_0);
                        _phase_zy_lo_ready_0 ^= 1;
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        uint32_t _elected_12 = elect_sync();
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, ta, id;\n\t"
                    ".reg .b64 db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 dhi, 0x40004040;\n\t"
                    "mov.b32 id, 68158608;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"((tmem_ks + (1048576))), "r"(t_lo10_1), "r"(tmem_img + 1048576), "r"(0), "r"(_elected_12) : "memory");
                        tcgen05_commit_leader(zu_lo_full_addr, _elected_12);
                        mbarrier_wait(zy_hi_ready_addr, _phase_zy_hi_ready_0);
                        _phase_zy_hi_ready_0 ^= 1;
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        uint32_t _elected_13 = elect_sync();
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, ta, id;\n\t"
                    ".reg .b64 db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 dhi, 0x40004040;\n\t"
                    "mov.b32 id, 68158608;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"((tmem_zks_hi + (1048576))), "r"(t_lo10_1), "r"(tmem_zimg_hi + 1048576), "r"(0), "r"(_elected_13) : "memory");
                        tcgen05_commit_leader(zu_hi_full_addr, _elected_13);
                        tcgen05_commit_leader(tinv_empty_w_addr + (tinv_cur10w) * 8, _elected_13);
                        tinv_cur10w += 1;
                        if (tinv_cur10w == 3) { tinv_cur10w = 0; _phase_tinv_ready_w ^= 1; }
                        mbarrier_wait(a_ready_w_addr + (a_cur10w) * 8, _phase_a_ready_w);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int a_lo10 = make_warp_uniform((((smem_a_addr) >> 4) & 0x3FFF) + (a_cur10w) * 512);
                        int kmn_lo10s = make_warp_uniform(((((smem_kq_mn_h_addr) >> 4) & 0x3FFF) | 0x4000000) + (kq_s10_1) * 512);
                        mbarrier_wait(zuimg_lo_ready_addr, _phase_zuimg_lo_ready_0);
                        _phase_zuimg_lo_ready_0 ^= 1;
                        if (sh_10 != 0) {
                            mbarrier_wait(zqs_lo_scaled_addr, _phase_zqs_lo_scaled_0);
                            _phase_zqs_lo_scaled_0 ^= 1;
                        }
                        asm volatile("tcgen05.fence::after_thread_sync;");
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
                    "mov.b32 id, 68158608;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"((tmem_o + (1048576))), "r"(a_lo10), "r"(tmem_img + 1048576), "r"(1) : "memory");
                        mbarrier_wait(zdu_lo_ready_addr, _phase_zdu_lo_ready_0);
                        _phase_zdu_lo_ready_0 ^= 1;
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        uint32_t _elected_14 = elect_sync();
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, ta, id;\n\t"
                    ".reg .b64 db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 dhi, 0x40004040;\n\t"
                    "mov.b32 id, 69272720;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"((tmem_state + (1048576))), "r"(kmn_lo10s), "r"(tmem_ks + 1048576), "r"(1), "r"(_elected_14) : "memory");
                        tcgen05_commit_leader(zstate_lo_full_addr, _elected_14);
                        mbarrier_wait(zuimg_hi_ready_addr, _phase_zuimg_hi_ready_0);
                        _phase_zuimg_hi_ready_0 ^= 1;
                        if (sh_10 != 0) {
                            mbarrier_wait(zqs_hi_scaled_addr, _phase_zqs_hi_scaled_0);
                            _phase_zqs_hi_scaled_0 ^= 1;
                        }
                        asm volatile("tcgen05.fence::after_thread_sync;");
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
                    "mov.b32 id, 68158608;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"((tmem_zc_hi + (1048576))), "r"(a_lo10), "r"(tmem_zimg_hi + 1048576), "r"(1) : "memory");
                        mbarrier_wait(zdu_hi_ready_addr, _phase_zdu_hi_ready_0);
                        _phase_zdu_hi_ready_0 ^= 1;
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        uint32_t _elected_15 = elect_sync();
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, ta, id;\n\t"
                    ".reg .b64 db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 dhi, 0x40004040;\n\t"
                    "mov.b32 id, 69272720;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f16 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_zs_hi), "r"(kmn_lo10s), "r"(tmem_zdu_hi), "r"(1), "r"(_elected_15) : "memory");
                        tcgen05_commit_leader(zstate_hi_full_addr, _elected_15);
                        tcgen05_commit_leader(a_empty_w_addr + (a_cur10w) * 8, _elected_15);
                        tcgen05_commit_leader(kq_empty_addr + (kq_cur10) * 8, _elected_15);
                        a_cur10w += 1;
                        if (a_cur10w == 3) { a_cur10w = 0; _phase_a_ready_w ^= 1; }
                        kq_cur10 += 1;
                        if (kq_cur10 == 4) { kq_cur10 = 0; _phase_kq_full ^= 1; }
                        if (sl_10 != 0) {
                            elect_commit(zo_full_addr);
                        }
                        scb10 = ((scb10 == num_hh - 1) ? 0 : scb10 + 1);
                    }
                    if (nch_7 == 0) {
                        uint32_t _elected_16 = elect_sync();
                        tcgen05_commit_leader(zstate_lo_full_addr, _elected_16);
                        tcgen05_commit_leader(zstate_hi_full_addr, _elected_16);
                    }
                }
            }
        }
    }
    // ---- Role: store_w ----
    if (warp == 11) {
        { // store_w_main
            int lane11 = lane;
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&Omap))) : "memory");
            int gq_at = num_items * 4;
            int gq_bad = 0;
            if (lane11 == 0) {
                if (items[gq_at] != num_seqs) {
                    gq_bad = 1;
                }
            }
            #pragma unroll 1
            for (int gq_i = lane11; gq_i < num_seqs + 1; gq_i += 32) {
                if (cu_seqlens[gq_i] != items[gq_at + 1 + gq_i]) {
                    gq_bad = 1;
                }
            }
            int _warp_vote_0 = __any_sync(0xFFFFFFFF, gq_bad != 0);
            if (_warp_vote_0 != 0) {
                if (lane11 == 0) {
                    smem_scan[0] = 1;
                }
            }
            asm volatile("barrier.sync 3, 384;" ::: "memory");
            int zk11 = ((((smem_scan[0] == 0) ? (unsigned int)bid : (unsigned int)num_items) < (unsigned int)num_items) ? smem_zx[0] : 0);
            unsigned int zku11 = (unsigned int)zk11;
            unsigned int zn11 = ((zk11 != 0) ? ((unsigned int)num_items - 1 - ((smem_scan[0] == 0) ? (unsigned int)bid : (unsigned int)num_items)) / (unsigned int)num_bids + 1 : 0);
            unsigned int zlo11 = ((zk11 != 0) ? 0 : ((smem_scan[0] == 0) ? (unsigned int)bid : (unsigned int)num_items));
            unsigned int zhi11 = ((zk11 != 0) ? zn11 * 2 : (unsigned int)num_items);
            unsigned int zst11 = ((zk11 != 0) ? 1 : (unsigned int)num_bids);
            unsigned int _phase_o_stage_ready_0 = 0;
            unsigned int _phase_zc_stage_ready_0 = 0;
            #pragma unroll 1
            for (unsigned int it11 = zlo11; it11 < zhi11; it11 += zst11) {
                unsigned int zp11 = ((zku11 != 0 && it11 >= zn11) ? 1u : 0u);
                if (zku11 != 0 && it11 == zn11) {
                    asm volatile("barrier.sync 4, 384;" ::: "memory");
                }
                unsigned int iti11 = ((zku11 != 0) ? ((smem_scan[0] == 0) ? (unsigned int)bid : (unsigned int)num_items) + (it11 - zp11 * zn11) * (unsigned int)num_bids : it11);
                int w11 = 0;
                int xh_8 = 0;
                int seq_8 = items[(int)iti11 * 4];
                int head_8 = items[(int)iti11 * 4 + 1];
                head_8 = head_8 & 65535;
                int cut_8 = items[(int)iti11 * 4 + 2];
                int span_8 = items[(int)iti11 * 4 + 3];
                int rs_8 = cu_seqlens[seq_8];
                int re_8 = cu_seqlens[seq_8 + 1];
                int start_8 = ((rs_8 < 0) ? 0 : ((rs_8 > total_tokens) ? total_tokens : rs_8));
                int end_8 = ((re_8 < start_8) ? start_8 : ((re_8 > total_tokens) ? total_tokens : re_8));
                int tok0_8 = start_8 + cut_8 * 64;
                int tokend_8 = start_8 + (cut_8 + span_8) * 64;
                tokend_8 = ((end_8 < tokend_8) ? end_8 : tokend_8);
                int start_tok_8 = tok0_8;
                int cstart_8 = 0;
                int abs0_8 = cut_8 * num_hh;
                int nch_8 = span_8 * num_hh;
                int nch_v_8 = ((tokend_8 - tok0_8) * num_hh + 63) / 64;
                nch_v_8 = ((tokend_8 <= tok0_8) ? 0 : nch_v_8);
                nch_8 = ((nch_v_8 < nch_8) ? nch_v_8 : nch_8);
                int wstart_8 = 0;
                int owns_end_8 = ((tokend_8 >= end_8) ? 1 : 0);
                if (elect_sync()) {
                    {
                const uint64_t* __tm_src = reinterpret_cast<const uint64_t*>((&Omap));
                uint64_t* __tm_dst = reinterpret_cast<uint64_t*>((uint64_t)(tmap_ws + (long long)bid * 128ll));
                #pragma unroll
                for (int __tm_i = 0; __tm_i < 16; ++__tm_i) {
                    __tm_dst[__tm_i] = __tm_src[__tm_i];
                }
            }
                    asm volatile("tensormap.replace.tile.global_dim.global.b1024.b32 [%0], 1, %1;" :: "l"((uint64_t)(tmap_ws + (long long)bid * 128ll)), "r"((uint32_t)((unsigned int)tokend_8)) : "memory");
                    asm volatile("fence.proxy.tensormap::generic.release.gpu;" ::: "memory");
                }
                __syncwarp();
                #pragma unroll 1
                for (int i11 = 0; i11 < nch_8; i11++) {
                    int x11 = cstart_8 + i11;
                    int blk11 = x11 / num_hh;
                    int cb11 = x11 - blk11 * num_hh;
                    int last_in_blk11 = ((cb11 == num_hh - 1 || i11 == nch_8 - 1) ? 1 : 0);
                    int write11 = ((blk11 * num_hh >= wstart_8) ? 1 : 0);
                    if (last_in_blk11 != 0 && write11 != 0) {
                        int tok0_blk11 = start_tok_8 + blk11 * 64;
                        int vt11 = tokend_8 - tok0_blk11;
                        vt11 = ((vt11 > 64) ? 64 : ((vt11 < 0) ? 0 : vt11));
                        if (zp11 == 0) {
                            mbarrier_wait(o_stage_ready_addr, _phase_o_stage_ready_0);
                            _phase_o_stage_ready_0 ^= 1;
                            if (elect_sync()) {
                                asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" :: "l"((uint64_t)(tmap_ws + (long long)bid * 128ll)) : "memory");
                                tma_store_3d(tmap_ws + (long long)bid * 128ll, 0, tok0_blk11, head_8, smem_o_addr);
                                asm volatile("cp.async.bulk.commit_group;");
                                asm volatile("cp.async.bulk.wait_group.read 0;");
                            }
                            __syncwarp();
                            mbarrier_arrive(o_stage_empty_addr);
                        }
                        if (zk11 != 0) {
                            if (zp11 != 0) {
                                mbarrier_wait(zc_stage_ready_addr, _phase_zc_stage_ready_0);
                                _phase_zc_stage_ready_0 ^= 1;
                                long long zc11 = ((long long)iti11 * (long long)tcap + (long long)blk11) * 16384ll;
                                if (elect_sync()) {
                                    {
                                        void* _cpbulk_dst_1 = reinterpret_cast<void*>(cws + zc11);
                                        asm volatile(
                                            "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                                            :: "l"(_cpbulk_dst_1), "r"(smem_c_addr), "r"((uint32_t)(16384))
                                            : "memory");
                                    }
                                    asm volatile("cp.async.bulk.commit_group;");
                                    asm volatile("cp.async.bulk.wait_group.read 0;");
                                }
                                __syncwarp();
                                mbarrier_arrive(zc_stage_empty_addr);
                            }
                        }
                    }
                }
                if (zk11 != 0) {
                    if (zp11 != 0) {
                        __syncwarp();
                        if (elect_sync()) {
                            asm volatile("cp.async.bulk.wait_group 0;");
                            asm volatile("fence.proxy.async.global;" ::: "memory");
                            __threadfence();
                            asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (num_items * tcap * 4096 + num_items * 24576 + (int)iti11))), "r"(static_cast<unsigned int>(1)) : "memory");
                        }
                        __syncwarp();
                    }
                }
            }
            if (bid == 0 && lane11 == 0) {
                if (smem_scan[0] != 0) {
                    *(reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(O)) + (0)) = 2143322048;
                    if ((flags & 2) != 0) {
                        *(reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(output_state)) + (0)) = 2143289344;
                    }
                }
            }
            asm volatile("barrier.sync 6, 288;" ::: "memory");
            if (smem_scan[0] == 0 && smem_zx[1] != 0) {
                int ze_tw = num_items * tcap * 4096 + num_items * 24576;
                int ze_nf = num_items + smem_zx[1] * smem_zx[2] + 1;
                unsigned int ze_old = 0;
                if (lane == 0) {
                    __threadfence();
                    unsigned int _atomic_fetch_add_2 = atomicAdd(&reinterpret_cast<unsigned int*>(cws)[ze_tw + ze_nf - 1], 1);
                    ze_old = _atomic_fetch_add_2;
                }
                unsigned int ze_last = __shfl_sync(0xFFFFFFFF, ze_old, 0);
                if (ze_last == (unsigned int)num_bids - 1) {
                    __threadfence();
                    #pragma unroll 1
                    for (int ze_i = lane; ze_i < ze_nf; ze_i += 32) {
                        asm volatile("st.relaxed.gpu.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(cws)) + (ze_tw + ze_i))), "r"(static_cast<unsigned int>(0)) : "memory");
                    }
                }
            }
        }
    }

    // Cleanup
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads(); // barrier before TMEM dealloc

    if (warp == 10) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(512));
    }
}

} // extern "C"
