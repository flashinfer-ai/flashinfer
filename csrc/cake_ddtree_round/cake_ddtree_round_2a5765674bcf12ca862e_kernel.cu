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


__device__ __forceinline__ void tcgen05_mma_mxf4nvf4_bs(
    int taddr, uint64_t a_desc, uint64_t b_desc, uint32_t i_desc,
    int sfa_taddr, int sfb_taddr, int enable_input_d) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %6, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X"
        " [%0], %1, %2, %3, [%4], [%5], p;\n\t"
        "}\n"
        :: "r"(taddr), "l"(a_desc), "l"(b_desc),
           "r"(i_desc), "r"(sfa_taddr), "r"(sfb_taddr),
           "r"(enable_input_d));
}


__device__ __forceinline__ uint64_t desc_encode(uint64_t x) {
    return (x & 0x3FFFFULL) >> 4ULL;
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


__device__ __forceinline__ float max_noftz(float a, float b) {
    float c;
    asm("max.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
    return c;
}




__device__ __forceinline__ uint64_t make_sf_cp_desc_lo_sbo128(int lo) {
    const int SBO = 128;
    return (uint64_t)(uint32_t)lo
         | (desc_encode(SBO) << 32ULL)
         | (1ULL << 46ULL);
}


__device__ __forceinline__ void tcgen05_cp_32x128b_warpx4(
    int taddr, uint64_t s_desc) {
    asm volatile(
        "tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
        :: "r"(taddr), "l"(s_desc));
}





__device__ __forceinline__ void tcgen05_commit(int mbar_addr) {
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one"
        ".shared::cluster.b64 [%0];"
        :: "r"(mbar_addr) : "memory");
}


__device__ __forceinline__ void tmem_ld_x8(float* dst, int tmem_addr) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32"
        " {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3]),
          "=f"(dst[4]), "=f"(dst[5]), "=f"(dst[6]), "=f"(dst[7])
        : "r"(tmem_addr));
}



__device__ __forceinline__ float mul_f32_rn_noftz(float a, float b) {
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

extern "C" {

__global__ __launch_bounds__(256, LAUNCH_MIN_BLOCKS) void
kernel_cake_ddtree_round_2a5765674bcf12ca862e(const __grid_constant__ CUtensorMap akp_W, const __grid_constant__ CUtensorMap akp_SW, const __grid_constant__ CUtensorMap q_W, const __grid_constant__ CUtensorMap q_SW, const __grid_constant__ CUtensorMap k_W, const __grid_constant__ CUtensorMap k_SW, const __grid_constant__ CUtensorMap v_W, const __grid_constant__ CUtensorMap v_SW, const __grid_constant__ CUtensorMap o_W, const __grid_constant__ CUtensorMap o_SW, const __grid_constant__ CUtensorMap mkp_W, const __grid_constant__ CUtensorMap mkp_SW, const __grid_constant__ CUtensorMap gate_W, const __grid_constant__ CUtensorMap gate_SW, const __grid_constant__ CUtensorMap up_W, const __grid_constant__ CUtensorMap up_SW, const __grid_constant__ CUtensorMap down_W, const __grid_constant__ CUtensorMap down_SW, const __grid_constant__ CUtensorMap fc_W, const __grid_constant__ CUtensorMap sel_W, const __grid_constant__ CUtensorMap lm_W, const __grid_constant__ CUtensorMap lm_SW, unsigned int* __restrict__ embedding, unsigned int* __restrict__ hidden_norm, unsigned int* __restrict__ norm_in, unsigned int* __restrict__ norm_post, unsigned int* __restrict__ final_norm, unsigned int* __restrict__ q_norm, unsigned int* __restrict__ k_norm, unsigned int* __restrict__ attn_base, unsigned int* __restrict__ mlp_base, float* __restrict__ layer_gx, float* __restrict__ layer_gw, float* __restrict__ rope_draft, __half* tap_hidden, int* accepted_count, int* base_len, int* anchor_token, unsigned int* draft_kv, uint8_t* xa, uint8_t* sxa, uint8_t* xq, uint8_t* sxq, uint8_t* xdl, uint8_t* sxdl, uint8_t* xo, uint8_t* sxo, uint8_t* xdn, uint8_t* sxdn, uint8_t* xh, uint8_t* sxh, __half* hn, __half* a, int* support_ids, float* unary_values, __half* z16, float* fc_out, __half* delta, float* h, __half* a2, __half* c, __half* q, __half* kb, __half* vb, __half* kd, __half* vd, __half* o, __half* ao, __half* y_gate, __half* y_up, const __grid_constant__ CUtensorMap TAP, const __grid_constant__ CUtensorMap XA, const __grid_constant__ CUtensorMap SXA, const __grid_constant__ CUtensorMap XQ0, const __grid_constant__ CUtensorMap XQ1, const __grid_constant__ CUtensorMap XQ2, const __grid_constant__ CUtensorMap SXQ0, const __grid_constant__ CUtensorMap SXQ1, const __grid_constant__ CUtensorMap SXQ2, const __grid_constant__ CUtensorMap XDK, const __grid_constant__ CUtensorMap XDV, const __grid_constant__ CUtensorMap SXDK, const __grid_constant__ CUtensorMap SXDV, const __grid_constant__ CUtensorMap XO, const __grid_constant__ CUtensorMap SXO, const __grid_constant__ CUtensorMap XDN, const __grid_constant__ CUtensorMap SXDN, const __grid_constant__ CUtensorMap XH, const __grid_constant__ CUtensorMap SXH, const __grid_constant__ CUtensorMap HN16, __half* ff, float* partials, unsigned int* counters, float* o_part, float* ml_part, unsigned long long* tk_partials, unsigned int* tk_ticket, unsigned int* bar, unsigned int* dbg_w, uint8_t* dbg_sf, __half* dbg_h, float* dbg_f, int C, int vocab, int mask_token, float logit_mult, float logit_softcap)
{
    // Grid-dependency payloads: written while the kernel runs, read with coherent loads only.
    asm volatile("" : "+l"(draft_kv));
    __builtin_assume(__isGlobal(draft_kv));
    asm volatile("" : "+l"(xa));
    __builtin_assume(__isGlobal(xa));
    asm volatile("" : "+l"(sxa));
    __builtin_assume(__isGlobal(sxa));
    asm volatile("" : "+l"(xq));
    __builtin_assume(__isGlobal(xq));
    asm volatile("" : "+l"(sxq));
    __builtin_assume(__isGlobal(sxq));
    asm volatile("" : "+l"(xdl));
    __builtin_assume(__isGlobal(xdl));
    asm volatile("" : "+l"(sxdl));
    __builtin_assume(__isGlobal(sxdl));
    asm volatile("" : "+l"(xo));
    __builtin_assume(__isGlobal(xo));
    asm volatile("" : "+l"(sxo));
    __builtin_assume(__isGlobal(sxo));
    asm volatile("" : "+l"(xdn));
    __builtin_assume(__isGlobal(xdn));
    asm volatile("" : "+l"(sxdn));
    __builtin_assume(__isGlobal(sxdn));
    asm volatile("" : "+l"(xh));
    __builtin_assume(__isGlobal(xh));
    asm volatile("" : "+l"(sxh));
    __builtin_assume(__isGlobal(sxh));
    asm volatile("" : "+l"(hn));
    __builtin_assume(__isGlobal(hn));
    asm volatile("" : "+l"(a));
    __builtin_assume(__isGlobal(a));
    asm volatile("" : "+l"(fc_out));
    __builtin_assume(__isGlobal(fc_out));
    asm volatile("" : "+l"(delta));
    __builtin_assume(__isGlobal(delta));
    asm volatile("" : "+l"(h));
    __builtin_assume(__isGlobal(h));
    asm volatile("" : "+l"(a2));
    __builtin_assume(__isGlobal(a2));
    asm volatile("" : "+l"(c));
    __builtin_assume(__isGlobal(c));
    asm volatile("" : "+l"(q));
    __builtin_assume(__isGlobal(q));
    asm volatile("" : "+l"(kb));
    __builtin_assume(__isGlobal(kb));
    asm volatile("" : "+l"(vb));
    __builtin_assume(__isGlobal(vb));
    asm volatile("" : "+l"(kd));
    __builtin_assume(__isGlobal(kd));
    asm volatile("" : "+l"(vd));
    __builtin_assume(__isGlobal(vd));
    asm volatile("" : "+l"(o));
    __builtin_assume(__isGlobal(o));
    asm volatile("" : "+l"(ao));
    __builtin_assume(__isGlobal(ao));
    asm volatile("" : "+l"(y_gate));
    __builtin_assume(__isGlobal(y_gate));
    asm volatile("" : "+l"(y_up));
    __builtin_assume(__isGlobal(y_up));
    asm volatile("" : "+l"(ff));
    __builtin_assume(__isGlobal(ff));
    asm volatile("" : "+l"(partials));
    __builtin_assume(__isGlobal(partials));
    asm volatile("" : "+l"(o_part));
    __builtin_assume(__isGlobal(o_part));
    asm volatile("" : "+l"(ml_part));
    __builtin_assume(__isGlobal(ml_part));
    asm volatile("" : "+l"(tk_partials));
    __builtin_assume(__isGlobal(tk_partials));

    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int mbar_base = smem + 198848;
    #define w_full_addr (mbar_base + 0)
    #define w_empty_addr (mbar_base + 48)
    #define acc_full_addr (mbar_base + 96)
    #define acc_empty_addr (mbar_base + 112)
    #define f_full_addr (mbar_base + 128)
    #define f_empty_addr (mbar_base + 168)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    uint8_t* W_stage = reinterpret_cast<uint8_t*>(smem_raw + 0);
    const int W_addr = smem + 0;
    uint8_t* X_stage = reinterpret_cast<uint8_t*>(smem_raw + 98304);
    const int X_addr = smem + 98304;
    uint8_t* SW_stage = reinterpret_cast<uint8_t*>(smem_raw + 147456);
    const int SW_addr = smem + 147456;
    uint8_t* SX_stage = reinterpret_cast<uint8_t*>(smem_raw + 159744);
    const int SX_addr = smem + 159744;
    uint8_t* SFA_stage = reinterpret_cast<uint8_t*>(smem_raw + 165888);
    const int SFA_addr = smem + 165888;
    uint8_t* SFB_stage = reinterpret_cast<uint8_t*>(smem_raw + 178176);
    const int SFB_addr = smem + 178176;
    int* w_last = reinterpret_cast<int*>(smem_raw + 190464);
    const int w_last_addr = smem + 190464;
    unsigned long long* tk_stg = reinterpret_cast<unsigned long long*>(smem_raw + 190592);
    const int tk_stg_addr = smem + 190592;
    __half* FW_stage = reinterpret_cast<__half*>(smem_raw + 0);
    const int FW_addr = smem + 0;
    __half* FX_stage = reinterpret_cast<__half*>(smem_raw + 81920);
    const int FX_addr = smem + 81920;
    int* f_last = reinterpret_cast<int*>(smem_raw + 92160);
    const int f_last_addr = smem + 92160;
    uint8_t* da_q_tile = reinterpret_cast<uint8_t*>(smem_raw + 0);
    const int da_q_tile_addr = smem + 0;
    uint8_t* da_ring = reinterpret_cast<uint8_t*>(smem_raw + 8192);
    const int da_ring_addr = smem + 8192;
    int* da_last = reinterpret_cast<int*>(smem_raw + 40960);
    const int da_last_addr = smem + 40960;
    float* norm_partials = reinterpret_cast<float*>(smem_raw + 198784);
    const int norm_partials_addr = smem + 198784;

    // Mbarrier init (26 barriers at smem_raw[198848..199056))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // --- pipeline 'w_ring' ---
            // w_full: 6 barriers, init_count=1
            mbarrier_init(smem + 198848, 1);
            mbarrier_init(smem + 198856, 1);
            mbarrier_init(smem + 198864, 1);
            mbarrier_init(smem + 198872, 1);
            mbarrier_init(smem + 198880, 1);
            mbarrier_init(smem + 198888, 1);
            // w_empty: 6 barriers, init_count=2
            mbarrier_init(smem + 198896, 2);
            mbarrier_init(smem + 198904, 2);
            mbarrier_init(smem + 198912, 2);
            mbarrier_init(smem + 198920, 2);
            mbarrier_init(smem + 198928, 2);
            mbarrier_init(smem + 198936, 2);
            // --- pipeline 'acc_pipe' ---
            // acc_full: 2 barriers, init_count=1
            mbarrier_init(smem + 198944, 1);
            mbarrier_init(smem + 198952, 1);
            // acc_empty: 2 barriers, init_count=128
            mbarrier_init(smem + 198960, 128);
            mbarrier_init(smem + 198968, 128);
            // --- pipeline 'f_ring' ---
            // f_full: 5 barriers, init_count=1
            mbarrier_init(smem + 198976, 1);
            mbarrier_init(smem + 198984, 1);
            mbarrier_init(smem + 198992, 1);
            mbarrier_init(smem + 199000, 1);
            mbarrier_init(smem + 199008, 1);
            // f_empty: 5 barriers, init_count=4
            mbarrier_init(smem + 199016, 4);
            mbarrier_init(smem + 199024, 4);
            mbarrier_init(smem + 199032, 4);
            mbarrier_init(smem + 199040, 4);
            mbarrier_init(smem + 199048, 4);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncthreads();

    // TMEM alloc (512 columns, 320 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 199056);
    if (warp == 0) {
        int _tmem_hold = smem + 199056;
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(512) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const unsigned int taddr = tmem_addr_storage[0];
    const unsigned int tmem_acc = taddr;
    const unsigned int tmem_sfa = taddr + 128;
    const unsigned int tmem_sfb = taddr + 224;

    // === Task calls (declaration order) ===
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (warp == 4) {
        if (elect_sync()) {
            asm volatile("fence.proxy.async.global;" ::: "memory");
        }
    }
    int G = num_bids;
    unsigned int w_load = 0;
    unsigned int w_mma = 0;
    unsigned int acc_mma = 0;
    unsigned int acc_epi = 0;
    unsigned int f_load = 0;
    unsigned int f_mma = 0;
    int delta_rows = accepted_count[0];
    if (delta_rows > 16) {
        delta_rows = 16;
    }
    unsigned int* a_w = reinterpret_cast<unsigned int*>(a);
    unsigned int* a2_w = reinterpret_cast<unsigned int*>(a2);
    unsigned int* c_w = reinterpret_cast<unsigned int*>(c);
    unsigned int* delta_w = reinterpret_cast<unsigned int*>(delta);
    unsigned int* xa_w = reinterpret_cast<unsigned int*>(xa);
    unsigned int* xq_w = reinterpret_cast<unsigned int*>(xq);
    unsigned int* xdl_w = reinterpret_cast<unsigned int*>(xdl);
    unsigned int _phase_f_empty = 1;
    if (warp == 4) {
        #pragma unroll 1
        for (int item = bid; item < 160; item += G) {
            int load_tile = item / 4;
            int k_first = item % 4 * 100;
            if (elect_sync()) {
                #pragma unroll 1
                for (int kt = 0; kt < 100; kt++) {
                    mbarrier_wait_hint(f_empty_addr + (f_load) * 8, _phase_f_empty, 10000000);
                    mbarrier_arrive_expect_tx(f_full_addr + (f_load) * 8, 18432);
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3}], [%4], %5;"
                        :: "r"(FW_addr + f_load * 16384), "l"((&fc_W)), "r"((k_first + kt) * 64), "r"(load_tile * 128),
                           "r"(f_full_addr + (f_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3}], [%4], %5;"
                        :: "r"(FX_addr + f_load * 2048), "l"((&TAP)), "r"((k_first + kt) * 64), "r"(0),
                           "r"(f_full_addr + (f_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    f_load += 1;
                    if (f_load == 5) { f_load = 0; _phase_f_empty ^= 1; }
                }
            }
        }
    }
    unsigned int _phase_f_full = 0;
    if (warp < 4) {
        alignas(8) float fp_accum[16];
        alignas(8) unsigned int fp_a_frag[8];
        alignas(8) unsigned int fp_b_frag[4];
        alignas(8) float fp_part[4];
        #pragma unroll 1
        for (int item_1 = bid; item_1 < 160; item_1 += G) {
            int tile = item_1 / 4;
            int live = 5120 - (tile * 128 + warp * 32);
            #pragma unroll
            for (int r = 0; r < 16; r++) {
                fp_accum[r] = 0.0f;
            }
            #pragma unroll 1
            for (int kt_1 = 0; kt_1 < 100; kt_1++) {
                mbarrier_wait_hint(f_full_addr + (f_mma) * 8, _phase_f_full, 10000000);
                #pragma unroll
                for (int ks = 0; ks < 4; ks++) {
                    if (live > 0) {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(fp_a_frag[0]), "=r"(fp_a_frag[1]), "=r"(fp_a_frag[2]), "=r"(fp_a_frag[3])
                            : "r"(FW_addr + f_mma * 16384 + (unsigned int)((warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks * 32 + (lane >> 4) * 16 ^ (warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                    }
                    if (live > 16) {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(fp_a_frag[4]), "=r"(fp_a_frag[5]), "=r"(fp_a_frag[6]), "=r"(fp_a_frag[7])
                            : "r"(FW_addr + f_mma * 16384 + (unsigned int)((warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks * 32 + (lane >> 4) * 16 ^ (warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                    }
                    if (delta_rows > 0) {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(fp_b_frag[0]), "=r"(fp_b_frag[1]), "=r"(fp_b_frag[2]), "=r"(fp_b_frag[3])
                            : "r"(FX_addr + f_mma * 2048 + (unsigned int)(((lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks * 32 + (lane >> 3 & 1) * 16 ^ ((lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        if (live > 0) {
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(fp_accum[0]), "+f"(fp_accum[1]), "+f"(fp_accum[2]), "+f"(fp_accum[3])
                                : "r"(fp_a_frag[0]), "r"(fp_a_frag[1]), "r"(fp_a_frag[2]), "r"(fp_a_frag[3]), "r"(fp_b_frag[0]), "r"(fp_b_frag[1]));
                        }
                        if (live > 16) {
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(fp_accum[8]), "+f"(fp_accum[(8) + 1]), "+f"(fp_accum[(8) + 2]), "+f"(fp_accum[(8) + 3])
                                : "r"(fp_a_frag[4]), "r"(fp_a_frag[(4) + 1]), "r"(fp_a_frag[(4) + 2]), "r"(fp_a_frag[(4) + 3]), "r"(fp_b_frag[0]), "r"(fp_b_frag[1]));
                        }
                        if (live > 0) {
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(fp_accum[4]), "+f"(fp_accum[(4) + 1]), "+f"(fp_accum[(4) + 2]), "+f"(fp_accum[(4) + 3])
                                : "r"(fp_a_frag[0]), "r"(fp_a_frag[1]), "r"(fp_a_frag[2]), "r"(fp_a_frag[3]), "r"(fp_b_frag[2]), "r"(fp_b_frag[(2) + 1]));
                        }
                        if (live > 16) {
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(fp_accum[12]), "+f"(fp_accum[(12) + 1]), "+f"(fp_accum[(12) + 2]), "+f"(fp_accum[(12) + 3])
                                : "r"(fp_a_frag[4]), "r"(fp_a_frag[(4) + 1]), "r"(fp_a_frag[(4) + 2]), "r"(fp_a_frag[(4) + 3]), "r"(fp_b_frag[2]), "r"(fp_b_frag[(2) + 1]));
                        }
                    }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (elect_sync()) {
                    mbarrier_arrive(f_empty_addr + (f_mma) * 8);
                }
                f_mma += 1;
                if (f_mma == 5) { f_mma = 0; _phase_f_full ^= 1; }
            }
            int finished = 1;
            if (live > 0) {
                if (delta_rows > 0) {
                    {
                        float4 _v4 = make_float4(fp_accum[0 + 0], fp_accum[0 + 1], fp_accum[0 + 2], fp_accum[0 + 3]);
                        *reinterpret_cast<float4*>(partials + (item_1 * 4 + warp) * 4 * 128 + lane * 4) = _v4;
                    }
                }
            }
            if (live > 0) {
                if (delta_rows > 8) {
                    {
                        float4 _v4 = make_float4(fp_accum[4 + 0], fp_accum[4 + 1], fp_accum[4 + 2], fp_accum[4 + 3]);
                        *reinterpret_cast<float4*>(partials + ((item_1 * 4 + warp) * 4 + 1) * 128 + lane * 4) = _v4;
                    }
                }
            }
            if (live > 16) {
                if (delta_rows > 0) {
                    {
                        float4 _v4 = make_float4(fp_accum[8 + 0], fp_accum[8 + 1], fp_accum[8 + 2], fp_accum[8 + 3]);
                        *reinterpret_cast<float4*>(partials + ((item_1 * 4 + warp) * 4 + 2) * 128 + lane * 4) = _v4;
                    }
                }
            }
            if (live > 16) {
                if (delta_rows > 8) {
                    {
                        float4 _v4 = make_float4(fp_accum[12 + 0], fp_accum[12 + 1], fp_accum[12 + 2], fp_accum[12 + 3]);
                        *reinterpret_cast<float4*>(partials + ((item_1 * 4 + warp) * 4 + 3) * 128 + lane * 4) = _v4;
                    }
                }
            }
            __threadfence();
            asm volatile("barrier.sync 1, 128;" ::: "memory");
            if (tid == 0) {
                uint32_t arrival;
                asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
                    : "=r"(arrival) : "l"(&counters[tile]), "r"(static_cast<uint32_t>(3)) : "memory");
                f_last[0] = ((arrival == 3) ? 1 : 0);
            }
            asm volatile("barrier.sync 1, 128;" ::: "memory");
            finished = f_last[0];
            if (finished != 0) {
                __threadfence();
                if (live > 0) {
                    if (delta_rows > 0) {
                        {
                            unsigned _v4_0_0;
                            unsigned _v4_0_1;
                            unsigned _v4_0_2;
                            unsigned _v4_0_3;
                            asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                : "=r"(_v4_0_0), "=r"(_v4_0_1), "=r"(_v4_0_2), "=r"(_v4_0_3) : "l"((const void*)(partials + ((tile * 4 * 4 + warp) * 4 * 128 + lane * 4))) : "memory");
                            fp_part[0 + 0] = __uint_as_float(_v4_0_0);
                            fp_part[0 + 1] = __uint_as_float(_v4_0_1);
                            fp_part[0 + 2] = __uint_as_float(_v4_0_2);
                            fp_part[0 + 3] = __uint_as_float(_v4_0_3);
                        }
                        #pragma unroll
                        for (int j_0 = 0; j_0 < 4; j_0++) {
                            fp_accum[j_0] = fp_part[j_0];
                        }
                        #pragma unroll
                        for (int s_0 = 1; s_0 < 4; s_0++) {
                            {
                                unsigned _v4_1_0;
                                unsigned _v4_1_1;
                                unsigned _v4_1_2;
                                unsigned _v4_1_3;
                                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                    : "=r"(_v4_1_0), "=r"(_v4_1_1), "=r"(_v4_1_2), "=r"(_v4_1_3) : "l"((const void*)(partials + (((tile * 4 + s_0) * 4 + warp) * 4 * 128 + lane * 4))) : "memory");
                                fp_part[0 + 0] = __uint_as_float(_v4_1_0);
                                fp_part[0 + 1] = __uint_as_float(_v4_1_1);
                                fp_part[0 + 2] = __uint_as_float(_v4_1_2);
                                fp_part[0 + 3] = __uint_as_float(_v4_1_3);
                            }
                            #pragma unroll
                            for (int j_1 = 0; j_1 < 4; j_1++) {
                                fp_accum[j_1] = fp_accum[j_1] + fp_part[j_1];
                            }
                        }
                    }
                }
                if (live > 0) {
                    if (delta_rows > 8) {
                        {
                            unsigned _v4_2_0;
                            unsigned _v4_2_1;
                            unsigned _v4_2_2;
                            unsigned _v4_2_3;
                            asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                : "=r"(_v4_2_0), "=r"(_v4_2_1), "=r"(_v4_2_2), "=r"(_v4_2_3) : "l"((const void*)(partials + (((tile * 4 * 4 + warp) * 4 + 1) * 128 + lane * 4))) : "memory");
                            fp_part[0 + 0] = __uint_as_float(_v4_2_0);
                            fp_part[0 + 1] = __uint_as_float(_v4_2_1);
                            fp_part[0 + 2] = __uint_as_float(_v4_2_2);
                            fp_part[0 + 3] = __uint_as_float(_v4_2_3);
                        }
                        #pragma unroll
                        for (int j_2 = 0; j_2 < 4; j_2++) {
                            fp_accum[4 + j_2] = fp_part[j_2];
                        }
                        #pragma unroll
                        for (int s_1 = 1; s_1 < 4; s_1++) {
                            {
                                unsigned _v4_3_0;
                                unsigned _v4_3_1;
                                unsigned _v4_3_2;
                                unsigned _v4_3_3;
                                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                    : "=r"(_v4_3_0), "=r"(_v4_3_1), "=r"(_v4_3_2), "=r"(_v4_3_3) : "l"((const void*)(partials + ((((tile * 4 + s_1) * 4 + warp) * 4 + 1) * 128 + lane * 4))) : "memory");
                                fp_part[0 + 0] = __uint_as_float(_v4_3_0);
                                fp_part[0 + 1] = __uint_as_float(_v4_3_1);
                                fp_part[0 + 2] = __uint_as_float(_v4_3_2);
                                fp_part[0 + 3] = __uint_as_float(_v4_3_3);
                            }
                            #pragma unroll
                            for (int j_3 = 0; j_3 < 4; j_3++) {
                                fp_accum[4 + j_3] = fp_accum[4 + j_3] + fp_part[j_3];
                            }
                        }
                    }
                }
                if (live > 16) {
                    if (delta_rows > 0) {
                        {
                            unsigned _v4_4_0;
                            unsigned _v4_4_1;
                            unsigned _v4_4_2;
                            unsigned _v4_4_3;
                            asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                : "=r"(_v4_4_0), "=r"(_v4_4_1), "=r"(_v4_4_2), "=r"(_v4_4_3) : "l"((const void*)(partials + (((tile * 4 * 4 + warp) * 4 + 2) * 128 + lane * 4))) : "memory");
                            fp_part[0 + 0] = __uint_as_float(_v4_4_0);
                            fp_part[0 + 1] = __uint_as_float(_v4_4_1);
                            fp_part[0 + 2] = __uint_as_float(_v4_4_2);
                            fp_part[0 + 3] = __uint_as_float(_v4_4_3);
                        }
                        #pragma unroll
                        for (int j_4 = 0; j_4 < 4; j_4++) {
                            fp_accum[8 + j_4] = fp_part[j_4];
                        }
                        #pragma unroll
                        for (int s_2 = 1; s_2 < 4; s_2++) {
                            {
                                unsigned _v4_5_0;
                                unsigned _v4_5_1;
                                unsigned _v4_5_2;
                                unsigned _v4_5_3;
                                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                    : "=r"(_v4_5_0), "=r"(_v4_5_1), "=r"(_v4_5_2), "=r"(_v4_5_3) : "l"((const void*)(partials + ((((tile * 4 + s_2) * 4 + warp) * 4 + 2) * 128 + lane * 4))) : "memory");
                                fp_part[0 + 0] = __uint_as_float(_v4_5_0);
                                fp_part[0 + 1] = __uint_as_float(_v4_5_1);
                                fp_part[0 + 2] = __uint_as_float(_v4_5_2);
                                fp_part[0 + 3] = __uint_as_float(_v4_5_3);
                            }
                            #pragma unroll
                            for (int j_5 = 0; j_5 < 4; j_5++) {
                                fp_accum[8 + j_5] = fp_accum[8 + j_5] + fp_part[j_5];
                            }
                        }
                    }
                }
                if (live > 16) {
                    if (delta_rows > 8) {
                        {
                            unsigned _v4_6_0;
                            unsigned _v4_6_1;
                            unsigned _v4_6_2;
                            unsigned _v4_6_3;
                            asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                : "=r"(_v4_6_0), "=r"(_v4_6_1), "=r"(_v4_6_2), "=r"(_v4_6_3) : "l"((const void*)(partials + (((tile * 4 * 4 + warp) * 4 + 3) * 128 + lane * 4))) : "memory");
                            fp_part[0 + 0] = __uint_as_float(_v4_6_0);
                            fp_part[0 + 1] = __uint_as_float(_v4_6_1);
                            fp_part[0 + 2] = __uint_as_float(_v4_6_2);
                            fp_part[0 + 3] = __uint_as_float(_v4_6_3);
                        }
                        #pragma unroll
                        for (int j_6 = 0; j_6 < 4; j_6++) {
                            fp_accum[12 + j_6] = fp_part[j_6];
                        }
                        #pragma unroll
                        for (int s_3 = 1; s_3 < 4; s_3++) {
                            {
                                unsigned _v4_7_0;
                                unsigned _v4_7_1;
                                unsigned _v4_7_2;
                                unsigned _v4_7_3;
                                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                    : "=r"(_v4_7_0), "=r"(_v4_7_1), "=r"(_v4_7_2), "=r"(_v4_7_3) : "l"((const void*)(partials + ((((tile * 4 + s_3) * 4 + warp) * 4 + 3) * 128 + lane * 4))) : "memory");
                                fp_part[0 + 0] = __uint_as_float(_v4_7_0);
                                fp_part[0 + 1] = __uint_as_float(_v4_7_1);
                                fp_part[0 + 2] = __uint_as_float(_v4_7_2);
                                fp_part[0 + 3] = __uint_as_float(_v4_7_3);
                            }
                            #pragma unroll
                            for (int j_7 = 0; j_7 < 4; j_7++) {
                                fp_accum[12 + j_7] = fp_accum[12 + j_7] + fp_part[j_7];
                            }
                        }
                    }
                }
            }
            if (finished != 0) {
                if (live > 0) {
                    #pragma unroll
                    for (int n8_0 = 0; n8_0 < 2; n8_0++) {
                        if (delta_rows > n8_0 * 8) {
                            if (delta_rows > n8_0 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<float*>(fc_out) + ((n8_0 * 8 + (lane & 3) * 2) * 5120 + (tile * 128 + warp * 32 + (lane >> 2)))) = fp_accum[n8_0 * 4];
                            }
                            if (delta_rows > n8_0 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<float*>(fc_out) + ((n8_0 * 8 + (lane & 3) * 2 + 1) * 5120 + (tile * 128 + warp * 32 + (lane >> 2)))) = fp_accum[n8_0 * 4 + 1];
                            }
                            if (delta_rows > n8_0 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<float*>(fc_out) + ((n8_0 * 8 + (lane & 3) * 2) * 5120 + (tile * 128 + warp * 32 + (lane >> 2) + 8))) = fp_accum[n8_0 * 4 + 2];
                            }
                            if (delta_rows > n8_0 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<float*>(fc_out) + ((n8_0 * 8 + (lane & 3) * 2 + 1) * 5120 + (tile * 128 + warp * 32 + (lane >> 2) + 8))) = fp_accum[n8_0 * 4 + 3];
                            }
                        }
                    }
                }
                if (live > 16) {
                    #pragma unroll
                    for (int n8_1 = 0; n8_1 < 2; n8_1++) {
                        if (delta_rows > n8_1 * 8) {
                            if (delta_rows > n8_1 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<float*>(fc_out) + ((n8_1 * 8 + (lane & 3) * 2) * 5120 + (tile * 128 + warp * 32 + 16 + (lane >> 2)))) = fp_accum[(2 + n8_1) * 4];
                            }
                            if (delta_rows > n8_1 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<float*>(fc_out) + ((n8_1 * 8 + (lane & 3) * 2 + 1) * 5120 + (tile * 128 + warp * 32 + 16 + (lane >> 2)))) = fp_accum[(2 + n8_1) * 4 + 1];
                            }
                            if (delta_rows > n8_1 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<float*>(fc_out) + ((n8_1 * 8 + (lane & 3) * 2) * 5120 + (tile * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = fp_accum[(2 + n8_1) * 4 + 2];
                            }
                            if (delta_rows > n8_1 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<float*>(fc_out) + ((n8_1 * 8 + (lane & 3) * 2 + 1) * 5120 + (tile * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = fp_accum[(2 + n8_1) * 4 + 3];
                            }
                        }
                    }
                }
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    if (warp == 4) {
        if (elect_sync()) {
            asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(bar) + (85))), "r"(static_cast<unsigned int>(1)) : "memory");
            unsigned int _arrived_first;
            asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_first) : "l"(bar + 85) : "memory");
            unsigned int _arrived = _arrived_first;
            while (static_cast<unsigned int>(_arrived - static_cast<unsigned int>((unsigned int)num_bids)) >= static_cast<unsigned int>(2147483648u)) {
                asm volatile("nanosleep.u32 %0;" :: "r"(16));
                unsigned int _arrived_next;
                asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_next) : "l"(bar + 85) : "memory");
                _arrived = _arrived_next;
            }
            asm volatile("fence.acquire.gpu;" ::: "memory");
        }
    }
    __syncthreads();
    alignas(8) float hw[16];
    alignas(8) float hw_hi[16];
    alignas(8) unsigned int ww[8];
    #pragma unroll
    for (int h_0 = 0; h_0 < 2; h_0++) {
        {
            uint4 _uv4_8 = *reinterpret_cast<const uint4*>(hidden_norm + (tid * 8 + h_0 * 4) + 0);
            ww[h_0 * 4 + 0] = _uv4_8.x;
            ww[h_0 * 4 + 1] = _uv4_8.y;
            ww[h_0 * 4 + 2] = _uv4_8.z;
            ww[h_0 * 4 + 3] = _uv4_8.w;
        }
    }
    #pragma unroll
    for (int _pair = 0; _pair < 8; _pair++) {
        asm volatile(
            "{\n\t"
            ".reg .b16 h_lo, h_hi;\n\t"
            ".reg .b32 f_lo, f_hi;\n\t"
            "mov.b32 {h_lo, h_hi}, %1;\n\t"
            "cvt.f32.f16 f_lo, h_lo;\n\t"
            "cvt.f32.f16 f_hi, h_hi;\n\t"
            "mov.b64 %0, {f_lo, f_hi};\n\t"
            "}\n"
            : "=l"(*reinterpret_cast<unsigned long long*>(&hw[_pair * 2]))
            : "r"(ww[_pair]));
    }
    if (tid < 64) {
        #pragma unroll
        for (int h_1 = 0; h_1 < 2; h_1++) {
            {
                uint4 _uv4_9 = *reinterpret_cast<const uint4*>(hidden_norm + ((tid + 256) * 8 + h_1 * 4) + 0);
                ww[h_1 * 4 + 0] = _uv4_9.x;
                ww[h_1 * 4 + 1] = _uv4_9.y;
                ww[h_1 * 4 + 2] = _uv4_9.z;
                ww[h_1 * 4 + 3] = _uv4_9.w;
            }
        }
        #pragma unroll
        for (int _pair = 0; _pair < 8; _pair++) {
            asm volatile(
                "{\n\t"
                ".reg .b16 h_lo, h_hi;\n\t"
                ".reg .b32 f_lo, f_hi;\n\t"
                "mov.b32 {h_lo, h_hi}, %1;\n\t"
                "cvt.f32.f16 f_lo, h_lo;\n\t"
                "cvt.f32.f16 f_hi, h_hi;\n\t"
                "mov.b64 %0, {f_lo, f_hi};\n\t"
                "}\n"
                : "=l"(*reinterpret_cast<unsigned long long*>(&hw_hi[_pair * 2]))
                : "r"(ww[_pair]));
        }
    }
    #pragma unroll 1
    for (int row = bid; row < 16; row += G) {
        int at = row * 2560 + tid * 8;
        int at_f = row * 5120 + tid * 16;
        alignas(8) float xv[16];
        alignas(8) float xv_hi[16];
        #pragma unroll
        for (int h_2 = 0; h_2 < 4; h_2++) {
            {
                float4 _v4 = *reinterpret_cast<const float4*>(fc_out + (at_f + h_2 * 4) + 0);
                xv[h_2 * 4 + 0] = _v4.x;
                xv[h_2 * 4 + 1] = _v4.y;
                xv[h_2 * 4 + 2] = _v4.z;
                xv[h_2 * 4 + 3] = _v4.w;
            }
        }
        if (tid < 64) {
            #pragma unroll
            for (int h_3 = 0; h_3 < 4; h_3++) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(fc_out + (at_f + 4096 + h_3 * 4) + 0);
                    xv_hi[h_3 * 4 + 0] = _v4.x;
                    xv_hi[h_3 * 4 + 1] = _v4.y;
                    xv_hi[h_3 * 4 + 2] = _v4.z;
                    xv_hi[h_3 * 4 + 3] = _v4.w;
                }
            }
        }
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            total = __fmaf_rn(xv[i], xv[i], total);
        }
        if (tid < 64) {
            #pragma unroll
            for (int i_1 = 0; i_1 < 16; i_1++) {
                total = __fmaf_rn(xv_hi[i_1], xv_hi[i_1], total);
            }
        }
        #pragma unroll
        for (int step = 0; step < 5; step++) {
            float _shfl_xor_sync_12 = __shfl_xor_sync(0xFFFFFFFF, total, 16 >> step);
            total += _shfl_xor_sync_12;
        }
        if (lane == 0) {
            norm_partials[warp] = total;
        }
        __syncthreads();
        float row_sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++) {
            row_sum += norm_partials[w];
        }
        float _fdiv_13 = __fdiv_rn(row_sum, 5120.0f);
        float rms;
        asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(rms) : "f"(_fdiv_13 + 1e-06f));
        alignas(8) float nv[16];
        #pragma unroll
        for (int i_2 = 0; i_2 < 16; i_2++) {
            float _fdiv_14 = __fdiv_rn(xv[i_2], rms);
            nv[i_2] = _fdiv_14;
        }
        alignas(8) unsigned int nw[8];
        #pragma unroll
        for (int _lp = 0; _lp < 8; _lp++) {
            __half2 _h2 = __float22half2_rn(make_float2(nv[_lp*2 + 0], nv[_lp*2+1 + 0]));
            nw[_lp] = *(uint32_t*)&_h2;
        }
        alignas(8) float n16[16];
        #pragma unroll
        for (int _pair = 0; _pair < 8; _pair++) {
            asm volatile(
                "{\n\t"
                ".reg .b16 h_lo, h_hi;\n\t"
                ".reg .b32 f_lo, f_hi;\n\t"
                "mov.b32 {h_lo, h_hi}, %1;\n\t"
                "cvt.f32.f16 f_lo, h_lo;\n\t"
                "cvt.f32.f16 f_hi, h_hi;\n\t"
                "mov.b64 %0, {f_lo, f_hi};\n\t"
                "}\n"
                : "=l"(*reinterpret_cast<unsigned long long*>(&n16[_pair * 2]))
                : "r"(nw[_pair]));
        }
        alignas(8) float yv[16];
        #pragma unroll
        for (int i_3 = 0; i_3 < 16; i_3++) {
            yv[i_3] = mul_f32_rn_noftz(n16[i_3], hw[i_3]);
        }
        alignas(8) unsigned int yw[8];
        #pragma unroll
        for (int _lp = 0; _lp < 8; _lp++) {
            __half2 _h2 = __float22half2_rn(make_float2(yv[_lp*2 + 0], yv[_lp*2+1 + 0]));
            yw[_lp] = *(uint32_t*)&_h2;
        }
        #pragma unroll
        for (int h_4 = 0; h_4 < 2; h_4++) {
            {
                auto _gst_15 = delta_w + (at + h_4 * 4);
                __builtin_assume(__isGlobal(_gst_15));
                reinterpret_cast<int4*>(_gst_15)[0] = reinterpret_cast<int4*>(yw + (h_4 * 4))[0];
            }
        }
        if (tid < 64) {
            alignas(8) float nv_0[16];
            #pragma unroll
            for (int i_4 = 0; i_4 < 16; i_4++) {
                float _fdiv_16 = __fdiv_rn(xv_hi[i_4], rms);
                nv_0[i_4] = _fdiv_16;
            }
            alignas(8) unsigned int nw_0[8];
            #pragma unroll
            for (int _lp = 0; _lp < 8; _lp++) {
                __half2 _h2 = __float22half2_rn(make_float2(nv_0[_lp*2 + 0], nv_0[_lp*2+1 + 0]));
                nw_0[_lp] = *(uint32_t*)&_h2;
            }
            alignas(8) float n16_0[16];
            #pragma unroll
            for (int _pair = 0; _pair < 8; _pair++) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 h_lo, h_hi;\n\t"
                    ".reg .b32 f_lo, f_hi;\n\t"
                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                    "}\n"
                    : "=l"(*reinterpret_cast<unsigned long long*>(&n16_0[_pair * 2]))
                    : "r"(nw_0[_pair]));
            }
            alignas(8) float yv_0[16];
            #pragma unroll
            for (int i_5 = 0; i_5 < 16; i_5++) {
                yv_0[i_5] = mul_f32_rn_noftz(n16_0[i_5], hw_hi[i_5]);
            }
            alignas(8) unsigned int yw_0[8];
            #pragma unroll
            for (int _lp = 0; _lp < 8; _lp++) {
                __half2 _h2 = __float22half2_rn(make_float2(yv_0[_lp*2 + 0], yv_0[_lp*2+1 + 0]));
                yw_0[_lp] = *(uint32_t*)&_h2;
            }
            #pragma unroll
            for (int h_5 = 0; h_5 < 2; h_5++) {
                {
                    auto _gst_17 = delta_w + (at + 2048 + h_5 * 4);
                    __builtin_assume(__isGlobal(_gst_17));
                    reinterpret_cast<int4*>(_gst_17)[0] = reinterpret_cast<int4*>(yw_0 + (h_5 * 4))[0];
                }
            }
        }
        __syncthreads();
    }
    alignas(8) float ew[16];
    alignas(8) float ew_hi[16];
    alignas(8) unsigned int ww_0[8];
    #pragma unroll
    for (int h_6 = 0; h_6 < 2; h_6++) {
        {
            uint4 _uv4_18 = *reinterpret_cast<const uint4*>(norm_in + (tid * 8 + h_6 * 4) + 0);
            ww_0[h_6 * 4 + 0] = _uv4_18.x;
            ww_0[h_6 * 4 + 1] = _uv4_18.y;
            ww_0[h_6 * 4 + 2] = _uv4_18.z;
            ww_0[h_6 * 4 + 3] = _uv4_18.w;
        }
    }
    #pragma unroll
    for (int _pair = 0; _pair < 8; _pair++) {
        asm volatile(
            "{\n\t"
            ".reg .b16 h_lo, h_hi;\n\t"
            ".reg .b32 f_lo, f_hi;\n\t"
            "mov.b32 {h_lo, h_hi}, %1;\n\t"
            "cvt.f32.f16 f_lo, h_lo;\n\t"
            "cvt.f32.f16 f_hi, h_hi;\n\t"
            "mov.b64 %0, {f_lo, f_hi};\n\t"
            "}\n"
            : "=l"(*reinterpret_cast<unsigned long long*>(&ew[_pair * 2]))
            : "r"(ww_0[_pair]));
    }
    if (tid < 64) {
        #pragma unroll
        for (int h_7 = 0; h_7 < 2; h_7++) {
            {
                uint4 _uv4_19 = *reinterpret_cast<const uint4*>(norm_in + ((tid + 256) * 8 + h_7 * 4) + 0);
                ww_0[h_7 * 4 + 0] = _uv4_19.x;
                ww_0[h_7 * 4 + 1] = _uv4_19.y;
                ww_0[h_7 * 4 + 2] = _uv4_19.z;
                ww_0[h_7 * 4 + 3] = _uv4_19.w;
            }
        }
        #pragma unroll
        for (int _pair = 0; _pair < 8; _pair++) {
            asm volatile(
                "{\n\t"
                ".reg .b16 h_lo, h_hi;\n\t"
                ".reg .b32 f_lo, f_hi;\n\t"
                "mov.b32 {h_lo, h_hi}, %1;\n\t"
                "cvt.f32.f16 f_lo, h_lo;\n\t"
                "cvt.f32.f16 f_hi, h_hi;\n\t"
                "mov.b64 %0, {f_lo, f_hi};\n\t"
                "}\n"
                : "=l"(*reinterpret_cast<unsigned long long*>(&ew_hi[_pair * 2]))
                : "r"(ww_0[_pair]));
        }
    }
    #pragma unroll 1
    for (int row_1 = G - 1 - bid; row_1 < 8; row_1 += G) {
        int token = mask_token;
        if (row_1 == 0) {
            token = anchor_token[0];
        }
        int at_1 = row_1 * 2560 + tid * 8;
        int at_f_1 = row_1 * 5120 + tid * 16;
        alignas(8) float xv_1[16];
        alignas(8) float xv_hi_1[16];
        int src = token * 2560 + tid * 8;
        alignas(8) unsigned int ew_0[8];
        #pragma unroll
        for (int h_8 = 0; h_8 < 2; h_8++) {
            {
                uint4 _uv4_20 = *reinterpret_cast<const uint4*>(embedding + (src + h_8 * 4) + 0);
                ew_0[h_8 * 4 + 0] = _uv4_20.x;
                ew_0[h_8 * 4 + 1] = _uv4_20.y;
                ew_0[h_8 * 4 + 2] = _uv4_20.z;
                ew_0[h_8 * 4 + 3] = _uv4_20.w;
            }
        }
        #pragma unroll
        for (int _pair = 0; _pair < 8; _pair++) {
            asm volatile(
                "{\n\t"
                ".reg .b16 h_lo, h_hi;\n\t"
                ".reg .b32 f_lo, f_hi;\n\t"
                "mov.b32 {h_lo, h_hi}, %1;\n\t"
                "cvt.f32.f16 f_lo, h_lo;\n\t"
                "cvt.f32.f16 f_hi, h_hi;\n\t"
                "mov.b64 %0, {f_lo, f_hi};\n\t"
                "}\n"
                : "=l"(*reinterpret_cast<unsigned long long*>(&xv_1[_pair * 2]))
                : "r"(ew_0[_pair]));
        }
        #pragma unroll
        for (int h_9 = 0; h_9 < 4; h_9++) {
            {
                float4 _v4 = make_float4(xv_1[h_9 * 4 + 0], xv_1[h_9 * 4 + 1], xv_1[h_9 * 4 + 2], xv_1[h_9 * 4 + 3]);
                *reinterpret_cast<float4*>((h + (at_f_1 + h_9 * 4)) + 0) = _v4;
            }
        }
        if (tid < 64) {
            alignas(8) unsigned int ew_1[8];
            #pragma unroll
            for (int h_10 = 0; h_10 < 2; h_10++) {
                {
                    uint4 _uv4_21 = *reinterpret_cast<const uint4*>(embedding + (src + 2048 + h_10 * 4) + 0);
                    ew_1[h_10 * 4 + 0] = _uv4_21.x;
                    ew_1[h_10 * 4 + 1] = _uv4_21.y;
                    ew_1[h_10 * 4 + 2] = _uv4_21.z;
                    ew_1[h_10 * 4 + 3] = _uv4_21.w;
                }
            }
            #pragma unroll
            for (int _pair = 0; _pair < 8; _pair++) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 h_lo, h_hi;\n\t"
                    ".reg .b32 f_lo, f_hi;\n\t"
                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                    "}\n"
                    : "=l"(*reinterpret_cast<unsigned long long*>(&xv_hi_1[_pair * 2]))
                    : "r"(ew_1[_pair]));
            }
            #pragma unroll
            for (int h_11 = 0; h_11 < 4; h_11++) {
                {
                    float4 _v4 = make_float4(xv_hi_1[h_11 * 4 + 0], xv_hi_1[h_11 * 4 + 1], xv_hi_1[h_11 * 4 + 2], xv_hi_1[h_11 * 4 + 3]);
                    *reinterpret_cast<float4*>((h + (at_f_1 + 4096 + h_11 * 4)) + 0) = _v4;
                }
            }
        }
        float total_1 = 0.0f;
        #pragma unroll
        for (int i_6 = 0; i_6 < 16; i_6++) {
            total_1 = __fmaf_rn(xv_1[i_6], xv_1[i_6], total_1);
        }
        if (tid < 64) {
            #pragma unroll
            for (int i_7 = 0; i_7 < 16; i_7++) {
                total_1 = __fmaf_rn(xv_hi_1[i_7], xv_hi_1[i_7], total_1);
            }
        }
        #pragma unroll
        for (int step_1 = 0; step_1 < 5; step_1++) {
            float _shfl_xor_sync_22 = __shfl_xor_sync(0xFFFFFFFF, total_1, 16 >> step_1);
            total_1 += _shfl_xor_sync_22;
        }
        if (lane == 0) {
            norm_partials[warp] = total_1;
        }
        __syncthreads();
        float row_sum_1 = 0.0f;
        #pragma unroll
        for (int w_1 = 0; w_1 < 8; w_1++) {
            row_sum_1 += norm_partials[w_1];
        }
        float _fdiv_23 = __fdiv_rn(row_sum_1, 5120.0f);
        float rms_1;
        asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(rms_1) : "f"(_fdiv_23 + 1e-06f));
        alignas(8) float nv_1[16];
        #pragma unroll
        for (int i_8 = 0; i_8 < 16; i_8++) {
            float _fdiv_24 = __fdiv_rn(xv_1[i_8], rms_1);
            nv_1[i_8] = _fdiv_24;
        }
        alignas(8) unsigned int nw_1[8];
        #pragma unroll
        for (int _lp = 0; _lp < 8; _lp++) {
            __half2 _h2 = __float22half2_rn(make_float2(nv_1[_lp*2 + 0], nv_1[_lp*2+1 + 0]));
            nw_1[_lp] = *(uint32_t*)&_h2;
        }
        alignas(8) float n16_1[16];
        #pragma unroll
        for (int _pair = 0; _pair < 8; _pair++) {
            asm volatile(
                "{\n\t"
                ".reg .b16 h_lo, h_hi;\n\t"
                ".reg .b32 f_lo, f_hi;\n\t"
                "mov.b32 {h_lo, h_hi}, %1;\n\t"
                "cvt.f32.f16 f_lo, h_lo;\n\t"
                "cvt.f32.f16 f_hi, h_hi;\n\t"
                "mov.b64 %0, {f_lo, f_hi};\n\t"
                "}\n"
                : "=l"(*reinterpret_cast<unsigned long long*>(&n16_1[_pair * 2]))
                : "r"(nw_1[_pair]));
        }
        alignas(8) float yv_1[16];
        #pragma unroll
        for (int i_9 = 0; i_9 < 16; i_9++) {
            yv_1[i_9] = mul_f32_rn_noftz(n16_1[i_9], ew[i_9]);
        }
        alignas(8) unsigned int yw_1[8];
        #pragma unroll
        for (int _lp = 0; _lp < 8; _lp++) {
            __half2 _h2 = __float22half2_rn(make_float2(yv_1[_lp*2 + 0], yv_1[_lp*2+1 + 0]));
            yw_1[_lp] = *(uint32_t*)&_h2;
        }
        #pragma unroll
        for (int h_12 = 0; h_12 < 2; h_12++) {
            {
                auto _gst_25 = a_w + (at_1 + h_12 * 4);
                __builtin_assume(__isGlobal(_gst_25));
                reinterpret_cast<int4*>(_gst_25)[0] = reinterpret_cast<int4*>(yw_1 + (h_12 * 4))[0];
            }
        }
        alignas(8) float qv[16];
        #pragma unroll
        for (int _pair = 0; _pair < 8; _pair++) {
            asm volatile(
                "{\n\t"
                ".reg .b16 h_lo, h_hi;\n\t"
                ".reg .b32 f_lo, f_hi;\n\t"
                "mov.b32 {h_lo, h_hi}, %1;\n\t"
                "cvt.f32.f16 f_lo, h_lo;\n\t"
                "cvt.f32.f16 f_hi, h_hi;\n\t"
                "mov.b64 %0, {f_lo, f_hi};\n\t"
                "}\n"
                : "=l"(*reinterpret_cast<unsigned long long*>(&qv[_pair * 2]))
                : "r"(yw_1[_pair]));
        }
        float g = (layer_gx + 0)[0];
        float q_amax = 0.0f;
        #pragma unroll
        for (int i_10 = 0; i_10 < 16; i_10++) {
            float _abs_26;
            asm("abs.f32 %0, %1;" : "=f"(_abs_26) : "f"(qv[i_10]));
            q_amax = max_noftz(q_amax, _abs_26);
        }
        float q_v = __fdiv_rn(q_amax, mul_f32_rn_noftz(g, 6.0f));
        uint16_t q_sf_pair;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair) : "f"(0.0f), "f"(q_v));
        unsigned int q_sf_byte = (unsigned int)q_sf_pair & 255;
        uint16_t _e4m3x2_decode_28 = (uint16_t)(q_sf_byte & 0xFFu);
        uint32_t _f16x2_decode_28;
        float _fp8_e4m3_decode_27;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_28) : "h"(_e4m3x2_decode_28));
        uint16_t _f16_decode_28 = (uint16_t)_f16x2_decode_28;
        asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_27) : "h"(_f16_decode_28));
        float q_scale;
        asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale) : "f"(_fp8_e4m3_decode_27), "f"(g));
        float _fdiv_29 = __fdiv_rn(1.0f, q_scale);
        float q_rcp = ((q_sf_byte != 0) ? _fdiv_29 : 0.0f);
        #pragma unroll
        for (int i_11 = 0; i_11 < 16; i_11++) {
            qv[i_11] = mul_f32_rn_noftz(qv[i_11], q_rcp);
        }
        alignas(8) unsigned int q_codes[2];
        asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes[0]) : "f"(qv[0]), "f"(qv[1]), "f"(qv[2]), "f"(qv[3]), "f"(qv[4]), "f"(qv[5]), "f"(qv[6]), "f"(qv[7]));
        asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes[1]) : "f"(qv[8]), "f"(qv[9]), "f"(qv[10]), "f"(qv[11]), "f"(qv[12]), "f"(qv[13]), "f"(qv[14]), "f"(qv[15]));
        {
            auto _gst_30 = xa_w + (row_1 * 320 + tid) * 2;
            __builtin_assume(__isGlobal(_gst_30));
            reinterpret_cast<int2*>(_gst_30)[0] = reinterpret_cast<int2*>(q_codes)[0];
        }
        *(reinterpret_cast<unsigned char*>(sxa + (row_1 * 320 + tid)) + (0)) = (unsigned char)(q_sf_byte);
        if (tid < 64) {
            alignas(8) float nv_1_1[16];
            #pragma unroll
            for (int i_12 = 0; i_12 < 16; i_12++) {
                float _fdiv_31 = __fdiv_rn(xv_hi_1[i_12], rms_1);
                nv_1_1[i_12] = _fdiv_31;
            }
            alignas(8) unsigned int nw_1_1[8];
            #pragma unroll
            for (int _lp = 0; _lp < 8; _lp++) {
                __half2 _h2 = __float22half2_rn(make_float2(nv_1_1[_lp*2 + 0], nv_1_1[_lp*2+1 + 0]));
                nw_1_1[_lp] = *(uint32_t*)&_h2;
            }
            alignas(8) float n16_1_1[16];
            #pragma unroll
            for (int _pair = 0; _pair < 8; _pair++) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 h_lo, h_hi;\n\t"
                    ".reg .b32 f_lo, f_hi;\n\t"
                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                    "}\n"
                    : "=l"(*reinterpret_cast<unsigned long long*>(&n16_1_1[_pair * 2]))
                    : "r"(nw_1_1[_pair]));
            }
            alignas(8) float yv_1_1[16];
            #pragma unroll
            for (int i_13 = 0; i_13 < 16; i_13++) {
                yv_1_1[i_13] = mul_f32_rn_noftz(n16_1_1[i_13], ew_hi[i_13]);
            }
            alignas(8) unsigned int yw_1_1[8];
            #pragma unroll
            for (int _lp = 0; _lp < 8; _lp++) {
                __half2 _h2 = __float22half2_rn(make_float2(yv_1_1[_lp*2 + 0], yv_1_1[_lp*2+1 + 0]));
                yw_1_1[_lp] = *(uint32_t*)&_h2;
            }
            #pragma unroll
            for (int h_13 = 0; h_13 < 2; h_13++) {
                {
                    auto _gst_32 = a_w + (at_1 + 2048 + h_13 * 4);
                    __builtin_assume(__isGlobal(_gst_32));
                    reinterpret_cast<int4*>(_gst_32)[0] = reinterpret_cast<int4*>(yw_1_1 + (h_13 * 4))[0];
                }
            }
            alignas(8) float qv_0[16];
            #pragma unroll
            for (int _pair = 0; _pair < 8; _pair++) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 h_lo, h_hi;\n\t"
                    ".reg .b32 f_lo, f_hi;\n\t"
                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                    "}\n"
                    : "=l"(*reinterpret_cast<unsigned long long*>(&qv_0[_pair * 2]))
                    : "r"(yw_1_1[_pair]));
            }
            float g_0 = (layer_gx + 0)[0];
            float q_amax_0 = 0.0f;
            #pragma unroll
            for (int i_14 = 0; i_14 < 16; i_14++) {
                float _abs_33;
                asm("abs.f32 %0, %1;" : "=f"(_abs_33) : "f"(qv_0[i_14]));
                q_amax_0 = max_noftz(q_amax_0, _abs_33);
            }
            float q_v_0 = __fdiv_rn(q_amax_0, mul_f32_rn_noftz(g_0, 6.0f));
            uint16_t q_sf_pair_0;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_0) : "f"(0.0f), "f"(q_v_0));
            unsigned int q_sf_byte_0 = (unsigned int)q_sf_pair_0 & 255;
            uint16_t _e4m3x2_decode_35 = (uint16_t)(q_sf_byte_0 & 0xFFu);
            uint32_t _f16x2_decode_35;
            float _fp8_e4m3_decode_34;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_35) : "h"(_e4m3x2_decode_35));
            uint16_t _f16_decode_35 = (uint16_t)_f16x2_decode_35;
            asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_34) : "h"(_f16_decode_35));
            float q_scale_0;
            asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_0) : "f"(_fp8_e4m3_decode_34), "f"(g_0));
            float _fdiv_36 = __fdiv_rn(1.0f, q_scale_0);
            float q_rcp_0 = ((q_sf_byte_0 != 0) ? _fdiv_36 : 0.0f);
            #pragma unroll
            for (int i_15 = 0; i_15 < 16; i_15++) {
                qv_0[i_15] = mul_f32_rn_noftz(qv_0[i_15], q_rcp_0);
            }
            alignas(8) unsigned int q_codes_0[2];
            asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_0[0]) : "f"(qv_0[0]), "f"(qv_0[1]), "f"(qv_0[2]), "f"(qv_0[3]), "f"(qv_0[4]), "f"(qv_0[5]), "f"(qv_0[6]), "f"(qv_0[7]));
            asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_0[1]) : "f"(qv_0[8]), "f"(qv_0[9]), "f"(qv_0[10]), "f"(qv_0[11]), "f"(qv_0[12]), "f"(qv_0[13]), "f"(qv_0[14]), "f"(qv_0[15]));
            {
                auto _gst_37 = xa_w + (row_1 * 320 + (tid + 256)) * 2;
                __builtin_assume(__isGlobal(_gst_37));
                reinterpret_cast<int2*>(_gst_37)[0] = reinterpret_cast<int2*>(q_codes_0)[0];
            }
            *(reinterpret_cast<unsigned char*>(sxa + (row_1 * 320 + (tid + 256))) + (0)) = (unsigned char)(q_sf_byte_0);
        }
        __syncthreads();
    }
    asm volatile("fence.proxy.async.global;" ::: "memory");
    __syncthreads();
    if (warp == 4) {
        if (elect_sync()) {
            asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(bar) + (86))), "r"(static_cast<unsigned int>(1)) : "memory");
            unsigned int _arrived_1_first;
            asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_1_first) : "l"(bar + 86) : "memory");
            unsigned int _arrived_1 = _arrived_1_first;
            while (static_cast<unsigned int>(_arrived_1 - static_cast<unsigned int>((unsigned int)num_bids)) >= static_cast<unsigned int>(2147483648u)) {
                asm volatile("nanosleep.u32 %0;" :: "r"(16));
                unsigned int _arrived_1_next;
                asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_1_next) : "l"(bar + 86) : "memory");
                _arrived_1 = _arrived_1_next;
            }
            asm volatile("fence.acquire.gpu;" ::: "memory");
            asm volatile("fence.proxy.async.global;" ::: "memory");
        }
    }
    __syncthreads();
    unsigned int _phase_w_empty = 1;
    unsigned int _phase_acc_empty = 1;
    unsigned int _phase_w_full = 0;
    unsigned int _phase_acc_full = 0;
    #pragma unroll 1
    for (int l = 0; l < 5; l++) {
        float s_akp = (layer_gx + l * 10)[0] * (layer_gw + l * 10)[0];
        if (warp == 4) {
            #pragma unroll 1
            for (int item_2 = bid; item_2 < 20; item_2 += G) {
                int load_tile_1 = item_2 / 2;
                int k_first_1 = item_2 % 2 * 10;
                #pragma unroll 1
                for (int kt_2 = 0; kt_2 < 10; kt_2++) {
                    mbarrier_wait(w_empty_addr + (w_load) * 8, _phase_w_empty);
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(w_full_addr + (w_load) * 8, 27648);
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(W_addr + w_load * 16384), "l"((&akp_W)), "r"((k_first_1 + kt_2) * 128), "r"(load_tile_1 * 128), "r"(l),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(SW_addr + w_load * 2048), "l"((&akp_SW)), "r"((k_first_1 + kt_2) * 16), "r"(load_tile_1 * 128), "r"(l),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(X_addr + w_load * 8192), "l"((&XA)), "r"((k_first_1 + kt_2) * 128), "r"(0),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(SX_addr + w_load * 1024), "l"((&SXA)), "r"((k_first_1 + kt_2) * 16), "r"(0),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    }
                    w_load += 1;
                    if (w_load == 6) { w_load = 0; _phase_w_empty ^= 1; }
                }
            }
        }
        if (warp == 5) {
            alignas(8) unsigned int ph_sf_rows[24];
            #pragma unroll 1
            for (int item_3 = bid; item_3 < 20; item_3 += G) {
                int acc_base = (int)acc_mma * 64;
                mbarrier_wait(acc_empty_addr + (acc_mma) * 8, _phase_acc_empty);
                #pragma unroll 1
                for (int kt_3 = 0; kt_3 < 10; kt_3++) {
                    mbarrier_wait(w_full_addr + (w_mma) * 8, _phase_w_full);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows[0])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows[(0) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)(lane * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows[4])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows[(4) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((32 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows[8])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows[(8) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((64 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows[12])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows[(12) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((96 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows[16])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows[(16) + 3]))
                        : "r"(SX_addr + w_mma * 1024 + (unsigned int)(lane * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows[20])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows[(20) + 3]))
                        : "r"(SX_addr + w_mma * 1024 + (unsigned int)((32 + lane) * 16)));
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(lane * 16)), "r"(ph_sf_rows[0]), "r"(ph_sf_rows[4]), "r"(ph_sf_rows[8]), "r"(ph_sf_rows[12]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(lane * 16)), "r"(ph_sf_rows[16]), "r"(ph_sf_rows[20]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(512 + lane * 16)), "r"(ph_sf_rows[1]), "r"(ph_sf_rows[5]), "r"(ph_sf_rows[9]), "r"(ph_sf_rows[13]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(512 + lane * 16)), "r"(ph_sf_rows[17]), "r"(ph_sf_rows[21]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(1024 + lane * 16)), "r"(ph_sf_rows[2]), "r"(ph_sf_rows[6]), "r"(ph_sf_rows[10]), "r"(ph_sf_rows[14]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(1024 + lane * 16)), "r"(ph_sf_rows[18]), "r"(ph_sf_rows[22]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(1536 + lane * 16)), "r"(ph_sf_rows[3]), "r"(ph_sf_rows[7]), "r"(ph_sf_rows[11]), "r"(ph_sf_rows[15]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(1536 + lane * 16)), "r"(ph_sf_rows[19]), "r"(ph_sf_rows[23]), "r"(0), "r"(0) : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    int sf_col = (int)w_mma * 16;
                    int init_flag = ((kt_3 == 0) ? 1 : 0);
                    if (elect_sync()) {
                        mbarrier_arrive(w_empty_addr + (w_mma) * 8);
                        tcgen05_cp_32x128b_warpx4(tmem_sfa + w_mma * 16, make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 4), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 32)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 8), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 64)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 12), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 96)));
                        tcgen05_cp_32x128b_warpx4(tmem_sfb + w_mma * 16, make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 4), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 32)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 8), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 64)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 12), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 96)));
                        int _smem_desc_lo_38 = (((W_addr) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_39 = (((X_addr) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_38) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_39) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + sf_col + 0, tmem_sfb + sf_col + 0, ((init_flag) ? 0 : 1));
                        }
                        int _smem_desc_lo_40 = (((W_addr + 32) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_41 = (((X_addr + 32) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_40) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_41) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col + 4) + 0, tmem_sfb + (sf_col + 4) + 0, 1);
                        }
                        int _smem_desc_lo_42 = (((W_addr + 64) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_43 = (((X_addr + 64) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_42) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_43) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col + 8) + 0, tmem_sfb + (sf_col + 8) + 0, 1);
                        }
                        int _smem_desc_lo_44 = (((W_addr + 96) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_45 = (((X_addr + 96) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_44) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_45) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col + 12) + 0, tmem_sfb + (sf_col + 12) + 0, 1);
                        }
                        tcgen05_commit(w_empty_addr + (w_mma) * 8);
                    }
                    w_mma += 1;
                    if (w_mma == 6) { w_mma = 0; _phase_w_full ^= 1; }
                }
                elect_commit(acc_full_addr + (acc_mma) * 8);
                acc_mma += 1;
                if (acc_mma == 2) { acc_mma = 0; _phase_acc_empty ^= 1; }
            }
        }
        if (warp < 4) {
            alignas(8) float ph_accum[64];
            alignas(8) float ph_part[4];
            #pragma unroll 1
            for (int item_4 = bid; item_4 < 20; item_4 += G) {
                int tile_1 = item_4 / 2;
                int acc_base_1 = (int)acc_epi * 64;
                int lane_addr = taddr + (unsigned int)(warp * 32 << 16) + (unsigned int)acc_base_1;
                mbarrier_wait(acc_full_addr + (acc_epi) * 8, _phase_acc_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(ph_accum[0]), "=f"(ph_accum[1]), "=f"(ph_accum[2]), "=f"(ph_accum[3]), "=f"(ph_accum[4]), "=f"(ph_accum[5]), "=f"(ph_accum[6]), "=f"(ph_accum[7]), "=f"(ph_accum[8]), "=f"(ph_accum[9]), "=f"(ph_accum[10]), "=f"(ph_accum[11]), "=f"(ph_accum[12]), "=f"(ph_accum[13]), "=f"(ph_accum[14]), "=f"(ph_accum[15]), "=f"(ph_accum[16]), "=f"(ph_accum[17]), "=f"(ph_accum[18]), "=f"(ph_accum[19]), "=f"(ph_accum[20]), "=f"(ph_accum[21]), "=f"(ph_accum[22]), "=f"(ph_accum[23]), "=f"(ph_accum[24]), "=f"(ph_accum[25]), "=f"(ph_accum[26]), "=f"(ph_accum[27]), "=f"(ph_accum[28]), "=f"(ph_accum[29]), "=f"(ph_accum[30]), "=f"(ph_accum[31])
                    : "r"(lane_addr));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(ph_accum[32]), "=f"(ph_accum[33]), "=f"(ph_accum[34]), "=f"(ph_accum[35]), "=f"(ph_accum[36]), "=f"(ph_accum[37]), "=f"(ph_accum[38]), "=f"(ph_accum[39]), "=f"(ph_accum[40]), "=f"(ph_accum[41]), "=f"(ph_accum[42]), "=f"(ph_accum[43]), "=f"(ph_accum[44]), "=f"(ph_accum[45]), "=f"(ph_accum[46]), "=f"(ph_accum[47]), "=f"(ph_accum[48]), "=f"(ph_accum[49]), "=f"(ph_accum[50]), "=f"(ph_accum[51]), "=f"(ph_accum[52]), "=f"(ph_accum[53]), "=f"(ph_accum[54]), "=f"(ph_accum[55]), "=f"(ph_accum[56]), "=f"(ph_accum[57]), "=f"(ph_accum[58]), "=f"(ph_accum[59]), "=f"(ph_accum[60]), "=f"(ph_accum[61]), "=f"(ph_accum[62]), "=f"(ph_accum[63])
                    : "r"(lane_addr + 32));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(acc_empty_addr + (acc_epi) * 8);
                acc_epi += 1;
                if (acc_epi == 2) { acc_epi = 0; _phase_acc_full ^= 1; }
                int finished_1 = 1;
                #pragma unroll
                for (int c_0 = 0; c_0 < 16; c_0++) {
                    if (8 > c_0 * 4) {
                        {
                            float4 _v4 = make_float4(ph_accum[c_0 * 4 + 0], ph_accum[c_0 * 4 + 1], ph_accum[c_0 * 4 + 2], ph_accum[c_0 * 4 + 3]);
                            *reinterpret_cast<float4*>(partials + ((item_4 * 4 + warp) * 16 + c_0) * 128 + lane * 4) = _v4;
                        }
                    }
                }
                __threadfence();
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                if (tid == 0) {
                    uint32_t arrival_1;
                    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
                        : "=r"(arrival_1) : "l"(&counters[40 + l * 10 + tile_1]), "r"(static_cast<uint32_t>(1)) : "memory");
                    w_last[0] = ((arrival_1 == 1) ? 1 : 0);
                }
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                finished_1 = w_last[0];
                if (finished_1 != 0) {
                    __threadfence();
                    #pragma unroll
                    for (int c_1 = 0; c_1 < 16; c_1++) {
                        if (8 > c_1 * 4) {
                            {
                                unsigned _v4_46_0;
                                unsigned _v4_46_1;
                                unsigned _v4_46_2;
                                unsigned _v4_46_3;
                                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                    : "=r"(_v4_46_0), "=r"(_v4_46_1), "=r"(_v4_46_2), "=r"(_v4_46_3) : "l"((const void*)(partials + (((tile_1 * 2 * 4 + warp) * 16 + c_1) * 128 + lane * 4))) : "memory");
                                ph_part[0 + 0] = __uint_as_float(_v4_46_0);
                                ph_part[0 + 1] = __uint_as_float(_v4_46_1);
                                ph_part[0 + 2] = __uint_as_float(_v4_46_2);
                                ph_part[0 + 3] = __uint_as_float(_v4_46_3);
                            }
                            #pragma unroll
                            for (int j = 0; j < 4; j++) {
                                ph_accum[c_1 * 4 + j] = ph_part[j];
                            }
                            #pragma unroll
                            for (int s = 1; s < 2; s++) {
                                {
                                    unsigned _v4_47_0;
                                    unsigned _v4_47_1;
                                    unsigned _v4_47_2;
                                    unsigned _v4_47_3;
                                    asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                        : "=r"(_v4_47_0), "=r"(_v4_47_1), "=r"(_v4_47_2), "=r"(_v4_47_3) : "l"((const void*)(partials + ((((tile_1 * 2 + s) * 4 + warp) * 16 + c_1) * 128 + lane * 4))) : "memory");
                                    ph_part[0 + 0] = __uint_as_float(_v4_47_0);
                                    ph_part[0 + 1] = __uint_as_float(_v4_47_1);
                                    ph_part[0 + 2] = __uint_as_float(_v4_47_2);
                                    ph_part[0 + 3] = __uint_as_float(_v4_47_3);
                                }
                                #pragma unroll
                                for (int j_8 = 0; j_8 < 4; j_8++) {
                                    ph_accum[c_1 * 4 + j_8] = ph_accum[c_1 * 4 + j_8] + ph_part[j_8];
                                }
                            }
                        }
                    }
                }
                if (finished_1 != 0) {
                    #pragma unroll
                    for (int m = 0; m < 64; m++) {
                        if (8 > m) {
                            *(reinterpret_cast<__half*>(c) + (m * 1280 + tile_1 * 128 + tid)) = (__half)(ph_accum[m] * s_akp);
                        }
                    }
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        __syncthreads();
        if (warp == 4) {
            if (elect_sync()) {
                asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(bar) + (l))), "r"(static_cast<unsigned int>(1)) : "memory");
                unsigned int _arrived_2_first;
                asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_2_first) : "l"(bar + l) : "memory");
                unsigned int _arrived_2 = _arrived_2_first;
                while (static_cast<unsigned int>(_arrived_2 - static_cast<unsigned int>((unsigned int)num_bids)) >= static_cast<unsigned int>(2147483648u)) {
                    asm volatile("nanosleep.u32 %0;" :: "r"(16));
                    unsigned int _arrived_2_next;
                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_2_next) : "l"(bar + l) : "memory");
                    _arrived_2 = _arrived_2_next;
                }
                asm volatile("fence.acquire.gpu;" ::: "memory");
            }
        }
        __syncthreads();
        if (warp < 4) {
            #pragma unroll 1
            for (int item_5 = bid; item_5 < 40; item_5 += G) {
                int row_2 = item_5 / 5;
                int chunk = item_5 % 5 * 128 + tid;
                alignas(8) float s_4[8];
                #pragma unroll
                for (int i_16 = 0; i_16 < 8; i_16++) {
                    s_4[i_16] = 0.0f;
                }
                alignas(8) unsigned int cs_xw[4];
                alignas(8) unsigned int cs_bw[4];
                alignas(8) float cs_xv[8];
                alignas(8) float cs_bv[8];
                int cs_coef_at = row_2 * 640 + chunk / 4;
                int cs_high = chunk & 2;
                #pragma unroll
                for (int cs_tap = 0; cs_tap < 2; cs_tap++) {
                    if (row_2 >= cs_tap) {
                        {
                            uint4 _uv4_48 = *reinterpret_cast<const uint4*>(a_w + ((row_2 - cs_tap) * 2560 + chunk * 4) + 0);
                            cs_xw[0 + 0] = _uv4_48.x;
                            cs_xw[0 + 1] = _uv4_48.y;
                            cs_xw[0 + 2] = _uv4_48.z;
                            cs_xw[0 + 3] = _uv4_48.w;
                        }
                        {
                            uint4 _uv4_49 = *reinterpret_cast<const uint4*>(attn_base + l * 10240 + (cs_tap * 2560 + chunk * 4) + 0);
                            cs_bw[0 + 0] = _uv4_49.x;
                            cs_bw[0 + 1] = _uv4_49.y;
                            cs_bw[0 + 2] = _uv4_49.z;
                            cs_bw[0 + 3] = _uv4_49.w;
                        }
                        unsigned int cs_cw = c_w[cs_coef_at + cs_tap * 160];
                        unsigned int cs_half = ((cs_high != 0) ? cs_cw >> 16 : cs_cw);
                        float cs_coef;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(cs_coef) : "h"((uint16_t)(cs_half)));
                        #pragma unroll
                        for (int _pair = 0; _pair < 4; _pair++) {
                            asm volatile(
                                "{\n\t"
                                ".reg .b16 h_lo, h_hi;\n\t"
                                ".reg .b32 f_lo, f_hi;\n\t"
                                "mov.b32 {h_lo, h_hi}, %1;\n\t"
                                "cvt.f32.f16 f_lo, h_lo;\n\t"
                                "cvt.f32.f16 f_hi, h_hi;\n\t"
                                "mov.b64 %0, {f_lo, f_hi};\n\t"
                                "}\n"
                                : "=l"(*reinterpret_cast<unsigned long long*>(&cs_xv[_pair * 2]))
                                : "r"(cs_xw[_pair]));
                        }
                        #pragma unroll
                        for (int _pair = 0; _pair < 4; _pair++) {
                            asm volatile(
                                "{\n\t"
                                ".reg .b16 h_lo, h_hi;\n\t"
                                ".reg .b32 f_lo, f_hi;\n\t"
                                "mov.b32 {h_lo, h_hi}, %1;\n\t"
                                "cvt.f32.f16 f_lo, h_lo;\n\t"
                                "cvt.f32.f16 f_hi, h_hi;\n\t"
                                "mov.b64 %0, {f_lo, f_hi};\n\t"
                                "}\n"
                                : "=l"(*reinterpret_cast<unsigned long long*>(&cs_bv[_pair * 2]))
                                : "r"(cs_bw[_pair]));
                        }
                        #pragma unroll
                        for (int cs_i = 0; cs_i < 8; cs_i++) {
                            float _add_50;
                            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_50) : "f"(cs_bv[cs_i]), "f"(cs_coef));
                            s_4[cs_i] = __fmaf_rn(_add_50, cs_xv[cs_i], s_4[cs_i]);
                        }
                    }
                }
                #pragma unroll
                for (int i_17 = 0; i_17 < 8; i_17++) {
                    float _min_51;
                    asm("min.f32 %0, %1, %2;" : "=f"(_min_51) : "f"(max_noftz(s_4[i_17], -65504.0f)), "f"(65504.0f));
                    s_4[i_17] = _min_51;
                }
                alignas(8) unsigned int out_words[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(s_4[_lp*2 + 0], s_4[_lp*2+1 + 0]));
                    out_words[_lp] = *(uint32_t*)&_h2;
                }
                {
                    auto _gst_52 = a2_w + (row_2 * 2560 + chunk * 4);
                    __builtin_assume(__isGlobal(_gst_52));
                    reinterpret_cast<int4*>(_gst_52)[0] = reinterpret_cast<int4*>(out_words)[0];
                }
            }
        }
        __syncthreads();
        if (warp == 4) {
            if (elect_sync()) {
                asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(bar) + (5 + l))), "r"(static_cast<unsigned int>(1)) : "memory");
                unsigned int _arrived_3_first;
                asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_3_first) : "l"(bar + (5 + l)) : "memory");
                unsigned int _arrived_3 = _arrived_3_first;
                while (static_cast<unsigned int>(_arrived_3 - static_cast<unsigned int>((unsigned int)num_bids)) >= static_cast<unsigned int>(2147483648u)) {
                    asm volatile("nanosleep.u32 %0;" :: "r"(16));
                    unsigned int _arrived_3_next;
                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_3_next) : "l"(bar + (5 + l)) : "memory");
                    _arrived_3 = _arrived_3_next;
                }
                asm volatile("fence.acquire.gpu;" ::: "memory");
            }
        }
        __syncthreads();
        #pragma unroll 1
        for (int qa_item = bid; qa_item < 70; qa_item += G) {
            if (qa_item < 30) {
                int qa_v = qa_item / 10;
                float qa_g = (layer_gx + l * 10)[1 + qa_v];
                int blk = (qa_item - qa_v * 10) * 256 + tid;
                if (blk < 2560) {
                    alignas(8) unsigned int words[8];
                    #pragma unroll
                    for (int h_14 = 0; h_14 < 2; h_14++) {
                        {
                            uint4 _uv4_53 = *reinterpret_cast<const uint4*>(a2_w + (blk * 8 + h_14 * 4) + 0);
                            words[h_14 * 4 + 0] = _uv4_53.x;
                            words[h_14 * 4 + 1] = _uv4_53.y;
                            words[h_14 * 4 + 2] = _uv4_53.z;
                            words[h_14 * 4 + 3] = _uv4_53.w;
                        }
                    }
                    alignas(8) float vals[16];
                    #pragma unroll
                    for (int _pair = 0; _pair < 8; _pair++) {
                        asm volatile(
                            "{\n\t"
                            ".reg .b16 h_lo, h_hi;\n\t"
                            ".reg .b32 f_lo, f_hi;\n\t"
                            "mov.b32 {h_lo, h_hi}, %1;\n\t"
                            "cvt.f32.f16 f_lo, h_lo;\n\t"
                            "cvt.f32.f16 f_hi, h_hi;\n\t"
                            "mov.b64 %0, {f_lo, f_hi};\n\t"
                            "}\n"
                            : "=l"(*reinterpret_cast<unsigned long long*>(&vals[_pair * 2]))
                            : "r"(words[_pair]));
                    }
                    float q_amax_1 = 0.0f;
                    #pragma unroll
                    for (int i_18 = 0; i_18 < 16; i_18++) {
                        float _abs_54;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_54) : "f"(vals[i_18]));
                        q_amax_1 = max_noftz(q_amax_1, _abs_54);
                    }
                    float q_v_1 = __fdiv_rn(q_amax_1, mul_f32_rn_noftz(qa_g, 6.0f));
                    uint16_t q_sf_pair_1;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_1) : "f"(0.0f), "f"(q_v_1));
                    unsigned int q_sf_byte_1 = (unsigned int)q_sf_pair_1 & 255;
                    uint16_t _e4m3x2_decode_56 = (uint16_t)(q_sf_byte_1 & 0xFFu);
                    uint32_t _f16x2_decode_56;
                    float _fp8_e4m3_decode_55;
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_56) : "h"(_e4m3x2_decode_56));
                    uint16_t _f16_decode_56 = (uint16_t)_f16x2_decode_56;
                    asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_55) : "h"(_f16_decode_56));
                    float q_scale_1;
                    asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_1) : "f"(_fp8_e4m3_decode_55), "f"(qa_g));
                    float _fdiv_57 = __fdiv_rn(1.0f, q_scale_1);
                    float q_rcp_1 = ((q_sf_byte_1 != 0) ? _fdiv_57 : 0.0f);
                    #pragma unroll
                    for (int i_19 = 0; i_19 < 16; i_19++) {
                        vals[i_19] = mul_f32_rn_noftz(vals[i_19], q_rcp_1);
                    }
                    alignas(8) unsigned int q_codes_1[2];
                    asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_1[0]) : "f"(vals[0]), "f"(vals[1]), "f"(vals[2]), "f"(vals[3]), "f"(vals[4]), "f"(vals[5]), "f"(vals[6]), "f"(vals[7]));
                    asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_1[1]) : "f"(vals[8]), "f"(vals[9]), "f"(vals[10]), "f"(vals[11]), "f"(vals[12]), "f"(vals[13]), "f"(vals[14]), "f"(vals[15]));
                    {
                        auto _gst_58 = xq_w + qa_v * 40960 + blk * 2;
                        __builtin_assume(__isGlobal(_gst_58));
                        reinterpret_cast<int2*>(_gst_58)[0] = reinterpret_cast<int2*>(q_codes_1)[0];
                    }
                    *(reinterpret_cast<unsigned char*>(sxq + qa_v * 20480 + blk) + (0)) = (unsigned char)(q_sf_byte_1);
                }
            } else {
                int qd_item = qa_item - 30;
                int qd_v = qd_item / 20;
                float qd_g = (layer_gx + l * 10)[2 + qd_v];
                int blk_1 = (qd_item - qd_v * 20) * 256 + tid;
                if (blk_1 < 5120) {
                    alignas(8) unsigned int words_1[8];
                    #pragma unroll
                    for (int h_15 = 0; h_15 < 2; h_15++) {
                        {
                            uint4 _uv4_59 = *reinterpret_cast<const uint4*>(delta_w + (blk_1 * 8 + h_15 * 4) + 0);
                            words_1[h_15 * 4 + 0] = _uv4_59.x;
                            words_1[h_15 * 4 + 1] = _uv4_59.y;
                            words_1[h_15 * 4 + 2] = _uv4_59.z;
                            words_1[h_15 * 4 + 3] = _uv4_59.w;
                        }
                    }
                    alignas(8) float vals_1[16];
                    #pragma unroll
                    for (int _pair = 0; _pair < 8; _pair++) {
                        asm volatile(
                            "{\n\t"
                            ".reg .b16 h_lo, h_hi;\n\t"
                            ".reg .b32 f_lo, f_hi;\n\t"
                            "mov.b32 {h_lo, h_hi}, %1;\n\t"
                            "cvt.f32.f16 f_lo, h_lo;\n\t"
                            "cvt.f32.f16 f_hi, h_hi;\n\t"
                            "mov.b64 %0, {f_lo, f_hi};\n\t"
                            "}\n"
                            : "=l"(*reinterpret_cast<unsigned long long*>(&vals_1[_pair * 2]))
                            : "r"(words_1[_pair]));
                    }
                    float q_amax_2 = 0.0f;
                    #pragma unroll
                    for (int i_20 = 0; i_20 < 16; i_20++) {
                        float _abs_60;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_60) : "f"(vals_1[i_20]));
                        q_amax_2 = max_noftz(q_amax_2, _abs_60);
                    }
                    float q_v_2 = __fdiv_rn(q_amax_2, mul_f32_rn_noftz(qd_g, 6.0f));
                    uint16_t q_sf_pair_2;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_2) : "f"(0.0f), "f"(q_v_2));
                    unsigned int q_sf_byte_2 = (unsigned int)q_sf_pair_2 & 255;
                    uint16_t _e4m3x2_decode_62 = (uint16_t)(q_sf_byte_2 & 0xFFu);
                    uint32_t _f16x2_decode_62;
                    float _fp8_e4m3_decode_61;
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_62) : "h"(_e4m3x2_decode_62));
                    uint16_t _f16_decode_62 = (uint16_t)_f16x2_decode_62;
                    asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_61) : "h"(_f16_decode_62));
                    float q_scale_2;
                    asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_2) : "f"(_fp8_e4m3_decode_61), "f"(qd_g));
                    float _fdiv_63 = __fdiv_rn(1.0f, q_scale_2);
                    float q_rcp_2 = ((q_sf_byte_2 != 0) ? _fdiv_63 : 0.0f);
                    #pragma unroll
                    for (int i_21 = 0; i_21 < 16; i_21++) {
                        vals_1[i_21] = mul_f32_rn_noftz(vals_1[i_21], q_rcp_2);
                    }
                    alignas(8) unsigned int q_codes_2[2];
                    asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_2[0]) : "f"(vals_1[0]), "f"(vals_1[1]), "f"(vals_1[2]), "f"(vals_1[3]), "f"(vals_1[4]), "f"(vals_1[5]), "f"(vals_1[6]), "f"(vals_1[7]));
                    asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_2[1]) : "f"(vals_1[8]), "f"(vals_1[9]), "f"(vals_1[10]), "f"(vals_1[11]), "f"(vals_1[12]), "f"(vals_1[13]), "f"(vals_1[14]), "f"(vals_1[15]));
                    {
                        auto _gst_64 = xdl_w + qd_v * 40960 + blk_1 * 2;
                        __builtin_assume(__isGlobal(_gst_64));
                        reinterpret_cast<int2*>(_gst_64)[0] = reinterpret_cast<int2*>(q_codes_2)[0];
                    }
                    *(reinterpret_cast<unsigned char*>(sxdl + qd_v * 20480 + blk_1) + (0)) = (unsigned char)(q_sf_byte_2);
                }
            }
        }
        asm volatile("fence.proxy.async.global;" ::: "memory");
        __syncthreads();
        if (warp == 4) {
            if (elect_sync()) {
                asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(bar) + (10 + l))), "r"(static_cast<unsigned int>(1)) : "memory");
                unsigned int _arrived_4_first;
                asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_4_first) : "l"(bar + (10 + l)) : "memory");
                unsigned int _arrived_4 = _arrived_4_first;
                while (static_cast<unsigned int>(_arrived_4 - static_cast<unsigned int>((unsigned int)num_bids)) >= static_cast<unsigned int>(2147483648u)) {
                    asm volatile("nanosleep.u32 %0;" :: "r"(16));
                    unsigned int _arrived_4_next;
                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_4_next) : "l"(bar + (10 + l)) : "memory");
                    _arrived_4 = _arrived_4_next;
                }
                asm volatile("fence.acquire.gpu;" ::: "memory");
                asm volatile("fence.proxy.async.global;" ::: "memory");
            }
        }
        __syncthreads();
        float s_q = (layer_gx + l * 10)[1] * (layer_gw + l * 10)[1];
        float s_k = (layer_gx + l * 10)[2] * (layer_gw + l * 10)[2];
        float s_v = (layer_gx + l * 10)[3] * (layer_gw + l * 10)[3];
        int cta = (bid + (G - 32 % G)) % G;
        int cta_0 = (bid + (G - 48 % G)) % G;
        int cta_1 = (bid + (G - 64 % G)) % G;
        int cta_2 = (bid + (G - 80 % G)) % G;
        if (warp == 4) {
            #pragma unroll 1
            for (int item_6 = bid; item_6 < 32; item_6 += G) {
                int load_tile_2 = item_6;
                int k_first_2 = 0;
                #pragma unroll 1
                for (int kt_4 = 0; kt_4 < 20; kt_4++) {
                    mbarrier_wait(w_empty_addr + (w_load) * 8, _phase_w_empty);
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(w_full_addr + (w_load) * 8, 27648);
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(W_addr + w_load * 16384), "l"((&q_W)), "r"((k_first_2 + kt_4) * 128), "r"(load_tile_2 * 128), "r"(l),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(SW_addr + w_load * 2048), "l"((&q_SW)), "r"((k_first_2 + kt_4) * 16), "r"(load_tile_2 * 128), "r"(l),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(X_addr + w_load * 8192), "l"((&XQ0)), "r"((k_first_2 + kt_4) * 128), "r"(0),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(SX_addr + w_load * 1024), "l"((&SXQ0)), "r"((k_first_2 + kt_4) * 16), "r"(0),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    }
                    w_load += 1;
                    if (w_load == 6) { w_load = 0; _phase_w_empty ^= 1; }
                }
            }
        }
        if (warp == 5) {
            alignas(8) unsigned int ph_sf_rows_1[24];
            #pragma unroll 1
            for (int item_7 = bid; item_7 < 32; item_7 += G) {
                int acc_base_2 = (int)acc_mma * 64;
                mbarrier_wait(acc_empty_addr + (acc_mma) * 8, _phase_acc_empty);
                #pragma unroll 1
                for (int kt_5 = 0; kt_5 < 20; kt_5++) {
                    mbarrier_wait(w_full_addr + (w_mma) * 8, _phase_w_full);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_1[(0) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)(lane * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_1[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_1[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_1[(4) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((32 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_1[8])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_1[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_1[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_1[(8) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((64 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_1[12])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_1[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_1[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_1[(12) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((96 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_1[16])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_1[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_1[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_1[(16) + 3]))
                        : "r"(SX_addr + w_mma * 1024 + (unsigned int)(lane * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_1[20])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_1[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_1[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_1[(20) + 3]))
                        : "r"(SX_addr + w_mma * 1024 + (unsigned int)((32 + lane) * 16)));
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(lane * 16)), "r"(ph_sf_rows_1[0]), "r"(ph_sf_rows_1[4]), "r"(ph_sf_rows_1[8]), "r"(ph_sf_rows_1[12]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(lane * 16)), "r"(ph_sf_rows_1[16]), "r"(ph_sf_rows_1[20]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(512 + lane * 16)), "r"(ph_sf_rows_1[1]), "r"(ph_sf_rows_1[5]), "r"(ph_sf_rows_1[9]), "r"(ph_sf_rows_1[13]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(512 + lane * 16)), "r"(ph_sf_rows_1[17]), "r"(ph_sf_rows_1[21]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(1024 + lane * 16)), "r"(ph_sf_rows_1[2]), "r"(ph_sf_rows_1[6]), "r"(ph_sf_rows_1[10]), "r"(ph_sf_rows_1[14]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(1024 + lane * 16)), "r"(ph_sf_rows_1[18]), "r"(ph_sf_rows_1[22]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(1536 + lane * 16)), "r"(ph_sf_rows_1[3]), "r"(ph_sf_rows_1[7]), "r"(ph_sf_rows_1[11]), "r"(ph_sf_rows_1[15]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(1536 + lane * 16)), "r"(ph_sf_rows_1[19]), "r"(ph_sf_rows_1[23]), "r"(0), "r"(0) : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    int sf_col_1 = (int)w_mma * 16;
                    int init_flag_1 = ((kt_5 == 0) ? 1 : 0);
                    if (elect_sync()) {
                        mbarrier_arrive(w_empty_addr + (w_mma) * 8);
                        tcgen05_cp_32x128b_warpx4(tmem_sfa + w_mma * 16, make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 4), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 32)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 8), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 64)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 12), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 96)));
                        tcgen05_cp_32x128b_warpx4(tmem_sfb + w_mma * 16, make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 4), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 32)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 8), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 64)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 12), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 96)));
                        int _smem_desc_lo_65 = (((W_addr) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_66 = (((X_addr) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_65) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_66) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_2)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + sf_col_1 + 0, tmem_sfb + sf_col_1 + 0, ((init_flag_1) ? 0 : 1));
                        }
                        int _smem_desc_lo_67 = (((W_addr + 32) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_68 = (((X_addr + 32) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_67) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_68) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_2)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_1 + 4) + 0, tmem_sfb + (sf_col_1 + 4) + 0, 1);
                        }
                        int _smem_desc_lo_69 = (((W_addr + 64) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_70 = (((X_addr + 64) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_69) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_70) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_2)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_1 + 8) + 0, tmem_sfb + (sf_col_1 + 8) + 0, 1);
                        }
                        int _smem_desc_lo_71 = (((W_addr + 96) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_72 = (((X_addr + 96) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_71) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_72) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_2)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_1 + 12) + 0, tmem_sfb + (sf_col_1 + 12) + 0, 1);
                        }
                        tcgen05_commit(w_empty_addr + (w_mma) * 8);
                    }
                    w_mma += 1;
                    if (w_mma == 6) { w_mma = 0; _phase_w_full ^= 1; }
                }
                elect_commit(acc_full_addr + (acc_mma) * 8);
                acc_mma += 1;
                if (acc_mma == 2) { acc_mma = 0; _phase_acc_empty ^= 1; }
            }
        }
        if (warp < 4) {
            alignas(8) float ph_accum_1[64];
            alignas(8) float ph_part_1[4];
            #pragma unroll 1
            for (int item_8 = bid; item_8 < 32; item_8 += G) {
                int tile_2 = item_8;
                int acc_base_3 = (int)acc_epi * 64;
                int lane_addr_1 = taddr + (unsigned int)(warp * 32 << 16) + (unsigned int)acc_base_3;
                mbarrier_wait(acc_full_addr + (acc_epi) * 8, _phase_acc_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(ph_accum_1[0]), "=f"(ph_accum_1[1]), "=f"(ph_accum_1[2]), "=f"(ph_accum_1[3]), "=f"(ph_accum_1[4]), "=f"(ph_accum_1[5]), "=f"(ph_accum_1[6]), "=f"(ph_accum_1[7]), "=f"(ph_accum_1[8]), "=f"(ph_accum_1[9]), "=f"(ph_accum_1[10]), "=f"(ph_accum_1[11]), "=f"(ph_accum_1[12]), "=f"(ph_accum_1[13]), "=f"(ph_accum_1[14]), "=f"(ph_accum_1[15]), "=f"(ph_accum_1[16]), "=f"(ph_accum_1[17]), "=f"(ph_accum_1[18]), "=f"(ph_accum_1[19]), "=f"(ph_accum_1[20]), "=f"(ph_accum_1[21]), "=f"(ph_accum_1[22]), "=f"(ph_accum_1[23]), "=f"(ph_accum_1[24]), "=f"(ph_accum_1[25]), "=f"(ph_accum_1[26]), "=f"(ph_accum_1[27]), "=f"(ph_accum_1[28]), "=f"(ph_accum_1[29]), "=f"(ph_accum_1[30]), "=f"(ph_accum_1[31])
                    : "r"(lane_addr_1));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(ph_accum_1[32]), "=f"(ph_accum_1[33]), "=f"(ph_accum_1[34]), "=f"(ph_accum_1[35]), "=f"(ph_accum_1[36]), "=f"(ph_accum_1[37]), "=f"(ph_accum_1[38]), "=f"(ph_accum_1[39]), "=f"(ph_accum_1[40]), "=f"(ph_accum_1[41]), "=f"(ph_accum_1[42]), "=f"(ph_accum_1[43]), "=f"(ph_accum_1[44]), "=f"(ph_accum_1[45]), "=f"(ph_accum_1[46]), "=f"(ph_accum_1[47]), "=f"(ph_accum_1[48]), "=f"(ph_accum_1[49]), "=f"(ph_accum_1[50]), "=f"(ph_accum_1[51]), "=f"(ph_accum_1[52]), "=f"(ph_accum_1[53]), "=f"(ph_accum_1[54]), "=f"(ph_accum_1[55]), "=f"(ph_accum_1[56]), "=f"(ph_accum_1[57]), "=f"(ph_accum_1[58]), "=f"(ph_accum_1[59]), "=f"(ph_accum_1[60]), "=f"(ph_accum_1[61]), "=f"(ph_accum_1[62]), "=f"(ph_accum_1[63])
                    : "r"(lane_addr_1 + 32));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(acc_empty_addr + (acc_epi) * 8);
                acc_epi += 1;
                if (acc_epi == 2) { acc_epi = 0; _phase_acc_full ^= 1; }
                int finished_2 = 1;
                if (finished_2 != 0) {
                    #pragma unroll
                    for (int m_1 = 0; m_1 < 64; m_1++) {
                        if (8 > m_1) {
                            *(reinterpret_cast<__half*>(q) + (m_1 * 4096 + tile_2 * 128 + tid)) = (__half)(ph_accum_1[m_1] * s_q);
                        }
                    }
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        if (warp == 4) {
            #pragma unroll 1
            for (int item_9 = cta; item_9 < 16; item_9 += G) {
                int load_tile_3 = item_9 / 2;
                int k_first_3 = item_9 % 2 * 10;
                #pragma unroll 1
                for (int kt_6 = 0; kt_6 < 10; kt_6++) {
                    mbarrier_wait(w_empty_addr + (w_load) * 8, _phase_w_empty);
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(w_full_addr + (w_load) * 8, 27648);
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(W_addr + w_load * 16384), "l"((&k_W)), "r"((k_first_3 + kt_6) * 128), "r"(load_tile_3 * 128), "r"(l),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(SW_addr + w_load * 2048), "l"((&k_SW)), "r"((k_first_3 + kt_6) * 16), "r"(load_tile_3 * 128), "r"(l),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(X_addr + w_load * 8192), "l"((&XQ1)), "r"((k_first_3 + kt_6) * 128), "r"(0),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(SX_addr + w_load * 1024), "l"((&SXQ1)), "r"((k_first_3 + kt_6) * 16), "r"(0),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    }
                    w_load += 1;
                    if (w_load == 6) { w_load = 0; _phase_w_empty ^= 1; }
                }
            }
        }
        if (warp == 5) {
            alignas(8) unsigned int ph_sf_rows_2[24];
            #pragma unroll 1
            for (int item_10 = cta; item_10 < 16; item_10 += G) {
                int acc_base_4 = (int)acc_mma * 64;
                mbarrier_wait(acc_empty_addr + (acc_mma) * 8, _phase_acc_empty);
                #pragma unroll 1
                for (int kt_7 = 0; kt_7 < 10; kt_7++) {
                    mbarrier_wait(w_full_addr + (w_mma) * 8, _phase_w_full);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_2[(0) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)(lane * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_2[4])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_2[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_2[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_2[(4) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((32 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_2[8])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_2[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_2[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_2[(8) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((64 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_2[12])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_2[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_2[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_2[(12) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((96 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_2[16])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_2[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_2[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_2[(16) + 3]))
                        : "r"(SX_addr + w_mma * 1024 + (unsigned int)(lane * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_2[20])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_2[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_2[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_2[(20) + 3]))
                        : "r"(SX_addr + w_mma * 1024 + (unsigned int)((32 + lane) * 16)));
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(lane * 16)), "r"(ph_sf_rows_2[0]), "r"(ph_sf_rows_2[4]), "r"(ph_sf_rows_2[8]), "r"(ph_sf_rows_2[12]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(lane * 16)), "r"(ph_sf_rows_2[16]), "r"(ph_sf_rows_2[20]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(512 + lane * 16)), "r"(ph_sf_rows_2[1]), "r"(ph_sf_rows_2[5]), "r"(ph_sf_rows_2[9]), "r"(ph_sf_rows_2[13]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(512 + lane * 16)), "r"(ph_sf_rows_2[17]), "r"(ph_sf_rows_2[21]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(1024 + lane * 16)), "r"(ph_sf_rows_2[2]), "r"(ph_sf_rows_2[6]), "r"(ph_sf_rows_2[10]), "r"(ph_sf_rows_2[14]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(1024 + lane * 16)), "r"(ph_sf_rows_2[18]), "r"(ph_sf_rows_2[22]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(1536 + lane * 16)), "r"(ph_sf_rows_2[3]), "r"(ph_sf_rows_2[7]), "r"(ph_sf_rows_2[11]), "r"(ph_sf_rows_2[15]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(1536 + lane * 16)), "r"(ph_sf_rows_2[19]), "r"(ph_sf_rows_2[23]), "r"(0), "r"(0) : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    int sf_col_2 = (int)w_mma * 16;
                    int init_flag_2 = ((kt_7 == 0) ? 1 : 0);
                    if (elect_sync()) {
                        mbarrier_arrive(w_empty_addr + (w_mma) * 8);
                        tcgen05_cp_32x128b_warpx4(tmem_sfa + w_mma * 16, make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 4), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 32)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 8), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 64)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 12), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 96)));
                        tcgen05_cp_32x128b_warpx4(tmem_sfb + w_mma * 16, make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 4), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 32)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 8), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 64)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 12), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 96)));
                        int _smem_desc_lo_73 = (((W_addr) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_74 = (((X_addr) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_73) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_74) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_4)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + sf_col_2 + 0, tmem_sfb + sf_col_2 + 0, ((init_flag_2) ? 0 : 1));
                        }
                        int _smem_desc_lo_75 = (((W_addr + 32) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_76 = (((X_addr + 32) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_75) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_76) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_4)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_2 + 4) + 0, tmem_sfb + (sf_col_2 + 4) + 0, 1);
                        }
                        int _smem_desc_lo_77 = (((W_addr + 64) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_78 = (((X_addr + 64) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_77) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_78) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_4)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_2 + 8) + 0, tmem_sfb + (sf_col_2 + 8) + 0, 1);
                        }
                        int _smem_desc_lo_79 = (((W_addr + 96) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_80 = (((X_addr + 96) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_79) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_80) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_4)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_2 + 12) + 0, tmem_sfb + (sf_col_2 + 12) + 0, 1);
                        }
                        tcgen05_commit(w_empty_addr + (w_mma) * 8);
                    }
                    w_mma += 1;
                    if (w_mma == 6) { w_mma = 0; _phase_w_full ^= 1; }
                }
                elect_commit(acc_full_addr + (acc_mma) * 8);
                acc_mma += 1;
                if (acc_mma == 2) { acc_mma = 0; _phase_acc_empty ^= 1; }
            }
        }
        if (warp < 4) {
            alignas(8) float ph_accum_2[64];
            alignas(8) float ph_part_2[4];
            #pragma unroll 1
            for (int item_11 = cta; item_11 < 16; item_11 += G) {
                int tile_3 = item_11 / 2;
                int acc_base_5 = (int)acc_epi * 64;
                int lane_addr_2 = taddr + (unsigned int)(warp * 32 << 16) + (unsigned int)acc_base_5;
                mbarrier_wait(acc_full_addr + (acc_epi) * 8, _phase_acc_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(ph_accum_2[0]), "=f"(ph_accum_2[1]), "=f"(ph_accum_2[2]), "=f"(ph_accum_2[3]), "=f"(ph_accum_2[4]), "=f"(ph_accum_2[5]), "=f"(ph_accum_2[6]), "=f"(ph_accum_2[7]), "=f"(ph_accum_2[8]), "=f"(ph_accum_2[9]), "=f"(ph_accum_2[10]), "=f"(ph_accum_2[11]), "=f"(ph_accum_2[12]), "=f"(ph_accum_2[13]), "=f"(ph_accum_2[14]), "=f"(ph_accum_2[15]), "=f"(ph_accum_2[16]), "=f"(ph_accum_2[17]), "=f"(ph_accum_2[18]), "=f"(ph_accum_2[19]), "=f"(ph_accum_2[20]), "=f"(ph_accum_2[21]), "=f"(ph_accum_2[22]), "=f"(ph_accum_2[23]), "=f"(ph_accum_2[24]), "=f"(ph_accum_2[25]), "=f"(ph_accum_2[26]), "=f"(ph_accum_2[27]), "=f"(ph_accum_2[28]), "=f"(ph_accum_2[29]), "=f"(ph_accum_2[30]), "=f"(ph_accum_2[31])
                    : "r"(lane_addr_2));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(ph_accum_2[32]), "=f"(ph_accum_2[33]), "=f"(ph_accum_2[34]), "=f"(ph_accum_2[35]), "=f"(ph_accum_2[36]), "=f"(ph_accum_2[37]), "=f"(ph_accum_2[38]), "=f"(ph_accum_2[39]), "=f"(ph_accum_2[40]), "=f"(ph_accum_2[41]), "=f"(ph_accum_2[42]), "=f"(ph_accum_2[43]), "=f"(ph_accum_2[44]), "=f"(ph_accum_2[45]), "=f"(ph_accum_2[46]), "=f"(ph_accum_2[47]), "=f"(ph_accum_2[48]), "=f"(ph_accum_2[49]), "=f"(ph_accum_2[50]), "=f"(ph_accum_2[51]), "=f"(ph_accum_2[52]), "=f"(ph_accum_2[53]), "=f"(ph_accum_2[54]), "=f"(ph_accum_2[55]), "=f"(ph_accum_2[56]), "=f"(ph_accum_2[57]), "=f"(ph_accum_2[58]), "=f"(ph_accum_2[59]), "=f"(ph_accum_2[60]), "=f"(ph_accum_2[61]), "=f"(ph_accum_2[62]), "=f"(ph_accum_2[63])
                    : "r"(lane_addr_2 + 32));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(acc_empty_addr + (acc_epi) * 8);
                acc_epi += 1;
                if (acc_epi == 2) { acc_epi = 0; _phase_acc_full ^= 1; }
                int finished_3 = 1;
                #pragma unroll
                for (int c_2 = 0; c_2 < 16; c_2++) {
                    if (8 > c_2 * 4) {
                        {
                            float4 _v4 = make_float4(ph_accum_2[c_2 * 4 + 0], ph_accum_2[c_2 * 4 + 1], ph_accum_2[c_2 * 4 + 2], ph_accum_2[c_2 * 4 + 3]);
                            *reinterpret_cast<float4*>(partials + ((item_11 * 4 + warp) * 16 + c_2) * 128 + lane * 4) = _v4;
                        }
                    }
                }
                __threadfence();
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                if (tid == 0) {
                    uint32_t arrival_2;
                    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
                        : "=r"(arrival_2) : "l"(&counters[90 + l * 8 + tile_3]), "r"(static_cast<uint32_t>(1)) : "memory");
                    w_last[0] = ((arrival_2 == 1) ? 1 : 0);
                }
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                finished_3 = w_last[0];
                if (finished_3 != 0) {
                    __threadfence();
                    #pragma unroll
                    for (int c_3 = 0; c_3 < 16; c_3++) {
                        if (8 > c_3 * 4) {
                            {
                                unsigned _v4_81_0;
                                unsigned _v4_81_1;
                                unsigned _v4_81_2;
                                unsigned _v4_81_3;
                                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                    : "=r"(_v4_81_0), "=r"(_v4_81_1), "=r"(_v4_81_2), "=r"(_v4_81_3) : "l"((const void*)(partials + (((tile_3 * 2 * 4 + warp) * 16 + c_3) * 128 + lane * 4))) : "memory");
                                ph_part_2[0 + 0] = __uint_as_float(_v4_81_0);
                                ph_part_2[0 + 1] = __uint_as_float(_v4_81_1);
                                ph_part_2[0 + 2] = __uint_as_float(_v4_81_2);
                                ph_part_2[0 + 3] = __uint_as_float(_v4_81_3);
                            }
                            #pragma unroll
                            for (int j_9 = 0; j_9 < 4; j_9++) {
                                ph_accum_2[c_3 * 4 + j_9] = ph_part_2[j_9];
                            }
                            #pragma unroll
                            for (int s_5 = 1; s_5 < 2; s_5++) {
                                {
                                    unsigned _v4_82_0;
                                    unsigned _v4_82_1;
                                    unsigned _v4_82_2;
                                    unsigned _v4_82_3;
                                    asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                        : "=r"(_v4_82_0), "=r"(_v4_82_1), "=r"(_v4_82_2), "=r"(_v4_82_3) : "l"((const void*)(partials + ((((tile_3 * 2 + s_5) * 4 + warp) * 16 + c_3) * 128 + lane * 4))) : "memory");
                                    ph_part_2[0 + 0] = __uint_as_float(_v4_82_0);
                                    ph_part_2[0 + 1] = __uint_as_float(_v4_82_1);
                                    ph_part_2[0 + 2] = __uint_as_float(_v4_82_2);
                                    ph_part_2[0 + 3] = __uint_as_float(_v4_82_3);
                                }
                                #pragma unroll
                                for (int j_10 = 0; j_10 < 4; j_10++) {
                                    ph_accum_2[c_3 * 4 + j_10] = ph_accum_2[c_3 * 4 + j_10] + ph_part_2[j_10];
                                }
                            }
                        }
                    }
                }
                if (finished_3 != 0) {
                    #pragma unroll
                    for (int m_2 = 0; m_2 < 64; m_2++) {
                        if (8 > m_2) {
                            *(reinterpret_cast<__half*>(kb) + (m_2 * 1024 + tile_3 * 128 + tid)) = (__half)(ph_accum_2[m_2] * s_k);
                        }
                    }
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        if (warp == 4) {
            #pragma unroll 1
            for (int item_12 = cta_0; item_12 < 16; item_12 += G) {
                int load_tile_4 = item_12 / 2;
                int k_first_4 = item_12 % 2 * 10;
                #pragma unroll 1
                for (int kt_8 = 0; kt_8 < 10; kt_8++) {
                    mbarrier_wait(w_empty_addr + (w_load) * 8, _phase_w_empty);
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(w_full_addr + (w_load) * 8, 27648);
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(W_addr + w_load * 16384), "l"((&v_W)), "r"((k_first_4 + kt_8) * 128), "r"(load_tile_4 * 128), "r"(l),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(SW_addr + w_load * 2048), "l"((&v_SW)), "r"((k_first_4 + kt_8) * 16), "r"(load_tile_4 * 128), "r"(l),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(X_addr + w_load * 8192), "l"((&XQ2)), "r"((k_first_4 + kt_8) * 128), "r"(0),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(SX_addr + w_load * 1024), "l"((&SXQ2)), "r"((k_first_4 + kt_8) * 16), "r"(0),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    }
                    w_load += 1;
                    if (w_load == 6) { w_load = 0; _phase_w_empty ^= 1; }
                }
            }
        }
        if (warp == 5) {
            alignas(8) unsigned int ph_sf_rows_3[24];
            #pragma unroll 1
            for (int item_13 = cta_0; item_13 < 16; item_13 += G) {
                int acc_base_6 = (int)acc_mma * 64;
                mbarrier_wait(acc_empty_addr + (acc_mma) * 8, _phase_acc_empty);
                #pragma unroll 1
                for (int kt_9 = 0; kt_9 < 10; kt_9++) {
                    mbarrier_wait(w_full_addr + (w_mma) * 8, _phase_w_full);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_3[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_3[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_3[(0) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)(lane * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_3[4])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_3[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_3[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_3[(4) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((32 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_3[8])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_3[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_3[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_3[(8) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((64 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_3[12])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_3[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_3[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_3[(12) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((96 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_3[16])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_3[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_3[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_3[(16) + 3]))
                        : "r"(SX_addr + w_mma * 1024 + (unsigned int)(lane * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_3[20])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_3[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_3[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_3[(20) + 3]))
                        : "r"(SX_addr + w_mma * 1024 + (unsigned int)((32 + lane) * 16)));
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(lane * 16)), "r"(ph_sf_rows_3[0]), "r"(ph_sf_rows_3[4]), "r"(ph_sf_rows_3[8]), "r"(ph_sf_rows_3[12]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(lane * 16)), "r"(ph_sf_rows_3[16]), "r"(ph_sf_rows_3[20]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(512 + lane * 16)), "r"(ph_sf_rows_3[1]), "r"(ph_sf_rows_3[5]), "r"(ph_sf_rows_3[9]), "r"(ph_sf_rows_3[13]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(512 + lane * 16)), "r"(ph_sf_rows_3[17]), "r"(ph_sf_rows_3[21]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(1024 + lane * 16)), "r"(ph_sf_rows_3[2]), "r"(ph_sf_rows_3[6]), "r"(ph_sf_rows_3[10]), "r"(ph_sf_rows_3[14]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(1024 + lane * 16)), "r"(ph_sf_rows_3[18]), "r"(ph_sf_rows_3[22]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(1536 + lane * 16)), "r"(ph_sf_rows_3[3]), "r"(ph_sf_rows_3[7]), "r"(ph_sf_rows_3[11]), "r"(ph_sf_rows_3[15]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(1536 + lane * 16)), "r"(ph_sf_rows_3[19]), "r"(ph_sf_rows_3[23]), "r"(0), "r"(0) : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    int sf_col_3 = (int)w_mma * 16;
                    int init_flag_3 = ((kt_9 == 0) ? 1 : 0);
                    if (elect_sync()) {
                        mbarrier_arrive(w_empty_addr + (w_mma) * 8);
                        tcgen05_cp_32x128b_warpx4(tmem_sfa + w_mma * 16, make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 4), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 32)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 8), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 64)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 12), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 96)));
                        tcgen05_cp_32x128b_warpx4(tmem_sfb + w_mma * 16, make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 4), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 32)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 8), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 64)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 12), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 96)));
                        int _smem_desc_lo_83 = (((W_addr) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_84 = (((X_addr) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_83) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_84) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_6)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + sf_col_3 + 0, tmem_sfb + sf_col_3 + 0, ((init_flag_3) ? 0 : 1));
                        }
                        int _smem_desc_lo_85 = (((W_addr + 32) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_86 = (((X_addr + 32) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_85) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_86) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_6)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_3 + 4) + 0, tmem_sfb + (sf_col_3 + 4) + 0, 1);
                        }
                        int _smem_desc_lo_87 = (((W_addr + 64) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_88 = (((X_addr + 64) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_87) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_88) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_6)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_3 + 8) + 0, tmem_sfb + (sf_col_3 + 8) + 0, 1);
                        }
                        int _smem_desc_lo_89 = (((W_addr + 96) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_90 = (((X_addr + 96) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_89) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_90) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_6)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_3 + 12) + 0, tmem_sfb + (sf_col_3 + 12) + 0, 1);
                        }
                        tcgen05_commit(w_empty_addr + (w_mma) * 8);
                    }
                    w_mma += 1;
                    if (w_mma == 6) { w_mma = 0; _phase_w_full ^= 1; }
                }
                elect_commit(acc_full_addr + (acc_mma) * 8);
                acc_mma += 1;
                if (acc_mma == 2) { acc_mma = 0; _phase_acc_empty ^= 1; }
            }
        }
        if (warp < 4) {
            alignas(8) float ph_accum_3[64];
            alignas(8) float ph_part_3[4];
            #pragma unroll 1
            for (int item_14 = cta_0; item_14 < 16; item_14 += G) {
                int tile_4 = item_14 / 2;
                int acc_base_7 = (int)acc_epi * 64;
                int lane_addr_3 = taddr + (unsigned int)(warp * 32 << 16) + (unsigned int)acc_base_7;
                mbarrier_wait(acc_full_addr + (acc_epi) * 8, _phase_acc_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(ph_accum_3[0]), "=f"(ph_accum_3[1]), "=f"(ph_accum_3[2]), "=f"(ph_accum_3[3]), "=f"(ph_accum_3[4]), "=f"(ph_accum_3[5]), "=f"(ph_accum_3[6]), "=f"(ph_accum_3[7]), "=f"(ph_accum_3[8]), "=f"(ph_accum_3[9]), "=f"(ph_accum_3[10]), "=f"(ph_accum_3[11]), "=f"(ph_accum_3[12]), "=f"(ph_accum_3[13]), "=f"(ph_accum_3[14]), "=f"(ph_accum_3[15]), "=f"(ph_accum_3[16]), "=f"(ph_accum_3[17]), "=f"(ph_accum_3[18]), "=f"(ph_accum_3[19]), "=f"(ph_accum_3[20]), "=f"(ph_accum_3[21]), "=f"(ph_accum_3[22]), "=f"(ph_accum_3[23]), "=f"(ph_accum_3[24]), "=f"(ph_accum_3[25]), "=f"(ph_accum_3[26]), "=f"(ph_accum_3[27]), "=f"(ph_accum_3[28]), "=f"(ph_accum_3[29]), "=f"(ph_accum_3[30]), "=f"(ph_accum_3[31])
                    : "r"(lane_addr_3));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(ph_accum_3[32]), "=f"(ph_accum_3[33]), "=f"(ph_accum_3[34]), "=f"(ph_accum_3[35]), "=f"(ph_accum_3[36]), "=f"(ph_accum_3[37]), "=f"(ph_accum_3[38]), "=f"(ph_accum_3[39]), "=f"(ph_accum_3[40]), "=f"(ph_accum_3[41]), "=f"(ph_accum_3[42]), "=f"(ph_accum_3[43]), "=f"(ph_accum_3[44]), "=f"(ph_accum_3[45]), "=f"(ph_accum_3[46]), "=f"(ph_accum_3[47]), "=f"(ph_accum_3[48]), "=f"(ph_accum_3[49]), "=f"(ph_accum_3[50]), "=f"(ph_accum_3[51]), "=f"(ph_accum_3[52]), "=f"(ph_accum_3[53]), "=f"(ph_accum_3[54]), "=f"(ph_accum_3[55]), "=f"(ph_accum_3[56]), "=f"(ph_accum_3[57]), "=f"(ph_accum_3[58]), "=f"(ph_accum_3[59]), "=f"(ph_accum_3[60]), "=f"(ph_accum_3[61]), "=f"(ph_accum_3[62]), "=f"(ph_accum_3[63])
                    : "r"(lane_addr_3 + 32));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(acc_empty_addr + (acc_epi) * 8);
                acc_epi += 1;
                if (acc_epi == 2) { acc_epi = 0; _phase_acc_full ^= 1; }
                int finished_4 = 1;
                #pragma unroll
                for (int c_4 = 0; c_4 < 16; c_4++) {
                    if (8 > c_4 * 4) {
                        {
                            float4 _v4 = make_float4(ph_accum_3[c_4 * 4 + 0], ph_accum_3[c_4 * 4 + 1], ph_accum_3[c_4 * 4 + 2], ph_accum_3[c_4 * 4 + 3]);
                            *reinterpret_cast<float4*>(partials + 131072 + (((item_14 * 4 + warp) * 16 + c_4) * 128 + lane * 4)) = _v4;
                        }
                    }
                }
                __threadfence();
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                if (tid == 0) {
                    uint32_t arrival_3;
                    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
                        : "=r"(arrival_3) : "l"(&counters[130 + l * 8 + tile_4]), "r"(static_cast<uint32_t>(1)) : "memory");
                    w_last[0] = ((arrival_3 == 1) ? 1 : 0);
                }
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                finished_4 = w_last[0];
                if (finished_4 != 0) {
                    __threadfence();
                    #pragma unroll
                    for (int c_5 = 0; c_5 < 16; c_5++) {
                        if (8 > c_5 * 4) {
                            {
                                unsigned _v4_91_0;
                                unsigned _v4_91_1;
                                unsigned _v4_91_2;
                                unsigned _v4_91_3;
                                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                    : "=r"(_v4_91_0), "=r"(_v4_91_1), "=r"(_v4_91_2), "=r"(_v4_91_3) : "l"((const void*)(partials + (131072 + (((tile_4 * 2 * 4 + warp) * 16 + c_5) * 128 + lane * 4)))) : "memory");
                                ph_part_3[0 + 0] = __uint_as_float(_v4_91_0);
                                ph_part_3[0 + 1] = __uint_as_float(_v4_91_1);
                                ph_part_3[0 + 2] = __uint_as_float(_v4_91_2);
                                ph_part_3[0 + 3] = __uint_as_float(_v4_91_3);
                            }
                            #pragma unroll
                            for (int j_11 = 0; j_11 < 4; j_11++) {
                                ph_accum_3[c_5 * 4 + j_11] = ph_part_3[j_11];
                            }
                            #pragma unroll
                            for (int s_6 = 1; s_6 < 2; s_6++) {
                                {
                                    unsigned _v4_92_0;
                                    unsigned _v4_92_1;
                                    unsigned _v4_92_2;
                                    unsigned _v4_92_3;
                                    asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                        : "=r"(_v4_92_0), "=r"(_v4_92_1), "=r"(_v4_92_2), "=r"(_v4_92_3) : "l"((const void*)(partials + (131072 + ((((tile_4 * 2 + s_6) * 4 + warp) * 16 + c_5) * 128 + lane * 4)))) : "memory");
                                    ph_part_3[0 + 0] = __uint_as_float(_v4_92_0);
                                    ph_part_3[0 + 1] = __uint_as_float(_v4_92_1);
                                    ph_part_3[0 + 2] = __uint_as_float(_v4_92_2);
                                    ph_part_3[0 + 3] = __uint_as_float(_v4_92_3);
                                }
                                #pragma unroll
                                for (int j_12 = 0; j_12 < 4; j_12++) {
                                    ph_accum_3[c_5 * 4 + j_12] = ph_accum_3[c_5 * 4 + j_12] + ph_part_3[j_12];
                                }
                            }
                        }
                    }
                }
                if (finished_4 != 0) {
                    #pragma unroll
                    for (int m_3 = 0; m_3 < 64; m_3++) {
                        if (8 > m_3) {
                            *(reinterpret_cast<__half*>(vb) + (m_3 * 1024 + tile_4 * 128 + tid)) = (__half)(ph_accum_3[m_3] * s_v);
                        }
                    }
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        if (warp == 4) {
            #pragma unroll 1
            for (int item_15 = cta_1; item_15 < 16; item_15 += G) {
                int load_tile_5 = item_15 / 2;
                int k_first_5 = item_15 % 2 * 10;
                #pragma unroll 1
                for (int kt_10 = 0; kt_10 < 10; kt_10++) {
                    mbarrier_wait(w_empty_addr + (w_load) * 8, _phase_w_empty);
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(w_full_addr + (w_load) * 8, 27648);
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(W_addr + w_load * 16384), "l"((&k_W)), "r"((k_first_5 + kt_10) * 128), "r"(load_tile_5 * 128), "r"(l),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(SW_addr + w_load * 2048), "l"((&k_SW)), "r"((k_first_5 + kt_10) * 16), "r"(load_tile_5 * 128), "r"(l),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(X_addr + w_load * 8192), "l"((&XDK)), "r"((k_first_5 + kt_10) * 128), "r"(0),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(SX_addr + w_load * 1024), "l"((&SXDK)), "r"((k_first_5 + kt_10) * 16), "r"(0),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    }
                    w_load += 1;
                    if (w_load == 6) { w_load = 0; _phase_w_empty ^= 1; }
                }
            }
        }
        if (warp == 5) {
            alignas(8) unsigned int ph_sf_rows_4[24];
            #pragma unroll 1
            for (int item_16 = cta_1; item_16 < 16; item_16 += G) {
                int acc_base_8 = (int)acc_mma * 64;
                mbarrier_wait(acc_empty_addr + (acc_mma) * 8, _phase_acc_empty);
                #pragma unroll 1
                for (int kt_11 = 0; kt_11 < 10; kt_11++) {
                    mbarrier_wait(w_full_addr + (w_mma) * 8, _phase_w_full);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_4[0])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_4[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_4[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_4[(0) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)(lane * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_4[4])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_4[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_4[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_4[(4) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((32 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_4[8])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_4[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_4[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_4[(8) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((64 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_4[12])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_4[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_4[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_4[(12) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((96 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_4[16])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_4[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_4[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_4[(16) + 3]))
                        : "r"(SX_addr + w_mma * 1024 + (unsigned int)(lane * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_4[20])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_4[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_4[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_4[(20) + 3]))
                        : "r"(SX_addr + w_mma * 1024 + (unsigned int)((32 + lane) * 16)));
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(lane * 16)), "r"(ph_sf_rows_4[0]), "r"(ph_sf_rows_4[4]), "r"(ph_sf_rows_4[8]), "r"(ph_sf_rows_4[12]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(lane * 16)), "r"(ph_sf_rows_4[16]), "r"(ph_sf_rows_4[20]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(512 + lane * 16)), "r"(ph_sf_rows_4[1]), "r"(ph_sf_rows_4[5]), "r"(ph_sf_rows_4[9]), "r"(ph_sf_rows_4[13]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(512 + lane * 16)), "r"(ph_sf_rows_4[17]), "r"(ph_sf_rows_4[21]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(1024 + lane * 16)), "r"(ph_sf_rows_4[2]), "r"(ph_sf_rows_4[6]), "r"(ph_sf_rows_4[10]), "r"(ph_sf_rows_4[14]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(1024 + lane * 16)), "r"(ph_sf_rows_4[18]), "r"(ph_sf_rows_4[22]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(1536 + lane * 16)), "r"(ph_sf_rows_4[3]), "r"(ph_sf_rows_4[7]), "r"(ph_sf_rows_4[11]), "r"(ph_sf_rows_4[15]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(1536 + lane * 16)), "r"(ph_sf_rows_4[19]), "r"(ph_sf_rows_4[23]), "r"(0), "r"(0) : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    int sf_col_4 = (int)w_mma * 16;
                    int init_flag_4 = ((kt_11 == 0) ? 1 : 0);
                    if (elect_sync()) {
                        mbarrier_arrive(w_empty_addr + (w_mma) * 8);
                        tcgen05_cp_32x128b_warpx4(tmem_sfa + w_mma * 16, make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 4), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 32)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 8), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 64)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 12), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 96)));
                        tcgen05_cp_32x128b_warpx4(tmem_sfb + w_mma * 16, make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 4), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 32)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 8), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 64)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 12), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 96)));
                        int _smem_desc_lo_93 = (((W_addr) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_94 = (((X_addr) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_93) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_94) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_8)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + sf_col_4 + 0, tmem_sfb + sf_col_4 + 0, ((init_flag_4) ? 0 : 1));
                        }
                        int _smem_desc_lo_95 = (((W_addr + 32) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_96 = (((X_addr + 32) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_95) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_96) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_8)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_4 + 4) + 0, tmem_sfb + (sf_col_4 + 4) + 0, 1);
                        }
                        int _smem_desc_lo_97 = (((W_addr + 64) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_98 = (((X_addr + 64) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_97) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_98) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_8)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_4 + 8) + 0, tmem_sfb + (sf_col_4 + 8) + 0, 1);
                        }
                        int _smem_desc_lo_99 = (((W_addr + 96) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_100 = (((X_addr + 96) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_99) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_100) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_8)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_4 + 12) + 0, tmem_sfb + (sf_col_4 + 12) + 0, 1);
                        }
                        tcgen05_commit(w_empty_addr + (w_mma) * 8);
                    }
                    w_mma += 1;
                    if (w_mma == 6) { w_mma = 0; _phase_w_full ^= 1; }
                }
                elect_commit(acc_full_addr + (acc_mma) * 8);
                acc_mma += 1;
                if (acc_mma == 2) { acc_mma = 0; _phase_acc_empty ^= 1; }
            }
        }
        if (warp < 4) {
            alignas(8) float ph_accum_4[64];
            alignas(8) float ph_part_4[4];
            #pragma unroll 1
            for (int item_17 = cta_1; item_17 < 16; item_17 += G) {
                int tile_5 = item_17 / 2;
                int acc_base_9 = (int)acc_epi * 64;
                int lane_addr_4 = taddr + (unsigned int)(warp * 32 << 16) + (unsigned int)acc_base_9;
                mbarrier_wait(acc_full_addr + (acc_epi) * 8, _phase_acc_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(ph_accum_4[0]), "=f"(ph_accum_4[1]), "=f"(ph_accum_4[2]), "=f"(ph_accum_4[3]), "=f"(ph_accum_4[4]), "=f"(ph_accum_4[5]), "=f"(ph_accum_4[6]), "=f"(ph_accum_4[7]), "=f"(ph_accum_4[8]), "=f"(ph_accum_4[9]), "=f"(ph_accum_4[10]), "=f"(ph_accum_4[11]), "=f"(ph_accum_4[12]), "=f"(ph_accum_4[13]), "=f"(ph_accum_4[14]), "=f"(ph_accum_4[15]), "=f"(ph_accum_4[16]), "=f"(ph_accum_4[17]), "=f"(ph_accum_4[18]), "=f"(ph_accum_4[19]), "=f"(ph_accum_4[20]), "=f"(ph_accum_4[21]), "=f"(ph_accum_4[22]), "=f"(ph_accum_4[23]), "=f"(ph_accum_4[24]), "=f"(ph_accum_4[25]), "=f"(ph_accum_4[26]), "=f"(ph_accum_4[27]), "=f"(ph_accum_4[28]), "=f"(ph_accum_4[29]), "=f"(ph_accum_4[30]), "=f"(ph_accum_4[31])
                    : "r"(lane_addr_4));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(ph_accum_4[32]), "=f"(ph_accum_4[33]), "=f"(ph_accum_4[34]), "=f"(ph_accum_4[35]), "=f"(ph_accum_4[36]), "=f"(ph_accum_4[37]), "=f"(ph_accum_4[38]), "=f"(ph_accum_4[39]), "=f"(ph_accum_4[40]), "=f"(ph_accum_4[41]), "=f"(ph_accum_4[42]), "=f"(ph_accum_4[43]), "=f"(ph_accum_4[44]), "=f"(ph_accum_4[45]), "=f"(ph_accum_4[46]), "=f"(ph_accum_4[47]), "=f"(ph_accum_4[48]), "=f"(ph_accum_4[49]), "=f"(ph_accum_4[50]), "=f"(ph_accum_4[51]), "=f"(ph_accum_4[52]), "=f"(ph_accum_4[53]), "=f"(ph_accum_4[54]), "=f"(ph_accum_4[55]), "=f"(ph_accum_4[56]), "=f"(ph_accum_4[57]), "=f"(ph_accum_4[58]), "=f"(ph_accum_4[59]), "=f"(ph_accum_4[60]), "=f"(ph_accum_4[61]), "=f"(ph_accum_4[62]), "=f"(ph_accum_4[63])
                    : "r"(lane_addr_4 + 32));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(acc_empty_addr + (acc_epi) * 8);
                acc_epi += 1;
                if (acc_epi == 2) { acc_epi = 0; _phase_acc_full ^= 1; }
                int finished_5 = 1;
                #pragma unroll
                for (int c_6 = 0; c_6 < 16; c_6++) {
                    if (delta_rows > c_6 * 4) {
                        {
                            float4 _v4 = make_float4(ph_accum_4[c_6 * 4 + 0], ph_accum_4[c_6 * 4 + 1], ph_accum_4[c_6 * 4 + 2], ph_accum_4[c_6 * 4 + 3]);
                            *reinterpret_cast<float4*>(partials + 262144 + (((item_17 * 4 + warp) * 16 + c_6) * 128 + lane * 4)) = _v4;
                        }
                    }
                }
                __threadfence();
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                if (tid == 0) {
                    uint32_t arrival_4;
                    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
                        : "=r"(arrival_4) : "l"(&counters[170 + l * 8 + tile_5]), "r"(static_cast<uint32_t>(1)) : "memory");
                    w_last[0] = ((arrival_4 == 1) ? 1 : 0);
                }
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                finished_5 = w_last[0];
                if (finished_5 != 0) {
                    __threadfence();
                    #pragma unroll
                    for (int c_7 = 0; c_7 < 16; c_7++) {
                        if (delta_rows > c_7 * 4) {
                            {
                                unsigned _v4_101_0;
                                unsigned _v4_101_1;
                                unsigned _v4_101_2;
                                unsigned _v4_101_3;
                                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                    : "=r"(_v4_101_0), "=r"(_v4_101_1), "=r"(_v4_101_2), "=r"(_v4_101_3) : "l"((const void*)(partials + (262144 + (((tile_5 * 2 * 4 + warp) * 16 + c_7) * 128 + lane * 4)))) : "memory");
                                ph_part_4[0 + 0] = __uint_as_float(_v4_101_0);
                                ph_part_4[0 + 1] = __uint_as_float(_v4_101_1);
                                ph_part_4[0 + 2] = __uint_as_float(_v4_101_2);
                                ph_part_4[0 + 3] = __uint_as_float(_v4_101_3);
                            }
                            #pragma unroll
                            for (int j_13 = 0; j_13 < 4; j_13++) {
                                ph_accum_4[c_7 * 4 + j_13] = ph_part_4[j_13];
                            }
                            #pragma unroll
                            for (int s_7 = 1; s_7 < 2; s_7++) {
                                {
                                    unsigned _v4_102_0;
                                    unsigned _v4_102_1;
                                    unsigned _v4_102_2;
                                    unsigned _v4_102_3;
                                    asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                        : "=r"(_v4_102_0), "=r"(_v4_102_1), "=r"(_v4_102_2), "=r"(_v4_102_3) : "l"((const void*)(partials + (262144 + ((((tile_5 * 2 + s_7) * 4 + warp) * 16 + c_7) * 128 + lane * 4)))) : "memory");
                                    ph_part_4[0 + 0] = __uint_as_float(_v4_102_0);
                                    ph_part_4[0 + 1] = __uint_as_float(_v4_102_1);
                                    ph_part_4[0 + 2] = __uint_as_float(_v4_102_2);
                                    ph_part_4[0 + 3] = __uint_as_float(_v4_102_3);
                                }
                                #pragma unroll
                                for (int j_14 = 0; j_14 < 4; j_14++) {
                                    ph_accum_4[c_7 * 4 + j_14] = ph_accum_4[c_7 * 4 + j_14] + ph_part_4[j_14];
                                }
                            }
                        }
                    }
                }
                if (finished_5 != 0) {
                    #pragma unroll
                    for (int m_4 = 0; m_4 < 64; m_4++) {
                        if (delta_rows > m_4) {
                            *(reinterpret_cast<__half*>(kd) + (m_4 * 1024 + tile_5 * 128 + tid)) = (__half)(ph_accum_4[m_4] * s_k);
                        }
                    }
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        if (warp == 4) {
            #pragma unroll 1
            for (int item_18 = cta_2; item_18 < 16; item_18 += G) {
                int load_tile_6 = item_18 / 2;
                int k_first_6 = item_18 % 2 * 10;
                #pragma unroll 1
                for (int kt_12 = 0; kt_12 < 10; kt_12++) {
                    mbarrier_wait(w_empty_addr + (w_load) * 8, _phase_w_empty);
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(w_full_addr + (w_load) * 8, 27648);
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(W_addr + w_load * 16384), "l"((&v_W)), "r"((k_first_6 + kt_12) * 128), "r"(load_tile_6 * 128), "r"(l),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(SW_addr + w_load * 2048), "l"((&v_SW)), "r"((k_first_6 + kt_12) * 16), "r"(load_tile_6 * 128), "r"(l),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(X_addr + w_load * 8192), "l"((&XDV)), "r"((k_first_6 + kt_12) * 128), "r"(0),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(SX_addr + w_load * 1024), "l"((&SXDV)), "r"((k_first_6 + kt_12) * 16), "r"(0),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    }
                    w_load += 1;
                    if (w_load == 6) { w_load = 0; _phase_w_empty ^= 1; }
                }
            }
        }
        if (warp == 5) {
            alignas(8) unsigned int ph_sf_rows_5[24];
            #pragma unroll 1
            for (int item_19 = cta_2; item_19 < 16; item_19 += G) {
                int acc_base_10 = (int)acc_mma * 64;
                mbarrier_wait(acc_empty_addr + (acc_mma) * 8, _phase_acc_empty);
                #pragma unroll 1
                for (int kt_13 = 0; kt_13 < 10; kt_13++) {
                    mbarrier_wait(w_full_addr + (w_mma) * 8, _phase_w_full);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_5[0])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_5[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_5[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_5[(0) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)(lane * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_5[4])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_5[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_5[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_5[(4) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((32 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_5[8])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_5[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_5[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_5[(8) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((64 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_5[12])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_5[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_5[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_5[(12) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((96 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_5[16])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_5[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_5[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_5[(16) + 3]))
                        : "r"(SX_addr + w_mma * 1024 + (unsigned int)(lane * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_5[20])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_5[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_5[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_5[(20) + 3]))
                        : "r"(SX_addr + w_mma * 1024 + (unsigned int)((32 + lane) * 16)));
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(lane * 16)), "r"(ph_sf_rows_5[0]), "r"(ph_sf_rows_5[4]), "r"(ph_sf_rows_5[8]), "r"(ph_sf_rows_5[12]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(lane * 16)), "r"(ph_sf_rows_5[16]), "r"(ph_sf_rows_5[20]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(512 + lane * 16)), "r"(ph_sf_rows_5[1]), "r"(ph_sf_rows_5[5]), "r"(ph_sf_rows_5[9]), "r"(ph_sf_rows_5[13]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(512 + lane * 16)), "r"(ph_sf_rows_5[17]), "r"(ph_sf_rows_5[21]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(1024 + lane * 16)), "r"(ph_sf_rows_5[2]), "r"(ph_sf_rows_5[6]), "r"(ph_sf_rows_5[10]), "r"(ph_sf_rows_5[14]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(1024 + lane * 16)), "r"(ph_sf_rows_5[18]), "r"(ph_sf_rows_5[22]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(1536 + lane * 16)), "r"(ph_sf_rows_5[3]), "r"(ph_sf_rows_5[7]), "r"(ph_sf_rows_5[11]), "r"(ph_sf_rows_5[15]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(1536 + lane * 16)), "r"(ph_sf_rows_5[19]), "r"(ph_sf_rows_5[23]), "r"(0), "r"(0) : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    int sf_col_5 = (int)w_mma * 16;
                    int init_flag_5 = ((kt_13 == 0) ? 1 : 0);
                    if (elect_sync()) {
                        mbarrier_arrive(w_empty_addr + (w_mma) * 8);
                        tcgen05_cp_32x128b_warpx4(tmem_sfa + w_mma * 16, make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 4), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 32)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 8), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 64)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 12), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 96)));
                        tcgen05_cp_32x128b_warpx4(tmem_sfb + w_mma * 16, make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 4), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 32)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 8), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 64)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 12), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 96)));
                        int _smem_desc_lo_103 = (((W_addr) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_104 = (((X_addr) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_103) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_104) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_10)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + sf_col_5 + 0, tmem_sfb + sf_col_5 + 0, ((init_flag_5) ? 0 : 1));
                        }
                        int _smem_desc_lo_105 = (((W_addr + 32) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_106 = (((X_addr + 32) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_105) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_106) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_10)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_5 + 4) + 0, tmem_sfb + (sf_col_5 + 4) + 0, 1);
                        }
                        int _smem_desc_lo_107 = (((W_addr + 64) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_108 = (((X_addr + 64) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_107) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_108) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_10)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_5 + 8) + 0, tmem_sfb + (sf_col_5 + 8) + 0, 1);
                        }
                        int _smem_desc_lo_109 = (((W_addr + 96) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_110 = (((X_addr + 96) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_109) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_110) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_10)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_5 + 12) + 0, tmem_sfb + (sf_col_5 + 12) + 0, 1);
                        }
                        tcgen05_commit(w_empty_addr + (w_mma) * 8);
                    }
                    w_mma += 1;
                    if (w_mma == 6) { w_mma = 0; _phase_w_full ^= 1; }
                }
                elect_commit(acc_full_addr + (acc_mma) * 8);
                acc_mma += 1;
                if (acc_mma == 2) { acc_mma = 0; _phase_acc_empty ^= 1; }
            }
        }
        if (warp < 4) {
            alignas(8) float ph_accum_5[64];
            alignas(8) float ph_part_5[4];
            #pragma unroll 1
            for (int item_20 = cta_2; item_20 < 16; item_20 += G) {
                int tile_6 = item_20 / 2;
                int acc_base_11 = (int)acc_epi * 64;
                int lane_addr_5 = taddr + (unsigned int)(warp * 32 << 16) + (unsigned int)acc_base_11;
                mbarrier_wait(acc_full_addr + (acc_epi) * 8, _phase_acc_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(ph_accum_5[0]), "=f"(ph_accum_5[1]), "=f"(ph_accum_5[2]), "=f"(ph_accum_5[3]), "=f"(ph_accum_5[4]), "=f"(ph_accum_5[5]), "=f"(ph_accum_5[6]), "=f"(ph_accum_5[7]), "=f"(ph_accum_5[8]), "=f"(ph_accum_5[9]), "=f"(ph_accum_5[10]), "=f"(ph_accum_5[11]), "=f"(ph_accum_5[12]), "=f"(ph_accum_5[13]), "=f"(ph_accum_5[14]), "=f"(ph_accum_5[15]), "=f"(ph_accum_5[16]), "=f"(ph_accum_5[17]), "=f"(ph_accum_5[18]), "=f"(ph_accum_5[19]), "=f"(ph_accum_5[20]), "=f"(ph_accum_5[21]), "=f"(ph_accum_5[22]), "=f"(ph_accum_5[23]), "=f"(ph_accum_5[24]), "=f"(ph_accum_5[25]), "=f"(ph_accum_5[26]), "=f"(ph_accum_5[27]), "=f"(ph_accum_5[28]), "=f"(ph_accum_5[29]), "=f"(ph_accum_5[30]), "=f"(ph_accum_5[31])
                    : "r"(lane_addr_5));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(ph_accum_5[32]), "=f"(ph_accum_5[33]), "=f"(ph_accum_5[34]), "=f"(ph_accum_5[35]), "=f"(ph_accum_5[36]), "=f"(ph_accum_5[37]), "=f"(ph_accum_5[38]), "=f"(ph_accum_5[39]), "=f"(ph_accum_5[40]), "=f"(ph_accum_5[41]), "=f"(ph_accum_5[42]), "=f"(ph_accum_5[43]), "=f"(ph_accum_5[44]), "=f"(ph_accum_5[45]), "=f"(ph_accum_5[46]), "=f"(ph_accum_5[47]), "=f"(ph_accum_5[48]), "=f"(ph_accum_5[49]), "=f"(ph_accum_5[50]), "=f"(ph_accum_5[51]), "=f"(ph_accum_5[52]), "=f"(ph_accum_5[53]), "=f"(ph_accum_5[54]), "=f"(ph_accum_5[55]), "=f"(ph_accum_5[56]), "=f"(ph_accum_5[57]), "=f"(ph_accum_5[58]), "=f"(ph_accum_5[59]), "=f"(ph_accum_5[60]), "=f"(ph_accum_5[61]), "=f"(ph_accum_5[62]), "=f"(ph_accum_5[63])
                    : "r"(lane_addr_5 + 32));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(acc_empty_addr + (acc_epi) * 8);
                acc_epi += 1;
                if (acc_epi == 2) { acc_epi = 0; _phase_acc_full ^= 1; }
                int finished_6 = 1;
                #pragma unroll
                for (int c_8 = 0; c_8 < 16; c_8++) {
                    if (delta_rows > c_8 * 4) {
                        {
                            float4 _v4 = make_float4(ph_accum_5[c_8 * 4 + 0], ph_accum_5[c_8 * 4 + 1], ph_accum_5[c_8 * 4 + 2], ph_accum_5[c_8 * 4 + 3]);
                            *reinterpret_cast<float4*>(partials + 393216 + (((item_20 * 4 + warp) * 16 + c_8) * 128 + lane * 4)) = _v4;
                        }
                    }
                }
                __threadfence();
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                if (tid == 0) {
                    uint32_t arrival_5;
                    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
                        : "=r"(arrival_5) : "l"(&counters[210 + l * 8 + tile_6]), "r"(static_cast<uint32_t>(1)) : "memory");
                    w_last[0] = ((arrival_5 == 1) ? 1 : 0);
                }
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                finished_6 = w_last[0];
                if (finished_6 != 0) {
                    __threadfence();
                    #pragma unroll
                    for (int c_9 = 0; c_9 < 16; c_9++) {
                        if (delta_rows > c_9 * 4) {
                            {
                                unsigned _v4_111_0;
                                unsigned _v4_111_1;
                                unsigned _v4_111_2;
                                unsigned _v4_111_3;
                                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                    : "=r"(_v4_111_0), "=r"(_v4_111_1), "=r"(_v4_111_2), "=r"(_v4_111_3) : "l"((const void*)(partials + (393216 + (((tile_6 * 2 * 4 + warp) * 16 + c_9) * 128 + lane * 4)))) : "memory");
                                ph_part_5[0 + 0] = __uint_as_float(_v4_111_0);
                                ph_part_5[0 + 1] = __uint_as_float(_v4_111_1);
                                ph_part_5[0 + 2] = __uint_as_float(_v4_111_2);
                                ph_part_5[0 + 3] = __uint_as_float(_v4_111_3);
                            }
                            #pragma unroll
                            for (int j_15 = 0; j_15 < 4; j_15++) {
                                ph_accum_5[c_9 * 4 + j_15] = ph_part_5[j_15];
                            }
                            #pragma unroll
                            for (int s_8 = 1; s_8 < 2; s_8++) {
                                {
                                    unsigned _v4_112_0;
                                    unsigned _v4_112_1;
                                    unsigned _v4_112_2;
                                    unsigned _v4_112_3;
                                    asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                        : "=r"(_v4_112_0), "=r"(_v4_112_1), "=r"(_v4_112_2), "=r"(_v4_112_3) : "l"((const void*)(partials + (393216 + ((((tile_6 * 2 + s_8) * 4 + warp) * 16 + c_9) * 128 + lane * 4)))) : "memory");
                                    ph_part_5[0 + 0] = __uint_as_float(_v4_112_0);
                                    ph_part_5[0 + 1] = __uint_as_float(_v4_112_1);
                                    ph_part_5[0 + 2] = __uint_as_float(_v4_112_2);
                                    ph_part_5[0 + 3] = __uint_as_float(_v4_112_3);
                                }
                                #pragma unroll
                                for (int j_16 = 0; j_16 < 4; j_16++) {
                                    ph_accum_5[c_9 * 4 + j_16] = ph_accum_5[c_9 * 4 + j_16] + ph_part_5[j_16];
                                }
                            }
                        }
                    }
                }
                if (finished_6 != 0) {
                    #pragma unroll
                    for (int m_5 = 0; m_5 < 64; m_5++) {
                        if (delta_rows > m_5) {
                            *(reinterpret_cast<__half*>(vd) + (m_5 * 1024 + tile_6 * 128 + tid)) = (__half)(ph_accum_5[m_5] * s_v);
                        }
                    }
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        __syncthreads();
        if (warp == 4) {
            if (elect_sync()) {
                asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(bar) + (15 + l))), "r"(static_cast<unsigned int>(1)) : "memory");
                unsigned int _arrived_5_first;
                asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_5_first) : "l"(bar + (15 + l)) : "memory");
                unsigned int _arrived_5 = _arrived_5_first;
                while (static_cast<unsigned int>(_arrived_5 - static_cast<unsigned int>((unsigned int)num_bids)) >= static_cast<unsigned int>(2147483648u)) {
                    asm volatile("nanosleep.u32 %0;" :: "r"(16));
                    unsigned int _arrived_5_next;
                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_5_next) : "l"(bar + (15 + l)) : "memory");
                    _arrived_5 = _arrived_5_next;
                }
                asm volatile("fence.acquire.gpu;" ::: "memory");
            }
        }
        __syncthreads();
        if (warp < 2) {
            int committed = base_len[0];
            int delta_rows_0 = accepted_count[0];
            if (delta_rows_0 > 16) {
                delta_rows_0 = 16;
            }
            int ring_lo = committed - 2048;
            if (ring_lo < 0) {
                ring_lo = 0;
            }
            int ring_hi = committed - delta_rows_0;
            int extra_keys = 8 + delta_rows_0;
            int split_len = ((ring_hi - ring_lo + 4) / 5 + 31) / 32 * 32;
            if (split_len < 32) {
                split_len = 32;
            }
            int filled_splits = (ring_hi - ring_lo + split_len - 1) / split_len;
            if (filled_splits < 1) {
                filled_splits = 1;
            }
            alignas(8) float o_acc[64];
            alignas(8) float scores[16];
            alignas(8) unsigned int p_frag[16];
            alignas(8) unsigned int q_frag[8];
            alignas(8) unsigned int k_frag[8];
            alignas(8) unsigned int v_frag[4];
            alignas(8) float stat[4];
            alignas(8) float row_max[2];
            alignas(8) float rescale[2];
            int q_row = warp * 16 + lane % 16;
            int lane_hi = lane / 16;
            int k_key = lane / 16 * 8 + lane % 8;
            int k_hi = lane / 8 % 2;
            int v_key = lane / 8 % 2 * 8 + lane % 8;
            int chunk_1 = lane % 16;
            #pragma unroll 1
            for (int item_21 = bid; item_21 < 40; item_21 += G) {
                int split = item_21 % 5;
                int head = item_21 / 5;
                int key_lo = ring_lo + split * split_len;
                int key_hi = ((key_lo + split_len) < (ring_hi) ? (key_lo + split_len) : (ring_hi));
                int extra_blocks = ((split == 0) ? 1 : 0);
                int n_blocks = extra_blocks;
                if (key_hi > key_lo) {
                    n_blocks = extra_blocks + (key_hi - key_lo + 31) / 32;
                }
                alignas(8) unsigned int lq_wn[4];
                alignas(8) float lq_w[8];
                {
                    uint4 _uv4_113 = *reinterpret_cast<const uint4*>(q_norm + l * 64 + chunk_1 * 4);
                    lq_wn[0 + 0] = _uv4_113.x;
                    lq_wn[0 + 1] = _uv4_113.y;
                    lq_wn[0 + 2] = _uv4_113.z;
                    lq_wn[0 + 3] = _uv4_113.w;
                }
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    asm volatile(
                        "{\n\t"
                        ".reg .b16 h_lo, h_hi;\n\t"
                        ".reg .b32 f_lo, f_hi;\n\t"
                        "mov.b32 {h_lo, h_hi}, %1;\n\t"
                        "cvt.f32.f16 f_lo, h_lo;\n\t"
                        "cvt.f32.f16 f_hi, h_hi;\n\t"
                        "mov.b64 %0, {f_lo, f_hi};\n\t"
                        "}\n"
                        : "=l"(*reinterpret_cast<unsigned long long*>(&lq_w[_pair * 2]))
                        : "r"(lq_wn[_pair]));
                }
                #pragma unroll 1
                for (int lq_i = 0; lq_i < 8; lq_i++) {
                    int lq_row = warp * 16 + 2 * lq_i + lane / 16;
                    int lq_t = lq_row / 4;
                    int lq_head = head * 4 + lq_row % 4;
                    alignas(8) unsigned int lq_words[4];
                    {
                        uint4 _uv4_114 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(q) + lq_t * 2048 + lq_head * 64 + chunk_1 * 4);
                        lq_words[0 + 0] = _uv4_114.x;
                        lq_words[0 + 1] = _uv4_114.y;
                        lq_words[0 + 2] = _uv4_114.z;
                        lq_words[0 + 3] = _uv4_114.w;
                    }
                    alignas(8) float nr_vals[8];
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            ".reg .b16 h_lo, h_hi;\n\t"
                            ".reg .b32 f_lo, f_hi;\n\t"
                            "mov.b32 {h_lo, h_hi}, %1;\n\t"
                            "cvt.f32.f16 f_lo, h_lo;\n\t"
                            "cvt.f32.f16 f_hi, h_hi;\n\t"
                            "mov.b64 %0, {f_lo, f_hi};\n\t"
                            "}\n"
                            : "=l"(*reinterpret_cast<unsigned long long*>(&nr_vals[_pair * 2]))
                            : "r"(lq_words[_pair]));
                    }
                    float nr_ss = 0.0f;
                    #pragma unroll
                    for (int nr_i = 0; nr_i < 8; nr_i++) {
                        nr_ss = __fmaf_rn(nr_vals[nr_i], nr_vals[nr_i], nr_ss);
                    }
                    #pragma unroll
                    for (int nr_bfly = 0; nr_bfly < 4; nr_bfly++) {
                        float _shfl_xor_sync_115 = __shfl_xor_sync(0xFFFFFFFF, nr_ss, 8 >> nr_bfly);
                        nr_ss += _shfl_xor_sync_115;
                    }
                    float _fdiv_116 = __fdiv_rn(nr_ss, 128.0f);
                    float nr_rms;
                    asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(nr_rms) : "f"(_fdiv_116 + 1e-06f));
                    #pragma unroll
                    for (int nr_j = 0; nr_j < 8; nr_j++) {
                        float _fdiv_117 = __fdiv_rn(nr_vals[nr_j], nr_rms);
                        nr_vals[nr_j] = _fdiv_117;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __half2 _h2 = __float22half2_rn(make_float2(nr_vals[_lp*2 + 0], nr_vals[_lp*2+1 + 0]));
                        lq_words[_lp] = *(uint32_t*)&_h2;
                    }
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            ".reg .b16 h_lo, h_hi;\n\t"
                            ".reg .b32 f_lo, f_hi;\n\t"
                            "mov.b32 {h_lo, h_hi}, %1;\n\t"
                            "cvt.f32.f16 f_lo, h_lo;\n\t"
                            "cvt.f32.f16 f_hi, h_hi;\n\t"
                            "mov.b64 %0, {f_lo, f_hi};\n\t"
                            "}\n"
                            : "=l"(*reinterpret_cast<unsigned long long*>(&nr_vals[_pair * 2]))
                            : "r"(lq_words[_pair]));
                    }
                    #pragma unroll
                    for (int nr_m = 0; nr_m < 8; nr_m++) {
                        nr_vals[nr_m] = mul_f32_rn_noftz(nr_vals[nr_m], lq_w[nr_m]);
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __half2 _h2 = __float22half2_rn(make_float2(nr_vals[_lp*2 + 0], nr_vals[_lp*2+1 + 0]));
                        lq_words[_lp] = *(uint32_t*)&_h2;
                    }
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            ".reg .b16 h_lo, h_hi;\n\t"
                            ".reg .b32 f_lo, f_hi;\n\t"
                            "mov.b32 {h_lo, h_hi}, %1;\n\t"
                            "cvt.f32.f16 f_lo, h_lo;\n\t"
                            "cvt.f32.f16 f_hi, h_hi;\n\t"
                            "mov.b64 %0, {f_lo, f_hi};\n\t"
                            "}\n"
                            : "=l"(*reinterpret_cast<unsigned long long*>(&nr_vals[_pair * 2]))
                            : "r"(lq_words[_pair]));
                    }
                    alignas(8) float nr_rot[16];
                    #pragma unroll
                    for (int nr_q = 0; nr_q < 4; nr_q++) {
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(rope_draft + (committed + lq_t) * 128 + nr_q / 2 * 64 + (lane & 7) * 8 + nr_q % 2 * 4);
                            nr_rot[nr_q * 4 + 0] = _v4.x;
                            nr_rot[nr_q * 4 + 1] = _v4.y;
                            nr_rot[nr_q * 4 + 2] = _v4.z;
                            nr_rot[nr_q * 4 + 3] = _v4.w;
                        }
                    }
                    float nr_sign = ((lane % 16 < 8) ? -1.0f : 1.0f);
                    #pragma unroll
                    for (int nr_k = 0; nr_k < 8; nr_k++) {
                        float nr_partner = __shfl_xor_sync(0xFFFFFFFF, nr_vals[nr_k], 8);
                        float _add_119;
                        asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_119) : "f"(mul_f32_rn_noftz(nr_vals[nr_k], nr_rot[nr_k])), "f"(nr_sign * mul_f32_rn_noftz(nr_partner, nr_rot[8 + nr_k])));
                        nr_vals[nr_k] = _add_119;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 4; _lp++) {
                        __half2 _h2 = __float22half2_rn(make_float2(nr_vals[_lp*2 + 0], nr_vals[_lp*2+1 + 0]));
                        lq_words[_lp] = *(uint32_t*)&_h2;
                    }
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(da_q_tile_addr + (unsigned int)(lq_row * 256) + (unsigned int)(chunk_1 * 16 ^ (lq_row & 7) << 4)), "r"(lq_words[0]), "r"(lq_words[1]), "r"(lq_words[2]), "r"(lq_words[3]) : "memory");
                }
                #pragma unroll
                for (int zi = 0; zi < 64; zi++) {
                    o_acc[zi] = 0.0f;
                }
                stat[0] = -CUDART_INF_F;
                stat[1] = 0.0f;
                stat[2] = -CUDART_INF_F;
                stat[3] = 0.0f;
                #pragma unroll 1
                for (int phase = 0; phase < n_blocks + 1; phase++) {
                    if (phase < n_blocks) {
                        if (phase < extra_blocks) {
                            alignas(8) unsigned int fe_wn[4];
                            alignas(8) float fe_w[8];
                            {
                                uint4 _uv4_120 = *reinterpret_cast<const uint4*>(k_norm + l * 64 + chunk_1 * 4);
                                fe_wn[0 + 0] = _uv4_120.x;
                                fe_wn[0 + 1] = _uv4_120.y;
                                fe_wn[0 + 2] = _uv4_120.z;
                                fe_wn[0 + 3] = _uv4_120.w;
                            }
                            #pragma unroll
                            for (int _pair = 0; _pair < 4; _pair++) {
                                asm volatile(
                                    "{\n\t"
                                    ".reg .b16 h_lo, h_hi;\n\t"
                                    ".reg .b32 f_lo, f_hi;\n\t"
                                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                                    "}\n"
                                    : "=l"(*reinterpret_cast<unsigned long long*>(&fe_w[_pair * 2]))
                                    : "r"(fe_wn[_pair]));
                            }
                            #pragma unroll 1
                            for (int fe_i = 0; fe_i < 8; fe_i++) {
                                int fe_slot = (fe_i * 2 + warp) * 2 + lane / 16;
                                int fe_row = fe_slot - 8;
                                bool fe_is_block = fe_slot < 8;
                                bool fe_is_delta = fe_slot >= 8 && fe_row < delta_rows_0;
                                bool fe_live = fe_slot < extra_keys;
                                int _min_121 = ((fe_slot) < (7) ? (fe_slot) : (7));
                                int fe_src_b = _min_121 * 512 + head * 64 + chunk_1 * 4;
                                int _max_123 = ((fe_row) > (0) ? (fe_row) : (0));
                                int _min_122 = ((_max_123) < (15) ? (_max_123) : (15));
                                int fe_src_d = _min_122 * 512 + head * 64 + chunk_1 * 4;
                                alignas(8) unsigned int fe_k[4];
                                alignas(8) unsigned int fe_v[4];
                                alignas(8) unsigned int fe_kd[4];
                                alignas(8) unsigned int fe_vd[4];
                                {
                                    uint4 _uv4_124 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(kb) + fe_src_b);
                                    fe_k[0 + 0] = _uv4_124.x;
                                    fe_k[0 + 1] = _uv4_124.y;
                                    fe_k[0 + 2] = _uv4_124.z;
                                    fe_k[0 + 3] = _uv4_124.w;
                                }
                                {
                                    uint4 _uv4_125 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(vb) + fe_src_b);
                                    fe_v[0 + 0] = _uv4_125.x;
                                    fe_v[0 + 1] = _uv4_125.y;
                                    fe_v[0 + 2] = _uv4_125.z;
                                    fe_v[0 + 3] = _uv4_125.w;
                                }
                                {
                                    uint4 _uv4_126 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(kd) + fe_src_d);
                                    fe_kd[0 + 0] = _uv4_126.x;
                                    fe_kd[0 + 1] = _uv4_126.y;
                                    fe_kd[0 + 2] = _uv4_126.z;
                                    fe_kd[0 + 3] = _uv4_126.w;
                                }
                                {
                                    uint4 _uv4_127 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(vd) + fe_src_d);
                                    fe_vd[0 + 0] = _uv4_127.x;
                                    fe_vd[0 + 1] = _uv4_127.y;
                                    fe_vd[0 + 2] = _uv4_127.z;
                                    fe_vd[0 + 3] = _uv4_127.w;
                                }
                                int fe_pos = 0;
                                if (fe_is_block) {
                                    fe_pos = committed + fe_slot;
                                }
                                if (fe_is_delta) {
                                    fe_pos = ring_hi + fe_row;
                                }
                                #pragma unroll
                                for (int fe_j = 0; fe_j < 4; fe_j++) {
                                    fe_k[fe_j] = ((fe_is_block) ? fe_k[fe_j] : fe_kd[fe_j]);
                                    fe_v[fe_j] = ((fe_is_block) ? fe_v[fe_j] : fe_vd[fe_j]);
                                }
                                alignas(8) float nr_vals_1[8];
                                #pragma unroll
                                for (int _pair = 0; _pair < 4; _pair++) {
                                    asm volatile(
                                        "{\n\t"
                                        ".reg .b16 h_lo, h_hi;\n\t"
                                        ".reg .b32 f_lo, f_hi;\n\t"
                                        "mov.b32 {h_lo, h_hi}, %1;\n\t"
                                        "cvt.f32.f16 f_lo, h_lo;\n\t"
                                        "cvt.f32.f16 f_hi, h_hi;\n\t"
                                        "mov.b64 %0, {f_lo, f_hi};\n\t"
                                        "}\n"
                                        : "=l"(*reinterpret_cast<unsigned long long*>(&nr_vals_1[_pair * 2]))
                                        : "r"(fe_k[_pair]));
                                }
                                float nr_ss_1 = 0.0f;
                                #pragma unroll
                                for (int nr_i_1 = 0; nr_i_1 < 8; nr_i_1++) {
                                    nr_ss_1 = __fmaf_rn(nr_vals_1[nr_i_1], nr_vals_1[nr_i_1], nr_ss_1);
                                }
                                #pragma unroll
                                for (int nr_bfly_1 = 0; nr_bfly_1 < 4; nr_bfly_1++) {
                                    float _shfl_xor_sync_128 = __shfl_xor_sync(0xFFFFFFFF, nr_ss_1, 8 >> nr_bfly_1);
                                    nr_ss_1 += _shfl_xor_sync_128;
                                }
                                float _fdiv_129 = __fdiv_rn(nr_ss_1, 128.0f);
                                float nr_rms_1;
                                asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(nr_rms_1) : "f"(_fdiv_129 + 1e-06f));
                                #pragma unroll
                                for (int nr_j_1 = 0; nr_j_1 < 8; nr_j_1++) {
                                    float _fdiv_130 = __fdiv_rn(nr_vals_1[nr_j_1], nr_rms_1);
                                    nr_vals_1[nr_j_1] = _fdiv_130;
                                }
                                #pragma unroll
                                for (int _lp = 0; _lp < 4; _lp++) {
                                    __half2 _h2 = __float22half2_rn(make_float2(nr_vals_1[_lp*2 + 0], nr_vals_1[_lp*2+1 + 0]));
                                    fe_k[_lp] = *(uint32_t*)&_h2;
                                }
                                #pragma unroll
                                for (int _pair = 0; _pair < 4; _pair++) {
                                    asm volatile(
                                        "{\n\t"
                                        ".reg .b16 h_lo, h_hi;\n\t"
                                        ".reg .b32 f_lo, f_hi;\n\t"
                                        "mov.b32 {h_lo, h_hi}, %1;\n\t"
                                        "cvt.f32.f16 f_lo, h_lo;\n\t"
                                        "cvt.f32.f16 f_hi, h_hi;\n\t"
                                        "mov.b64 %0, {f_lo, f_hi};\n\t"
                                        "}\n"
                                        : "=l"(*reinterpret_cast<unsigned long long*>(&nr_vals_1[_pair * 2]))
                                        : "r"(fe_k[_pair]));
                                }
                                #pragma unroll
                                for (int nr_m_1 = 0; nr_m_1 < 8; nr_m_1++) {
                                    nr_vals_1[nr_m_1] = mul_f32_rn_noftz(nr_vals_1[nr_m_1], fe_w[nr_m_1]);
                                }
                                #pragma unroll
                                for (int _lp = 0; _lp < 4; _lp++) {
                                    __half2 _h2 = __float22half2_rn(make_float2(nr_vals_1[_lp*2 + 0], nr_vals_1[_lp*2+1 + 0]));
                                    fe_k[_lp] = *(uint32_t*)&_h2;
                                }
                                #pragma unroll
                                for (int _pair = 0; _pair < 4; _pair++) {
                                    asm volatile(
                                        "{\n\t"
                                        ".reg .b16 h_lo, h_hi;\n\t"
                                        ".reg .b32 f_lo, f_hi;\n\t"
                                        "mov.b32 {h_lo, h_hi}, %1;\n\t"
                                        "cvt.f32.f16 f_lo, h_lo;\n\t"
                                        "cvt.f32.f16 f_hi, h_hi;\n\t"
                                        "mov.b64 %0, {f_lo, f_hi};\n\t"
                                        "}\n"
                                        : "=l"(*reinterpret_cast<unsigned long long*>(&nr_vals_1[_pair * 2]))
                                        : "r"(fe_k[_pair]));
                                }
                                alignas(8) float nr_rot_1[16];
                                #pragma unroll
                                for (int nr_q_1 = 0; nr_q_1 < 4; nr_q_1++) {
                                    {
                                        float4 _v4 = *reinterpret_cast<const float4*>(rope_draft + fe_pos * 128 + nr_q_1 / 2 * 64 + (lane & 7) * 8 + nr_q_1 % 2 * 4);
                                        nr_rot_1[nr_q_1 * 4 + 0] = _v4.x;
                                        nr_rot_1[nr_q_1 * 4 + 1] = _v4.y;
                                        nr_rot_1[nr_q_1 * 4 + 2] = _v4.z;
                                        nr_rot_1[nr_q_1 * 4 + 3] = _v4.w;
                                    }
                                }
                                float nr_sign_1 = ((lane % 16 < 8) ? -1.0f : 1.0f);
                                #pragma unroll
                                for (int nr_k_1 = 0; nr_k_1 < 8; nr_k_1++) {
                                    float nr_partner_1 = __shfl_xor_sync(0xFFFFFFFF, nr_vals_1[nr_k_1], 8);
                                    float _add_132;
                                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_132) : "f"(mul_f32_rn_noftz(nr_vals_1[nr_k_1], nr_rot_1[nr_k_1])), "f"(nr_sign_1 * mul_f32_rn_noftz(nr_partner_1, nr_rot_1[8 + nr_k_1])));
                                    nr_vals_1[nr_k_1] = _add_132;
                                }
                                #pragma unroll
                                for (int _lp = 0; _lp < 4; _lp++) {
                                    __half2 _h2 = __float22half2_rn(make_float2(nr_vals_1[_lp*2 + 0], nr_vals_1[_lp*2+1 + 0]));
                                    fe_k[_lp] = *(uint32_t*)&_h2;
                                }
                                #pragma unroll
                                for (int fe_z = 0; fe_z < 4; fe_z++) {
                                    fe_k[fe_z] = ((fe_live) ? fe_k[fe_z] : 0);
                                    fe_v[fe_z] = ((fe_live) ? fe_v[fe_z] : 0);
                                }
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(da_ring_addr + (unsigned int)(fe_slot * 256) + (unsigned int)(chunk_1 * 16 ^ (fe_slot & 7) << 4)), "r"(fe_k[0]), "r"(fe_k[1]), "r"(fe_k[2]), "r"(fe_k[3]) : "memory");
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(da_ring_addr + 8192 + (unsigned int)(fe_slot * 256) + (unsigned int)(chunk_1 * 16 ^ (fe_slot & 7) << 4)), "r"(fe_v[0]), "r"(fe_v[1]), "r"(fe_v[2]), "r"(fe_v[3]) : "memory");
                                int fe_dst = ((l * 2 * 8 + head) * 2048 + (fe_pos & 2047)) * 64 + chunk_1 * 4;
                                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %5, 0; @p_ st.global.v4.b32 [%0], {%1, %2, %3, %4}; }" :: "l"(draft_kv + (fe_dst)), "r"(fe_k[(0) + 0]), "r"(fe_k[(0) + 1]), "r"(fe_k[(0) + 2]), "r"(fe_k[(0) + 3]), "r"((unsigned int)(fe_is_delta)) : "memory");
                                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %5, 0; @p_ st.global.v4.b32 [%0], {%1, %2, %3, %4}; }" :: "l"(draft_kv + (fe_dst + 1048576)), "r"(fe_v[(0) + 0]), "r"(fe_v[(0) + 1]), "r"(fe_v[(0) + 2]), "r"(fe_v[(0) + 3]), "r"((unsigned int)(fe_is_delta)) : "memory");
                            }
                        } else {
                            unsigned int fr_stage = da_ring_addr + (unsigned int)(phase % 2 * 16384);
                            int fr_first = key_lo + (phase - extra_blocks) * 32;
                            #pragma unroll
                            for (int fr_i = 0; fr_i < 8; fr_i++) {
                                int fr_key = (fr_i * 2 + warp) * 2 + lane / 16;
                                int fr_pos = fr_first + fr_key;
                                int fr_src = ((fr_pos < key_hi) ? fr_pos : key_lo);
                                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                                    :: "r"(fr_stage + (unsigned int)(fr_key * 256) + (unsigned int)(chunk_1 * 16 ^ (fr_key & 7) << 4)), "l"(draft_kv + (((long long)(l * 2 * 8 + head) * 2048ll + (long long)(fr_src & 2047)) * 64ll + (long long)(chunk_1 * 4))), "r"((fr_pos < key_hi) ? 16 : 0));
                                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                                    :: "r"(fr_stage + 8192 + (unsigned int)(fr_key * 256) + (unsigned int)(chunk_1 * 16 ^ (fr_key & 7) << 4)), "l"(draft_kv + (((long long)((l * 2 + 1) * 8 + head) * 2048ll + (long long)(fr_src & 2047)) * 64ll + (long long)(chunk_1 * 4))), "r"((fr_pos < key_hi) ? 16 : 0));
                            }
                        }
                    }
                    asm volatile("cp.async.commit_group;");
                    asm volatile("cp.async.wait_group 1;");
                    asm volatile("barrier.sync 2, 64;" ::: "memory");
                    if (phase >= 1) {
                        unsigned int ab_k = da_ring_addr + (unsigned int)((phase - 1) % 2 * 16384);
                        unsigned int ab_v = ab_k + 8192;
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(q_frag[0]), "=r"(q_frag[1]), "=r"(q_frag[2]), "=r"(q_frag[3])
                            : "r"(da_q_tile_addr + (unsigned int)(q_row * 256) + (unsigned int)(lane_hi * 16 ^ (q_row & 7) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(k_frag[0]), "=r"(k_frag[1]), "=r"(k_frag[2]), "=r"(k_frag[3])
                            : "r"(ab_k + (unsigned int)(k_key * 256) + (unsigned int)(k_hi * 16 ^ (k_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=f"(scores[0]), "=f"(scores[1]), "=f"(scores[2]), "=f"(scores[3])
                            : "r"(q_frag[0]), "r"(q_frag[1]), "r"(q_frag[2]), "r"(q_frag[3]), "r"(k_frag[0]), "r"(k_frag[1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=f"(scores[4]), "=f"(scores[(4) + 1]), "=f"(scores[(4) + 2]), "=f"(scores[(4) + 3])
                            : "r"(q_frag[0]), "r"(q_frag[1]), "r"(q_frag[2]), "r"(q_frag[3]), "r"(k_frag[2]), "r"(k_frag[(2) + 1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(k_frag[4]), "=r"(k_frag[5]), "=r"(k_frag[6]), "=r"(k_frag[7])
                            : "r"(ab_k + (unsigned int)((16 + k_key) * 256) + (unsigned int)(k_hi * 16 ^ (16 + k_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=f"(scores[8]), "=f"(scores[(8) + 1]), "=f"(scores[(8) + 2]), "=f"(scores[(8) + 3])
                            : "r"(q_frag[0]), "r"(q_frag[1]), "r"(q_frag[2]), "r"(q_frag[3]), "r"(k_frag[4]), "r"(k_frag[(4) + 1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=f"(scores[12]), "=f"(scores[(12) + 1]), "=f"(scores[(12) + 2]), "=f"(scores[(12) + 3])
                            : "r"(q_frag[0]), "r"(q_frag[1]), "r"(q_frag[2]), "r"(q_frag[3]), "r"(k_frag[6]), "r"(k_frag[(6) + 1]), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(q_frag[4]), "=r"(q_frag[5]), "=r"(q_frag[6]), "=r"(q_frag[7])
                            : "r"(da_q_tile_addr + (unsigned int)(q_row * 256) + (unsigned int)((2 + lane_hi) * 16 ^ (q_row & 7) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(k_frag[0]), "=r"(k_frag[1]), "=r"(k_frag[2]), "=r"(k_frag[3])
                            : "r"(ab_k + (unsigned int)(k_key * 256) + (unsigned int)((2 + k_hi) * 16 ^ (k_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[0]), "+f"(scores[1]), "+f"(scores[2]), "+f"(scores[3])
                            : "r"(q_frag[4]), "r"(q_frag[(4) + 1]), "r"(q_frag[(4) + 2]), "r"(q_frag[(4) + 3]), "r"(k_frag[0]), "r"(k_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[4]), "+f"(scores[(4) + 1]), "+f"(scores[(4) + 2]), "+f"(scores[(4) + 3])
                            : "r"(q_frag[4]), "r"(q_frag[(4) + 1]), "r"(q_frag[(4) + 2]), "r"(q_frag[(4) + 3]), "r"(k_frag[2]), "r"(k_frag[(2) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(k_frag[4]), "=r"(k_frag[5]), "=r"(k_frag[6]), "=r"(k_frag[7])
                            : "r"(ab_k + (unsigned int)((16 + k_key) * 256) + (unsigned int)((2 + k_hi) * 16 ^ (16 + k_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[8]), "+f"(scores[(8) + 1]), "+f"(scores[(8) + 2]), "+f"(scores[(8) + 3])
                            : "r"(q_frag[4]), "r"(q_frag[(4) + 1]), "r"(q_frag[(4) + 2]), "r"(q_frag[(4) + 3]), "r"(k_frag[4]), "r"(k_frag[(4) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[12]), "+f"(scores[(12) + 1]), "+f"(scores[(12) + 2]), "+f"(scores[(12) + 3])
                            : "r"(q_frag[4]), "r"(q_frag[(4) + 1]), "r"(q_frag[(4) + 2]), "r"(q_frag[(4) + 3]), "r"(k_frag[6]), "r"(k_frag[(6) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(q_frag[0]), "=r"(q_frag[1]), "=r"(q_frag[2]), "=r"(q_frag[3])
                            : "r"(da_q_tile_addr + (unsigned int)(q_row * 256) + (unsigned int)((4 + lane_hi) * 16 ^ (q_row & 7) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(k_frag[0]), "=r"(k_frag[1]), "=r"(k_frag[2]), "=r"(k_frag[3])
                            : "r"(ab_k + (unsigned int)(k_key * 256) + (unsigned int)((4 + k_hi) * 16 ^ (k_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[0]), "+f"(scores[1]), "+f"(scores[2]), "+f"(scores[3])
                            : "r"(q_frag[0]), "r"(q_frag[1]), "r"(q_frag[2]), "r"(q_frag[3]), "r"(k_frag[0]), "r"(k_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[4]), "+f"(scores[(4) + 1]), "+f"(scores[(4) + 2]), "+f"(scores[(4) + 3])
                            : "r"(q_frag[0]), "r"(q_frag[1]), "r"(q_frag[2]), "r"(q_frag[3]), "r"(k_frag[2]), "r"(k_frag[(2) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(k_frag[4]), "=r"(k_frag[5]), "=r"(k_frag[6]), "=r"(k_frag[7])
                            : "r"(ab_k + (unsigned int)((16 + k_key) * 256) + (unsigned int)((4 + k_hi) * 16 ^ (16 + k_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[8]), "+f"(scores[(8) + 1]), "+f"(scores[(8) + 2]), "+f"(scores[(8) + 3])
                            : "r"(q_frag[0]), "r"(q_frag[1]), "r"(q_frag[2]), "r"(q_frag[3]), "r"(k_frag[4]), "r"(k_frag[(4) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[12]), "+f"(scores[(12) + 1]), "+f"(scores[(12) + 2]), "+f"(scores[(12) + 3])
                            : "r"(q_frag[0]), "r"(q_frag[1]), "r"(q_frag[2]), "r"(q_frag[3]), "r"(k_frag[6]), "r"(k_frag[(6) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(q_frag[4]), "=r"(q_frag[5]), "=r"(q_frag[6]), "=r"(q_frag[7])
                            : "r"(da_q_tile_addr + (unsigned int)(q_row * 256) + (unsigned int)((6 + lane_hi) * 16 ^ (q_row & 7) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(k_frag[0]), "=r"(k_frag[1]), "=r"(k_frag[2]), "=r"(k_frag[3])
                            : "r"(ab_k + (unsigned int)(k_key * 256) + (unsigned int)((6 + k_hi) * 16 ^ (k_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[0]), "+f"(scores[1]), "+f"(scores[2]), "+f"(scores[3])
                            : "r"(q_frag[4]), "r"(q_frag[(4) + 1]), "r"(q_frag[(4) + 2]), "r"(q_frag[(4) + 3]), "r"(k_frag[0]), "r"(k_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[4]), "+f"(scores[(4) + 1]), "+f"(scores[(4) + 2]), "+f"(scores[(4) + 3])
                            : "r"(q_frag[4]), "r"(q_frag[(4) + 1]), "r"(q_frag[(4) + 2]), "r"(q_frag[(4) + 3]), "r"(k_frag[2]), "r"(k_frag[(2) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(k_frag[4]), "=r"(k_frag[5]), "=r"(k_frag[6]), "=r"(k_frag[7])
                            : "r"(ab_k + (unsigned int)((16 + k_key) * 256) + (unsigned int)((6 + k_hi) * 16 ^ (16 + k_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[8]), "+f"(scores[(8) + 1]), "+f"(scores[(8) + 2]), "+f"(scores[(8) + 3])
                            : "r"(q_frag[4]), "r"(q_frag[(4) + 1]), "r"(q_frag[(4) + 2]), "r"(q_frag[(4) + 3]), "r"(k_frag[4]), "r"(k_frag[(4) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[12]), "+f"(scores[(12) + 1]), "+f"(scores[(12) + 2]), "+f"(scores[(12) + 3])
                            : "r"(q_frag[4]), "r"(q_frag[(4) + 1]), "r"(q_frag[(4) + 2]), "r"(q_frag[(4) + 3]), "r"(k_frag[6]), "r"(k_frag[(6) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(q_frag[0]), "=r"(q_frag[1]), "=r"(q_frag[2]), "=r"(q_frag[3])
                            : "r"(da_q_tile_addr + (unsigned int)(q_row * 256) + (unsigned int)((8 + lane_hi) * 16 ^ (q_row & 7) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(k_frag[0]), "=r"(k_frag[1]), "=r"(k_frag[2]), "=r"(k_frag[3])
                            : "r"(ab_k + (unsigned int)(k_key * 256) + (unsigned int)((8 + k_hi) * 16 ^ (k_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[0]), "+f"(scores[1]), "+f"(scores[2]), "+f"(scores[3])
                            : "r"(q_frag[0]), "r"(q_frag[1]), "r"(q_frag[2]), "r"(q_frag[3]), "r"(k_frag[0]), "r"(k_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[4]), "+f"(scores[(4) + 1]), "+f"(scores[(4) + 2]), "+f"(scores[(4) + 3])
                            : "r"(q_frag[0]), "r"(q_frag[1]), "r"(q_frag[2]), "r"(q_frag[3]), "r"(k_frag[2]), "r"(k_frag[(2) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(k_frag[4]), "=r"(k_frag[5]), "=r"(k_frag[6]), "=r"(k_frag[7])
                            : "r"(ab_k + (unsigned int)((16 + k_key) * 256) + (unsigned int)((8 + k_hi) * 16 ^ (16 + k_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[8]), "+f"(scores[(8) + 1]), "+f"(scores[(8) + 2]), "+f"(scores[(8) + 3])
                            : "r"(q_frag[0]), "r"(q_frag[1]), "r"(q_frag[2]), "r"(q_frag[3]), "r"(k_frag[4]), "r"(k_frag[(4) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[12]), "+f"(scores[(12) + 1]), "+f"(scores[(12) + 2]), "+f"(scores[(12) + 3])
                            : "r"(q_frag[0]), "r"(q_frag[1]), "r"(q_frag[2]), "r"(q_frag[3]), "r"(k_frag[6]), "r"(k_frag[(6) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(q_frag[4]), "=r"(q_frag[5]), "=r"(q_frag[6]), "=r"(q_frag[7])
                            : "r"(da_q_tile_addr + (unsigned int)(q_row * 256) + (unsigned int)((10 + lane_hi) * 16 ^ (q_row & 7) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(k_frag[0]), "=r"(k_frag[1]), "=r"(k_frag[2]), "=r"(k_frag[3])
                            : "r"(ab_k + (unsigned int)(k_key * 256) + (unsigned int)((10 + k_hi) * 16 ^ (k_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[0]), "+f"(scores[1]), "+f"(scores[2]), "+f"(scores[3])
                            : "r"(q_frag[4]), "r"(q_frag[(4) + 1]), "r"(q_frag[(4) + 2]), "r"(q_frag[(4) + 3]), "r"(k_frag[0]), "r"(k_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[4]), "+f"(scores[(4) + 1]), "+f"(scores[(4) + 2]), "+f"(scores[(4) + 3])
                            : "r"(q_frag[4]), "r"(q_frag[(4) + 1]), "r"(q_frag[(4) + 2]), "r"(q_frag[(4) + 3]), "r"(k_frag[2]), "r"(k_frag[(2) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(k_frag[4]), "=r"(k_frag[5]), "=r"(k_frag[6]), "=r"(k_frag[7])
                            : "r"(ab_k + (unsigned int)((16 + k_key) * 256) + (unsigned int)((10 + k_hi) * 16 ^ (16 + k_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[8]), "+f"(scores[(8) + 1]), "+f"(scores[(8) + 2]), "+f"(scores[(8) + 3])
                            : "r"(q_frag[4]), "r"(q_frag[(4) + 1]), "r"(q_frag[(4) + 2]), "r"(q_frag[(4) + 3]), "r"(k_frag[4]), "r"(k_frag[(4) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[12]), "+f"(scores[(12) + 1]), "+f"(scores[(12) + 2]), "+f"(scores[(12) + 3])
                            : "r"(q_frag[4]), "r"(q_frag[(4) + 1]), "r"(q_frag[(4) + 2]), "r"(q_frag[(4) + 3]), "r"(k_frag[6]), "r"(k_frag[(6) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(q_frag[0]), "=r"(q_frag[1]), "=r"(q_frag[2]), "=r"(q_frag[3])
                            : "r"(da_q_tile_addr + (unsigned int)(q_row * 256) + (unsigned int)((12 + lane_hi) * 16 ^ (q_row & 7) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(k_frag[0]), "=r"(k_frag[1]), "=r"(k_frag[2]), "=r"(k_frag[3])
                            : "r"(ab_k + (unsigned int)(k_key * 256) + (unsigned int)((12 + k_hi) * 16 ^ (k_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[0]), "+f"(scores[1]), "+f"(scores[2]), "+f"(scores[3])
                            : "r"(q_frag[0]), "r"(q_frag[1]), "r"(q_frag[2]), "r"(q_frag[3]), "r"(k_frag[0]), "r"(k_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[4]), "+f"(scores[(4) + 1]), "+f"(scores[(4) + 2]), "+f"(scores[(4) + 3])
                            : "r"(q_frag[0]), "r"(q_frag[1]), "r"(q_frag[2]), "r"(q_frag[3]), "r"(k_frag[2]), "r"(k_frag[(2) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(k_frag[4]), "=r"(k_frag[5]), "=r"(k_frag[6]), "=r"(k_frag[7])
                            : "r"(ab_k + (unsigned int)((16 + k_key) * 256) + (unsigned int)((12 + k_hi) * 16 ^ (16 + k_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[8]), "+f"(scores[(8) + 1]), "+f"(scores[(8) + 2]), "+f"(scores[(8) + 3])
                            : "r"(q_frag[0]), "r"(q_frag[1]), "r"(q_frag[2]), "r"(q_frag[3]), "r"(k_frag[4]), "r"(k_frag[(4) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[12]), "+f"(scores[(12) + 1]), "+f"(scores[(12) + 2]), "+f"(scores[(12) + 3])
                            : "r"(q_frag[0]), "r"(q_frag[1]), "r"(q_frag[2]), "r"(q_frag[3]), "r"(k_frag[6]), "r"(k_frag[(6) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(q_frag[4]), "=r"(q_frag[5]), "=r"(q_frag[6]), "=r"(q_frag[7])
                            : "r"(da_q_tile_addr + (unsigned int)(q_row * 256) + (unsigned int)((14 + lane_hi) * 16 ^ (q_row & 7) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(k_frag[0]), "=r"(k_frag[1]), "=r"(k_frag[2]), "=r"(k_frag[3])
                            : "r"(ab_k + (unsigned int)(k_key * 256) + (unsigned int)((14 + k_hi) * 16 ^ (k_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[0]), "+f"(scores[1]), "+f"(scores[2]), "+f"(scores[3])
                            : "r"(q_frag[4]), "r"(q_frag[(4) + 1]), "r"(q_frag[(4) + 2]), "r"(q_frag[(4) + 3]), "r"(k_frag[0]), "r"(k_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[4]), "+f"(scores[(4) + 1]), "+f"(scores[(4) + 2]), "+f"(scores[(4) + 3])
                            : "r"(q_frag[4]), "r"(q_frag[(4) + 1]), "r"(q_frag[(4) + 2]), "r"(q_frag[(4) + 3]), "r"(k_frag[2]), "r"(k_frag[(2) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(k_frag[4]), "=r"(k_frag[5]), "=r"(k_frag[6]), "=r"(k_frag[7])
                            : "r"(ab_k + (unsigned int)((16 + k_key) * 256) + (unsigned int)((14 + k_hi) * 16 ^ (16 + k_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[8]), "+f"(scores[(8) + 1]), "+f"(scores[(8) + 2]), "+f"(scores[(8) + 3])
                            : "r"(q_frag[4]), "r"(q_frag[(4) + 1]), "r"(q_frag[(4) + 2]), "r"(q_frag[(4) + 3]), "r"(k_frag[4]), "r"(k_frag[(4) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(scores[12]), "+f"(scores[(12) + 1]), "+f"(scores[(12) + 2]), "+f"(scores[(12) + 3])
                            : "r"(q_frag[4]), "r"(q_frag[(4) + 1]), "r"(q_frag[(4) + 2]), "r"(q_frag[(4) + 3]), "r"(k_frag[6]), "r"(k_frag[(6) + 1]));
                        int ab_limit = extra_keys;
                        if (phase - 1 >= extra_blocks) {
                            ab_limit = key_hi - (key_lo + (phase - 1 - extra_blocks) * 32);
                        }
                        if (2 * (lane % 4) >= ab_limit) {
                            scores[0] = -CUDART_INF_F;
                        }
                        if (2 * (lane % 4) + 1 >= ab_limit) {
                            scores[1] = -CUDART_INF_F;
                        }
                        if (8 + 2 * (lane % 4) >= ab_limit) {
                            scores[4] = -CUDART_INF_F;
                        }
                        if (8 + 2 * (lane % 4) + 1 >= ab_limit) {
                            scores[5] = -CUDART_INF_F;
                        }
                        if (16 + 2 * (lane % 4) >= ab_limit) {
                            scores[8] = -CUDART_INF_F;
                        }
                        if (16 + 2 * (lane % 4) + 1 >= ab_limit) {
                            scores[9] = -CUDART_INF_F;
                        }
                        if (24 + 2 * (lane % 4) >= ab_limit) {
                            scores[12] = -CUDART_INF_F;
                        }
                        if (24 + 2 * (lane % 4) + 1 >= ab_limit) {
                            scores[13] = -CUDART_INF_F;
                        }
                        if (2 * (lane % 4) >= ab_limit) {
                            scores[2] = -CUDART_INF_F;
                        }
                        if (2 * (lane % 4) + 1 >= ab_limit) {
                            scores[3] = -CUDART_INF_F;
                        }
                        if (8 + 2 * (lane % 4) >= ab_limit) {
                            scores[6] = -CUDART_INF_F;
                        }
                        if (8 + 2 * (lane % 4) + 1 >= ab_limit) {
                            scores[7] = -CUDART_INF_F;
                        }
                        if (16 + 2 * (lane % 4) >= ab_limit) {
                            scores[10] = -CUDART_INF_F;
                        }
                        if (16 + 2 * (lane % 4) + 1 >= ab_limit) {
                            scores[11] = -CUDART_INF_F;
                        }
                        if (24 + 2 * (lane % 4) >= ab_limit) {
                            scores[14] = -CUDART_INF_F;
                        }
                        if (24 + 2 * (lane % 4) + 1 >= ab_limit) {
                            scores[15] = -CUDART_INF_F;
                        }
                        row_max[0] = -CUDART_INF_F;
                        row_max[0] = fmaxf(row_max[0], scores[0]);
                        row_max[0] = fmaxf(row_max[0], scores[1]);
                        row_max[0] = fmaxf(row_max[0], scores[4]);
                        row_max[0] = fmaxf(row_max[0], scores[5]);
                        row_max[0] = fmaxf(row_max[0], scores[8]);
                        row_max[0] = fmaxf(row_max[0], scores[9]);
                        row_max[0] = fmaxf(row_max[0], scores[12]);
                        row_max[0] = fmaxf(row_max[0], scores[13]);
                        row_max[1] = -CUDART_INF_F;
                        row_max[1] = fmaxf(row_max[1], scores[2]);
                        row_max[1] = fmaxf(row_max[1], scores[3]);
                        row_max[1] = fmaxf(row_max[1], scores[6]);
                        row_max[1] = fmaxf(row_max[1], scores[7]);
                        row_max[1] = fmaxf(row_max[1], scores[10]);
                        row_max[1] = fmaxf(row_max[1], scores[11]);
                        row_max[1] = fmaxf(row_max[1], scores[14]);
                        row_max[1] = fmaxf(row_max[1], scores[15]);
                        #pragma unroll
                        for (int ab_sh = 0; ab_sh < 2; ab_sh++) {
                            float _shfl_xor_sync_133 = __shfl_xor_sync(0xFFFFFFFF, row_max[0], 1 << ab_sh);
                            row_max[0] = fmaxf(row_max[0], _shfl_xor_sync_133);
                            float _shfl_xor_sync_134 = __shfl_xor_sync(0xFFFFFFFF, row_max[1], 1 << ab_sh);
                            row_max[1] = fmaxf(row_max[1], _shfl_xor_sync_134);
                        }
                        float ab_m_0 = fmaxf(stat[0], row_max[0] * 0.12751743f);
                        float ab_shift_0 = ((ab_m_0 == -CUDART_INF_F) ? 0.0f : ab_m_0);
                        float _exp2_135 = approx_exp2(stat[0] - ab_shift_0);
                        rescale[0] = _exp2_135;
                        stat[0] = ab_m_0;
                        float ab_sum_0 = 0.0f;
                        float _exp2_136 = approx_exp2(__fmaf_rn(scores[0], 0.12751743f, -ab_shift_0));
                        scores[0] = _exp2_136;
                        ab_sum_0 = ab_sum_0 + scores[0];
                        float _exp2_137 = approx_exp2(__fmaf_rn(scores[1], 0.12751743f, -ab_shift_0));
                        scores[1] = _exp2_137;
                        ab_sum_0 = ab_sum_0 + scores[1];
                        float _exp2_138 = approx_exp2(__fmaf_rn(scores[4], 0.12751743f, -ab_shift_0));
                        scores[4] = _exp2_138;
                        ab_sum_0 = ab_sum_0 + scores[4];
                        float _exp2_139 = approx_exp2(__fmaf_rn(scores[5], 0.12751743f, -ab_shift_0));
                        scores[5] = _exp2_139;
                        ab_sum_0 = ab_sum_0 + scores[5];
                        float _exp2_140 = approx_exp2(__fmaf_rn(scores[8], 0.12751743f, -ab_shift_0));
                        scores[8] = _exp2_140;
                        ab_sum_0 = ab_sum_0 + scores[8];
                        float _exp2_141 = approx_exp2(__fmaf_rn(scores[9], 0.12751743f, -ab_shift_0));
                        scores[9] = _exp2_141;
                        ab_sum_0 = ab_sum_0 + scores[9];
                        float _exp2_142 = approx_exp2(__fmaf_rn(scores[12], 0.12751743f, -ab_shift_0));
                        scores[12] = _exp2_142;
                        ab_sum_0 = ab_sum_0 + scores[12];
                        float _exp2_143 = approx_exp2(__fmaf_rn(scores[13], 0.12751743f, -ab_shift_0));
                        scores[13] = _exp2_143;
                        ab_sum_0 = ab_sum_0 + scores[13];
                        stat[1] = __fmaf_rn(stat[1], rescale[0], ab_sum_0);
                        float ab_m_1 = fmaxf(stat[2], row_max[1] * 0.12751743f);
                        float ab_shift_1 = ((ab_m_1 == -CUDART_INF_F) ? 0.0f : ab_m_1);
                        float _exp2_144 = approx_exp2(stat[2] - ab_shift_1);
                        rescale[1] = _exp2_144;
                        stat[2] = ab_m_1;
                        float ab_sum_1 = 0.0f;
                        float _exp2_145 = approx_exp2(__fmaf_rn(scores[2], 0.12751743f, -ab_shift_1));
                        scores[2] = _exp2_145;
                        ab_sum_1 = ab_sum_1 + scores[2];
                        float _exp2_146 = approx_exp2(__fmaf_rn(scores[3], 0.12751743f, -ab_shift_1));
                        scores[3] = _exp2_146;
                        ab_sum_1 = ab_sum_1 + scores[3];
                        float _exp2_147 = approx_exp2(__fmaf_rn(scores[6], 0.12751743f, -ab_shift_1));
                        scores[6] = _exp2_147;
                        ab_sum_1 = ab_sum_1 + scores[6];
                        float _exp2_148 = approx_exp2(__fmaf_rn(scores[7], 0.12751743f, -ab_shift_1));
                        scores[7] = _exp2_148;
                        ab_sum_1 = ab_sum_1 + scores[7];
                        float _exp2_149 = approx_exp2(__fmaf_rn(scores[10], 0.12751743f, -ab_shift_1));
                        scores[10] = _exp2_149;
                        ab_sum_1 = ab_sum_1 + scores[10];
                        float _exp2_150 = approx_exp2(__fmaf_rn(scores[11], 0.12751743f, -ab_shift_1));
                        scores[11] = _exp2_150;
                        ab_sum_1 = ab_sum_1 + scores[11];
                        float _exp2_151 = approx_exp2(__fmaf_rn(scores[14], 0.12751743f, -ab_shift_1));
                        scores[14] = _exp2_151;
                        ab_sum_1 = ab_sum_1 + scores[14];
                        float _exp2_152 = approx_exp2(__fmaf_rn(scores[15], 0.12751743f, -ab_shift_1));
                        scores[15] = _exp2_152;
                        ab_sum_1 = ab_sum_1 + scores[15];
                        stat[3] = __fmaf_rn(stat[3], rescale[1], ab_sum_1);
                        #pragma unroll
                        for (int ab_n = 0; ab_n < 16; ab_n++) {
                            o_acc[4 * ab_n] = o_acc[4 * ab_n] * rescale[0];
                            o_acc[4 * ab_n + 1] = o_acc[4 * ab_n + 1] * rescale[0];
                            o_acc[4 * ab_n + 2] = o_acc[4 * ab_n + 2] * rescale[1];
                            o_acc[4 * ab_n + 3] = o_acc[4 * ab_n + 3] * rescale[1];
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 8; _lp++) {
                            __half2 _h2 = __float22half2_rn(make_float2(scores[_lp*2 + 0], scores[_lp*2+1 + 0]));
                            p_frag[_lp] = *(uint32_t*)&_h2;
                        }
                        alignas(8) float ab_hi[16];
                        #pragma unroll
                        for (int _pair = 0; _pair < 8; _pair++) {
                            asm volatile(
                                "{\n\t"
                                ".reg .b16 h_lo, h_hi;\n\t"
                                ".reg .b32 f_lo, f_hi;\n\t"
                                "mov.b32 {h_lo, h_hi}, %1;\n\t"
                                "cvt.f32.f16 f_lo, h_lo;\n\t"
                                "cvt.f32.f16 f_hi, h_hi;\n\t"
                                "mov.b64 %0, {f_lo, f_hi};\n\t"
                                "}\n"
                                : "=l"(*reinterpret_cast<unsigned long long*>(&ab_hi[_pair * 2]))
                                : "r"(p_frag[_pair]));
                        }
                        #pragma unroll
                        for (int ab_i = 0; ab_i < 16; ab_i++) {
                            scores[ab_i] = scores[ab_i] - ab_hi[ab_i];
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 8; _lp++) {
                            __half2 _h2 = __float22half2_rn(make_float2(scores[_lp*2 + 0], scores[_lp*2+1 + 0]));
                            p_frag[_lp + 8] = *(uint32_t*)&_h2;
                        }
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(v_frag[0]), "=r"(v_frag[1]), "=r"(v_frag[2]), "=r"(v_frag[3])
                            : "r"(ab_v + (unsigned int)(v_key * 256) + (unsigned int)(lane_hi * 16 ^ (v_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[0]), "+f"(o_acc[1]), "+f"(o_acc[2]), "+f"(o_acc[3])
                            : "r"(p_frag[0]), "r"(p_frag[1]), "r"(p_frag[2]), "r"(p_frag[3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[0]), "+f"(o_acc[1]), "+f"(o_acc[2]), "+f"(o_acc[3])
                            : "r"(p_frag[8]), "r"(p_frag[(8) + 1]), "r"(p_frag[(8) + 2]), "r"(p_frag[(8) + 3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[4]), "+f"(o_acc[(4) + 1]), "+f"(o_acc[(4) + 2]), "+f"(o_acc[(4) + 3])
                            : "r"(p_frag[0]), "r"(p_frag[1]), "r"(p_frag[2]), "r"(p_frag[3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[4]), "+f"(o_acc[(4) + 1]), "+f"(o_acc[(4) + 2]), "+f"(o_acc[(4) + 3])
                            : "r"(p_frag[8]), "r"(p_frag[(8) + 1]), "r"(p_frag[(8) + 2]), "r"(p_frag[(8) + 3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(v_frag[0]), "=r"(v_frag[1]), "=r"(v_frag[2]), "=r"(v_frag[3])
                            : "r"(ab_v + (unsigned int)(v_key * 256) + (unsigned int)((2 + lane_hi) * 16 ^ (v_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[8]), "+f"(o_acc[(8) + 1]), "+f"(o_acc[(8) + 2]), "+f"(o_acc[(8) + 3])
                            : "r"(p_frag[0]), "r"(p_frag[1]), "r"(p_frag[2]), "r"(p_frag[3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[8]), "+f"(o_acc[(8) + 1]), "+f"(o_acc[(8) + 2]), "+f"(o_acc[(8) + 3])
                            : "r"(p_frag[8]), "r"(p_frag[(8) + 1]), "r"(p_frag[(8) + 2]), "r"(p_frag[(8) + 3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[12]), "+f"(o_acc[(12) + 1]), "+f"(o_acc[(12) + 2]), "+f"(o_acc[(12) + 3])
                            : "r"(p_frag[0]), "r"(p_frag[1]), "r"(p_frag[2]), "r"(p_frag[3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[12]), "+f"(o_acc[(12) + 1]), "+f"(o_acc[(12) + 2]), "+f"(o_acc[(12) + 3])
                            : "r"(p_frag[8]), "r"(p_frag[(8) + 1]), "r"(p_frag[(8) + 2]), "r"(p_frag[(8) + 3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(v_frag[0]), "=r"(v_frag[1]), "=r"(v_frag[2]), "=r"(v_frag[3])
                            : "r"(ab_v + (unsigned int)(v_key * 256) + (unsigned int)((4 + lane_hi) * 16 ^ (v_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[16]), "+f"(o_acc[(16) + 1]), "+f"(o_acc[(16) + 2]), "+f"(o_acc[(16) + 3])
                            : "r"(p_frag[0]), "r"(p_frag[1]), "r"(p_frag[2]), "r"(p_frag[3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[16]), "+f"(o_acc[(16) + 1]), "+f"(o_acc[(16) + 2]), "+f"(o_acc[(16) + 3])
                            : "r"(p_frag[8]), "r"(p_frag[(8) + 1]), "r"(p_frag[(8) + 2]), "r"(p_frag[(8) + 3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[20]), "+f"(o_acc[(20) + 1]), "+f"(o_acc[(20) + 2]), "+f"(o_acc[(20) + 3])
                            : "r"(p_frag[0]), "r"(p_frag[1]), "r"(p_frag[2]), "r"(p_frag[3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[20]), "+f"(o_acc[(20) + 1]), "+f"(o_acc[(20) + 2]), "+f"(o_acc[(20) + 3])
                            : "r"(p_frag[8]), "r"(p_frag[(8) + 1]), "r"(p_frag[(8) + 2]), "r"(p_frag[(8) + 3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(v_frag[0]), "=r"(v_frag[1]), "=r"(v_frag[2]), "=r"(v_frag[3])
                            : "r"(ab_v + (unsigned int)(v_key * 256) + (unsigned int)((6 + lane_hi) * 16 ^ (v_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[24]), "+f"(o_acc[(24) + 1]), "+f"(o_acc[(24) + 2]), "+f"(o_acc[(24) + 3])
                            : "r"(p_frag[0]), "r"(p_frag[1]), "r"(p_frag[2]), "r"(p_frag[3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[24]), "+f"(o_acc[(24) + 1]), "+f"(o_acc[(24) + 2]), "+f"(o_acc[(24) + 3])
                            : "r"(p_frag[8]), "r"(p_frag[(8) + 1]), "r"(p_frag[(8) + 2]), "r"(p_frag[(8) + 3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[28]), "+f"(o_acc[(28) + 1]), "+f"(o_acc[(28) + 2]), "+f"(o_acc[(28) + 3])
                            : "r"(p_frag[0]), "r"(p_frag[1]), "r"(p_frag[2]), "r"(p_frag[3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[28]), "+f"(o_acc[(28) + 1]), "+f"(o_acc[(28) + 2]), "+f"(o_acc[(28) + 3])
                            : "r"(p_frag[8]), "r"(p_frag[(8) + 1]), "r"(p_frag[(8) + 2]), "r"(p_frag[(8) + 3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(v_frag[0]), "=r"(v_frag[1]), "=r"(v_frag[2]), "=r"(v_frag[3])
                            : "r"(ab_v + (unsigned int)(v_key * 256) + (unsigned int)((8 + lane_hi) * 16 ^ (v_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[32]), "+f"(o_acc[(32) + 1]), "+f"(o_acc[(32) + 2]), "+f"(o_acc[(32) + 3])
                            : "r"(p_frag[0]), "r"(p_frag[1]), "r"(p_frag[2]), "r"(p_frag[3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[32]), "+f"(o_acc[(32) + 1]), "+f"(o_acc[(32) + 2]), "+f"(o_acc[(32) + 3])
                            : "r"(p_frag[8]), "r"(p_frag[(8) + 1]), "r"(p_frag[(8) + 2]), "r"(p_frag[(8) + 3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[36]), "+f"(o_acc[(36) + 1]), "+f"(o_acc[(36) + 2]), "+f"(o_acc[(36) + 3])
                            : "r"(p_frag[0]), "r"(p_frag[1]), "r"(p_frag[2]), "r"(p_frag[3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[36]), "+f"(o_acc[(36) + 1]), "+f"(o_acc[(36) + 2]), "+f"(o_acc[(36) + 3])
                            : "r"(p_frag[8]), "r"(p_frag[(8) + 1]), "r"(p_frag[(8) + 2]), "r"(p_frag[(8) + 3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(v_frag[0]), "=r"(v_frag[1]), "=r"(v_frag[2]), "=r"(v_frag[3])
                            : "r"(ab_v + (unsigned int)(v_key * 256) + (unsigned int)((10 + lane_hi) * 16 ^ (v_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[40]), "+f"(o_acc[(40) + 1]), "+f"(o_acc[(40) + 2]), "+f"(o_acc[(40) + 3])
                            : "r"(p_frag[0]), "r"(p_frag[1]), "r"(p_frag[2]), "r"(p_frag[3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[40]), "+f"(o_acc[(40) + 1]), "+f"(o_acc[(40) + 2]), "+f"(o_acc[(40) + 3])
                            : "r"(p_frag[8]), "r"(p_frag[(8) + 1]), "r"(p_frag[(8) + 2]), "r"(p_frag[(8) + 3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[44]), "+f"(o_acc[(44) + 1]), "+f"(o_acc[(44) + 2]), "+f"(o_acc[(44) + 3])
                            : "r"(p_frag[0]), "r"(p_frag[1]), "r"(p_frag[2]), "r"(p_frag[3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[44]), "+f"(o_acc[(44) + 1]), "+f"(o_acc[(44) + 2]), "+f"(o_acc[(44) + 3])
                            : "r"(p_frag[8]), "r"(p_frag[(8) + 1]), "r"(p_frag[(8) + 2]), "r"(p_frag[(8) + 3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(v_frag[0]), "=r"(v_frag[1]), "=r"(v_frag[2]), "=r"(v_frag[3])
                            : "r"(ab_v + (unsigned int)(v_key * 256) + (unsigned int)((12 + lane_hi) * 16 ^ (v_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[48]), "+f"(o_acc[(48) + 1]), "+f"(o_acc[(48) + 2]), "+f"(o_acc[(48) + 3])
                            : "r"(p_frag[0]), "r"(p_frag[1]), "r"(p_frag[2]), "r"(p_frag[3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[48]), "+f"(o_acc[(48) + 1]), "+f"(o_acc[(48) + 2]), "+f"(o_acc[(48) + 3])
                            : "r"(p_frag[8]), "r"(p_frag[(8) + 1]), "r"(p_frag[(8) + 2]), "r"(p_frag[(8) + 3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[52]), "+f"(o_acc[(52) + 1]), "+f"(o_acc[(52) + 2]), "+f"(o_acc[(52) + 3])
                            : "r"(p_frag[0]), "r"(p_frag[1]), "r"(p_frag[2]), "r"(p_frag[3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[52]), "+f"(o_acc[(52) + 1]), "+f"(o_acc[(52) + 2]), "+f"(o_acc[(52) + 3])
                            : "r"(p_frag[8]), "r"(p_frag[(8) + 1]), "r"(p_frag[(8) + 2]), "r"(p_frag[(8) + 3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(v_frag[0]), "=r"(v_frag[1]), "=r"(v_frag[2]), "=r"(v_frag[3])
                            : "r"(ab_v + (unsigned int)(v_key * 256) + (unsigned int)((14 + lane_hi) * 16 ^ (v_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[56]), "+f"(o_acc[(56) + 1]), "+f"(o_acc[(56) + 2]), "+f"(o_acc[(56) + 3])
                            : "r"(p_frag[0]), "r"(p_frag[1]), "r"(p_frag[2]), "r"(p_frag[3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[56]), "+f"(o_acc[(56) + 1]), "+f"(o_acc[(56) + 2]), "+f"(o_acc[(56) + 3])
                            : "r"(p_frag[8]), "r"(p_frag[(8) + 1]), "r"(p_frag[(8) + 2]), "r"(p_frag[(8) + 3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[60]), "+f"(o_acc[(60) + 1]), "+f"(o_acc[(60) + 2]), "+f"(o_acc[(60) + 3])
                            : "r"(p_frag[0]), "r"(p_frag[1]), "r"(p_frag[2]), "r"(p_frag[3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[60]), "+f"(o_acc[(60) + 1]), "+f"(o_acc[(60) + 2]), "+f"(o_acc[(60) + 3])
                            : "r"(p_frag[8]), "r"(p_frag[(8) + 1]), "r"(p_frag[(8) + 2]), "r"(p_frag[(8) + 3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(v_frag[0]), "=r"(v_frag[1]), "=r"(v_frag[2]), "=r"(v_frag[3])
                            : "r"(ab_v + (unsigned int)((16 + v_key) * 256) + (unsigned int)(lane_hi * 16 ^ (16 + v_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[0]), "+f"(o_acc[1]), "+f"(o_acc[2]), "+f"(o_acc[3])
                            : "r"(p_frag[4]), "r"(p_frag[(4) + 1]), "r"(p_frag[(4) + 2]), "r"(p_frag[(4) + 3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[0]), "+f"(o_acc[1]), "+f"(o_acc[2]), "+f"(o_acc[3])
                            : "r"(p_frag[12]), "r"(p_frag[(12) + 1]), "r"(p_frag[(12) + 2]), "r"(p_frag[(12) + 3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[4]), "+f"(o_acc[(4) + 1]), "+f"(o_acc[(4) + 2]), "+f"(o_acc[(4) + 3])
                            : "r"(p_frag[4]), "r"(p_frag[(4) + 1]), "r"(p_frag[(4) + 2]), "r"(p_frag[(4) + 3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[4]), "+f"(o_acc[(4) + 1]), "+f"(o_acc[(4) + 2]), "+f"(o_acc[(4) + 3])
                            : "r"(p_frag[12]), "r"(p_frag[(12) + 1]), "r"(p_frag[(12) + 2]), "r"(p_frag[(12) + 3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(v_frag[0]), "=r"(v_frag[1]), "=r"(v_frag[2]), "=r"(v_frag[3])
                            : "r"(ab_v + (unsigned int)((16 + v_key) * 256) + (unsigned int)((2 + lane_hi) * 16 ^ (16 + v_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[8]), "+f"(o_acc[(8) + 1]), "+f"(o_acc[(8) + 2]), "+f"(o_acc[(8) + 3])
                            : "r"(p_frag[4]), "r"(p_frag[(4) + 1]), "r"(p_frag[(4) + 2]), "r"(p_frag[(4) + 3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[8]), "+f"(o_acc[(8) + 1]), "+f"(o_acc[(8) + 2]), "+f"(o_acc[(8) + 3])
                            : "r"(p_frag[12]), "r"(p_frag[(12) + 1]), "r"(p_frag[(12) + 2]), "r"(p_frag[(12) + 3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[12]), "+f"(o_acc[(12) + 1]), "+f"(o_acc[(12) + 2]), "+f"(o_acc[(12) + 3])
                            : "r"(p_frag[4]), "r"(p_frag[(4) + 1]), "r"(p_frag[(4) + 2]), "r"(p_frag[(4) + 3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[12]), "+f"(o_acc[(12) + 1]), "+f"(o_acc[(12) + 2]), "+f"(o_acc[(12) + 3])
                            : "r"(p_frag[12]), "r"(p_frag[(12) + 1]), "r"(p_frag[(12) + 2]), "r"(p_frag[(12) + 3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(v_frag[0]), "=r"(v_frag[1]), "=r"(v_frag[2]), "=r"(v_frag[3])
                            : "r"(ab_v + (unsigned int)((16 + v_key) * 256) + (unsigned int)((4 + lane_hi) * 16 ^ (16 + v_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[16]), "+f"(o_acc[(16) + 1]), "+f"(o_acc[(16) + 2]), "+f"(o_acc[(16) + 3])
                            : "r"(p_frag[4]), "r"(p_frag[(4) + 1]), "r"(p_frag[(4) + 2]), "r"(p_frag[(4) + 3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[16]), "+f"(o_acc[(16) + 1]), "+f"(o_acc[(16) + 2]), "+f"(o_acc[(16) + 3])
                            : "r"(p_frag[12]), "r"(p_frag[(12) + 1]), "r"(p_frag[(12) + 2]), "r"(p_frag[(12) + 3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[20]), "+f"(o_acc[(20) + 1]), "+f"(o_acc[(20) + 2]), "+f"(o_acc[(20) + 3])
                            : "r"(p_frag[4]), "r"(p_frag[(4) + 1]), "r"(p_frag[(4) + 2]), "r"(p_frag[(4) + 3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[20]), "+f"(o_acc[(20) + 1]), "+f"(o_acc[(20) + 2]), "+f"(o_acc[(20) + 3])
                            : "r"(p_frag[12]), "r"(p_frag[(12) + 1]), "r"(p_frag[(12) + 2]), "r"(p_frag[(12) + 3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(v_frag[0]), "=r"(v_frag[1]), "=r"(v_frag[2]), "=r"(v_frag[3])
                            : "r"(ab_v + (unsigned int)((16 + v_key) * 256) + (unsigned int)((6 + lane_hi) * 16 ^ (16 + v_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[24]), "+f"(o_acc[(24) + 1]), "+f"(o_acc[(24) + 2]), "+f"(o_acc[(24) + 3])
                            : "r"(p_frag[4]), "r"(p_frag[(4) + 1]), "r"(p_frag[(4) + 2]), "r"(p_frag[(4) + 3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[24]), "+f"(o_acc[(24) + 1]), "+f"(o_acc[(24) + 2]), "+f"(o_acc[(24) + 3])
                            : "r"(p_frag[12]), "r"(p_frag[(12) + 1]), "r"(p_frag[(12) + 2]), "r"(p_frag[(12) + 3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[28]), "+f"(o_acc[(28) + 1]), "+f"(o_acc[(28) + 2]), "+f"(o_acc[(28) + 3])
                            : "r"(p_frag[4]), "r"(p_frag[(4) + 1]), "r"(p_frag[(4) + 2]), "r"(p_frag[(4) + 3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[28]), "+f"(o_acc[(28) + 1]), "+f"(o_acc[(28) + 2]), "+f"(o_acc[(28) + 3])
                            : "r"(p_frag[12]), "r"(p_frag[(12) + 1]), "r"(p_frag[(12) + 2]), "r"(p_frag[(12) + 3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(v_frag[0]), "=r"(v_frag[1]), "=r"(v_frag[2]), "=r"(v_frag[3])
                            : "r"(ab_v + (unsigned int)((16 + v_key) * 256) + (unsigned int)((8 + lane_hi) * 16 ^ (16 + v_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[32]), "+f"(o_acc[(32) + 1]), "+f"(o_acc[(32) + 2]), "+f"(o_acc[(32) + 3])
                            : "r"(p_frag[4]), "r"(p_frag[(4) + 1]), "r"(p_frag[(4) + 2]), "r"(p_frag[(4) + 3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[32]), "+f"(o_acc[(32) + 1]), "+f"(o_acc[(32) + 2]), "+f"(o_acc[(32) + 3])
                            : "r"(p_frag[12]), "r"(p_frag[(12) + 1]), "r"(p_frag[(12) + 2]), "r"(p_frag[(12) + 3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[36]), "+f"(o_acc[(36) + 1]), "+f"(o_acc[(36) + 2]), "+f"(o_acc[(36) + 3])
                            : "r"(p_frag[4]), "r"(p_frag[(4) + 1]), "r"(p_frag[(4) + 2]), "r"(p_frag[(4) + 3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[36]), "+f"(o_acc[(36) + 1]), "+f"(o_acc[(36) + 2]), "+f"(o_acc[(36) + 3])
                            : "r"(p_frag[12]), "r"(p_frag[(12) + 1]), "r"(p_frag[(12) + 2]), "r"(p_frag[(12) + 3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(v_frag[0]), "=r"(v_frag[1]), "=r"(v_frag[2]), "=r"(v_frag[3])
                            : "r"(ab_v + (unsigned int)((16 + v_key) * 256) + (unsigned int)((10 + lane_hi) * 16 ^ (16 + v_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[40]), "+f"(o_acc[(40) + 1]), "+f"(o_acc[(40) + 2]), "+f"(o_acc[(40) + 3])
                            : "r"(p_frag[4]), "r"(p_frag[(4) + 1]), "r"(p_frag[(4) + 2]), "r"(p_frag[(4) + 3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[40]), "+f"(o_acc[(40) + 1]), "+f"(o_acc[(40) + 2]), "+f"(o_acc[(40) + 3])
                            : "r"(p_frag[12]), "r"(p_frag[(12) + 1]), "r"(p_frag[(12) + 2]), "r"(p_frag[(12) + 3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[44]), "+f"(o_acc[(44) + 1]), "+f"(o_acc[(44) + 2]), "+f"(o_acc[(44) + 3])
                            : "r"(p_frag[4]), "r"(p_frag[(4) + 1]), "r"(p_frag[(4) + 2]), "r"(p_frag[(4) + 3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[44]), "+f"(o_acc[(44) + 1]), "+f"(o_acc[(44) + 2]), "+f"(o_acc[(44) + 3])
                            : "r"(p_frag[12]), "r"(p_frag[(12) + 1]), "r"(p_frag[(12) + 2]), "r"(p_frag[(12) + 3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(v_frag[0]), "=r"(v_frag[1]), "=r"(v_frag[2]), "=r"(v_frag[3])
                            : "r"(ab_v + (unsigned int)((16 + v_key) * 256) + (unsigned int)((12 + lane_hi) * 16 ^ (16 + v_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[48]), "+f"(o_acc[(48) + 1]), "+f"(o_acc[(48) + 2]), "+f"(o_acc[(48) + 3])
                            : "r"(p_frag[4]), "r"(p_frag[(4) + 1]), "r"(p_frag[(4) + 2]), "r"(p_frag[(4) + 3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[48]), "+f"(o_acc[(48) + 1]), "+f"(o_acc[(48) + 2]), "+f"(o_acc[(48) + 3])
                            : "r"(p_frag[12]), "r"(p_frag[(12) + 1]), "r"(p_frag[(12) + 2]), "r"(p_frag[(12) + 3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[52]), "+f"(o_acc[(52) + 1]), "+f"(o_acc[(52) + 2]), "+f"(o_acc[(52) + 3])
                            : "r"(p_frag[4]), "r"(p_frag[(4) + 1]), "r"(p_frag[(4) + 2]), "r"(p_frag[(4) + 3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[52]), "+f"(o_acc[(52) + 1]), "+f"(o_acc[(52) + 2]), "+f"(o_acc[(52) + 3])
                            : "r"(p_frag[12]), "r"(p_frag[(12) + 1]), "r"(p_frag[(12) + 2]), "r"(p_frag[(12) + 3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(v_frag[0]), "=r"(v_frag[1]), "=r"(v_frag[2]), "=r"(v_frag[3])
                            : "r"(ab_v + (unsigned int)((16 + v_key) * 256) + (unsigned int)((14 + lane_hi) * 16 ^ (16 + v_key & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[56]), "+f"(o_acc[(56) + 1]), "+f"(o_acc[(56) + 2]), "+f"(o_acc[(56) + 3])
                            : "r"(p_frag[4]), "r"(p_frag[(4) + 1]), "r"(p_frag[(4) + 2]), "r"(p_frag[(4) + 3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[56]), "+f"(o_acc[(56) + 1]), "+f"(o_acc[(56) + 2]), "+f"(o_acc[(56) + 3])
                            : "r"(p_frag[12]), "r"(p_frag[(12) + 1]), "r"(p_frag[(12) + 2]), "r"(p_frag[(12) + 3]), "r"(v_frag[0]), "r"(v_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[60]), "+f"(o_acc[(60) + 1]), "+f"(o_acc[(60) + 2]), "+f"(o_acc[(60) + 3])
                            : "r"(p_frag[4]), "r"(p_frag[(4) + 1]), "r"(p_frag[(4) + 2]), "r"(p_frag[(4) + 3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(o_acc[60]), "+f"(o_acc[(60) + 1]), "+f"(o_acc[(60) + 2]), "+f"(o_acc[(60) + 3])
                            : "r"(p_frag[12]), "r"(p_frag[(12) + 1]), "r"(p_frag[(12) + 2]), "r"(p_frag[(12) + 3]), "r"(v_frag[2]), "r"(v_frag[(2) + 1]));
                    }
                    asm volatile("barrier.sync 2, 64;" ::: "memory");
                }
                asm volatile("cp.async.wait_group 0;");
                #pragma unroll
                for (int pb_sh = 0; pb_sh < 2; pb_sh++) {
                    float _shfl_xor_sync_153 = __shfl_xor_sync(0xFFFFFFFF, stat[1], 1 << pb_sh);
                    stat[1] = stat[1] + _shfl_xor_sync_153;
                    float _shfl_xor_sync_154 = __shfl_xor_sync(0xFFFFFFFF, stat[3], 1 << pb_sh);
                    stat[3] = stat[3] + _shfl_xor_sync_154;
                }
                int pb_row = (split * 8 + head) * 32 + warp * 16 + lane / 4;
                #pragma unroll
                for (int pb_n = 0; pb_n < 16; pb_n++) {
                    {
                        float2 _v2 = make_float2(o_acc[4 * pb_n + 0], o_acc[4 * pb_n + 1]);
                        *reinterpret_cast<float2*>(o_part + pb_row * 128 + 8 * pb_n + 2 * (lane % 4)) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(o_acc[4 * pb_n + 2 + 0], o_acc[4 * pb_n + 2 + 1]);
                        *reinterpret_cast<float2*>(o_part + (pb_row + 8) * 128 + 8 * pb_n + 2 * (lane % 4)) = _v2;
                    }
                }
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %3, 0; @p_ st.global.v2.f32 [%0], {%1, %2}; }" :: "l"(ml_part + (pb_row * 2)), "f"(stat[(0) + 0]), "f"(stat[(0) + 1]), "r"((unsigned int)(lane % 4 == 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %3, 0; @p_ st.global.v2.f32 [%0], {%1, %2}; }" :: "l"(ml_part + ((pb_row + 8) * 2)), "f"(stat[(2) + 0]), "f"(stat[(2) + 1]), "r"((unsigned int)(lane % 4 == 0)) : "memory");
                __threadfence();
                asm volatile("barrier.sync 2, 64;" ::: "memory");
                if (tid == 0) {
                    uint32_t arrival_6;
                    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
                        : "=r"(arrival_6) : "l"(&counters[302 + l * 8 + head]), "r"(static_cast<uint32_t>(4)) : "memory");
                    da_last[0] = ((arrival_6 == 4) ? 1 : 0);
                }
                asm volatile("barrier.sync 2, 64;" ::: "memory");
                int finished_7 = da_last[0];
                if (finished_7 != 0) {
                    __threadfence();
                    #pragma unroll 1
                    for (int mg_i = 0; mg_i < 8; mg_i++) {
                        int mg_r = (mg_i * 2 + warp) * 2 + lane / 16;
                        int mg_t = mg_r / 4;
                        int mg_head = head * 4 + mg_r % 4;
                        alignas(8) float mg_stat[2];
                        float mg_top = -CUDART_INF_F;
                        #pragma unroll 1
                        for (int mg_s = 0; mg_s < filled_splits; mg_s++) {
                            {
                                unsigned _v2_155_0;
                                unsigned _v2_155_1;
                                asm volatile("ld.global.cg.v2.b32 {%0, %1}, [%2];"
                                    : "=r"(_v2_155_0), "=r"(_v2_155_1) : "l"((const void*)(ml_part + (((mg_s * 8 + head) * 32 + mg_r) * 2))) : "memory");
                                mg_stat[0 + 0] = __uint_as_float(_v2_155_0);
                                mg_stat[0 + 1] = __uint_as_float(_v2_155_1);
                            }
                            mg_top = fmaxf(mg_top, mg_stat[0]);
                        }
                        alignas(8) float mg_o[8];
                        alignas(8) float mg_part[8];
                        #pragma unroll
                        for (int mg_z = 0; mg_z < 8; mg_z++) {
                            mg_o[mg_z] = 0.0f;
                        }
                        float mg_sum = 0.0f;
                        #pragma unroll 1
                        for (int mg_u = 0; mg_u < filled_splits; mg_u++) {
                            int mg_src = (mg_u * 8 + head) * 32 + mg_r;
                            {
                                unsigned _v2_156_0;
                                unsigned _v2_156_1;
                                asm volatile("ld.global.cg.v2.b32 {%0, %1}, [%2];"
                                    : "=r"(_v2_156_0), "=r"(_v2_156_1) : "l"((const void*)(ml_part + (mg_src * 2))) : "memory");
                                mg_stat[0 + 0] = __uint_as_float(_v2_156_0);
                                mg_stat[0 + 1] = __uint_as_float(_v2_156_1);
                            }
                            float mg_weight = approx_exp2(mg_stat[0] - mg_top);
                            mg_sum = __fmaf_rn(mg_weight, mg_stat[1], mg_sum);
                            #pragma unroll
                            for (int mg_h = 0; mg_h < 2; mg_h++) {
                                {
                                    unsigned _v4_157_0;
                                    unsigned _v4_157_1;
                                    unsigned _v4_157_2;
                                    unsigned _v4_157_3;
                                    asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                        : "=r"(_v4_157_0), "=r"(_v4_157_1), "=r"(_v4_157_2), "=r"(_v4_157_3) : "l"((const void*)(o_part + (mg_src * 128 + chunk_1 * 8 + 4 * mg_h))) : "memory");
                                    mg_part[4 * mg_h + 0] = __uint_as_float(_v4_157_0);
                                    mg_part[4 * mg_h + 1] = __uint_as_float(_v4_157_1);
                                    mg_part[4 * mg_h + 2] = __uint_as_float(_v4_157_2);
                                    mg_part[4 * mg_h + 3] = __uint_as_float(_v4_157_3);
                                }
                            }
                            #pragma unroll
                            for (int mg_k = 0; mg_k < 8; mg_k++) {
                                mg_o[mg_k] = __fmaf_rn(mg_weight, mg_part[mg_k], mg_o[mg_k]);
                            }
                        }
                        #pragma unroll
                        for (int mg_g = 0; mg_g < 8; mg_g++) {
                            float _fdiv_158 = __fdiv_rn(mg_o[mg_g], mg_sum);
                            mg_o[mg_g] = _fdiv_158;
                        }
                        alignas(8) unsigned int mg_words[4];
                        #pragma unroll
                        for (int _lp = 0; _lp < 4; _lp++) {
                            __half2 _h2 = __float22half2_rn(make_float2(mg_o[_lp*2 + 0], mg_o[_lp*2+1 + 0]));
                            mg_words[_lp] = *(uint32_t*)&_h2;
                        }
                        reinterpret_cast<int4*>(reinterpret_cast<unsigned int*>(o) + (mg_t * 2048 + mg_head * 64 + chunk_1 * 4))[0] = reinterpret_cast<int4*>(mg_words)[0];
                    }
                }
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        if (warp == 4) {
            if (elect_sync()) {
                asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(bar) + (20 + l))), "r"(static_cast<unsigned int>(1)) : "memory");
                unsigned int _arrived_6_first;
                asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_6_first) : "l"(bar + (20 + l)) : "memory");
                unsigned int _arrived_6 = _arrived_6_first;
                while (static_cast<unsigned int>(_arrived_6 - static_cast<unsigned int>((unsigned int)num_bids)) >= static_cast<unsigned int>(2147483648u)) {
                    asm volatile("nanosleep.u32 %0;" :: "r"(16));
                    unsigned int _arrived_6_next;
                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_6_next) : "l"(bar + (20 + l)) : "memory");
                    _arrived_6 = _arrived_6_next;
                }
                asm volatile("fence.acquire.gpu;" ::: "memory");
            }
        }
        __syncthreads();
        float g_o = (layer_gx + l * 10)[4];
        #pragma unroll 1
        for (int o_item = bid; o_item < 8; o_item += G) {
            int blk_2 = o_item * 256 + tid;
            if (blk_2 < 2048) {
                alignas(8) unsigned int words_2[8];
                #pragma unroll
                for (int h_16 = 0; h_16 < 2; h_16++) {
                    {
                        uint4 _uv4_159 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(o) + (blk_2 * 8 + h_16 * 4) + 0);
                        words_2[h_16 * 4 + 0] = _uv4_159.x;
                        words_2[h_16 * 4 + 1] = _uv4_159.y;
                        words_2[h_16 * 4 + 2] = _uv4_159.z;
                        words_2[h_16 * 4 + 3] = _uv4_159.w;
                    }
                }
                alignas(8) float vals_2[16];
                #pragma unroll
                for (int _pair = 0; _pair < 8; _pair++) {
                    asm volatile(
                        "{\n\t"
                        ".reg .b16 h_lo, h_hi;\n\t"
                        ".reg .b32 f_lo, f_hi;\n\t"
                        "mov.b32 {h_lo, h_hi}, %1;\n\t"
                        "cvt.f32.f16 f_lo, h_lo;\n\t"
                        "cvt.f32.f16 f_hi, h_hi;\n\t"
                        "mov.b64 %0, {f_lo, f_hi};\n\t"
                        "}\n"
                        : "=l"(*reinterpret_cast<unsigned long long*>(&vals_2[_pair * 2]))
                        : "r"(words_2[_pair]));
                }
                float q_amax_3 = 0.0f;
                #pragma unroll
                for (int i_22 = 0; i_22 < 16; i_22++) {
                    float _abs_160;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_160) : "f"(vals_2[i_22]));
                    q_amax_3 = max_noftz(q_amax_3, _abs_160);
                }
                float q_v_3 = __fdiv_rn(q_amax_3, mul_f32_rn_noftz(g_o, 6.0f));
                uint16_t q_sf_pair_3;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_3) : "f"(0.0f), "f"(q_v_3));
                unsigned int q_sf_byte_3 = (unsigned int)q_sf_pair_3 & 255;
                uint16_t _e4m3x2_decode_162 = (uint16_t)(q_sf_byte_3 & 0xFFu);
                uint32_t _f16x2_decode_162;
                float _fp8_e4m3_decode_161;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_162) : "h"(_e4m3x2_decode_162));
                uint16_t _f16_decode_162 = (uint16_t)_f16x2_decode_162;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_161) : "h"(_f16_decode_162));
                float q_scale_3;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_3) : "f"(_fp8_e4m3_decode_161), "f"(g_o));
                float _fdiv_163 = __fdiv_rn(1.0f, q_scale_3);
                float q_rcp_3 = ((q_sf_byte_3 != 0) ? _fdiv_163 : 0.0f);
                #pragma unroll
                for (int i_23 = 0; i_23 < 16; i_23++) {
                    vals_2[i_23] = mul_f32_rn_noftz(vals_2[i_23], q_rcp_3);
                }
                alignas(8) unsigned int q_codes_3[2];
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_3[0]) : "f"(vals_2[0]), "f"(vals_2[1]), "f"(vals_2[2]), "f"(vals_2[3]), "f"(vals_2[4]), "f"(vals_2[5]), "f"(vals_2[6]), "f"(vals_2[7]));
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_3[1]) : "f"(vals_2[8]), "f"(vals_2[9]), "f"(vals_2[10]), "f"(vals_2[11]), "f"(vals_2[12]), "f"(vals_2[13]), "f"(vals_2[14]), "f"(vals_2[15]));
                reinterpret_cast<int2*>(reinterpret_cast<unsigned int*>(xo) + blk_2 * 2)[0] = reinterpret_cast<int2*>(q_codes_3)[0];
                *(reinterpret_cast<unsigned char*>(sxo + blk_2) + (0)) = (unsigned char)(q_sf_byte_3);
            }
        }
        asm volatile("fence.proxy.async.global;" ::: "memory");
        __syncthreads();
        if (warp == 4) {
            if (elect_sync()) {
                asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(bar) + (25 + l))), "r"(static_cast<unsigned int>(1)) : "memory");
                unsigned int _arrived_7_first;
                asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_7_first) : "l"(bar + (25 + l)) : "memory");
                unsigned int _arrived_7 = _arrived_7_first;
                while (static_cast<unsigned int>(_arrived_7 - static_cast<unsigned int>((unsigned int)num_bids)) >= static_cast<unsigned int>(2147483648u)) {
                    asm volatile("nanosleep.u32 %0;" :: "r"(16));
                    unsigned int _arrived_7_next;
                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_7_next) : "l"(bar + (25 + l)) : "memory");
                    _arrived_7 = _arrived_7_next;
                }
                asm volatile("fence.acquire.gpu;" ::: "memory");
                asm volatile("fence.proxy.async.global;" ::: "memory");
            }
        }
        __syncthreads();
        float s_o = (layer_gx + l * 10)[4] * (layer_gw + l * 10)[4];
        if (warp == 4) {
            #pragma unroll 1
            for (int item_22 = bid; item_22 < 40; item_22 += G) {
                int load_tile_7 = item_22;
                int k_first_7 = 0;
                #pragma unroll 1
                for (int kt_14 = 0; kt_14 < 16; kt_14++) {
                    mbarrier_wait(w_empty_addr + (w_load) * 8, _phase_w_empty);
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(w_full_addr + (w_load) * 8, 27648);
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(W_addr + w_load * 16384), "l"((&o_W)), "r"((k_first_7 + kt_14) * 128), "r"(load_tile_7 * 128), "r"(l),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(SW_addr + w_load * 2048), "l"((&o_SW)), "r"((k_first_7 + kt_14) * 16), "r"(load_tile_7 * 128), "r"(l),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(X_addr + w_load * 8192), "l"((&XO)), "r"((k_first_7 + kt_14) * 128), "r"(0),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(SX_addr + w_load * 1024), "l"((&SXO)), "r"((k_first_7 + kt_14) * 16), "r"(0),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    }
                    w_load += 1;
                    if (w_load == 6) { w_load = 0; _phase_w_empty ^= 1; }
                }
            }
        }
        if (warp == 5) {
            alignas(8) unsigned int ph_sf_rows_6[24];
            #pragma unroll 1
            for (int item_23 = bid; item_23 < 40; item_23 += G) {
                int acc_base_12 = (int)acc_mma * 64;
                mbarrier_wait(acc_empty_addr + (acc_mma) * 8, _phase_acc_empty);
                #pragma unroll 1
                for (int kt_15 = 0; kt_15 < 16; kt_15++) {
                    mbarrier_wait(w_full_addr + (w_mma) * 8, _phase_w_full);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_6[0])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_6[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_6[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_6[(0) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)(lane * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_6[4])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_6[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_6[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_6[(4) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((32 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_6[8])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_6[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_6[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_6[(8) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((64 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_6[12])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_6[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_6[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_6[(12) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((96 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_6[16])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_6[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_6[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_6[(16) + 3]))
                        : "r"(SX_addr + w_mma * 1024 + (unsigned int)(lane * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_6[20])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_6[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_6[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_6[(20) + 3]))
                        : "r"(SX_addr + w_mma * 1024 + (unsigned int)((32 + lane) * 16)));
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(lane * 16)), "r"(ph_sf_rows_6[0]), "r"(ph_sf_rows_6[4]), "r"(ph_sf_rows_6[8]), "r"(ph_sf_rows_6[12]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(lane * 16)), "r"(ph_sf_rows_6[16]), "r"(ph_sf_rows_6[20]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(512 + lane * 16)), "r"(ph_sf_rows_6[1]), "r"(ph_sf_rows_6[5]), "r"(ph_sf_rows_6[9]), "r"(ph_sf_rows_6[13]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(512 + lane * 16)), "r"(ph_sf_rows_6[17]), "r"(ph_sf_rows_6[21]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(1024 + lane * 16)), "r"(ph_sf_rows_6[2]), "r"(ph_sf_rows_6[6]), "r"(ph_sf_rows_6[10]), "r"(ph_sf_rows_6[14]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(1024 + lane * 16)), "r"(ph_sf_rows_6[18]), "r"(ph_sf_rows_6[22]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(1536 + lane * 16)), "r"(ph_sf_rows_6[3]), "r"(ph_sf_rows_6[7]), "r"(ph_sf_rows_6[11]), "r"(ph_sf_rows_6[15]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(1536 + lane * 16)), "r"(ph_sf_rows_6[19]), "r"(ph_sf_rows_6[23]), "r"(0), "r"(0) : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    int sf_col_6 = (int)w_mma * 16;
                    int init_flag_6 = ((kt_15 == 0) ? 1 : 0);
                    if (elect_sync()) {
                        mbarrier_arrive(w_empty_addr + (w_mma) * 8);
                        tcgen05_cp_32x128b_warpx4(tmem_sfa + w_mma * 16, make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 4), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 32)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 8), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 64)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 12), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 96)));
                        tcgen05_cp_32x128b_warpx4(tmem_sfb + w_mma * 16, make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 4), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 32)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 8), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 64)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 12), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 96)));
                        int _smem_desc_lo_164 = (((W_addr) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_165 = (((X_addr) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_164) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_165) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_12)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + sf_col_6 + 0, tmem_sfb + sf_col_6 + 0, ((init_flag_6) ? 0 : 1));
                        }
                        int _smem_desc_lo_166 = (((W_addr + 32) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_167 = (((X_addr + 32) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_166) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_167) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_12)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_6 + 4) + 0, tmem_sfb + (sf_col_6 + 4) + 0, 1);
                        }
                        int _smem_desc_lo_168 = (((W_addr + 64) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_169 = (((X_addr + 64) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_168) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_169) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_12)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_6 + 8) + 0, tmem_sfb + (sf_col_6 + 8) + 0, 1);
                        }
                        int _smem_desc_lo_170 = (((W_addr + 96) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_171 = (((X_addr + 96) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_170) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_171) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_12)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_6 + 12) + 0, tmem_sfb + (sf_col_6 + 12) + 0, 1);
                        }
                        tcgen05_commit(w_empty_addr + (w_mma) * 8);
                    }
                    w_mma += 1;
                    if (w_mma == 6) { w_mma = 0; _phase_w_full ^= 1; }
                }
                elect_commit(acc_full_addr + (acc_mma) * 8);
                acc_mma += 1;
                if (acc_mma == 2) { acc_mma = 0; _phase_acc_empty ^= 1; }
            }
        }
        if (warp < 4) {
            alignas(8) float ph_accum_6[64];
            alignas(8) float ph_part_6[4];
            #pragma unroll 1
            for (int item_24 = bid; item_24 < 40; item_24 += G) {
                int tile_7 = item_24;
                int acc_base_13 = (int)acc_epi * 64;
                int lane_addr_6 = taddr + (unsigned int)(warp * 32 << 16) + (unsigned int)acc_base_13;
                mbarrier_wait(acc_full_addr + (acc_epi) * 8, _phase_acc_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(ph_accum_6[0]), "=f"(ph_accum_6[1]), "=f"(ph_accum_6[2]), "=f"(ph_accum_6[3]), "=f"(ph_accum_6[4]), "=f"(ph_accum_6[5]), "=f"(ph_accum_6[6]), "=f"(ph_accum_6[7]), "=f"(ph_accum_6[8]), "=f"(ph_accum_6[9]), "=f"(ph_accum_6[10]), "=f"(ph_accum_6[11]), "=f"(ph_accum_6[12]), "=f"(ph_accum_6[13]), "=f"(ph_accum_6[14]), "=f"(ph_accum_6[15]), "=f"(ph_accum_6[16]), "=f"(ph_accum_6[17]), "=f"(ph_accum_6[18]), "=f"(ph_accum_6[19]), "=f"(ph_accum_6[20]), "=f"(ph_accum_6[21]), "=f"(ph_accum_6[22]), "=f"(ph_accum_6[23]), "=f"(ph_accum_6[24]), "=f"(ph_accum_6[25]), "=f"(ph_accum_6[26]), "=f"(ph_accum_6[27]), "=f"(ph_accum_6[28]), "=f"(ph_accum_6[29]), "=f"(ph_accum_6[30]), "=f"(ph_accum_6[31])
                    : "r"(lane_addr_6));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(ph_accum_6[32]), "=f"(ph_accum_6[33]), "=f"(ph_accum_6[34]), "=f"(ph_accum_6[35]), "=f"(ph_accum_6[36]), "=f"(ph_accum_6[37]), "=f"(ph_accum_6[38]), "=f"(ph_accum_6[39]), "=f"(ph_accum_6[40]), "=f"(ph_accum_6[41]), "=f"(ph_accum_6[42]), "=f"(ph_accum_6[43]), "=f"(ph_accum_6[44]), "=f"(ph_accum_6[45]), "=f"(ph_accum_6[46]), "=f"(ph_accum_6[47]), "=f"(ph_accum_6[48]), "=f"(ph_accum_6[49]), "=f"(ph_accum_6[50]), "=f"(ph_accum_6[51]), "=f"(ph_accum_6[52]), "=f"(ph_accum_6[53]), "=f"(ph_accum_6[54]), "=f"(ph_accum_6[55]), "=f"(ph_accum_6[56]), "=f"(ph_accum_6[57]), "=f"(ph_accum_6[58]), "=f"(ph_accum_6[59]), "=f"(ph_accum_6[60]), "=f"(ph_accum_6[61]), "=f"(ph_accum_6[62]), "=f"(ph_accum_6[63])
                    : "r"(lane_addr_6 + 32));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(acc_empty_addr + (acc_epi) * 8);
                acc_epi += 1;
                if (acc_epi == 2) { acc_epi = 0; _phase_acc_full ^= 1; }
                int finished_8 = 1;
                if (finished_8 != 0) {
                    #pragma unroll
                    for (int m_6 = 0; m_6 < 64; m_6++) {
                        if (8 > m_6) {
                            *(reinterpret_cast<__half*>(ao) + (m_6 * 5120 + tile_7 * 128 + tid)) = (__half)(ph_accum_6[m_6] * s_o);
                        }
                    }
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        __syncthreads();
        if (warp == 4) {
            if (elect_sync()) {
                asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(bar) + (30 + l))), "r"(static_cast<unsigned int>(1)) : "memory");
                unsigned int _arrived_8_first;
                asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_8_first) : "l"(bar + (30 + l)) : "memory");
                unsigned int _arrived_8 = _arrived_8_first;
                while (static_cast<unsigned int>(_arrived_8 - static_cast<unsigned int>((unsigned int)num_bids)) >= static_cast<unsigned int>(2147483648u)) {
                    asm volatile("nanosleep.u32 %0;" :: "r"(16));
                    unsigned int _arrived_8_next;
                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_8_next) : "l"(bar + (30 + l)) : "memory");
                    _arrived_8 = _arrived_8_next;
                }
                asm volatile("fence.acquire.gpu;" ::: "memory");
            }
        }
        __syncthreads();
        if (warp < 4) {
            #pragma unroll 1
            for (int item_25 = bid; item_25 < 40; item_25 += G) {
                int row_3 = item_25 / 5;
                int chunk_2 = item_25 % 5 * 128 + tid;
                alignas(8) float s_9[8];
                #pragma unroll
                for (int i_24 = 0; i_24 < 8; i_24++) {
                    s_9[i_24] = 0.0f;
                }
                alignas(8) unsigned int cs_xw_1[4];
                alignas(8) unsigned int cs_bw_1[4];
                alignas(8) float cs_xv_1[8];
                alignas(8) float cs_bv_1[8];
                int cs_coef_at_1 = row_3 * 640 + 320 + chunk_2 / 4;
                int cs_high_1 = chunk_2 & 2;
                #pragma unroll
                for (int cs_tap_1 = 0; cs_tap_1 < 2; cs_tap_1++) {
                    if (row_3 >= cs_tap_1) {
                        {
                            uint4 _uv4_172 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(ao) + ((row_3 - cs_tap_1) * 2560 + chunk_2 * 4) + 0);
                            cs_xw_1[0 + 0] = _uv4_172.x;
                            cs_xw_1[0 + 1] = _uv4_172.y;
                            cs_xw_1[0 + 2] = _uv4_172.z;
                            cs_xw_1[0 + 3] = _uv4_172.w;
                        }
                        {
                            uint4 _uv4_173 = *reinterpret_cast<const uint4*>(attn_base + l * 10240 + ((2 + cs_tap_1) * 2560 + chunk_2 * 4) + 0);
                            cs_bw_1[0 + 0] = _uv4_173.x;
                            cs_bw_1[0 + 1] = _uv4_173.y;
                            cs_bw_1[0 + 2] = _uv4_173.z;
                            cs_bw_1[0 + 3] = _uv4_173.w;
                        }
                        unsigned int cs_cw_1 = c_w[cs_coef_at_1 + cs_tap_1 * 160];
                        unsigned int cs_half_1 = ((cs_high_1 != 0) ? cs_cw_1 >> 16 : cs_cw_1);
                        float cs_coef_1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(cs_coef_1) : "h"((uint16_t)(cs_half_1)));
                        #pragma unroll
                        for (int _pair = 0; _pair < 4; _pair++) {
                            asm volatile(
                                "{\n\t"
                                ".reg .b16 h_lo, h_hi;\n\t"
                                ".reg .b32 f_lo, f_hi;\n\t"
                                "mov.b32 {h_lo, h_hi}, %1;\n\t"
                                "cvt.f32.f16 f_lo, h_lo;\n\t"
                                "cvt.f32.f16 f_hi, h_hi;\n\t"
                                "mov.b64 %0, {f_lo, f_hi};\n\t"
                                "}\n"
                                : "=l"(*reinterpret_cast<unsigned long long*>(&cs_xv_1[_pair * 2]))
                                : "r"(cs_xw_1[_pair]));
                        }
                        #pragma unroll
                        for (int _pair = 0; _pair < 4; _pair++) {
                            asm volatile(
                                "{\n\t"
                                ".reg .b16 h_lo, h_hi;\n\t"
                                ".reg .b32 f_lo, f_hi;\n\t"
                                "mov.b32 {h_lo, h_hi}, %1;\n\t"
                                "cvt.f32.f16 f_lo, h_lo;\n\t"
                                "cvt.f32.f16 f_hi, h_hi;\n\t"
                                "mov.b64 %0, {f_lo, f_hi};\n\t"
                                "}\n"
                                : "=l"(*reinterpret_cast<unsigned long long*>(&cs_bv_1[_pair * 2]))
                                : "r"(cs_bw_1[_pair]));
                        }
                        #pragma unroll
                        for (int cs_i_1 = 0; cs_i_1 < 8; cs_i_1++) {
                            float _add_174;
                            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_174) : "f"(cs_bv_1[cs_i_1]), "f"(cs_coef_1));
                            s_9[cs_i_1] = __fmaf_rn(_add_174, cs_xv_1[cs_i_1], s_9[cs_i_1]);
                        }
                    }
                }
                int at_2 = row_3 * 5120 + chunk_2 * 8;
                alignas(8) float h_17[8];
                #pragma unroll
                for (int q_0 = 0; q_0 < 2; q_0++) {
                    {
                        float4 _v4 = *reinterpret_cast<const float4*>(h + (at_2 + q_0 * 4) + 0);
                        h_17[q_0 * 4 + 0] = _v4.x;
                        h_17[q_0 * 4 + 1] = _v4.y;
                        h_17[q_0 * 4 + 2] = _v4.z;
                        h_17[q_0 * 4 + 3] = _v4.w;
                    }
                }
                #pragma unroll
                for (int i_25 = 0; i_25 < 8; i_25++) {
                    float _add_176;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_176) : "f"(s_9[i_25]), "f"(h_17[i_25]));
                    h_17[i_25] = _add_176;
                }
                #pragma unroll
                for (int q_1 = 0; q_1 < 2; q_1++) {
                    {
                        float4 _v4 = make_float4(h_17[q_1 * 4 + 0], h_17[q_1 * 4 + 1], h_17[q_1 * 4 + 2], h_17[q_1 * 4 + 3]);
                        *reinterpret_cast<float4*>((h + (at_2 + q_1 * 4)) + 0) = _v4;
                    }
                }
            }
        }
        __syncthreads();
        if (warp == 4) {
            if (elect_sync()) {
                asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(bar) + (35 + l))), "r"(static_cast<unsigned int>(1)) : "memory");
                unsigned int _arrived_9_first;
                asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_9_first) : "l"(bar + (35 + l)) : "memory");
                unsigned int _arrived_9 = _arrived_9_first;
                while (static_cast<unsigned int>(_arrived_9 - static_cast<unsigned int>((unsigned int)num_bids)) >= static_cast<unsigned int>(2147483648u)) {
                    asm volatile("nanosleep.u32 %0;" :: "r"(16));
                    unsigned int _arrived_9_next;
                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_9_next) : "l"(bar + (35 + l)) : "memory");
                    _arrived_9 = _arrived_9_next;
                }
                asm volatile("fence.acquire.gpu;" ::: "memory");
            }
        }
        __syncthreads();
        alignas(8) float pv[16];
        alignas(8) float pv_hi[16];
        alignas(8) unsigned int ww_1[8];
        #pragma unroll
        for (int h_18 = 0; h_18 < 2; h_18++) {
            {
                uint4 _uv4_177 = *reinterpret_cast<const uint4*>(norm_post + l * 2560 + (tid * 8 + h_18 * 4) + 0);
                ww_1[h_18 * 4 + 0] = _uv4_177.x;
                ww_1[h_18 * 4 + 1] = _uv4_177.y;
                ww_1[h_18 * 4 + 2] = _uv4_177.z;
                ww_1[h_18 * 4 + 3] = _uv4_177.w;
            }
        }
        #pragma unroll
        for (int _pair = 0; _pair < 8; _pair++) {
            asm volatile(
                "{\n\t"
                ".reg .b16 h_lo, h_hi;\n\t"
                ".reg .b32 f_lo, f_hi;\n\t"
                "mov.b32 {h_lo, h_hi}, %1;\n\t"
                "cvt.f32.f16 f_lo, h_lo;\n\t"
                "cvt.f32.f16 f_hi, h_hi;\n\t"
                "mov.b64 %0, {f_lo, f_hi};\n\t"
                "}\n"
                : "=l"(*reinterpret_cast<unsigned long long*>(&pv[_pair * 2]))
                : "r"(ww_1[_pair]));
        }
        if (tid < 64) {
            #pragma unroll
            for (int h_19 = 0; h_19 < 2; h_19++) {
                {
                    uint4 _uv4_178 = *reinterpret_cast<const uint4*>(norm_post + l * 2560 + ((tid + 256) * 8 + h_19 * 4) + 0);
                    ww_1[h_19 * 4 + 0] = _uv4_178.x;
                    ww_1[h_19 * 4 + 1] = _uv4_178.y;
                    ww_1[h_19 * 4 + 2] = _uv4_178.z;
                    ww_1[h_19 * 4 + 3] = _uv4_178.w;
                }
            }
            #pragma unroll
            for (int _pair = 0; _pair < 8; _pair++) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 h_lo, h_hi;\n\t"
                    ".reg .b32 f_lo, f_hi;\n\t"
                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                    "}\n"
                    : "=l"(*reinterpret_cast<unsigned long long*>(&pv_hi[_pair * 2]))
                    : "r"(ww_1[_pair]));
            }
        }
        #pragma unroll 1
        for (int row_4 = bid; row_4 < 8; row_4 += G) {
            int at_3 = row_4 * 2560 + tid * 8;
            int at_f_2 = row_4 * 5120 + tid * 16;
            alignas(8) float xv_2[16];
            alignas(8) float xv_hi_2[16];
            #pragma unroll
            for (int h_20 = 0; h_20 < 4; h_20++) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(h + (at_f_2 + h_20 * 4) + 0);
                    xv_2[h_20 * 4 + 0] = _v4.x;
                    xv_2[h_20 * 4 + 1] = _v4.y;
                    xv_2[h_20 * 4 + 2] = _v4.z;
                    xv_2[h_20 * 4 + 3] = _v4.w;
                }
            }
            if (tid < 64) {
                #pragma unroll
                for (int h_21 = 0; h_21 < 4; h_21++) {
                    {
                        float4 _v4 = *reinterpret_cast<const float4*>(h + (at_f_2 + 4096 + h_21 * 4) + 0);
                        xv_hi_2[h_21 * 4 + 0] = _v4.x;
                        xv_hi_2[h_21 * 4 + 1] = _v4.y;
                        xv_hi_2[h_21 * 4 + 2] = _v4.z;
                        xv_hi_2[h_21 * 4 + 3] = _v4.w;
                    }
                }
            }
            float total_2 = 0.0f;
            #pragma unroll
            for (int i_26 = 0; i_26 < 16; i_26++) {
                total_2 = __fmaf_rn(xv_2[i_26], xv_2[i_26], total_2);
            }
            if (tid < 64) {
                #pragma unroll
                for (int i_27 = 0; i_27 < 16; i_27++) {
                    total_2 = __fmaf_rn(xv_hi_2[i_27], xv_hi_2[i_27], total_2);
                }
            }
            #pragma unroll
            for (int step_2 = 0; step_2 < 5; step_2++) {
                float _shfl_xor_sync_181 = __shfl_xor_sync(0xFFFFFFFF, total_2, 16 >> step_2);
                total_2 += _shfl_xor_sync_181;
            }
            if (lane == 0) {
                norm_partials[warp] = total_2;
            }
            __syncthreads();
            float row_sum_2 = 0.0f;
            #pragma unroll
            for (int w_2 = 0; w_2 < 8; w_2++) {
                row_sum_2 += norm_partials[w_2];
            }
            float _fdiv_182 = __fdiv_rn(row_sum_2, 5120.0f);
            float rms_2;
            asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(rms_2) : "f"(_fdiv_182 + 1e-06f));
            alignas(8) float nv_2[16];
            #pragma unroll
            for (int i_28 = 0; i_28 < 16; i_28++) {
                float _fdiv_183 = __fdiv_rn(xv_2[i_28], rms_2);
                nv_2[i_28] = _fdiv_183;
            }
            alignas(8) unsigned int nw_2[8];
            #pragma unroll
            for (int _lp = 0; _lp < 8; _lp++) {
                __half2 _h2 = __float22half2_rn(make_float2(nv_2[_lp*2 + 0], nv_2[_lp*2+1 + 0]));
                nw_2[_lp] = *(uint32_t*)&_h2;
            }
            alignas(8) float n16_2[16];
            #pragma unroll
            for (int _pair = 0; _pair < 8; _pair++) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 h_lo, h_hi;\n\t"
                    ".reg .b32 f_lo, f_hi;\n\t"
                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                    "}\n"
                    : "=l"(*reinterpret_cast<unsigned long long*>(&n16_2[_pair * 2]))
                    : "r"(nw_2[_pair]));
            }
            alignas(8) float yv_2[16];
            #pragma unroll
            for (int i_29 = 0; i_29 < 16; i_29++) {
                yv_2[i_29] = mul_f32_rn_noftz(n16_2[i_29], pv[i_29]);
            }
            alignas(8) unsigned int yw_2[8];
            #pragma unroll
            for (int _lp = 0; _lp < 8; _lp++) {
                __half2 _h2 = __float22half2_rn(make_float2(yv_2[_lp*2 + 0], yv_2[_lp*2+1 + 0]));
                yw_2[_lp] = *(uint32_t*)&_h2;
            }
            #pragma unroll
            for (int h_22 = 0; h_22 < 2; h_22++) {
                {
                    auto _gst_184 = a_w + (at_3 + h_22 * 4);
                    __builtin_assume(__isGlobal(_gst_184));
                    reinterpret_cast<int4*>(_gst_184)[0] = reinterpret_cast<int4*>(yw_2 + (h_22 * 4))[0];
                }
            }
            alignas(8) float qv_1[16];
            #pragma unroll
            for (int _pair = 0; _pair < 8; _pair++) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 h_lo, h_hi;\n\t"
                    ".reg .b32 f_lo, f_hi;\n\t"
                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                    "}\n"
                    : "=l"(*reinterpret_cast<unsigned long long*>(&qv_1[_pair * 2]))
                    : "r"(yw_2[_pair]));
            }
            float g_1 = (layer_gx + l * 10 + 5)[0];
            float q_amax_4 = 0.0f;
            #pragma unroll
            for (int i_30 = 0; i_30 < 16; i_30++) {
                float _abs_185;
                asm("abs.f32 %0, %1;" : "=f"(_abs_185) : "f"(qv_1[i_30]));
                q_amax_4 = max_noftz(q_amax_4, _abs_185);
            }
            float q_v_4 = __fdiv_rn(q_amax_4, mul_f32_rn_noftz(g_1, 6.0f));
            uint16_t q_sf_pair_4;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_4) : "f"(0.0f), "f"(q_v_4));
            unsigned int q_sf_byte_4 = (unsigned int)q_sf_pair_4 & 255;
            uint16_t _e4m3x2_decode_187 = (uint16_t)(q_sf_byte_4 & 0xFFu);
            uint32_t _f16x2_decode_187;
            float _fp8_e4m3_decode_186;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_187) : "h"(_e4m3x2_decode_187));
            uint16_t _f16_decode_187 = (uint16_t)_f16x2_decode_187;
            asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_186) : "h"(_f16_decode_187));
            float q_scale_4;
            asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_4) : "f"(_fp8_e4m3_decode_186), "f"(g_1));
            float _fdiv_188 = __fdiv_rn(1.0f, q_scale_4);
            float q_rcp_4 = ((q_sf_byte_4 != 0) ? _fdiv_188 : 0.0f);
            #pragma unroll
            for (int i_31 = 0; i_31 < 16; i_31++) {
                qv_1[i_31] = mul_f32_rn_noftz(qv_1[i_31], q_rcp_4);
            }
            alignas(8) unsigned int q_codes_4[2];
            asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_4[0]) : "f"(qv_1[0]), "f"(qv_1[1]), "f"(qv_1[2]), "f"(qv_1[3]), "f"(qv_1[4]), "f"(qv_1[5]), "f"(qv_1[6]), "f"(qv_1[7]));
            asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_4[1]) : "f"(qv_1[8]), "f"(qv_1[9]), "f"(qv_1[10]), "f"(qv_1[11]), "f"(qv_1[12]), "f"(qv_1[13]), "f"(qv_1[14]), "f"(qv_1[15]));
            {
                auto _gst_189 = xa_w + (row_4 * 320 + tid) * 2;
                __builtin_assume(__isGlobal(_gst_189));
                reinterpret_cast<int2*>(_gst_189)[0] = reinterpret_cast<int2*>(q_codes_4)[0];
            }
            *(reinterpret_cast<unsigned char*>(sxa + (row_4 * 320 + tid)) + (0)) = (unsigned char)(q_sf_byte_4);
            if (tid < 64) {
                alignas(8) float nv_2_1[16];
                #pragma unroll
                for (int i_32 = 0; i_32 < 16; i_32++) {
                    float _fdiv_190 = __fdiv_rn(xv_hi_2[i_32], rms_2);
                    nv_2_1[i_32] = _fdiv_190;
                }
                alignas(8) unsigned int nw_2_1[8];
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(nv_2_1[_lp*2 + 0], nv_2_1[_lp*2+1 + 0]));
                    nw_2_1[_lp] = *(uint32_t*)&_h2;
                }
                alignas(8) float n16_2_1[16];
                #pragma unroll
                for (int _pair = 0; _pair < 8; _pair++) {
                    asm volatile(
                        "{\n\t"
                        ".reg .b16 h_lo, h_hi;\n\t"
                        ".reg .b32 f_lo, f_hi;\n\t"
                        "mov.b32 {h_lo, h_hi}, %1;\n\t"
                        "cvt.f32.f16 f_lo, h_lo;\n\t"
                        "cvt.f32.f16 f_hi, h_hi;\n\t"
                        "mov.b64 %0, {f_lo, f_hi};\n\t"
                        "}\n"
                        : "=l"(*reinterpret_cast<unsigned long long*>(&n16_2_1[_pair * 2]))
                        : "r"(nw_2_1[_pair]));
                }
                alignas(8) float yv_2_1[16];
                #pragma unroll
                for (int i_33 = 0; i_33 < 16; i_33++) {
                    yv_2_1[i_33] = mul_f32_rn_noftz(n16_2_1[i_33], pv_hi[i_33]);
                }
                alignas(8) unsigned int yw_2_1[8];
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(yv_2_1[_lp*2 + 0], yv_2_1[_lp*2+1 + 0]));
                    yw_2_1[_lp] = *(uint32_t*)&_h2;
                }
                #pragma unroll
                for (int h_23 = 0; h_23 < 2; h_23++) {
                    {
                        auto _gst_191 = a_w + (at_3 + 2048 + h_23 * 4);
                        __builtin_assume(__isGlobal(_gst_191));
                        reinterpret_cast<int4*>(_gst_191)[0] = reinterpret_cast<int4*>(yw_2_1 + (h_23 * 4))[0];
                    }
                }
                alignas(8) float qv_1_1[16];
                #pragma unroll
                for (int _pair = 0; _pair < 8; _pair++) {
                    asm volatile(
                        "{\n\t"
                        ".reg .b16 h_lo, h_hi;\n\t"
                        ".reg .b32 f_lo, f_hi;\n\t"
                        "mov.b32 {h_lo, h_hi}, %1;\n\t"
                        "cvt.f32.f16 f_lo, h_lo;\n\t"
                        "cvt.f32.f16 f_hi, h_hi;\n\t"
                        "mov.b64 %0, {f_lo, f_hi};\n\t"
                        "}\n"
                        : "=l"(*reinterpret_cast<unsigned long long*>(&qv_1_1[_pair * 2]))
                        : "r"(yw_2_1[_pair]));
                }
                float g_1_1 = (layer_gx + l * 10 + 5)[0];
                float q_amax_1_1 = 0.0f;
                #pragma unroll
                for (int i_34 = 0; i_34 < 16; i_34++) {
                    float _abs_192;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_192) : "f"(qv_1_1[i_34]));
                    q_amax_1_1 = max_noftz(q_amax_1_1, _abs_192);
                }
                float q_v_1_1 = __fdiv_rn(q_amax_1_1, mul_f32_rn_noftz(g_1_1, 6.0f));
                uint16_t q_sf_pair_1_1;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_1_1) : "f"(0.0f), "f"(q_v_1_1));
                unsigned int q_sf_byte_1_1 = (unsigned int)q_sf_pair_1_1 & 255;
                uint16_t _e4m3x2_decode_194 = (uint16_t)(q_sf_byte_1_1 & 0xFFu);
                uint32_t _f16x2_decode_194;
                float _fp8_e4m3_decode_193;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_194) : "h"(_e4m3x2_decode_194));
                uint16_t _f16_decode_194 = (uint16_t)_f16x2_decode_194;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_193) : "h"(_f16_decode_194));
                float q_scale_1_1;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_1_1) : "f"(_fp8_e4m3_decode_193), "f"(g_1_1));
                float _fdiv_195 = __fdiv_rn(1.0f, q_scale_1_1);
                float q_rcp_1_1 = ((q_sf_byte_1_1 != 0) ? _fdiv_195 : 0.0f);
                #pragma unroll
                for (int i_35 = 0; i_35 < 16; i_35++) {
                    qv_1_1[i_35] = mul_f32_rn_noftz(qv_1_1[i_35], q_rcp_1_1);
                }
                alignas(8) unsigned int q_codes_1_1[2];
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_1_1[0]) : "f"(qv_1_1[0]), "f"(qv_1_1[1]), "f"(qv_1_1[2]), "f"(qv_1_1[3]), "f"(qv_1_1[4]), "f"(qv_1_1[5]), "f"(qv_1_1[6]), "f"(qv_1_1[7]));
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_1_1[1]) : "f"(qv_1_1[8]), "f"(qv_1_1[9]), "f"(qv_1_1[10]), "f"(qv_1_1[11]), "f"(qv_1_1[12]), "f"(qv_1_1[13]), "f"(qv_1_1[14]), "f"(qv_1_1[15]));
                {
                    auto _gst_196 = xa_w + (row_4 * 320 + (tid + 256)) * 2;
                    __builtin_assume(__isGlobal(_gst_196));
                    reinterpret_cast<int2*>(_gst_196)[0] = reinterpret_cast<int2*>(q_codes_1_1)[0];
                }
                *(reinterpret_cast<unsigned char*>(sxa + (row_4 * 320 + (tid + 256))) + (0)) = (unsigned char)(q_sf_byte_1_1);
            }
            __syncthreads();
        }
        asm volatile("fence.proxy.async.global;" ::: "memory");
        __syncthreads();
        if (warp == 4) {
            if (elect_sync()) {
                asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(bar) + (40 + l))), "r"(static_cast<unsigned int>(1)) : "memory");
                unsigned int _arrived_10_first;
                asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_10_first) : "l"(bar + (40 + l)) : "memory");
                unsigned int _arrived_10 = _arrived_10_first;
                while (static_cast<unsigned int>(_arrived_10 - static_cast<unsigned int>((unsigned int)num_bids)) >= static_cast<unsigned int>(2147483648u)) {
                    asm volatile("nanosleep.u32 %0;" :: "r"(16));
                    unsigned int _arrived_10_next;
                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_10_next) : "l"(bar + (40 + l)) : "memory");
                    _arrived_10 = _arrived_10_next;
                }
                asm volatile("fence.acquire.gpu;" ::: "memory");
                asm volatile("fence.proxy.async.global;" ::: "memory");
            }
        }
        __syncthreads();
        float s_mkp = (layer_gx + l * 10)[5] * (layer_gw + l * 10)[5];
        if (warp == 4) {
            #pragma unroll 1
            for (int item_26 = bid; item_26 < 20; item_26 += G) {
                int load_tile_8 = item_26 / 2;
                int k_first_8 = item_26 % 2 * 10;
                #pragma unroll 1
                for (int kt_16 = 0; kt_16 < 10; kt_16++) {
                    mbarrier_wait(w_empty_addr + (w_load) * 8, _phase_w_empty);
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(w_full_addr + (w_load) * 8, 27648);
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(W_addr + w_load * 16384), "l"((&mkp_W)), "r"((k_first_8 + kt_16) * 128), "r"(load_tile_8 * 128), "r"(l),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(SW_addr + w_load * 2048), "l"((&mkp_SW)), "r"((k_first_8 + kt_16) * 16), "r"(load_tile_8 * 128), "r"(l),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(X_addr + w_load * 8192), "l"((&XA)), "r"((k_first_8 + kt_16) * 128), "r"(0),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(SX_addr + w_load * 1024), "l"((&SXA)), "r"((k_first_8 + kt_16) * 16), "r"(0),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    }
                    w_load += 1;
                    if (w_load == 6) { w_load = 0; _phase_w_empty ^= 1; }
                }
            }
        }
        if (warp == 5) {
            alignas(8) unsigned int ph_sf_rows_7[24];
            #pragma unroll 1
            for (int item_27 = bid; item_27 < 20; item_27 += G) {
                int acc_base_14 = (int)acc_mma * 64;
                mbarrier_wait(acc_empty_addr + (acc_mma) * 8, _phase_acc_empty);
                #pragma unroll 1
                for (int kt_17 = 0; kt_17 < 10; kt_17++) {
                    mbarrier_wait(w_full_addr + (w_mma) * 8, _phase_w_full);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_7[0])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_7[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_7[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_7[(0) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)(lane * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_7[4])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_7[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_7[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_7[(4) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((32 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_7[8])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_7[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_7[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_7[(8) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((64 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_7[12])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_7[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_7[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_7[(12) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((96 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_7[16])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_7[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_7[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_7[(16) + 3]))
                        : "r"(SX_addr + w_mma * 1024 + (unsigned int)(lane * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_7[20])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_7[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_7[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_7[(20) + 3]))
                        : "r"(SX_addr + w_mma * 1024 + (unsigned int)((32 + lane) * 16)));
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(lane * 16)), "r"(ph_sf_rows_7[0]), "r"(ph_sf_rows_7[4]), "r"(ph_sf_rows_7[8]), "r"(ph_sf_rows_7[12]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(lane * 16)), "r"(ph_sf_rows_7[16]), "r"(ph_sf_rows_7[20]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(512 + lane * 16)), "r"(ph_sf_rows_7[1]), "r"(ph_sf_rows_7[5]), "r"(ph_sf_rows_7[9]), "r"(ph_sf_rows_7[13]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(512 + lane * 16)), "r"(ph_sf_rows_7[17]), "r"(ph_sf_rows_7[21]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(1024 + lane * 16)), "r"(ph_sf_rows_7[2]), "r"(ph_sf_rows_7[6]), "r"(ph_sf_rows_7[10]), "r"(ph_sf_rows_7[14]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(1024 + lane * 16)), "r"(ph_sf_rows_7[18]), "r"(ph_sf_rows_7[22]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(1536 + lane * 16)), "r"(ph_sf_rows_7[3]), "r"(ph_sf_rows_7[7]), "r"(ph_sf_rows_7[11]), "r"(ph_sf_rows_7[15]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(1536 + lane * 16)), "r"(ph_sf_rows_7[19]), "r"(ph_sf_rows_7[23]), "r"(0), "r"(0) : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    int sf_col_7 = (int)w_mma * 16;
                    int init_flag_7 = ((kt_17 == 0) ? 1 : 0);
                    if (elect_sync()) {
                        mbarrier_arrive(w_empty_addr + (w_mma) * 8);
                        tcgen05_cp_32x128b_warpx4(tmem_sfa + w_mma * 16, make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 4), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 32)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 8), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 64)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 12), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 96)));
                        tcgen05_cp_32x128b_warpx4(tmem_sfb + w_mma * 16, make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 4), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 32)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 8), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 64)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 12), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 96)));
                        int _smem_desc_lo_197 = (((W_addr) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_198 = (((X_addr) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_197) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_198) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_14)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + sf_col_7 + 0, tmem_sfb + sf_col_7 + 0, ((init_flag_7) ? 0 : 1));
                        }
                        int _smem_desc_lo_199 = (((W_addr + 32) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_200 = (((X_addr + 32) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_199) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_200) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_14)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_7 + 4) + 0, tmem_sfb + (sf_col_7 + 4) + 0, 1);
                        }
                        int _smem_desc_lo_201 = (((W_addr + 64) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_202 = (((X_addr + 64) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_201) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_202) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_14)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_7 + 8) + 0, tmem_sfb + (sf_col_7 + 8) + 0, 1);
                        }
                        int _smem_desc_lo_203 = (((W_addr + 96) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_204 = (((X_addr + 96) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_203) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_204) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_14)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_7 + 12) + 0, tmem_sfb + (sf_col_7 + 12) + 0, 1);
                        }
                        tcgen05_commit(w_empty_addr + (w_mma) * 8);
                    }
                    w_mma += 1;
                    if (w_mma == 6) { w_mma = 0; _phase_w_full ^= 1; }
                }
                elect_commit(acc_full_addr + (acc_mma) * 8);
                acc_mma += 1;
                if (acc_mma == 2) { acc_mma = 0; _phase_acc_empty ^= 1; }
            }
        }
        if (warp < 4) {
            alignas(8) float ph_accum_7[64];
            alignas(8) float ph_part_7[4];
            #pragma unroll 1
            for (int item_28 = bid; item_28 < 20; item_28 += G) {
                int tile_8 = item_28 / 2;
                int acc_base_15 = (int)acc_epi * 64;
                int lane_addr_7 = taddr + (unsigned int)(warp * 32 << 16) + (unsigned int)acc_base_15;
                mbarrier_wait(acc_full_addr + (acc_epi) * 8, _phase_acc_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(ph_accum_7[0]), "=f"(ph_accum_7[1]), "=f"(ph_accum_7[2]), "=f"(ph_accum_7[3]), "=f"(ph_accum_7[4]), "=f"(ph_accum_7[5]), "=f"(ph_accum_7[6]), "=f"(ph_accum_7[7]), "=f"(ph_accum_7[8]), "=f"(ph_accum_7[9]), "=f"(ph_accum_7[10]), "=f"(ph_accum_7[11]), "=f"(ph_accum_7[12]), "=f"(ph_accum_7[13]), "=f"(ph_accum_7[14]), "=f"(ph_accum_7[15]), "=f"(ph_accum_7[16]), "=f"(ph_accum_7[17]), "=f"(ph_accum_7[18]), "=f"(ph_accum_7[19]), "=f"(ph_accum_7[20]), "=f"(ph_accum_7[21]), "=f"(ph_accum_7[22]), "=f"(ph_accum_7[23]), "=f"(ph_accum_7[24]), "=f"(ph_accum_7[25]), "=f"(ph_accum_7[26]), "=f"(ph_accum_7[27]), "=f"(ph_accum_7[28]), "=f"(ph_accum_7[29]), "=f"(ph_accum_7[30]), "=f"(ph_accum_7[31])
                    : "r"(lane_addr_7));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(ph_accum_7[32]), "=f"(ph_accum_7[33]), "=f"(ph_accum_7[34]), "=f"(ph_accum_7[35]), "=f"(ph_accum_7[36]), "=f"(ph_accum_7[37]), "=f"(ph_accum_7[38]), "=f"(ph_accum_7[39]), "=f"(ph_accum_7[40]), "=f"(ph_accum_7[41]), "=f"(ph_accum_7[42]), "=f"(ph_accum_7[43]), "=f"(ph_accum_7[44]), "=f"(ph_accum_7[45]), "=f"(ph_accum_7[46]), "=f"(ph_accum_7[47]), "=f"(ph_accum_7[48]), "=f"(ph_accum_7[49]), "=f"(ph_accum_7[50]), "=f"(ph_accum_7[51]), "=f"(ph_accum_7[52]), "=f"(ph_accum_7[53]), "=f"(ph_accum_7[54]), "=f"(ph_accum_7[55]), "=f"(ph_accum_7[56]), "=f"(ph_accum_7[57]), "=f"(ph_accum_7[58]), "=f"(ph_accum_7[59]), "=f"(ph_accum_7[60]), "=f"(ph_accum_7[61]), "=f"(ph_accum_7[62]), "=f"(ph_accum_7[63])
                    : "r"(lane_addr_7 + 32));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(acc_empty_addr + (acc_epi) * 8);
                acc_epi += 1;
                if (acc_epi == 2) { acc_epi = 0; _phase_acc_full ^= 1; }
                int finished_9 = 1;
                #pragma unroll
                for (int c_10 = 0; c_10 < 16; c_10++) {
                    if (8 > c_10 * 4) {
                        {
                            float4 _v4 = make_float4(ph_accum_7[c_10 * 4 + 0], ph_accum_7[c_10 * 4 + 1], ph_accum_7[c_10 * 4 + 2], ph_accum_7[c_10 * 4 + 3]);
                            *reinterpret_cast<float4*>(partials + ((item_28 * 4 + warp) * 16 + c_10) * 128 + lane * 4) = _v4;
                        }
                    }
                }
                __threadfence();
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                if (tid == 0) {
                    uint32_t arrival_7;
                    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
                        : "=r"(arrival_7) : "l"(&counters[250 + l * 10 + tile_8]), "r"(static_cast<uint32_t>(1)) : "memory");
                    w_last[0] = ((arrival_7 == 1) ? 1 : 0);
                }
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                finished_9 = w_last[0];
                if (finished_9 != 0) {
                    __threadfence();
                    #pragma unroll
                    for (int c_11 = 0; c_11 < 16; c_11++) {
                        if (8 > c_11 * 4) {
                            {
                                unsigned _v4_205_0;
                                unsigned _v4_205_1;
                                unsigned _v4_205_2;
                                unsigned _v4_205_3;
                                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                    : "=r"(_v4_205_0), "=r"(_v4_205_1), "=r"(_v4_205_2), "=r"(_v4_205_3) : "l"((const void*)(partials + (((tile_8 * 2 * 4 + warp) * 16 + c_11) * 128 + lane * 4))) : "memory");
                                ph_part_7[0 + 0] = __uint_as_float(_v4_205_0);
                                ph_part_7[0 + 1] = __uint_as_float(_v4_205_1);
                                ph_part_7[0 + 2] = __uint_as_float(_v4_205_2);
                                ph_part_7[0 + 3] = __uint_as_float(_v4_205_3);
                            }
                            #pragma unroll
                            for (int j_17 = 0; j_17 < 4; j_17++) {
                                ph_accum_7[c_11 * 4 + j_17] = ph_part_7[j_17];
                            }
                            #pragma unroll
                            for (int s_10 = 1; s_10 < 2; s_10++) {
                                {
                                    unsigned _v4_206_0;
                                    unsigned _v4_206_1;
                                    unsigned _v4_206_2;
                                    unsigned _v4_206_3;
                                    asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                        : "=r"(_v4_206_0), "=r"(_v4_206_1), "=r"(_v4_206_2), "=r"(_v4_206_3) : "l"((const void*)(partials + ((((tile_8 * 2 + s_10) * 4 + warp) * 16 + c_11) * 128 + lane * 4))) : "memory");
                                    ph_part_7[0 + 0] = __uint_as_float(_v4_206_0);
                                    ph_part_7[0 + 1] = __uint_as_float(_v4_206_1);
                                    ph_part_7[0 + 2] = __uint_as_float(_v4_206_2);
                                    ph_part_7[0 + 3] = __uint_as_float(_v4_206_3);
                                }
                                #pragma unroll
                                for (int j_18 = 0; j_18 < 4; j_18++) {
                                    ph_accum_7[c_11 * 4 + j_18] = ph_accum_7[c_11 * 4 + j_18] + ph_part_7[j_18];
                                }
                            }
                        }
                    }
                }
                if (finished_9 != 0) {
                    #pragma unroll
                    for (int m_7 = 0; m_7 < 64; m_7++) {
                        if (8 > m_7) {
                            *(reinterpret_cast<__half*>(c) + (m_7 * 1280 + tile_8 * 128 + tid)) = (__half)(ph_accum_7[m_7] * s_mkp);
                        }
                    }
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        __syncthreads();
        if (warp == 4) {
            if (elect_sync()) {
                asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(bar) + (45 + l))), "r"(static_cast<unsigned int>(1)) : "memory");
                unsigned int _arrived_11_first;
                asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_11_first) : "l"(bar + (45 + l)) : "memory");
                unsigned int _arrived_11 = _arrived_11_first;
                while (static_cast<unsigned int>(_arrived_11 - static_cast<unsigned int>((unsigned int)num_bids)) >= static_cast<unsigned int>(2147483648u)) {
                    asm volatile("nanosleep.u32 %0;" :: "r"(16));
                    unsigned int _arrived_11_next;
                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_11_next) : "l"(bar + (45 + l)) : "memory");
                    _arrived_11 = _arrived_11_next;
                }
                asm volatile("fence.acquire.gpu;" ::: "memory");
            }
        }
        __syncthreads();
        if (warp < 4) {
            #pragma unroll 1
            for (int item_29 = bid; item_29 < 40; item_29 += G) {
                int row_5 = item_29 / 5;
                int chunk_3 = item_29 % 5 * 128 + tid;
                alignas(8) float s_11[8];
                #pragma unroll
                for (int i_36 = 0; i_36 < 8; i_36++) {
                    s_11[i_36] = 0.0f;
                }
                alignas(8) unsigned int cs_xw_2[4];
                alignas(8) unsigned int cs_bw_2[4];
                alignas(8) float cs_xv_2[8];
                alignas(8) float cs_bv_2[8];
                int cs_coef_at_2 = row_5 * 640 + chunk_3 / 4;
                int cs_high_2 = chunk_3 & 2;
                #pragma unroll
                for (int cs_tap_2 = 0; cs_tap_2 < 2; cs_tap_2++) {
                    if (row_5 >= cs_tap_2) {
                        {
                            uint4 _uv4_207 = *reinterpret_cast<const uint4*>(a_w + ((row_5 - cs_tap_2) * 2560 + chunk_3 * 4) + 0);
                            cs_xw_2[0 + 0] = _uv4_207.x;
                            cs_xw_2[0 + 1] = _uv4_207.y;
                            cs_xw_2[0 + 2] = _uv4_207.z;
                            cs_xw_2[0 + 3] = _uv4_207.w;
                        }
                        {
                            uint4 _uv4_208 = *reinterpret_cast<const uint4*>(mlp_base + l * 10240 + (cs_tap_2 * 2560 + chunk_3 * 4) + 0);
                            cs_bw_2[0 + 0] = _uv4_208.x;
                            cs_bw_2[0 + 1] = _uv4_208.y;
                            cs_bw_2[0 + 2] = _uv4_208.z;
                            cs_bw_2[0 + 3] = _uv4_208.w;
                        }
                        unsigned int cs_cw_2 = c_w[cs_coef_at_2 + cs_tap_2 * 160];
                        unsigned int cs_half_2 = ((cs_high_2 != 0) ? cs_cw_2 >> 16 : cs_cw_2);
                        float cs_coef_2;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(cs_coef_2) : "h"((uint16_t)(cs_half_2)));
                        #pragma unroll
                        for (int _pair = 0; _pair < 4; _pair++) {
                            asm volatile(
                                "{\n\t"
                                ".reg .b16 h_lo, h_hi;\n\t"
                                ".reg .b32 f_lo, f_hi;\n\t"
                                "mov.b32 {h_lo, h_hi}, %1;\n\t"
                                "cvt.f32.f16 f_lo, h_lo;\n\t"
                                "cvt.f32.f16 f_hi, h_hi;\n\t"
                                "mov.b64 %0, {f_lo, f_hi};\n\t"
                                "}\n"
                                : "=l"(*reinterpret_cast<unsigned long long*>(&cs_xv_2[_pair * 2]))
                                : "r"(cs_xw_2[_pair]));
                        }
                        #pragma unroll
                        for (int _pair = 0; _pair < 4; _pair++) {
                            asm volatile(
                                "{\n\t"
                                ".reg .b16 h_lo, h_hi;\n\t"
                                ".reg .b32 f_lo, f_hi;\n\t"
                                "mov.b32 {h_lo, h_hi}, %1;\n\t"
                                "cvt.f32.f16 f_lo, h_lo;\n\t"
                                "cvt.f32.f16 f_hi, h_hi;\n\t"
                                "mov.b64 %0, {f_lo, f_hi};\n\t"
                                "}\n"
                                : "=l"(*reinterpret_cast<unsigned long long*>(&cs_bv_2[_pair * 2]))
                                : "r"(cs_bw_2[_pair]));
                        }
                        #pragma unroll
                        for (int cs_i_2 = 0; cs_i_2 < 8; cs_i_2++) {
                            float _add_209;
                            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_209) : "f"(cs_bv_2[cs_i_2]), "f"(cs_coef_2));
                            s_11[cs_i_2] = __fmaf_rn(_add_209, cs_xv_2[cs_i_2], s_11[cs_i_2]);
                        }
                    }
                }
                #pragma unroll
                for (int i_37 = 0; i_37 < 8; i_37++) {
                    float _min_210;
                    asm("min.f32 %0, %1, %2;" : "=f"(_min_210) : "f"(max_noftz(s_11[i_37], -65504.0f)), "f"(65504.0f));
                    s_11[i_37] = _min_210;
                }
                alignas(8) unsigned int out_words_1[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(s_11[_lp*2 + 0], s_11[_lp*2+1 + 0]));
                    out_words_1[_lp] = *(uint32_t*)&_h2;
                }
                {
                    auto _gst_211 = a2_w + (row_5 * 2560 + chunk_3 * 4);
                    __builtin_assume(__isGlobal(_gst_211));
                    reinterpret_cast<int4*>(_gst_211)[0] = reinterpret_cast<int4*>(out_words_1)[0];
                }
            }
        }
        __syncthreads();
        if (warp == 4) {
            if (elect_sync()) {
                asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(bar) + (50 + l))), "r"(static_cast<unsigned int>(1)) : "memory");
                unsigned int _arrived_12_first;
                asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_12_first) : "l"(bar + (50 + l)) : "memory");
                unsigned int _arrived_12 = _arrived_12_first;
                while (static_cast<unsigned int>(_arrived_12 - static_cast<unsigned int>((unsigned int)num_bids)) >= static_cast<unsigned int>(2147483648u)) {
                    asm volatile("nanosleep.u32 %0;" :: "r"(16));
                    unsigned int _arrived_12_next;
                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_12_next) : "l"(bar + (50 + l)) : "memory");
                    _arrived_12 = _arrived_12_next;
                }
                asm volatile("fence.acquire.gpu;" ::: "memory");
            }
        }
        __syncthreads();
        #pragma unroll 1
        for (int qm_item = bid; qm_item < 20; qm_item += G) {
            int qm_v = qm_item / 10;
            float qm_g = (layer_gx + l * 10)[6 + qm_v];
            int blk_3 = (qm_item - qm_v * 10) * 256 + tid;
            if (blk_3 < 2560) {
                alignas(8) unsigned int words_3[8];
                #pragma unroll
                for (int h_24 = 0; h_24 < 2; h_24++) {
                    {
                        uint4 _uv4_212 = *reinterpret_cast<const uint4*>(a2_w + (blk_3 * 8 + h_24 * 4) + 0);
                        words_3[h_24 * 4 + 0] = _uv4_212.x;
                        words_3[h_24 * 4 + 1] = _uv4_212.y;
                        words_3[h_24 * 4 + 2] = _uv4_212.z;
                        words_3[h_24 * 4 + 3] = _uv4_212.w;
                    }
                }
                alignas(8) float vals_3[16];
                #pragma unroll
                for (int _pair = 0; _pair < 8; _pair++) {
                    asm volatile(
                        "{\n\t"
                        ".reg .b16 h_lo, h_hi;\n\t"
                        ".reg .b32 f_lo, f_hi;\n\t"
                        "mov.b32 {h_lo, h_hi}, %1;\n\t"
                        "cvt.f32.f16 f_lo, h_lo;\n\t"
                        "cvt.f32.f16 f_hi, h_hi;\n\t"
                        "mov.b64 %0, {f_lo, f_hi};\n\t"
                        "}\n"
                        : "=l"(*reinterpret_cast<unsigned long long*>(&vals_3[_pair * 2]))
                        : "r"(words_3[_pair]));
                }
                float q_amax_5 = 0.0f;
                #pragma unroll
                for (int i_38 = 0; i_38 < 16; i_38++) {
                    float _abs_213;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_213) : "f"(vals_3[i_38]));
                    q_amax_5 = max_noftz(q_amax_5, _abs_213);
                }
                float q_v_5 = __fdiv_rn(q_amax_5, mul_f32_rn_noftz(qm_g, 6.0f));
                uint16_t q_sf_pair_5;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_5) : "f"(0.0f), "f"(q_v_5));
                unsigned int q_sf_byte_5 = (unsigned int)q_sf_pair_5 & 255;
                uint16_t _e4m3x2_decode_215 = (uint16_t)(q_sf_byte_5 & 0xFFu);
                uint32_t _f16x2_decode_215;
                float _fp8_e4m3_decode_214;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_215) : "h"(_e4m3x2_decode_215));
                uint16_t _f16_decode_215 = (uint16_t)_f16x2_decode_215;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_214) : "h"(_f16_decode_215));
                float q_scale_5;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_5) : "f"(_fp8_e4m3_decode_214), "f"(qm_g));
                float _fdiv_216 = __fdiv_rn(1.0f, q_scale_5);
                float q_rcp_5 = ((q_sf_byte_5 != 0) ? _fdiv_216 : 0.0f);
                #pragma unroll
                for (int i_39 = 0; i_39 < 16; i_39++) {
                    vals_3[i_39] = mul_f32_rn_noftz(vals_3[i_39], q_rcp_5);
                }
                alignas(8) unsigned int q_codes_5[2];
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_5[0]) : "f"(vals_3[0]), "f"(vals_3[1]), "f"(vals_3[2]), "f"(vals_3[3]), "f"(vals_3[4]), "f"(vals_3[5]), "f"(vals_3[6]), "f"(vals_3[7]));
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_5[1]) : "f"(vals_3[8]), "f"(vals_3[9]), "f"(vals_3[10]), "f"(vals_3[11]), "f"(vals_3[12]), "f"(vals_3[13]), "f"(vals_3[14]), "f"(vals_3[15]));
                {
                    auto _gst_217 = xq_w + qm_v * 40960 + blk_3 * 2;
                    __builtin_assume(__isGlobal(_gst_217));
                    reinterpret_cast<int2*>(_gst_217)[0] = reinterpret_cast<int2*>(q_codes_5)[0];
                }
                *(reinterpret_cast<unsigned char*>(sxq + qm_v * 20480 + blk_3) + (0)) = (unsigned char)(q_sf_byte_5);
            }
        }
        asm volatile("fence.proxy.async.global;" ::: "memory");
        __syncthreads();
        if (warp == 4) {
            if (elect_sync()) {
                asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(bar) + (55 + l))), "r"(static_cast<unsigned int>(1)) : "memory");
                unsigned int _arrived_13_first;
                asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_13_first) : "l"(bar + (55 + l)) : "memory");
                unsigned int _arrived_13 = _arrived_13_first;
                while (static_cast<unsigned int>(_arrived_13 - static_cast<unsigned int>((unsigned int)num_bids)) >= static_cast<unsigned int>(2147483648u)) {
                    asm volatile("nanosleep.u32 %0;" :: "r"(16));
                    unsigned int _arrived_13_next;
                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_13_next) : "l"(bar + (55 + l)) : "memory");
                    _arrived_13 = _arrived_13_next;
                }
                asm volatile("fence.acquire.gpu;" ::: "memory");
                asm volatile("fence.proxy.async.global;" ::: "memory");
            }
        }
        __syncthreads();
        float s_gate = (layer_gx + l * 10)[6] * (layer_gw + l * 10)[6];
        float s_up = (layer_gx + l * 10)[7] * (layer_gw + l * 10)[7];
        int cta_3 = (bid + (G - 136 % G)) % G;
        if (warp == 4) {
            #pragma unroll 1
            for (int item_30 = bid; item_30 < 136; item_30 += G) {
                int load_tile_9 = item_30;
                int k_first_9 = 0;
                #pragma unroll 1
                for (int kt_18 = 0; kt_18 < 20; kt_18++) {
                    mbarrier_wait(w_empty_addr + (w_load) * 8, _phase_w_empty);
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(w_full_addr + (w_load) * 8, 27648);
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(W_addr + w_load * 16384), "l"((&gate_W)), "r"((k_first_9 + kt_18) * 128), "r"(load_tile_9 * 128), "r"(l),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(SW_addr + w_load * 2048), "l"((&gate_SW)), "r"((k_first_9 + kt_18) * 16), "r"(load_tile_9 * 128), "r"(l),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(X_addr + w_load * 8192), "l"((&XQ0)), "r"((k_first_9 + kt_18) * 128), "r"(0),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(SX_addr + w_load * 1024), "l"((&SXQ0)), "r"((k_first_9 + kt_18) * 16), "r"(0),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    }
                    w_load += 1;
                    if (w_load == 6) { w_load = 0; _phase_w_empty ^= 1; }
                }
            }
        }
        if (warp == 5) {
            alignas(8) unsigned int ph_sf_rows_8[24];
            #pragma unroll 1
            for (int item_31 = bid; item_31 < 136; item_31 += G) {
                int acc_base_16 = (int)acc_mma * 64;
                mbarrier_wait(acc_empty_addr + (acc_mma) * 8, _phase_acc_empty);
                #pragma unroll 1
                for (int kt_19 = 0; kt_19 < 20; kt_19++) {
                    mbarrier_wait(w_full_addr + (w_mma) * 8, _phase_w_full);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_8[0])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_8[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_8[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_8[(0) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)(lane * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_8[4])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_8[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_8[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_8[(4) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((32 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_8[8])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_8[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_8[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_8[(8) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((64 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_8[12])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_8[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_8[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_8[(12) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((96 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_8[16])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_8[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_8[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_8[(16) + 3]))
                        : "r"(SX_addr + w_mma * 1024 + (unsigned int)(lane * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_8[20])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_8[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_8[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_8[(20) + 3]))
                        : "r"(SX_addr + w_mma * 1024 + (unsigned int)((32 + lane) * 16)));
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(lane * 16)), "r"(ph_sf_rows_8[0]), "r"(ph_sf_rows_8[4]), "r"(ph_sf_rows_8[8]), "r"(ph_sf_rows_8[12]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(lane * 16)), "r"(ph_sf_rows_8[16]), "r"(ph_sf_rows_8[20]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(512 + lane * 16)), "r"(ph_sf_rows_8[1]), "r"(ph_sf_rows_8[5]), "r"(ph_sf_rows_8[9]), "r"(ph_sf_rows_8[13]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(512 + lane * 16)), "r"(ph_sf_rows_8[17]), "r"(ph_sf_rows_8[21]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(1024 + lane * 16)), "r"(ph_sf_rows_8[2]), "r"(ph_sf_rows_8[6]), "r"(ph_sf_rows_8[10]), "r"(ph_sf_rows_8[14]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(1024 + lane * 16)), "r"(ph_sf_rows_8[18]), "r"(ph_sf_rows_8[22]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(1536 + lane * 16)), "r"(ph_sf_rows_8[3]), "r"(ph_sf_rows_8[7]), "r"(ph_sf_rows_8[11]), "r"(ph_sf_rows_8[15]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(1536 + lane * 16)), "r"(ph_sf_rows_8[19]), "r"(ph_sf_rows_8[23]), "r"(0), "r"(0) : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    int sf_col_8 = (int)w_mma * 16;
                    int init_flag_8 = ((kt_19 == 0) ? 1 : 0);
                    if (elect_sync()) {
                        mbarrier_arrive(w_empty_addr + (w_mma) * 8);
                        tcgen05_cp_32x128b_warpx4(tmem_sfa + w_mma * 16, make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 4), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 32)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 8), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 64)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 12), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 96)));
                        tcgen05_cp_32x128b_warpx4(tmem_sfb + w_mma * 16, make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 4), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 32)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 8), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 64)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 12), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 96)));
                        int _smem_desc_lo_218 = (((W_addr) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_219 = (((X_addr) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_218) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_219) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_16)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + sf_col_8 + 0, tmem_sfb + sf_col_8 + 0, ((init_flag_8) ? 0 : 1));
                        }
                        int _smem_desc_lo_220 = (((W_addr + 32) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_221 = (((X_addr + 32) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_220) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_221) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_16)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_8 + 4) + 0, tmem_sfb + (sf_col_8 + 4) + 0, 1);
                        }
                        int _smem_desc_lo_222 = (((W_addr + 64) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_223 = (((X_addr + 64) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_222) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_223) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_16)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_8 + 8) + 0, tmem_sfb + (sf_col_8 + 8) + 0, 1);
                        }
                        int _smem_desc_lo_224 = (((W_addr + 96) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_225 = (((X_addr + 96) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_224) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_225) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_16)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_8 + 12) + 0, tmem_sfb + (sf_col_8 + 12) + 0, 1);
                        }
                        tcgen05_commit(w_empty_addr + (w_mma) * 8);
                    }
                    w_mma += 1;
                    if (w_mma == 6) { w_mma = 0; _phase_w_full ^= 1; }
                }
                elect_commit(acc_full_addr + (acc_mma) * 8);
                acc_mma += 1;
                if (acc_mma == 2) { acc_mma = 0; _phase_acc_empty ^= 1; }
            }
        }
        if (warp < 4) {
            alignas(8) float ph_accum_8[64];
            alignas(8) float ph_part_8[4];
            #pragma unroll 1
            for (int item_32 = bid; item_32 < 136; item_32 += G) {
                int tile_9 = item_32;
                int acc_base_17 = (int)acc_epi * 64;
                int lane_addr_8 = taddr + (unsigned int)(warp * 32 << 16) + (unsigned int)acc_base_17;
                mbarrier_wait(acc_full_addr + (acc_epi) * 8, _phase_acc_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(ph_accum_8[0]), "=f"(ph_accum_8[1]), "=f"(ph_accum_8[2]), "=f"(ph_accum_8[3]), "=f"(ph_accum_8[4]), "=f"(ph_accum_8[5]), "=f"(ph_accum_8[6]), "=f"(ph_accum_8[7]), "=f"(ph_accum_8[8]), "=f"(ph_accum_8[9]), "=f"(ph_accum_8[10]), "=f"(ph_accum_8[11]), "=f"(ph_accum_8[12]), "=f"(ph_accum_8[13]), "=f"(ph_accum_8[14]), "=f"(ph_accum_8[15]), "=f"(ph_accum_8[16]), "=f"(ph_accum_8[17]), "=f"(ph_accum_8[18]), "=f"(ph_accum_8[19]), "=f"(ph_accum_8[20]), "=f"(ph_accum_8[21]), "=f"(ph_accum_8[22]), "=f"(ph_accum_8[23]), "=f"(ph_accum_8[24]), "=f"(ph_accum_8[25]), "=f"(ph_accum_8[26]), "=f"(ph_accum_8[27]), "=f"(ph_accum_8[28]), "=f"(ph_accum_8[29]), "=f"(ph_accum_8[30]), "=f"(ph_accum_8[31])
                    : "r"(lane_addr_8));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(ph_accum_8[32]), "=f"(ph_accum_8[33]), "=f"(ph_accum_8[34]), "=f"(ph_accum_8[35]), "=f"(ph_accum_8[36]), "=f"(ph_accum_8[37]), "=f"(ph_accum_8[38]), "=f"(ph_accum_8[39]), "=f"(ph_accum_8[40]), "=f"(ph_accum_8[41]), "=f"(ph_accum_8[42]), "=f"(ph_accum_8[43]), "=f"(ph_accum_8[44]), "=f"(ph_accum_8[45]), "=f"(ph_accum_8[46]), "=f"(ph_accum_8[47]), "=f"(ph_accum_8[48]), "=f"(ph_accum_8[49]), "=f"(ph_accum_8[50]), "=f"(ph_accum_8[51]), "=f"(ph_accum_8[52]), "=f"(ph_accum_8[53]), "=f"(ph_accum_8[54]), "=f"(ph_accum_8[55]), "=f"(ph_accum_8[56]), "=f"(ph_accum_8[57]), "=f"(ph_accum_8[58]), "=f"(ph_accum_8[59]), "=f"(ph_accum_8[60]), "=f"(ph_accum_8[61]), "=f"(ph_accum_8[62]), "=f"(ph_accum_8[63])
                    : "r"(lane_addr_8 + 32));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(acc_empty_addr + (acc_epi) * 8);
                acc_epi += 1;
                if (acc_epi == 2) { acc_epi = 0; _phase_acc_full ^= 1; }
                int finished_10 = 1;
                if (finished_10 != 0) {
                    #pragma unroll
                    for (int m_8 = 0; m_8 < 64; m_8++) {
                        if (8 > m_8) {
                            *(reinterpret_cast<__half*>(y_gate) + (m_8 * 17408 + tile_9 * 128 + tid)) = (__half)(ph_accum_8[m_8] * s_gate);
                        }
                    }
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        if (warp == 4) {
            #pragma unroll 1
            for (int item_33 = cta_3; item_33 < 136; item_33 += G) {
                int load_tile_10 = item_33;
                int k_first_10 = 0;
                #pragma unroll 1
                for (int kt_20 = 0; kt_20 < 20; kt_20++) {
                    mbarrier_wait(w_empty_addr + (w_load) * 8, _phase_w_empty);
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(w_full_addr + (w_load) * 8, 27648);
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(W_addr + w_load * 16384), "l"((&up_W)), "r"((k_first_10 + kt_20) * 128), "r"(load_tile_10 * 128), "r"(l),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(SW_addr + w_load * 2048), "l"((&up_SW)), "r"((k_first_10 + kt_20) * 16), "r"(load_tile_10 * 128), "r"(l),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(X_addr + w_load * 8192), "l"((&XQ1)), "r"((k_first_10 + kt_20) * 128), "r"(0),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(SX_addr + w_load * 1024), "l"((&SXQ1)), "r"((k_first_10 + kt_20) * 16), "r"(0),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    }
                    w_load += 1;
                    if (w_load == 6) { w_load = 0; _phase_w_empty ^= 1; }
                }
            }
        }
        if (warp == 5) {
            alignas(8) unsigned int ph_sf_rows_9[24];
            #pragma unroll 1
            for (int item_34 = cta_3; item_34 < 136; item_34 += G) {
                int acc_base_18 = (int)acc_mma * 64;
                mbarrier_wait(acc_empty_addr + (acc_mma) * 8, _phase_acc_empty);
                #pragma unroll 1
                for (int kt_21 = 0; kt_21 < 20; kt_21++) {
                    mbarrier_wait(w_full_addr + (w_mma) * 8, _phase_w_full);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_9[0])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_9[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_9[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_9[(0) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)(lane * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_9[4])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_9[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_9[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_9[(4) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((32 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_9[8])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_9[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_9[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_9[(8) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((64 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_9[12])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_9[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_9[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_9[(12) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((96 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_9[16])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_9[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_9[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_9[(16) + 3]))
                        : "r"(SX_addr + w_mma * 1024 + (unsigned int)(lane * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_9[20])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_9[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_9[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_9[(20) + 3]))
                        : "r"(SX_addr + w_mma * 1024 + (unsigned int)((32 + lane) * 16)));
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(lane * 16)), "r"(ph_sf_rows_9[0]), "r"(ph_sf_rows_9[4]), "r"(ph_sf_rows_9[8]), "r"(ph_sf_rows_9[12]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(lane * 16)), "r"(ph_sf_rows_9[16]), "r"(ph_sf_rows_9[20]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(512 + lane * 16)), "r"(ph_sf_rows_9[1]), "r"(ph_sf_rows_9[5]), "r"(ph_sf_rows_9[9]), "r"(ph_sf_rows_9[13]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(512 + lane * 16)), "r"(ph_sf_rows_9[17]), "r"(ph_sf_rows_9[21]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(1024 + lane * 16)), "r"(ph_sf_rows_9[2]), "r"(ph_sf_rows_9[6]), "r"(ph_sf_rows_9[10]), "r"(ph_sf_rows_9[14]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(1024 + lane * 16)), "r"(ph_sf_rows_9[18]), "r"(ph_sf_rows_9[22]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(1536 + lane * 16)), "r"(ph_sf_rows_9[3]), "r"(ph_sf_rows_9[7]), "r"(ph_sf_rows_9[11]), "r"(ph_sf_rows_9[15]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(1536 + lane * 16)), "r"(ph_sf_rows_9[19]), "r"(ph_sf_rows_9[23]), "r"(0), "r"(0) : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    int sf_col_9 = (int)w_mma * 16;
                    int init_flag_9 = ((kt_21 == 0) ? 1 : 0);
                    if (elect_sync()) {
                        mbarrier_arrive(w_empty_addr + (w_mma) * 8);
                        tcgen05_cp_32x128b_warpx4(tmem_sfa + w_mma * 16, make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 4), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 32)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 8), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 64)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 12), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 96)));
                        tcgen05_cp_32x128b_warpx4(tmem_sfb + w_mma * 16, make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 4), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 32)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 8), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 64)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 12), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 96)));
                        int _smem_desc_lo_226 = (((W_addr) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_227 = (((X_addr) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_226) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_227) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_18)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + sf_col_9 + 0, tmem_sfb + sf_col_9 + 0, ((init_flag_9) ? 0 : 1));
                        }
                        int _smem_desc_lo_228 = (((W_addr + 32) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_229 = (((X_addr + 32) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_228) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_229) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_18)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_9 + 4) + 0, tmem_sfb + (sf_col_9 + 4) + 0, 1);
                        }
                        int _smem_desc_lo_230 = (((W_addr + 64) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_231 = (((X_addr + 64) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_230) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_231) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_18)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_9 + 8) + 0, tmem_sfb + (sf_col_9 + 8) + 0, 1);
                        }
                        int _smem_desc_lo_232 = (((W_addr + 96) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_233 = (((X_addr + 96) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_232) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_233) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_18)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_9 + 12) + 0, tmem_sfb + (sf_col_9 + 12) + 0, 1);
                        }
                        tcgen05_commit(w_empty_addr + (w_mma) * 8);
                    }
                    w_mma += 1;
                    if (w_mma == 6) { w_mma = 0; _phase_w_full ^= 1; }
                }
                elect_commit(acc_full_addr + (acc_mma) * 8);
                acc_mma += 1;
                if (acc_mma == 2) { acc_mma = 0; _phase_acc_empty ^= 1; }
            }
        }
        if (warp < 4) {
            alignas(8) float ph_accum_9[64];
            alignas(8) float ph_part_9[4];
            #pragma unroll 1
            for (int item_35 = cta_3; item_35 < 136; item_35 += G) {
                int tile_10 = item_35;
                int acc_base_19 = (int)acc_epi * 64;
                int lane_addr_9 = taddr + (unsigned int)(warp * 32 << 16) + (unsigned int)acc_base_19;
                mbarrier_wait(acc_full_addr + (acc_epi) * 8, _phase_acc_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(ph_accum_9[0]), "=f"(ph_accum_9[1]), "=f"(ph_accum_9[2]), "=f"(ph_accum_9[3]), "=f"(ph_accum_9[4]), "=f"(ph_accum_9[5]), "=f"(ph_accum_9[6]), "=f"(ph_accum_9[7]), "=f"(ph_accum_9[8]), "=f"(ph_accum_9[9]), "=f"(ph_accum_9[10]), "=f"(ph_accum_9[11]), "=f"(ph_accum_9[12]), "=f"(ph_accum_9[13]), "=f"(ph_accum_9[14]), "=f"(ph_accum_9[15]), "=f"(ph_accum_9[16]), "=f"(ph_accum_9[17]), "=f"(ph_accum_9[18]), "=f"(ph_accum_9[19]), "=f"(ph_accum_9[20]), "=f"(ph_accum_9[21]), "=f"(ph_accum_9[22]), "=f"(ph_accum_9[23]), "=f"(ph_accum_9[24]), "=f"(ph_accum_9[25]), "=f"(ph_accum_9[26]), "=f"(ph_accum_9[27]), "=f"(ph_accum_9[28]), "=f"(ph_accum_9[29]), "=f"(ph_accum_9[30]), "=f"(ph_accum_9[31])
                    : "r"(lane_addr_9));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(ph_accum_9[32]), "=f"(ph_accum_9[33]), "=f"(ph_accum_9[34]), "=f"(ph_accum_9[35]), "=f"(ph_accum_9[36]), "=f"(ph_accum_9[37]), "=f"(ph_accum_9[38]), "=f"(ph_accum_9[39]), "=f"(ph_accum_9[40]), "=f"(ph_accum_9[41]), "=f"(ph_accum_9[42]), "=f"(ph_accum_9[43]), "=f"(ph_accum_9[44]), "=f"(ph_accum_9[45]), "=f"(ph_accum_9[46]), "=f"(ph_accum_9[47]), "=f"(ph_accum_9[48]), "=f"(ph_accum_9[49]), "=f"(ph_accum_9[50]), "=f"(ph_accum_9[51]), "=f"(ph_accum_9[52]), "=f"(ph_accum_9[53]), "=f"(ph_accum_9[54]), "=f"(ph_accum_9[55]), "=f"(ph_accum_9[56]), "=f"(ph_accum_9[57]), "=f"(ph_accum_9[58]), "=f"(ph_accum_9[59]), "=f"(ph_accum_9[60]), "=f"(ph_accum_9[61]), "=f"(ph_accum_9[62]), "=f"(ph_accum_9[63])
                    : "r"(lane_addr_9 + 32));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(acc_empty_addr + (acc_epi) * 8);
                acc_epi += 1;
                if (acc_epi == 2) { acc_epi = 0; _phase_acc_full ^= 1; }
                int finished_11 = 1;
                if (finished_11 != 0) {
                    #pragma unroll
                    for (int m_9 = 0; m_9 < 64; m_9++) {
                        if (8 > m_9) {
                            *(reinterpret_cast<__half*>(y_up) + (m_9 * 17408 + tile_10 * 128 + tid)) = (__half)(ph_accum_9[m_9] * s_up);
                        }
                    }
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        __syncthreads();
        if (warp == 4) {
            if (elect_sync()) {
                asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(bar) + (60 + l))), "r"(static_cast<unsigned int>(1)) : "memory");
                unsigned int _arrived_14_first;
                asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_14_first) : "l"(bar + (60 + l)) : "memory");
                unsigned int _arrived_14 = _arrived_14_first;
                while (static_cast<unsigned int>(_arrived_14 - static_cast<unsigned int>((unsigned int)num_bids)) >= static_cast<unsigned int>(2147483648u)) {
                    asm volatile("nanosleep.u32 %0;" :: "r"(16));
                    unsigned int _arrived_14_next;
                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_14_next) : "l"(bar + (60 + l)) : "memory");
                    _arrived_14 = _arrived_14_next;
                }
                asm volatile("fence.acquire.gpu;" ::: "memory");
            }
        }
        __syncthreads();
        float g_down = (layer_gx + l * 10)[8];
        #pragma unroll 1
        for (int s_item = bid; s_item < 34; s_item += G) {
            int blk_4 = s_item * 256 + tid;
            if (blk_4 < 8704) {
                alignas(8) unsigned int gw[8];
                alignas(8) unsigned int uw[8];
                #pragma unroll
                for (int h_25 = 0; h_25 < 2; h_25++) {
                    {
                        uint4 _uv4_234 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(y_gate) + (blk_4 * 8 + h_25 * 4) + 0);
                        gw[h_25 * 4 + 0] = _uv4_234.x;
                        gw[h_25 * 4 + 1] = _uv4_234.y;
                        gw[h_25 * 4 + 2] = _uv4_234.z;
                        gw[h_25 * 4 + 3] = _uv4_234.w;
                    }
                }
                #pragma unroll
                for (int h_26 = 0; h_26 < 2; h_26++) {
                    {
                        uint4 _uv4_235 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(y_up) + (blk_4 * 8 + h_26 * 4) + 0);
                        uw[h_26 * 4 + 0] = _uv4_235.x;
                        uw[h_26 * 4 + 1] = _uv4_235.y;
                        uw[h_26 * 4 + 2] = _uv4_235.z;
                        uw[h_26 * 4 + 3] = _uv4_235.w;
                    }
                }
                alignas(8) float gv[16];
                alignas(8) float uv[16];
                #pragma unroll
                for (int _pair = 0; _pair < 8; _pair++) {
                    asm volatile(
                        "{\n\t"
                        ".reg .b16 h_lo, h_hi;\n\t"
                        ".reg .b32 f_lo, f_hi;\n\t"
                        "mov.b32 {h_lo, h_hi}, %1;\n\t"
                        "cvt.f32.f16 f_lo, h_lo;\n\t"
                        "cvt.f32.f16 f_hi, h_hi;\n\t"
                        "mov.b64 %0, {f_lo, f_hi};\n\t"
                        "}\n"
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(gw[_pair]));
                }
                #pragma unroll
                for (int _pair = 0; _pair < 8; _pair++) {
                    asm volatile(
                        "{\n\t"
                        ".reg .b16 h_lo, h_hi;\n\t"
                        ".reg .b32 f_lo, f_hi;\n\t"
                        "mov.b32 {h_lo, h_hi}, %1;\n\t"
                        "cvt.f32.f16 f_lo, h_lo;\n\t"
                        "cvt.f32.f16 f_hi, h_hi;\n\t"
                        "mov.b64 %0, {f_lo, f_hi};\n\t"
                        "}\n"
                        : "=l"(*reinterpret_cast<unsigned long long*>(&uv[_pair * 2]))
                        : "r"(uw[_pair]));
                }
                alignas(8) unsigned int hw_0[8];
                #pragma unroll
                for (int i_40 = 0; i_40 < 16; i_40++) {
                    float _neg_237;
                    asm("neg.f32 %0, %1;" : "=f"(_neg_237) : "f"(gv[i_40]));
                    float _exp_236 = expf(_neg_237);
                    float den;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(den) : "f"(_exp_236), "f"(1.0f));
                    float _fdiv_238 = __fdiv_rn(1.0f, den);
                    gv[i_40] = mul_f32_rn_noftz(gv[i_40], _fdiv_238);
                }
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    hw_0[_lp] = *(uint32_t*)&_h2;
                }
                #pragma unroll
                for (int _pair = 0; _pair < 8; _pair++) {
                    asm volatile(
                        "{\n\t"
                        ".reg .b16 h_lo, h_hi;\n\t"
                        ".reg .b32 f_lo, f_hi;\n\t"
                        "mov.b32 {h_lo, h_hi}, %1;\n\t"
                        "cvt.f32.f16 f_lo, h_lo;\n\t"
                        "cvt.f32.f16 f_hi, h_hi;\n\t"
                        "mov.b64 %0, {f_lo, f_hi};\n\t"
                        "}\n"
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(hw_0[_pair]));
                }
                #pragma unroll
                for (int i_41 = 0; i_41 < 16; i_41++) {
                    gv[i_41] = mul_f32_rn_noftz(gv[i_41], uv[i_41]);
                }
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    hw_0[_lp] = *(uint32_t*)&_h2;
                }
                #pragma unroll
                for (int _pair = 0; _pair < 8; _pair++) {
                    asm volatile(
                        "{\n\t"
                        ".reg .b16 h_lo, h_hi;\n\t"
                        ".reg .b32 f_lo, f_hi;\n\t"
                        "mov.b32 {h_lo, h_hi}, %1;\n\t"
                        "cvt.f32.f16 f_lo, h_lo;\n\t"
                        "cvt.f32.f16 f_hi, h_hi;\n\t"
                        "mov.b64 %0, {f_lo, f_hi};\n\t"
                        "}\n"
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(hw_0[_pair]));
                }
                float q_amax_6 = 0.0f;
                #pragma unroll
                for (int i_42 = 0; i_42 < 16; i_42++) {
                    float _abs_239;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_239) : "f"(gv[i_42]));
                    q_amax_6 = max_noftz(q_amax_6, _abs_239);
                }
                float q_v_6 = __fdiv_rn(q_amax_6, mul_f32_rn_noftz(g_down, 6.0f));
                uint16_t q_sf_pair_6;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_6) : "f"(0.0f), "f"(q_v_6));
                unsigned int q_sf_byte_6 = (unsigned int)q_sf_pair_6 & 255;
                uint16_t _e4m3x2_decode_241 = (uint16_t)(q_sf_byte_6 & 0xFFu);
                uint32_t _f16x2_decode_241;
                float _fp8_e4m3_decode_240;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_241) : "h"(_e4m3x2_decode_241));
                uint16_t _f16_decode_241 = (uint16_t)_f16x2_decode_241;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_240) : "h"(_f16_decode_241));
                float q_scale_6;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_6) : "f"(_fp8_e4m3_decode_240), "f"(g_down));
                float _fdiv_242 = __fdiv_rn(1.0f, q_scale_6);
                float q_rcp_6 = ((q_sf_byte_6 != 0) ? _fdiv_242 : 0.0f);
                #pragma unroll
                for (int i_43 = 0; i_43 < 16; i_43++) {
                    gv[i_43] = mul_f32_rn_noftz(gv[i_43], q_rcp_6);
                }
                alignas(8) unsigned int q_codes_6[2];
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_6[0]) : "f"(gv[0]), "f"(gv[1]), "f"(gv[2]), "f"(gv[3]), "f"(gv[4]), "f"(gv[5]), "f"(gv[6]), "f"(gv[7]));
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_6[1]) : "f"(gv[8]), "f"(gv[9]), "f"(gv[10]), "f"(gv[11]), "f"(gv[12]), "f"(gv[13]), "f"(gv[14]), "f"(gv[15]));
                reinterpret_cast<int2*>(reinterpret_cast<unsigned int*>(xdn) + blk_4 * 2)[0] = reinterpret_cast<int2*>(q_codes_6)[0];
                *(reinterpret_cast<unsigned char*>(sxdn + blk_4) + (0)) = (unsigned char)(q_sf_byte_6);
            }
        }
        asm volatile("fence.proxy.async.global;" ::: "memory");
        __syncthreads();
        if (warp == 4) {
            if (elect_sync()) {
                asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(bar) + (65 + l))), "r"(static_cast<unsigned int>(1)) : "memory");
                unsigned int _arrived_15_first;
                asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_15_first) : "l"(bar + (65 + l)) : "memory");
                unsigned int _arrived_15 = _arrived_15_first;
                while (static_cast<unsigned int>(_arrived_15 - static_cast<unsigned int>((unsigned int)num_bids)) >= static_cast<unsigned int>(2147483648u)) {
                    asm volatile("nanosleep.u32 %0;" :: "r"(16));
                    unsigned int _arrived_15_next;
                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_15_next) : "l"(bar + (65 + l)) : "memory");
                    _arrived_15 = _arrived_15_next;
                }
                asm volatile("fence.acquire.gpu;" ::: "memory");
                asm volatile("fence.proxy.async.global;" ::: "memory");
            }
        }
        __syncthreads();
        float s_down = (layer_gx + l * 10)[8] * (layer_gw + l * 10)[8];
        if (warp == 4) {
            #pragma unroll 1
            for (int item_36 = bid; item_36 < 40; item_36 += G) {
                int load_tile_11 = item_36;
                int k_first_11 = 0;
                #pragma unroll 1
                for (int kt_22 = 0; kt_22 < 68; kt_22++) {
                    mbarrier_wait(w_empty_addr + (w_load) * 8, _phase_w_empty);
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(w_full_addr + (w_load) * 8, 27648);
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(W_addr + w_load * 16384), "l"((&down_W)), "r"((k_first_11 + kt_22) * 128), "r"(load_tile_11 * 128), "r"(l),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(SW_addr + w_load * 2048), "l"((&down_SW)), "r"((k_first_11 + kt_22) * 16), "r"(load_tile_11 * 128), "r"(l),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(X_addr + w_load * 8192), "l"((&XDN)), "r"((k_first_11 + kt_22) * 128), "r"(0),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(SX_addr + w_load * 1024), "l"((&SXDN)), "r"((k_first_11 + kt_22) * 16), "r"(0),
                               "r"(w_full_addr + (w_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    }
                    w_load += 1;
                    if (w_load == 6) { w_load = 0; _phase_w_empty ^= 1; }
                }
            }
        }
        if (warp == 5) {
            alignas(8) unsigned int ph_sf_rows_10[24];
            #pragma unroll 1
            for (int item_37 = bid; item_37 < 40; item_37 += G) {
                int acc_base_20 = (int)acc_mma * 64;
                mbarrier_wait(acc_empty_addr + (acc_mma) * 8, _phase_acc_empty);
                #pragma unroll 1
                for (int kt_23 = 0; kt_23 < 68; kt_23++) {
                    mbarrier_wait(w_full_addr + (w_mma) * 8, _phase_w_full);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_10[0])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_10[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_10[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_10[(0) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)(lane * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_10[4])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_10[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_10[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_10[(4) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((32 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_10[8])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_10[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_10[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_10[(8) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((64 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_10[12])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_10[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_10[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_10[(12) + 3]))
                        : "r"(SW_addr + w_mma * 2048 + (unsigned int)((96 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_10[16])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_10[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_10[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_10[(16) + 3]))
                        : "r"(SX_addr + w_mma * 1024 + (unsigned int)(lane * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_10[20])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_10[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_10[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&ph_sf_rows_10[(20) + 3]))
                        : "r"(SX_addr + w_mma * 1024 + (unsigned int)((32 + lane) * 16)));
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(lane * 16)), "r"(ph_sf_rows_10[0]), "r"(ph_sf_rows_10[4]), "r"(ph_sf_rows_10[8]), "r"(ph_sf_rows_10[12]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(lane * 16)), "r"(ph_sf_rows_10[16]), "r"(ph_sf_rows_10[20]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(512 + lane * 16)), "r"(ph_sf_rows_10[1]), "r"(ph_sf_rows_10[5]), "r"(ph_sf_rows_10[9]), "r"(ph_sf_rows_10[13]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(512 + lane * 16)), "r"(ph_sf_rows_10[17]), "r"(ph_sf_rows_10[21]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(1024 + lane * 16)), "r"(ph_sf_rows_10[2]), "r"(ph_sf_rows_10[6]), "r"(ph_sf_rows_10[10]), "r"(ph_sf_rows_10[14]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(1024 + lane * 16)), "r"(ph_sf_rows_10[18]), "r"(ph_sf_rows_10[22]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(1536 + lane * 16)), "r"(ph_sf_rows_10[3]), "r"(ph_sf_rows_10[7]), "r"(ph_sf_rows_10[11]), "r"(ph_sf_rows_10[15]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(1536 + lane * 16)), "r"(ph_sf_rows_10[19]), "r"(ph_sf_rows_10[23]), "r"(0), "r"(0) : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    int sf_col_10 = (int)w_mma * 16;
                    int init_flag_10 = ((kt_23 == 0) ? 1 : 0);
                    if (elect_sync()) {
                        mbarrier_arrive(w_empty_addr + (w_mma) * 8);
                        tcgen05_cp_32x128b_warpx4(tmem_sfa + w_mma * 16, make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 4), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 32)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 8), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 64)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 12), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 96)));
                        tcgen05_cp_32x128b_warpx4(tmem_sfb + w_mma * 16, make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 4), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 32)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 8), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 64)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 12), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 96)));
                        int _smem_desc_lo_243 = (((W_addr) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_244 = (((X_addr) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_243) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_244) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_20)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + sf_col_10 + 0, tmem_sfb + sf_col_10 + 0, ((init_flag_10) ? 0 : 1));
                        }
                        int _smem_desc_lo_245 = (((W_addr + 32) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_246 = (((X_addr + 32) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_245) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_246) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_20)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_10 + 4) + 0, tmem_sfb + (sf_col_10 + 4) + 0, 1);
                        }
                        int _smem_desc_lo_247 = (((W_addr + 64) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_248 = (((X_addr + 64) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_247) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_248) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_20)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_10 + 8) + 0, tmem_sfb + (sf_col_10 + 8) + 0, 1);
                        }
                        int _smem_desc_lo_249 = (((W_addr + 96) >> 4) & 0x3FFF) + (w_mma) * 1024;
                        int _smem_desc_lo_250 = (((X_addr + 96) >> 4) & 0x3FFF) + (w_mma) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_249) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_250) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_20)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col_10 + 12) + 0, tmem_sfb + (sf_col_10 + 12) + 0, 1);
                        }
                        tcgen05_commit(w_empty_addr + (w_mma) * 8);
                    }
                    w_mma += 1;
                    if (w_mma == 6) { w_mma = 0; _phase_w_full ^= 1; }
                }
                elect_commit(acc_full_addr + (acc_mma) * 8);
                acc_mma += 1;
                if (acc_mma == 2) { acc_mma = 0; _phase_acc_empty ^= 1; }
            }
        }
        if (warp < 4) {
            alignas(8) float ph_accum_10[64];
            alignas(8) float ph_part_10[4];
            #pragma unroll 1
            for (int item_38 = bid; item_38 < 40; item_38 += G) {
                int tile_11 = item_38;
                int acc_base_21 = (int)acc_epi * 64;
                int lane_addr_10 = taddr + (unsigned int)(warp * 32 << 16) + (unsigned int)acc_base_21;
                mbarrier_wait(acc_full_addr + (acc_epi) * 8, _phase_acc_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(ph_accum_10[0]), "=f"(ph_accum_10[1]), "=f"(ph_accum_10[2]), "=f"(ph_accum_10[3]), "=f"(ph_accum_10[4]), "=f"(ph_accum_10[5]), "=f"(ph_accum_10[6]), "=f"(ph_accum_10[7]), "=f"(ph_accum_10[8]), "=f"(ph_accum_10[9]), "=f"(ph_accum_10[10]), "=f"(ph_accum_10[11]), "=f"(ph_accum_10[12]), "=f"(ph_accum_10[13]), "=f"(ph_accum_10[14]), "=f"(ph_accum_10[15]), "=f"(ph_accum_10[16]), "=f"(ph_accum_10[17]), "=f"(ph_accum_10[18]), "=f"(ph_accum_10[19]), "=f"(ph_accum_10[20]), "=f"(ph_accum_10[21]), "=f"(ph_accum_10[22]), "=f"(ph_accum_10[23]), "=f"(ph_accum_10[24]), "=f"(ph_accum_10[25]), "=f"(ph_accum_10[26]), "=f"(ph_accum_10[27]), "=f"(ph_accum_10[28]), "=f"(ph_accum_10[29]), "=f"(ph_accum_10[30]), "=f"(ph_accum_10[31])
                    : "r"(lane_addr_10));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(ph_accum_10[32]), "=f"(ph_accum_10[33]), "=f"(ph_accum_10[34]), "=f"(ph_accum_10[35]), "=f"(ph_accum_10[36]), "=f"(ph_accum_10[37]), "=f"(ph_accum_10[38]), "=f"(ph_accum_10[39]), "=f"(ph_accum_10[40]), "=f"(ph_accum_10[41]), "=f"(ph_accum_10[42]), "=f"(ph_accum_10[43]), "=f"(ph_accum_10[44]), "=f"(ph_accum_10[45]), "=f"(ph_accum_10[46]), "=f"(ph_accum_10[47]), "=f"(ph_accum_10[48]), "=f"(ph_accum_10[49]), "=f"(ph_accum_10[50]), "=f"(ph_accum_10[51]), "=f"(ph_accum_10[52]), "=f"(ph_accum_10[53]), "=f"(ph_accum_10[54]), "=f"(ph_accum_10[55]), "=f"(ph_accum_10[56]), "=f"(ph_accum_10[57]), "=f"(ph_accum_10[58]), "=f"(ph_accum_10[59]), "=f"(ph_accum_10[60]), "=f"(ph_accum_10[61]), "=f"(ph_accum_10[62]), "=f"(ph_accum_10[63])
                    : "r"(lane_addr_10 + 32));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(acc_empty_addr + (acc_epi) * 8);
                acc_epi += 1;
                if (acc_epi == 2) { acc_epi = 0; _phase_acc_full ^= 1; }
                int finished_12 = 1;
                if (finished_12 != 0) {
                    #pragma unroll
                    for (int m_10 = 0; m_10 < 64; m_10++) {
                        if (8 > m_10) {
                            *(reinterpret_cast<__half*>(ff) + (m_10 * 5120 + tile_11 * 128 + tid)) = (__half)(ph_accum_10[m_10] * s_down);
                        }
                    }
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        __syncthreads();
        if (warp == 4) {
            if (elect_sync()) {
                asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(bar) + (70 + l))), "r"(static_cast<unsigned int>(1)) : "memory");
                unsigned int _arrived_16_first;
                asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_16_first) : "l"(bar + (70 + l)) : "memory");
                unsigned int _arrived_16 = _arrived_16_first;
                while (static_cast<unsigned int>(_arrived_16 - static_cast<unsigned int>((unsigned int)num_bids)) >= static_cast<unsigned int>(2147483648u)) {
                    asm volatile("nanosleep.u32 %0;" :: "r"(16));
                    unsigned int _arrived_16_next;
                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_16_next) : "l"(bar + (70 + l)) : "memory");
                    _arrived_16 = _arrived_16_next;
                }
                asm volatile("fence.acquire.gpu;" ::: "memory");
            }
        }
        __syncthreads();
        if (warp < 4) {
            #pragma unroll 1
            for (int item_39 = bid; item_39 < 40; item_39 += G) {
                int row_6 = item_39 / 5;
                int chunk_4 = item_39 % 5 * 128 + tid;
                alignas(8) float s_12[8];
                #pragma unroll
                for (int i_44 = 0; i_44 < 8; i_44++) {
                    s_12[i_44] = 0.0f;
                }
                alignas(8) unsigned int cs_xw_3[4];
                alignas(8) unsigned int cs_bw_3[4];
                alignas(8) float cs_xv_3[8];
                alignas(8) float cs_bv_3[8];
                int cs_coef_at_3 = row_6 * 640 + 320 + chunk_4 / 4;
                int cs_high_3 = chunk_4 & 2;
                #pragma unroll
                for (int cs_tap_3 = 0; cs_tap_3 < 2; cs_tap_3++) {
                    if (row_6 >= cs_tap_3) {
                        {
                            uint4 _uv4_251 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(ff) + ((row_6 - cs_tap_3) * 2560 + chunk_4 * 4) + 0);
                            cs_xw_3[0 + 0] = _uv4_251.x;
                            cs_xw_3[0 + 1] = _uv4_251.y;
                            cs_xw_3[0 + 2] = _uv4_251.z;
                            cs_xw_3[0 + 3] = _uv4_251.w;
                        }
                        {
                            uint4 _uv4_252 = *reinterpret_cast<const uint4*>(mlp_base + l * 10240 + ((2 + cs_tap_3) * 2560 + chunk_4 * 4) + 0);
                            cs_bw_3[0 + 0] = _uv4_252.x;
                            cs_bw_3[0 + 1] = _uv4_252.y;
                            cs_bw_3[0 + 2] = _uv4_252.z;
                            cs_bw_3[0 + 3] = _uv4_252.w;
                        }
                        unsigned int cs_cw_3 = c_w[cs_coef_at_3 + cs_tap_3 * 160];
                        unsigned int cs_half_3 = ((cs_high_3 != 0) ? cs_cw_3 >> 16 : cs_cw_3);
                        float cs_coef_3;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(cs_coef_3) : "h"((uint16_t)(cs_half_3)));
                        #pragma unroll
                        for (int _pair = 0; _pair < 4; _pair++) {
                            asm volatile(
                                "{\n\t"
                                ".reg .b16 h_lo, h_hi;\n\t"
                                ".reg .b32 f_lo, f_hi;\n\t"
                                "mov.b32 {h_lo, h_hi}, %1;\n\t"
                                "cvt.f32.f16 f_lo, h_lo;\n\t"
                                "cvt.f32.f16 f_hi, h_hi;\n\t"
                                "mov.b64 %0, {f_lo, f_hi};\n\t"
                                "}\n"
                                : "=l"(*reinterpret_cast<unsigned long long*>(&cs_xv_3[_pair * 2]))
                                : "r"(cs_xw_3[_pair]));
                        }
                        #pragma unroll
                        for (int _pair = 0; _pair < 4; _pair++) {
                            asm volatile(
                                "{\n\t"
                                ".reg .b16 h_lo, h_hi;\n\t"
                                ".reg .b32 f_lo, f_hi;\n\t"
                                "mov.b32 {h_lo, h_hi}, %1;\n\t"
                                "cvt.f32.f16 f_lo, h_lo;\n\t"
                                "cvt.f32.f16 f_hi, h_hi;\n\t"
                                "mov.b64 %0, {f_lo, f_hi};\n\t"
                                "}\n"
                                : "=l"(*reinterpret_cast<unsigned long long*>(&cs_bv_3[_pair * 2]))
                                : "r"(cs_bw_3[_pair]));
                        }
                        #pragma unroll
                        for (int cs_i_3 = 0; cs_i_3 < 8; cs_i_3++) {
                            float _add_253;
                            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_253) : "f"(cs_bv_3[cs_i_3]), "f"(cs_coef_3));
                            s_12[cs_i_3] = __fmaf_rn(_add_253, cs_xv_3[cs_i_3], s_12[cs_i_3]);
                        }
                    }
                }
                int at_4 = row_6 * 5120 + chunk_4 * 8;
                alignas(8) float h_27[8];
                #pragma unroll
                for (int q_2 = 0; q_2 < 2; q_2++) {
                    {
                        float4 _v4 = *reinterpret_cast<const float4*>(h + (at_4 + q_2 * 4) + 0);
                        h_27[q_2 * 4 + 0] = _v4.x;
                        h_27[q_2 * 4 + 1] = _v4.y;
                        h_27[q_2 * 4 + 2] = _v4.z;
                        h_27[q_2 * 4 + 3] = _v4.w;
                    }
                }
                #pragma unroll
                for (int i_45 = 0; i_45 < 8; i_45++) {
                    float _add_255;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_255) : "f"(s_12[i_45]), "f"(h_27[i_45]));
                    h_27[i_45] = _add_255;
                }
                #pragma unroll
                for (int q_3 = 0; q_3 < 2; q_3++) {
                    {
                        float4 _v4 = make_float4(h_27[q_3 * 4 + 0], h_27[q_3 * 4 + 1], h_27[q_3 * 4 + 2], h_27[q_3 * 4 + 3]);
                        *reinterpret_cast<float4*>((h + (at_4 + q_3 * 4)) + 0) = _v4;
                    }
                }
            }
        }
        __syncthreads();
        if (warp == 4) {
            if (elect_sync()) {
                asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(bar) + (75 + l))), "r"(static_cast<unsigned int>(1)) : "memory");
                unsigned int _arrived_17_first;
                asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_17_first) : "l"(bar + (75 + l)) : "memory");
                unsigned int _arrived_17 = _arrived_17_first;
                while (static_cast<unsigned int>(_arrived_17 - static_cast<unsigned int>((unsigned int)num_bids)) >= static_cast<unsigned int>(2147483648u)) {
                    asm volatile("nanosleep.u32 %0;" :: "r"(16));
                    unsigned int _arrived_17_next;
                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_17_next) : "l"(bar + (75 + l)) : "memory");
                    _arrived_17 = _arrived_17_next;
                }
                asm volatile("fence.acquire.gpu;" ::: "memory");
            }
        }
        __syncthreads();
        if (l < 4) {
            alignas(8) float nv_3[16];
            alignas(8) float nv_hi[16];
            alignas(8) unsigned int ww_2[8];
            #pragma unroll
            for (int h_28 = 0; h_28 < 2; h_28++) {
                {
                    uint4 _uv4_256 = *reinterpret_cast<const uint4*>(norm_in + (l + 1) * 2560 + (tid * 8 + h_28 * 4) + 0);
                    ww_2[h_28 * 4 + 0] = _uv4_256.x;
                    ww_2[h_28 * 4 + 1] = _uv4_256.y;
                    ww_2[h_28 * 4 + 2] = _uv4_256.z;
                    ww_2[h_28 * 4 + 3] = _uv4_256.w;
                }
            }
            #pragma unroll
            for (int _pair = 0; _pair < 8; _pair++) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 h_lo, h_hi;\n\t"
                    ".reg .b32 f_lo, f_hi;\n\t"
                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                    "}\n"
                    : "=l"(*reinterpret_cast<unsigned long long*>(&nv_3[_pair * 2]))
                    : "r"(ww_2[_pair]));
            }
            if (tid < 64) {
                #pragma unroll
                for (int h_29 = 0; h_29 < 2; h_29++) {
                    {
                        uint4 _uv4_257 = *reinterpret_cast<const uint4*>(norm_in + (l + 1) * 2560 + ((tid + 256) * 8 + h_29 * 4) + 0);
                        ww_2[h_29 * 4 + 0] = _uv4_257.x;
                        ww_2[h_29 * 4 + 1] = _uv4_257.y;
                        ww_2[h_29 * 4 + 2] = _uv4_257.z;
                        ww_2[h_29 * 4 + 3] = _uv4_257.w;
                    }
                }
                #pragma unroll
                for (int _pair = 0; _pair < 8; _pair++) {
                    asm volatile(
                        "{\n\t"
                        ".reg .b16 h_lo, h_hi;\n\t"
                        ".reg .b32 f_lo, f_hi;\n\t"
                        "mov.b32 {h_lo, h_hi}, %1;\n\t"
                        "cvt.f32.f16 f_lo, h_lo;\n\t"
                        "cvt.f32.f16 f_hi, h_hi;\n\t"
                        "mov.b64 %0, {f_lo, f_hi};\n\t"
                        "}\n"
                        : "=l"(*reinterpret_cast<unsigned long long*>(&nv_hi[_pair * 2]))
                        : "r"(ww_2[_pair]));
                }
            }
            #pragma unroll 1
            for (int row_7 = bid; row_7 < 8; row_7 += G) {
                int at_5 = row_7 * 2560 + tid * 8;
                int at_f_3 = row_7 * 5120 + tid * 16;
                alignas(8) float xv_3[16];
                alignas(8) float xv_hi_3[16];
                #pragma unroll
                for (int h_30 = 0; h_30 < 4; h_30++) {
                    {
                        float4 _v4 = *reinterpret_cast<const float4*>(h + (at_f_3 + h_30 * 4) + 0);
                        xv_3[h_30 * 4 + 0] = _v4.x;
                        xv_3[h_30 * 4 + 1] = _v4.y;
                        xv_3[h_30 * 4 + 2] = _v4.z;
                        xv_3[h_30 * 4 + 3] = _v4.w;
                    }
                }
                if (tid < 64) {
                    #pragma unroll
                    for (int h_31 = 0; h_31 < 4; h_31++) {
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(h + (at_f_3 + 4096 + h_31 * 4) + 0);
                            xv_hi_3[h_31 * 4 + 0] = _v4.x;
                            xv_hi_3[h_31 * 4 + 1] = _v4.y;
                            xv_hi_3[h_31 * 4 + 2] = _v4.z;
                            xv_hi_3[h_31 * 4 + 3] = _v4.w;
                        }
                    }
                }
                float total_3 = 0.0f;
                #pragma unroll
                for (int i_46 = 0; i_46 < 16; i_46++) {
                    total_3 = __fmaf_rn(xv_3[i_46], xv_3[i_46], total_3);
                }
                if (tid < 64) {
                    #pragma unroll
                    for (int i_47 = 0; i_47 < 16; i_47++) {
                        total_3 = __fmaf_rn(xv_hi_3[i_47], xv_hi_3[i_47], total_3);
                    }
                }
                #pragma unroll
                for (int step_3 = 0; step_3 < 5; step_3++) {
                    float _shfl_xor_sync_260 = __shfl_xor_sync(0xFFFFFFFF, total_3, 16 >> step_3);
                    total_3 += _shfl_xor_sync_260;
                }
                if (lane == 0) {
                    norm_partials[warp] = total_3;
                }
                __syncthreads();
                float row_sum_3 = 0.0f;
                #pragma unroll
                for (int w_3 = 0; w_3 < 8; w_3++) {
                    row_sum_3 += norm_partials[w_3];
                }
                float _fdiv_261 = __fdiv_rn(row_sum_3, 5120.0f);
                float rms_3;
                asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(rms_3) : "f"(_fdiv_261 + 1e-06f));
                alignas(8) float nv_3_1[16];
                #pragma unroll
                for (int i_48 = 0; i_48 < 16; i_48++) {
                    float _fdiv_262 = __fdiv_rn(xv_3[i_48], rms_3);
                    nv_3_1[i_48] = _fdiv_262;
                }
                alignas(8) unsigned int nw_3[8];
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(nv_3_1[_lp*2 + 0], nv_3_1[_lp*2+1 + 0]));
                    nw_3[_lp] = *(uint32_t*)&_h2;
                }
                alignas(8) float n16_3[16];
                #pragma unroll
                for (int _pair = 0; _pair < 8; _pair++) {
                    asm volatile(
                        "{\n\t"
                        ".reg .b16 h_lo, h_hi;\n\t"
                        ".reg .b32 f_lo, f_hi;\n\t"
                        "mov.b32 {h_lo, h_hi}, %1;\n\t"
                        "cvt.f32.f16 f_lo, h_lo;\n\t"
                        "cvt.f32.f16 f_hi, h_hi;\n\t"
                        "mov.b64 %0, {f_lo, f_hi};\n\t"
                        "}\n"
                        : "=l"(*reinterpret_cast<unsigned long long*>(&n16_3[_pair * 2]))
                        : "r"(nw_3[_pair]));
                }
                alignas(8) float yv_3[16];
                #pragma unroll
                for (int i_49 = 0; i_49 < 16; i_49++) {
                    yv_3[i_49] = mul_f32_rn_noftz(n16_3[i_49], nv_3[i_49]);
                }
                alignas(8) unsigned int yw_3[8];
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(yv_3[_lp*2 + 0], yv_3[_lp*2+1 + 0]));
                    yw_3[_lp] = *(uint32_t*)&_h2;
                }
                #pragma unroll
                for (int h_32 = 0; h_32 < 2; h_32++) {
                    {
                        auto _gst_263 = a_w + (at_5 + h_32 * 4);
                        __builtin_assume(__isGlobal(_gst_263));
                        reinterpret_cast<int4*>(_gst_263)[0] = reinterpret_cast<int4*>(yw_3 + (h_32 * 4))[0];
                    }
                }
                alignas(8) float qv_2[16];
                #pragma unroll
                for (int _pair = 0; _pair < 8; _pair++) {
                    asm volatile(
                        "{\n\t"
                        ".reg .b16 h_lo, h_hi;\n\t"
                        ".reg .b32 f_lo, f_hi;\n\t"
                        "mov.b32 {h_lo, h_hi}, %1;\n\t"
                        "cvt.f32.f16 f_lo, h_lo;\n\t"
                        "cvt.f32.f16 f_hi, h_hi;\n\t"
                        "mov.b64 %0, {f_lo, f_hi};\n\t"
                        "}\n"
                        : "=l"(*reinterpret_cast<unsigned long long*>(&qv_2[_pair * 2]))
                        : "r"(yw_3[_pair]));
                }
                float g_2 = (layer_gx + l * 10 + 10)[0];
                float q_amax_7 = 0.0f;
                #pragma unroll
                for (int i_50 = 0; i_50 < 16; i_50++) {
                    float _abs_264;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_264) : "f"(qv_2[i_50]));
                    q_amax_7 = max_noftz(q_amax_7, _abs_264);
                }
                float q_v_7 = __fdiv_rn(q_amax_7, mul_f32_rn_noftz(g_2, 6.0f));
                uint16_t q_sf_pair_7;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_7) : "f"(0.0f), "f"(q_v_7));
                unsigned int q_sf_byte_7 = (unsigned int)q_sf_pair_7 & 255;
                uint16_t _e4m3x2_decode_266 = (uint16_t)(q_sf_byte_7 & 0xFFu);
                uint32_t _f16x2_decode_266;
                float _fp8_e4m3_decode_265;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_266) : "h"(_e4m3x2_decode_266));
                uint16_t _f16_decode_266 = (uint16_t)_f16x2_decode_266;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_265) : "h"(_f16_decode_266));
                float q_scale_7;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_7) : "f"(_fp8_e4m3_decode_265), "f"(g_2));
                float _fdiv_267 = __fdiv_rn(1.0f, q_scale_7);
                float q_rcp_7 = ((q_sf_byte_7 != 0) ? _fdiv_267 : 0.0f);
                #pragma unroll
                for (int i_51 = 0; i_51 < 16; i_51++) {
                    qv_2[i_51] = mul_f32_rn_noftz(qv_2[i_51], q_rcp_7);
                }
                alignas(8) unsigned int q_codes_7[2];
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_7[0]) : "f"(qv_2[0]), "f"(qv_2[1]), "f"(qv_2[2]), "f"(qv_2[3]), "f"(qv_2[4]), "f"(qv_2[5]), "f"(qv_2[6]), "f"(qv_2[7]));
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_7[1]) : "f"(qv_2[8]), "f"(qv_2[9]), "f"(qv_2[10]), "f"(qv_2[11]), "f"(qv_2[12]), "f"(qv_2[13]), "f"(qv_2[14]), "f"(qv_2[15]));
                {
                    auto _gst_268 = xa_w + (row_7 * 320 + tid) * 2;
                    __builtin_assume(__isGlobal(_gst_268));
                    reinterpret_cast<int2*>(_gst_268)[0] = reinterpret_cast<int2*>(q_codes_7)[0];
                }
                *(reinterpret_cast<unsigned char*>(sxa + (row_7 * 320 + tid)) + (0)) = (unsigned char)(q_sf_byte_7);
                if (tid < 64) {
                    alignas(8) float nv_4[16];
                    #pragma unroll
                    for (int i_52 = 0; i_52 < 16; i_52++) {
                        float _fdiv_269 = __fdiv_rn(xv_hi_3[i_52], rms_3);
                        nv_4[i_52] = _fdiv_269;
                    }
                    alignas(8) unsigned int nw_3_1[8];
                    #pragma unroll
                    for (int _lp = 0; _lp < 8; _lp++) {
                        __half2 _h2 = __float22half2_rn(make_float2(nv_4[_lp*2 + 0], nv_4[_lp*2+1 + 0]));
                        nw_3_1[_lp] = *(uint32_t*)&_h2;
                    }
                    alignas(8) float n16_3_1[16];
                    #pragma unroll
                    for (int _pair = 0; _pair < 8; _pair++) {
                        asm volatile(
                            "{\n\t"
                            ".reg .b16 h_lo, h_hi;\n\t"
                            ".reg .b32 f_lo, f_hi;\n\t"
                            "mov.b32 {h_lo, h_hi}, %1;\n\t"
                            "cvt.f32.f16 f_lo, h_lo;\n\t"
                            "cvt.f32.f16 f_hi, h_hi;\n\t"
                            "mov.b64 %0, {f_lo, f_hi};\n\t"
                            "}\n"
                            : "=l"(*reinterpret_cast<unsigned long long*>(&n16_3_1[_pair * 2]))
                            : "r"(nw_3_1[_pair]));
                    }
                    alignas(8) float yv_3_1[16];
                    #pragma unroll
                    for (int i_53 = 0; i_53 < 16; i_53++) {
                        yv_3_1[i_53] = mul_f32_rn_noftz(n16_3_1[i_53], nv_hi[i_53]);
                    }
                    alignas(8) unsigned int yw_3_1[8];
                    #pragma unroll
                    for (int _lp = 0; _lp < 8; _lp++) {
                        __half2 _h2 = __float22half2_rn(make_float2(yv_3_1[_lp*2 + 0], yv_3_1[_lp*2+1 + 0]));
                        yw_3_1[_lp] = *(uint32_t*)&_h2;
                    }
                    #pragma unroll
                    for (int h_33 = 0; h_33 < 2; h_33++) {
                        {
                            auto _gst_270 = a_w + (at_5 + 2048 + h_33 * 4);
                            __builtin_assume(__isGlobal(_gst_270));
                            reinterpret_cast<int4*>(_gst_270)[0] = reinterpret_cast<int4*>(yw_3_1 + (h_33 * 4))[0];
                        }
                    }
                    alignas(8) float qv_2_1[16];
                    #pragma unroll
                    for (int _pair = 0; _pair < 8; _pair++) {
                        asm volatile(
                            "{\n\t"
                            ".reg .b16 h_lo, h_hi;\n\t"
                            ".reg .b32 f_lo, f_hi;\n\t"
                            "mov.b32 {h_lo, h_hi}, %1;\n\t"
                            "cvt.f32.f16 f_lo, h_lo;\n\t"
                            "cvt.f32.f16 f_hi, h_hi;\n\t"
                            "mov.b64 %0, {f_lo, f_hi};\n\t"
                            "}\n"
                            : "=l"(*reinterpret_cast<unsigned long long*>(&qv_2_1[_pair * 2]))
                            : "r"(yw_3_1[_pair]));
                    }
                    float g_2_1 = (layer_gx + l * 10 + 10)[0];
                    float q_amax_2_1 = 0.0f;
                    #pragma unroll
                    for (int i_54 = 0; i_54 < 16; i_54++) {
                        float _abs_271;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_271) : "f"(qv_2_1[i_54]));
                        q_amax_2_1 = max_noftz(q_amax_2_1, _abs_271);
                    }
                    float q_v_2_1 = __fdiv_rn(q_amax_2_1, mul_f32_rn_noftz(g_2_1, 6.0f));
                    uint16_t q_sf_pair_2_1;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_2_1) : "f"(0.0f), "f"(q_v_2_1));
                    unsigned int q_sf_byte_2_1 = (unsigned int)q_sf_pair_2_1 & 255;
                    uint16_t _e4m3x2_decode_273 = (uint16_t)(q_sf_byte_2_1 & 0xFFu);
                    uint32_t _f16x2_decode_273;
                    float _fp8_e4m3_decode_272;
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_273) : "h"(_e4m3x2_decode_273));
                    uint16_t _f16_decode_273 = (uint16_t)_f16x2_decode_273;
                    asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_272) : "h"(_f16_decode_273));
                    float q_scale_2_1;
                    asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_2_1) : "f"(_fp8_e4m3_decode_272), "f"(g_2_1));
                    float _fdiv_274 = __fdiv_rn(1.0f, q_scale_2_1);
                    float q_rcp_2_1 = ((q_sf_byte_2_1 != 0) ? _fdiv_274 : 0.0f);
                    #pragma unroll
                    for (int i_55 = 0; i_55 < 16; i_55++) {
                        qv_2_1[i_55] = mul_f32_rn_noftz(qv_2_1[i_55], q_rcp_2_1);
                    }
                    alignas(8) unsigned int q_codes_2_1[2];
                    asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_2_1[0]) : "f"(qv_2_1[0]), "f"(qv_2_1[1]), "f"(qv_2_1[2]), "f"(qv_2_1[3]), "f"(qv_2_1[4]), "f"(qv_2_1[5]), "f"(qv_2_1[6]), "f"(qv_2_1[7]));
                    asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_2_1[1]) : "f"(qv_2_1[8]), "f"(qv_2_1[9]), "f"(qv_2_1[10]), "f"(qv_2_1[11]), "f"(qv_2_1[12]), "f"(qv_2_1[13]), "f"(qv_2_1[14]), "f"(qv_2_1[15]));
                    {
                        auto _gst_275 = xa_w + (row_7 * 320 + (tid + 256)) * 2;
                        __builtin_assume(__isGlobal(_gst_275));
                        reinterpret_cast<int2*>(_gst_275)[0] = reinterpret_cast<int2*>(q_codes_2_1)[0];
                    }
                    *(reinterpret_cast<unsigned char*>(sxa + (row_7 * 320 + (tid + 256))) + (0)) = (unsigned char)(q_sf_byte_2_1);
                }
                __syncthreads();
            }
        } else {
            alignas(8) float fv[16];
            alignas(8) float fv_hi[16];
            alignas(8) unsigned int ww_3[8];
            #pragma unroll
            for (int h_34 = 0; h_34 < 2; h_34++) {
                {
                    uint4 _uv4_276 = *reinterpret_cast<const uint4*>(final_norm + (tid * 8 + h_34 * 4) + 0);
                    ww_3[h_34 * 4 + 0] = _uv4_276.x;
                    ww_3[h_34 * 4 + 1] = _uv4_276.y;
                    ww_3[h_34 * 4 + 2] = _uv4_276.z;
                    ww_3[h_34 * 4 + 3] = _uv4_276.w;
                }
            }
            #pragma unroll
            for (int _pair = 0; _pair < 8; _pair++) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 h_lo, h_hi;\n\t"
                    ".reg .b32 f_lo, f_hi;\n\t"
                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                    "}\n"
                    : "=l"(*reinterpret_cast<unsigned long long*>(&fv[_pair * 2]))
                    : "r"(ww_3[_pair]));
            }
            if (tid < 64) {
                #pragma unroll
                for (int h_35 = 0; h_35 < 2; h_35++) {
                    {
                        uint4 _uv4_277 = *reinterpret_cast<const uint4*>(final_norm + ((tid + 256) * 8 + h_35 * 4) + 0);
                        ww_3[h_35 * 4 + 0] = _uv4_277.x;
                        ww_3[h_35 * 4 + 1] = _uv4_277.y;
                        ww_3[h_35 * 4 + 2] = _uv4_277.z;
                        ww_3[h_35 * 4 + 3] = _uv4_277.w;
                    }
                }
                #pragma unroll
                for (int _pair = 0; _pair < 8; _pair++) {
                    asm volatile(
                        "{\n\t"
                        ".reg .b16 h_lo, h_hi;\n\t"
                        ".reg .b32 f_lo, f_hi;\n\t"
                        "mov.b32 {h_lo, h_hi}, %1;\n\t"
                        "cvt.f32.f16 f_lo, h_lo;\n\t"
                        "cvt.f32.f16 f_hi, h_hi;\n\t"
                        "mov.b64 %0, {f_lo, f_hi};\n\t"
                        "}\n"
                        : "=l"(*reinterpret_cast<unsigned long long*>(&fv_hi[_pair * 2]))
                        : "r"(ww_3[_pair]));
                }
            }
            #pragma unroll 1
            for (int row_8 = bid; row_8 < 7; row_8 += G) {
                int at_6 = row_8 * 2560 + tid * 8;
                int at_f_4 = row_8 * 5120 + tid * 16;
                alignas(8) float xv_4[16];
                alignas(8) float xv_hi_4[16];
                #pragma unroll
                for (int h_36 = 0; h_36 < 4; h_36++) {
                    {
                        float4 _v4 = *reinterpret_cast<const float4*>(h + 5120 + (at_f_4 + h_36 * 4) + 0);
                        xv_4[h_36 * 4 + 0] = _v4.x;
                        xv_4[h_36 * 4 + 1] = _v4.y;
                        xv_4[h_36 * 4 + 2] = _v4.z;
                        xv_4[h_36 * 4 + 3] = _v4.w;
                    }
                }
                if (tid < 64) {
                    #pragma unroll
                    for (int h_37 = 0; h_37 < 4; h_37++) {
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(h + 5120 + (at_f_4 + 4096 + h_37 * 4) + 0);
                            xv_hi_4[h_37 * 4 + 0] = _v4.x;
                            xv_hi_4[h_37 * 4 + 1] = _v4.y;
                            xv_hi_4[h_37 * 4 + 2] = _v4.z;
                            xv_hi_4[h_37 * 4 + 3] = _v4.w;
                        }
                    }
                }
                float total_4 = 0.0f;
                #pragma unroll
                for (int i_56 = 0; i_56 < 16; i_56++) {
                    total_4 = __fmaf_rn(xv_4[i_56], xv_4[i_56], total_4);
                }
                if (tid < 64) {
                    #pragma unroll
                    for (int i_57 = 0; i_57 < 16; i_57++) {
                        total_4 = __fmaf_rn(xv_hi_4[i_57], xv_hi_4[i_57], total_4);
                    }
                }
                #pragma unroll
                for (int step_4 = 0; step_4 < 5; step_4++) {
                    float _shfl_xor_sync_280 = __shfl_xor_sync(0xFFFFFFFF, total_4, 16 >> step_4);
                    total_4 += _shfl_xor_sync_280;
                }
                if (lane == 0) {
                    norm_partials[warp] = total_4;
                }
                __syncthreads();
                float row_sum_4 = 0.0f;
                #pragma unroll
                for (int w_4 = 0; w_4 < 8; w_4++) {
                    row_sum_4 += norm_partials[w_4];
                }
                float _fdiv_281 = __fdiv_rn(row_sum_4, 5120.0f);
                float rms_4;
                asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(rms_4) : "f"(_fdiv_281 + 1e-06f));
                alignas(8) float nv_5[16];
                #pragma unroll
                for (int i_58 = 0; i_58 < 16; i_58++) {
                    float _fdiv_282 = __fdiv_rn(xv_4[i_58], rms_4);
                    nv_5[i_58] = _fdiv_282;
                }
                alignas(8) unsigned int nw_4[8];
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(nv_5[_lp*2 + 0], nv_5[_lp*2+1 + 0]));
                    nw_4[_lp] = *(uint32_t*)&_h2;
                }
                alignas(8) float n16_4[16];
                #pragma unroll
                for (int _pair = 0; _pair < 8; _pair++) {
                    asm volatile(
                        "{\n\t"
                        ".reg .b16 h_lo, h_hi;\n\t"
                        ".reg .b32 f_lo, f_hi;\n\t"
                        "mov.b32 {h_lo, h_hi}, %1;\n\t"
                        "cvt.f32.f16 f_lo, h_lo;\n\t"
                        "cvt.f32.f16 f_hi, h_hi;\n\t"
                        "mov.b64 %0, {f_lo, f_hi};\n\t"
                        "}\n"
                        : "=l"(*reinterpret_cast<unsigned long long*>(&n16_4[_pair * 2]))
                        : "r"(nw_4[_pair]));
                }
                alignas(8) float yv_4[16];
                #pragma unroll
                for (int i_59 = 0; i_59 < 16; i_59++) {
                    yv_4[i_59] = mul_f32_rn_noftz(n16_4[i_59], fv[i_59]);
                }
                alignas(8) unsigned int yw_4[8];
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(yv_4[_lp*2 + 0], yv_4[_lp*2+1 + 0]));
                    yw_4[_lp] = *(uint32_t*)&_h2;
                }
                #pragma unroll
                for (int h_38 = 0; h_38 < 2; h_38++) {
                    reinterpret_cast<int4*>(reinterpret_cast<unsigned int*>(hn) + (at_6 + h_38 * 4))[0] = reinterpret_cast<int4*>(yw_4 + (h_38 * 4))[0];
                }
                alignas(8) float qv_3[16];
                #pragma unroll
                for (int _pair = 0; _pair < 8; _pair++) {
                    asm volatile(
                        "{\n\t"
                        ".reg .b16 h_lo, h_hi;\n\t"
                        ".reg .b32 f_lo, f_hi;\n\t"
                        "mov.b32 {h_lo, h_hi}, %1;\n\t"
                        "cvt.f32.f16 f_lo, h_lo;\n\t"
                        "cvt.f32.f16 f_hi, h_hi;\n\t"
                        "mov.b64 %0, {f_lo, f_hi};\n\t"
                        "}\n"
                        : "=l"(*reinterpret_cast<unsigned long long*>(&qv_3[_pair * 2]))
                        : "r"(yw_4[_pair]));
                }
                float g_3 = (layer_gx + 50)[0];
                float q_amax_8 = 0.0f;
                #pragma unroll
                for (int i_60 = 0; i_60 < 16; i_60++) {
                    float _abs_283;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_283) : "f"(qv_3[i_60]));
                    q_amax_8 = max_noftz(q_amax_8, _abs_283);
                }
                float q_v_8 = __fdiv_rn(q_amax_8, mul_f32_rn_noftz(g_3, 6.0f));
                uint16_t q_sf_pair_8;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_8) : "f"(0.0f), "f"(q_v_8));
                unsigned int q_sf_byte_8 = (unsigned int)q_sf_pair_8 & 255;
                uint16_t _e4m3x2_decode_285 = (uint16_t)(q_sf_byte_8 & 0xFFu);
                uint32_t _f16x2_decode_285;
                float _fp8_e4m3_decode_284;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_285) : "h"(_e4m3x2_decode_285));
                uint16_t _f16_decode_285 = (uint16_t)_f16x2_decode_285;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_284) : "h"(_f16_decode_285));
                float q_scale_8;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_8) : "f"(_fp8_e4m3_decode_284), "f"(g_3));
                float _fdiv_286 = __fdiv_rn(1.0f, q_scale_8);
                float q_rcp_8 = ((q_sf_byte_8 != 0) ? _fdiv_286 : 0.0f);
                #pragma unroll
                for (int i_61 = 0; i_61 < 16; i_61++) {
                    qv_3[i_61] = mul_f32_rn_noftz(qv_3[i_61], q_rcp_8);
                }
                alignas(8) unsigned int q_codes_8[2];
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_8[0]) : "f"(qv_3[0]), "f"(qv_3[1]), "f"(qv_3[2]), "f"(qv_3[3]), "f"(qv_3[4]), "f"(qv_3[5]), "f"(qv_3[6]), "f"(qv_3[7]));
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_8[1]) : "f"(qv_3[8]), "f"(qv_3[9]), "f"(qv_3[10]), "f"(qv_3[11]), "f"(qv_3[12]), "f"(qv_3[13]), "f"(qv_3[14]), "f"(qv_3[15]));
                reinterpret_cast<int2*>(reinterpret_cast<unsigned int*>(xh) + (row_8 * 320 + tid) * 2)[0] = reinterpret_cast<int2*>(q_codes_8)[0];
                *(reinterpret_cast<unsigned char*>(sxh + (row_8 * 320 + tid)) + (0)) = (unsigned char)(q_sf_byte_8);
                if (tid < 64) {
                    alignas(8) float nv_5_1[16];
                    #pragma unroll
                    for (int i_62 = 0; i_62 < 16; i_62++) {
                        float _fdiv_287 = __fdiv_rn(xv_hi_4[i_62], rms_4);
                        nv_5_1[i_62] = _fdiv_287;
                    }
                    alignas(8) unsigned int nw_4_1[8];
                    #pragma unroll
                    for (int _lp = 0; _lp < 8; _lp++) {
                        __half2 _h2 = __float22half2_rn(make_float2(nv_5_1[_lp*2 + 0], nv_5_1[_lp*2+1 + 0]));
                        nw_4_1[_lp] = *(uint32_t*)&_h2;
                    }
                    alignas(8) float n16_4_1[16];
                    #pragma unroll
                    for (int _pair = 0; _pair < 8; _pair++) {
                        asm volatile(
                            "{\n\t"
                            ".reg .b16 h_lo, h_hi;\n\t"
                            ".reg .b32 f_lo, f_hi;\n\t"
                            "mov.b32 {h_lo, h_hi}, %1;\n\t"
                            "cvt.f32.f16 f_lo, h_lo;\n\t"
                            "cvt.f32.f16 f_hi, h_hi;\n\t"
                            "mov.b64 %0, {f_lo, f_hi};\n\t"
                            "}\n"
                            : "=l"(*reinterpret_cast<unsigned long long*>(&n16_4_1[_pair * 2]))
                            : "r"(nw_4_1[_pair]));
                    }
                    alignas(8) float yv_4_1[16];
                    #pragma unroll
                    for (int i_63 = 0; i_63 < 16; i_63++) {
                        yv_4_1[i_63] = mul_f32_rn_noftz(n16_4_1[i_63], fv_hi[i_63]);
                    }
                    alignas(8) unsigned int yw_4_1[8];
                    #pragma unroll
                    for (int _lp = 0; _lp < 8; _lp++) {
                        __half2 _h2 = __float22half2_rn(make_float2(yv_4_1[_lp*2 + 0], yv_4_1[_lp*2+1 + 0]));
                        yw_4_1[_lp] = *(uint32_t*)&_h2;
                    }
                    #pragma unroll
                    for (int h_39 = 0; h_39 < 2; h_39++) {
                        reinterpret_cast<int4*>(reinterpret_cast<unsigned int*>(hn) + (at_6 + 2048 + h_39 * 4))[0] = reinterpret_cast<int4*>(yw_4_1 + (h_39 * 4))[0];
                    }
                    alignas(8) float qv_3_1[16];
                    #pragma unroll
                    for (int _pair = 0; _pair < 8; _pair++) {
                        asm volatile(
                            "{\n\t"
                            ".reg .b16 h_lo, h_hi;\n\t"
                            ".reg .b32 f_lo, f_hi;\n\t"
                            "mov.b32 {h_lo, h_hi}, %1;\n\t"
                            "cvt.f32.f16 f_lo, h_lo;\n\t"
                            "cvt.f32.f16 f_hi, h_hi;\n\t"
                            "mov.b64 %0, {f_lo, f_hi};\n\t"
                            "}\n"
                            : "=l"(*reinterpret_cast<unsigned long long*>(&qv_3_1[_pair * 2]))
                            : "r"(yw_4_1[_pair]));
                    }
                    float g_3_1 = (layer_gx + 50)[0];
                    float q_amax_3_1 = 0.0f;
                    #pragma unroll
                    for (int i_64 = 0; i_64 < 16; i_64++) {
                        float _abs_288;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_288) : "f"(qv_3_1[i_64]));
                        q_amax_3_1 = max_noftz(q_amax_3_1, _abs_288);
                    }
                    float q_v_3_1 = __fdiv_rn(q_amax_3_1, mul_f32_rn_noftz(g_3_1, 6.0f));
                    uint16_t q_sf_pair_3_1;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_3_1) : "f"(0.0f), "f"(q_v_3_1));
                    unsigned int q_sf_byte_3_1 = (unsigned int)q_sf_pair_3_1 & 255;
                    uint16_t _e4m3x2_decode_290 = (uint16_t)(q_sf_byte_3_1 & 0xFFu);
                    uint32_t _f16x2_decode_290;
                    float _fp8_e4m3_decode_289;
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_290) : "h"(_e4m3x2_decode_290));
                    uint16_t _f16_decode_290 = (uint16_t)_f16x2_decode_290;
                    asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_289) : "h"(_f16_decode_290));
                    float q_scale_3_1;
                    asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_3_1) : "f"(_fp8_e4m3_decode_289), "f"(g_3_1));
                    float _fdiv_291 = __fdiv_rn(1.0f, q_scale_3_1);
                    float q_rcp_3_1 = ((q_sf_byte_3_1 != 0) ? _fdiv_291 : 0.0f);
                    #pragma unroll
                    for (int i_65 = 0; i_65 < 16; i_65++) {
                        qv_3_1[i_65] = mul_f32_rn_noftz(qv_3_1[i_65], q_rcp_3_1);
                    }
                    alignas(8) unsigned int q_codes_3_1[2];
                    asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_3_1[0]) : "f"(qv_3_1[0]), "f"(qv_3_1[1]), "f"(qv_3_1[2]), "f"(qv_3_1[3]), "f"(qv_3_1[4]), "f"(qv_3_1[5]), "f"(qv_3_1[6]), "f"(qv_3_1[7]));
                    asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_3_1[1]) : "f"(qv_3_1[8]), "f"(qv_3_1[9]), "f"(qv_3_1[10]), "f"(qv_3_1[11]), "f"(qv_3_1[12]), "f"(qv_3_1[13]), "f"(qv_3_1[14]), "f"(qv_3_1[15]));
                    reinterpret_cast<int2*>(reinterpret_cast<unsigned int*>(xh) + (row_8 * 320 + (tid + 256)) * 2)[0] = reinterpret_cast<int2*>(q_codes_3_1)[0];
                    *(reinterpret_cast<unsigned char*>(sxh + (row_8 * 320 + (tid + 256))) + (0)) = (unsigned char)(q_sf_byte_3_1);
                }
                __syncthreads();
            }
        }
        asm volatile("fence.proxy.async.global;" ::: "memory");
        __syncthreads();
        if (warp == 4) {
            if (elect_sync()) {
                asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(bar) + (80 + l))), "r"(static_cast<unsigned int>(1)) : "memory");
                unsigned int _arrived_18_first;
                asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_18_first) : "l"(bar + (80 + l)) : "memory");
                unsigned int _arrived_18 = _arrived_18_first;
                while (static_cast<unsigned int>(_arrived_18 - static_cast<unsigned int>((unsigned int)num_bids)) >= static_cast<unsigned int>(2147483648u)) {
                    asm volatile("nanosleep.u32 %0;" :: "r"(16));
                    unsigned int _arrived_18_next;
                    asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(_arrived_18_next) : "l"(bar + (80 + l)) : "memory");
                    _arrived_18 = _arrived_18_next;
                }
                asm volatile("fence.acquire.gpu;" ::: "memory");
                asm volatile("fence.proxy.async.global;" ::: "memory");
            }
        }
        __syncthreads();
    }
    if (warp == 4) {
        #pragma unroll 1
        for (int item_40 = G - 1 - bid; item_40 < 20; item_40 += G) {
            int load_tile_12 = item_40 / 10;
            int k_first_12 = item_40 % 10 * 8;
            if (elect_sync()) {
                #pragma unroll 1
                for (int kt_24 = 0; kt_24 < 8; kt_24++) {
                    mbarrier_wait_hint(f_empty_addr + (f_load) * 8, _phase_f_empty, 10000000);
                    mbarrier_arrive_expect_tx(f_full_addr + (f_load) * 8, 18432);
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3}], [%4], %5;"
                        :: "r"(FW_addr + f_load * 16384), "l"((&sel_W)), "r"((k_first_12 + kt_24) * 64), "r"(load_tile_12 * 128),
                           "r"(f_full_addr + (f_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3}], [%4], %5;"
                        :: "r"(FX_addr + f_load * 2048), "l"((&HN16)), "r"((k_first_12 + kt_24) * 64), "r"(0),
                           "r"(f_full_addr + (f_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    f_load += 1;
                    if (f_load == 5) { f_load = 0; _phase_f_empty ^= 1; }
                }
            }
        }
    }
    if (warp < 4) {
        alignas(8) float fp_accum_1[16];
        alignas(8) unsigned int fp_a_frag_1[8];
        alignas(8) unsigned int fp_b_frag_1[4];
        alignas(8) float fp_part_1[4];
        #pragma unroll 1
        for (int item_41 = G - 1 - bid; item_41 < 20; item_41 += G) {
            int tile_12 = item_41 / 10;
            int live_1 = 256 - (tile_12 * 128 + warp * 32);
            #pragma unroll
            for (int r_1 = 0; r_1 < 16; r_1++) {
                fp_accum_1[r_1] = 0.0f;
            }
            #pragma unroll 1
            for (int kt_25 = 0; kt_25 < 8; kt_25++) {
                mbarrier_wait_hint(f_full_addr + (f_mma) * 8, _phase_f_full, 10000000);
                #pragma unroll
                for (int ks_1 = 0; ks_1 < 4; ks_1++) {
                    if (live_1 > 0) {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(fp_a_frag_1[0]), "=r"(fp_a_frag_1[1]), "=r"(fp_a_frag_1[2]), "=r"(fp_a_frag_1[3])
                            : "r"(FW_addr + f_mma * 16384 + (unsigned int)((warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_1 * 32 + (lane >> 4) * 16 ^ (warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                    }
                    if (live_1 > 16) {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(fp_a_frag_1[4]), "=r"(fp_a_frag_1[5]), "=r"(fp_a_frag_1[6]), "=r"(fp_a_frag_1[7])
                            : "r"(FW_addr + f_mma * 16384 + (unsigned int)((warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_1 * 32 + (lane >> 4) * 16 ^ (warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                    }
                    {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(fp_b_frag_1[0]), "=r"(fp_b_frag_1[1]), "=r"(fp_b_frag_1[2]), "=r"(fp_b_frag_1[3])
                            : "r"(FX_addr + f_mma * 2048 + (unsigned int)(((lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_1 * 32 + (lane >> 3 & 1) * 16 ^ ((lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        if (live_1 > 0) {
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(fp_accum_1[0]), "+f"(fp_accum_1[1]), "+f"(fp_accum_1[2]), "+f"(fp_accum_1[3])
                                : "r"(fp_a_frag_1[0]), "r"(fp_a_frag_1[1]), "r"(fp_a_frag_1[2]), "r"(fp_a_frag_1[3]), "r"(fp_b_frag_1[0]), "r"(fp_b_frag_1[1]));
                        }
                        if (live_1 > 16) {
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(fp_accum_1[8]), "+f"(fp_accum_1[(8) + 1]), "+f"(fp_accum_1[(8) + 2]), "+f"(fp_accum_1[(8) + 3])
                                : "r"(fp_a_frag_1[4]), "r"(fp_a_frag_1[(4) + 1]), "r"(fp_a_frag_1[(4) + 2]), "r"(fp_a_frag_1[(4) + 3]), "r"(fp_b_frag_1[0]), "r"(fp_b_frag_1[1]));
                        }
                        if (live_1 > 0) {
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(fp_accum_1[4]), "+f"(fp_accum_1[(4) + 1]), "+f"(fp_accum_1[(4) + 2]), "+f"(fp_accum_1[(4) + 3])
                                : "r"(fp_a_frag_1[0]), "r"(fp_a_frag_1[1]), "r"(fp_a_frag_1[2]), "r"(fp_a_frag_1[3]), "r"(fp_b_frag_1[2]), "r"(fp_b_frag_1[(2) + 1]));
                        }
                        if (live_1 > 16) {
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(fp_accum_1[12]), "+f"(fp_accum_1[(12) + 1]), "+f"(fp_accum_1[(12) + 2]), "+f"(fp_accum_1[(12) + 3])
                                : "r"(fp_a_frag_1[4]), "r"(fp_a_frag_1[(4) + 1]), "r"(fp_a_frag_1[(4) + 2]), "r"(fp_a_frag_1[(4) + 3]), "r"(fp_b_frag_1[2]), "r"(fp_b_frag_1[(2) + 1]));
                        }
                    }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (elect_sync()) {
                    mbarrier_arrive(f_empty_addr + (f_mma) * 8);
                }
                f_mma += 1;
                if (f_mma == 5) { f_mma = 0; _phase_f_full ^= 1; }
            }
            int finished_13 = 1;
            if (live_1 > 0) {
                {
                    {
                        float4 _v4 = make_float4(fp_accum_1[0 + 0], fp_accum_1[0 + 1], fp_accum_1[0 + 2], fp_accum_1[0 + 3]);
                        *reinterpret_cast<float4*>(partials + (item_41 * 4 + warp) * 4 * 128 + lane * 4) = _v4;
                    }
                }
            }
            if (live_1 > 0) {
            }
            if (live_1 > 16) {
                {
                    {
                        float4 _v4 = make_float4(fp_accum_1[8 + 0], fp_accum_1[8 + 1], fp_accum_1[8 + 2], fp_accum_1[8 + 3]);
                        *reinterpret_cast<float4*>(partials + ((item_41 * 4 + warp) * 4 + 2) * 128 + lane * 4) = _v4;
                    }
                }
            }
            if (live_1 > 16) {
            }
            __threadfence();
            asm volatile("barrier.sync 1, 128;" ::: "memory");
            if (tid == 0) {
                uint32_t arrival_8;
                asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
                    : "=r"(arrival_8) : "l"(&counters[300 + tile_12]), "r"(static_cast<uint32_t>(9)) : "memory");
                f_last[0] = ((arrival_8 == 9) ? 1 : 0);
            }
            asm volatile("barrier.sync 1, 128;" ::: "memory");
            finished_13 = f_last[0];
            if (finished_13 != 0) {
                __threadfence();
                if (live_1 > 0) {
                    {
                        {
                            unsigned _v4_292_0;
                            unsigned _v4_292_1;
                            unsigned _v4_292_2;
                            unsigned _v4_292_3;
                            asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                : "=r"(_v4_292_0), "=r"(_v4_292_1), "=r"(_v4_292_2), "=r"(_v4_292_3) : "l"((const void*)(partials + ((tile_12 * 10 * 4 + warp) * 4 * 128 + lane * 4))) : "memory");
                            fp_part_1[0 + 0] = __uint_as_float(_v4_292_0);
                            fp_part_1[0 + 1] = __uint_as_float(_v4_292_1);
                            fp_part_1[0 + 2] = __uint_as_float(_v4_292_2);
                            fp_part_1[0 + 3] = __uint_as_float(_v4_292_3);
                        }
                        #pragma unroll
                        for (int j_8_1 = 0; j_8_1 < 4; j_8_1++) {
                            fp_accum_1[j_8_1] = fp_part_1[j_8_1];
                        }
                        #pragma unroll
                        for (int s_4_1 = 1; s_4_1 < 10; s_4_1++) {
                            {
                                unsigned _v4_293_0;
                                unsigned _v4_293_1;
                                unsigned _v4_293_2;
                                unsigned _v4_293_3;
                                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                    : "=r"(_v4_293_0), "=r"(_v4_293_1), "=r"(_v4_293_2), "=r"(_v4_293_3) : "l"((const void*)(partials + (((tile_12 * 10 + s_4_1) * 4 + warp) * 4 * 128 + lane * 4))) : "memory");
                                fp_part_1[0 + 0] = __uint_as_float(_v4_293_0);
                                fp_part_1[0 + 1] = __uint_as_float(_v4_293_1);
                                fp_part_1[0 + 2] = __uint_as_float(_v4_293_2);
                                fp_part_1[0 + 3] = __uint_as_float(_v4_293_3);
                            }
                            #pragma unroll
                            for (int j_9_1 = 0; j_9_1 < 4; j_9_1++) {
                                fp_accum_1[j_9_1] = fp_accum_1[j_9_1] + fp_part_1[j_9_1];
                            }
                        }
                    }
                }
                if (live_1 > 0) {
                }
                if (live_1 > 16) {
                    {
                        {
                            unsigned _v4_294_0;
                            unsigned _v4_294_1;
                            unsigned _v4_294_2;
                            unsigned _v4_294_3;
                            asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                : "=r"(_v4_294_0), "=r"(_v4_294_1), "=r"(_v4_294_2), "=r"(_v4_294_3) : "l"((const void*)(partials + (((tile_12 * 10 * 4 + warp) * 4 + 2) * 128 + lane * 4))) : "memory");
                            fp_part_1[0 + 0] = __uint_as_float(_v4_294_0);
                            fp_part_1[0 + 1] = __uint_as_float(_v4_294_1);
                            fp_part_1[0 + 2] = __uint_as_float(_v4_294_2);
                            fp_part_1[0 + 3] = __uint_as_float(_v4_294_3);
                        }
                        #pragma unroll
                        for (int j_12_1 = 0; j_12_1 < 4; j_12_1++) {
                            fp_accum_1[8 + j_12_1] = fp_part_1[j_12_1];
                        }
                        #pragma unroll
                        for (int s_6_1 = 1; s_6_1 < 10; s_6_1++) {
                            {
                                unsigned _v4_295_0;
                                unsigned _v4_295_1;
                                unsigned _v4_295_2;
                                unsigned _v4_295_3;
                                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                    : "=r"(_v4_295_0), "=r"(_v4_295_1), "=r"(_v4_295_2), "=r"(_v4_295_3) : "l"((const void*)(partials + ((((tile_12 * 10 + s_6_1) * 4 + warp) * 4 + 2) * 128 + lane * 4))) : "memory");
                                fp_part_1[0 + 0] = __uint_as_float(_v4_295_0);
                                fp_part_1[0 + 1] = __uint_as_float(_v4_295_1);
                                fp_part_1[0 + 2] = __uint_as_float(_v4_295_2);
                                fp_part_1[0 + 3] = __uint_as_float(_v4_295_3);
                            }
                            #pragma unroll
                            for (int j_13_1 = 0; j_13_1 < 4; j_13_1++) {
                                fp_accum_1[8 + j_13_1] = fp_accum_1[8 + j_13_1] + fp_part_1[j_13_1];
                            }
                        }
                    }
                }
                if (live_1 > 16) {
                }
            }
            if (finished_13 != 0) {
                if (live_1 > 0) {
                    #pragma unroll
                    for (int n8_2 = 0; n8_2 < 2; n8_2++) {
                        if (7 > n8_2 * 8) {
                            if (7 > n8_2 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(z16) + ((n8_2 * 8 + (lane & 3) * 2) * 256 + (tile_12 * 128 + warp * 32 + (lane >> 2)))) = (__half)fp_accum_1[n8_2 * 4];
                            }
                            if (7 > n8_2 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(z16) + ((n8_2 * 8 + (lane & 3) * 2 + 1) * 256 + (tile_12 * 128 + warp * 32 + (lane >> 2)))) = (__half)fp_accum_1[n8_2 * 4 + 1];
                            }
                            if (7 > n8_2 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(z16) + ((n8_2 * 8 + (lane & 3) * 2) * 256 + (tile_12 * 128 + warp * 32 + (lane >> 2) + 8))) = (__half)fp_accum_1[n8_2 * 4 + 2];
                            }
                            if (7 > n8_2 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(z16) + ((n8_2 * 8 + (lane & 3) * 2 + 1) * 256 + (tile_12 * 128 + warp * 32 + (lane >> 2) + 8))) = (__half)fp_accum_1[n8_2 * 4 + 3];
                            }
                        }
                    }
                }
                if (live_1 > 16) {
                    #pragma unroll
                    for (int n8_3 = 0; n8_3 < 2; n8_3++) {
                        if (7 > n8_3 * 8) {
                            if (7 > n8_3 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(z16) + ((n8_3 * 8 + (lane & 3) * 2) * 256 + (tile_12 * 128 + warp * 32 + 16 + (lane >> 2)))) = (__half)fp_accum_1[(2 + n8_3) * 4];
                            }
                            if (7 > n8_3 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(z16) + ((n8_3 * 8 + (lane & 3) * 2 + 1) * 256 + (tile_12 * 128 + warp * 32 + 16 + (lane >> 2)))) = (__half)fp_accum_1[(2 + n8_3) * 4 + 1];
                            }
                            if (7 > n8_3 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(z16) + ((n8_3 * 8 + (lane & 3) * 2) * 256 + (tile_12 * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = (__half)fp_accum_1[(2 + n8_3) * 4 + 2];
                            }
                            if (7 > n8_3 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(z16) + ((n8_3 * 8 + (lane & 3) * 2 + 1) * 256 + (tile_12 * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = (__half)fp_accum_1[(2 + n8_3) * 4 + 3];
                            }
                        }
                    }
                }
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    if (warp == 4) {
        #pragma unroll 1
        for (int item_42 = bid; item_42 < 1940; item_42 += G) {
            int load_tile_13 = item_42;
            int k_first_13 = 0;
            #pragma unroll 1
            for (int kt_26 = 0; kt_26 < 20; kt_26++) {
                mbarrier_wait(w_empty_addr + (w_load) * 8, _phase_w_empty);
                if (elect_sync()) {
                    mbarrier_arrive_expect_tx(w_full_addr + (w_load) * 8, 27648);
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3}], [%4], %5;"
                        :: "r"(W_addr + w_load * 16384), "l"((&lm_W)), "r"((k_first_13 + kt_26) * 128), "r"(load_tile_13 * 128),
                           "r"(w_full_addr + (w_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3}], [%4], %5;"
                        :: "r"(SW_addr + w_load * 2048), "l"((&lm_SW)), "r"((k_first_13 + kt_26) * 16), "r"(load_tile_13 * 128),
                           "r"(w_full_addr + (w_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3}], [%4], %5;"
                        :: "r"(X_addr + w_load * 8192), "l"((&XH)), "r"((k_first_13 + kt_26) * 128), "r"(0),
                           "r"(w_full_addr + (w_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3}], [%4], %5;"
                        :: "r"(SX_addr + w_load * 1024), "l"((&SXH)), "r"((k_first_13 + kt_26) * 16), "r"(0),
                           "r"(w_full_addr + (w_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                }
                w_load += 1;
                if (w_load == 6) { w_load = 0; _phase_w_empty ^= 1; }
            }
        }
        #pragma unroll
        for (int _tail = 0; _tail < 6; _tail++) {
            mbarrier_wait(w_empty_addr + (w_load) * 8, _phase_w_empty);
            w_load += 1;
            if (w_load == 6) { w_load = 0; _phase_w_empty ^= 1; }
        }
    }
    if (warp == 5) {
        alignas(8) unsigned int tk_sf_rows[24];
        #pragma unroll 1
        for (int item_43 = bid; item_43 < 1940; item_43 += G) {
            int acc_base_22 = (int)acc_mma * 64;
            mbarrier_wait(acc_empty_addr + (acc_mma) * 8, _phase_acc_empty);
            #pragma unroll 1
            for (int kt_27 = 0; kt_27 < 20; kt_27++) {
                mbarrier_wait(w_full_addr + (w_mma) * 8, _phase_w_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&tk_sf_rows[0])), "=r"(*reinterpret_cast<uint32_t*>(&tk_sf_rows[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&tk_sf_rows[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&tk_sf_rows[(0) + 3]))
                    : "r"(SW_addr + w_mma * 2048 + (unsigned int)(lane * 16)));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&tk_sf_rows[4])), "=r"(*reinterpret_cast<uint32_t*>(&tk_sf_rows[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&tk_sf_rows[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&tk_sf_rows[(4) + 3]))
                    : "r"(SW_addr + w_mma * 2048 + (unsigned int)((32 + lane) * 16)));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&tk_sf_rows[8])), "=r"(*reinterpret_cast<uint32_t*>(&tk_sf_rows[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&tk_sf_rows[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&tk_sf_rows[(8) + 3]))
                    : "r"(SW_addr + w_mma * 2048 + (unsigned int)((64 + lane) * 16)));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&tk_sf_rows[12])), "=r"(*reinterpret_cast<uint32_t*>(&tk_sf_rows[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&tk_sf_rows[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&tk_sf_rows[(12) + 3]))
                    : "r"(SW_addr + w_mma * 2048 + (unsigned int)((96 + lane) * 16)));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&tk_sf_rows[16])), "=r"(*reinterpret_cast<uint32_t*>(&tk_sf_rows[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&tk_sf_rows[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&tk_sf_rows[(16) + 3]))
                    : "r"(SX_addr + w_mma * 1024 + (unsigned int)(lane * 16)));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&tk_sf_rows[20])), "=r"(*reinterpret_cast<uint32_t*>(&tk_sf_rows[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&tk_sf_rows[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&tk_sf_rows[(20) + 3]))
                    : "r"(SX_addr + w_mma * 1024 + (unsigned int)((32 + lane) * 16)));
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(lane * 16)), "r"(tk_sf_rows[0]), "r"(tk_sf_rows[4]), "r"(tk_sf_rows[8]), "r"(tk_sf_rows[12]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(lane * 16)), "r"(tk_sf_rows[16]), "r"(tk_sf_rows[20]), "r"(0), "r"(0) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(512 + lane * 16)), "r"(tk_sf_rows[1]), "r"(tk_sf_rows[5]), "r"(tk_sf_rows[9]), "r"(tk_sf_rows[13]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(512 + lane * 16)), "r"(tk_sf_rows[17]), "r"(tk_sf_rows[21]), "r"(0), "r"(0) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(1024 + lane * 16)), "r"(tk_sf_rows[2]), "r"(tk_sf_rows[6]), "r"(tk_sf_rows[10]), "r"(tk_sf_rows[14]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(1024 + lane * 16)), "r"(tk_sf_rows[18]), "r"(tk_sf_rows[22]), "r"(0), "r"(0) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + w_mma * 2048 + (unsigned int)(1536 + lane * 16)), "r"(tk_sf_rows[3]), "r"(tk_sf_rows[7]), "r"(tk_sf_rows[11]), "r"(tk_sf_rows[15]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + w_mma * 2048 + (unsigned int)(1536 + lane * 16)), "r"(tk_sf_rows[19]), "r"(tk_sf_rows[23]), "r"(0), "r"(0) : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                int sf_col_11 = (int)w_mma * 16;
                int init_flag_11 = ((kt_27 == 0) ? 1 : 0);
                if (elect_sync()) {
                    mbarrier_arrive(w_empty_addr + (w_mma) * 8);
                    tcgen05_cp_32x128b_warpx4(tmem_sfa + w_mma * 16, make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128)));
                    tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 4), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 32)));
                    tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 8), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 64)));
                    tcgen05_cp_32x128b_warpx4((tmem_sfa + w_mma * 16 + 12), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (w_mma) * 128 + 96)));
                    tcgen05_cp_32x128b_warpx4(tmem_sfb + w_mma * 16, make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128)));
                    tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 4), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 32)));
                    tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 8), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 64)));
                    tcgen05_cp_32x128b_warpx4((tmem_sfb + w_mma * 16 + 12), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (w_mma) * 128 + 96)));
                    int _smem_desc_lo_296 = (((W_addr) >> 4) & 0x3FFF) + (w_mma) * 1024;
                    int _smem_desc_lo_297 = (((X_addr) >> 4) & 0x3FFF) + (w_mma) * 512;
                    {
                        uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_296) | ((uint64_t)0x40004040 << 32);
                        uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_297) | ((uint64_t)0x40004040 << 32);

                        tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_22)), a_desc + 0, b_desc + 0,
                            0x8100480U, tmem_sfa + sf_col_11 + 0, tmem_sfb + sf_col_11 + 0, ((init_flag_11) ? 0 : 1));
                    }
                    int _smem_desc_lo_298 = (((W_addr + 32) >> 4) & 0x3FFF) + (w_mma) * 1024;
                    int _smem_desc_lo_299 = (((X_addr + 32) >> 4) & 0x3FFF) + (w_mma) * 512;
                    {
                        uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_298) | ((uint64_t)0x40004040 << 32);
                        uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_299) | ((uint64_t)0x40004040 << 32);

                        tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_22)), a_desc + 0, b_desc + 0,
                            0x8100480U, tmem_sfa + (sf_col_11 + 4) + 0, tmem_sfb + (sf_col_11 + 4) + 0, 1);
                    }
                    int _smem_desc_lo_300 = (((W_addr + 64) >> 4) & 0x3FFF) + (w_mma) * 1024;
                    int _smem_desc_lo_301 = (((X_addr + 64) >> 4) & 0x3FFF) + (w_mma) * 512;
                    {
                        uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_300) | ((uint64_t)0x40004040 << 32);
                        uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_301) | ((uint64_t)0x40004040 << 32);

                        tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_22)), a_desc + 0, b_desc + 0,
                            0x8100480U, tmem_sfa + (sf_col_11 + 8) + 0, tmem_sfb + (sf_col_11 + 8) + 0, 1);
                    }
                    int _smem_desc_lo_302 = (((W_addr + 96) >> 4) & 0x3FFF) + (w_mma) * 1024;
                    int _smem_desc_lo_303 = (((X_addr + 96) >> 4) & 0x3FFF) + (w_mma) * 512;
                    {
                        uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_302) | ((uint64_t)0x40004040 << 32);
                        uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_303) | ((uint64_t)0x40004040 << 32);

                        tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base_22)), a_desc + 0, b_desc + 0,
                            0x8100480U, tmem_sfa + (sf_col_11 + 12) + 0, tmem_sfb + (sf_col_11 + 12) + 0, 1);
                    }
                    tcgen05_commit(w_empty_addr + (w_mma) * 8);
                }
                w_mma += 1;
                if (w_mma == 6) { w_mma = 0; _phase_w_full ^= 1; }
            }
            elect_commit(acc_full_addr + (acc_mma) * 8);
            acc_mma += 1;
            if (acc_mma == 2) { acc_mma = 0; _phase_acc_empty ^= 1; }
        }
    }
    if (warp < 4) {
        alignas(8) float tk_chunk[8];
        unsigned long long tk_keys[16];
        unsigned long long tk_pair[2];
        unsigned long long shift32 = 32;
        unsigned long long mask64 = 4294967295ll;
        float s_head = layer_gx[50] * layer_gw[50];
        #pragma unroll
        for (int s_13 = 0; s_13 < 16; s_13++) {
            tk_keys[s_13] = 0ull;
        }
        #pragma unroll 1
        for (int tile_13 = bid; tile_13 < 1940; tile_13 += G) {
            int acc_base_23 = (int)acc_epi * 64;
            int lane_addr_11 = taddr + (unsigned int)(warp * 32 << 16) + (unsigned int)acc_base_23;
            mbarrier_wait(acc_full_addr + (acc_epi) * 8, _phase_acc_full);
            asm volatile("tcgen05.fence::after_thread_sync;");
            tmem_ld_x8(&tk_chunk[0], lane_addr_11);
            asm volatile("tcgen05.wait::ld.sync.aligned;");
            asm volatile("tcgen05.fence::before_thread_sync;");
            mbarrier_arrive(acc_empty_addr + (acc_epi) * 8);
            acc_epi += 1;
            if (acc_epi == 2) { acc_epi = 0; _phase_acc_full ^= 1; }
            asm volatile("barrier.sync 1, 128;" ::: "memory");
            #pragma unroll
            for (int j_19 = 0; j_19 < 8; j_19++) {
                uint32_t _amf_u_304 = __float_as_uint(tk_chunk[j_19] * s_head);
                uint32_t _amf_mask_304 = -int32_t(_amf_u_304 >> 31) | 0x80000000u;
                unsigned int code = _amf_u_304 ^ _amf_mask_304;
                if (code == 2147483647) {
                    code = 2147483648u;
                }
                tk_stg[j_19 * 128 + tid] = (unsigned long long)code << shift32 | mask64 - (unsigned long long)(tile_13 * 128 + tid);
            }
            asm volatile("barrier.sync 1, 128;" ::: "memory");
            #pragma unroll
            for (int i_66 = 0; i_66 < 8; i_66++) {
                unsigned long long cand = tk_stg[(tid >> 4) * 128 + (tid & 15) + i_66 * 16];
                if (cand > tk_keys[15]) {
                    #pragma unroll
                    for (int i_0 = 0; i_0 < 16; i_0++) {
                        unsigned long long held = tk_keys[i_0];
                        tk_keys[i_0] = ((cand > held) ? cand : held);
                        cand = ((cand > held) ? held : cand);
                    }
                }
            }
        }
        #pragma unroll 1
        for (int r_2 = 0; r_2 < 16; r_2++) {
            unsigned long long row_win = 0ull;
            unsigned long long head_1 = tk_keys[0];
            row_win = head_1;
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                unsigned int peer_hi = __shfl_xor_sync(0xFFFFFFFF, (unsigned int)(row_win >> shift32), 1 << b);
                unsigned int peer_lo = __shfl_xor_sync(0xFFFFFFFF, (unsigned int)(row_win & mask64), 1 << b);
                unsigned long long peer = (unsigned long long)peer_hi << shift32 | (unsigned long long)peer_lo;
                row_win = ((peer > row_win) ? peer : row_win);
            }
            if (head_1 == row_win) {
                #pragma unroll
                for (int i_67 = 0; i_67 < 15; i_67++) {
                    tk_keys[i_67] = tk_keys[i_67 + 1];
                }
                tk_keys[15] = 0ull;
            }
            if ((tid & 15) == 0) {
                *(reinterpret_cast<unsigned long long*>(tk_partials) + ((bid * 8 + (tid >> 4)) * 16 + r_2)) = row_win;
            }
        }
        __threadfence();
        asm volatile("barrier.sync 1, 128;" ::: "memory");
        if (tid == 0) {
            int is_last = 0;
            uint32_t arrival_9;
            asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
                : "=r"(arrival_9) : "l"(tk_ticket), "r"(static_cast<uint32_t>((unsigned int)(num_bids - 1))) : "memory");
            if (arrival_9 == (unsigned int)(num_bids - 1)) {
                is_last = 1;
            }
            w_last[0] = is_last;
        }
        asm volatile("barrier.sync 1, 128;" ::: "memory");
        if (w_last[0] != 0) {
            __threadfence();
            #pragma unroll
            for (int rr = 0; rr < 2; rr++) {
                int row_9 = warp + rr * 4;
                #pragma unroll
                for (int z = 0; z < 16; z++) {
                    tk_keys[z] = 0ull;
                }
                #pragma unroll 1
                for (int c_12 = lane; c_12 < num_bids; c_12 += 32) {
                    #pragma unroll
                    for (int q_4 = 0; q_4 < 8; q_4++) {
                        {
                            unsigned long long _u64x2_305_0;
                            unsigned long long _u64x2_305_1;
                            asm volatile("ld.global.cg.v2.u64 {%0, %1}, [%2];"
                                : "=l"(_u64x2_305_0), "=l"(_u64x2_305_1) : "l"((const void*)(tk_partials + ((c_12 * 8 + row_9) * 16 + q_4 * 2))) : "memory");
                            tk_pair[0 + 0] = _u64x2_305_0;
                            tk_pair[0 + 1] = _u64x2_305_1;
                        }
                        #pragma unroll
                        for (int h_40 = 0; h_40 < 2; h_40++) {
                            unsigned long long cand_1 = tk_pair[h_40];
                            if (cand_1 > tk_keys[15]) {
                                #pragma unroll
                                for (int i_68 = 0; i_68 < 16; i_68++) {
                                    unsigned long long held_1 = tk_keys[i_68];
                                    tk_keys[i_68] = ((cand_1 > held_1) ? cand_1 : held_1);
                                    cand_1 = ((cand_1 > held_1) ? held_1 : cand_1);
                                }
                            }
                        }
                    }
                }
                #pragma unroll 1
                for (int rd = 0; rd < 16; rd++) {
                    unsigned long long grid_win = 0ull;
                    unsigned long long head_2 = tk_keys[0];
                    grid_win = head_2;
                    #pragma unroll
                    for (int b_1 = 0; b_1 < 5; b_1++) {
                        unsigned int peer_hi_1 = __shfl_xor_sync(0xFFFFFFFF, (unsigned int)(grid_win >> shift32), 1 << b_1);
                        unsigned int peer_lo_1 = __shfl_xor_sync(0xFFFFFFFF, (unsigned int)(grid_win & mask64), 1 << b_1);
                        unsigned long long peer_1 = (unsigned long long)peer_hi_1 << shift32 | (unsigned long long)peer_lo_1;
                        grid_win = ((peer_1 > grid_win) ? peer_1 : grid_win);
                    }
                    if (head_2 == grid_win) {
                        #pragma unroll
                        for (int i_69 = 0; i_69 < 15; i_69++) {
                            tk_keys[i_69] = tk_keys[i_69 + 1];
                        }
                        tk_keys[15] = 0ull;
                    }
                    if (lane == 0) {
                        if (row_9 < 7) {
                            uint32_t _amf_u_306 = (unsigned int)(grid_win >> shift32);
                            uint32_t _amf_mask_306 = ((_amf_u_306 >> 31) - 1u) | 0x80000000u;
                            float value = __uint_as_float(_amf_u_306 ^ _amf_mask_306);
                            if (logit_mult != 1.0f) {
                                value = value * logit_mult;
                            }
                            if (logit_softcap > 0.0f) {
                                float _fdiv_308 = __fdiv_rn(value, logit_softcap);
                                float _tanh_307 = tanhf(_fdiv_308);
                                value = _tanh_307 * logit_softcap;
                            }
                            *(reinterpret_cast<int*>(support_ids) + (row_9 * 16 + rd)) = (int)(mask64 - (grid_win & mask64));
                            *(reinterpret_cast<float*>(unary_values) + (row_9 * 16 + rd)) = value;
                        }
                    }
                }
            }
        }
    }

    // Kernel teardown ops
    asm volatile("tcgen05.fence::before_thread_sync;");
    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(512));
    }

    // Cleanup
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
}

} // extern "C"
