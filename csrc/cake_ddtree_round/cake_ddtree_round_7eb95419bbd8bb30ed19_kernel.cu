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







__device__ __forceinline__ float mul_f32_rn_noftz(float a, float b) {
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

extern "C" {

__global__ __launch_bounds__(256, LAUNCH_MIN_BLOCKS) void
kernel_cake_ddtree_round_7eb95419bbd8bb30ed19(const __grid_constant__ CUtensorMap akp_W, const __grid_constant__ CUtensorMap akp_SW, const __grid_constant__ CUtensorMap q_W, const __grid_constant__ CUtensorMap q_SW, const __grid_constant__ CUtensorMap k_W, const __grid_constant__ CUtensorMap k_SW, const __grid_constant__ CUtensorMap v_W, const __grid_constant__ CUtensorMap v_SW, const __grid_constant__ CUtensorMap o_W, const __grid_constant__ CUtensorMap o_SW, const __grid_constant__ CUtensorMap mkp_W, const __grid_constant__ CUtensorMap mkp_SW, const __grid_constant__ CUtensorMap gate_W, const __grid_constant__ CUtensorMap gate_SW, const __grid_constant__ CUtensorMap up_W, const __grid_constant__ CUtensorMap up_SW, const __grid_constant__ CUtensorMap down_W, const __grid_constant__ CUtensorMap down_SW, const __grid_constant__ CUtensorMap fc_W, const __grid_constant__ CUtensorMap sel_W, const __grid_constant__ CUtensorMap lm_W, const __grid_constant__ CUtensorMap lm_SW, unsigned int* __restrict__ embedding, unsigned int* __restrict__ hidden_norm, unsigned int* __restrict__ norm_in, unsigned int* __restrict__ norm_post, unsigned int* __restrict__ final_norm, unsigned int* __restrict__ q_norm, unsigned int* __restrict__ k_norm, unsigned int* __restrict__ attn_base, unsigned int* __restrict__ mlp_base, float* __restrict__ layer_gx, float* __restrict__ layer_gw, float* __restrict__ rope_draft, __half* tap_hidden, int* accepted_count, int* base_len, int* anchor_token, unsigned int* draft_kv, uint8_t* xa, uint8_t* sxa, uint8_t* xq, uint8_t* sxq, uint8_t* xdl, uint8_t* sxdl, uint8_t* xo, uint8_t* sxo, uint8_t* xdn, uint8_t* sxdn, uint8_t* xh, uint8_t* sxh, __half* hn, __half* a, int* support_ids, float* unary_values, __half* z16, float* fc_out, __half* delta, float* h, __half* a2, __half* c, __half* q, __half* kb, __half* vb, __half* kd, __half* vd, __half* o, __half* ao, __half* y_gate, __half* y_up, const __grid_constant__ CUtensorMap TAP, const __grid_constant__ CUtensorMap XA, const __grid_constant__ CUtensorMap SXA, const __grid_constant__ CUtensorMap XQ0, const __grid_constant__ CUtensorMap XQ1, const __grid_constant__ CUtensorMap XQ2, const __grid_constant__ CUtensorMap SXQ0, const __grid_constant__ CUtensorMap SXQ1, const __grid_constant__ CUtensorMap SXQ2, const __grid_constant__ CUtensorMap XDK, const __grid_constant__ CUtensorMap XDV, const __grid_constant__ CUtensorMap SXDK, const __grid_constant__ CUtensorMap SXDV, const __grid_constant__ CUtensorMap XO, const __grid_constant__ CUtensorMap SXO, const __grid_constant__ CUtensorMap XDN, const __grid_constant__ CUtensorMap SXDN, const __grid_constant__ CUtensorMap XH, const __grid_constant__ CUtensorMap SXH, const __grid_constant__ CUtensorMap HN16, __half* ff, float* partials, unsigned int* counters, float* o_part, float* ml_part, unsigned long long* tk_partials, unsigned int* tk_ticket, unsigned int* bar, unsigned int* dbg_w, uint8_t* dbg_sf, __half* dbg_h, float* dbg_f, int C, int vocab, int mask_token, float logit_mult, float logit_softcap)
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

    const int mbar_base = smem + 92352;
    #define w_full_addr (mbar_base + 0)
    #define w_empty_addr (mbar_base + 24)
    #define f_full_addr (mbar_base + 48)
    #define f_empty_addr (mbar_base + 88)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    uint8_t* W_stage = reinterpret_cast<uint8_t*>(smem_raw + 0);
    const int W_addr = smem + 0;
    uint8_t* X_stage = reinterpret_cast<uint8_t*>(smem_raw + 49152);
    const int X_addr = smem + 49152;
    uint8_t* SW_stage = reinterpret_cast<uint8_t*>(smem_raw + 73728);
    const int SW_addr = smem + 73728;
    uint8_t* SX_stage = reinterpret_cast<uint8_t*>(smem_raw + 79872);
    const int SX_addr = smem + 79872;
    int* w_last = reinterpret_cast<int*>(smem_raw + 82944);
    const int w_last_addr = smem + 82944;
    __half* FW_stage = reinterpret_cast<__half*>(smem_raw + 0);
    const int FW_addr = smem + 0;
    __half* FX_stage = reinterpret_cast<__half*>(smem_raw + 81920);
    const int FX_addr = smem + 81920;
    int* f_last = reinterpret_cast<int*>(smem_raw + 92160);
    const int f_last_addr = smem + 92160;
    uint8_t* TW_stage = reinterpret_cast<uint8_t*>(smem_raw + 0);
    const int TW_addr = smem + 0;
    uint8_t* TX_stage = reinterpret_cast<uint8_t*>(smem_raw + 49152);
    const int TX_addr = smem + 49152;
    uint8_t* TSW_stage = reinterpret_cast<uint8_t*>(smem_raw + 55296);
    const int TSW_addr = smem + 55296;
    uint8_t* TSX_stage = reinterpret_cast<uint8_t*>(smem_raw + 61440);
    const int TSX_addr = smem + 61440;
    unsigned long long* tk_red = reinterpret_cast<unsigned long long*>(smem_raw + 62208);
    const int tk_red_addr = smem + 62208;
    int* tk_last = reinterpret_cast<int*>(smem_raw + 66304);
    const int tk_last_addr = smem + 66304;
    uint8_t* da_q_tile = reinterpret_cast<uint8_t*>(smem_raw + 0);
    const int da_q_tile_addr = smem + 0;
    uint8_t* da_ring = reinterpret_cast<uint8_t*>(smem_raw + 8192);
    const int da_ring_addr = smem + 8192;
    int* da_last = reinterpret_cast<int*>(smem_raw + 40960);
    const int da_last_addr = smem + 40960;
    float* norm_partials = reinterpret_cast<float*>(smem_raw + 92288);
    const int norm_partials_addr = smem + 92288;

    // Mbarrier init (16 barriers at smem_raw[92352..92480))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // --- pipeline 'w_ring' ---
            // w_full: 3 barriers, init_count=1
            mbarrier_init(smem + 92352, 1);
            mbarrier_init(smem + 92360, 1);
            mbarrier_init(smem + 92368, 1);
            // w_empty: 3 barriers, init_count=4
            mbarrier_init(smem + 92376, 4);
            mbarrier_init(smem + 92384, 4);
            mbarrier_init(smem + 92392, 4);
            // --- pipeline 'f_ring' ---
            // f_full: 5 barriers, init_count=1
            mbarrier_init(smem + 92400, 1);
            mbarrier_init(smem + 92408, 1);
            mbarrier_init(smem + 92416, 1);
            mbarrier_init(smem + 92424, 1);
            mbarrier_init(smem + 92432, 1);
            // f_empty: 5 barriers, init_count=4
            mbarrier_init(smem + 92440, 4);
            mbarrier_init(smem + 92448, 4);
            mbarrier_init(smem + 92456, 4);
            mbarrier_init(smem + 92464, 4);
            mbarrier_init(smem + 92472, 4);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncthreads();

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
    unsigned int _phase_w_full = 0;
    #pragma unroll 1
    for (int l = 0; l < 5; l++) {
        float s_akp = (layer_gx + l * 10)[0] * (layer_gw + l * 10)[0];
        if (warp == 4) {
            #pragma unroll 1
#if __CUDA_ARCH__ == 1210
            for (int item_2 = bid; item_2 < 20; item_2 += G) {
                int load_tile_1 = item_2 / 2;
                int k_first_1 = item_2 % 2 * 10;
#else
            for (int item_2 = bid; item_2 < 50; item_2 += G) {
                int load_tile_1 = item_2 / 5;
                int k_first_1 = item_2 % 5 * 4;
#endif
                if (elect_sync()) {
                    #pragma unroll 1
#if __CUDA_ARCH__ == 1210
                    for (int kt_2 = 0; kt_2 < 10; kt_2++) {
#else
                    for (int kt_2 = 0; kt_2 < 4; kt_2++) {
#endif
                        mbarrier_wait_hint(w_empty_addr + (w_load) * 8, _phase_w_empty, 10000000);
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
                        w_load += 1;
                        if (w_load == 3) { w_load = 0; _phase_w_empty ^= 1; }
                    }
                }
            }
        }
        if (warp < 4) {
            alignas(8) float ph_accum[64];
            alignas(8) unsigned int ph_a_frag[8];
            alignas(8) unsigned int ph_b_frag[16];
            alignas(8) unsigned int ph_sfa[2];
            alignas(8) unsigned int ph_sfb[8];
            alignas(8) float ph_part[4];
            #pragma unroll 1
#if __CUDA_ARCH__ == 1210
            for (int item_3 = bid; item_3 < 20; item_3 += G) {
                int tile_1 = item_3 / 2;
#else
            for (int item_3 = bid; item_3 < 50; item_3 += G) {
                int tile_1 = item_3 / 5;
#endif
                #pragma unroll
                for (int r_1 = 0; r_1 < 64; r_1++) {
                    ph_accum[r_1] = 0.0f;
                }
                #pragma unroll 1
#if __CUDA_ARCH__ == 1210
                for (int kt_3 = 0; kt_3 < 10; kt_3++) {
#else
                for (int kt_3 = 0; kt_3 < 4; kt_3++) {
#endif
                    mbarrier_wait_hint(w_full_addr + (w_mma) * 8, _phase_w_full, 10000000);
                    #pragma unroll
                    for (int ks_1 = 0; ks_1 < 4; ks_1++) {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(ph_a_frag[0]), "=r"(ph_a_frag[1]), "=r"(ph_a_frag[2]), "=r"(ph_a_frag[3])
                            : "r"(W_addr + w_mma * 16384 + (unsigned int)((warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_1 * 32 + (lane >> 4) * 16 ^ (warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        {
                            uint32_t _mma_sf_lane_38 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_38 = ((_mma_sf_lane_38 >> 2) + ((_mma_sf_lane_38 & 1u) << 3));
                            uint32_t _mma_sf_addr_38 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)(warp * 32 * 16 + ks_1 * 4)) + _mma_sf_row_38 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa[0]) : "r"(_mma_sf_addr_38) : "memory");
                        }
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(ph_a_frag[4]), "=r"(ph_a_frag[5]), "=r"(ph_a_frag[6]), "=r"(ph_a_frag[7])
                            : "r"(W_addr + w_mma * 16384 + (unsigned int)((warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_1 * 32 + (lane >> 4) * 16 ^ (warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        {
                            uint32_t _mma_sf_lane_39 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_39 = ((_mma_sf_lane_39 >> 2) + ((_mma_sf_lane_39 & 1u) << 3));
                            uint32_t _mma_sf_addr_39 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)((warp * 32 + 16) * 16 + ks_1 * 4)) + _mma_sf_row_39 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa[1]) : "r"(_mma_sf_addr_39) : "memory");
                        }
                        {
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                : "=r"(ph_b_frag[0]), "=r"(ph_b_frag[1]), "=r"(ph_b_frag[2]), "=r"(ph_b_frag[3])
                                : "r"(X_addr + w_mma * 8192 + (unsigned int)(((lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_1 * 32 + (lane >> 3 & 1) * 16 ^ ((lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
                                : "memory");
                            {
                                uint32_t _mma_sf_lane_40 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_40 = (_mma_sf_lane_40 >> 2);
                                uint32_t _mma_sf_addr_40 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(ks_1 * 4)) + _mma_sf_row_40 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb[0]) : "r"(_mma_sf_addr_40) : "memory");
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum[0]), "+f"(ph_accum[1]), "+f"(ph_accum[2]), "+f"(ph_accum[3])
                                : "r"(ph_a_frag[0]), "r"(ph_a_frag[1]), "r"(ph_a_frag[2]), "r"(ph_a_frag[3]), "r"(ph_b_frag[0]), "r"(ph_b_frag[1]), "r"((uint32_t)(ph_sfa[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum[32]), "+f"(ph_accum[(32) + 1]), "+f"(ph_accum[(32) + 2]), "+f"(ph_accum[(32) + 3])
                                : "r"(ph_a_frag[4]), "r"(ph_a_frag[(4) + 1]), "r"(ph_a_frag[(4) + 2]), "r"(ph_a_frag[(4) + 3]), "r"(ph_b_frag[0]), "r"(ph_b_frag[1]), "r"((uint32_t)(ph_sfa[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                            {
                                uint32_t _mma_sf_lane_41 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_41 = (_mma_sf_lane_41 >> 2);
                                uint32_t _mma_sf_addr_41 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(128 + ks_1 * 4)) + _mma_sf_row_41 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb[1]) : "r"(_mma_sf_addr_41) : "memory");
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum[4]), "+f"(ph_accum[(4) + 1]), "+f"(ph_accum[(4) + 2]), "+f"(ph_accum[(4) + 3])
                                : "r"(ph_a_frag[0]), "r"(ph_a_frag[1]), "r"(ph_a_frag[2]), "r"(ph_a_frag[3]), "r"(ph_b_frag[2]), "r"(ph_b_frag[(2) + 1]), "r"((uint32_t)(ph_sfa[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum[36]), "+f"(ph_accum[(36) + 1]), "+f"(ph_accum[(36) + 2]), "+f"(ph_accum[(36) + 3])
                                : "r"(ph_a_frag[4]), "r"(ph_a_frag[(4) + 1]), "r"(ph_a_frag[(4) + 2]), "r"(ph_a_frag[(4) + 3]), "r"(ph_b_frag[2]), "r"(ph_b_frag[(2) + 1]), "r"((uint32_t)(ph_sfa[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                        }
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        mbarrier_arrive(w_empty_addr + (w_mma) * 8);
                    }
                    w_mma += 1;
                    if (w_mma == 3) { w_mma = 0; _phase_w_full ^= 1; }
                }
                int finished_1 = 1;
                #pragma unroll
                for (int a_0 = 0; a_0 < 16; a_0++) {
                    if (8 > a_0 % 8 * 8) {
                        {
                            float4 _v4 = make_float4(ph_accum[a_0 * 4 + 0], ph_accum[a_0 * 4 + 1], ph_accum[a_0 * 4 + 2], ph_accum[a_0 * 4 + 3]);
                            *reinterpret_cast<float4*>(partials + ((item_3 * 4 + warp) * 16 + a_0) * 128 + lane * 4) = _v4;
                        }
                    }
                }
                __threadfence();
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                if (tid == 0) {
                    uint32_t arrival_1;
                    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
#if __CUDA_ARCH__ == 1210
                        : "=r"(arrival_1) : "l"(&counters[40 + l * 10 + tile_1]), "r"(static_cast<uint32_t>(1)) : "memory");
                    w_last[0] = ((arrival_1 == 1) ? 1 : 0);
#else
                        : "=r"(arrival_1) : "l"(&counters[40 + l * 10 + tile_1]), "r"(static_cast<uint32_t>(4)) : "memory");
                    w_last[0] = ((arrival_1 == 4) ? 1 : 0);
#endif
                }
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                finished_1 = w_last[0];
                if (finished_1 != 0) {
                    __threadfence();
                    #pragma unroll
                    for (int a_1 = 0; a_1 < 16; a_1++) {
                        if (8 > a_1 % 8 * 8) {
                            {
                                unsigned _v4_42_0;
                                unsigned _v4_42_1;
                                unsigned _v4_42_2;
                                unsigned _v4_42_3;
                                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
#if __CUDA_ARCH__ == 1210
                                    : "=r"(_v4_42_0), "=r"(_v4_42_1), "=r"(_v4_42_2), "=r"(_v4_42_3) : "l"((const void*)(partials + (((tile_1 * 2 * 4 + warp) * 16 + a_1) * 128 + lane * 4))) : "memory");
#else
                                    : "=r"(_v4_42_0), "=r"(_v4_42_1), "=r"(_v4_42_2), "=r"(_v4_42_3) : "l"((const void*)(partials + (((tile_1 * 5 * 4 + warp) * 16 + a_1) * 128 + lane * 4))) : "memory");
#endif
                                ph_part[0 + 0] = __uint_as_float(_v4_42_0);
                                ph_part[0 + 1] = __uint_as_float(_v4_42_1);
                                ph_part[0 + 2] = __uint_as_float(_v4_42_2);
                                ph_part[0 + 3] = __uint_as_float(_v4_42_3);
                            }
                            #pragma unroll
                            for (int j = 0; j < 4; j++) {
                                ph_accum[a_1 * 4 + j] = ph_part[j];
                            }
                            #pragma unroll
#if __CUDA_ARCH__ == 1210
                            for (int s = 1; s < 2; s++) {
#else
                            for (int s = 1; s < 5; s++) {
#endif
                                {
                                    unsigned _v4_43_0;
                                    unsigned _v4_43_1;
                                    unsigned _v4_43_2;
                                    unsigned _v4_43_3;
                                    asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
#if __CUDA_ARCH__ == 1210
                                        : "=r"(_v4_43_0), "=r"(_v4_43_1), "=r"(_v4_43_2), "=r"(_v4_43_3) : "l"((const void*)(partials + ((((tile_1 * 2 + s) * 4 + warp) * 16 + a_1) * 128 + lane * 4))) : "memory");
#else
                                        : "=r"(_v4_43_0), "=r"(_v4_43_1), "=r"(_v4_43_2), "=r"(_v4_43_3) : "l"((const void*)(partials + ((((tile_1 * 5 + s) * 4 + warp) * 16 + a_1) * 128 + lane * 4))) : "memory");
#endif
                                    ph_part[0 + 0] = __uint_as_float(_v4_43_0);
                                    ph_part[0 + 1] = __uint_as_float(_v4_43_1);
                                    ph_part[0 + 2] = __uint_as_float(_v4_43_2);
                                    ph_part[0 + 3] = __uint_as_float(_v4_43_3);
                                }
                                #pragma unroll
                                for (int j_8 = 0; j_8 < 4; j_8++) {
                                    ph_accum[a_1 * 4 + j_8] = ph_accum[a_1 * 4 + j_8] + ph_part[j_8];
                                }
                            }
                        }
                    }
                }
                if (finished_1 != 0) {
                    #pragma unroll
                    for (int n8_2 = 0; n8_2 < 8; n8_2++) {
                        if (8 > n8_2 * 8) {
                            if (8 > n8_2 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(c) + ((n8_2 * 8 + (lane & 3) * 2) * 1280 + (tile_1 * 128 + warp * 32 + (lane >> 2)))) = (__half)(ph_accum[n8_2 * 4] * s_akp);
                            }
                            if (8 > n8_2 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(c) + ((n8_2 * 8 + (lane & 3) * 2 + 1) * 1280 + (tile_1 * 128 + warp * 32 + (lane >> 2)))) = (__half)(ph_accum[n8_2 * 4 + 1] * s_akp);
                            }
                            if (8 > n8_2 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(c) + ((n8_2 * 8 + (lane & 3) * 2) * 1280 + (tile_1 * 128 + warp * 32 + (lane >> 2) + 8))) = (__half)(ph_accum[n8_2 * 4 + 2] * s_akp);
                            }
                            if (8 > n8_2 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(c) + ((n8_2 * 8 + (lane & 3) * 2 + 1) * 1280 + (tile_1 * 128 + warp * 32 + (lane >> 2) + 8))) = (__half)(ph_accum[n8_2 * 4 + 3] * s_akp);
                            }
                        }
                    }
                    #pragma unroll
                    for (int n8_3 = 0; n8_3 < 8; n8_3++) {
                        if (8 > n8_3 * 8) {
                            if (8 > n8_3 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(c) + ((n8_3 * 8 + (lane & 3) * 2) * 1280 + (tile_1 * 128 + warp * 32 + 16 + (lane >> 2)))) = (__half)(ph_accum[(8 + n8_3) * 4] * s_akp);
                            }
                            if (8 > n8_3 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(c) + ((n8_3 * 8 + (lane & 3) * 2 + 1) * 1280 + (tile_1 * 128 + warp * 32 + 16 + (lane >> 2)))) = (__half)(ph_accum[(8 + n8_3) * 4 + 1] * s_akp);
                            }
                            if (8 > n8_3 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(c) + ((n8_3 * 8 + (lane & 3) * 2) * 1280 + (tile_1 * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = (__half)(ph_accum[(8 + n8_3) * 4 + 2] * s_akp);
                            }
                            if (8 > n8_3 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(c) + ((n8_3 * 8 + (lane & 3) * 2 + 1) * 1280 + (tile_1 * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = (__half)(ph_accum[(8 + n8_3) * 4 + 3] * s_akp);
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
            for (int item_4 = bid; item_4 < 40; item_4 += G) {
                int row_2 = item_4 / 5;
                int chunk = item_4 % 5 * 128 + tid;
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
                            uint4 _uv4_44 = *reinterpret_cast<const uint4*>(a_w + ((row_2 - cs_tap) * 2560 + chunk * 4) + 0);
                            cs_xw[0 + 0] = _uv4_44.x;
                            cs_xw[0 + 1] = _uv4_44.y;
                            cs_xw[0 + 2] = _uv4_44.z;
                            cs_xw[0 + 3] = _uv4_44.w;
                        }
                        {
                            uint4 _uv4_45 = *reinterpret_cast<const uint4*>(attn_base + l * 10240 + (cs_tap * 2560 + chunk * 4) + 0);
                            cs_bw[0 + 0] = _uv4_45.x;
                            cs_bw[0 + 1] = _uv4_45.y;
                            cs_bw[0 + 2] = _uv4_45.z;
                            cs_bw[0 + 3] = _uv4_45.w;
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
                            float _add_46;
                            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_46) : "f"(cs_bv[cs_i]), "f"(cs_coef));
                            s_4[cs_i] = __fmaf_rn(_add_46, cs_xv[cs_i], s_4[cs_i]);
                        }
                    }
                }
                #pragma unroll
                for (int i_17 = 0; i_17 < 8; i_17++) {
                    float _min_47;
                    asm("min.f32 %0, %1, %2;" : "=f"(_min_47) : "f"(max_noftz(s_4[i_17], -65504.0f)), "f"(65504.0f));
                    s_4[i_17] = _min_47;
                }
                alignas(8) unsigned int out_words[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(s_4[_lp*2 + 0], s_4[_lp*2+1 + 0]));
                    out_words[_lp] = *(uint32_t*)&_h2;
                }
                {
                    auto _gst_48 = a2_w + (row_2 * 2560 + chunk * 4);
                    __builtin_assume(__isGlobal(_gst_48));
                    reinterpret_cast<int4*>(_gst_48)[0] = reinterpret_cast<int4*>(out_words)[0];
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
                            uint4 _uv4_49 = *reinterpret_cast<const uint4*>(a2_w + (blk * 8 + h_14 * 4) + 0);
                            words[h_14 * 4 + 0] = _uv4_49.x;
                            words[h_14 * 4 + 1] = _uv4_49.y;
                            words[h_14 * 4 + 2] = _uv4_49.z;
                            words[h_14 * 4 + 3] = _uv4_49.w;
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
                        float _abs_50;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_50) : "f"(vals[i_18]));
                        q_amax_1 = max_noftz(q_amax_1, _abs_50);
                    }
                    float q_v_1 = __fdiv_rn(q_amax_1, mul_f32_rn_noftz(qa_g, 6.0f));
                    uint16_t q_sf_pair_1;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_1) : "f"(0.0f), "f"(q_v_1));
                    unsigned int q_sf_byte_1 = (unsigned int)q_sf_pair_1 & 255;
                    uint16_t _e4m3x2_decode_52 = (uint16_t)(q_sf_byte_1 & 0xFFu);
                    uint32_t _f16x2_decode_52;
                    float _fp8_e4m3_decode_51;
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_52) : "h"(_e4m3x2_decode_52));
                    uint16_t _f16_decode_52 = (uint16_t)_f16x2_decode_52;
                    asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_51) : "h"(_f16_decode_52));
                    float q_scale_1;
                    asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_1) : "f"(_fp8_e4m3_decode_51), "f"(qa_g));
                    float _fdiv_53 = __fdiv_rn(1.0f, q_scale_1);
                    float q_rcp_1 = ((q_sf_byte_1 != 0) ? _fdiv_53 : 0.0f);
                    #pragma unroll
                    for (int i_19 = 0; i_19 < 16; i_19++) {
                        vals[i_19] = mul_f32_rn_noftz(vals[i_19], q_rcp_1);
                    }
                    alignas(8) unsigned int q_codes_1[2];
                    asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_1[0]) : "f"(vals[0]), "f"(vals[1]), "f"(vals[2]), "f"(vals[3]), "f"(vals[4]), "f"(vals[5]), "f"(vals[6]), "f"(vals[7]));
                    asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_1[1]) : "f"(vals[8]), "f"(vals[9]), "f"(vals[10]), "f"(vals[11]), "f"(vals[12]), "f"(vals[13]), "f"(vals[14]), "f"(vals[15]));
                    {
                        auto _gst_54 = xq_w + qa_v * 40960 + blk * 2;
                        __builtin_assume(__isGlobal(_gst_54));
                        reinterpret_cast<int2*>(_gst_54)[0] = reinterpret_cast<int2*>(q_codes_1)[0];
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
                            uint4 _uv4_55 = *reinterpret_cast<const uint4*>(delta_w + (blk_1 * 8 + h_15 * 4) + 0);
                            words_1[h_15 * 4 + 0] = _uv4_55.x;
                            words_1[h_15 * 4 + 1] = _uv4_55.y;
                            words_1[h_15 * 4 + 2] = _uv4_55.z;
                            words_1[h_15 * 4 + 3] = _uv4_55.w;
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
                        float _abs_56;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_56) : "f"(vals_1[i_20]));
                        q_amax_2 = max_noftz(q_amax_2, _abs_56);
                    }
                    float q_v_2 = __fdiv_rn(q_amax_2, mul_f32_rn_noftz(qd_g, 6.0f));
                    uint16_t q_sf_pair_2;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_2) : "f"(0.0f), "f"(q_v_2));
                    unsigned int q_sf_byte_2 = (unsigned int)q_sf_pair_2 & 255;
                    uint16_t _e4m3x2_decode_58 = (uint16_t)(q_sf_byte_2 & 0xFFu);
                    uint32_t _f16x2_decode_58;
                    float _fp8_e4m3_decode_57;
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_58) : "h"(_e4m3x2_decode_58));
                    uint16_t _f16_decode_58 = (uint16_t)_f16x2_decode_58;
                    asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_57) : "h"(_f16_decode_58));
                    float q_scale_2;
                    asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_2) : "f"(_fp8_e4m3_decode_57), "f"(qd_g));
                    float _fdiv_59 = __fdiv_rn(1.0f, q_scale_2);
                    float q_rcp_2 = ((q_sf_byte_2 != 0) ? _fdiv_59 : 0.0f);
                    #pragma unroll
                    for (int i_21 = 0; i_21 < 16; i_21++) {
                        vals_1[i_21] = mul_f32_rn_noftz(vals_1[i_21], q_rcp_2);
                    }
                    alignas(8) unsigned int q_codes_2[2];
                    asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_2[0]) : "f"(vals_1[0]), "f"(vals_1[1]), "f"(vals_1[2]), "f"(vals_1[3]), "f"(vals_1[4]), "f"(vals_1[5]), "f"(vals_1[6]), "f"(vals_1[7]));
                    asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_2[1]) : "f"(vals_1[8]), "f"(vals_1[9]), "f"(vals_1[10]), "f"(vals_1[11]), "f"(vals_1[12]), "f"(vals_1[13]), "f"(vals_1[14]), "f"(vals_1[15]));
                    {
                        auto _gst_60 = xdl_w + qd_v * 40960 + blk_1 * 2;
                        __builtin_assume(__isGlobal(_gst_60));
                        reinterpret_cast<int2*>(_gst_60)[0] = reinterpret_cast<int2*>(q_codes_2)[0];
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
#if __CUDA_ARCH__ == 1210
        int cta = (bid + (G - 32 % G)) % G;
        int cta_0 = (bid + (G - 48 % G)) % G;
        int cta_1 = (bid + (G - 64 % G)) % G;
        int cta_2 = (bid + (G - 80 % G)) % G;
#else
        int cta = (bid + (G - 64 % G)) % G;
        int cta_0 = (bid + (G - 104 % G)) % G;
        int cta_1 = (bid + (G - 144 % G)) % G;
        int cta_2 = (bid + (G - 184 % G)) % G;
#endif
        if (warp == 4) {
            #pragma unroll 1
#if __CUDA_ARCH__ == 1210
            for (int item_5 = bid; item_5 < 32; item_5 += G) {
                int load_tile_2 = item_5;
                int k_first_2 = 0;
#else
            for (int item_5 = bid; item_5 < 64; item_5 += G) {
                int load_tile_2 = item_5 / 2;
                int k_first_2 = item_5 % 2 * 10;
#endif
                if (elect_sync()) {
                    #pragma unroll 1
#if __CUDA_ARCH__ == 1210
                    for (int kt_4 = 0; kt_4 < 20; kt_4++) {
#else
                    for (int kt_4 = 0; kt_4 < 10; kt_4++) {
#endif
                        mbarrier_wait_hint(w_empty_addr + (w_load) * 8, _phase_w_empty, 10000000);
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
                        w_load += 1;
                        if (w_load == 3) { w_load = 0; _phase_w_empty ^= 1; }
                    }
                }
            }
        }
        if (warp < 4) {
            alignas(8) float ph_accum_1[64];
            alignas(8) unsigned int ph_a_frag_1[8];
            alignas(8) unsigned int ph_b_frag_1[16];
            alignas(8) unsigned int ph_sfa_1[2];
            alignas(8) unsigned int ph_sfb_1[8];
            alignas(8) float ph_part_1[4];
            #pragma unroll 1
#if __CUDA_ARCH__ == 1210
            for (int item_6 = bid; item_6 < 32; item_6 += G) {
                int tile_2 = item_6;
#else
            for (int item_6 = bid; item_6 < 64; item_6 += G) {
                int tile_2 = item_6 / 2;
#endif
                #pragma unroll
                for (int r_2 = 0; r_2 < 64; r_2++) {
                    ph_accum_1[r_2] = 0.0f;
                }
                #pragma unroll 1
#if __CUDA_ARCH__ == 1210
                for (int kt_5 = 0; kt_5 < 20; kt_5++) {
#else
                for (int kt_5 = 0; kt_5 < 10; kt_5++) {
#endif
                    mbarrier_wait_hint(w_full_addr + (w_mma) * 8, _phase_w_full, 10000000);
                    #pragma unroll
                    for (int ks_2 = 0; ks_2 < 4; ks_2++) {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(ph_a_frag_1[0]), "=r"(ph_a_frag_1[1]), "=r"(ph_a_frag_1[2]), "=r"(ph_a_frag_1[3])
                            : "r"(W_addr + w_mma * 16384 + (unsigned int)((warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_2 * 32 + (lane >> 4) * 16 ^ (warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        {
                            uint32_t _mma_sf_lane_61 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_61 = ((_mma_sf_lane_61 >> 2) + ((_mma_sf_lane_61 & 1u) << 3));
                            uint32_t _mma_sf_addr_61 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)(warp * 32 * 16 + ks_2 * 4)) + _mma_sf_row_61 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_1[0]) : "r"(_mma_sf_addr_61) : "memory");
                        }
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(ph_a_frag_1[4]), "=r"(ph_a_frag_1[5]), "=r"(ph_a_frag_1[6]), "=r"(ph_a_frag_1[7])
                            : "r"(W_addr + w_mma * 16384 + (unsigned int)((warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_2 * 32 + (lane >> 4) * 16 ^ (warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        {
                            uint32_t _mma_sf_lane_62 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_62 = ((_mma_sf_lane_62 >> 2) + ((_mma_sf_lane_62 & 1u) << 3));
                            uint32_t _mma_sf_addr_62 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)((warp * 32 + 16) * 16 + ks_2 * 4)) + _mma_sf_row_62 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_1[1]) : "r"(_mma_sf_addr_62) : "memory");
                        }
                        {
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                : "=r"(ph_b_frag_1[0]), "=r"(ph_b_frag_1[1]), "=r"(ph_b_frag_1[2]), "=r"(ph_b_frag_1[3])
                                : "r"(X_addr + w_mma * 8192 + (unsigned int)(((lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_2 * 32 + (lane >> 3 & 1) * 16 ^ ((lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
                                : "memory");
                            {
                                uint32_t _mma_sf_lane_63 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_63 = (_mma_sf_lane_63 >> 2);
                                uint32_t _mma_sf_addr_63 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(ks_2 * 4)) + _mma_sf_row_63 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_1[0]) : "r"(_mma_sf_addr_63) : "memory");
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_1[0]), "+f"(ph_accum_1[1]), "+f"(ph_accum_1[2]), "+f"(ph_accum_1[3])
                                : "r"(ph_a_frag_1[0]), "r"(ph_a_frag_1[1]), "r"(ph_a_frag_1[2]), "r"(ph_a_frag_1[3]), "r"(ph_b_frag_1[0]), "r"(ph_b_frag_1[1]), "r"((uint32_t)(ph_sfa_1[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_1[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_1[32]), "+f"(ph_accum_1[(32) + 1]), "+f"(ph_accum_1[(32) + 2]), "+f"(ph_accum_1[(32) + 3])
                                : "r"(ph_a_frag_1[4]), "r"(ph_a_frag_1[(4) + 1]), "r"(ph_a_frag_1[(4) + 2]), "r"(ph_a_frag_1[(4) + 3]), "r"(ph_b_frag_1[0]), "r"(ph_b_frag_1[1]), "r"((uint32_t)(ph_sfa_1[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_1[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                            {
                                uint32_t _mma_sf_lane_64 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_64 = (_mma_sf_lane_64 >> 2);
                                uint32_t _mma_sf_addr_64 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(128 + ks_2 * 4)) + _mma_sf_row_64 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_1[1]) : "r"(_mma_sf_addr_64) : "memory");
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_1[4]), "+f"(ph_accum_1[(4) + 1]), "+f"(ph_accum_1[(4) + 2]), "+f"(ph_accum_1[(4) + 3])
                                : "r"(ph_a_frag_1[0]), "r"(ph_a_frag_1[1]), "r"(ph_a_frag_1[2]), "r"(ph_a_frag_1[3]), "r"(ph_b_frag_1[2]), "r"(ph_b_frag_1[(2) + 1]), "r"((uint32_t)(ph_sfa_1[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_1[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_1[36]), "+f"(ph_accum_1[(36) + 1]), "+f"(ph_accum_1[(36) + 2]), "+f"(ph_accum_1[(36) + 3])
                                : "r"(ph_a_frag_1[4]), "r"(ph_a_frag_1[(4) + 1]), "r"(ph_a_frag_1[(4) + 2]), "r"(ph_a_frag_1[(4) + 3]), "r"(ph_b_frag_1[2]), "r"(ph_b_frag_1[(2) + 1]), "r"((uint32_t)(ph_sfa_1[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_1[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                        }
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        mbarrier_arrive(w_empty_addr + (w_mma) * 8);
                    }
                    w_mma += 1;
                    if (w_mma == 3) { w_mma = 0; _phase_w_full ^= 1; }
                }
                int finished_2 = 1;
#if __CUDA_ARCH__ == 1210
#else
                #pragma unroll
                for (int a_2 = 0; a_2 < 16; a_2++) {
                    if (8 > a_2 % 8 * 8) {
                        {
                            float4 _v4 = make_float4(ph_accum_1[a_2 * 4 + 0], ph_accum_1[a_2 * 4 + 1], ph_accum_1[a_2 * 4 + 2], ph_accum_1[a_2 * 4 + 3]);
                            *reinterpret_cast<float4*>(partials + ((item_6 * 4 + warp) * 16 + a_2) * 128 + lane * 4) = _v4;
                        }
                    }
                }
                __threadfence();
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                if (tid == 0) {
                    uint32_t arrival_2;
                    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
                        : "=r"(arrival_2) : "l"(&counters[90 + l * 32 + tile_2]), "r"(static_cast<uint32_t>(1)) : "memory");
                    w_last[0] = ((arrival_2 == 1) ? 1 : 0);
                }
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                finished_2 = w_last[0];
                if (finished_2 != 0) {
                    __threadfence();
                    #pragma unroll
                    for (int a_3 = 0; a_3 < 16; a_3++) {
                        if (8 > a_3 % 8 * 8) {
                            {
                                unsigned _v4_65_0;
                                unsigned _v4_65_1;
                                unsigned _v4_65_2;
                                unsigned _v4_65_3;
                                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                    : "=r"(_v4_65_0), "=r"(_v4_65_1), "=r"(_v4_65_2), "=r"(_v4_65_3) : "l"((const void*)(partials + (((tile_2 * 2 * 4 + warp) * 16 + a_3) * 128 + lane * 4))) : "memory");
                                ph_part_1[0 + 0] = __uint_as_float(_v4_65_0);
                                ph_part_1[0 + 1] = __uint_as_float(_v4_65_1);
                                ph_part_1[0 + 2] = __uint_as_float(_v4_65_2);
                                ph_part_1[0 + 3] = __uint_as_float(_v4_65_3);
                            }
                            #pragma unroll
                            for (int j_9 = 0; j_9 < 4; j_9++) {
                                ph_accum_1[a_3 * 4 + j_9] = ph_part_1[j_9];
                            }
                            #pragma unroll
                            for (int s_5 = 1; s_5 < 2; s_5++) {
                                {
                                    unsigned _v4_66_0;
                                    unsigned _v4_66_1;
                                    unsigned _v4_66_2;
                                    unsigned _v4_66_3;
                                    asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                        : "=r"(_v4_66_0), "=r"(_v4_66_1), "=r"(_v4_66_2), "=r"(_v4_66_3) : "l"((const void*)(partials + ((((tile_2 * 2 + s_5) * 4 + warp) * 16 + a_3) * 128 + lane * 4))) : "memory");
                                    ph_part_1[0 + 0] = __uint_as_float(_v4_66_0);
                                    ph_part_1[0 + 1] = __uint_as_float(_v4_66_1);
                                    ph_part_1[0 + 2] = __uint_as_float(_v4_66_2);
                                    ph_part_1[0 + 3] = __uint_as_float(_v4_66_3);
                                }
                                #pragma unroll
                                for (int j_10 = 0; j_10 < 4; j_10++) {
                                    ph_accum_1[a_3 * 4 + j_10] = ph_accum_1[a_3 * 4 + j_10] + ph_part_1[j_10];
                                }
                            }
                        }
                    }
                }
#endif
                if (finished_2 != 0) {
                    #pragma unroll
                    for (int n8_4 = 0; n8_4 < 8; n8_4++) {
                        if (8 > n8_4 * 8) {
                            if (8 > n8_4 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(q) + ((n8_4 * 8 + (lane & 3) * 2) * 4096 + (tile_2 * 128 + warp * 32 + (lane >> 2)))) = (__half)(ph_accum_1[n8_4 * 4] * s_q);
                            }
                            if (8 > n8_4 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(q) + ((n8_4 * 8 + (lane & 3) * 2 + 1) * 4096 + (tile_2 * 128 + warp * 32 + (lane >> 2)))) = (__half)(ph_accum_1[n8_4 * 4 + 1] * s_q);
                            }
                            if (8 > n8_4 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(q) + ((n8_4 * 8 + (lane & 3) * 2) * 4096 + (tile_2 * 128 + warp * 32 + (lane >> 2) + 8))) = (__half)(ph_accum_1[n8_4 * 4 + 2] * s_q);
                            }
                            if (8 > n8_4 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(q) + ((n8_4 * 8 + (lane & 3) * 2 + 1) * 4096 + (tile_2 * 128 + warp * 32 + (lane >> 2) + 8))) = (__half)(ph_accum_1[n8_4 * 4 + 3] * s_q);
                            }
                        }
                    }
                    #pragma unroll
                    for (int n8_5 = 0; n8_5 < 8; n8_5++) {
                        if (8 > n8_5 * 8) {
                            if (8 > n8_5 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(q) + ((n8_5 * 8 + (lane & 3) * 2) * 4096 + (tile_2 * 128 + warp * 32 + 16 + (lane >> 2)))) = (__half)(ph_accum_1[(8 + n8_5) * 4] * s_q);
                            }
                            if (8 > n8_5 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(q) + ((n8_5 * 8 + (lane & 3) * 2 + 1) * 4096 + (tile_2 * 128 + warp * 32 + 16 + (lane >> 2)))) = (__half)(ph_accum_1[(8 + n8_5) * 4 + 1] * s_q);
                            }
                            if (8 > n8_5 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(q) + ((n8_5 * 8 + (lane & 3) * 2) * 4096 + (tile_2 * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = (__half)(ph_accum_1[(8 + n8_5) * 4 + 2] * s_q);
                            }
                            if (8 > n8_5 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(q) + ((n8_5 * 8 + (lane & 3) * 2 + 1) * 4096 + (tile_2 * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = (__half)(ph_accum_1[(8 + n8_5) * 4 + 3] * s_q);
                            }
                        }
                    }
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        if (warp == 4) {
            #pragma unroll 1
#if __CUDA_ARCH__ == 1210
            for (int item_7 = cta; item_7 < 16; item_7 += G) {
                int load_tile_3 = item_7 / 2;
                int k_first_3 = item_7 % 2 * 10;
#else
            for (int item_7 = cta; item_7 < 40; item_7 += G) {
                int load_tile_3 = item_7 / 5;
                int k_first_3 = item_7 % 5 * 4;
#endif
                if (elect_sync()) {
                    #pragma unroll 1
#if __CUDA_ARCH__ == 1210
                    for (int kt_6 = 0; kt_6 < 10; kt_6++) {
#else
                    for (int kt_6 = 0; kt_6 < 4; kt_6++) {
#endif
                        mbarrier_wait_hint(w_empty_addr + (w_load) * 8, _phase_w_empty, 10000000);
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
                        w_load += 1;
                        if (w_load == 3) { w_load = 0; _phase_w_empty ^= 1; }
                    }
                }
            }
        }
        if (warp < 4) {
            alignas(8) float ph_accum_2[64];
            alignas(8) unsigned int ph_a_frag_2[8];
            alignas(8) unsigned int ph_b_frag_2[16];
            alignas(8) unsigned int ph_sfa_2[2];
            alignas(8) unsigned int ph_sfb_2[8];
            alignas(8) float ph_part_2[4];
            #pragma unroll 1
#if __CUDA_ARCH__ == 1210
            for (int item_8 = cta; item_8 < 16; item_8 += G) {
                int tile_3 = item_8 / 2;
#else
            for (int item_8 = cta; item_8 < 40; item_8 += G) {
                int tile_3 = item_8 / 5;
#endif
                #pragma unroll
                for (int r_3 = 0; r_3 < 64; r_3++) {
                    ph_accum_2[r_3] = 0.0f;
                }
                #pragma unroll 1
#if __CUDA_ARCH__ == 1210
                for (int kt_7 = 0; kt_7 < 10; kt_7++) {
#else
                for (int kt_7 = 0; kt_7 < 4; kt_7++) {
#endif
                    mbarrier_wait_hint(w_full_addr + (w_mma) * 8, _phase_w_full, 10000000);
                    #pragma unroll
                    for (int ks_3 = 0; ks_3 < 4; ks_3++) {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(ph_a_frag_2[0]), "=r"(ph_a_frag_2[1]), "=r"(ph_a_frag_2[2]), "=r"(ph_a_frag_2[3])
                            : "r"(W_addr + w_mma * 16384 + (unsigned int)((warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_3 * 32 + (lane >> 4) * 16 ^ (warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        {
#if __CUDA_ARCH__ == 1210
                            uint32_t _mma_sf_lane_65 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_65 = ((_mma_sf_lane_65 >> 2) + ((_mma_sf_lane_65 & 1u) << 3));
                            uint32_t _mma_sf_addr_65 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)(warp * 32 * 16 + ks_3 * 4)) + _mma_sf_row_65 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_2[0]) : "r"(_mma_sf_addr_65) : "memory");
#else
                            uint32_t _mma_sf_lane_67 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_67 = ((_mma_sf_lane_67 >> 2) + ((_mma_sf_lane_67 & 1u) << 3));
                            uint32_t _mma_sf_addr_67 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)(warp * 32 * 16 + ks_3 * 4)) + _mma_sf_row_67 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_2[0]) : "r"(_mma_sf_addr_67) : "memory");
#endif
                        }
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(ph_a_frag_2[4]), "=r"(ph_a_frag_2[5]), "=r"(ph_a_frag_2[6]), "=r"(ph_a_frag_2[7])
                            : "r"(W_addr + w_mma * 16384 + (unsigned int)((warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_3 * 32 + (lane >> 4) * 16 ^ (warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        {
#if __CUDA_ARCH__ == 1210
                            uint32_t _mma_sf_lane_66 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_66 = ((_mma_sf_lane_66 >> 2) + ((_mma_sf_lane_66 & 1u) << 3));
                            uint32_t _mma_sf_addr_66 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)((warp * 32 + 16) * 16 + ks_3 * 4)) + _mma_sf_row_66 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_2[1]) : "r"(_mma_sf_addr_66) : "memory");
#else
                            uint32_t _mma_sf_lane_68 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_68 = ((_mma_sf_lane_68 >> 2) + ((_mma_sf_lane_68 & 1u) << 3));
                            uint32_t _mma_sf_addr_68 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)((warp * 32 + 16) * 16 + ks_3 * 4)) + _mma_sf_row_68 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_2[1]) : "r"(_mma_sf_addr_68) : "memory");
#endif
                        }
                        {
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                : "=r"(ph_b_frag_2[0]), "=r"(ph_b_frag_2[1]), "=r"(ph_b_frag_2[2]), "=r"(ph_b_frag_2[3])
                                : "r"(X_addr + w_mma * 8192 + (unsigned int)(((lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_3 * 32 + (lane >> 3 & 1) * 16 ^ ((lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
                                : "memory");
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_67 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_67 = (_mma_sf_lane_67 >> 2);
                                uint32_t _mma_sf_addr_67 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(ks_3 * 4)) + _mma_sf_row_67 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_2[0]) : "r"(_mma_sf_addr_67) : "memory");
#else
                                uint32_t _mma_sf_lane_69 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_69 = (_mma_sf_lane_69 >> 2);
                                uint32_t _mma_sf_addr_69 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(ks_3 * 4)) + _mma_sf_row_69 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_2[0]) : "r"(_mma_sf_addr_69) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_2[0]), "+f"(ph_accum_2[1]), "+f"(ph_accum_2[2]), "+f"(ph_accum_2[3])
                                : "r"(ph_a_frag_2[0]), "r"(ph_a_frag_2[1]), "r"(ph_a_frag_2[2]), "r"(ph_a_frag_2[3]), "r"(ph_b_frag_2[0]), "r"(ph_b_frag_2[1]), "r"((uint32_t)(ph_sfa_2[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_2[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_2[32]), "+f"(ph_accum_2[(32) + 1]), "+f"(ph_accum_2[(32) + 2]), "+f"(ph_accum_2[(32) + 3])
                                : "r"(ph_a_frag_2[4]), "r"(ph_a_frag_2[(4) + 1]), "r"(ph_a_frag_2[(4) + 2]), "r"(ph_a_frag_2[(4) + 3]), "r"(ph_b_frag_2[0]), "r"(ph_b_frag_2[1]), "r"((uint32_t)(ph_sfa_2[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_2[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_68 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_68 = (_mma_sf_lane_68 >> 2);
                                uint32_t _mma_sf_addr_68 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(128 + ks_3 * 4)) + _mma_sf_row_68 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_2[1]) : "r"(_mma_sf_addr_68) : "memory");
#else
                                uint32_t _mma_sf_lane_70 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_70 = (_mma_sf_lane_70 >> 2);
                                uint32_t _mma_sf_addr_70 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(128 + ks_3 * 4)) + _mma_sf_row_70 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_2[1]) : "r"(_mma_sf_addr_70) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_2[4]), "+f"(ph_accum_2[(4) + 1]), "+f"(ph_accum_2[(4) + 2]), "+f"(ph_accum_2[(4) + 3])
                                : "r"(ph_a_frag_2[0]), "r"(ph_a_frag_2[1]), "r"(ph_a_frag_2[2]), "r"(ph_a_frag_2[3]), "r"(ph_b_frag_2[2]), "r"(ph_b_frag_2[(2) + 1]), "r"((uint32_t)(ph_sfa_2[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_2[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_2[36]), "+f"(ph_accum_2[(36) + 1]), "+f"(ph_accum_2[(36) + 2]), "+f"(ph_accum_2[(36) + 3])
                                : "r"(ph_a_frag_2[4]), "r"(ph_a_frag_2[(4) + 1]), "r"(ph_a_frag_2[(4) + 2]), "r"(ph_a_frag_2[(4) + 3]), "r"(ph_b_frag_2[2]), "r"(ph_b_frag_2[(2) + 1]), "r"((uint32_t)(ph_sfa_2[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_2[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                        }
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        mbarrier_arrive(w_empty_addr + (w_mma) * 8);
                    }
                    w_mma += 1;
                    if (w_mma == 3) { w_mma = 0; _phase_w_full ^= 1; }
                }
                int finished_3 = 1;
                #pragma unroll
#if __CUDA_ARCH__ == 1210
                for (int a_2 = 0; a_2 < 16; a_2++) {
                    if (8 > a_2 % 8 * 8) {
#else
                for (int a_4 = 0; a_4 < 16; a_4++) {
                    if (8 > a_4 % 8 * 8) {
#endif
                        {
#if __CUDA_ARCH__ == 1210
                            float4 _v4 = make_float4(ph_accum_2[a_2 * 4 + 0], ph_accum_2[a_2 * 4 + 1], ph_accum_2[a_2 * 4 + 2], ph_accum_2[a_2 * 4 + 3]);
                            *reinterpret_cast<float4*>(partials + ((item_8 * 4 + warp) * 16 + a_2) * 128 + lane * 4) = _v4;
#else
                            float4 _v4 = make_float4(ph_accum_2[a_4 * 4 + 0], ph_accum_2[a_4 * 4 + 1], ph_accum_2[a_4 * 4 + 2], ph_accum_2[a_4 * 4 + 3]);
                            *reinterpret_cast<float4*>(partials + 524288 + (((item_8 * 4 + warp) * 16 + a_4) * 128 + lane * 4)) = _v4;
#endif
                        }
                    }
                }
                __threadfence();
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                if (tid == 0) {
#if __CUDA_ARCH__ == 1210
                    uint32_t arrival_2;
#else
                    uint32_t arrival_3;
#endif
                    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
#if __CUDA_ARCH__ == 1210
                        : "=r"(arrival_2) : "l"(&counters[90 + l * 8 + tile_3]), "r"(static_cast<uint32_t>(1)) : "memory");
                    w_last[0] = ((arrival_2 == 1) ? 1 : 0);
#else
                        : "=r"(arrival_3) : "l"(&counters[250 + l * 8 + tile_3]), "r"(static_cast<uint32_t>(4)) : "memory");
                    w_last[0] = ((arrival_3 == 4) ? 1 : 0);
#endif
                }
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                finished_3 = w_last[0];
                if (finished_3 != 0) {
                    __threadfence();
                    #pragma unroll
#if __CUDA_ARCH__ == 1210
                    for (int a_3 = 0; a_3 < 16; a_3++) {
                        if (8 > a_3 % 8 * 8) {
#else
                    for (int a_5 = 0; a_5 < 16; a_5++) {
                        if (8 > a_5 % 8 * 8) {
#endif
                            {
#if __CUDA_ARCH__ == 1210
                                unsigned _v4_69_0;
                                unsigned _v4_69_1;
                                unsigned _v4_69_2;
                                unsigned _v4_69_3;
#else
                                unsigned _v4_71_0;
                                unsigned _v4_71_1;
                                unsigned _v4_71_2;
                                unsigned _v4_71_3;
#endif
                                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
#if __CUDA_ARCH__ == 1210
                                    : "=r"(_v4_69_0), "=r"(_v4_69_1), "=r"(_v4_69_2), "=r"(_v4_69_3) : "l"((const void*)(partials + (((tile_3 * 2 * 4 + warp) * 16 + a_3) * 128 + lane * 4))) : "memory");
                                ph_part_2[0 + 0] = __uint_as_float(_v4_69_0);
                                ph_part_2[0 + 1] = __uint_as_float(_v4_69_1);
                                ph_part_2[0 + 2] = __uint_as_float(_v4_69_2);
                                ph_part_2[0 + 3] = __uint_as_float(_v4_69_3);
#else
                                    : "=r"(_v4_71_0), "=r"(_v4_71_1), "=r"(_v4_71_2), "=r"(_v4_71_3) : "l"((const void*)(partials + (524288 + (((tile_3 * 5 * 4 + warp) * 16 + a_5) * 128 + lane * 4)))) : "memory");
                                ph_part_2[0 + 0] = __uint_as_float(_v4_71_0);
                                ph_part_2[0 + 1] = __uint_as_float(_v4_71_1);
                                ph_part_2[0 + 2] = __uint_as_float(_v4_71_2);
                                ph_part_2[0 + 3] = __uint_as_float(_v4_71_3);
#endif
                            }
                            #pragma unroll
#if __CUDA_ARCH__ == 1210
                            for (int j_9 = 0; j_9 < 4; j_9++) {
                                ph_accum_2[a_3 * 4 + j_9] = ph_part_2[j_9];
#else
                            for (int j_11 = 0; j_11 < 4; j_11++) {
                                ph_accum_2[a_5 * 4 + j_11] = ph_part_2[j_11];
#endif
                            }
                            #pragma unroll
#if __CUDA_ARCH__ == 1210
                            for (int s_5 = 1; s_5 < 2; s_5++) {
#else
                            for (int s_6 = 1; s_6 < 5; s_6++) {
#endif
                                {
#if __CUDA_ARCH__ == 1210
                                    unsigned _v4_70_0;
                                    unsigned _v4_70_1;
                                    unsigned _v4_70_2;
                                    unsigned _v4_70_3;
#else
                                    unsigned _v4_72_0;
                                    unsigned _v4_72_1;
                                    unsigned _v4_72_2;
                                    unsigned _v4_72_3;
#endif
                                    asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
#if __CUDA_ARCH__ == 1210
                                        : "=r"(_v4_70_0), "=r"(_v4_70_1), "=r"(_v4_70_2), "=r"(_v4_70_3) : "l"((const void*)(partials + ((((tile_3 * 2 + s_5) * 4 + warp) * 16 + a_3) * 128 + lane * 4))) : "memory");
                                    ph_part_2[0 + 0] = __uint_as_float(_v4_70_0);
                                    ph_part_2[0 + 1] = __uint_as_float(_v4_70_1);
                                    ph_part_2[0 + 2] = __uint_as_float(_v4_70_2);
                                    ph_part_2[0 + 3] = __uint_as_float(_v4_70_3);
#else
                                        : "=r"(_v4_72_0), "=r"(_v4_72_1), "=r"(_v4_72_2), "=r"(_v4_72_3) : "l"((const void*)(partials + (524288 + ((((tile_3 * 5 + s_6) * 4 + warp) * 16 + a_5) * 128 + lane * 4)))) : "memory");
                                    ph_part_2[0 + 0] = __uint_as_float(_v4_72_0);
                                    ph_part_2[0 + 1] = __uint_as_float(_v4_72_1);
                                    ph_part_2[0 + 2] = __uint_as_float(_v4_72_2);
                                    ph_part_2[0 + 3] = __uint_as_float(_v4_72_3);
#endif
                                }
                                #pragma unroll
#if __CUDA_ARCH__ == 1210
                                for (int j_10 = 0; j_10 < 4; j_10++) {
                                    ph_accum_2[a_3 * 4 + j_10] = ph_accum_2[a_3 * 4 + j_10] + ph_part_2[j_10];
#else
                                for (int j_12 = 0; j_12 < 4; j_12++) {
                                    ph_accum_2[a_5 * 4 + j_12] = ph_accum_2[a_5 * 4 + j_12] + ph_part_2[j_12];
#endif
                                }
                            }
                        }
                    }
                }
                if (finished_3 != 0) {
                    #pragma unroll
                    for (int n8_6 = 0; n8_6 < 8; n8_6++) {
                        if (8 > n8_6 * 8) {
                            if (8 > n8_6 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(kb) + ((n8_6 * 8 + (lane & 3) * 2) * 1024 + (tile_3 * 128 + warp * 32 + (lane >> 2)))) = (__half)(ph_accum_2[n8_6 * 4] * s_k);
                            }
                            if (8 > n8_6 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(kb) + ((n8_6 * 8 + (lane & 3) * 2 + 1) * 1024 + (tile_3 * 128 + warp * 32 + (lane >> 2)))) = (__half)(ph_accum_2[n8_6 * 4 + 1] * s_k);
                            }
                            if (8 > n8_6 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(kb) + ((n8_6 * 8 + (lane & 3) * 2) * 1024 + (tile_3 * 128 + warp * 32 + (lane >> 2) + 8))) = (__half)(ph_accum_2[n8_6 * 4 + 2] * s_k);
                            }
                            if (8 > n8_6 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(kb) + ((n8_6 * 8 + (lane & 3) * 2 + 1) * 1024 + (tile_3 * 128 + warp * 32 + (lane >> 2) + 8))) = (__half)(ph_accum_2[n8_6 * 4 + 3] * s_k);
                            }
                        }
                    }
                    #pragma unroll
                    for (int n8_7 = 0; n8_7 < 8; n8_7++) {
                        if (8 > n8_7 * 8) {
                            if (8 > n8_7 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(kb) + ((n8_7 * 8 + (lane & 3) * 2) * 1024 + (tile_3 * 128 + warp * 32 + 16 + (lane >> 2)))) = (__half)(ph_accum_2[(8 + n8_7) * 4] * s_k);
                            }
                            if (8 > n8_7 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(kb) + ((n8_7 * 8 + (lane & 3) * 2 + 1) * 1024 + (tile_3 * 128 + warp * 32 + 16 + (lane >> 2)))) = (__half)(ph_accum_2[(8 + n8_7) * 4 + 1] * s_k);
                            }
                            if (8 > n8_7 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(kb) + ((n8_7 * 8 + (lane & 3) * 2) * 1024 + (tile_3 * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = (__half)(ph_accum_2[(8 + n8_7) * 4 + 2] * s_k);
                            }
                            if (8 > n8_7 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(kb) + ((n8_7 * 8 + (lane & 3) * 2 + 1) * 1024 + (tile_3 * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = (__half)(ph_accum_2[(8 + n8_7) * 4 + 3] * s_k);
                            }
                        }
                    }
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        if (warp == 4) {
            #pragma unroll 1
#if __CUDA_ARCH__ == 1210
            for (int item_9 = cta_0; item_9 < 16; item_9 += G) {
                int load_tile_4 = item_9 / 2;
                int k_first_4 = item_9 % 2 * 10;
#else
            for (int item_9 = cta_0; item_9 < 40; item_9 += G) {
                int load_tile_4 = item_9 / 5;
                int k_first_4 = item_9 % 5 * 4;
#endif
                if (elect_sync()) {
                    #pragma unroll 1
#if __CUDA_ARCH__ == 1210
                    for (int kt_8 = 0; kt_8 < 10; kt_8++) {
#else
                    for (int kt_8 = 0; kt_8 < 4; kt_8++) {
#endif
                        mbarrier_wait_hint(w_empty_addr + (w_load) * 8, _phase_w_empty, 10000000);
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
                        w_load += 1;
                        if (w_load == 3) { w_load = 0; _phase_w_empty ^= 1; }
                    }
                }
            }
        }
        if (warp < 4) {
            alignas(8) float ph_accum_3[64];
            alignas(8) unsigned int ph_a_frag_3[8];
            alignas(8) unsigned int ph_b_frag_3[16];
            alignas(8) unsigned int ph_sfa_3[2];
            alignas(8) unsigned int ph_sfb_3[8];
            alignas(8) float ph_part_3[4];
            #pragma unroll 1
#if __CUDA_ARCH__ == 1210
            for (int item_10 = cta_0; item_10 < 16; item_10 += G) {
                int tile_4 = item_10 / 2;
#else
            for (int item_10 = cta_0; item_10 < 40; item_10 += G) {
                int tile_4 = item_10 / 5;
#endif
                #pragma unroll
                for (int r_4 = 0; r_4 < 64; r_4++) {
                    ph_accum_3[r_4] = 0.0f;
                }
                #pragma unroll 1
#if __CUDA_ARCH__ == 1210
                for (int kt_9 = 0; kt_9 < 10; kt_9++) {
#else
                for (int kt_9 = 0; kt_9 < 4; kt_9++) {
#endif
                    mbarrier_wait_hint(w_full_addr + (w_mma) * 8, _phase_w_full, 10000000);
                    #pragma unroll
                    for (int ks_4 = 0; ks_4 < 4; ks_4++) {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(ph_a_frag_3[0]), "=r"(ph_a_frag_3[1]), "=r"(ph_a_frag_3[2]), "=r"(ph_a_frag_3[3])
                            : "r"(W_addr + w_mma * 16384 + (unsigned int)((warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_4 * 32 + (lane >> 4) * 16 ^ (warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        {
#if __CUDA_ARCH__ == 1210
                            uint32_t _mma_sf_lane_71 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_71 = ((_mma_sf_lane_71 >> 2) + ((_mma_sf_lane_71 & 1u) << 3));
                            uint32_t _mma_sf_addr_71 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)(warp * 32 * 16 + ks_4 * 4)) + _mma_sf_row_71 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_3[0]) : "r"(_mma_sf_addr_71) : "memory");
#else
                            uint32_t _mma_sf_lane_73 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_73 = ((_mma_sf_lane_73 >> 2) + ((_mma_sf_lane_73 & 1u) << 3));
                            uint32_t _mma_sf_addr_73 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)(warp * 32 * 16 + ks_4 * 4)) + _mma_sf_row_73 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_3[0]) : "r"(_mma_sf_addr_73) : "memory");
#endif
                        }
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(ph_a_frag_3[4]), "=r"(ph_a_frag_3[5]), "=r"(ph_a_frag_3[6]), "=r"(ph_a_frag_3[7])
                            : "r"(W_addr + w_mma * 16384 + (unsigned int)((warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_4 * 32 + (lane >> 4) * 16 ^ (warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        {
#if __CUDA_ARCH__ == 1210
                            uint32_t _mma_sf_lane_72 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_72 = ((_mma_sf_lane_72 >> 2) + ((_mma_sf_lane_72 & 1u) << 3));
                            uint32_t _mma_sf_addr_72 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)((warp * 32 + 16) * 16 + ks_4 * 4)) + _mma_sf_row_72 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_3[1]) : "r"(_mma_sf_addr_72) : "memory");
#else
                            uint32_t _mma_sf_lane_74 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_74 = ((_mma_sf_lane_74 >> 2) + ((_mma_sf_lane_74 & 1u) << 3));
                            uint32_t _mma_sf_addr_74 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)((warp * 32 + 16) * 16 + ks_4 * 4)) + _mma_sf_row_74 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_3[1]) : "r"(_mma_sf_addr_74) : "memory");
#endif
                        }
                        {
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                : "=r"(ph_b_frag_3[0]), "=r"(ph_b_frag_3[1]), "=r"(ph_b_frag_3[2]), "=r"(ph_b_frag_3[3])
                                : "r"(X_addr + w_mma * 8192 + (unsigned int)(((lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_4 * 32 + (lane >> 3 & 1) * 16 ^ ((lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
                                : "memory");
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_73 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_73 = (_mma_sf_lane_73 >> 2);
                                uint32_t _mma_sf_addr_73 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(ks_4 * 4)) + _mma_sf_row_73 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_3[0]) : "r"(_mma_sf_addr_73) : "memory");
#else
                                uint32_t _mma_sf_lane_75 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_75 = (_mma_sf_lane_75 >> 2);
                                uint32_t _mma_sf_addr_75 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(ks_4 * 4)) + _mma_sf_row_75 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_3[0]) : "r"(_mma_sf_addr_75) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_3[0]), "+f"(ph_accum_3[1]), "+f"(ph_accum_3[2]), "+f"(ph_accum_3[3])
                                : "r"(ph_a_frag_3[0]), "r"(ph_a_frag_3[1]), "r"(ph_a_frag_3[2]), "r"(ph_a_frag_3[3]), "r"(ph_b_frag_3[0]), "r"(ph_b_frag_3[1]), "r"((uint32_t)(ph_sfa_3[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_3[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_3[32]), "+f"(ph_accum_3[(32) + 1]), "+f"(ph_accum_3[(32) + 2]), "+f"(ph_accum_3[(32) + 3])
                                : "r"(ph_a_frag_3[4]), "r"(ph_a_frag_3[(4) + 1]), "r"(ph_a_frag_3[(4) + 2]), "r"(ph_a_frag_3[(4) + 3]), "r"(ph_b_frag_3[0]), "r"(ph_b_frag_3[1]), "r"((uint32_t)(ph_sfa_3[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_3[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_74 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_74 = (_mma_sf_lane_74 >> 2);
                                uint32_t _mma_sf_addr_74 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(128 + ks_4 * 4)) + _mma_sf_row_74 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_3[1]) : "r"(_mma_sf_addr_74) : "memory");
#else
                                uint32_t _mma_sf_lane_76 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_76 = (_mma_sf_lane_76 >> 2);
                                uint32_t _mma_sf_addr_76 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(128 + ks_4 * 4)) + _mma_sf_row_76 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_3[1]) : "r"(_mma_sf_addr_76) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_3[4]), "+f"(ph_accum_3[(4) + 1]), "+f"(ph_accum_3[(4) + 2]), "+f"(ph_accum_3[(4) + 3])
                                : "r"(ph_a_frag_3[0]), "r"(ph_a_frag_3[1]), "r"(ph_a_frag_3[2]), "r"(ph_a_frag_3[3]), "r"(ph_b_frag_3[2]), "r"(ph_b_frag_3[(2) + 1]), "r"((uint32_t)(ph_sfa_3[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_3[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_3[36]), "+f"(ph_accum_3[(36) + 1]), "+f"(ph_accum_3[(36) + 2]), "+f"(ph_accum_3[(36) + 3])
                                : "r"(ph_a_frag_3[4]), "r"(ph_a_frag_3[(4) + 1]), "r"(ph_a_frag_3[(4) + 2]), "r"(ph_a_frag_3[(4) + 3]), "r"(ph_b_frag_3[2]), "r"(ph_b_frag_3[(2) + 1]), "r"((uint32_t)(ph_sfa_3[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_3[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                        }
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        mbarrier_arrive(w_empty_addr + (w_mma) * 8);
                    }
                    w_mma += 1;
                    if (w_mma == 3) { w_mma = 0; _phase_w_full ^= 1; }
                }
                int finished_4 = 1;
                #pragma unroll
#if __CUDA_ARCH__ == 1210
                for (int a_4 = 0; a_4 < 16; a_4++) {
                    if (8 > a_4 % 8 * 8) {
#else
                for (int a_6 = 0; a_6 < 16; a_6++) {
                    if (8 > a_6 % 8 * 8) {
#endif
                        {
#if __CUDA_ARCH__ == 1210
                            float4 _v4 = make_float4(ph_accum_3[a_4 * 4 + 0], ph_accum_3[a_4 * 4 + 1], ph_accum_3[a_4 * 4 + 2], ph_accum_3[a_4 * 4 + 3]);
                            *reinterpret_cast<float4*>(partials + 131072 + (((item_10 * 4 + warp) * 16 + a_4) * 128 + lane * 4)) = _v4;
#else
                            float4 _v4 = make_float4(ph_accum_3[a_6 * 4 + 0], ph_accum_3[a_6 * 4 + 1], ph_accum_3[a_6 * 4 + 2], ph_accum_3[a_6 * 4 + 3]);
                            *reinterpret_cast<float4*>(partials + 851968 + (((item_10 * 4 + warp) * 16 + a_6) * 128 + lane * 4)) = _v4;
#endif
                        }
                    }
                }
                __threadfence();
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                if (tid == 0) {
#if __CUDA_ARCH__ == 1210
                    uint32_t arrival_3;
#else
                    uint32_t arrival_4;
#endif
                    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
#if __CUDA_ARCH__ == 1210
                        : "=r"(arrival_3) : "l"(&counters[130 + l * 8 + tile_4]), "r"(static_cast<uint32_t>(1)) : "memory");
                    w_last[0] = ((arrival_3 == 1) ? 1 : 0);
#else
                        : "=r"(arrival_4) : "l"(&counters[290 + l * 8 + tile_4]), "r"(static_cast<uint32_t>(4)) : "memory");
                    w_last[0] = ((arrival_4 == 4) ? 1 : 0);
#endif
                }
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                finished_4 = w_last[0];
                if (finished_4 != 0) {
                    __threadfence();
                    #pragma unroll
#if __CUDA_ARCH__ == 1210
                    for (int a_5 = 0; a_5 < 16; a_5++) {
                        if (8 > a_5 % 8 * 8) {
#else
                    for (int a_7 = 0; a_7 < 16; a_7++) {
                        if (8 > a_7 % 8 * 8) {
#endif
                            {
#if __CUDA_ARCH__ == 1210
                                unsigned _v4_75_0;
                                unsigned _v4_75_1;
                                unsigned _v4_75_2;
                                unsigned _v4_75_3;
#else
                                unsigned _v4_77_0;
                                unsigned _v4_77_1;
                                unsigned _v4_77_2;
                                unsigned _v4_77_3;
#endif
                                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
#if __CUDA_ARCH__ == 1210
                                    : "=r"(_v4_75_0), "=r"(_v4_75_1), "=r"(_v4_75_2), "=r"(_v4_75_3) : "l"((const void*)(partials + (131072 + (((tile_4 * 2 * 4 + warp) * 16 + a_5) * 128 + lane * 4)))) : "memory");
                                ph_part_3[0 + 0] = __uint_as_float(_v4_75_0);
                                ph_part_3[0 + 1] = __uint_as_float(_v4_75_1);
                                ph_part_3[0 + 2] = __uint_as_float(_v4_75_2);
                                ph_part_3[0 + 3] = __uint_as_float(_v4_75_3);
#else
                                    : "=r"(_v4_77_0), "=r"(_v4_77_1), "=r"(_v4_77_2), "=r"(_v4_77_3) : "l"((const void*)(partials + (851968 + (((tile_4 * 5 * 4 + warp) * 16 + a_7) * 128 + lane * 4)))) : "memory");
                                ph_part_3[0 + 0] = __uint_as_float(_v4_77_0);
                                ph_part_3[0 + 1] = __uint_as_float(_v4_77_1);
                                ph_part_3[0 + 2] = __uint_as_float(_v4_77_2);
                                ph_part_3[0 + 3] = __uint_as_float(_v4_77_3);
#endif
                            }
                            #pragma unroll
#if __CUDA_ARCH__ == 1210
                            for (int j_11 = 0; j_11 < 4; j_11++) {
                                ph_accum_3[a_5 * 4 + j_11] = ph_part_3[j_11];
#else
                            for (int j_13 = 0; j_13 < 4; j_13++) {
                                ph_accum_3[a_7 * 4 + j_13] = ph_part_3[j_13];
#endif
                            }
                            #pragma unroll
#if __CUDA_ARCH__ == 1210
                            for (int s_6 = 1; s_6 < 2; s_6++) {
#else
                            for (int s_7 = 1; s_7 < 5; s_7++) {
#endif
                                {
#if __CUDA_ARCH__ == 1210
                                    unsigned _v4_76_0;
                                    unsigned _v4_76_1;
                                    unsigned _v4_76_2;
                                    unsigned _v4_76_3;
#else
                                    unsigned _v4_78_0;
                                    unsigned _v4_78_1;
                                    unsigned _v4_78_2;
                                    unsigned _v4_78_3;
#endif
                                    asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
#if __CUDA_ARCH__ == 1210
                                        : "=r"(_v4_76_0), "=r"(_v4_76_1), "=r"(_v4_76_2), "=r"(_v4_76_3) : "l"((const void*)(partials + (131072 + ((((tile_4 * 2 + s_6) * 4 + warp) * 16 + a_5) * 128 + lane * 4)))) : "memory");
                                    ph_part_3[0 + 0] = __uint_as_float(_v4_76_0);
                                    ph_part_3[0 + 1] = __uint_as_float(_v4_76_1);
                                    ph_part_3[0 + 2] = __uint_as_float(_v4_76_2);
                                    ph_part_3[0 + 3] = __uint_as_float(_v4_76_3);
#else
                                        : "=r"(_v4_78_0), "=r"(_v4_78_1), "=r"(_v4_78_2), "=r"(_v4_78_3) : "l"((const void*)(partials + (851968 + ((((tile_4 * 5 + s_7) * 4 + warp) * 16 + a_7) * 128 + lane * 4)))) : "memory");
                                    ph_part_3[0 + 0] = __uint_as_float(_v4_78_0);
                                    ph_part_3[0 + 1] = __uint_as_float(_v4_78_1);
                                    ph_part_3[0 + 2] = __uint_as_float(_v4_78_2);
                                    ph_part_3[0 + 3] = __uint_as_float(_v4_78_3);
#endif
                                }
                                #pragma unroll
#if __CUDA_ARCH__ == 1210
                                for (int j_12 = 0; j_12 < 4; j_12++) {
                                    ph_accum_3[a_5 * 4 + j_12] = ph_accum_3[a_5 * 4 + j_12] + ph_part_3[j_12];
#else
                                for (int j_14 = 0; j_14 < 4; j_14++) {
                                    ph_accum_3[a_7 * 4 + j_14] = ph_accum_3[a_7 * 4 + j_14] + ph_part_3[j_14];
#endif
                                }
                            }
                        }
                    }
                }
                if (finished_4 != 0) {
                    #pragma unroll
                    for (int n8_8 = 0; n8_8 < 8; n8_8++) {
                        if (8 > n8_8 * 8) {
                            if (8 > n8_8 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(vb) + ((n8_8 * 8 + (lane & 3) * 2) * 1024 + (tile_4 * 128 + warp * 32 + (lane >> 2)))) = (__half)(ph_accum_3[n8_8 * 4] * s_v);
                            }
                            if (8 > n8_8 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(vb) + ((n8_8 * 8 + (lane & 3) * 2 + 1) * 1024 + (tile_4 * 128 + warp * 32 + (lane >> 2)))) = (__half)(ph_accum_3[n8_8 * 4 + 1] * s_v);
                            }
                            if (8 > n8_8 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(vb) + ((n8_8 * 8 + (lane & 3) * 2) * 1024 + (tile_4 * 128 + warp * 32 + (lane >> 2) + 8))) = (__half)(ph_accum_3[n8_8 * 4 + 2] * s_v);
                            }
                            if (8 > n8_8 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(vb) + ((n8_8 * 8 + (lane & 3) * 2 + 1) * 1024 + (tile_4 * 128 + warp * 32 + (lane >> 2) + 8))) = (__half)(ph_accum_3[n8_8 * 4 + 3] * s_v);
                            }
                        }
                    }
                    #pragma unroll
                    for (int n8_9 = 0; n8_9 < 8; n8_9++) {
                        if (8 > n8_9 * 8) {
                            if (8 > n8_9 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(vb) + ((n8_9 * 8 + (lane & 3) * 2) * 1024 + (tile_4 * 128 + warp * 32 + 16 + (lane >> 2)))) = (__half)(ph_accum_3[(8 + n8_9) * 4] * s_v);
                            }
                            if (8 > n8_9 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(vb) + ((n8_9 * 8 + (lane & 3) * 2 + 1) * 1024 + (tile_4 * 128 + warp * 32 + 16 + (lane >> 2)))) = (__half)(ph_accum_3[(8 + n8_9) * 4 + 1] * s_v);
                            }
                            if (8 > n8_9 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(vb) + ((n8_9 * 8 + (lane & 3) * 2) * 1024 + (tile_4 * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = (__half)(ph_accum_3[(8 + n8_9) * 4 + 2] * s_v);
                            }
                            if (8 > n8_9 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(vb) + ((n8_9 * 8 + (lane & 3) * 2 + 1) * 1024 + (tile_4 * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = (__half)(ph_accum_3[(8 + n8_9) * 4 + 3] * s_v);
                            }
                        }
                    }
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        if (warp == 4) {
            #pragma unroll 1
#if __CUDA_ARCH__ == 1210
            for (int item_11 = cta_1; item_11 < 16; item_11 += G) {
                int load_tile_5 = item_11 / 2;
                int k_first_5 = item_11 % 2 * 10;
#else
            for (int item_11 = cta_1; item_11 < 40; item_11 += G) {
                int load_tile_5 = item_11 / 5;
                int k_first_5 = item_11 % 5 * 4;
#endif
                if (elect_sync()) {
                    #pragma unroll 1
#if __CUDA_ARCH__ == 1210
                    for (int kt_10 = 0; kt_10 < 10; kt_10++) {
#else
                    for (int kt_10 = 0; kt_10 < 4; kt_10++) {
#endif
                        mbarrier_wait_hint(w_empty_addr + (w_load) * 8, _phase_w_empty, 10000000);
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
                        w_load += 1;
                        if (w_load == 3) { w_load = 0; _phase_w_empty ^= 1; }
                    }
                }
            }
        }
        if (warp < 4) {
            alignas(8) float ph_accum_4[64];
            alignas(8) unsigned int ph_a_frag_4[8];
            alignas(8) unsigned int ph_b_frag_4[16];
            alignas(8) unsigned int ph_sfa_4[2];
            alignas(8) unsigned int ph_sfb_4[8];
            alignas(8) float ph_part_4[4];
            #pragma unroll 1
#if __CUDA_ARCH__ == 1210
            for (int item_12 = cta_1; item_12 < 16; item_12 += G) {
                int tile_5 = item_12 / 2;
#else
            for (int item_12 = cta_1; item_12 < 40; item_12 += G) {
                int tile_5 = item_12 / 5;
#endif
                #pragma unroll
                for (int r_5 = 0; r_5 < 64; r_5++) {
                    ph_accum_4[r_5] = 0.0f;
                }
                #pragma unroll 1
#if __CUDA_ARCH__ == 1210
                for (int kt_11 = 0; kt_11 < 10; kt_11++) {
#else
                for (int kt_11 = 0; kt_11 < 4; kt_11++) {
#endif
                    mbarrier_wait_hint(w_full_addr + (w_mma) * 8, _phase_w_full, 10000000);
                    #pragma unroll
                    for (int ks_5 = 0; ks_5 < 4; ks_5++) {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(ph_a_frag_4[0]), "=r"(ph_a_frag_4[1]), "=r"(ph_a_frag_4[2]), "=r"(ph_a_frag_4[3])
                            : "r"(W_addr + w_mma * 16384 + (unsigned int)((warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_5 * 32 + (lane >> 4) * 16 ^ (warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        {
#if __CUDA_ARCH__ == 1210
                            uint32_t _mma_sf_lane_77 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_77 = ((_mma_sf_lane_77 >> 2) + ((_mma_sf_lane_77 & 1u) << 3));
                            uint32_t _mma_sf_addr_77 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)(warp * 32 * 16 + ks_5 * 4)) + _mma_sf_row_77 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_4[0]) : "r"(_mma_sf_addr_77) : "memory");
#else
                            uint32_t _mma_sf_lane_79 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_79 = ((_mma_sf_lane_79 >> 2) + ((_mma_sf_lane_79 & 1u) << 3));
                            uint32_t _mma_sf_addr_79 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)(warp * 32 * 16 + ks_5 * 4)) + _mma_sf_row_79 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_4[0]) : "r"(_mma_sf_addr_79) : "memory");
#endif
                        }
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(ph_a_frag_4[4]), "=r"(ph_a_frag_4[5]), "=r"(ph_a_frag_4[6]), "=r"(ph_a_frag_4[7])
                            : "r"(W_addr + w_mma * 16384 + (unsigned int)((warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_5 * 32 + (lane >> 4) * 16 ^ (warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        {
#if __CUDA_ARCH__ == 1210
                            uint32_t _mma_sf_lane_78 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_78 = ((_mma_sf_lane_78 >> 2) + ((_mma_sf_lane_78 & 1u) << 3));
                            uint32_t _mma_sf_addr_78 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)((warp * 32 + 16) * 16 + ks_5 * 4)) + _mma_sf_row_78 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_4[1]) : "r"(_mma_sf_addr_78) : "memory");
#else
                            uint32_t _mma_sf_lane_80 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_80 = ((_mma_sf_lane_80 >> 2) + ((_mma_sf_lane_80 & 1u) << 3));
                            uint32_t _mma_sf_addr_80 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)((warp * 32 + 16) * 16 + ks_5 * 4)) + _mma_sf_row_80 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_4[1]) : "r"(_mma_sf_addr_80) : "memory");
#endif
                        }
                        if (delta_rows > 0) {
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                : "=r"(ph_b_frag_4[0]), "=r"(ph_b_frag_4[1]), "=r"(ph_b_frag_4[2]), "=r"(ph_b_frag_4[3])
                                : "r"(X_addr + w_mma * 8192 + (unsigned int)(((lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_5 * 32 + (lane >> 3 & 1) * 16 ^ ((lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
                                : "memory");
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_79 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_79 = (_mma_sf_lane_79 >> 2);
                                uint32_t _mma_sf_addr_79 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(ks_5 * 4)) + _mma_sf_row_79 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_4[0]) : "r"(_mma_sf_addr_79) : "memory");
#else
                                uint32_t _mma_sf_lane_81 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_81 = (_mma_sf_lane_81 >> 2);
                                uint32_t _mma_sf_addr_81 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(ks_5 * 4)) + _mma_sf_row_81 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_4[0]) : "r"(_mma_sf_addr_81) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_4[0]), "+f"(ph_accum_4[1]), "+f"(ph_accum_4[2]), "+f"(ph_accum_4[3])
                                : "r"(ph_a_frag_4[0]), "r"(ph_a_frag_4[1]), "r"(ph_a_frag_4[2]), "r"(ph_a_frag_4[3]), "r"(ph_b_frag_4[0]), "r"(ph_b_frag_4[1]), "r"((uint32_t)(ph_sfa_4[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_4[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_4[32]), "+f"(ph_accum_4[(32) + 1]), "+f"(ph_accum_4[(32) + 2]), "+f"(ph_accum_4[(32) + 3])
                                : "r"(ph_a_frag_4[4]), "r"(ph_a_frag_4[(4) + 1]), "r"(ph_a_frag_4[(4) + 2]), "r"(ph_a_frag_4[(4) + 3]), "r"(ph_b_frag_4[0]), "r"(ph_b_frag_4[1]), "r"((uint32_t)(ph_sfa_4[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_4[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_80 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_80 = (_mma_sf_lane_80 >> 2);
                                uint32_t _mma_sf_addr_80 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(128 + ks_5 * 4)) + _mma_sf_row_80 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_4[1]) : "r"(_mma_sf_addr_80) : "memory");
#else
                                uint32_t _mma_sf_lane_82 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_82 = (_mma_sf_lane_82 >> 2);
                                uint32_t _mma_sf_addr_82 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(128 + ks_5 * 4)) + _mma_sf_row_82 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_4[1]) : "r"(_mma_sf_addr_82) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_4[4]), "+f"(ph_accum_4[(4) + 1]), "+f"(ph_accum_4[(4) + 2]), "+f"(ph_accum_4[(4) + 3])
                                : "r"(ph_a_frag_4[0]), "r"(ph_a_frag_4[1]), "r"(ph_a_frag_4[2]), "r"(ph_a_frag_4[3]), "r"(ph_b_frag_4[2]), "r"(ph_b_frag_4[(2) + 1]), "r"((uint32_t)(ph_sfa_4[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_4[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_4[36]), "+f"(ph_accum_4[(36) + 1]), "+f"(ph_accum_4[(36) + 2]), "+f"(ph_accum_4[(36) + 3])
                                : "r"(ph_a_frag_4[4]), "r"(ph_a_frag_4[(4) + 1]), "r"(ph_a_frag_4[(4) + 2]), "r"(ph_a_frag_4[(4) + 3]), "r"(ph_b_frag_4[2]), "r"(ph_b_frag_4[(2) + 1]), "r"((uint32_t)(ph_sfa_4[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_4[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                        }
                        if (delta_rows > 16) {
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                : "=r"(ph_b_frag_4[4]), "=r"(ph_b_frag_4[5]), "=r"(ph_b_frag_4[6]), "=r"(ph_b_frag_4[7])
                                : "r"(X_addr + w_mma * 8192 + (unsigned int)((16 + (lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_5 * 32 + (lane >> 3 & 1) * 16 ^ (16 + (lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
                                : "memory");
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_81 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_81 = (_mma_sf_lane_81 >> 2);
                                uint32_t _mma_sf_addr_81 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(256 + ks_5 * 4)) + _mma_sf_row_81 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_4[2]) : "r"(_mma_sf_addr_81) : "memory");
#else
                                uint32_t _mma_sf_lane_83 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_83 = (_mma_sf_lane_83 >> 2);
                                uint32_t _mma_sf_addr_83 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(256 + ks_5 * 4)) + _mma_sf_row_83 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_4[2]) : "r"(_mma_sf_addr_83) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_4[8]), "+f"(ph_accum_4[(8) + 1]), "+f"(ph_accum_4[(8) + 2]), "+f"(ph_accum_4[(8) + 3])
                                : "r"(ph_a_frag_4[0]), "r"(ph_a_frag_4[1]), "r"(ph_a_frag_4[2]), "r"(ph_a_frag_4[3]), "r"(ph_b_frag_4[4]), "r"(ph_b_frag_4[(4) + 1]), "r"((uint32_t)(ph_sfa_4[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_4[2])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_4[40]), "+f"(ph_accum_4[(40) + 1]), "+f"(ph_accum_4[(40) + 2]), "+f"(ph_accum_4[(40) + 3])
                                : "r"(ph_a_frag_4[4]), "r"(ph_a_frag_4[(4) + 1]), "r"(ph_a_frag_4[(4) + 2]), "r"(ph_a_frag_4[(4) + 3]), "r"(ph_b_frag_4[4]), "r"(ph_b_frag_4[(4) + 1]), "r"((uint32_t)(ph_sfa_4[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_4[2])), "h"((uint16_t)0), "h"((uint16_t)0));
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_82 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_82 = (_mma_sf_lane_82 >> 2);
                                uint32_t _mma_sf_addr_82 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(384 + ks_5 * 4)) + _mma_sf_row_82 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_4[3]) : "r"(_mma_sf_addr_82) : "memory");
#else
                                uint32_t _mma_sf_lane_84 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_84 = (_mma_sf_lane_84 >> 2);
                                uint32_t _mma_sf_addr_84 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(384 + ks_5 * 4)) + _mma_sf_row_84 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_4[3]) : "r"(_mma_sf_addr_84) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_4[12]), "+f"(ph_accum_4[(12) + 1]), "+f"(ph_accum_4[(12) + 2]), "+f"(ph_accum_4[(12) + 3])
                                : "r"(ph_a_frag_4[0]), "r"(ph_a_frag_4[1]), "r"(ph_a_frag_4[2]), "r"(ph_a_frag_4[3]), "r"(ph_b_frag_4[6]), "r"(ph_b_frag_4[(6) + 1]), "r"((uint32_t)(ph_sfa_4[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_4[3])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_4[44]), "+f"(ph_accum_4[(44) + 1]), "+f"(ph_accum_4[(44) + 2]), "+f"(ph_accum_4[(44) + 3])
                                : "r"(ph_a_frag_4[4]), "r"(ph_a_frag_4[(4) + 1]), "r"(ph_a_frag_4[(4) + 2]), "r"(ph_a_frag_4[(4) + 3]), "r"(ph_b_frag_4[6]), "r"(ph_b_frag_4[(6) + 1]), "r"((uint32_t)(ph_sfa_4[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_4[3])), "h"((uint16_t)0), "h"((uint16_t)0));
                        }
                        if (delta_rows > 32) {
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                : "=r"(ph_b_frag_4[8]), "=r"(ph_b_frag_4[9]), "=r"(ph_b_frag_4[10]), "=r"(ph_b_frag_4[11])
                                : "r"(X_addr + w_mma * 8192 + (unsigned int)((32 + (lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_5 * 32 + (lane >> 3 & 1) * 16 ^ (32 + (lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
                                : "memory");
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_83 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_83 = (_mma_sf_lane_83 >> 2);
                                uint32_t _mma_sf_addr_83 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(512 + ks_5 * 4)) + _mma_sf_row_83 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_4[4]) : "r"(_mma_sf_addr_83) : "memory");
#else
                                uint32_t _mma_sf_lane_85 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_85 = (_mma_sf_lane_85 >> 2);
                                uint32_t _mma_sf_addr_85 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(512 + ks_5 * 4)) + _mma_sf_row_85 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_4[4]) : "r"(_mma_sf_addr_85) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_4[16]), "+f"(ph_accum_4[(16) + 1]), "+f"(ph_accum_4[(16) + 2]), "+f"(ph_accum_4[(16) + 3])
                                : "r"(ph_a_frag_4[0]), "r"(ph_a_frag_4[1]), "r"(ph_a_frag_4[2]), "r"(ph_a_frag_4[3]), "r"(ph_b_frag_4[8]), "r"(ph_b_frag_4[(8) + 1]), "r"((uint32_t)(ph_sfa_4[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_4[4])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_4[48]), "+f"(ph_accum_4[(48) + 1]), "+f"(ph_accum_4[(48) + 2]), "+f"(ph_accum_4[(48) + 3])
                                : "r"(ph_a_frag_4[4]), "r"(ph_a_frag_4[(4) + 1]), "r"(ph_a_frag_4[(4) + 2]), "r"(ph_a_frag_4[(4) + 3]), "r"(ph_b_frag_4[8]), "r"(ph_b_frag_4[(8) + 1]), "r"((uint32_t)(ph_sfa_4[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_4[4])), "h"((uint16_t)0), "h"((uint16_t)0));
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_84 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_84 = (_mma_sf_lane_84 >> 2);
                                uint32_t _mma_sf_addr_84 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(640 + ks_5 * 4)) + _mma_sf_row_84 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_4[5]) : "r"(_mma_sf_addr_84) : "memory");
#else
                                uint32_t _mma_sf_lane_86 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_86 = (_mma_sf_lane_86 >> 2);
                                uint32_t _mma_sf_addr_86 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(640 + ks_5 * 4)) + _mma_sf_row_86 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_4[5]) : "r"(_mma_sf_addr_86) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_4[20]), "+f"(ph_accum_4[(20) + 1]), "+f"(ph_accum_4[(20) + 2]), "+f"(ph_accum_4[(20) + 3])
                                : "r"(ph_a_frag_4[0]), "r"(ph_a_frag_4[1]), "r"(ph_a_frag_4[2]), "r"(ph_a_frag_4[3]), "r"(ph_b_frag_4[10]), "r"(ph_b_frag_4[(10) + 1]), "r"((uint32_t)(ph_sfa_4[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_4[5])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_4[52]), "+f"(ph_accum_4[(52) + 1]), "+f"(ph_accum_4[(52) + 2]), "+f"(ph_accum_4[(52) + 3])
                                : "r"(ph_a_frag_4[4]), "r"(ph_a_frag_4[(4) + 1]), "r"(ph_a_frag_4[(4) + 2]), "r"(ph_a_frag_4[(4) + 3]), "r"(ph_b_frag_4[10]), "r"(ph_b_frag_4[(10) + 1]), "r"((uint32_t)(ph_sfa_4[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_4[5])), "h"((uint16_t)0), "h"((uint16_t)0));
                        }
                        if (delta_rows > 48) {
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                : "=r"(ph_b_frag_4[12]), "=r"(ph_b_frag_4[13]), "=r"(ph_b_frag_4[14]), "=r"(ph_b_frag_4[15])
                                : "r"(X_addr + w_mma * 8192 + (unsigned int)((48 + (lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_5 * 32 + (lane >> 3 & 1) * 16 ^ (48 + (lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
                                : "memory");
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_85 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_85 = (_mma_sf_lane_85 >> 2);
                                uint32_t _mma_sf_addr_85 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(768 + ks_5 * 4)) + _mma_sf_row_85 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_4[6]) : "r"(_mma_sf_addr_85) : "memory");
#else
                                uint32_t _mma_sf_lane_87 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_87 = (_mma_sf_lane_87 >> 2);
                                uint32_t _mma_sf_addr_87 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(768 + ks_5 * 4)) + _mma_sf_row_87 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_4[6]) : "r"(_mma_sf_addr_87) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_4[24]), "+f"(ph_accum_4[(24) + 1]), "+f"(ph_accum_4[(24) + 2]), "+f"(ph_accum_4[(24) + 3])
                                : "r"(ph_a_frag_4[0]), "r"(ph_a_frag_4[1]), "r"(ph_a_frag_4[2]), "r"(ph_a_frag_4[3]), "r"(ph_b_frag_4[12]), "r"(ph_b_frag_4[(12) + 1]), "r"((uint32_t)(ph_sfa_4[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_4[6])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_4[56]), "+f"(ph_accum_4[(56) + 1]), "+f"(ph_accum_4[(56) + 2]), "+f"(ph_accum_4[(56) + 3])
                                : "r"(ph_a_frag_4[4]), "r"(ph_a_frag_4[(4) + 1]), "r"(ph_a_frag_4[(4) + 2]), "r"(ph_a_frag_4[(4) + 3]), "r"(ph_b_frag_4[12]), "r"(ph_b_frag_4[(12) + 1]), "r"((uint32_t)(ph_sfa_4[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_4[6])), "h"((uint16_t)0), "h"((uint16_t)0));
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_86 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_86 = (_mma_sf_lane_86 >> 2);
                                uint32_t _mma_sf_addr_86 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(896 + ks_5 * 4)) + _mma_sf_row_86 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_4[7]) : "r"(_mma_sf_addr_86) : "memory");
#else
                                uint32_t _mma_sf_lane_88 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_88 = (_mma_sf_lane_88 >> 2);
                                uint32_t _mma_sf_addr_88 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(896 + ks_5 * 4)) + _mma_sf_row_88 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_4[7]) : "r"(_mma_sf_addr_88) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_4[28]), "+f"(ph_accum_4[(28) + 1]), "+f"(ph_accum_4[(28) + 2]), "+f"(ph_accum_4[(28) + 3])
                                : "r"(ph_a_frag_4[0]), "r"(ph_a_frag_4[1]), "r"(ph_a_frag_4[2]), "r"(ph_a_frag_4[3]), "r"(ph_b_frag_4[14]), "r"(ph_b_frag_4[(14) + 1]), "r"((uint32_t)(ph_sfa_4[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_4[7])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_4[60]), "+f"(ph_accum_4[(60) + 1]), "+f"(ph_accum_4[(60) + 2]), "+f"(ph_accum_4[(60) + 3])
                                : "r"(ph_a_frag_4[4]), "r"(ph_a_frag_4[(4) + 1]), "r"(ph_a_frag_4[(4) + 2]), "r"(ph_a_frag_4[(4) + 3]), "r"(ph_b_frag_4[14]), "r"(ph_b_frag_4[(14) + 1]), "r"((uint32_t)(ph_sfa_4[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_4[7])), "h"((uint16_t)0), "h"((uint16_t)0));
                        }
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        mbarrier_arrive(w_empty_addr + (w_mma) * 8);
                    }
                    w_mma += 1;
                    if (w_mma == 3) { w_mma = 0; _phase_w_full ^= 1; }
                }
                int finished_5 = 1;
                #pragma unroll
#if __CUDA_ARCH__ == 1210
                for (int a_6 = 0; a_6 < 16; a_6++) {
                    if (delta_rows > a_6 % 8 * 8) {
#else
                for (int a_8 = 0; a_8 < 16; a_8++) {
                    if (delta_rows > a_8 % 8 * 8) {
#endif
                        {
#if __CUDA_ARCH__ == 1210
                            float4 _v4 = make_float4(ph_accum_4[a_6 * 4 + 0], ph_accum_4[a_6 * 4 + 1], ph_accum_4[a_6 * 4 + 2], ph_accum_4[a_6 * 4 + 3]);
                            *reinterpret_cast<float4*>(partials + 262144 + (((item_12 * 4 + warp) * 16 + a_6) * 128 + lane * 4)) = _v4;
#else
                            float4 _v4 = make_float4(ph_accum_4[a_8 * 4 + 0], ph_accum_4[a_8 * 4 + 1], ph_accum_4[a_8 * 4 + 2], ph_accum_4[a_8 * 4 + 3]);
                            *reinterpret_cast<float4*>(partials + 1179648 + (((item_12 * 4 + warp) * 16 + a_8) * 128 + lane * 4)) = _v4;
#endif
                        }
                    }
                }
                __threadfence();
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                if (tid == 0) {
#if __CUDA_ARCH__ == 1210
                    uint32_t arrival_4;
#else
                    uint32_t arrival_5;
#endif
                    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
#if __CUDA_ARCH__ == 1210
                        : "=r"(arrival_4) : "l"(&counters[170 + l * 8 + tile_5]), "r"(static_cast<uint32_t>(1)) : "memory");
                    w_last[0] = ((arrival_4 == 1) ? 1 : 0);
#else
                        : "=r"(arrival_5) : "l"(&counters[330 + l * 8 + tile_5]), "r"(static_cast<uint32_t>(4)) : "memory");
                    w_last[0] = ((arrival_5 == 4) ? 1 : 0);
#endif
                }
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                finished_5 = w_last[0];
                if (finished_5 != 0) {
                    __threadfence();
                    #pragma unroll
#if __CUDA_ARCH__ == 1210
                    for (int a_7 = 0; a_7 < 16; a_7++) {
                        if (delta_rows > a_7 % 8 * 8) {
#else
                    for (int a_9 = 0; a_9 < 16; a_9++) {
                        if (delta_rows > a_9 % 8 * 8) {
#endif
                            {
#if __CUDA_ARCH__ == 1210
                                unsigned _v4_87_0;
                                unsigned _v4_87_1;
                                unsigned _v4_87_2;
                                unsigned _v4_87_3;
#else
                                unsigned _v4_89_0;
                                unsigned _v4_89_1;
                                unsigned _v4_89_2;
                                unsigned _v4_89_3;
#endif
                                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
#if __CUDA_ARCH__ == 1210
                                    : "=r"(_v4_87_0), "=r"(_v4_87_1), "=r"(_v4_87_2), "=r"(_v4_87_3) : "l"((const void*)(partials + (262144 + (((tile_5 * 2 * 4 + warp) * 16 + a_7) * 128 + lane * 4)))) : "memory");
                                ph_part_4[0 + 0] = __uint_as_float(_v4_87_0);
                                ph_part_4[0 + 1] = __uint_as_float(_v4_87_1);
                                ph_part_4[0 + 2] = __uint_as_float(_v4_87_2);
                                ph_part_4[0 + 3] = __uint_as_float(_v4_87_3);
#else
                                    : "=r"(_v4_89_0), "=r"(_v4_89_1), "=r"(_v4_89_2), "=r"(_v4_89_3) : "l"((const void*)(partials + (1179648 + (((tile_5 * 5 * 4 + warp) * 16 + a_9) * 128 + lane * 4)))) : "memory");
                                ph_part_4[0 + 0] = __uint_as_float(_v4_89_0);
                                ph_part_4[0 + 1] = __uint_as_float(_v4_89_1);
                                ph_part_4[0 + 2] = __uint_as_float(_v4_89_2);
                                ph_part_4[0 + 3] = __uint_as_float(_v4_89_3);
#endif
                            }
                            #pragma unroll
#if __CUDA_ARCH__ == 1210
                            for (int j_13 = 0; j_13 < 4; j_13++) {
                                ph_accum_4[a_7 * 4 + j_13] = ph_part_4[j_13];
#else
                            for (int j_15 = 0; j_15 < 4; j_15++) {
                                ph_accum_4[a_9 * 4 + j_15] = ph_part_4[j_15];
#endif
                            }
                            #pragma unroll
#if __CUDA_ARCH__ == 1210
                            for (int s_7 = 1; s_7 < 2; s_7++) {
#else
                            for (int s_8 = 1; s_8 < 5; s_8++) {
#endif
                                {
#if __CUDA_ARCH__ == 1210
                                    unsigned _v4_88_0;
                                    unsigned _v4_88_1;
                                    unsigned _v4_88_2;
                                    unsigned _v4_88_3;
#else
                                    unsigned _v4_90_0;
                                    unsigned _v4_90_1;
                                    unsigned _v4_90_2;
                                    unsigned _v4_90_3;
#endif
                                    asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
#if __CUDA_ARCH__ == 1210
                                        : "=r"(_v4_88_0), "=r"(_v4_88_1), "=r"(_v4_88_2), "=r"(_v4_88_3) : "l"((const void*)(partials + (262144 + ((((tile_5 * 2 + s_7) * 4 + warp) * 16 + a_7) * 128 + lane * 4)))) : "memory");
                                    ph_part_4[0 + 0] = __uint_as_float(_v4_88_0);
                                    ph_part_4[0 + 1] = __uint_as_float(_v4_88_1);
                                    ph_part_4[0 + 2] = __uint_as_float(_v4_88_2);
                                    ph_part_4[0 + 3] = __uint_as_float(_v4_88_3);
#else
                                        : "=r"(_v4_90_0), "=r"(_v4_90_1), "=r"(_v4_90_2), "=r"(_v4_90_3) : "l"((const void*)(partials + (1179648 + ((((tile_5 * 5 + s_8) * 4 + warp) * 16 + a_9) * 128 + lane * 4)))) : "memory");
                                    ph_part_4[0 + 0] = __uint_as_float(_v4_90_0);
                                    ph_part_4[0 + 1] = __uint_as_float(_v4_90_1);
                                    ph_part_4[0 + 2] = __uint_as_float(_v4_90_2);
                                    ph_part_4[0 + 3] = __uint_as_float(_v4_90_3);
#endif
                                }
                                #pragma unroll
#if __CUDA_ARCH__ == 1210
                                for (int j_14 = 0; j_14 < 4; j_14++) {
                                    ph_accum_4[a_7 * 4 + j_14] = ph_accum_4[a_7 * 4 + j_14] + ph_part_4[j_14];
#else
                                for (int j_16 = 0; j_16 < 4; j_16++) {
                                    ph_accum_4[a_9 * 4 + j_16] = ph_accum_4[a_9 * 4 + j_16] + ph_part_4[j_16];
#endif
                                }
                            }
                        }
                    }
                }
                if (finished_5 != 0) {
                    #pragma unroll
                    for (int n8_10 = 0; n8_10 < 8; n8_10++) {
                        if (delta_rows > n8_10 * 8) {
                            if (delta_rows > n8_10 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(kd) + ((n8_10 * 8 + (lane & 3) * 2) * 1024 + (tile_5 * 128 + warp * 32 + (lane >> 2)))) = (__half)(ph_accum_4[n8_10 * 4] * s_k);
                            }
                            if (delta_rows > n8_10 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(kd) + ((n8_10 * 8 + (lane & 3) * 2 + 1) * 1024 + (tile_5 * 128 + warp * 32 + (lane >> 2)))) = (__half)(ph_accum_4[n8_10 * 4 + 1] * s_k);
                            }
                            if (delta_rows > n8_10 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(kd) + ((n8_10 * 8 + (lane & 3) * 2) * 1024 + (tile_5 * 128 + warp * 32 + (lane >> 2) + 8))) = (__half)(ph_accum_4[n8_10 * 4 + 2] * s_k);
                            }
                            if (delta_rows > n8_10 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(kd) + ((n8_10 * 8 + (lane & 3) * 2 + 1) * 1024 + (tile_5 * 128 + warp * 32 + (lane >> 2) + 8))) = (__half)(ph_accum_4[n8_10 * 4 + 3] * s_k);
                            }
                        }
                    }
                    #pragma unroll
                    for (int n8_11 = 0; n8_11 < 8; n8_11++) {
                        if (delta_rows > n8_11 * 8) {
                            if (delta_rows > n8_11 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(kd) + ((n8_11 * 8 + (lane & 3) * 2) * 1024 + (tile_5 * 128 + warp * 32 + 16 + (lane >> 2)))) = (__half)(ph_accum_4[(8 + n8_11) * 4] * s_k);
                            }
                            if (delta_rows > n8_11 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(kd) + ((n8_11 * 8 + (lane & 3) * 2 + 1) * 1024 + (tile_5 * 128 + warp * 32 + 16 + (lane >> 2)))) = (__half)(ph_accum_4[(8 + n8_11) * 4 + 1] * s_k);
                            }
                            if (delta_rows > n8_11 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(kd) + ((n8_11 * 8 + (lane & 3) * 2) * 1024 + (tile_5 * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = (__half)(ph_accum_4[(8 + n8_11) * 4 + 2] * s_k);
                            }
                            if (delta_rows > n8_11 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(kd) + ((n8_11 * 8 + (lane & 3) * 2 + 1) * 1024 + (tile_5 * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = (__half)(ph_accum_4[(8 + n8_11) * 4 + 3] * s_k);
                            }
                        }
                    }
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        if (warp == 4) {
            #pragma unroll 1
#if __CUDA_ARCH__ == 1210
            for (int item_13 = cta_2; item_13 < 16; item_13 += G) {
                int load_tile_6 = item_13 / 2;
                int k_first_6 = item_13 % 2 * 10;
#else
            for (int item_13 = cta_2; item_13 < 40; item_13 += G) {
                int load_tile_6 = item_13 / 5;
                int k_first_6 = item_13 % 5 * 4;
#endif
                if (elect_sync()) {
                    #pragma unroll 1
#if __CUDA_ARCH__ == 1210
                    for (int kt_12 = 0; kt_12 < 10; kt_12++) {
#else
                    for (int kt_12 = 0; kt_12 < 4; kt_12++) {
#endif
                        mbarrier_wait_hint(w_empty_addr + (w_load) * 8, _phase_w_empty, 10000000);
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
                        w_load += 1;
                        if (w_load == 3) { w_load = 0; _phase_w_empty ^= 1; }
                    }
                }
            }
        }
        if (warp < 4) {
            alignas(8) float ph_accum_5[64];
            alignas(8) unsigned int ph_a_frag_5[8];
            alignas(8) unsigned int ph_b_frag_5[16];
            alignas(8) unsigned int ph_sfa_5[2];
            alignas(8) unsigned int ph_sfb_5[8];
            alignas(8) float ph_part_5[4];
            #pragma unroll 1
#if __CUDA_ARCH__ == 1210
            for (int item_14 = cta_2; item_14 < 16; item_14 += G) {
                int tile_6 = item_14 / 2;
#else
            for (int item_14 = cta_2; item_14 < 40; item_14 += G) {
                int tile_6 = item_14 / 5;
#endif
                #pragma unroll
                for (int r_6 = 0; r_6 < 64; r_6++) {
                    ph_accum_5[r_6] = 0.0f;
                }
                #pragma unroll 1
#if __CUDA_ARCH__ == 1210
                for (int kt_13 = 0; kt_13 < 10; kt_13++) {
#else
                for (int kt_13 = 0; kt_13 < 4; kt_13++) {
#endif
                    mbarrier_wait_hint(w_full_addr + (w_mma) * 8, _phase_w_full, 10000000);
                    #pragma unroll
                    for (int ks_6 = 0; ks_6 < 4; ks_6++) {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(ph_a_frag_5[0]), "=r"(ph_a_frag_5[1]), "=r"(ph_a_frag_5[2]), "=r"(ph_a_frag_5[3])
                            : "r"(W_addr + w_mma * 16384 + (unsigned int)((warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_6 * 32 + (lane >> 4) * 16 ^ (warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        {
#if __CUDA_ARCH__ == 1210
                            uint32_t _mma_sf_lane_89 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_89 = ((_mma_sf_lane_89 >> 2) + ((_mma_sf_lane_89 & 1u) << 3));
                            uint32_t _mma_sf_addr_89 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)(warp * 32 * 16 + ks_6 * 4)) + _mma_sf_row_89 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_5[0]) : "r"(_mma_sf_addr_89) : "memory");
#else
                            uint32_t _mma_sf_lane_91 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_91 = ((_mma_sf_lane_91 >> 2) + ((_mma_sf_lane_91 & 1u) << 3));
                            uint32_t _mma_sf_addr_91 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)(warp * 32 * 16 + ks_6 * 4)) + _mma_sf_row_91 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_5[0]) : "r"(_mma_sf_addr_91) : "memory");
#endif
                        }
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(ph_a_frag_5[4]), "=r"(ph_a_frag_5[5]), "=r"(ph_a_frag_5[6]), "=r"(ph_a_frag_5[7])
                            : "r"(W_addr + w_mma * 16384 + (unsigned int)((warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_6 * 32 + (lane >> 4) * 16 ^ (warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        {
#if __CUDA_ARCH__ == 1210
                            uint32_t _mma_sf_lane_90 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_90 = ((_mma_sf_lane_90 >> 2) + ((_mma_sf_lane_90 & 1u) << 3));
                            uint32_t _mma_sf_addr_90 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)((warp * 32 + 16) * 16 + ks_6 * 4)) + _mma_sf_row_90 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_5[1]) : "r"(_mma_sf_addr_90) : "memory");
#else
                            uint32_t _mma_sf_lane_92 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_92 = ((_mma_sf_lane_92 >> 2) + ((_mma_sf_lane_92 & 1u) << 3));
                            uint32_t _mma_sf_addr_92 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)((warp * 32 + 16) * 16 + ks_6 * 4)) + _mma_sf_row_92 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_5[1]) : "r"(_mma_sf_addr_92) : "memory");
#endif
                        }
                        if (delta_rows > 0) {
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                : "=r"(ph_b_frag_5[0]), "=r"(ph_b_frag_5[1]), "=r"(ph_b_frag_5[2]), "=r"(ph_b_frag_5[3])
                                : "r"(X_addr + w_mma * 8192 + (unsigned int)(((lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_6 * 32 + (lane >> 3 & 1) * 16 ^ ((lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
                                : "memory");
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_91 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_91 = (_mma_sf_lane_91 >> 2);
                                uint32_t _mma_sf_addr_91 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(ks_6 * 4)) + _mma_sf_row_91 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_5[0]) : "r"(_mma_sf_addr_91) : "memory");
#else
                                uint32_t _mma_sf_lane_93 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_93 = (_mma_sf_lane_93 >> 2);
                                uint32_t _mma_sf_addr_93 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(ks_6 * 4)) + _mma_sf_row_93 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_5[0]) : "r"(_mma_sf_addr_93) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_5[0]), "+f"(ph_accum_5[1]), "+f"(ph_accum_5[2]), "+f"(ph_accum_5[3])
                                : "r"(ph_a_frag_5[0]), "r"(ph_a_frag_5[1]), "r"(ph_a_frag_5[2]), "r"(ph_a_frag_5[3]), "r"(ph_b_frag_5[0]), "r"(ph_b_frag_5[1]), "r"((uint32_t)(ph_sfa_5[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_5[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_5[32]), "+f"(ph_accum_5[(32) + 1]), "+f"(ph_accum_5[(32) + 2]), "+f"(ph_accum_5[(32) + 3])
                                : "r"(ph_a_frag_5[4]), "r"(ph_a_frag_5[(4) + 1]), "r"(ph_a_frag_5[(4) + 2]), "r"(ph_a_frag_5[(4) + 3]), "r"(ph_b_frag_5[0]), "r"(ph_b_frag_5[1]), "r"((uint32_t)(ph_sfa_5[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_5[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_92 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_92 = (_mma_sf_lane_92 >> 2);
                                uint32_t _mma_sf_addr_92 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(128 + ks_6 * 4)) + _mma_sf_row_92 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_5[1]) : "r"(_mma_sf_addr_92) : "memory");
#else
                                uint32_t _mma_sf_lane_94 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_94 = (_mma_sf_lane_94 >> 2);
                                uint32_t _mma_sf_addr_94 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(128 + ks_6 * 4)) + _mma_sf_row_94 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_5[1]) : "r"(_mma_sf_addr_94) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_5[4]), "+f"(ph_accum_5[(4) + 1]), "+f"(ph_accum_5[(4) + 2]), "+f"(ph_accum_5[(4) + 3])
                                : "r"(ph_a_frag_5[0]), "r"(ph_a_frag_5[1]), "r"(ph_a_frag_5[2]), "r"(ph_a_frag_5[3]), "r"(ph_b_frag_5[2]), "r"(ph_b_frag_5[(2) + 1]), "r"((uint32_t)(ph_sfa_5[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_5[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_5[36]), "+f"(ph_accum_5[(36) + 1]), "+f"(ph_accum_5[(36) + 2]), "+f"(ph_accum_5[(36) + 3])
                                : "r"(ph_a_frag_5[4]), "r"(ph_a_frag_5[(4) + 1]), "r"(ph_a_frag_5[(4) + 2]), "r"(ph_a_frag_5[(4) + 3]), "r"(ph_b_frag_5[2]), "r"(ph_b_frag_5[(2) + 1]), "r"((uint32_t)(ph_sfa_5[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_5[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                        }
                        if (delta_rows > 16) {
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                : "=r"(ph_b_frag_5[4]), "=r"(ph_b_frag_5[5]), "=r"(ph_b_frag_5[6]), "=r"(ph_b_frag_5[7])
                                : "r"(X_addr + w_mma * 8192 + (unsigned int)((16 + (lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_6 * 32 + (lane >> 3 & 1) * 16 ^ (16 + (lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
                                : "memory");
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_93 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_93 = (_mma_sf_lane_93 >> 2);
                                uint32_t _mma_sf_addr_93 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(256 + ks_6 * 4)) + _mma_sf_row_93 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_5[2]) : "r"(_mma_sf_addr_93) : "memory");
#else
                                uint32_t _mma_sf_lane_95 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_95 = (_mma_sf_lane_95 >> 2);
                                uint32_t _mma_sf_addr_95 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(256 + ks_6 * 4)) + _mma_sf_row_95 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_5[2]) : "r"(_mma_sf_addr_95) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_5[8]), "+f"(ph_accum_5[(8) + 1]), "+f"(ph_accum_5[(8) + 2]), "+f"(ph_accum_5[(8) + 3])
                                : "r"(ph_a_frag_5[0]), "r"(ph_a_frag_5[1]), "r"(ph_a_frag_5[2]), "r"(ph_a_frag_5[3]), "r"(ph_b_frag_5[4]), "r"(ph_b_frag_5[(4) + 1]), "r"((uint32_t)(ph_sfa_5[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_5[2])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_5[40]), "+f"(ph_accum_5[(40) + 1]), "+f"(ph_accum_5[(40) + 2]), "+f"(ph_accum_5[(40) + 3])
                                : "r"(ph_a_frag_5[4]), "r"(ph_a_frag_5[(4) + 1]), "r"(ph_a_frag_5[(4) + 2]), "r"(ph_a_frag_5[(4) + 3]), "r"(ph_b_frag_5[4]), "r"(ph_b_frag_5[(4) + 1]), "r"((uint32_t)(ph_sfa_5[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_5[2])), "h"((uint16_t)0), "h"((uint16_t)0));
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_94 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_94 = (_mma_sf_lane_94 >> 2);
                                uint32_t _mma_sf_addr_94 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(384 + ks_6 * 4)) + _mma_sf_row_94 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_5[3]) : "r"(_mma_sf_addr_94) : "memory");
#else
                                uint32_t _mma_sf_lane_96 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_96 = (_mma_sf_lane_96 >> 2);
                                uint32_t _mma_sf_addr_96 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(384 + ks_6 * 4)) + _mma_sf_row_96 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_5[3]) : "r"(_mma_sf_addr_96) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_5[12]), "+f"(ph_accum_5[(12) + 1]), "+f"(ph_accum_5[(12) + 2]), "+f"(ph_accum_5[(12) + 3])
                                : "r"(ph_a_frag_5[0]), "r"(ph_a_frag_5[1]), "r"(ph_a_frag_5[2]), "r"(ph_a_frag_5[3]), "r"(ph_b_frag_5[6]), "r"(ph_b_frag_5[(6) + 1]), "r"((uint32_t)(ph_sfa_5[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_5[3])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_5[44]), "+f"(ph_accum_5[(44) + 1]), "+f"(ph_accum_5[(44) + 2]), "+f"(ph_accum_5[(44) + 3])
                                : "r"(ph_a_frag_5[4]), "r"(ph_a_frag_5[(4) + 1]), "r"(ph_a_frag_5[(4) + 2]), "r"(ph_a_frag_5[(4) + 3]), "r"(ph_b_frag_5[6]), "r"(ph_b_frag_5[(6) + 1]), "r"((uint32_t)(ph_sfa_5[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_5[3])), "h"((uint16_t)0), "h"((uint16_t)0));
                        }
                        if (delta_rows > 32) {
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                : "=r"(ph_b_frag_5[8]), "=r"(ph_b_frag_5[9]), "=r"(ph_b_frag_5[10]), "=r"(ph_b_frag_5[11])
                                : "r"(X_addr + w_mma * 8192 + (unsigned int)((32 + (lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_6 * 32 + (lane >> 3 & 1) * 16 ^ (32 + (lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
                                : "memory");
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_95 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_95 = (_mma_sf_lane_95 >> 2);
                                uint32_t _mma_sf_addr_95 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(512 + ks_6 * 4)) + _mma_sf_row_95 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_5[4]) : "r"(_mma_sf_addr_95) : "memory");
#else
                                uint32_t _mma_sf_lane_97 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_97 = (_mma_sf_lane_97 >> 2);
                                uint32_t _mma_sf_addr_97 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(512 + ks_6 * 4)) + _mma_sf_row_97 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_5[4]) : "r"(_mma_sf_addr_97) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_5[16]), "+f"(ph_accum_5[(16) + 1]), "+f"(ph_accum_5[(16) + 2]), "+f"(ph_accum_5[(16) + 3])
                                : "r"(ph_a_frag_5[0]), "r"(ph_a_frag_5[1]), "r"(ph_a_frag_5[2]), "r"(ph_a_frag_5[3]), "r"(ph_b_frag_5[8]), "r"(ph_b_frag_5[(8) + 1]), "r"((uint32_t)(ph_sfa_5[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_5[4])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_5[48]), "+f"(ph_accum_5[(48) + 1]), "+f"(ph_accum_5[(48) + 2]), "+f"(ph_accum_5[(48) + 3])
                                : "r"(ph_a_frag_5[4]), "r"(ph_a_frag_5[(4) + 1]), "r"(ph_a_frag_5[(4) + 2]), "r"(ph_a_frag_5[(4) + 3]), "r"(ph_b_frag_5[8]), "r"(ph_b_frag_5[(8) + 1]), "r"((uint32_t)(ph_sfa_5[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_5[4])), "h"((uint16_t)0), "h"((uint16_t)0));
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_96 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_96 = (_mma_sf_lane_96 >> 2);
                                uint32_t _mma_sf_addr_96 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(640 + ks_6 * 4)) + _mma_sf_row_96 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_5[5]) : "r"(_mma_sf_addr_96) : "memory");
#else
                                uint32_t _mma_sf_lane_98 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_98 = (_mma_sf_lane_98 >> 2);
                                uint32_t _mma_sf_addr_98 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(640 + ks_6 * 4)) + _mma_sf_row_98 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_5[5]) : "r"(_mma_sf_addr_98) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_5[20]), "+f"(ph_accum_5[(20) + 1]), "+f"(ph_accum_5[(20) + 2]), "+f"(ph_accum_5[(20) + 3])
                                : "r"(ph_a_frag_5[0]), "r"(ph_a_frag_5[1]), "r"(ph_a_frag_5[2]), "r"(ph_a_frag_5[3]), "r"(ph_b_frag_5[10]), "r"(ph_b_frag_5[(10) + 1]), "r"((uint32_t)(ph_sfa_5[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_5[5])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_5[52]), "+f"(ph_accum_5[(52) + 1]), "+f"(ph_accum_5[(52) + 2]), "+f"(ph_accum_5[(52) + 3])
                                : "r"(ph_a_frag_5[4]), "r"(ph_a_frag_5[(4) + 1]), "r"(ph_a_frag_5[(4) + 2]), "r"(ph_a_frag_5[(4) + 3]), "r"(ph_b_frag_5[10]), "r"(ph_b_frag_5[(10) + 1]), "r"((uint32_t)(ph_sfa_5[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_5[5])), "h"((uint16_t)0), "h"((uint16_t)0));
                        }
                        if (delta_rows > 48) {
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                : "=r"(ph_b_frag_5[12]), "=r"(ph_b_frag_5[13]), "=r"(ph_b_frag_5[14]), "=r"(ph_b_frag_5[15])
                                : "r"(X_addr + w_mma * 8192 + (unsigned int)((48 + (lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_6 * 32 + (lane >> 3 & 1) * 16 ^ (48 + (lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
                                : "memory");
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_97 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_97 = (_mma_sf_lane_97 >> 2);
                                uint32_t _mma_sf_addr_97 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(768 + ks_6 * 4)) + _mma_sf_row_97 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_5[6]) : "r"(_mma_sf_addr_97) : "memory");
#else
                                uint32_t _mma_sf_lane_99 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_99 = (_mma_sf_lane_99 >> 2);
                                uint32_t _mma_sf_addr_99 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(768 + ks_6 * 4)) + _mma_sf_row_99 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_5[6]) : "r"(_mma_sf_addr_99) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_5[24]), "+f"(ph_accum_5[(24) + 1]), "+f"(ph_accum_5[(24) + 2]), "+f"(ph_accum_5[(24) + 3])
                                : "r"(ph_a_frag_5[0]), "r"(ph_a_frag_5[1]), "r"(ph_a_frag_5[2]), "r"(ph_a_frag_5[3]), "r"(ph_b_frag_5[12]), "r"(ph_b_frag_5[(12) + 1]), "r"((uint32_t)(ph_sfa_5[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_5[6])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_5[56]), "+f"(ph_accum_5[(56) + 1]), "+f"(ph_accum_5[(56) + 2]), "+f"(ph_accum_5[(56) + 3])
                                : "r"(ph_a_frag_5[4]), "r"(ph_a_frag_5[(4) + 1]), "r"(ph_a_frag_5[(4) + 2]), "r"(ph_a_frag_5[(4) + 3]), "r"(ph_b_frag_5[12]), "r"(ph_b_frag_5[(12) + 1]), "r"((uint32_t)(ph_sfa_5[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_5[6])), "h"((uint16_t)0), "h"((uint16_t)0));
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_98 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_98 = (_mma_sf_lane_98 >> 2);
                                uint32_t _mma_sf_addr_98 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(896 + ks_6 * 4)) + _mma_sf_row_98 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_5[7]) : "r"(_mma_sf_addr_98) : "memory");
#else
                                uint32_t _mma_sf_lane_100 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_100 = (_mma_sf_lane_100 >> 2);
                                uint32_t _mma_sf_addr_100 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(896 + ks_6 * 4)) + _mma_sf_row_100 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_5[7]) : "r"(_mma_sf_addr_100) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_5[28]), "+f"(ph_accum_5[(28) + 1]), "+f"(ph_accum_5[(28) + 2]), "+f"(ph_accum_5[(28) + 3])
                                : "r"(ph_a_frag_5[0]), "r"(ph_a_frag_5[1]), "r"(ph_a_frag_5[2]), "r"(ph_a_frag_5[3]), "r"(ph_b_frag_5[14]), "r"(ph_b_frag_5[(14) + 1]), "r"((uint32_t)(ph_sfa_5[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_5[7])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_5[60]), "+f"(ph_accum_5[(60) + 1]), "+f"(ph_accum_5[(60) + 2]), "+f"(ph_accum_5[(60) + 3])
                                : "r"(ph_a_frag_5[4]), "r"(ph_a_frag_5[(4) + 1]), "r"(ph_a_frag_5[(4) + 2]), "r"(ph_a_frag_5[(4) + 3]), "r"(ph_b_frag_5[14]), "r"(ph_b_frag_5[(14) + 1]), "r"((uint32_t)(ph_sfa_5[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_5[7])), "h"((uint16_t)0), "h"((uint16_t)0));
                        }
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        mbarrier_arrive(w_empty_addr + (w_mma) * 8);
                    }
                    w_mma += 1;
                    if (w_mma == 3) { w_mma = 0; _phase_w_full ^= 1; }
                }
                int finished_6 = 1;
                #pragma unroll
#if __CUDA_ARCH__ == 1210
                for (int a_8 = 0; a_8 < 16; a_8++) {
                    if (delta_rows > a_8 % 8 * 8) {
#else
                for (int a_10 = 0; a_10 < 16; a_10++) {
                    if (delta_rows > a_10 % 8 * 8) {
#endif
                        {
#if __CUDA_ARCH__ == 1210
                            float4 _v4 = make_float4(ph_accum_5[a_8 * 4 + 0], ph_accum_5[a_8 * 4 + 1], ph_accum_5[a_8 * 4 + 2], ph_accum_5[a_8 * 4 + 3]);
                            *reinterpret_cast<float4*>(partials + 393216 + (((item_14 * 4 + warp) * 16 + a_8) * 128 + lane * 4)) = _v4;
#else
                            float4 _v4 = make_float4(ph_accum_5[a_10 * 4 + 0], ph_accum_5[a_10 * 4 + 1], ph_accum_5[a_10 * 4 + 2], ph_accum_5[a_10 * 4 + 3]);
                            *reinterpret_cast<float4*>(partials + 1507328 + (((item_14 * 4 + warp) * 16 + a_10) * 128 + lane * 4)) = _v4;
#endif
                        }
                    }
                }
                __threadfence();
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                if (tid == 0) {
#if __CUDA_ARCH__ == 1210
                    uint32_t arrival_5;
#else
                    uint32_t arrival_6;
#endif
                    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
#if __CUDA_ARCH__ == 1210
                        : "=r"(arrival_5) : "l"(&counters[210 + l * 8 + tile_6]), "r"(static_cast<uint32_t>(1)) : "memory");
                    w_last[0] = ((arrival_5 == 1) ? 1 : 0);
#else
                        : "=r"(arrival_6) : "l"(&counters[370 + l * 8 + tile_6]), "r"(static_cast<uint32_t>(4)) : "memory");
                    w_last[0] = ((arrival_6 == 4) ? 1 : 0);
#endif
                }
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                finished_6 = w_last[0];
                if (finished_6 != 0) {
                    __threadfence();
                    #pragma unroll
#if __CUDA_ARCH__ == 1210
                    for (int a_9 = 0; a_9 < 16; a_9++) {
                        if (delta_rows > a_9 % 8 * 8) {
#else
                    for (int a_11 = 0; a_11 < 16; a_11++) {
                        if (delta_rows > a_11 % 8 * 8) {
#endif
                            {
#if __CUDA_ARCH__ == 1210
                                unsigned _v4_99_0;
                                unsigned _v4_99_1;
                                unsigned _v4_99_2;
                                unsigned _v4_99_3;
#else
                                unsigned _v4_101_0;
                                unsigned _v4_101_1;
                                unsigned _v4_101_2;
                                unsigned _v4_101_3;
#endif
                                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
#if __CUDA_ARCH__ == 1210
                                    : "=r"(_v4_99_0), "=r"(_v4_99_1), "=r"(_v4_99_2), "=r"(_v4_99_3) : "l"((const void*)(partials + (393216 + (((tile_6 * 2 * 4 + warp) * 16 + a_9) * 128 + lane * 4)))) : "memory");
                                ph_part_5[0 + 0] = __uint_as_float(_v4_99_0);
                                ph_part_5[0 + 1] = __uint_as_float(_v4_99_1);
                                ph_part_5[0 + 2] = __uint_as_float(_v4_99_2);
                                ph_part_5[0 + 3] = __uint_as_float(_v4_99_3);
#else
                                    : "=r"(_v4_101_0), "=r"(_v4_101_1), "=r"(_v4_101_2), "=r"(_v4_101_3) : "l"((const void*)(partials + (1507328 + (((tile_6 * 5 * 4 + warp) * 16 + a_11) * 128 + lane * 4)))) : "memory");
                                ph_part_5[0 + 0] = __uint_as_float(_v4_101_0);
                                ph_part_5[0 + 1] = __uint_as_float(_v4_101_1);
                                ph_part_5[0 + 2] = __uint_as_float(_v4_101_2);
                                ph_part_5[0 + 3] = __uint_as_float(_v4_101_3);
#endif
                            }
                            #pragma unroll
#if __CUDA_ARCH__ == 1210
                            for (int j_15 = 0; j_15 < 4; j_15++) {
                                ph_accum_5[a_9 * 4 + j_15] = ph_part_5[j_15];
#else
                            for (int j_17 = 0; j_17 < 4; j_17++) {
                                ph_accum_5[a_11 * 4 + j_17] = ph_part_5[j_17];
#endif
                            }
                            #pragma unroll
#if __CUDA_ARCH__ == 1210
                            for (int s_8 = 1; s_8 < 2; s_8++) {
#else
                            for (int s_9 = 1; s_9 < 5; s_9++) {
#endif
                                {
#if __CUDA_ARCH__ == 1210
                                    unsigned _v4_100_0;
                                    unsigned _v4_100_1;
                                    unsigned _v4_100_2;
                                    unsigned _v4_100_3;
#else
                                    unsigned _v4_102_0;
                                    unsigned _v4_102_1;
                                    unsigned _v4_102_2;
                                    unsigned _v4_102_3;
#endif
                                    asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
#if __CUDA_ARCH__ == 1210
                                        : "=r"(_v4_100_0), "=r"(_v4_100_1), "=r"(_v4_100_2), "=r"(_v4_100_3) : "l"((const void*)(partials + (393216 + ((((tile_6 * 2 + s_8) * 4 + warp) * 16 + a_9) * 128 + lane * 4)))) : "memory");
                                    ph_part_5[0 + 0] = __uint_as_float(_v4_100_0);
                                    ph_part_5[0 + 1] = __uint_as_float(_v4_100_1);
                                    ph_part_5[0 + 2] = __uint_as_float(_v4_100_2);
                                    ph_part_5[0 + 3] = __uint_as_float(_v4_100_3);
#else
                                        : "=r"(_v4_102_0), "=r"(_v4_102_1), "=r"(_v4_102_2), "=r"(_v4_102_3) : "l"((const void*)(partials + (1507328 + ((((tile_6 * 5 + s_9) * 4 + warp) * 16 + a_11) * 128 + lane * 4)))) : "memory");
                                    ph_part_5[0 + 0] = __uint_as_float(_v4_102_0);
                                    ph_part_5[0 + 1] = __uint_as_float(_v4_102_1);
                                    ph_part_5[0 + 2] = __uint_as_float(_v4_102_2);
                                    ph_part_5[0 + 3] = __uint_as_float(_v4_102_3);
#endif
                                }
                                #pragma unroll
#if __CUDA_ARCH__ == 1210
                                for (int j_16 = 0; j_16 < 4; j_16++) {
                                    ph_accum_5[a_9 * 4 + j_16] = ph_accum_5[a_9 * 4 + j_16] + ph_part_5[j_16];
#else
                                for (int j_18 = 0; j_18 < 4; j_18++) {
                                    ph_accum_5[a_11 * 4 + j_18] = ph_accum_5[a_11 * 4 + j_18] + ph_part_5[j_18];
#endif
                                }
                            }
                        }
                    }
                }
                if (finished_6 != 0) {
                    #pragma unroll
                    for (int n8_12 = 0; n8_12 < 8; n8_12++) {
                        if (delta_rows > n8_12 * 8) {
                            if (delta_rows > n8_12 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(vd) + ((n8_12 * 8 + (lane & 3) * 2) * 1024 + (tile_6 * 128 + warp * 32 + (lane >> 2)))) = (__half)(ph_accum_5[n8_12 * 4] * s_v);
                            }
                            if (delta_rows > n8_12 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(vd) + ((n8_12 * 8 + (lane & 3) * 2 + 1) * 1024 + (tile_6 * 128 + warp * 32 + (lane >> 2)))) = (__half)(ph_accum_5[n8_12 * 4 + 1] * s_v);
                            }
                            if (delta_rows > n8_12 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(vd) + ((n8_12 * 8 + (lane & 3) * 2) * 1024 + (tile_6 * 128 + warp * 32 + (lane >> 2) + 8))) = (__half)(ph_accum_5[n8_12 * 4 + 2] * s_v);
                            }
                            if (delta_rows > n8_12 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(vd) + ((n8_12 * 8 + (lane & 3) * 2 + 1) * 1024 + (tile_6 * 128 + warp * 32 + (lane >> 2) + 8))) = (__half)(ph_accum_5[n8_12 * 4 + 3] * s_v);
                            }
                        }
                    }
                    #pragma unroll
                    for (int n8_13 = 0; n8_13 < 8; n8_13++) {
                        if (delta_rows > n8_13 * 8) {
                            if (delta_rows > n8_13 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(vd) + ((n8_13 * 8 + (lane & 3) * 2) * 1024 + (tile_6 * 128 + warp * 32 + 16 + (lane >> 2)))) = (__half)(ph_accum_5[(8 + n8_13) * 4] * s_v);
                            }
                            if (delta_rows > n8_13 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(vd) + ((n8_13 * 8 + (lane & 3) * 2 + 1) * 1024 + (tile_6 * 128 + warp * 32 + 16 + (lane >> 2)))) = (__half)(ph_accum_5[(8 + n8_13) * 4 + 1] * s_v);
                            }
                            if (delta_rows > n8_13 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(vd) + ((n8_13 * 8 + (lane & 3) * 2) * 1024 + (tile_6 * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = (__half)(ph_accum_5[(8 + n8_13) * 4 + 2] * s_v);
                            }
                            if (delta_rows > n8_13 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(vd) + ((n8_13 * 8 + (lane & 3) * 2 + 1) * 1024 + (tile_6 * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = (__half)(ph_accum_5[(8 + n8_13) * 4 + 3] * s_v);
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
#if __CUDA_ARCH__ == 1210
            int split_len = ((ring_hi - ring_lo + 5) / 6 + 31) / 32 * 32;
#else
            int split_len = ((ring_hi - ring_lo + 15) / 16 + 31) / 32 * 32;
#endif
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
#if __CUDA_ARCH__ == 1210
            for (int item_15 = bid; item_15 < 48; item_15 += G) {
                int split = item_15 % 6;
                int head = item_15 / 6;
#else
            for (int item_15 = bid; item_15 < 128; item_15 += G) {
                int split = item_15 % 16;
                int head = item_15 / 16;
#endif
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
#if __CUDA_ARCH__ == 1210
                    uint4 _uv4_101 = *reinterpret_cast<const uint4*>(q_norm + l * 64 + chunk_1 * 4);
                    lq_wn[0 + 0] = _uv4_101.x;
                    lq_wn[0 + 1] = _uv4_101.y;
                    lq_wn[0 + 2] = _uv4_101.z;
                    lq_wn[0 + 3] = _uv4_101.w;
#else
                    uint4 _uv4_103 = *reinterpret_cast<const uint4*>(q_norm + l * 64 + chunk_1 * 4);
                    lq_wn[0 + 0] = _uv4_103.x;
                    lq_wn[0 + 1] = _uv4_103.y;
                    lq_wn[0 + 2] = _uv4_103.z;
                    lq_wn[0 + 3] = _uv4_103.w;
#endif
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
#if __CUDA_ARCH__ == 1210
                        uint4 _uv4_102 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(q) + lq_t * 2048 + lq_head * 64 + chunk_1 * 4);
                        lq_words[0 + 0] = _uv4_102.x;
                        lq_words[0 + 1] = _uv4_102.y;
                        lq_words[0 + 2] = _uv4_102.z;
                        lq_words[0 + 3] = _uv4_102.w;
#else
                        uint4 _uv4_104 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(q) + lq_t * 2048 + lq_head * 64 + chunk_1 * 4);
                        lq_words[0 + 0] = _uv4_104.x;
                        lq_words[0 + 1] = _uv4_104.y;
                        lq_words[0 + 2] = _uv4_104.z;
                        lq_words[0 + 3] = _uv4_104.w;
#endif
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
#if __CUDA_ARCH__ == 1210
                        float _shfl_xor_sync_103 = __shfl_xor_sync(0xFFFFFFFF, nr_ss, 8 >> nr_bfly);
                        nr_ss += _shfl_xor_sync_103;
#else
                        float _shfl_xor_sync_105 = __shfl_xor_sync(0xFFFFFFFF, nr_ss, 8 >> nr_bfly);
                        nr_ss += _shfl_xor_sync_105;
#endif
                    }
#if __CUDA_ARCH__ == 1210
                    float _fdiv_104 = __fdiv_rn(nr_ss, 128.0f);
#else
                    float _fdiv_106 = __fdiv_rn(nr_ss, 128.0f);
#endif
                    float nr_rms;
#if __CUDA_ARCH__ == 1210
                    asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(nr_rms) : "f"(_fdiv_104 + 1e-06f));
#else
                    asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(nr_rms) : "f"(_fdiv_106 + 1e-06f));
#endif
                    #pragma unroll
                    for (int nr_j = 0; nr_j < 8; nr_j++) {
#if __CUDA_ARCH__ == 1210
                        float _fdiv_105 = __fdiv_rn(nr_vals[nr_j], nr_rms);
                        nr_vals[nr_j] = _fdiv_105;
#else
                        float _fdiv_107 = __fdiv_rn(nr_vals[nr_j], nr_rms);
                        nr_vals[nr_j] = _fdiv_107;
#endif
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
#if __CUDA_ARCH__ == 1210
                        float _add_107;
                        asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_107) : "f"(mul_f32_rn_noftz(nr_vals[nr_k], nr_rot[nr_k])), "f"(nr_sign * mul_f32_rn_noftz(nr_partner, nr_rot[8 + nr_k])));
                        nr_vals[nr_k] = _add_107;
#else
                        float _add_109;
                        asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_109) : "f"(mul_f32_rn_noftz(nr_vals[nr_k], nr_rot[nr_k])), "f"(nr_sign * mul_f32_rn_noftz(nr_partner, nr_rot[8 + nr_k])));
                        nr_vals[nr_k] = _add_109;
#endif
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
#if __CUDA_ARCH__ == 1210
                                uint4 _uv4_108 = *reinterpret_cast<const uint4*>(k_norm + l * 64 + chunk_1 * 4);
                                fe_wn[0 + 0] = _uv4_108.x;
                                fe_wn[0 + 1] = _uv4_108.y;
                                fe_wn[0 + 2] = _uv4_108.z;
                                fe_wn[0 + 3] = _uv4_108.w;
#else
                                uint4 _uv4_110 = *reinterpret_cast<const uint4*>(k_norm + l * 64 + chunk_1 * 4);
                                fe_wn[0 + 0] = _uv4_110.x;
                                fe_wn[0 + 1] = _uv4_110.y;
                                fe_wn[0 + 2] = _uv4_110.z;
                                fe_wn[0 + 3] = _uv4_110.w;
#endif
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
#if __CUDA_ARCH__ == 1210
                                int _min_109 = ((fe_slot) < (7) ? (fe_slot) : (7));
                                int fe_src_b = _min_109 * 512 + head * 64 + chunk_1 * 4;
                                int _max_111 = ((fe_row) > (0) ? (fe_row) : (0));
                                int _min_110 = ((_max_111) < (15) ? (_max_111) : (15));
                                int fe_src_d = _min_110 * 512 + head * 64 + chunk_1 * 4;
#else
                                int _min_111 = ((fe_slot) < (7) ? (fe_slot) : (7));
                                int fe_src_b = _min_111 * 512 + head * 64 + chunk_1 * 4;
                                int _max_113 = ((fe_row) > (0) ? (fe_row) : (0));
                                int _min_112 = ((_max_113) < (15) ? (_max_113) : (15));
                                int fe_src_d = _min_112 * 512 + head * 64 + chunk_1 * 4;
#endif
                                alignas(8) unsigned int fe_k[4];
                                alignas(8) unsigned int fe_v[4];
                                alignas(8) unsigned int fe_kd[4];
                                alignas(8) unsigned int fe_vd[4];
                                {
#if __CUDA_ARCH__ == 1210
                                    uint4 _uv4_112 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(kb) + fe_src_b);
                                    fe_k[0 + 0] = _uv4_112.x;
                                    fe_k[0 + 1] = _uv4_112.y;
                                    fe_k[0 + 2] = _uv4_112.z;
                                    fe_k[0 + 3] = _uv4_112.w;
#else
                                    uint4 _uv4_114 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(kb) + fe_src_b);
                                    fe_k[0 + 0] = _uv4_114.x;
                                    fe_k[0 + 1] = _uv4_114.y;
                                    fe_k[0 + 2] = _uv4_114.z;
                                    fe_k[0 + 3] = _uv4_114.w;
#endif
                                }
                                {
#if __CUDA_ARCH__ == 1210
                                    uint4 _uv4_113 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(vb) + fe_src_b);
                                    fe_v[0 + 0] = _uv4_113.x;
                                    fe_v[0 + 1] = _uv4_113.y;
                                    fe_v[0 + 2] = _uv4_113.z;
                                    fe_v[0 + 3] = _uv4_113.w;
#else
                                    uint4 _uv4_115 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(vb) + fe_src_b);
                                    fe_v[0 + 0] = _uv4_115.x;
                                    fe_v[0 + 1] = _uv4_115.y;
                                    fe_v[0 + 2] = _uv4_115.z;
                                    fe_v[0 + 3] = _uv4_115.w;
#endif
                                }
                                {
#if __CUDA_ARCH__ == 1210
                                    uint4 _uv4_114 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(kd) + fe_src_d);
                                    fe_kd[0 + 0] = _uv4_114.x;
                                    fe_kd[0 + 1] = _uv4_114.y;
                                    fe_kd[0 + 2] = _uv4_114.z;
                                    fe_kd[0 + 3] = _uv4_114.w;
#else
                                    uint4 _uv4_116 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(kd) + fe_src_d);
                                    fe_kd[0 + 0] = _uv4_116.x;
                                    fe_kd[0 + 1] = _uv4_116.y;
                                    fe_kd[0 + 2] = _uv4_116.z;
                                    fe_kd[0 + 3] = _uv4_116.w;
#endif
                                }
                                {
#if __CUDA_ARCH__ == 1210
                                    uint4 _uv4_115 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(vd) + fe_src_d);
                                    fe_vd[0 + 0] = _uv4_115.x;
                                    fe_vd[0 + 1] = _uv4_115.y;
                                    fe_vd[0 + 2] = _uv4_115.z;
                                    fe_vd[0 + 3] = _uv4_115.w;
#else
                                    uint4 _uv4_117 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(vd) + fe_src_d);
                                    fe_vd[0 + 0] = _uv4_117.x;
                                    fe_vd[0 + 1] = _uv4_117.y;
                                    fe_vd[0 + 2] = _uv4_117.z;
                                    fe_vd[0 + 3] = _uv4_117.w;
#endif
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
#if __CUDA_ARCH__ == 1210
                                    float _shfl_xor_sync_116 = __shfl_xor_sync(0xFFFFFFFF, nr_ss_1, 8 >> nr_bfly_1);
                                    nr_ss_1 += _shfl_xor_sync_116;
#else
                                    float _shfl_xor_sync_118 = __shfl_xor_sync(0xFFFFFFFF, nr_ss_1, 8 >> nr_bfly_1);
                                    nr_ss_1 += _shfl_xor_sync_118;
#endif
                                }
#if __CUDA_ARCH__ == 1210
                                float _fdiv_117 = __fdiv_rn(nr_ss_1, 128.0f);
#else
                                float _fdiv_119 = __fdiv_rn(nr_ss_1, 128.0f);
#endif
                                float nr_rms_1;
#if __CUDA_ARCH__ == 1210
                                asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(nr_rms_1) : "f"(_fdiv_117 + 1e-06f));
#else
                                asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(nr_rms_1) : "f"(_fdiv_119 + 1e-06f));
#endif
                                #pragma unroll
                                for (int nr_j_1 = 0; nr_j_1 < 8; nr_j_1++) {
#if __CUDA_ARCH__ == 1210
                                    float _fdiv_118 = __fdiv_rn(nr_vals_1[nr_j_1], nr_rms_1);
                                    nr_vals_1[nr_j_1] = _fdiv_118;
#else
                                    float _fdiv_120 = __fdiv_rn(nr_vals_1[nr_j_1], nr_rms_1);
                                    nr_vals_1[nr_j_1] = _fdiv_120;
#endif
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
#if __CUDA_ARCH__ == 1210
                                    float _add_120;
                                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_120) : "f"(mul_f32_rn_noftz(nr_vals_1[nr_k_1], nr_rot_1[nr_k_1])), "f"(nr_sign_1 * mul_f32_rn_noftz(nr_partner_1, nr_rot_1[8 + nr_k_1])));
                                    nr_vals_1[nr_k_1] = _add_120;
#else
                                    float _add_122;
                                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_122) : "f"(mul_f32_rn_noftz(nr_vals_1[nr_k_1], nr_rot_1[nr_k_1])), "f"(nr_sign_1 * mul_f32_rn_noftz(nr_partner_1, nr_rot_1[8 + nr_k_1])));
                                    nr_vals_1[nr_k_1] = _add_122;
#endif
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
#if __CUDA_ARCH__ == 1210
                            float _shfl_xor_sync_121 = __shfl_xor_sync(0xFFFFFFFF, row_max[0], 1 << ab_sh);
                            row_max[0] = fmaxf(row_max[0], _shfl_xor_sync_121);
                            float _shfl_xor_sync_122 = __shfl_xor_sync(0xFFFFFFFF, row_max[1], 1 << ab_sh);
                            row_max[1] = fmaxf(row_max[1], _shfl_xor_sync_122);
#else
                            float _shfl_xor_sync_123 = __shfl_xor_sync(0xFFFFFFFF, row_max[0], 1 << ab_sh);
                            row_max[0] = fmaxf(row_max[0], _shfl_xor_sync_123);
                            float _shfl_xor_sync_124 = __shfl_xor_sync(0xFFFFFFFF, row_max[1], 1 << ab_sh);
                            row_max[1] = fmaxf(row_max[1], _shfl_xor_sync_124);
#endif
                        }
                        float ab_m_0 = fmaxf(stat[0], row_max[0] * 0.12751743f);
                        float ab_shift_0 = ((ab_m_0 == -CUDART_INF_F) ? 0.0f : ab_m_0);
#if __CUDA_ARCH__ == 1210
                        float _exp2_123 = approx_exp2(stat[0] - ab_shift_0);
                        rescale[0] = _exp2_123;
#else
                        float _exp2_125 = approx_exp2(stat[0] - ab_shift_0);
                        rescale[0] = _exp2_125;
#endif
                        stat[0] = ab_m_0;
                        float ab_sum_0 = 0.0f;
#if __CUDA_ARCH__ == 1210
                        float _exp2_124 = approx_exp2(__fmaf_rn(scores[0], 0.12751743f, -ab_shift_0));
                        scores[0] = _exp2_124;
#else
                        float _exp2_126 = approx_exp2(__fmaf_rn(scores[0], 0.12751743f, -ab_shift_0));
                        scores[0] = _exp2_126;
#endif
                        ab_sum_0 = ab_sum_0 + scores[0];
#if __CUDA_ARCH__ == 1210
                        float _exp2_125 = approx_exp2(__fmaf_rn(scores[1], 0.12751743f, -ab_shift_0));
                        scores[1] = _exp2_125;
#else
                        float _exp2_127 = approx_exp2(__fmaf_rn(scores[1], 0.12751743f, -ab_shift_0));
                        scores[1] = _exp2_127;
#endif
                        ab_sum_0 = ab_sum_0 + scores[1];
#if __CUDA_ARCH__ == 1210
                        float _exp2_126 = approx_exp2(__fmaf_rn(scores[4], 0.12751743f, -ab_shift_0));
                        scores[4] = _exp2_126;
#else
                        float _exp2_128 = approx_exp2(__fmaf_rn(scores[4], 0.12751743f, -ab_shift_0));
                        scores[4] = _exp2_128;
#endif
                        ab_sum_0 = ab_sum_0 + scores[4];
#if __CUDA_ARCH__ == 1210
                        float _exp2_127 = approx_exp2(__fmaf_rn(scores[5], 0.12751743f, -ab_shift_0));
                        scores[5] = _exp2_127;
#else
                        float _exp2_129 = approx_exp2(__fmaf_rn(scores[5], 0.12751743f, -ab_shift_0));
                        scores[5] = _exp2_129;
#endif
                        ab_sum_0 = ab_sum_0 + scores[5];
#if __CUDA_ARCH__ == 1210
                        float _exp2_128 = approx_exp2(__fmaf_rn(scores[8], 0.12751743f, -ab_shift_0));
                        scores[8] = _exp2_128;
#else
                        float _exp2_130 = approx_exp2(__fmaf_rn(scores[8], 0.12751743f, -ab_shift_0));
                        scores[8] = _exp2_130;
#endif
                        ab_sum_0 = ab_sum_0 + scores[8];
#if __CUDA_ARCH__ == 1210
                        float _exp2_129 = approx_exp2(__fmaf_rn(scores[9], 0.12751743f, -ab_shift_0));
                        scores[9] = _exp2_129;
#else
                        float _exp2_131 = approx_exp2(__fmaf_rn(scores[9], 0.12751743f, -ab_shift_0));
                        scores[9] = _exp2_131;
#endif
                        ab_sum_0 = ab_sum_0 + scores[9];
#if __CUDA_ARCH__ == 1210
                        float _exp2_130 = approx_exp2(__fmaf_rn(scores[12], 0.12751743f, -ab_shift_0));
                        scores[12] = _exp2_130;
#else
                        float _exp2_132 = approx_exp2(__fmaf_rn(scores[12], 0.12751743f, -ab_shift_0));
                        scores[12] = _exp2_132;
#endif
                        ab_sum_0 = ab_sum_0 + scores[12];
#if __CUDA_ARCH__ == 1210
                        float _exp2_131 = approx_exp2(__fmaf_rn(scores[13], 0.12751743f, -ab_shift_0));
                        scores[13] = _exp2_131;
#else
                        float _exp2_133 = approx_exp2(__fmaf_rn(scores[13], 0.12751743f, -ab_shift_0));
                        scores[13] = _exp2_133;
#endif
                        ab_sum_0 = ab_sum_0 + scores[13];
                        stat[1] = __fmaf_rn(stat[1], rescale[0], ab_sum_0);
                        float ab_m_1 = fmaxf(stat[2], row_max[1] * 0.12751743f);
                        float ab_shift_1 = ((ab_m_1 == -CUDART_INF_F) ? 0.0f : ab_m_1);
#if __CUDA_ARCH__ == 1210
                        float _exp2_132 = approx_exp2(stat[2] - ab_shift_1);
                        rescale[1] = _exp2_132;
#else
                        float _exp2_134 = approx_exp2(stat[2] - ab_shift_1);
                        rescale[1] = _exp2_134;
#endif
                        stat[2] = ab_m_1;
                        float ab_sum_1 = 0.0f;
#if __CUDA_ARCH__ == 1210
                        float _exp2_133 = approx_exp2(__fmaf_rn(scores[2], 0.12751743f, -ab_shift_1));
                        scores[2] = _exp2_133;
#else
                        float _exp2_135 = approx_exp2(__fmaf_rn(scores[2], 0.12751743f, -ab_shift_1));
                        scores[2] = _exp2_135;
#endif
                        ab_sum_1 = ab_sum_1 + scores[2];
#if __CUDA_ARCH__ == 1210
                        float _exp2_134 = approx_exp2(__fmaf_rn(scores[3], 0.12751743f, -ab_shift_1));
                        scores[3] = _exp2_134;
#else
                        float _exp2_136 = approx_exp2(__fmaf_rn(scores[3], 0.12751743f, -ab_shift_1));
                        scores[3] = _exp2_136;
#endif
                        ab_sum_1 = ab_sum_1 + scores[3];
#if __CUDA_ARCH__ == 1210
                        float _exp2_135 = approx_exp2(__fmaf_rn(scores[6], 0.12751743f, -ab_shift_1));
                        scores[6] = _exp2_135;
#else
                        float _exp2_137 = approx_exp2(__fmaf_rn(scores[6], 0.12751743f, -ab_shift_1));
                        scores[6] = _exp2_137;
#endif
                        ab_sum_1 = ab_sum_1 + scores[6];
#if __CUDA_ARCH__ == 1210
                        float _exp2_136 = approx_exp2(__fmaf_rn(scores[7], 0.12751743f, -ab_shift_1));
                        scores[7] = _exp2_136;
#else
                        float _exp2_138 = approx_exp2(__fmaf_rn(scores[7], 0.12751743f, -ab_shift_1));
                        scores[7] = _exp2_138;
#endif
                        ab_sum_1 = ab_sum_1 + scores[7];
#if __CUDA_ARCH__ == 1210
                        float _exp2_137 = approx_exp2(__fmaf_rn(scores[10], 0.12751743f, -ab_shift_1));
                        scores[10] = _exp2_137;
#else
                        float _exp2_139 = approx_exp2(__fmaf_rn(scores[10], 0.12751743f, -ab_shift_1));
                        scores[10] = _exp2_139;
#endif
                        ab_sum_1 = ab_sum_1 + scores[10];
#if __CUDA_ARCH__ == 1210
                        float _exp2_138 = approx_exp2(__fmaf_rn(scores[11], 0.12751743f, -ab_shift_1));
                        scores[11] = _exp2_138;
#else
                        float _exp2_140 = approx_exp2(__fmaf_rn(scores[11], 0.12751743f, -ab_shift_1));
                        scores[11] = _exp2_140;
#endif
                        ab_sum_1 = ab_sum_1 + scores[11];
#if __CUDA_ARCH__ == 1210
                        float _exp2_139 = approx_exp2(__fmaf_rn(scores[14], 0.12751743f, -ab_shift_1));
                        scores[14] = _exp2_139;
#else
                        float _exp2_141 = approx_exp2(__fmaf_rn(scores[14], 0.12751743f, -ab_shift_1));
                        scores[14] = _exp2_141;
#endif
                        ab_sum_1 = ab_sum_1 + scores[14];
#if __CUDA_ARCH__ == 1210
                        float _exp2_140 = approx_exp2(__fmaf_rn(scores[15], 0.12751743f, -ab_shift_1));
                        scores[15] = _exp2_140;
#else
                        float _exp2_142 = approx_exp2(__fmaf_rn(scores[15], 0.12751743f, -ab_shift_1));
                        scores[15] = _exp2_142;
#endif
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
#if __CUDA_ARCH__ == 1210
                    float _shfl_xor_sync_141 = __shfl_xor_sync(0xFFFFFFFF, stat[1], 1 << pb_sh);
                    stat[1] = stat[1] + _shfl_xor_sync_141;
                    float _shfl_xor_sync_142 = __shfl_xor_sync(0xFFFFFFFF, stat[3], 1 << pb_sh);
                    stat[3] = stat[3] + _shfl_xor_sync_142;
#else
                    float _shfl_xor_sync_143 = __shfl_xor_sync(0xFFFFFFFF, stat[1], 1 << pb_sh);
                    stat[1] = stat[1] + _shfl_xor_sync_143;
                    float _shfl_xor_sync_144 = __shfl_xor_sync(0xFFFFFFFF, stat[3], 1 << pb_sh);
                    stat[3] = stat[3] + _shfl_xor_sync_144;
#endif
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
#if __CUDA_ARCH__ == 1210
                    uint32_t arrival_6;
#else
                    uint32_t arrival_7;
#endif
                    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
#if __CUDA_ARCH__ == 1210
                        : "=r"(arrival_6) : "l"(&counters[302 + l * 8 + head]), "r"(static_cast<uint32_t>(5)) : "memory");
                    da_last[0] = ((arrival_6 == 5) ? 1 : 0);
#else
                        : "=r"(arrival_7) : "l"(&counters[862 + l * 8 + head]), "r"(static_cast<uint32_t>(15)) : "memory");
                    da_last[0] = ((arrival_7 == 15) ? 1 : 0);
#endif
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
#if __CUDA_ARCH__ == 1210
                                unsigned _v2_143_0;
                                unsigned _v2_143_1;
#else
                                unsigned _v2_145_0;
                                unsigned _v2_145_1;
#endif
                                asm volatile("ld.global.cg.v2.b32 {%0, %1}, [%2];"
#if __CUDA_ARCH__ == 1210
                                    : "=r"(_v2_143_0), "=r"(_v2_143_1) : "l"((const void*)(ml_part + (((mg_s * 8 + head) * 32 + mg_r) * 2))) : "memory");
                                mg_stat[0 + 0] = __uint_as_float(_v2_143_0);
                                mg_stat[0 + 1] = __uint_as_float(_v2_143_1);
#else
                                    : "=r"(_v2_145_0), "=r"(_v2_145_1) : "l"((const void*)(ml_part + (((mg_s * 8 + head) * 32 + mg_r) * 2))) : "memory");
                                mg_stat[0 + 0] = __uint_as_float(_v2_145_0);
                                mg_stat[0 + 1] = __uint_as_float(_v2_145_1);
#endif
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
#if __CUDA_ARCH__ == 1210
                                unsigned _v2_144_0;
                                unsigned _v2_144_1;
#else
                                unsigned _v2_146_0;
                                unsigned _v2_146_1;
#endif
                                asm volatile("ld.global.cg.v2.b32 {%0, %1}, [%2];"
#if __CUDA_ARCH__ == 1210
                                    : "=r"(_v2_144_0), "=r"(_v2_144_1) : "l"((const void*)(ml_part + (mg_src * 2))) : "memory");
                                mg_stat[0 + 0] = __uint_as_float(_v2_144_0);
                                mg_stat[0 + 1] = __uint_as_float(_v2_144_1);
#else
                                    : "=r"(_v2_146_0), "=r"(_v2_146_1) : "l"((const void*)(ml_part + (mg_src * 2))) : "memory");
                                mg_stat[0 + 0] = __uint_as_float(_v2_146_0);
                                mg_stat[0 + 1] = __uint_as_float(_v2_146_1);
#endif
                            }
                            float mg_weight = approx_exp2(mg_stat[0] - mg_top);
                            mg_sum = __fmaf_rn(mg_weight, mg_stat[1], mg_sum);
                            #pragma unroll
                            for (int mg_h = 0; mg_h < 2; mg_h++) {
                                {
#if __CUDA_ARCH__ == 1210
                                    unsigned _v4_145_0;
                                    unsigned _v4_145_1;
                                    unsigned _v4_145_2;
                                    unsigned _v4_145_3;
#else
                                    unsigned _v4_147_0;
                                    unsigned _v4_147_1;
                                    unsigned _v4_147_2;
                                    unsigned _v4_147_3;
#endif
                                    asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
#if __CUDA_ARCH__ == 1210
                                        : "=r"(_v4_145_0), "=r"(_v4_145_1), "=r"(_v4_145_2), "=r"(_v4_145_3) : "l"((const void*)(o_part + (mg_src * 128 + chunk_1 * 8 + 4 * mg_h))) : "memory");
                                    mg_part[4 * mg_h + 0] = __uint_as_float(_v4_145_0);
                                    mg_part[4 * mg_h + 1] = __uint_as_float(_v4_145_1);
                                    mg_part[4 * mg_h + 2] = __uint_as_float(_v4_145_2);
                                    mg_part[4 * mg_h + 3] = __uint_as_float(_v4_145_3);
#else
                                        : "=r"(_v4_147_0), "=r"(_v4_147_1), "=r"(_v4_147_2), "=r"(_v4_147_3) : "l"((const void*)(o_part + (mg_src * 128 + chunk_1 * 8 + 4 * mg_h))) : "memory");
                                    mg_part[4 * mg_h + 0] = __uint_as_float(_v4_147_0);
                                    mg_part[4 * mg_h + 1] = __uint_as_float(_v4_147_1);
                                    mg_part[4 * mg_h + 2] = __uint_as_float(_v4_147_2);
                                    mg_part[4 * mg_h + 3] = __uint_as_float(_v4_147_3);
#endif
                                }
                            }
                            #pragma unroll
                            for (int mg_k = 0; mg_k < 8; mg_k++) {
                                mg_o[mg_k] = __fmaf_rn(mg_weight, mg_part[mg_k], mg_o[mg_k]);
                            }
                        }
                        #pragma unroll
                        for (int mg_g = 0; mg_g < 8; mg_g++) {
#if __CUDA_ARCH__ == 1210
                            float _fdiv_146 = __fdiv_rn(mg_o[mg_g], mg_sum);
                            mg_o[mg_g] = _fdiv_146;
#else
                            float _fdiv_148 = __fdiv_rn(mg_o[mg_g], mg_sum);
                            mg_o[mg_g] = _fdiv_148;
#endif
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
#if __CUDA_ARCH__ == 1210
                        uint4 _uv4_147 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(o) + (blk_2 * 8 + h_16 * 4) + 0);
                        words_2[h_16 * 4 + 0] = _uv4_147.x;
                        words_2[h_16 * 4 + 1] = _uv4_147.y;
                        words_2[h_16 * 4 + 2] = _uv4_147.z;
                        words_2[h_16 * 4 + 3] = _uv4_147.w;
#else
                        uint4 _uv4_149 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(o) + (blk_2 * 8 + h_16 * 4) + 0);
                        words_2[h_16 * 4 + 0] = _uv4_149.x;
                        words_2[h_16 * 4 + 1] = _uv4_149.y;
                        words_2[h_16 * 4 + 2] = _uv4_149.z;
                        words_2[h_16 * 4 + 3] = _uv4_149.w;
#endif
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
#if __CUDA_ARCH__ == 1210
                    float _abs_148;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_148) : "f"(vals_2[i_22]));
                    q_amax_3 = max_noftz(q_amax_3, _abs_148);
#else
                    float _abs_150;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_150) : "f"(vals_2[i_22]));
                    q_amax_3 = max_noftz(q_amax_3, _abs_150);
#endif
                }
                float q_v_3 = __fdiv_rn(q_amax_3, mul_f32_rn_noftz(g_o, 6.0f));
                uint16_t q_sf_pair_3;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_3) : "f"(0.0f), "f"(q_v_3));
                unsigned int q_sf_byte_3 = (unsigned int)q_sf_pair_3 & 255;
#if __CUDA_ARCH__ == 1210
                uint16_t _e4m3x2_decode_150 = (uint16_t)(q_sf_byte_3 & 0xFFu);
                uint32_t _f16x2_decode_150;
                float _fp8_e4m3_decode_149;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_150) : "h"(_e4m3x2_decode_150));
                uint16_t _f16_decode_150 = (uint16_t)_f16x2_decode_150;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_149) : "h"(_f16_decode_150));
#else
                uint16_t _e4m3x2_decode_152 = (uint16_t)(q_sf_byte_3 & 0xFFu);
                uint32_t _f16x2_decode_152;
                float _fp8_e4m3_decode_151;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_152) : "h"(_e4m3x2_decode_152));
                uint16_t _f16_decode_152 = (uint16_t)_f16x2_decode_152;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_151) : "h"(_f16_decode_152));
#endif
                float q_scale_3;
#if __CUDA_ARCH__ == 1210
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_3) : "f"(_fp8_e4m3_decode_149), "f"(g_o));
                float _fdiv_151 = __fdiv_rn(1.0f, q_scale_3);
                float q_rcp_3 = ((q_sf_byte_3 != 0) ? _fdiv_151 : 0.0f);
#else
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_3) : "f"(_fp8_e4m3_decode_151), "f"(g_o));
                float _fdiv_153 = __fdiv_rn(1.0f, q_scale_3);
                float q_rcp_3 = ((q_sf_byte_3 != 0) ? _fdiv_153 : 0.0f);
#endif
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
#if __CUDA_ARCH__ == 1210
            for (int item_16 = bid; item_16 < 40; item_16 += G) {
                int load_tile_7 = item_16;
                int k_first_7 = 0;
#else
            for (int item_16 = bid; item_16 < 80; item_16 += G) {
                int load_tile_7 = item_16 / 2;
                int k_first_7 = item_16 % 2 * 8;
#endif
                if (elect_sync()) {
                    #pragma unroll 1
#if __CUDA_ARCH__ == 1210
                    for (int kt_14 = 0; kt_14 < 16; kt_14++) {
#else
                    for (int kt_14 = 0; kt_14 < 8; kt_14++) {
#endif
                        mbarrier_wait_hint(w_empty_addr + (w_load) * 8, _phase_w_empty, 10000000);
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
                        w_load += 1;
                        if (w_load == 3) { w_load = 0; _phase_w_empty ^= 1; }
                    }
                }
            }
        }
        if (warp < 4) {
            alignas(8) float ph_accum_6[64];
            alignas(8) unsigned int ph_a_frag_6[8];
            alignas(8) unsigned int ph_b_frag_6[16];
            alignas(8) unsigned int ph_sfa_6[2];
            alignas(8) unsigned int ph_sfb_6[8];
            alignas(8) float ph_part_6[4];
            #pragma unroll 1
#if __CUDA_ARCH__ == 1210
            for (int item_17 = bid; item_17 < 40; item_17 += G) {
                int tile_7 = item_17;
#else
            for (int item_17 = bid; item_17 < 80; item_17 += G) {
                int tile_7 = item_17 / 2;
#endif
                #pragma unroll
                for (int r_7 = 0; r_7 < 64; r_7++) {
                    ph_accum_6[r_7] = 0.0f;
                }
                #pragma unroll 1
#if __CUDA_ARCH__ == 1210
                for (int kt_15 = 0; kt_15 < 16; kt_15++) {
#else
                for (int kt_15 = 0; kt_15 < 8; kt_15++) {
#endif
                    mbarrier_wait_hint(w_full_addr + (w_mma) * 8, _phase_w_full, 10000000);
                    #pragma unroll
                    for (int ks_7 = 0; ks_7 < 4; ks_7++) {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(ph_a_frag_6[0]), "=r"(ph_a_frag_6[1]), "=r"(ph_a_frag_6[2]), "=r"(ph_a_frag_6[3])
                            : "r"(W_addr + w_mma * 16384 + (unsigned int)((warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_7 * 32 + (lane >> 4) * 16 ^ (warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        {
#if __CUDA_ARCH__ == 1210
                            uint32_t _mma_sf_lane_152 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_152 = ((_mma_sf_lane_152 >> 2) + ((_mma_sf_lane_152 & 1u) << 3));
                            uint32_t _mma_sf_addr_152 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)(warp * 32 * 16 + ks_7 * 4)) + _mma_sf_row_152 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_6[0]) : "r"(_mma_sf_addr_152) : "memory");
#else
                            uint32_t _mma_sf_lane_154 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_154 = ((_mma_sf_lane_154 >> 2) + ((_mma_sf_lane_154 & 1u) << 3));
                            uint32_t _mma_sf_addr_154 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)(warp * 32 * 16 + ks_7 * 4)) + _mma_sf_row_154 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_6[0]) : "r"(_mma_sf_addr_154) : "memory");
#endif
                        }
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(ph_a_frag_6[4]), "=r"(ph_a_frag_6[5]), "=r"(ph_a_frag_6[6]), "=r"(ph_a_frag_6[7])
                            : "r"(W_addr + w_mma * 16384 + (unsigned int)((warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_7 * 32 + (lane >> 4) * 16 ^ (warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        {
#if __CUDA_ARCH__ == 1210
                            uint32_t _mma_sf_lane_153 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_153 = ((_mma_sf_lane_153 >> 2) + ((_mma_sf_lane_153 & 1u) << 3));
                            uint32_t _mma_sf_addr_153 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)((warp * 32 + 16) * 16 + ks_7 * 4)) + _mma_sf_row_153 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_6[1]) : "r"(_mma_sf_addr_153) : "memory");
#else
                            uint32_t _mma_sf_lane_155 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_155 = ((_mma_sf_lane_155 >> 2) + ((_mma_sf_lane_155 & 1u) << 3));
                            uint32_t _mma_sf_addr_155 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)((warp * 32 + 16) * 16 + ks_7 * 4)) + _mma_sf_row_155 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_6[1]) : "r"(_mma_sf_addr_155) : "memory");
#endif
                        }
                        {
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                : "=r"(ph_b_frag_6[0]), "=r"(ph_b_frag_6[1]), "=r"(ph_b_frag_6[2]), "=r"(ph_b_frag_6[3])
                                : "r"(X_addr + w_mma * 8192 + (unsigned int)(((lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_7 * 32 + (lane >> 3 & 1) * 16 ^ ((lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
                                : "memory");
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_154 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_154 = (_mma_sf_lane_154 >> 2);
                                uint32_t _mma_sf_addr_154 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(ks_7 * 4)) + _mma_sf_row_154 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_6[0]) : "r"(_mma_sf_addr_154) : "memory");
#else
                                uint32_t _mma_sf_lane_156 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_156 = (_mma_sf_lane_156 >> 2);
                                uint32_t _mma_sf_addr_156 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(ks_7 * 4)) + _mma_sf_row_156 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_6[0]) : "r"(_mma_sf_addr_156) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_6[0]), "+f"(ph_accum_6[1]), "+f"(ph_accum_6[2]), "+f"(ph_accum_6[3])
                                : "r"(ph_a_frag_6[0]), "r"(ph_a_frag_6[1]), "r"(ph_a_frag_6[2]), "r"(ph_a_frag_6[3]), "r"(ph_b_frag_6[0]), "r"(ph_b_frag_6[1]), "r"((uint32_t)(ph_sfa_6[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_6[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_6[32]), "+f"(ph_accum_6[(32) + 1]), "+f"(ph_accum_6[(32) + 2]), "+f"(ph_accum_6[(32) + 3])
                                : "r"(ph_a_frag_6[4]), "r"(ph_a_frag_6[(4) + 1]), "r"(ph_a_frag_6[(4) + 2]), "r"(ph_a_frag_6[(4) + 3]), "r"(ph_b_frag_6[0]), "r"(ph_b_frag_6[1]), "r"((uint32_t)(ph_sfa_6[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_6[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_155 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_155 = (_mma_sf_lane_155 >> 2);
                                uint32_t _mma_sf_addr_155 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(128 + ks_7 * 4)) + _mma_sf_row_155 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_6[1]) : "r"(_mma_sf_addr_155) : "memory");
#else
                                uint32_t _mma_sf_lane_157 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_157 = (_mma_sf_lane_157 >> 2);
                                uint32_t _mma_sf_addr_157 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(128 + ks_7 * 4)) + _mma_sf_row_157 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_6[1]) : "r"(_mma_sf_addr_157) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_6[4]), "+f"(ph_accum_6[(4) + 1]), "+f"(ph_accum_6[(4) + 2]), "+f"(ph_accum_6[(4) + 3])
                                : "r"(ph_a_frag_6[0]), "r"(ph_a_frag_6[1]), "r"(ph_a_frag_6[2]), "r"(ph_a_frag_6[3]), "r"(ph_b_frag_6[2]), "r"(ph_b_frag_6[(2) + 1]), "r"((uint32_t)(ph_sfa_6[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_6[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_6[36]), "+f"(ph_accum_6[(36) + 1]), "+f"(ph_accum_6[(36) + 2]), "+f"(ph_accum_6[(36) + 3])
                                : "r"(ph_a_frag_6[4]), "r"(ph_a_frag_6[(4) + 1]), "r"(ph_a_frag_6[(4) + 2]), "r"(ph_a_frag_6[(4) + 3]), "r"(ph_b_frag_6[2]), "r"(ph_b_frag_6[(2) + 1]), "r"((uint32_t)(ph_sfa_6[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_6[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                        }
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        mbarrier_arrive(w_empty_addr + (w_mma) * 8);
                    }
                    w_mma += 1;
                    if (w_mma == 3) { w_mma = 0; _phase_w_full ^= 1; }
                }
                int finished_8 = 1;
#if __CUDA_ARCH__ == 1210
#else
                #pragma unroll
                for (int a_12 = 0; a_12 < 16; a_12++) {
                    if (8 > a_12 % 8 * 8) {
                        {
                            float4 _v4 = make_float4(ph_accum_6[a_12 * 4 + 0], ph_accum_6[a_12 * 4 + 1], ph_accum_6[a_12 * 4 + 2], ph_accum_6[a_12 * 4 + 3]);
                            *reinterpret_cast<float4*>(partials + ((item_17 * 4 + warp) * 16 + a_12) * 128 + lane * 4) = _v4;
                        }
                    }
                }
                __threadfence();
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                if (tid == 0) {
                    uint32_t arrival_8;
                    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
                        : "=r"(arrival_8) : "l"(&counters[410 + l * 40 + tile_7]), "r"(static_cast<uint32_t>(1)) : "memory");
                    w_last[0] = ((arrival_8 == 1) ? 1 : 0);
                }
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                finished_8 = w_last[0];
                if (finished_8 != 0) {
                    __threadfence();
                    #pragma unroll
                    for (int a_13 = 0; a_13 < 16; a_13++) {
                        if (8 > a_13 % 8 * 8) {
                            {
                                unsigned _v4_158_0;
                                unsigned _v4_158_1;
                                unsigned _v4_158_2;
                                unsigned _v4_158_3;
                                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                    : "=r"(_v4_158_0), "=r"(_v4_158_1), "=r"(_v4_158_2), "=r"(_v4_158_3) : "l"((const void*)(partials + (((tile_7 * 2 * 4 + warp) * 16 + a_13) * 128 + lane * 4))) : "memory");
                                ph_part_6[0 + 0] = __uint_as_float(_v4_158_0);
                                ph_part_6[0 + 1] = __uint_as_float(_v4_158_1);
                                ph_part_6[0 + 2] = __uint_as_float(_v4_158_2);
                                ph_part_6[0 + 3] = __uint_as_float(_v4_158_3);
                            }
                            #pragma unroll
                            for (int j_19 = 0; j_19 < 4; j_19++) {
                                ph_accum_6[a_13 * 4 + j_19] = ph_part_6[j_19];
                            }
                            #pragma unroll
                            for (int s_10 = 1; s_10 < 2; s_10++) {
                                {
                                    unsigned _v4_159_0;
                                    unsigned _v4_159_1;
                                    unsigned _v4_159_2;
                                    unsigned _v4_159_3;
                                    asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                        : "=r"(_v4_159_0), "=r"(_v4_159_1), "=r"(_v4_159_2), "=r"(_v4_159_3) : "l"((const void*)(partials + ((((tile_7 * 2 + s_10) * 4 + warp) * 16 + a_13) * 128 + lane * 4))) : "memory");
                                    ph_part_6[0 + 0] = __uint_as_float(_v4_159_0);
                                    ph_part_6[0 + 1] = __uint_as_float(_v4_159_1);
                                    ph_part_6[0 + 2] = __uint_as_float(_v4_159_2);
                                    ph_part_6[0 + 3] = __uint_as_float(_v4_159_3);
                                }
                                #pragma unroll
                                for (int j_20 = 0; j_20 < 4; j_20++) {
                                    ph_accum_6[a_13 * 4 + j_20] = ph_accum_6[a_13 * 4 + j_20] + ph_part_6[j_20];
                                }
                            }
                        }
                    }
                }
#endif
                if (finished_8 != 0) {
                    #pragma unroll
                    for (int n8_14 = 0; n8_14 < 8; n8_14++) {
                        if (8 > n8_14 * 8) {
                            if (8 > n8_14 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(ao) + ((n8_14 * 8 + (lane & 3) * 2) * 5120 + (tile_7 * 128 + warp * 32 + (lane >> 2)))) = (__half)(ph_accum_6[n8_14 * 4] * s_o);
                            }
                            if (8 > n8_14 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(ao) + ((n8_14 * 8 + (lane & 3) * 2 + 1) * 5120 + (tile_7 * 128 + warp * 32 + (lane >> 2)))) = (__half)(ph_accum_6[n8_14 * 4 + 1] * s_o);
                            }
                            if (8 > n8_14 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(ao) + ((n8_14 * 8 + (lane & 3) * 2) * 5120 + (tile_7 * 128 + warp * 32 + (lane >> 2) + 8))) = (__half)(ph_accum_6[n8_14 * 4 + 2] * s_o);
                            }
                            if (8 > n8_14 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(ao) + ((n8_14 * 8 + (lane & 3) * 2 + 1) * 5120 + (tile_7 * 128 + warp * 32 + (lane >> 2) + 8))) = (__half)(ph_accum_6[n8_14 * 4 + 3] * s_o);
                            }
                        }
                    }
                    #pragma unroll
                    for (int n8_15 = 0; n8_15 < 8; n8_15++) {
                        if (8 > n8_15 * 8) {
                            if (8 > n8_15 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(ao) + ((n8_15 * 8 + (lane & 3) * 2) * 5120 + (tile_7 * 128 + warp * 32 + 16 + (lane >> 2)))) = (__half)(ph_accum_6[(8 + n8_15) * 4] * s_o);
                            }
                            if (8 > n8_15 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(ao) + ((n8_15 * 8 + (lane & 3) * 2 + 1) * 5120 + (tile_7 * 128 + warp * 32 + 16 + (lane >> 2)))) = (__half)(ph_accum_6[(8 + n8_15) * 4 + 1] * s_o);
                            }
                            if (8 > n8_15 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(ao) + ((n8_15 * 8 + (lane & 3) * 2) * 5120 + (tile_7 * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = (__half)(ph_accum_6[(8 + n8_15) * 4 + 2] * s_o);
                            }
                            if (8 > n8_15 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(ao) + ((n8_15 * 8 + (lane & 3) * 2 + 1) * 5120 + (tile_7 * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = (__half)(ph_accum_6[(8 + n8_15) * 4 + 3] * s_o);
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
            for (int item_18 = bid; item_18 < 40; item_18 += G) {
                int row_3 = item_18 / 5;
                int chunk_2 = item_18 % 5 * 128 + tid;
#if __CUDA_ARCH__ == 1210
                alignas(8) float s_9[8];
#else
                alignas(8) float s_11[8];
#endif
                #pragma unroll
                for (int i_24 = 0; i_24 < 8; i_24++) {
#if __CUDA_ARCH__ == 1210
                    s_9[i_24] = 0.0f;
#else
                    s_11[i_24] = 0.0f;
#endif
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
#if __CUDA_ARCH__ == 1210
                            uint4 _uv4_156 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(ao) + ((row_3 - cs_tap_1) * 2560 + chunk_2 * 4) + 0);
                            cs_xw_1[0 + 0] = _uv4_156.x;
                            cs_xw_1[0 + 1] = _uv4_156.y;
                            cs_xw_1[0 + 2] = _uv4_156.z;
                            cs_xw_1[0 + 3] = _uv4_156.w;
#else
                            uint4 _uv4_160 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(ao) + ((row_3 - cs_tap_1) * 2560 + chunk_2 * 4) + 0);
                            cs_xw_1[0 + 0] = _uv4_160.x;
                            cs_xw_1[0 + 1] = _uv4_160.y;
                            cs_xw_1[0 + 2] = _uv4_160.z;
                            cs_xw_1[0 + 3] = _uv4_160.w;
#endif
                        }
                        {
#if __CUDA_ARCH__ == 1210
                            uint4 _uv4_157 = *reinterpret_cast<const uint4*>(attn_base + l * 10240 + ((2 + cs_tap_1) * 2560 + chunk_2 * 4) + 0);
                            cs_bw_1[0 + 0] = _uv4_157.x;
                            cs_bw_1[0 + 1] = _uv4_157.y;
                            cs_bw_1[0 + 2] = _uv4_157.z;
                            cs_bw_1[0 + 3] = _uv4_157.w;
#else
                            uint4 _uv4_161 = *reinterpret_cast<const uint4*>(attn_base + l * 10240 + ((2 + cs_tap_1) * 2560 + chunk_2 * 4) + 0);
                            cs_bw_1[0 + 0] = _uv4_161.x;
                            cs_bw_1[0 + 1] = _uv4_161.y;
                            cs_bw_1[0 + 2] = _uv4_161.z;
                            cs_bw_1[0 + 3] = _uv4_161.w;
#endif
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
#if __CUDA_ARCH__ == 1210
                            float _add_158;
                            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_158) : "f"(cs_bv_1[cs_i_1]), "f"(cs_coef_1));
                            s_9[cs_i_1] = __fmaf_rn(_add_158, cs_xv_1[cs_i_1], s_9[cs_i_1]);
#else
                            float _add_162;
                            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_162) : "f"(cs_bv_1[cs_i_1]), "f"(cs_coef_1));
                            s_11[cs_i_1] = __fmaf_rn(_add_162, cs_xv_1[cs_i_1], s_11[cs_i_1]);
#endif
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
#if __CUDA_ARCH__ == 1210
                    float _add_160;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_160) : "f"(s_9[i_25]), "f"(h_17[i_25]));
                    h_17[i_25] = _add_160;
#else
                    float _add_164;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_164) : "f"(s_11[i_25]), "f"(h_17[i_25]));
                    h_17[i_25] = _add_164;
#endif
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
#if __CUDA_ARCH__ == 1210
                uint4 _uv4_161 = *reinterpret_cast<const uint4*>(norm_post + l * 2560 + (tid * 8 + h_18 * 4) + 0);
                ww_1[h_18 * 4 + 0] = _uv4_161.x;
                ww_1[h_18 * 4 + 1] = _uv4_161.y;
                ww_1[h_18 * 4 + 2] = _uv4_161.z;
                ww_1[h_18 * 4 + 3] = _uv4_161.w;
#else
                uint4 _uv4_165 = *reinterpret_cast<const uint4*>(norm_post + l * 2560 + (tid * 8 + h_18 * 4) + 0);
                ww_1[h_18 * 4 + 0] = _uv4_165.x;
                ww_1[h_18 * 4 + 1] = _uv4_165.y;
                ww_1[h_18 * 4 + 2] = _uv4_165.z;
                ww_1[h_18 * 4 + 3] = _uv4_165.w;
#endif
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
#if __CUDA_ARCH__ == 1210
                    uint4 _uv4_162 = *reinterpret_cast<const uint4*>(norm_post + l * 2560 + ((tid + 256) * 8 + h_19 * 4) + 0);
                    ww_1[h_19 * 4 + 0] = _uv4_162.x;
                    ww_1[h_19 * 4 + 1] = _uv4_162.y;
                    ww_1[h_19 * 4 + 2] = _uv4_162.z;
                    ww_1[h_19 * 4 + 3] = _uv4_162.w;
#else
                    uint4 _uv4_166 = *reinterpret_cast<const uint4*>(norm_post + l * 2560 + ((tid + 256) * 8 + h_19 * 4) + 0);
                    ww_1[h_19 * 4 + 0] = _uv4_166.x;
                    ww_1[h_19 * 4 + 1] = _uv4_166.y;
                    ww_1[h_19 * 4 + 2] = _uv4_166.z;
                    ww_1[h_19 * 4 + 3] = _uv4_166.w;
#endif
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
#if __CUDA_ARCH__ == 1210
                float _shfl_xor_sync_165 = __shfl_xor_sync(0xFFFFFFFF, total_2, 16 >> step_2);
                total_2 += _shfl_xor_sync_165;
#else
                float _shfl_xor_sync_169 = __shfl_xor_sync(0xFFFFFFFF, total_2, 16 >> step_2);
                total_2 += _shfl_xor_sync_169;
#endif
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
#if __CUDA_ARCH__ == 1210
            float _fdiv_166 = __fdiv_rn(row_sum_2, 5120.0f);
#else
            float _fdiv_170 = __fdiv_rn(row_sum_2, 5120.0f);
#endif
            float rms_2;
#if __CUDA_ARCH__ == 1210
            asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(rms_2) : "f"(_fdiv_166 + 1e-06f));
#else
            asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(rms_2) : "f"(_fdiv_170 + 1e-06f));
#endif
            alignas(8) float nv_2[16];
            #pragma unroll
            for (int i_28 = 0; i_28 < 16; i_28++) {
#if __CUDA_ARCH__ == 1210
                float _fdiv_167 = __fdiv_rn(xv_2[i_28], rms_2);
                nv_2[i_28] = _fdiv_167;
#else
                float _fdiv_171 = __fdiv_rn(xv_2[i_28], rms_2);
                nv_2[i_28] = _fdiv_171;
#endif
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
#if __CUDA_ARCH__ == 1210
                    auto _gst_168 = a_w + (at_3 + h_22 * 4);
                    __builtin_assume(__isGlobal(_gst_168));
                    reinterpret_cast<int4*>(_gst_168)[0] = reinterpret_cast<int4*>(yw_2 + (h_22 * 4))[0];
#else
                    auto _gst_172 = a_w + (at_3 + h_22 * 4);
                    __builtin_assume(__isGlobal(_gst_172));
                    reinterpret_cast<int4*>(_gst_172)[0] = reinterpret_cast<int4*>(yw_2 + (h_22 * 4))[0];
#endif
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
#if __CUDA_ARCH__ == 1210
                float _abs_169;
                asm("abs.f32 %0, %1;" : "=f"(_abs_169) : "f"(qv_1[i_30]));
                q_amax_4 = max_noftz(q_amax_4, _abs_169);
#else
                float _abs_173;
                asm("abs.f32 %0, %1;" : "=f"(_abs_173) : "f"(qv_1[i_30]));
                q_amax_4 = max_noftz(q_amax_4, _abs_173);
#endif
            }
            float q_v_4 = __fdiv_rn(q_amax_4, mul_f32_rn_noftz(g_1, 6.0f));
            uint16_t q_sf_pair_4;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_4) : "f"(0.0f), "f"(q_v_4));
            unsigned int q_sf_byte_4 = (unsigned int)q_sf_pair_4 & 255;
#if __CUDA_ARCH__ == 1210
            uint16_t _e4m3x2_decode_171 = (uint16_t)(q_sf_byte_4 & 0xFFu);
            uint32_t _f16x2_decode_171;
            float _fp8_e4m3_decode_170;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_171) : "h"(_e4m3x2_decode_171));
            uint16_t _f16_decode_171 = (uint16_t)_f16x2_decode_171;
            asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_170) : "h"(_f16_decode_171));
#else
            uint16_t _e4m3x2_decode_175 = (uint16_t)(q_sf_byte_4 & 0xFFu);
            uint32_t _f16x2_decode_175;
            float _fp8_e4m3_decode_174;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_175) : "h"(_e4m3x2_decode_175));
            uint16_t _f16_decode_175 = (uint16_t)_f16x2_decode_175;
            asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_174) : "h"(_f16_decode_175));
#endif
            float q_scale_4;
#if __CUDA_ARCH__ == 1210
            asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_4) : "f"(_fp8_e4m3_decode_170), "f"(g_1));
            float _fdiv_172 = __fdiv_rn(1.0f, q_scale_4);
            float q_rcp_4 = ((q_sf_byte_4 != 0) ? _fdiv_172 : 0.0f);
#else
            asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_4) : "f"(_fp8_e4m3_decode_174), "f"(g_1));
            float _fdiv_176 = __fdiv_rn(1.0f, q_scale_4);
            float q_rcp_4 = ((q_sf_byte_4 != 0) ? _fdiv_176 : 0.0f);
#endif
            #pragma unroll
            for (int i_31 = 0; i_31 < 16; i_31++) {
                qv_1[i_31] = mul_f32_rn_noftz(qv_1[i_31], q_rcp_4);
            }
            alignas(8) unsigned int q_codes_4[2];
            asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_4[0]) : "f"(qv_1[0]), "f"(qv_1[1]), "f"(qv_1[2]), "f"(qv_1[3]), "f"(qv_1[4]), "f"(qv_1[5]), "f"(qv_1[6]), "f"(qv_1[7]));
            asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_4[1]) : "f"(qv_1[8]), "f"(qv_1[9]), "f"(qv_1[10]), "f"(qv_1[11]), "f"(qv_1[12]), "f"(qv_1[13]), "f"(qv_1[14]), "f"(qv_1[15]));
            {
#if __CUDA_ARCH__ == 1210
                auto _gst_173 = xa_w + (row_4 * 320 + tid) * 2;
                __builtin_assume(__isGlobal(_gst_173));
                reinterpret_cast<int2*>(_gst_173)[0] = reinterpret_cast<int2*>(q_codes_4)[0];
#else
                auto _gst_177 = xa_w + (row_4 * 320 + tid) * 2;
                __builtin_assume(__isGlobal(_gst_177));
                reinterpret_cast<int2*>(_gst_177)[0] = reinterpret_cast<int2*>(q_codes_4)[0];
#endif
            }
            *(reinterpret_cast<unsigned char*>(sxa + (row_4 * 320 + tid)) + (0)) = (unsigned char)(q_sf_byte_4);
            if (tid < 64) {
                alignas(8) float nv_2_1[16];
                #pragma unroll
                for (int i_32 = 0; i_32 < 16; i_32++) {
#if __CUDA_ARCH__ == 1210
                    float _fdiv_174 = __fdiv_rn(xv_hi_2[i_32], rms_2);
                    nv_2_1[i_32] = _fdiv_174;
#else
                    float _fdiv_178 = __fdiv_rn(xv_hi_2[i_32], rms_2);
                    nv_2_1[i_32] = _fdiv_178;
#endif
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
#if __CUDA_ARCH__ == 1210
                        auto _gst_175 = a_w + (at_3 + 2048 + h_23 * 4);
                        __builtin_assume(__isGlobal(_gst_175));
                        reinterpret_cast<int4*>(_gst_175)[0] = reinterpret_cast<int4*>(yw_2_1 + (h_23 * 4))[0];
#else
                        auto _gst_179 = a_w + (at_3 + 2048 + h_23 * 4);
                        __builtin_assume(__isGlobal(_gst_179));
                        reinterpret_cast<int4*>(_gst_179)[0] = reinterpret_cast<int4*>(yw_2_1 + (h_23 * 4))[0];
#endif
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
#if __CUDA_ARCH__ == 1210
                    float _abs_176;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_176) : "f"(qv_1_1[i_34]));
                    q_amax_1_1 = max_noftz(q_amax_1_1, _abs_176);
#else
                    float _abs_180;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_180) : "f"(qv_1_1[i_34]));
                    q_amax_1_1 = max_noftz(q_amax_1_1, _abs_180);
#endif
                }
                float q_v_1_1 = __fdiv_rn(q_amax_1_1, mul_f32_rn_noftz(g_1_1, 6.0f));
                uint16_t q_sf_pair_1_1;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_1_1) : "f"(0.0f), "f"(q_v_1_1));
                unsigned int q_sf_byte_1_1 = (unsigned int)q_sf_pair_1_1 & 255;
#if __CUDA_ARCH__ == 1210
                uint16_t _e4m3x2_decode_178 = (uint16_t)(q_sf_byte_1_1 & 0xFFu);
                uint32_t _f16x2_decode_178;
                float _fp8_e4m3_decode_177;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_178) : "h"(_e4m3x2_decode_178));
                uint16_t _f16_decode_178 = (uint16_t)_f16x2_decode_178;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_177) : "h"(_f16_decode_178));
#else
                uint16_t _e4m3x2_decode_182 = (uint16_t)(q_sf_byte_1_1 & 0xFFu);
                uint32_t _f16x2_decode_182;
                float _fp8_e4m3_decode_181;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_182) : "h"(_e4m3x2_decode_182));
                uint16_t _f16_decode_182 = (uint16_t)_f16x2_decode_182;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_181) : "h"(_f16_decode_182));
#endif
                float q_scale_1_1;
#if __CUDA_ARCH__ == 1210
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_1_1) : "f"(_fp8_e4m3_decode_177), "f"(g_1_1));
                float _fdiv_179 = __fdiv_rn(1.0f, q_scale_1_1);
                float q_rcp_1_1 = ((q_sf_byte_1_1 != 0) ? _fdiv_179 : 0.0f);
#else
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_1_1) : "f"(_fp8_e4m3_decode_181), "f"(g_1_1));
                float _fdiv_183 = __fdiv_rn(1.0f, q_scale_1_1);
                float q_rcp_1_1 = ((q_sf_byte_1_1 != 0) ? _fdiv_183 : 0.0f);
#endif
                #pragma unroll
                for (int i_35 = 0; i_35 < 16; i_35++) {
                    qv_1_1[i_35] = mul_f32_rn_noftz(qv_1_1[i_35], q_rcp_1_1);
                }
                alignas(8) unsigned int q_codes_1_1[2];
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_1_1[0]) : "f"(qv_1_1[0]), "f"(qv_1_1[1]), "f"(qv_1_1[2]), "f"(qv_1_1[3]), "f"(qv_1_1[4]), "f"(qv_1_1[5]), "f"(qv_1_1[6]), "f"(qv_1_1[7]));
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_1_1[1]) : "f"(qv_1_1[8]), "f"(qv_1_1[9]), "f"(qv_1_1[10]), "f"(qv_1_1[11]), "f"(qv_1_1[12]), "f"(qv_1_1[13]), "f"(qv_1_1[14]), "f"(qv_1_1[15]));
                {
#if __CUDA_ARCH__ == 1210
                    auto _gst_180 = xa_w + (row_4 * 320 + (tid + 256)) * 2;
                    __builtin_assume(__isGlobal(_gst_180));
                    reinterpret_cast<int2*>(_gst_180)[0] = reinterpret_cast<int2*>(q_codes_1_1)[0];
#else
                    auto _gst_184 = xa_w + (row_4 * 320 + (tid + 256)) * 2;
                    __builtin_assume(__isGlobal(_gst_184));
                    reinterpret_cast<int2*>(_gst_184)[0] = reinterpret_cast<int2*>(q_codes_1_1)[0];
#endif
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
#if __CUDA_ARCH__ == 1210
            for (int item_19 = bid; item_19 < 20; item_19 += G) {
                int load_tile_8 = item_19 / 2;
                int k_first_8 = item_19 % 2 * 10;
#else
            for (int item_19 = bid; item_19 < 50; item_19 += G) {
                int load_tile_8 = item_19 / 5;
                int k_first_8 = item_19 % 5 * 4;
#endif
                if (elect_sync()) {
                    #pragma unroll 1
#if __CUDA_ARCH__ == 1210
                    for (int kt_16 = 0; kt_16 < 10; kt_16++) {
#else
                    for (int kt_16 = 0; kt_16 < 4; kt_16++) {
#endif
                        mbarrier_wait_hint(w_empty_addr + (w_load) * 8, _phase_w_empty, 10000000);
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
                        w_load += 1;
                        if (w_load == 3) { w_load = 0; _phase_w_empty ^= 1; }
                    }
                }
            }
        }
        if (warp < 4) {
            alignas(8) float ph_accum_7[64];
            alignas(8) unsigned int ph_a_frag_7[8];
            alignas(8) unsigned int ph_b_frag_7[16];
            alignas(8) unsigned int ph_sfa_7[2];
            alignas(8) unsigned int ph_sfb_7[8];
            alignas(8) float ph_part_7[4];
            #pragma unroll 1
#if __CUDA_ARCH__ == 1210
            for (int item_20 = bid; item_20 < 20; item_20 += G) {
                int tile_8 = item_20 / 2;
#else
            for (int item_20 = bid; item_20 < 50; item_20 += G) {
                int tile_8 = item_20 / 5;
#endif
                #pragma unroll
                for (int r_8 = 0; r_8 < 64; r_8++) {
                    ph_accum_7[r_8] = 0.0f;
                }
                #pragma unroll 1
#if __CUDA_ARCH__ == 1210
                for (int kt_17 = 0; kt_17 < 10; kt_17++) {
#else
                for (int kt_17 = 0; kt_17 < 4; kt_17++) {
#endif
                    mbarrier_wait_hint(w_full_addr + (w_mma) * 8, _phase_w_full, 10000000);
                    #pragma unroll
                    for (int ks_8 = 0; ks_8 < 4; ks_8++) {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(ph_a_frag_7[0]), "=r"(ph_a_frag_7[1]), "=r"(ph_a_frag_7[2]), "=r"(ph_a_frag_7[3])
                            : "r"(W_addr + w_mma * 16384 + (unsigned int)((warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_8 * 32 + (lane >> 4) * 16 ^ (warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        {
#if __CUDA_ARCH__ == 1210
                            uint32_t _mma_sf_lane_181 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_181 = ((_mma_sf_lane_181 >> 2) + ((_mma_sf_lane_181 & 1u) << 3));
                            uint32_t _mma_sf_addr_181 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)(warp * 32 * 16 + ks_8 * 4)) + _mma_sf_row_181 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_7[0]) : "r"(_mma_sf_addr_181) : "memory");
#else
                            uint32_t _mma_sf_lane_185 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_185 = ((_mma_sf_lane_185 >> 2) + ((_mma_sf_lane_185 & 1u) << 3));
                            uint32_t _mma_sf_addr_185 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)(warp * 32 * 16 + ks_8 * 4)) + _mma_sf_row_185 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_7[0]) : "r"(_mma_sf_addr_185) : "memory");
#endif
                        }
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(ph_a_frag_7[4]), "=r"(ph_a_frag_7[5]), "=r"(ph_a_frag_7[6]), "=r"(ph_a_frag_7[7])
                            : "r"(W_addr + w_mma * 16384 + (unsigned int)((warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_8 * 32 + (lane >> 4) * 16 ^ (warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        {
#if __CUDA_ARCH__ == 1210
                            uint32_t _mma_sf_lane_182 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_182 = ((_mma_sf_lane_182 >> 2) + ((_mma_sf_lane_182 & 1u) << 3));
                            uint32_t _mma_sf_addr_182 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)((warp * 32 + 16) * 16 + ks_8 * 4)) + _mma_sf_row_182 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_7[1]) : "r"(_mma_sf_addr_182) : "memory");
#else
                            uint32_t _mma_sf_lane_186 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_186 = ((_mma_sf_lane_186 >> 2) + ((_mma_sf_lane_186 & 1u) << 3));
                            uint32_t _mma_sf_addr_186 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)((warp * 32 + 16) * 16 + ks_8 * 4)) + _mma_sf_row_186 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_7[1]) : "r"(_mma_sf_addr_186) : "memory");
#endif
                        }
                        {
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                : "=r"(ph_b_frag_7[0]), "=r"(ph_b_frag_7[1]), "=r"(ph_b_frag_7[2]), "=r"(ph_b_frag_7[3])
                                : "r"(X_addr + w_mma * 8192 + (unsigned int)(((lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_8 * 32 + (lane >> 3 & 1) * 16 ^ ((lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
                                : "memory");
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_183 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_183 = (_mma_sf_lane_183 >> 2);
                                uint32_t _mma_sf_addr_183 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(ks_8 * 4)) + _mma_sf_row_183 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_7[0]) : "r"(_mma_sf_addr_183) : "memory");
#else
                                uint32_t _mma_sf_lane_187 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_187 = (_mma_sf_lane_187 >> 2);
                                uint32_t _mma_sf_addr_187 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(ks_8 * 4)) + _mma_sf_row_187 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_7[0]) : "r"(_mma_sf_addr_187) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_7[0]), "+f"(ph_accum_7[1]), "+f"(ph_accum_7[2]), "+f"(ph_accum_7[3])
                                : "r"(ph_a_frag_7[0]), "r"(ph_a_frag_7[1]), "r"(ph_a_frag_7[2]), "r"(ph_a_frag_7[3]), "r"(ph_b_frag_7[0]), "r"(ph_b_frag_7[1]), "r"((uint32_t)(ph_sfa_7[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_7[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_7[32]), "+f"(ph_accum_7[(32) + 1]), "+f"(ph_accum_7[(32) + 2]), "+f"(ph_accum_7[(32) + 3])
                                : "r"(ph_a_frag_7[4]), "r"(ph_a_frag_7[(4) + 1]), "r"(ph_a_frag_7[(4) + 2]), "r"(ph_a_frag_7[(4) + 3]), "r"(ph_b_frag_7[0]), "r"(ph_b_frag_7[1]), "r"((uint32_t)(ph_sfa_7[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_7[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_184 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_184 = (_mma_sf_lane_184 >> 2);
                                uint32_t _mma_sf_addr_184 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(128 + ks_8 * 4)) + _mma_sf_row_184 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_7[1]) : "r"(_mma_sf_addr_184) : "memory");
#else
                                uint32_t _mma_sf_lane_188 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_188 = (_mma_sf_lane_188 >> 2);
                                uint32_t _mma_sf_addr_188 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(128 + ks_8 * 4)) + _mma_sf_row_188 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_7[1]) : "r"(_mma_sf_addr_188) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_7[4]), "+f"(ph_accum_7[(4) + 1]), "+f"(ph_accum_7[(4) + 2]), "+f"(ph_accum_7[(4) + 3])
                                : "r"(ph_a_frag_7[0]), "r"(ph_a_frag_7[1]), "r"(ph_a_frag_7[2]), "r"(ph_a_frag_7[3]), "r"(ph_b_frag_7[2]), "r"(ph_b_frag_7[(2) + 1]), "r"((uint32_t)(ph_sfa_7[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_7[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_7[36]), "+f"(ph_accum_7[(36) + 1]), "+f"(ph_accum_7[(36) + 2]), "+f"(ph_accum_7[(36) + 3])
                                : "r"(ph_a_frag_7[4]), "r"(ph_a_frag_7[(4) + 1]), "r"(ph_a_frag_7[(4) + 2]), "r"(ph_a_frag_7[(4) + 3]), "r"(ph_b_frag_7[2]), "r"(ph_b_frag_7[(2) + 1]), "r"((uint32_t)(ph_sfa_7[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_7[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                        }
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        mbarrier_arrive(w_empty_addr + (w_mma) * 8);
                    }
                    w_mma += 1;
                    if (w_mma == 3) { w_mma = 0; _phase_w_full ^= 1; }
                }
                int finished_9 = 1;
                #pragma unroll
#if __CUDA_ARCH__ == 1210
                for (int a_10 = 0; a_10 < 16; a_10++) {
                    if (8 > a_10 % 8 * 8) {
#else
                for (int a_14 = 0; a_14 < 16; a_14++) {
                    if (8 > a_14 % 8 * 8) {
#endif
                        {
#if __CUDA_ARCH__ == 1210
                            float4 _v4 = make_float4(ph_accum_7[a_10 * 4 + 0], ph_accum_7[a_10 * 4 + 1], ph_accum_7[a_10 * 4 + 2], ph_accum_7[a_10 * 4 + 3]);
                            *reinterpret_cast<float4*>(partials + ((item_20 * 4 + warp) * 16 + a_10) * 128 + lane * 4) = _v4;
#else
                            float4 _v4 = make_float4(ph_accum_7[a_14 * 4 + 0], ph_accum_7[a_14 * 4 + 1], ph_accum_7[a_14 * 4 + 2], ph_accum_7[a_14 * 4 + 3]);
                            *reinterpret_cast<float4*>(partials + ((item_20 * 4 + warp) * 16 + a_14) * 128 + lane * 4) = _v4;
#endif
                        }
                    }
                }
                __threadfence();
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                if (tid == 0) {
#if __CUDA_ARCH__ == 1210
                    uint32_t arrival_7;
#else
                    uint32_t arrival_9;
#endif
                    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
#if __CUDA_ARCH__ == 1210
                        : "=r"(arrival_7) : "l"(&counters[250 + l * 10 + tile_8]), "r"(static_cast<uint32_t>(1)) : "memory");
                    w_last[0] = ((arrival_7 == 1) ? 1 : 0);
#else
                        : "=r"(arrival_9) : "l"(&counters[610 + l * 10 + tile_8]), "r"(static_cast<uint32_t>(4)) : "memory");
                    w_last[0] = ((arrival_9 == 4) ? 1 : 0);
#endif
                }
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                finished_9 = w_last[0];
                if (finished_9 != 0) {
                    __threadfence();
                    #pragma unroll
#if __CUDA_ARCH__ == 1210
                    for (int a_11 = 0; a_11 < 16; a_11++) {
                        if (8 > a_11 % 8 * 8) {
#else
                    for (int a_15 = 0; a_15 < 16; a_15++) {
                        if (8 > a_15 % 8 * 8) {
#endif
                            {
#if __CUDA_ARCH__ == 1210
                                unsigned _v4_185_0;
                                unsigned _v4_185_1;
                                unsigned _v4_185_2;
                                unsigned _v4_185_3;
#else
                                unsigned _v4_189_0;
                                unsigned _v4_189_1;
                                unsigned _v4_189_2;
                                unsigned _v4_189_3;
#endif
                                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
#if __CUDA_ARCH__ == 1210
                                    : "=r"(_v4_185_0), "=r"(_v4_185_1), "=r"(_v4_185_2), "=r"(_v4_185_3) : "l"((const void*)(partials + (((tile_8 * 2 * 4 + warp) * 16 + a_11) * 128 + lane * 4))) : "memory");
                                ph_part_7[0 + 0] = __uint_as_float(_v4_185_0);
                                ph_part_7[0 + 1] = __uint_as_float(_v4_185_1);
                                ph_part_7[0 + 2] = __uint_as_float(_v4_185_2);
                                ph_part_7[0 + 3] = __uint_as_float(_v4_185_3);
#else
                                    : "=r"(_v4_189_0), "=r"(_v4_189_1), "=r"(_v4_189_2), "=r"(_v4_189_3) : "l"((const void*)(partials + (((tile_8 * 5 * 4 + warp) * 16 + a_15) * 128 + lane * 4))) : "memory");
                                ph_part_7[0 + 0] = __uint_as_float(_v4_189_0);
                                ph_part_7[0 + 1] = __uint_as_float(_v4_189_1);
                                ph_part_7[0 + 2] = __uint_as_float(_v4_189_2);
                                ph_part_7[0 + 3] = __uint_as_float(_v4_189_3);
#endif
                            }
                            #pragma unroll
#if __CUDA_ARCH__ == 1210
                            for (int j_17 = 0; j_17 < 4; j_17++) {
                                ph_accum_7[a_11 * 4 + j_17] = ph_part_7[j_17];
#else
                            for (int j_21 = 0; j_21 < 4; j_21++) {
                                ph_accum_7[a_15 * 4 + j_21] = ph_part_7[j_21];
#endif
                            }
                            #pragma unroll
#if __CUDA_ARCH__ == 1210
                            for (int s_10 = 1; s_10 < 2; s_10++) {
#else
                            for (int s_12 = 1; s_12 < 5; s_12++) {
#endif
                                {
#if __CUDA_ARCH__ == 1210
                                    unsigned _v4_186_0;
                                    unsigned _v4_186_1;
                                    unsigned _v4_186_2;
                                    unsigned _v4_186_3;
#else
                                    unsigned _v4_190_0;
                                    unsigned _v4_190_1;
                                    unsigned _v4_190_2;
                                    unsigned _v4_190_3;
#endif
                                    asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
#if __CUDA_ARCH__ == 1210
                                        : "=r"(_v4_186_0), "=r"(_v4_186_1), "=r"(_v4_186_2), "=r"(_v4_186_3) : "l"((const void*)(partials + ((((tile_8 * 2 + s_10) * 4 + warp) * 16 + a_11) * 128 + lane * 4))) : "memory");
                                    ph_part_7[0 + 0] = __uint_as_float(_v4_186_0);
                                    ph_part_7[0 + 1] = __uint_as_float(_v4_186_1);
                                    ph_part_7[0 + 2] = __uint_as_float(_v4_186_2);
                                    ph_part_7[0 + 3] = __uint_as_float(_v4_186_3);
#else
                                        : "=r"(_v4_190_0), "=r"(_v4_190_1), "=r"(_v4_190_2), "=r"(_v4_190_3) : "l"((const void*)(partials + ((((tile_8 * 5 + s_12) * 4 + warp) * 16 + a_15) * 128 + lane * 4))) : "memory");
                                    ph_part_7[0 + 0] = __uint_as_float(_v4_190_0);
                                    ph_part_7[0 + 1] = __uint_as_float(_v4_190_1);
                                    ph_part_7[0 + 2] = __uint_as_float(_v4_190_2);
                                    ph_part_7[0 + 3] = __uint_as_float(_v4_190_3);
#endif
                                }
                                #pragma unroll
#if __CUDA_ARCH__ == 1210
                                for (int j_18 = 0; j_18 < 4; j_18++) {
                                    ph_accum_7[a_11 * 4 + j_18] = ph_accum_7[a_11 * 4 + j_18] + ph_part_7[j_18];
#else
                                for (int j_22 = 0; j_22 < 4; j_22++) {
                                    ph_accum_7[a_15 * 4 + j_22] = ph_accum_7[a_15 * 4 + j_22] + ph_part_7[j_22];
#endif
                                }
                            }
                        }
                    }
                }
                if (finished_9 != 0) {
                    #pragma unroll
                    for (int n8_16 = 0; n8_16 < 8; n8_16++) {
                        if (8 > n8_16 * 8) {
                            if (8 > n8_16 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(c) + ((n8_16 * 8 + (lane & 3) * 2) * 1280 + (tile_8 * 128 + warp * 32 + (lane >> 2)))) = (__half)(ph_accum_7[n8_16 * 4] * s_mkp);
                            }
                            if (8 > n8_16 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(c) + ((n8_16 * 8 + (lane & 3) * 2 + 1) * 1280 + (tile_8 * 128 + warp * 32 + (lane >> 2)))) = (__half)(ph_accum_7[n8_16 * 4 + 1] * s_mkp);
                            }
                            if (8 > n8_16 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(c) + ((n8_16 * 8 + (lane & 3) * 2) * 1280 + (tile_8 * 128 + warp * 32 + (lane >> 2) + 8))) = (__half)(ph_accum_7[n8_16 * 4 + 2] * s_mkp);
                            }
                            if (8 > n8_16 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(c) + ((n8_16 * 8 + (lane & 3) * 2 + 1) * 1280 + (tile_8 * 128 + warp * 32 + (lane >> 2) + 8))) = (__half)(ph_accum_7[n8_16 * 4 + 3] * s_mkp);
                            }
                        }
                    }
                    #pragma unroll
                    for (int n8_17 = 0; n8_17 < 8; n8_17++) {
                        if (8 > n8_17 * 8) {
                            if (8 > n8_17 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(c) + ((n8_17 * 8 + (lane & 3) * 2) * 1280 + (tile_8 * 128 + warp * 32 + 16 + (lane >> 2)))) = (__half)(ph_accum_7[(8 + n8_17) * 4] * s_mkp);
                            }
                            if (8 > n8_17 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(c) + ((n8_17 * 8 + (lane & 3) * 2 + 1) * 1280 + (tile_8 * 128 + warp * 32 + 16 + (lane >> 2)))) = (__half)(ph_accum_7[(8 + n8_17) * 4 + 1] * s_mkp);
                            }
                            if (8 > n8_17 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(c) + ((n8_17 * 8 + (lane & 3) * 2) * 1280 + (tile_8 * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = (__half)(ph_accum_7[(8 + n8_17) * 4 + 2] * s_mkp);
                            }
                            if (8 > n8_17 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(c) + ((n8_17 * 8 + (lane & 3) * 2 + 1) * 1280 + (tile_8 * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = (__half)(ph_accum_7[(8 + n8_17) * 4 + 3] * s_mkp);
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
            for (int item_21 = bid; item_21 < 40; item_21 += G) {
                int row_5 = item_21 / 5;
                int chunk_3 = item_21 % 5 * 128 + tid;
#if __CUDA_ARCH__ == 1210
                alignas(8) float s_11[8];
#else
                alignas(8) float s_13[8];
#endif
                #pragma unroll
                for (int i_36 = 0; i_36 < 8; i_36++) {
#if __CUDA_ARCH__ == 1210
                    s_11[i_36] = 0.0f;
#else
                    s_13[i_36] = 0.0f;
#endif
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
#if __CUDA_ARCH__ == 1210
                            uint4 _uv4_187 = *reinterpret_cast<const uint4*>(a_w + ((row_5 - cs_tap_2) * 2560 + chunk_3 * 4) + 0);
                            cs_xw_2[0 + 0] = _uv4_187.x;
                            cs_xw_2[0 + 1] = _uv4_187.y;
                            cs_xw_2[0 + 2] = _uv4_187.z;
                            cs_xw_2[0 + 3] = _uv4_187.w;
#else
                            uint4 _uv4_191 = *reinterpret_cast<const uint4*>(a_w + ((row_5 - cs_tap_2) * 2560 + chunk_3 * 4) + 0);
                            cs_xw_2[0 + 0] = _uv4_191.x;
                            cs_xw_2[0 + 1] = _uv4_191.y;
                            cs_xw_2[0 + 2] = _uv4_191.z;
                            cs_xw_2[0 + 3] = _uv4_191.w;
#endif
                        }
                        {
#if __CUDA_ARCH__ == 1210
                            uint4 _uv4_188 = *reinterpret_cast<const uint4*>(mlp_base + l * 10240 + (cs_tap_2 * 2560 + chunk_3 * 4) + 0);
                            cs_bw_2[0 + 0] = _uv4_188.x;
                            cs_bw_2[0 + 1] = _uv4_188.y;
                            cs_bw_2[0 + 2] = _uv4_188.z;
                            cs_bw_2[0 + 3] = _uv4_188.w;
#else
                            uint4 _uv4_192 = *reinterpret_cast<const uint4*>(mlp_base + l * 10240 + (cs_tap_2 * 2560 + chunk_3 * 4) + 0);
                            cs_bw_2[0 + 0] = _uv4_192.x;
                            cs_bw_2[0 + 1] = _uv4_192.y;
                            cs_bw_2[0 + 2] = _uv4_192.z;
                            cs_bw_2[0 + 3] = _uv4_192.w;
#endif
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
#if __CUDA_ARCH__ == 1210
                            float _add_189;
                            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_189) : "f"(cs_bv_2[cs_i_2]), "f"(cs_coef_2));
                            s_11[cs_i_2] = __fmaf_rn(_add_189, cs_xv_2[cs_i_2], s_11[cs_i_2]);
#else
                            float _add_193;
                            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_193) : "f"(cs_bv_2[cs_i_2]), "f"(cs_coef_2));
                            s_13[cs_i_2] = __fmaf_rn(_add_193, cs_xv_2[cs_i_2], s_13[cs_i_2]);
#endif
                        }
                    }
                }
                #pragma unroll
                for (int i_37 = 0; i_37 < 8; i_37++) {
#if __CUDA_ARCH__ == 1210
                    float _min_190;
                    asm("min.f32 %0, %1, %2;" : "=f"(_min_190) : "f"(max_noftz(s_11[i_37], -65504.0f)), "f"(65504.0f));
                    s_11[i_37] = _min_190;
#else
                    float _min_194;
                    asm("min.f32 %0, %1, %2;" : "=f"(_min_194) : "f"(max_noftz(s_13[i_37], -65504.0f)), "f"(65504.0f));
                    s_13[i_37] = _min_194;
#endif
                }
                alignas(8) unsigned int out_words_1[4];
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
#if __CUDA_ARCH__ == 1210
                    __half2 _h2 = __float22half2_rn(make_float2(s_11[_lp*2 + 0], s_11[_lp*2+1 + 0]));
#else
                    __half2 _h2 = __float22half2_rn(make_float2(s_13[_lp*2 + 0], s_13[_lp*2+1 + 0]));
#endif
                    out_words_1[_lp] = *(uint32_t*)&_h2;
                }
                {
#if __CUDA_ARCH__ == 1210
                    auto _gst_191 = a2_w + (row_5 * 2560 + chunk_3 * 4);
                    __builtin_assume(__isGlobal(_gst_191));
                    reinterpret_cast<int4*>(_gst_191)[0] = reinterpret_cast<int4*>(out_words_1)[0];
#else
                    auto _gst_195 = a2_w + (row_5 * 2560 + chunk_3 * 4);
                    __builtin_assume(__isGlobal(_gst_195));
                    reinterpret_cast<int4*>(_gst_195)[0] = reinterpret_cast<int4*>(out_words_1)[0];
#endif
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
#if __CUDA_ARCH__ == 1210
                        uint4 _uv4_192 = *reinterpret_cast<const uint4*>(a2_w + (blk_3 * 8 + h_24 * 4) + 0);
                        words_3[h_24 * 4 + 0] = _uv4_192.x;
                        words_3[h_24 * 4 + 1] = _uv4_192.y;
                        words_3[h_24 * 4 + 2] = _uv4_192.z;
                        words_3[h_24 * 4 + 3] = _uv4_192.w;
#else
                        uint4 _uv4_196 = *reinterpret_cast<const uint4*>(a2_w + (blk_3 * 8 + h_24 * 4) + 0);
                        words_3[h_24 * 4 + 0] = _uv4_196.x;
                        words_3[h_24 * 4 + 1] = _uv4_196.y;
                        words_3[h_24 * 4 + 2] = _uv4_196.z;
                        words_3[h_24 * 4 + 3] = _uv4_196.w;
#endif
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
#if __CUDA_ARCH__ == 1210
                    float _abs_193;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_193) : "f"(vals_3[i_38]));
                    q_amax_5 = max_noftz(q_amax_5, _abs_193);
#else
                    float _abs_197;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_197) : "f"(vals_3[i_38]));
                    q_amax_5 = max_noftz(q_amax_5, _abs_197);
#endif
                }
                float q_v_5 = __fdiv_rn(q_amax_5, mul_f32_rn_noftz(qm_g, 6.0f));
                uint16_t q_sf_pair_5;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_5) : "f"(0.0f), "f"(q_v_5));
                unsigned int q_sf_byte_5 = (unsigned int)q_sf_pair_5 & 255;
#if __CUDA_ARCH__ == 1210
                uint16_t _e4m3x2_decode_195 = (uint16_t)(q_sf_byte_5 & 0xFFu);
                uint32_t _f16x2_decode_195;
                float _fp8_e4m3_decode_194;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_195) : "h"(_e4m3x2_decode_195));
                uint16_t _f16_decode_195 = (uint16_t)_f16x2_decode_195;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_194) : "h"(_f16_decode_195));
#else
                uint16_t _e4m3x2_decode_199 = (uint16_t)(q_sf_byte_5 & 0xFFu);
                uint32_t _f16x2_decode_199;
                float _fp8_e4m3_decode_198;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_199) : "h"(_e4m3x2_decode_199));
                uint16_t _f16_decode_199 = (uint16_t)_f16x2_decode_199;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_198) : "h"(_f16_decode_199));
#endif
                float q_scale_5;
#if __CUDA_ARCH__ == 1210
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_5) : "f"(_fp8_e4m3_decode_194), "f"(qm_g));
                float _fdiv_196 = __fdiv_rn(1.0f, q_scale_5);
                float q_rcp_5 = ((q_sf_byte_5 != 0) ? _fdiv_196 : 0.0f);
#else
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_5) : "f"(_fp8_e4m3_decode_198), "f"(qm_g));
                float _fdiv_200 = __fdiv_rn(1.0f, q_scale_5);
                float q_rcp_5 = ((q_sf_byte_5 != 0) ? _fdiv_200 : 0.0f);
#endif
                #pragma unroll
                for (int i_39 = 0; i_39 < 16; i_39++) {
                    vals_3[i_39] = mul_f32_rn_noftz(vals_3[i_39], q_rcp_5);
                }
                alignas(8) unsigned int q_codes_5[2];
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_5[0]) : "f"(vals_3[0]), "f"(vals_3[1]), "f"(vals_3[2]), "f"(vals_3[3]), "f"(vals_3[4]), "f"(vals_3[5]), "f"(vals_3[6]), "f"(vals_3[7]));
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_5[1]) : "f"(vals_3[8]), "f"(vals_3[9]), "f"(vals_3[10]), "f"(vals_3[11]), "f"(vals_3[12]), "f"(vals_3[13]), "f"(vals_3[14]), "f"(vals_3[15]));
                {
#if __CUDA_ARCH__ == 1210
                    auto _gst_197 = xq_w + qm_v * 40960 + blk_3 * 2;
                    __builtin_assume(__isGlobal(_gst_197));
                    reinterpret_cast<int2*>(_gst_197)[0] = reinterpret_cast<int2*>(q_codes_5)[0];
#else
                    auto _gst_201 = xq_w + qm_v * 40960 + blk_3 * 2;
                    __builtin_assume(__isGlobal(_gst_201));
                    reinterpret_cast<int2*>(_gst_201)[0] = reinterpret_cast<int2*>(q_codes_5)[0];
#endif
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
            for (int item_22 = bid; item_22 < 136; item_22 += G) {
                int load_tile_9 = item_22;
                int k_first_9 = 0;
                if (elect_sync()) {
                    #pragma unroll 1
                    for (int kt_18 = 0; kt_18 < 20; kt_18++) {
                        mbarrier_wait_hint(w_empty_addr + (w_load) * 8, _phase_w_empty, 10000000);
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
                        w_load += 1;
                        if (w_load == 3) { w_load = 0; _phase_w_empty ^= 1; }
                    }
                }
            }
        }
        if (warp < 4) {
            alignas(8) float ph_accum_8[64];
            alignas(8) unsigned int ph_a_frag_8[8];
            alignas(8) unsigned int ph_b_frag_8[16];
            alignas(8) unsigned int ph_sfa_8[2];
            alignas(8) unsigned int ph_sfb_8[8];
            alignas(8) float ph_part_8[4];
            #pragma unroll 1
            for (int item_23 = bid; item_23 < 136; item_23 += G) {
                int tile_9 = item_23;
                #pragma unroll
                for (int r_9 = 0; r_9 < 64; r_9++) {
                    ph_accum_8[r_9] = 0.0f;
                }
                #pragma unroll 1
                for (int kt_19 = 0; kt_19 < 20; kt_19++) {
                    mbarrier_wait_hint(w_full_addr + (w_mma) * 8, _phase_w_full, 10000000);
                    #pragma unroll
                    for (int ks_9 = 0; ks_9 < 4; ks_9++) {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(ph_a_frag_8[0]), "=r"(ph_a_frag_8[1]), "=r"(ph_a_frag_8[2]), "=r"(ph_a_frag_8[3])
                            : "r"(W_addr + w_mma * 16384 + (unsigned int)((warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_9 * 32 + (lane >> 4) * 16 ^ (warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        {
#if __CUDA_ARCH__ == 1210
                            uint32_t _mma_sf_lane_198 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_198 = ((_mma_sf_lane_198 >> 2) + ((_mma_sf_lane_198 & 1u) << 3));
                            uint32_t _mma_sf_addr_198 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)(warp * 32 * 16 + ks_9 * 4)) + _mma_sf_row_198 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_8[0]) : "r"(_mma_sf_addr_198) : "memory");
#else
                            uint32_t _mma_sf_lane_202 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_202 = ((_mma_sf_lane_202 >> 2) + ((_mma_sf_lane_202 & 1u) << 3));
                            uint32_t _mma_sf_addr_202 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)(warp * 32 * 16 + ks_9 * 4)) + _mma_sf_row_202 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_8[0]) : "r"(_mma_sf_addr_202) : "memory");
#endif
                        }
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(ph_a_frag_8[4]), "=r"(ph_a_frag_8[5]), "=r"(ph_a_frag_8[6]), "=r"(ph_a_frag_8[7])
                            : "r"(W_addr + w_mma * 16384 + (unsigned int)((warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_9 * 32 + (lane >> 4) * 16 ^ (warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        {
#if __CUDA_ARCH__ == 1210
                            uint32_t _mma_sf_lane_199 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_199 = ((_mma_sf_lane_199 >> 2) + ((_mma_sf_lane_199 & 1u) << 3));
                            uint32_t _mma_sf_addr_199 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)((warp * 32 + 16) * 16 + ks_9 * 4)) + _mma_sf_row_199 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_8[1]) : "r"(_mma_sf_addr_199) : "memory");
#else
                            uint32_t _mma_sf_lane_203 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_203 = ((_mma_sf_lane_203 >> 2) + ((_mma_sf_lane_203 & 1u) << 3));
                            uint32_t _mma_sf_addr_203 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)((warp * 32 + 16) * 16 + ks_9 * 4)) + _mma_sf_row_203 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_8[1]) : "r"(_mma_sf_addr_203) : "memory");
#endif
                        }
                        {
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                : "=r"(ph_b_frag_8[0]), "=r"(ph_b_frag_8[1]), "=r"(ph_b_frag_8[2]), "=r"(ph_b_frag_8[3])
                                : "r"(X_addr + w_mma * 8192 + (unsigned int)(((lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_9 * 32 + (lane >> 3 & 1) * 16 ^ ((lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
                                : "memory");
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_200 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_200 = (_mma_sf_lane_200 >> 2);
                                uint32_t _mma_sf_addr_200 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(ks_9 * 4)) + _mma_sf_row_200 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_8[0]) : "r"(_mma_sf_addr_200) : "memory");
#else
                                uint32_t _mma_sf_lane_204 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_204 = (_mma_sf_lane_204 >> 2);
                                uint32_t _mma_sf_addr_204 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(ks_9 * 4)) + _mma_sf_row_204 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_8[0]) : "r"(_mma_sf_addr_204) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_8[0]), "+f"(ph_accum_8[1]), "+f"(ph_accum_8[2]), "+f"(ph_accum_8[3])
                                : "r"(ph_a_frag_8[0]), "r"(ph_a_frag_8[1]), "r"(ph_a_frag_8[2]), "r"(ph_a_frag_8[3]), "r"(ph_b_frag_8[0]), "r"(ph_b_frag_8[1]), "r"((uint32_t)(ph_sfa_8[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_8[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_8[32]), "+f"(ph_accum_8[(32) + 1]), "+f"(ph_accum_8[(32) + 2]), "+f"(ph_accum_8[(32) + 3])
                                : "r"(ph_a_frag_8[4]), "r"(ph_a_frag_8[(4) + 1]), "r"(ph_a_frag_8[(4) + 2]), "r"(ph_a_frag_8[(4) + 3]), "r"(ph_b_frag_8[0]), "r"(ph_b_frag_8[1]), "r"((uint32_t)(ph_sfa_8[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_8[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_201 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_201 = (_mma_sf_lane_201 >> 2);
                                uint32_t _mma_sf_addr_201 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(128 + ks_9 * 4)) + _mma_sf_row_201 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_8[1]) : "r"(_mma_sf_addr_201) : "memory");
#else
                                uint32_t _mma_sf_lane_205 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_205 = (_mma_sf_lane_205 >> 2);
                                uint32_t _mma_sf_addr_205 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(128 + ks_9 * 4)) + _mma_sf_row_205 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_8[1]) : "r"(_mma_sf_addr_205) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_8[4]), "+f"(ph_accum_8[(4) + 1]), "+f"(ph_accum_8[(4) + 2]), "+f"(ph_accum_8[(4) + 3])
                                : "r"(ph_a_frag_8[0]), "r"(ph_a_frag_8[1]), "r"(ph_a_frag_8[2]), "r"(ph_a_frag_8[3]), "r"(ph_b_frag_8[2]), "r"(ph_b_frag_8[(2) + 1]), "r"((uint32_t)(ph_sfa_8[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_8[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_8[36]), "+f"(ph_accum_8[(36) + 1]), "+f"(ph_accum_8[(36) + 2]), "+f"(ph_accum_8[(36) + 3])
                                : "r"(ph_a_frag_8[4]), "r"(ph_a_frag_8[(4) + 1]), "r"(ph_a_frag_8[(4) + 2]), "r"(ph_a_frag_8[(4) + 3]), "r"(ph_b_frag_8[2]), "r"(ph_b_frag_8[(2) + 1]), "r"((uint32_t)(ph_sfa_8[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_8[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                        }
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        mbarrier_arrive(w_empty_addr + (w_mma) * 8);
                    }
                    w_mma += 1;
                    if (w_mma == 3) { w_mma = 0; _phase_w_full ^= 1; }
                }
                int finished_10 = 1;
                if (finished_10 != 0) {
                    #pragma unroll
                    for (int n8_18 = 0; n8_18 < 8; n8_18++) {
                        if (8 > n8_18 * 8) {
                            if (8 > n8_18 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(y_gate) + ((n8_18 * 8 + (lane & 3) * 2) * 17408 + (tile_9 * 128 + warp * 32 + (lane >> 2)))) = (__half)(ph_accum_8[n8_18 * 4] * s_gate);
                            }
                            if (8 > n8_18 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(y_gate) + ((n8_18 * 8 + (lane & 3) * 2 + 1) * 17408 + (tile_9 * 128 + warp * 32 + (lane >> 2)))) = (__half)(ph_accum_8[n8_18 * 4 + 1] * s_gate);
                            }
                            if (8 > n8_18 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(y_gate) + ((n8_18 * 8 + (lane & 3) * 2) * 17408 + (tile_9 * 128 + warp * 32 + (lane >> 2) + 8))) = (__half)(ph_accum_8[n8_18 * 4 + 2] * s_gate);
                            }
                            if (8 > n8_18 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(y_gate) + ((n8_18 * 8 + (lane & 3) * 2 + 1) * 17408 + (tile_9 * 128 + warp * 32 + (lane >> 2) + 8))) = (__half)(ph_accum_8[n8_18 * 4 + 3] * s_gate);
                            }
                        }
                    }
                    #pragma unroll
                    for (int n8_19 = 0; n8_19 < 8; n8_19++) {
                        if (8 > n8_19 * 8) {
                            if (8 > n8_19 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(y_gate) + ((n8_19 * 8 + (lane & 3) * 2) * 17408 + (tile_9 * 128 + warp * 32 + 16 + (lane >> 2)))) = (__half)(ph_accum_8[(8 + n8_19) * 4] * s_gate);
                            }
                            if (8 > n8_19 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(y_gate) + ((n8_19 * 8 + (lane & 3) * 2 + 1) * 17408 + (tile_9 * 128 + warp * 32 + 16 + (lane >> 2)))) = (__half)(ph_accum_8[(8 + n8_19) * 4 + 1] * s_gate);
                            }
                            if (8 > n8_19 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(y_gate) + ((n8_19 * 8 + (lane & 3) * 2) * 17408 + (tile_9 * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = (__half)(ph_accum_8[(8 + n8_19) * 4 + 2] * s_gate);
                            }
                            if (8 > n8_19 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(y_gate) + ((n8_19 * 8 + (lane & 3) * 2 + 1) * 17408 + (tile_9 * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = (__half)(ph_accum_8[(8 + n8_19) * 4 + 3] * s_gate);
                            }
                        }
                    }
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        if (warp == 4) {
            #pragma unroll 1
            for (int item_24 = cta_3; item_24 < 136; item_24 += G) {
                int load_tile_10 = item_24;
                int k_first_10 = 0;
                if (elect_sync()) {
                    #pragma unroll 1
                    for (int kt_20 = 0; kt_20 < 20; kt_20++) {
                        mbarrier_wait_hint(w_empty_addr + (w_load) * 8, _phase_w_empty, 10000000);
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
                        w_load += 1;
                        if (w_load == 3) { w_load = 0; _phase_w_empty ^= 1; }
                    }
                }
            }
        }
        if (warp < 4) {
            alignas(8) float ph_accum_9[64];
            alignas(8) unsigned int ph_a_frag_9[8];
            alignas(8) unsigned int ph_b_frag_9[16];
            alignas(8) unsigned int ph_sfa_9[2];
            alignas(8) unsigned int ph_sfb_9[8];
            alignas(8) float ph_part_9[4];
            #pragma unroll 1
            for (int item_25 = cta_3; item_25 < 136; item_25 += G) {
                int tile_10 = item_25;
                #pragma unroll
                for (int r_10 = 0; r_10 < 64; r_10++) {
                    ph_accum_9[r_10] = 0.0f;
                }
                #pragma unroll 1
                for (int kt_21 = 0; kt_21 < 20; kt_21++) {
                    mbarrier_wait_hint(w_full_addr + (w_mma) * 8, _phase_w_full, 10000000);
                    #pragma unroll
                    for (int ks_10 = 0; ks_10 < 4; ks_10++) {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(ph_a_frag_9[0]), "=r"(ph_a_frag_9[1]), "=r"(ph_a_frag_9[2]), "=r"(ph_a_frag_9[3])
                            : "r"(W_addr + w_mma * 16384 + (unsigned int)((warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_10 * 32 + (lane >> 4) * 16 ^ (warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        {
#if __CUDA_ARCH__ == 1210
                            uint32_t _mma_sf_lane_202 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_202 = ((_mma_sf_lane_202 >> 2) + ((_mma_sf_lane_202 & 1u) << 3));
                            uint32_t _mma_sf_addr_202 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)(warp * 32 * 16 + ks_10 * 4)) + _mma_sf_row_202 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_9[0]) : "r"(_mma_sf_addr_202) : "memory");
#else
                            uint32_t _mma_sf_lane_206 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_206 = ((_mma_sf_lane_206 >> 2) + ((_mma_sf_lane_206 & 1u) << 3));
                            uint32_t _mma_sf_addr_206 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)(warp * 32 * 16 + ks_10 * 4)) + _mma_sf_row_206 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_9[0]) : "r"(_mma_sf_addr_206) : "memory");
#endif
                        }
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(ph_a_frag_9[4]), "=r"(ph_a_frag_9[5]), "=r"(ph_a_frag_9[6]), "=r"(ph_a_frag_9[7])
                            : "r"(W_addr + w_mma * 16384 + (unsigned int)((warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_10 * 32 + (lane >> 4) * 16 ^ (warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        {
#if __CUDA_ARCH__ == 1210
                            uint32_t _mma_sf_lane_203 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_203 = ((_mma_sf_lane_203 >> 2) + ((_mma_sf_lane_203 & 1u) << 3));
                            uint32_t _mma_sf_addr_203 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)((warp * 32 + 16) * 16 + ks_10 * 4)) + _mma_sf_row_203 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_9[1]) : "r"(_mma_sf_addr_203) : "memory");
#else
                            uint32_t _mma_sf_lane_207 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_207 = ((_mma_sf_lane_207 >> 2) + ((_mma_sf_lane_207 & 1u) << 3));
                            uint32_t _mma_sf_addr_207 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)((warp * 32 + 16) * 16 + ks_10 * 4)) + _mma_sf_row_207 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_9[1]) : "r"(_mma_sf_addr_207) : "memory");
#endif
                        }
                        {
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                : "=r"(ph_b_frag_9[0]), "=r"(ph_b_frag_9[1]), "=r"(ph_b_frag_9[2]), "=r"(ph_b_frag_9[3])
                                : "r"(X_addr + w_mma * 8192 + (unsigned int)(((lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_10 * 32 + (lane >> 3 & 1) * 16 ^ ((lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
                                : "memory");
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_204 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_204 = (_mma_sf_lane_204 >> 2);
                                uint32_t _mma_sf_addr_204 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(ks_10 * 4)) + _mma_sf_row_204 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_9[0]) : "r"(_mma_sf_addr_204) : "memory");
#else
                                uint32_t _mma_sf_lane_208 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_208 = (_mma_sf_lane_208 >> 2);
                                uint32_t _mma_sf_addr_208 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(ks_10 * 4)) + _mma_sf_row_208 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_9[0]) : "r"(_mma_sf_addr_208) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_9[0]), "+f"(ph_accum_9[1]), "+f"(ph_accum_9[2]), "+f"(ph_accum_9[3])
                                : "r"(ph_a_frag_9[0]), "r"(ph_a_frag_9[1]), "r"(ph_a_frag_9[2]), "r"(ph_a_frag_9[3]), "r"(ph_b_frag_9[0]), "r"(ph_b_frag_9[1]), "r"((uint32_t)(ph_sfa_9[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_9[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_9[32]), "+f"(ph_accum_9[(32) + 1]), "+f"(ph_accum_9[(32) + 2]), "+f"(ph_accum_9[(32) + 3])
                                : "r"(ph_a_frag_9[4]), "r"(ph_a_frag_9[(4) + 1]), "r"(ph_a_frag_9[(4) + 2]), "r"(ph_a_frag_9[(4) + 3]), "r"(ph_b_frag_9[0]), "r"(ph_b_frag_9[1]), "r"((uint32_t)(ph_sfa_9[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_9[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_205 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_205 = (_mma_sf_lane_205 >> 2);
                                uint32_t _mma_sf_addr_205 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(128 + ks_10 * 4)) + _mma_sf_row_205 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_9[1]) : "r"(_mma_sf_addr_205) : "memory");
#else
                                uint32_t _mma_sf_lane_209 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_209 = (_mma_sf_lane_209 >> 2);
                                uint32_t _mma_sf_addr_209 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(128 + ks_10 * 4)) + _mma_sf_row_209 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_9[1]) : "r"(_mma_sf_addr_209) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_9[4]), "+f"(ph_accum_9[(4) + 1]), "+f"(ph_accum_9[(4) + 2]), "+f"(ph_accum_9[(4) + 3])
                                : "r"(ph_a_frag_9[0]), "r"(ph_a_frag_9[1]), "r"(ph_a_frag_9[2]), "r"(ph_a_frag_9[3]), "r"(ph_b_frag_9[2]), "r"(ph_b_frag_9[(2) + 1]), "r"((uint32_t)(ph_sfa_9[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_9[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_9[36]), "+f"(ph_accum_9[(36) + 1]), "+f"(ph_accum_9[(36) + 2]), "+f"(ph_accum_9[(36) + 3])
                                : "r"(ph_a_frag_9[4]), "r"(ph_a_frag_9[(4) + 1]), "r"(ph_a_frag_9[(4) + 2]), "r"(ph_a_frag_9[(4) + 3]), "r"(ph_b_frag_9[2]), "r"(ph_b_frag_9[(2) + 1]), "r"((uint32_t)(ph_sfa_9[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_9[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                        }
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        mbarrier_arrive(w_empty_addr + (w_mma) * 8);
                    }
                    w_mma += 1;
                    if (w_mma == 3) { w_mma = 0; _phase_w_full ^= 1; }
                }
                int finished_11 = 1;
                if (finished_11 != 0) {
                    #pragma unroll
                    for (int n8_20 = 0; n8_20 < 8; n8_20++) {
                        if (8 > n8_20 * 8) {
                            if (8 > n8_20 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(y_up) + ((n8_20 * 8 + (lane & 3) * 2) * 17408 + (tile_10 * 128 + warp * 32 + (lane >> 2)))) = (__half)(ph_accum_9[n8_20 * 4] * s_up);
                            }
                            if (8 > n8_20 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(y_up) + ((n8_20 * 8 + (lane & 3) * 2 + 1) * 17408 + (tile_10 * 128 + warp * 32 + (lane >> 2)))) = (__half)(ph_accum_9[n8_20 * 4 + 1] * s_up);
                            }
                            if (8 > n8_20 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(y_up) + ((n8_20 * 8 + (lane & 3) * 2) * 17408 + (tile_10 * 128 + warp * 32 + (lane >> 2) + 8))) = (__half)(ph_accum_9[n8_20 * 4 + 2] * s_up);
                            }
                            if (8 > n8_20 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(y_up) + ((n8_20 * 8 + (lane & 3) * 2 + 1) * 17408 + (tile_10 * 128 + warp * 32 + (lane >> 2) + 8))) = (__half)(ph_accum_9[n8_20 * 4 + 3] * s_up);
                            }
                        }
                    }
                    #pragma unroll
                    for (int n8_21 = 0; n8_21 < 8; n8_21++) {
                        if (8 > n8_21 * 8) {
                            if (8 > n8_21 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(y_up) + ((n8_21 * 8 + (lane & 3) * 2) * 17408 + (tile_10 * 128 + warp * 32 + 16 + (lane >> 2)))) = (__half)(ph_accum_9[(8 + n8_21) * 4] * s_up);
                            }
                            if (8 > n8_21 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(y_up) + ((n8_21 * 8 + (lane & 3) * 2 + 1) * 17408 + (tile_10 * 128 + warp * 32 + 16 + (lane >> 2)))) = (__half)(ph_accum_9[(8 + n8_21) * 4 + 1] * s_up);
                            }
                            if (8 > n8_21 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(y_up) + ((n8_21 * 8 + (lane & 3) * 2) * 17408 + (tile_10 * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = (__half)(ph_accum_9[(8 + n8_21) * 4 + 2] * s_up);
                            }
                            if (8 > n8_21 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(y_up) + ((n8_21 * 8 + (lane & 3) * 2 + 1) * 17408 + (tile_10 * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = (__half)(ph_accum_9[(8 + n8_21) * 4 + 3] * s_up);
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
#if __CUDA_ARCH__ == 1210
                        uint4 _uv4_206 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(y_gate) + (blk_4 * 8 + h_25 * 4) + 0);
                        gw[h_25 * 4 + 0] = _uv4_206.x;
                        gw[h_25 * 4 + 1] = _uv4_206.y;
                        gw[h_25 * 4 + 2] = _uv4_206.z;
                        gw[h_25 * 4 + 3] = _uv4_206.w;
#else
                        uint4 _uv4_210 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(y_gate) + (blk_4 * 8 + h_25 * 4) + 0);
                        gw[h_25 * 4 + 0] = _uv4_210.x;
                        gw[h_25 * 4 + 1] = _uv4_210.y;
                        gw[h_25 * 4 + 2] = _uv4_210.z;
                        gw[h_25 * 4 + 3] = _uv4_210.w;
#endif
                    }
                }
                #pragma unroll
                for (int h_26 = 0; h_26 < 2; h_26++) {
                    {
#if __CUDA_ARCH__ == 1210
                        uint4 _uv4_207 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(y_up) + (blk_4 * 8 + h_26 * 4) + 0);
                        uw[h_26 * 4 + 0] = _uv4_207.x;
                        uw[h_26 * 4 + 1] = _uv4_207.y;
                        uw[h_26 * 4 + 2] = _uv4_207.z;
                        uw[h_26 * 4 + 3] = _uv4_207.w;
#else
                        uint4 _uv4_211 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(y_up) + (blk_4 * 8 + h_26 * 4) + 0);
                        uw[h_26 * 4 + 0] = _uv4_211.x;
                        uw[h_26 * 4 + 1] = _uv4_211.y;
                        uw[h_26 * 4 + 2] = _uv4_211.z;
                        uw[h_26 * 4 + 3] = _uv4_211.w;
#endif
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
#if __CUDA_ARCH__ == 1210
                    float _neg_209;
                    asm("neg.f32 %0, %1;" : "=f"(_neg_209) : "f"(gv[i_40]));
                    float _exp_208 = expf(_neg_209);
#else
                    float _neg_213;
                    asm("neg.f32 %0, %1;" : "=f"(_neg_213) : "f"(gv[i_40]));
                    float _exp_212 = expf(_neg_213);
#endif
                    float den;
#if __CUDA_ARCH__ == 1210
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(den) : "f"(_exp_208), "f"(1.0f));
                    float _fdiv_210 = __fdiv_rn(1.0f, den);
                    gv[i_40] = mul_f32_rn_noftz(gv[i_40], _fdiv_210);
#else
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(den) : "f"(_exp_212), "f"(1.0f));
                    float _fdiv_214 = __fdiv_rn(1.0f, den);
                    gv[i_40] = mul_f32_rn_noftz(gv[i_40], _fdiv_214);
#endif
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
#if __CUDA_ARCH__ == 1210
                    float _abs_211;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_211) : "f"(gv[i_42]));
                    q_amax_6 = max_noftz(q_amax_6, _abs_211);
#else
                    float _abs_215;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_215) : "f"(gv[i_42]));
                    q_amax_6 = max_noftz(q_amax_6, _abs_215);
#endif
                }
                float q_v_6 = __fdiv_rn(q_amax_6, mul_f32_rn_noftz(g_down, 6.0f));
                uint16_t q_sf_pair_6;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_6) : "f"(0.0f), "f"(q_v_6));
                unsigned int q_sf_byte_6 = (unsigned int)q_sf_pair_6 & 255;
#if __CUDA_ARCH__ == 1210
                uint16_t _e4m3x2_decode_213 = (uint16_t)(q_sf_byte_6 & 0xFFu);
                uint32_t _f16x2_decode_213;
                float _fp8_e4m3_decode_212;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_213) : "h"(_e4m3x2_decode_213));
                uint16_t _f16_decode_213 = (uint16_t)_f16x2_decode_213;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_212) : "h"(_f16_decode_213));
#else
                uint16_t _e4m3x2_decode_217 = (uint16_t)(q_sf_byte_6 & 0xFFu);
                uint32_t _f16x2_decode_217;
                float _fp8_e4m3_decode_216;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_217) : "h"(_e4m3x2_decode_217));
                uint16_t _f16_decode_217 = (uint16_t)_f16x2_decode_217;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_216) : "h"(_f16_decode_217));
#endif
                float q_scale_6;
#if __CUDA_ARCH__ == 1210
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_6) : "f"(_fp8_e4m3_decode_212), "f"(g_down));
                float _fdiv_214 = __fdiv_rn(1.0f, q_scale_6);
                float q_rcp_6 = ((q_sf_byte_6 != 0) ? _fdiv_214 : 0.0f);
#else
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_6) : "f"(_fp8_e4m3_decode_216), "f"(g_down));
                float _fdiv_218 = __fdiv_rn(1.0f, q_scale_6);
                float q_rcp_6 = ((q_sf_byte_6 != 0) ? _fdiv_218 : 0.0f);
#endif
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
#if __CUDA_ARCH__ == 1210
            for (int item_26 = bid; item_26 < 40; item_26 += G) {
                int load_tile_11 = item_26;
                int k_first_11 = 0;
#else
            for (int item_26 = bid; item_26 < 80; item_26 += G) {
                int load_tile_11 = item_26 / 2;
                int k_first_11 = item_26 % 2 * 34;
#endif
                if (elect_sync()) {
                    #pragma unroll 1
#if __CUDA_ARCH__ == 1210
                    for (int kt_22 = 0; kt_22 < 68; kt_22++) {
#else
                    for (int kt_22 = 0; kt_22 < 34; kt_22++) {
#endif
                        mbarrier_wait_hint(w_empty_addr + (w_load) * 8, _phase_w_empty, 10000000);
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
                        w_load += 1;
                        if (w_load == 3) { w_load = 0; _phase_w_empty ^= 1; }
                    }
                }
            }
        }
        if (warp < 4) {
            alignas(8) float ph_accum_10[64];
            alignas(8) unsigned int ph_a_frag_10[8];
            alignas(8) unsigned int ph_b_frag_10[16];
            alignas(8) unsigned int ph_sfa_10[2];
            alignas(8) unsigned int ph_sfb_10[8];
            alignas(8) float ph_part_10[4];
            #pragma unroll 1
#if __CUDA_ARCH__ == 1210
            for (int item_27 = bid; item_27 < 40; item_27 += G) {
                int tile_11 = item_27;
#else
            for (int item_27 = bid; item_27 < 80; item_27 += G) {
                int tile_11 = item_27 / 2;
#endif
                #pragma unroll
                for (int r_11 = 0; r_11 < 64; r_11++) {
                    ph_accum_10[r_11] = 0.0f;
                }
                #pragma unroll 1
#if __CUDA_ARCH__ == 1210
                for (int kt_23 = 0; kt_23 < 68; kt_23++) {
#else
                for (int kt_23 = 0; kt_23 < 34; kt_23++) {
#endif
                    mbarrier_wait_hint(w_full_addr + (w_mma) * 8, _phase_w_full, 10000000);
                    #pragma unroll
                    for (int ks_11 = 0; ks_11 < 4; ks_11++) {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(ph_a_frag_10[0]), "=r"(ph_a_frag_10[1]), "=r"(ph_a_frag_10[2]), "=r"(ph_a_frag_10[3])
                            : "r"(W_addr + w_mma * 16384 + (unsigned int)((warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_11 * 32 + (lane >> 4) * 16 ^ (warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        {
#if __CUDA_ARCH__ == 1210
                            uint32_t _mma_sf_lane_215 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_215 = ((_mma_sf_lane_215 >> 2) + ((_mma_sf_lane_215 & 1u) << 3));
                            uint32_t _mma_sf_addr_215 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)(warp * 32 * 16 + ks_11 * 4)) + _mma_sf_row_215 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_10[0]) : "r"(_mma_sf_addr_215) : "memory");
#else
                            uint32_t _mma_sf_lane_219 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_219 = ((_mma_sf_lane_219 >> 2) + ((_mma_sf_lane_219 & 1u) << 3));
                            uint32_t _mma_sf_addr_219 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)(warp * 32 * 16 + ks_11 * 4)) + _mma_sf_row_219 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_10[0]) : "r"(_mma_sf_addr_219) : "memory");
#endif
                        }
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(ph_a_frag_10[4]), "=r"(ph_a_frag_10[5]), "=r"(ph_a_frag_10[6]), "=r"(ph_a_frag_10[7])
                            : "r"(W_addr + w_mma * 16384 + (unsigned int)((warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_11 * 32 + (lane >> 4) * 16 ^ (warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        {
#if __CUDA_ARCH__ == 1210
                            uint32_t _mma_sf_lane_216 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_216 = ((_mma_sf_lane_216 >> 2) + ((_mma_sf_lane_216 & 1u) << 3));
                            uint32_t _mma_sf_addr_216 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)((warp * 32 + 16) * 16 + ks_11 * 4)) + _mma_sf_row_216 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_10[1]) : "r"(_mma_sf_addr_216) : "memory");
#else
                            uint32_t _mma_sf_lane_220 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_220 = ((_mma_sf_lane_220 >> 2) + ((_mma_sf_lane_220 & 1u) << 3));
                            uint32_t _mma_sf_addr_220 = (uint32_t)(SW_addr + w_mma * 2048 + (unsigned int)((warp * 32 + 16) * 16 + ks_11 * 4)) + _mma_sf_row_220 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfa_10[1]) : "r"(_mma_sf_addr_220) : "memory");
#endif
                        }
                        {
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                : "=r"(ph_b_frag_10[0]), "=r"(ph_b_frag_10[1]), "=r"(ph_b_frag_10[2]), "=r"(ph_b_frag_10[3])
                                : "r"(X_addr + w_mma * 8192 + (unsigned int)(((lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_11 * 32 + (lane >> 3 & 1) * 16 ^ ((lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
                                : "memory");
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_217 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_217 = (_mma_sf_lane_217 >> 2);
                                uint32_t _mma_sf_addr_217 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(ks_11 * 4)) + _mma_sf_row_217 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_10[0]) : "r"(_mma_sf_addr_217) : "memory");
#else
                                uint32_t _mma_sf_lane_221 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_221 = (_mma_sf_lane_221 >> 2);
                                uint32_t _mma_sf_addr_221 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(ks_11 * 4)) + _mma_sf_row_221 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_10[0]) : "r"(_mma_sf_addr_221) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_10[0]), "+f"(ph_accum_10[1]), "+f"(ph_accum_10[2]), "+f"(ph_accum_10[3])
                                : "r"(ph_a_frag_10[0]), "r"(ph_a_frag_10[1]), "r"(ph_a_frag_10[2]), "r"(ph_a_frag_10[3]), "r"(ph_b_frag_10[0]), "r"(ph_b_frag_10[1]), "r"((uint32_t)(ph_sfa_10[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_10[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_10[32]), "+f"(ph_accum_10[(32) + 1]), "+f"(ph_accum_10[(32) + 2]), "+f"(ph_accum_10[(32) + 3])
                                : "r"(ph_a_frag_10[4]), "r"(ph_a_frag_10[(4) + 1]), "r"(ph_a_frag_10[(4) + 2]), "r"(ph_a_frag_10[(4) + 3]), "r"(ph_b_frag_10[0]), "r"(ph_b_frag_10[1]), "r"((uint32_t)(ph_sfa_10[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_10[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                            {
#if __CUDA_ARCH__ == 1210
                                uint32_t _mma_sf_lane_218 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_218 = (_mma_sf_lane_218 >> 2);
                                uint32_t _mma_sf_addr_218 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(128 + ks_11 * 4)) + _mma_sf_row_218 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_10[1]) : "r"(_mma_sf_addr_218) : "memory");
#else
                                uint32_t _mma_sf_lane_222 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_222 = (_mma_sf_lane_222 >> 2);
                                uint32_t _mma_sf_addr_222 = (uint32_t)(SX_addr + w_mma * 1024 + (unsigned int)(128 + ks_11 * 4)) + _mma_sf_row_222 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(ph_sfb_10[1]) : "r"(_mma_sf_addr_222) : "memory");
#endif
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_10[4]), "+f"(ph_accum_10[(4) + 1]), "+f"(ph_accum_10[(4) + 2]), "+f"(ph_accum_10[(4) + 3])
                                : "r"(ph_a_frag_10[0]), "r"(ph_a_frag_10[1]), "r"(ph_a_frag_10[2]), "r"(ph_a_frag_10[3]), "r"(ph_b_frag_10[2]), "r"(ph_b_frag_10[(2) + 1]), "r"((uint32_t)(ph_sfa_10[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_10[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(ph_accum_10[36]), "+f"(ph_accum_10[(36) + 1]), "+f"(ph_accum_10[(36) + 2]), "+f"(ph_accum_10[(36) + 3])
                                : "r"(ph_a_frag_10[4]), "r"(ph_a_frag_10[(4) + 1]), "r"(ph_a_frag_10[(4) + 2]), "r"(ph_a_frag_10[(4) + 3]), "r"(ph_b_frag_10[2]), "r"(ph_b_frag_10[(2) + 1]), "r"((uint32_t)(ph_sfa_10[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(ph_sfb_10[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                        }
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        mbarrier_arrive(w_empty_addr + (w_mma) * 8);
                    }
                    w_mma += 1;
                    if (w_mma == 3) { w_mma = 0; _phase_w_full ^= 1; }
                }
                int finished_12 = 1;
#if __CUDA_ARCH__ == 1210
#else
                #pragma unroll
                for (int a_16 = 0; a_16 < 16; a_16++) {
                    if (8 > a_16 % 8 * 8) {
                        {
                            float4 _v4 = make_float4(ph_accum_10[a_16 * 4 + 0], ph_accum_10[a_16 * 4 + 1], ph_accum_10[a_16 * 4 + 2], ph_accum_10[a_16 * 4 + 3]);
                            *reinterpret_cast<float4*>(partials + ((item_27 * 4 + warp) * 16 + a_16) * 128 + lane * 4) = _v4;
                        }
                    }
                }
                __threadfence();
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                if (tid == 0) {
                    uint32_t arrival_10;
                    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
                        : "=r"(arrival_10) : "l"(&counters[660 + l * 40 + tile_11]), "r"(static_cast<uint32_t>(1)) : "memory");
                    w_last[0] = ((arrival_10 == 1) ? 1 : 0);
                }
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                finished_12 = w_last[0];
                if (finished_12 != 0) {
                    __threadfence();
                    #pragma unroll
                    for (int a_17 = 0; a_17 < 16; a_17++) {
                        if (8 > a_17 % 8 * 8) {
                            {
                                unsigned _v4_223_0;
                                unsigned _v4_223_1;
                                unsigned _v4_223_2;
                                unsigned _v4_223_3;
                                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                    : "=r"(_v4_223_0), "=r"(_v4_223_1), "=r"(_v4_223_2), "=r"(_v4_223_3) : "l"((const void*)(partials + (((tile_11 * 2 * 4 + warp) * 16 + a_17) * 128 + lane * 4))) : "memory");
                                ph_part_10[0 + 0] = __uint_as_float(_v4_223_0);
                                ph_part_10[0 + 1] = __uint_as_float(_v4_223_1);
                                ph_part_10[0 + 2] = __uint_as_float(_v4_223_2);
                                ph_part_10[0 + 3] = __uint_as_float(_v4_223_3);
                            }
                            #pragma unroll
                            for (int j_23 = 0; j_23 < 4; j_23++) {
                                ph_accum_10[a_17 * 4 + j_23] = ph_part_10[j_23];
                            }
                            #pragma unroll
                            for (int s_14 = 1; s_14 < 2; s_14++) {
                                {
                                    unsigned _v4_224_0;
                                    unsigned _v4_224_1;
                                    unsigned _v4_224_2;
                                    unsigned _v4_224_3;
                                    asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                                        : "=r"(_v4_224_0), "=r"(_v4_224_1), "=r"(_v4_224_2), "=r"(_v4_224_3) : "l"((const void*)(partials + ((((tile_11 * 2 + s_14) * 4 + warp) * 16 + a_17) * 128 + lane * 4))) : "memory");
                                    ph_part_10[0 + 0] = __uint_as_float(_v4_224_0);
                                    ph_part_10[0 + 1] = __uint_as_float(_v4_224_1);
                                    ph_part_10[0 + 2] = __uint_as_float(_v4_224_2);
                                    ph_part_10[0 + 3] = __uint_as_float(_v4_224_3);
                                }
                                #pragma unroll
                                for (int j_24 = 0; j_24 < 4; j_24++) {
                                    ph_accum_10[a_17 * 4 + j_24] = ph_accum_10[a_17 * 4 + j_24] + ph_part_10[j_24];
                                }
                            }
                        }
                    }
                }
#endif
                if (finished_12 != 0) {
                    #pragma unroll
                    for (int n8_22 = 0; n8_22 < 8; n8_22++) {
                        if (8 > n8_22 * 8) {
                            if (8 > n8_22 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(ff) + ((n8_22 * 8 + (lane & 3) * 2) * 5120 + (tile_11 * 128 + warp * 32 + (lane >> 2)))) = (__half)(ph_accum_10[n8_22 * 4] * s_down);
                            }
                            if (8 > n8_22 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(ff) + ((n8_22 * 8 + (lane & 3) * 2 + 1) * 5120 + (tile_11 * 128 + warp * 32 + (lane >> 2)))) = (__half)(ph_accum_10[n8_22 * 4 + 1] * s_down);
                            }
                            if (8 > n8_22 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(ff) + ((n8_22 * 8 + (lane & 3) * 2) * 5120 + (tile_11 * 128 + warp * 32 + (lane >> 2) + 8))) = (__half)(ph_accum_10[n8_22 * 4 + 2] * s_down);
                            }
                            if (8 > n8_22 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(ff) + ((n8_22 * 8 + (lane & 3) * 2 + 1) * 5120 + (tile_11 * 128 + warp * 32 + (lane >> 2) + 8))) = (__half)(ph_accum_10[n8_22 * 4 + 3] * s_down);
                            }
                        }
                    }
                    #pragma unroll
                    for (int n8_23 = 0; n8_23 < 8; n8_23++) {
                        if (8 > n8_23 * 8) {
                            if (8 > n8_23 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(ff) + ((n8_23 * 8 + (lane & 3) * 2) * 5120 + (tile_11 * 128 + warp * 32 + 16 + (lane >> 2)))) = (__half)(ph_accum_10[(8 + n8_23) * 4] * s_down);
                            }
                            if (8 > n8_23 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(ff) + ((n8_23 * 8 + (lane & 3) * 2 + 1) * 5120 + (tile_11 * 128 + warp * 32 + 16 + (lane >> 2)))) = (__half)(ph_accum_10[(8 + n8_23) * 4 + 1] * s_down);
                            }
                            if (8 > n8_23 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(ff) + ((n8_23 * 8 + (lane & 3) * 2) * 5120 + (tile_11 * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = (__half)(ph_accum_10[(8 + n8_23) * 4 + 2] * s_down);
                            }
                            if (8 > n8_23 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(ff) + ((n8_23 * 8 + (lane & 3) * 2 + 1) * 5120 + (tile_11 * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = (__half)(ph_accum_10[(8 + n8_23) * 4 + 3] * s_down);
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
            for (int item_28 = bid; item_28 < 40; item_28 += G) {
                int row_6 = item_28 / 5;
                int chunk_4 = item_28 % 5 * 128 + tid;
#if __CUDA_ARCH__ == 1210
                alignas(8) float s_12[8];
#else
                alignas(8) float s_15[8];
#endif
                #pragma unroll
                for (int i_44 = 0; i_44 < 8; i_44++) {
#if __CUDA_ARCH__ == 1210
                    s_12[i_44] = 0.0f;
#else
                    s_15[i_44] = 0.0f;
#endif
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
#if __CUDA_ARCH__ == 1210
                            uint4 _uv4_219 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(ff) + ((row_6 - cs_tap_3) * 2560 + chunk_4 * 4) + 0);
                            cs_xw_3[0 + 0] = _uv4_219.x;
                            cs_xw_3[0 + 1] = _uv4_219.y;
                            cs_xw_3[0 + 2] = _uv4_219.z;
                            cs_xw_3[0 + 3] = _uv4_219.w;
#else
                            uint4 _uv4_225 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(ff) + ((row_6 - cs_tap_3) * 2560 + chunk_4 * 4) + 0);
                            cs_xw_3[0 + 0] = _uv4_225.x;
                            cs_xw_3[0 + 1] = _uv4_225.y;
                            cs_xw_3[0 + 2] = _uv4_225.z;
                            cs_xw_3[0 + 3] = _uv4_225.w;
#endif
                        }
                        {
#if __CUDA_ARCH__ == 1210
                            uint4 _uv4_220 = *reinterpret_cast<const uint4*>(mlp_base + l * 10240 + ((2 + cs_tap_3) * 2560 + chunk_4 * 4) + 0);
                            cs_bw_3[0 + 0] = _uv4_220.x;
                            cs_bw_3[0 + 1] = _uv4_220.y;
                            cs_bw_3[0 + 2] = _uv4_220.z;
                            cs_bw_3[0 + 3] = _uv4_220.w;
#else
                            uint4 _uv4_226 = *reinterpret_cast<const uint4*>(mlp_base + l * 10240 + ((2 + cs_tap_3) * 2560 + chunk_4 * 4) + 0);
                            cs_bw_3[0 + 0] = _uv4_226.x;
                            cs_bw_3[0 + 1] = _uv4_226.y;
                            cs_bw_3[0 + 2] = _uv4_226.z;
                            cs_bw_3[0 + 3] = _uv4_226.w;
#endif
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
#if __CUDA_ARCH__ == 1210
                            float _add_221;
                            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_221) : "f"(cs_bv_3[cs_i_3]), "f"(cs_coef_3));
                            s_12[cs_i_3] = __fmaf_rn(_add_221, cs_xv_3[cs_i_3], s_12[cs_i_3]);
#else
                            float _add_227;
                            asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_227) : "f"(cs_bv_3[cs_i_3]), "f"(cs_coef_3));
                            s_15[cs_i_3] = __fmaf_rn(_add_227, cs_xv_3[cs_i_3], s_15[cs_i_3]);
#endif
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
#if __CUDA_ARCH__ == 1210
                    float _add_223;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_223) : "f"(s_12[i_45]), "f"(h_27[i_45]));
                    h_27[i_45] = _add_223;
#else
                    float _add_229;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_229) : "f"(s_15[i_45]), "f"(h_27[i_45]));
                    h_27[i_45] = _add_229;
#endif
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
#if __CUDA_ARCH__ == 1210
                    uint4 _uv4_224 = *reinterpret_cast<const uint4*>(norm_in + (l + 1) * 2560 + (tid * 8 + h_28 * 4) + 0);
                    ww_2[h_28 * 4 + 0] = _uv4_224.x;
                    ww_2[h_28 * 4 + 1] = _uv4_224.y;
                    ww_2[h_28 * 4 + 2] = _uv4_224.z;
                    ww_2[h_28 * 4 + 3] = _uv4_224.w;
#else
                    uint4 _uv4_230 = *reinterpret_cast<const uint4*>(norm_in + (l + 1) * 2560 + (tid * 8 + h_28 * 4) + 0);
                    ww_2[h_28 * 4 + 0] = _uv4_230.x;
                    ww_2[h_28 * 4 + 1] = _uv4_230.y;
                    ww_2[h_28 * 4 + 2] = _uv4_230.z;
                    ww_2[h_28 * 4 + 3] = _uv4_230.w;
#endif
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
#if __CUDA_ARCH__ == 1210
                        uint4 _uv4_225 = *reinterpret_cast<const uint4*>(norm_in + (l + 1) * 2560 + ((tid + 256) * 8 + h_29 * 4) + 0);
                        ww_2[h_29 * 4 + 0] = _uv4_225.x;
                        ww_2[h_29 * 4 + 1] = _uv4_225.y;
                        ww_2[h_29 * 4 + 2] = _uv4_225.z;
                        ww_2[h_29 * 4 + 3] = _uv4_225.w;
#else
                        uint4 _uv4_231 = *reinterpret_cast<const uint4*>(norm_in + (l + 1) * 2560 + ((tid + 256) * 8 + h_29 * 4) + 0);
                        ww_2[h_29 * 4 + 0] = _uv4_231.x;
                        ww_2[h_29 * 4 + 1] = _uv4_231.y;
                        ww_2[h_29 * 4 + 2] = _uv4_231.z;
                        ww_2[h_29 * 4 + 3] = _uv4_231.w;
#endif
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
#if __CUDA_ARCH__ == 1210
                    float _shfl_xor_sync_228 = __shfl_xor_sync(0xFFFFFFFF, total_3, 16 >> step_3);
                    total_3 += _shfl_xor_sync_228;
#else
                    float _shfl_xor_sync_234 = __shfl_xor_sync(0xFFFFFFFF, total_3, 16 >> step_3);
                    total_3 += _shfl_xor_sync_234;
#endif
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
#if __CUDA_ARCH__ == 1210
                float _fdiv_229 = __fdiv_rn(row_sum_3, 5120.0f);
#else
                float _fdiv_235 = __fdiv_rn(row_sum_3, 5120.0f);
#endif
                float rms_3;
#if __CUDA_ARCH__ == 1210
                asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(rms_3) : "f"(_fdiv_229 + 1e-06f));
#else
                asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(rms_3) : "f"(_fdiv_235 + 1e-06f));
#endif
                alignas(8) float nv_3_1[16];
                #pragma unroll
                for (int i_48 = 0; i_48 < 16; i_48++) {
#if __CUDA_ARCH__ == 1210
                    float _fdiv_230 = __fdiv_rn(xv_3[i_48], rms_3);
                    nv_3_1[i_48] = _fdiv_230;
#else
                    float _fdiv_236 = __fdiv_rn(xv_3[i_48], rms_3);
                    nv_3_1[i_48] = _fdiv_236;
#endif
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
#if __CUDA_ARCH__ == 1210
                        auto _gst_231 = a_w + (at_5 + h_32 * 4);
                        __builtin_assume(__isGlobal(_gst_231));
                        reinterpret_cast<int4*>(_gst_231)[0] = reinterpret_cast<int4*>(yw_3 + (h_32 * 4))[0];
#else
                        auto _gst_237 = a_w + (at_5 + h_32 * 4);
                        __builtin_assume(__isGlobal(_gst_237));
                        reinterpret_cast<int4*>(_gst_237)[0] = reinterpret_cast<int4*>(yw_3 + (h_32 * 4))[0];
#endif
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
#if __CUDA_ARCH__ == 1210
                    float _abs_232;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_232) : "f"(qv_2[i_50]));
                    q_amax_7 = max_noftz(q_amax_7, _abs_232);
#else
                    float _abs_238;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_238) : "f"(qv_2[i_50]));
                    q_amax_7 = max_noftz(q_amax_7, _abs_238);
#endif
                }
                float q_v_7 = __fdiv_rn(q_amax_7, mul_f32_rn_noftz(g_2, 6.0f));
                uint16_t q_sf_pair_7;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_7) : "f"(0.0f), "f"(q_v_7));
                unsigned int q_sf_byte_7 = (unsigned int)q_sf_pair_7 & 255;
#if __CUDA_ARCH__ == 1210
                uint16_t _e4m3x2_decode_234 = (uint16_t)(q_sf_byte_7 & 0xFFu);
                uint32_t _f16x2_decode_234;
                float _fp8_e4m3_decode_233;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_234) : "h"(_e4m3x2_decode_234));
                uint16_t _f16_decode_234 = (uint16_t)_f16x2_decode_234;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_233) : "h"(_f16_decode_234));
#else
                uint16_t _e4m3x2_decode_240 = (uint16_t)(q_sf_byte_7 & 0xFFu);
                uint32_t _f16x2_decode_240;
                float _fp8_e4m3_decode_239;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_240) : "h"(_e4m3x2_decode_240));
                uint16_t _f16_decode_240 = (uint16_t)_f16x2_decode_240;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_239) : "h"(_f16_decode_240));
#endif
                float q_scale_7;
#if __CUDA_ARCH__ == 1210
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_7) : "f"(_fp8_e4m3_decode_233), "f"(g_2));
                float _fdiv_235 = __fdiv_rn(1.0f, q_scale_7);
                float q_rcp_7 = ((q_sf_byte_7 != 0) ? _fdiv_235 : 0.0f);
#else
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_7) : "f"(_fp8_e4m3_decode_239), "f"(g_2));
                float _fdiv_241 = __fdiv_rn(1.0f, q_scale_7);
                float q_rcp_7 = ((q_sf_byte_7 != 0) ? _fdiv_241 : 0.0f);
#endif
                #pragma unroll
                for (int i_51 = 0; i_51 < 16; i_51++) {
                    qv_2[i_51] = mul_f32_rn_noftz(qv_2[i_51], q_rcp_7);
                }
                alignas(8) unsigned int q_codes_7[2];
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_7[0]) : "f"(qv_2[0]), "f"(qv_2[1]), "f"(qv_2[2]), "f"(qv_2[3]), "f"(qv_2[4]), "f"(qv_2[5]), "f"(qv_2[6]), "f"(qv_2[7]));
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_7[1]) : "f"(qv_2[8]), "f"(qv_2[9]), "f"(qv_2[10]), "f"(qv_2[11]), "f"(qv_2[12]), "f"(qv_2[13]), "f"(qv_2[14]), "f"(qv_2[15]));
                {
#if __CUDA_ARCH__ == 1210
                    auto _gst_236 = xa_w + (row_7 * 320 + tid) * 2;
                    __builtin_assume(__isGlobal(_gst_236));
                    reinterpret_cast<int2*>(_gst_236)[0] = reinterpret_cast<int2*>(q_codes_7)[0];
#else
                    auto _gst_242 = xa_w + (row_7 * 320 + tid) * 2;
                    __builtin_assume(__isGlobal(_gst_242));
                    reinterpret_cast<int2*>(_gst_242)[0] = reinterpret_cast<int2*>(q_codes_7)[0];
#endif
                }
                *(reinterpret_cast<unsigned char*>(sxa + (row_7 * 320 + tid)) + (0)) = (unsigned char)(q_sf_byte_7);
                if (tid < 64) {
                    alignas(8) float nv_4[16];
                    #pragma unroll
                    for (int i_52 = 0; i_52 < 16; i_52++) {
#if __CUDA_ARCH__ == 1210
                        float _fdiv_237 = __fdiv_rn(xv_hi_3[i_52], rms_3);
                        nv_4[i_52] = _fdiv_237;
#else
                        float _fdiv_243 = __fdiv_rn(xv_hi_3[i_52], rms_3);
                        nv_4[i_52] = _fdiv_243;
#endif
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
#if __CUDA_ARCH__ == 1210
                            auto _gst_238 = a_w + (at_5 + 2048 + h_33 * 4);
                            __builtin_assume(__isGlobal(_gst_238));
                            reinterpret_cast<int4*>(_gst_238)[0] = reinterpret_cast<int4*>(yw_3_1 + (h_33 * 4))[0];
#else
                            auto _gst_244 = a_w + (at_5 + 2048 + h_33 * 4);
                            __builtin_assume(__isGlobal(_gst_244));
                            reinterpret_cast<int4*>(_gst_244)[0] = reinterpret_cast<int4*>(yw_3_1 + (h_33 * 4))[0];
#endif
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
#if __CUDA_ARCH__ == 1210
                        float _abs_239;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_239) : "f"(qv_2_1[i_54]));
                        q_amax_2_1 = max_noftz(q_amax_2_1, _abs_239);
#else
                        float _abs_245;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_245) : "f"(qv_2_1[i_54]));
                        q_amax_2_1 = max_noftz(q_amax_2_1, _abs_245);
#endif
                    }
                    float q_v_2_1 = __fdiv_rn(q_amax_2_1, mul_f32_rn_noftz(g_2_1, 6.0f));
                    uint16_t q_sf_pair_2_1;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_2_1) : "f"(0.0f), "f"(q_v_2_1));
                    unsigned int q_sf_byte_2_1 = (unsigned int)q_sf_pair_2_1 & 255;
#if __CUDA_ARCH__ == 1210
                    uint16_t _e4m3x2_decode_241 = (uint16_t)(q_sf_byte_2_1 & 0xFFu);
                    uint32_t _f16x2_decode_241;
                    float _fp8_e4m3_decode_240;
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_241) : "h"(_e4m3x2_decode_241));
                    uint16_t _f16_decode_241 = (uint16_t)_f16x2_decode_241;
                    asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_240) : "h"(_f16_decode_241));
#else
                    uint16_t _e4m3x2_decode_247 = (uint16_t)(q_sf_byte_2_1 & 0xFFu);
                    uint32_t _f16x2_decode_247;
                    float _fp8_e4m3_decode_246;
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_247) : "h"(_e4m3x2_decode_247));
                    uint16_t _f16_decode_247 = (uint16_t)_f16x2_decode_247;
                    asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_246) : "h"(_f16_decode_247));
#endif
                    float q_scale_2_1;
#if __CUDA_ARCH__ == 1210
                    asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_2_1) : "f"(_fp8_e4m3_decode_240), "f"(g_2_1));
                    float _fdiv_242 = __fdiv_rn(1.0f, q_scale_2_1);
                    float q_rcp_2_1 = ((q_sf_byte_2_1 != 0) ? _fdiv_242 : 0.0f);
#else
                    asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_2_1) : "f"(_fp8_e4m3_decode_246), "f"(g_2_1));
                    float _fdiv_248 = __fdiv_rn(1.0f, q_scale_2_1);
                    float q_rcp_2_1 = ((q_sf_byte_2_1 != 0) ? _fdiv_248 : 0.0f);
#endif
                    #pragma unroll
                    for (int i_55 = 0; i_55 < 16; i_55++) {
                        qv_2_1[i_55] = mul_f32_rn_noftz(qv_2_1[i_55], q_rcp_2_1);
                    }
                    alignas(8) unsigned int q_codes_2_1[2];
                    asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_2_1[0]) : "f"(qv_2_1[0]), "f"(qv_2_1[1]), "f"(qv_2_1[2]), "f"(qv_2_1[3]), "f"(qv_2_1[4]), "f"(qv_2_1[5]), "f"(qv_2_1[6]), "f"(qv_2_1[7]));
                    asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_2_1[1]) : "f"(qv_2_1[8]), "f"(qv_2_1[9]), "f"(qv_2_1[10]), "f"(qv_2_1[11]), "f"(qv_2_1[12]), "f"(qv_2_1[13]), "f"(qv_2_1[14]), "f"(qv_2_1[15]));
                    {
#if __CUDA_ARCH__ == 1210
                        auto _gst_243 = xa_w + (row_7 * 320 + (tid + 256)) * 2;
                        __builtin_assume(__isGlobal(_gst_243));
                        reinterpret_cast<int2*>(_gst_243)[0] = reinterpret_cast<int2*>(q_codes_2_1)[0];
#else
                        auto _gst_249 = xa_w + (row_7 * 320 + (tid + 256)) * 2;
                        __builtin_assume(__isGlobal(_gst_249));
                        reinterpret_cast<int2*>(_gst_249)[0] = reinterpret_cast<int2*>(q_codes_2_1)[0];
#endif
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
#if __CUDA_ARCH__ == 1210
                    uint4 _uv4_244 = *reinterpret_cast<const uint4*>(final_norm + (tid * 8 + h_34 * 4) + 0);
                    ww_3[h_34 * 4 + 0] = _uv4_244.x;
                    ww_3[h_34 * 4 + 1] = _uv4_244.y;
                    ww_3[h_34 * 4 + 2] = _uv4_244.z;
                    ww_3[h_34 * 4 + 3] = _uv4_244.w;
#else
                    uint4 _uv4_250 = *reinterpret_cast<const uint4*>(final_norm + (tid * 8 + h_34 * 4) + 0);
                    ww_3[h_34 * 4 + 0] = _uv4_250.x;
                    ww_3[h_34 * 4 + 1] = _uv4_250.y;
                    ww_3[h_34 * 4 + 2] = _uv4_250.z;
                    ww_3[h_34 * 4 + 3] = _uv4_250.w;
#endif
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
#if __CUDA_ARCH__ == 1210
                        uint4 _uv4_245 = *reinterpret_cast<const uint4*>(final_norm + ((tid + 256) * 8 + h_35 * 4) + 0);
                        ww_3[h_35 * 4 + 0] = _uv4_245.x;
                        ww_3[h_35 * 4 + 1] = _uv4_245.y;
                        ww_3[h_35 * 4 + 2] = _uv4_245.z;
                        ww_3[h_35 * 4 + 3] = _uv4_245.w;
#else
                        uint4 _uv4_251 = *reinterpret_cast<const uint4*>(final_norm + ((tid + 256) * 8 + h_35 * 4) + 0);
                        ww_3[h_35 * 4 + 0] = _uv4_251.x;
                        ww_3[h_35 * 4 + 1] = _uv4_251.y;
                        ww_3[h_35 * 4 + 2] = _uv4_251.z;
                        ww_3[h_35 * 4 + 3] = _uv4_251.w;
#endif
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
#if __CUDA_ARCH__ == 1210
                    float _shfl_xor_sync_248 = __shfl_xor_sync(0xFFFFFFFF, total_4, 16 >> step_4);
                    total_4 += _shfl_xor_sync_248;
#else
                    float _shfl_xor_sync_254 = __shfl_xor_sync(0xFFFFFFFF, total_4, 16 >> step_4);
                    total_4 += _shfl_xor_sync_254;
#endif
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
#if __CUDA_ARCH__ == 1210
                float _fdiv_249 = __fdiv_rn(row_sum_4, 5120.0f);
#else
                float _fdiv_255 = __fdiv_rn(row_sum_4, 5120.0f);
#endif
                float rms_4;
#if __CUDA_ARCH__ == 1210
                asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(rms_4) : "f"(_fdiv_249 + 1e-06f));
#else
                asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(rms_4) : "f"(_fdiv_255 + 1e-06f));
#endif
                alignas(8) float nv_5[16];
                #pragma unroll
                for (int i_58 = 0; i_58 < 16; i_58++) {
#if __CUDA_ARCH__ == 1210
                    float _fdiv_250 = __fdiv_rn(xv_4[i_58], rms_4);
                    nv_5[i_58] = _fdiv_250;
#else
                    float _fdiv_256 = __fdiv_rn(xv_4[i_58], rms_4);
                    nv_5[i_58] = _fdiv_256;
#endif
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
#if __CUDA_ARCH__ == 1210
                    float _abs_251;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_251) : "f"(qv_3[i_60]));
                    q_amax_8 = max_noftz(q_amax_8, _abs_251);
#else
                    float _abs_257;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_257) : "f"(qv_3[i_60]));
                    q_amax_8 = max_noftz(q_amax_8, _abs_257);
#endif
                }
                float q_v_8 = __fdiv_rn(q_amax_8, mul_f32_rn_noftz(g_3, 6.0f));
                uint16_t q_sf_pair_8;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_8) : "f"(0.0f), "f"(q_v_8));
                unsigned int q_sf_byte_8 = (unsigned int)q_sf_pair_8 & 255;
#if __CUDA_ARCH__ == 1210
                uint16_t _e4m3x2_decode_253 = (uint16_t)(q_sf_byte_8 & 0xFFu);
                uint32_t _f16x2_decode_253;
                float _fp8_e4m3_decode_252;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_253) : "h"(_e4m3x2_decode_253));
                uint16_t _f16_decode_253 = (uint16_t)_f16x2_decode_253;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_252) : "h"(_f16_decode_253));
#else
                uint16_t _e4m3x2_decode_259 = (uint16_t)(q_sf_byte_8 & 0xFFu);
                uint32_t _f16x2_decode_259;
                float _fp8_e4m3_decode_258;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_259) : "h"(_e4m3x2_decode_259));
                uint16_t _f16_decode_259 = (uint16_t)_f16x2_decode_259;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_258) : "h"(_f16_decode_259));
#endif
                float q_scale_8;
#if __CUDA_ARCH__ == 1210
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_8) : "f"(_fp8_e4m3_decode_252), "f"(g_3));
                float _fdiv_254 = __fdiv_rn(1.0f, q_scale_8);
                float q_rcp_8 = ((q_sf_byte_8 != 0) ? _fdiv_254 : 0.0f);
#else
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_8) : "f"(_fp8_e4m3_decode_258), "f"(g_3));
                float _fdiv_260 = __fdiv_rn(1.0f, q_scale_8);
                float q_rcp_8 = ((q_sf_byte_8 != 0) ? _fdiv_260 : 0.0f);
#endif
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
#if __CUDA_ARCH__ == 1210
                        float _fdiv_255 = __fdiv_rn(xv_hi_4[i_62], rms_4);
                        nv_5_1[i_62] = _fdiv_255;
#else
                        float _fdiv_261 = __fdiv_rn(xv_hi_4[i_62], rms_4);
                        nv_5_1[i_62] = _fdiv_261;
#endif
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
#if __CUDA_ARCH__ == 1210
                        float _abs_256;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_256) : "f"(qv_3_1[i_64]));
                        q_amax_3_1 = max_noftz(q_amax_3_1, _abs_256);
#else
                        float _abs_262;
                        asm("abs.f32 %0, %1;" : "=f"(_abs_262) : "f"(qv_3_1[i_64]));
                        q_amax_3_1 = max_noftz(q_amax_3_1, _abs_262);
#endif
                    }
                    float q_v_3_1 = __fdiv_rn(q_amax_3_1, mul_f32_rn_noftz(g_3_1, 6.0f));
                    uint16_t q_sf_pair_3_1;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_3_1) : "f"(0.0f), "f"(q_v_3_1));
                    unsigned int q_sf_byte_3_1 = (unsigned int)q_sf_pair_3_1 & 255;
#if __CUDA_ARCH__ == 1210
                    uint16_t _e4m3x2_decode_258 = (uint16_t)(q_sf_byte_3_1 & 0xFFu);
                    uint32_t _f16x2_decode_258;
                    float _fp8_e4m3_decode_257;
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_258) : "h"(_e4m3x2_decode_258));
                    uint16_t _f16_decode_258 = (uint16_t)_f16x2_decode_258;
                    asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_257) : "h"(_f16_decode_258));
#else
                    uint16_t _e4m3x2_decode_264 = (uint16_t)(q_sf_byte_3_1 & 0xFFu);
                    uint32_t _f16x2_decode_264;
                    float _fp8_e4m3_decode_263;
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_264) : "h"(_e4m3x2_decode_264));
                    uint16_t _f16_decode_264 = (uint16_t)_f16x2_decode_264;
                    asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_263) : "h"(_f16_decode_264));
#endif
                    float q_scale_3_1;
#if __CUDA_ARCH__ == 1210
                    asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_3_1) : "f"(_fp8_e4m3_decode_257), "f"(g_3_1));
                    float _fdiv_259 = __fdiv_rn(1.0f, q_scale_3_1);
                    float q_rcp_3_1 = ((q_sf_byte_3_1 != 0) ? _fdiv_259 : 0.0f);
#else
                    asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_3_1) : "f"(_fp8_e4m3_decode_263), "f"(g_3_1));
                    float _fdiv_265 = __fdiv_rn(1.0f, q_scale_3_1);
                    float q_rcp_3_1 = ((q_sf_byte_3_1 != 0) ? _fdiv_265 : 0.0f);
#endif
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
#if __CUDA_ARCH__ == 1210
        for (int item_29 = G - 1 - bid; item_29 < 8; item_29 += G) {
            int load_tile_12 = item_29 / 4;
            int k_first_12 = item_29 % 4 * 20;
#else
        for (int item_29 = G - 1 - bid; item_29 < 40; item_29 += G) {
            int load_tile_12 = item_29 / 20;
            int k_first_12 = item_29 % 20 * 4;
#endif
            if (elect_sync()) {
                #pragma unroll 1
#if __CUDA_ARCH__ == 1210
                for (int kt_24 = 0; kt_24 < 20; kt_24++) {
#else
                for (int kt_24 = 0; kt_24 < 4; kt_24++) {
#endif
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
#if __CUDA_ARCH__ == 1210
        for (int item_30 = G - 1 - bid; item_30 < 8; item_30 += G) {
            int tile_12 = item_30 / 4;
#else
        for (int item_30 = G - 1 - bid; item_30 < 40; item_30 += G) {
            int tile_12 = item_30 / 20;
#endif
            int live_1 = 256 - (tile_12 * 128 + warp * 32);
            #pragma unroll
            for (int r_12 = 0; r_12 < 16; r_12++) {
                fp_accum_1[r_12] = 0.0f;
            }
            #pragma unroll 1
#if __CUDA_ARCH__ == 1210
            for (int kt_25 = 0; kt_25 < 20; kt_25++) {
#else
            for (int kt_25 = 0; kt_25 < 4; kt_25++) {
#endif
                mbarrier_wait_hint(f_full_addr + (f_mma) * 8, _phase_f_full, 10000000);
                #pragma unroll
                for (int ks_12 = 0; ks_12 < 4; ks_12++) {
                    if (live_1 > 0) {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(fp_a_frag_1[0]), "=r"(fp_a_frag_1[1]), "=r"(fp_a_frag_1[2]), "=r"(fp_a_frag_1[3])
                            : "r"(FW_addr + f_mma * 16384 + (unsigned int)((warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_12 * 32 + (lane >> 4) * 16 ^ (warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                    }
                    if (live_1 > 16) {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(fp_a_frag_1[4]), "=r"(fp_a_frag_1[5]), "=r"(fp_a_frag_1[6]), "=r"(fp_a_frag_1[7])
                            : "r"(FW_addr + f_mma * 16384 + (unsigned int)((warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_12 * 32 + (lane >> 4) * 16 ^ (warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                    }
                    {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(fp_b_frag_1[0]), "=r"(fp_b_frag_1[1]), "=r"(fp_b_frag_1[2]), "=r"(fp_b_frag_1[3])
                            : "r"(FX_addr + f_mma * 2048 + (unsigned int)(((lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_12 * 32 + (lane >> 3 & 1) * 16 ^ ((lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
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
                        *reinterpret_cast<float4*>(partials + (item_30 * 4 + warp) * 4 * 128 + lane * 4) = _v4;
                    }
                }
            }
            if (live_1 > 0) {
            }
            if (live_1 > 16) {
                {
                    {
                        float4 _v4 = make_float4(fp_accum_1[8 + 0], fp_accum_1[8 + 1], fp_accum_1[8 + 2], fp_accum_1[8 + 3]);
                        *reinterpret_cast<float4*>(partials + ((item_30 * 4 + warp) * 4 + 2) * 128 + lane * 4) = _v4;
                    }
                }
            }
            if (live_1 > 16) {
            }
            __threadfence();
            asm volatile("barrier.sync 1, 128;" ::: "memory");
            if (tid == 0) {
#if __CUDA_ARCH__ == 1210
                uint32_t arrival_8;
#else
                uint32_t arrival_11;
#endif
                asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
#if __CUDA_ARCH__ == 1210
                    : "=r"(arrival_8) : "l"(&counters[300 + tile_12]), "r"(static_cast<uint32_t>(3)) : "memory");
                f_last[0] = ((arrival_8 == 3) ? 1 : 0);
#else
                    : "=r"(arrival_11) : "l"(&counters[860 + tile_12]), "r"(static_cast<uint32_t>(19)) : "memory");
                f_last[0] = ((arrival_11 == 19) ? 1 : 0);
#endif
            }
            asm volatile("barrier.sync 1, 128;" ::: "memory");
            finished_13 = f_last[0];
            if (finished_13 != 0) {
                __threadfence();
                if (live_1 > 0) {
                    {
                        {
#if __CUDA_ARCH__ == 1210
                            unsigned _v4_260_0;
                            unsigned _v4_260_1;
                            unsigned _v4_260_2;
                            unsigned _v4_260_3;
#else
                            unsigned _v4_266_0;
                            unsigned _v4_266_1;
                            unsigned _v4_266_2;
                            unsigned _v4_266_3;
#endif
                            asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
#if __CUDA_ARCH__ == 1210
                                : "=r"(_v4_260_0), "=r"(_v4_260_1), "=r"(_v4_260_2), "=r"(_v4_260_3) : "l"((const void*)(partials + ((tile_12 * 4 * 4 + warp) * 4 * 128 + lane * 4))) : "memory");
                            fp_part_1[0 + 0] = __uint_as_float(_v4_260_0);
                            fp_part_1[0 + 1] = __uint_as_float(_v4_260_1);
                            fp_part_1[0 + 2] = __uint_as_float(_v4_260_2);
                            fp_part_1[0 + 3] = __uint_as_float(_v4_260_3);
#else
                                : "=r"(_v4_266_0), "=r"(_v4_266_1), "=r"(_v4_266_2), "=r"(_v4_266_3) : "l"((const void*)(partials + ((tile_12 * 20 * 4 + warp) * 4 * 128 + lane * 4))) : "memory");
                            fp_part_1[0 + 0] = __uint_as_float(_v4_266_0);
                            fp_part_1[0 + 1] = __uint_as_float(_v4_266_1);
                            fp_part_1[0 + 2] = __uint_as_float(_v4_266_2);
                            fp_part_1[0 + 3] = __uint_as_float(_v4_266_3);
#endif
                        }
                        #pragma unroll
                        for (int j_8_1 = 0; j_8_1 < 4; j_8_1++) {
                            fp_accum_1[j_8_1] = fp_part_1[j_8_1];
                        }
                        #pragma unroll
#if __CUDA_ARCH__ == 1210
                        for (int s_4_1 = 1; s_4_1 < 4; s_4_1++) {
#else
                        for (int s_4_1 = 1; s_4_1 < 20; s_4_1++) {
#endif
                            {
#if __CUDA_ARCH__ == 1210
                                unsigned _v4_261_0;
                                unsigned _v4_261_1;
                                unsigned _v4_261_2;
                                unsigned _v4_261_3;
#else
                                unsigned _v4_267_0;
                                unsigned _v4_267_1;
                                unsigned _v4_267_2;
                                unsigned _v4_267_3;
#endif
                                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
#if __CUDA_ARCH__ == 1210
                                    : "=r"(_v4_261_0), "=r"(_v4_261_1), "=r"(_v4_261_2), "=r"(_v4_261_3) : "l"((const void*)(partials + (((tile_12 * 4 + s_4_1) * 4 + warp) * 4 * 128 + lane * 4))) : "memory");
                                fp_part_1[0 + 0] = __uint_as_float(_v4_261_0);
                                fp_part_1[0 + 1] = __uint_as_float(_v4_261_1);
                                fp_part_1[0 + 2] = __uint_as_float(_v4_261_2);
                                fp_part_1[0 + 3] = __uint_as_float(_v4_261_3);
#else
                                    : "=r"(_v4_267_0), "=r"(_v4_267_1), "=r"(_v4_267_2), "=r"(_v4_267_3) : "l"((const void*)(partials + (((tile_12 * 20 + s_4_1) * 4 + warp) * 4 * 128 + lane * 4))) : "memory");
                                fp_part_1[0 + 0] = __uint_as_float(_v4_267_0);
                                fp_part_1[0 + 1] = __uint_as_float(_v4_267_1);
                                fp_part_1[0 + 2] = __uint_as_float(_v4_267_2);
                                fp_part_1[0 + 3] = __uint_as_float(_v4_267_3);
#endif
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
#if __CUDA_ARCH__ == 1210
                            unsigned _v4_262_0;
                            unsigned _v4_262_1;
                            unsigned _v4_262_2;
                            unsigned _v4_262_3;
#else
                            unsigned _v4_268_0;
                            unsigned _v4_268_1;
                            unsigned _v4_268_2;
                            unsigned _v4_268_3;
#endif
                            asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
#if __CUDA_ARCH__ == 1210
                                : "=r"(_v4_262_0), "=r"(_v4_262_1), "=r"(_v4_262_2), "=r"(_v4_262_3) : "l"((const void*)(partials + (((tile_12 * 4 * 4 + warp) * 4 + 2) * 128 + lane * 4))) : "memory");
                            fp_part_1[0 + 0] = __uint_as_float(_v4_262_0);
                            fp_part_1[0 + 1] = __uint_as_float(_v4_262_1);
                            fp_part_1[0 + 2] = __uint_as_float(_v4_262_2);
                            fp_part_1[0 + 3] = __uint_as_float(_v4_262_3);
#else
                                : "=r"(_v4_268_0), "=r"(_v4_268_1), "=r"(_v4_268_2), "=r"(_v4_268_3) : "l"((const void*)(partials + (((tile_12 * 20 * 4 + warp) * 4 + 2) * 128 + lane * 4))) : "memory");
                            fp_part_1[0 + 0] = __uint_as_float(_v4_268_0);
                            fp_part_1[0 + 1] = __uint_as_float(_v4_268_1);
                            fp_part_1[0 + 2] = __uint_as_float(_v4_268_2);
                            fp_part_1[0 + 3] = __uint_as_float(_v4_268_3);
#endif
                        }
                        #pragma unroll
                        for (int j_12_1 = 0; j_12_1 < 4; j_12_1++) {
                            fp_accum_1[8 + j_12_1] = fp_part_1[j_12_1];
                        }
                        #pragma unroll
#if __CUDA_ARCH__ == 1210
                        for (int s_6_1 = 1; s_6_1 < 4; s_6_1++) {
#else
                        for (int s_6_1 = 1; s_6_1 < 20; s_6_1++) {
#endif
                            {
#if __CUDA_ARCH__ == 1210
                                unsigned _v4_263_0;
                                unsigned _v4_263_1;
                                unsigned _v4_263_2;
                                unsigned _v4_263_3;
#else
                                unsigned _v4_269_0;
                                unsigned _v4_269_1;
                                unsigned _v4_269_2;
                                unsigned _v4_269_3;
#endif
                                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
#if __CUDA_ARCH__ == 1210
                                    : "=r"(_v4_263_0), "=r"(_v4_263_1), "=r"(_v4_263_2), "=r"(_v4_263_3) : "l"((const void*)(partials + ((((tile_12 * 4 + s_6_1) * 4 + warp) * 4 + 2) * 128 + lane * 4))) : "memory");
                                fp_part_1[0 + 0] = __uint_as_float(_v4_263_0);
                                fp_part_1[0 + 1] = __uint_as_float(_v4_263_1);
                                fp_part_1[0 + 2] = __uint_as_float(_v4_263_2);
                                fp_part_1[0 + 3] = __uint_as_float(_v4_263_3);
#else
                                    : "=r"(_v4_269_0), "=r"(_v4_269_1), "=r"(_v4_269_2), "=r"(_v4_269_3) : "l"((const void*)(partials + ((((tile_12 * 20 + s_6_1) * 4 + warp) * 4 + 2) * 128 + lane * 4))) : "memory");
                                fp_part_1[0 + 0] = __uint_as_float(_v4_269_0);
                                fp_part_1[0 + 1] = __uint_as_float(_v4_269_1);
                                fp_part_1[0 + 2] = __uint_as_float(_v4_269_2);
                                fp_part_1[0 + 3] = __uint_as_float(_v4_269_3);
#endif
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
                    for (int n8_24 = 0; n8_24 < 2; n8_24++) {
                        if (7 > n8_24 * 8) {
                            if (7 > n8_24 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(z16) + ((n8_24 * 8 + (lane & 3) * 2) * 256 + (tile_12 * 128 + warp * 32 + (lane >> 2)))) = (__half)fp_accum_1[n8_24 * 4];
                            }
                            if (7 > n8_24 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(z16) + ((n8_24 * 8 + (lane & 3) * 2 + 1) * 256 + (tile_12 * 128 + warp * 32 + (lane >> 2)))) = (__half)fp_accum_1[n8_24 * 4 + 1];
                            }
                            if (7 > n8_24 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(z16) + ((n8_24 * 8 + (lane & 3) * 2) * 256 + (tile_12 * 128 + warp * 32 + (lane >> 2) + 8))) = (__half)fp_accum_1[n8_24 * 4 + 2];
                            }
                            if (7 > n8_24 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(z16) + ((n8_24 * 8 + (lane & 3) * 2 + 1) * 256 + (tile_12 * 128 + warp * 32 + (lane >> 2) + 8))) = (__half)fp_accum_1[n8_24 * 4 + 3];
                            }
                        }
                    }
                }
                if (live_1 > 16) {
                    #pragma unroll
                    for (int n8_25 = 0; n8_25 < 2; n8_25++) {
                        if (7 > n8_25 * 8) {
                            if (7 > n8_25 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(z16) + ((n8_25 * 8 + (lane & 3) * 2) * 256 + (tile_12 * 128 + warp * 32 + 16 + (lane >> 2)))) = (__half)fp_accum_1[(2 + n8_25) * 4];
                            }
                            if (7 > n8_25 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(z16) + ((n8_25 * 8 + (lane & 3) * 2 + 1) * 256 + (tile_12 * 128 + warp * 32 + 16 + (lane >> 2)))) = (__half)fp_accum_1[(2 + n8_25) * 4 + 1];
                            }
                            if (7 > n8_25 * 8 + (lane & 3) * 2) {
                                *(reinterpret_cast<__half*>(z16) + ((n8_25 * 8 + (lane & 3) * 2) * 256 + (tile_12 * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = (__half)fp_accum_1[(2 + n8_25) * 4 + 2];
                            }
                            if (7 > n8_25 * 8 + (lane & 3) * 2 + 1) {
                                *(reinterpret_cast<__half*>(z16) + ((n8_25 * 8 + (lane & 3) * 2 + 1) * 256 + (tile_12 * 128 + warp * 32 + 16 + (lane >> 2) + 8))) = (__half)fp_accum_1[(2 + n8_25) * 4 + 3];
                            }
                        }
                    }
                }
            }
        }
    }
    if (warp < 4) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    if (warp == 4) {
        #pragma unroll 1
        for (int load_tile_13 = bid; load_tile_13 < 1940; load_tile_13 += G) {
            if (elect_sync()) {
                #pragma unroll 1
                for (int kt_26 = 0; kt_26 < 20; kt_26++) {
                    mbarrier_wait_hint(w_empty_addr + (w_load) * 8, _phase_w_empty, 10000000);
                    mbarrier_arrive_expect_tx(w_full_addr + (w_load) * 8, 20736);
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3}], [%4], %5;"
                        :: "r"(TW_addr + w_load * 16384), "l"((&lm_W)), "r"(kt_26 * 128), "r"(load_tile_13 * 128),
                           "r"(w_full_addr + (w_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3}], [%4], %5;"
                        :: "r"(TSW_addr + w_load * 2048), "l"((&lm_SW)), "r"(kt_26 * 16), "r"(load_tile_13 * 128),
                           "r"(w_full_addr + (w_load) * 8), "l"(0x12F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3}], [%4], %5;"
                        :: "r"(TX_addr + w_load * 2048), "l"((&XH)), "r"(kt_26 * 128), "r"(0),
                           "r"(w_full_addr + (w_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3}], [%4], %5;"
                        :: "r"(TSX_addr + w_load * 256), "l"((&SXH)), "r"(kt_26 * 16), "r"(0),
                           "r"(w_full_addr + (w_load) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    w_load += 1;
                    if (w_load == 3) { w_load = 0; _phase_w_empty ^= 1; }
                }
            }
        }
    }
    if (warp < 4) {
        alignas(8) float tk_accum[8];
        alignas(8) unsigned int tk_a_frag[8];
        alignas(8) unsigned int tk_b_frag[4];
        alignas(8) unsigned int tk_sfa[2];
        alignas(8) unsigned int tk_sfb[1];
        unsigned long long tk_keys[32];
        unsigned long long tk_pair[2];
        unsigned long long shift32 = 32;
        unsigned long long mask64 = 4294967295ll;
        float s_head = layer_gx[50] * layer_gw[50];
        #pragma unroll
#if __CUDA_ARCH__ == 1210
        for (int s_13 = 0; s_13 < 32; s_13++) {
            tk_keys[s_13] = 0ull;
#else
        for (int s_16 = 0; s_16 < 32; s_16++) {
            tk_keys[s_16] = 0ull;
#endif
        }
        #pragma unroll 1
        for (int tile_13 = bid; tile_13 < 1940; tile_13 += G) {
            #pragma unroll
            for (int r_13 = 0; r_13 < 8; r_13++) {
                tk_accum[r_13] = 0.0f;
            }
            #pragma unroll 1
            for (int kt_27 = 0; kt_27 < 20; kt_27++) {
                mbarrier_wait_hint(w_full_addr + (w_mma) * 8, _phase_w_full, 10000000);
                #pragma unroll
                for (int ks_13 = 0; ks_13 < 4; ks_13++) {
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(tk_a_frag[0]), "=r"(tk_a_frag[1]), "=r"(tk_a_frag[2]), "=r"(tk_a_frag[3])
                        : "r"(TW_addr + w_mma * 16384 + (unsigned int)((warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_13 * 32 + (lane >> 4) * 16 ^ (warp * 32 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                        : "memory");
                    {
#if __CUDA_ARCH__ == 1210
                        uint32_t _mma_sf_lane_264 = ((uint32_t)threadIdx.x) & 31u;
                        uint32_t _mma_sf_row_264 = ((_mma_sf_lane_264 >> 2) + ((_mma_sf_lane_264 & 1u) << 3));
                        uint32_t _mma_sf_addr_264 = (uint32_t)(TSW_addr + w_mma * 2048 + (unsigned int)(warp * 32 * 16 + ks_13 * 4)) + _mma_sf_row_264 * (uint32_t)16;
                        asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(tk_sfa[0]) : "r"(_mma_sf_addr_264) : "memory");
#else
                        uint32_t _mma_sf_lane_270 = ((uint32_t)threadIdx.x) & 31u;
                        uint32_t _mma_sf_row_270 = ((_mma_sf_lane_270 >> 2) + ((_mma_sf_lane_270 & 1u) << 3));
                        uint32_t _mma_sf_addr_270 = (uint32_t)(TSW_addr + w_mma * 2048 + (unsigned int)(warp * 32 * 16 + ks_13 * 4)) + _mma_sf_row_270 * (uint32_t)16;
                        asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(tk_sfa[0]) : "r"(_mma_sf_addr_270) : "memory");
#endif
                    }
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(tk_a_frag[4]), "=r"(tk_a_frag[5]), "=r"(tk_a_frag[6]), "=r"(tk_a_frag[7])
                        : "r"(TW_addr + w_mma * 16384 + (unsigned int)((warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_13 * 32 + (lane >> 4) * 16 ^ (warp * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                        : "memory");
                    {
#if __CUDA_ARCH__ == 1210
                        uint32_t _mma_sf_lane_265 = ((uint32_t)threadIdx.x) & 31u;
                        uint32_t _mma_sf_row_265 = ((_mma_sf_lane_265 >> 2) + ((_mma_sf_lane_265 & 1u) << 3));
                        uint32_t _mma_sf_addr_265 = (uint32_t)(TSW_addr + w_mma * 2048 + (unsigned int)((warp * 32 + 16) * 16 + ks_13 * 4)) + _mma_sf_row_265 * (uint32_t)16;
                        asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(tk_sfa[1]) : "r"(_mma_sf_addr_265) : "memory");
#else
                        uint32_t _mma_sf_lane_271 = ((uint32_t)threadIdx.x) & 31u;
                        uint32_t _mma_sf_row_271 = ((_mma_sf_lane_271 >> 2) + ((_mma_sf_lane_271 & 1u) << 3));
                        uint32_t _mma_sf_addr_271 = (uint32_t)(TSW_addr + w_mma * 2048 + (unsigned int)((warp * 32 + 16) * 16 + ks_13 * 4)) + _mma_sf_row_271 * (uint32_t)16;
                        asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(tk_sfa[1]) : "r"(_mma_sf_addr_271) : "memory");
#endif
                    }
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(tk_b_frag[0]), "=r"(tk_b_frag[1]), "=r"(tk_b_frag[2]), "=r"(tk_b_frag[3])
                        : "r"(TX_addr + w_mma * 2048 + (unsigned int)(((lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks_13 * 32 + (lane >> 3 & 1) * 16 ^ ((lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
                        : "memory");
                    {
#if __CUDA_ARCH__ == 1210
                        uint32_t _mma_sf_lane_266 = ((uint32_t)threadIdx.x) & 31u;
                        uint32_t _mma_sf_row_266 = (_mma_sf_lane_266 >> 2);
                        uint32_t _mma_sf_addr_266 = (uint32_t)(TSX_addr + w_mma * 256 + (unsigned int)(ks_13 * 4)) + _mma_sf_row_266 * (uint32_t)16;
                        asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(tk_sfb[0]) : "r"(_mma_sf_addr_266) : "memory");
#else
                        uint32_t _mma_sf_lane_272 = ((uint32_t)threadIdx.x) & 31u;
                        uint32_t _mma_sf_row_272 = (_mma_sf_lane_272 >> 2);
                        uint32_t _mma_sf_addr_272 = (uint32_t)(TSX_addr + w_mma * 256 + (unsigned int)(ks_13 * 4)) + _mma_sf_row_272 * (uint32_t)16;
                        asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(tk_sfb[0]) : "r"(_mma_sf_addr_272) : "memory");
#endif
                    }
                    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                        : "+f"(tk_accum[0]), "+f"(tk_accum[1]), "+f"(tk_accum[2]), "+f"(tk_accum[3])
                        : "r"(tk_a_frag[0]), "r"(tk_a_frag[1]), "r"(tk_a_frag[2]), "r"(tk_a_frag[3]), "r"(tk_b_frag[0]), "r"(tk_b_frag[1]), "r"((uint32_t)(tk_sfa[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(tk_sfb[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                        : "+f"(tk_accum[4]), "+f"(tk_accum[(4) + 1]), "+f"(tk_accum[(4) + 2]), "+f"(tk_accum[(4) + 3])
                        : "r"(tk_a_frag[4]), "r"(tk_a_frag[(4) + 1]), "r"(tk_a_frag[(4) + 2]), "r"(tk_a_frag[(4) + 3]), "r"(tk_b_frag[0]), "r"(tk_b_frag[1]), "r"((uint32_t)(tk_sfa[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(tk_sfb[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (elect_sync()) {
                    mbarrier_arrive(w_empty_addr + (w_mma) * 8);
                }
                w_mma += 1;
                if (w_mma == 3) { w_mma = 0; _phase_w_full ^= 1; }
            }
            #pragma unroll
            for (int mm = 0; mm < 2; mm++) {
                #pragma unroll
                for (int jh = 0; jh < 2; jh++) {
                    #pragma unroll
                    for (int jj = 0; jj < 2; jj++) {
#if __CUDA_ARCH__ == 1210
                        uint32_t _amf_u_267 = __float_as_uint(tk_accum[mm * 4 + jh * 2 + jj] * s_head);
                        uint32_t _amf_mask_267 = -int32_t(_amf_u_267 >> 31) | 0x80000000u;
                        unsigned int code = _amf_u_267 ^ _amf_mask_267;
#else
                        uint32_t _amf_u_273 = __float_as_uint(tk_accum[mm * 4 + jh * 2 + jj] * s_head);
                        uint32_t _amf_mask_273 = -int32_t(_amf_u_273 >> 31) | 0x80000000u;
                        unsigned int code = _amf_u_273 ^ _amf_mask_273;
#endif
                        if (code == 2147483647) {
                            code = 2147483648u;
                        }
                        unsigned long long key = (unsigned long long)code << shift32 | mask64 - (unsigned long long)(tile_13 * 128 + warp * 32 + mm * 16 + (lane >> 2) + jh * 8);
                        if (key > tk_keys[jj * 16 + 15]) {
                            #pragma unroll
                            for (int i_66 = 0; i_66 < 16; i_66++) {
                                unsigned long long held = tk_keys[jj * 16 + i_66];
                                tk_keys[jj * 16 + i_66] = ((key > held) ? key : held);
                                key = ((key > held) ? held : key);
                            }
                        }
                    }
                }
            }
        }
        #pragma unroll
#if __CUDA_ARCH__ == 1210
        for (int s_14 = 0; s_14 < 2; s_14++) {
#else
        for (int s_17 = 0; s_17 < 2; s_17++) {
#endif
            #pragma unroll 1
            for (int r_14 = 0; r_14 < 16; r_14++) {
                unsigned long long warp_win = 0ull;
#if __CUDA_ARCH__ == 1210
                unsigned long long head_1 = tk_keys[s_14 * 16];
#else
                unsigned long long head_1 = tk_keys[s_17 * 16];
#endif
                warp_win = head_1;
                #pragma unroll
                for (int b = 0; b < 3; b++) {
                    unsigned int peer_hi = __shfl_xor_sync(0xFFFFFFFF, (unsigned int)(warp_win >> shift32), 4 << b);
                    unsigned int peer_lo = __shfl_xor_sync(0xFFFFFFFF, (unsigned int)(warp_win & mask64), 4 << b);
                    unsigned long long peer = (unsigned long long)peer_hi << shift32 | (unsigned long long)peer_lo;
                    warp_win = ((peer > warp_win) ? peer : warp_win);
                }
                if (head_1 == warp_win) {
                    #pragma unroll
                    for (int i_67 = 0; i_67 < 15; i_67++) {
#if __CUDA_ARCH__ == 1210
                        tk_keys[s_14 * 16 + i_67] = tk_keys[s_14 * 16 + (i_67 + 1)];
#else
                        tk_keys[s_17 * 16 + i_67] = tk_keys[s_17 * 16 + (i_67 + 1)];
#endif
                    }
#if __CUDA_ARCH__ == 1210
                    tk_keys[s_14 * 16 + 15] = 0ull;
#else
                    tk_keys[s_17 * 16 + 15] = 0ull;
#endif
                }
                if (lane < 4) {
#if __CUDA_ARCH__ == 1210
                    tk_red[((2 * lane + s_14) * 4 + warp) * 16 + r_14] = warp_win;
#else
                    tk_red[((2 * lane + s_17) * 4 + warp) * 16 + r_14] = warp_win;
#endif
                }
            }
        }
        asm volatile("barrier.sync 1, 128;" ::: "memory");
        #pragma unroll
#if __CUDA_ARCH__ == 1210
        for (int j_19 = 0; j_19 < 4; j_19++) {
            int entry = tid + j_19 * 128;
#else
        for (int j_25 = 0; j_25 < 4; j_25++) {
            int entry = tid + j_25 * 128;
#endif
            unsigned long long mine = tk_red[entry];
            int row_first = entry >> 6 << 6;
            int rank = 0;
            #pragma unroll 8
            for (int o_0 = 0; o_0 < 64; o_0++) {
                unsigned long long other = tk_red[row_first + o_0];
                if (other > mine) {
                    rank = rank + 1;
                }
                if (other == mine) {
                    if (row_first + o_0 < entry) {
                        rank = rank + 1;
                    }
                }
            }
            if (rank < 16) {
                *(reinterpret_cast<unsigned long long*>(tk_partials) + ((bid * 8 + (entry >> 6)) * 16 + rank)) = mine;
            }
        }
        __threadfence();
        asm volatile("barrier.sync 1, 128;" ::: "memory");
        if (tid == 0) {
            int is_last = 0;
#if __CUDA_ARCH__ == 1210
            uint32_t arrival_9;
#else
            uint32_t arrival_12;
#endif
            asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
#if __CUDA_ARCH__ == 1210
                : "=r"(arrival_9) : "l"(tk_ticket), "r"(static_cast<uint32_t>((unsigned int)(num_bids - 1))) : "memory");
            if (arrival_9 == (unsigned int)(num_bids - 1)) {
#else
                : "=r"(arrival_12) : "l"(tk_ticket), "r"(static_cast<uint32_t>((unsigned int)(num_bids - 1))) : "memory");
            if (arrival_12 == (unsigned int)(num_bids - 1)) {
#endif
                is_last = 1;
            }
            tk_last[0] = is_last;
        }
        asm volatile("barrier.sync 1, 128;" ::: "memory");
        if (tk_last[0] != 0) {
            __threadfence();
            #pragma unroll
            for (int rr = 0; rr < 2; rr++) {
                int row_9 = warp + rr * 4;
                #pragma unroll
                for (int z = 0; z < 16; z++) {
                    tk_keys[z] = 0ull;
                }
                #pragma unroll 1
                for (int c_0 = lane; c_0 < num_bids; c_0 += 32) {
                    #pragma unroll
                    for (int q_4 = 0; q_4 < 8; q_4++) {
                        {
#if __CUDA_ARCH__ == 1210
                            unsigned long long _u64x2_268_0;
                            unsigned long long _u64x2_268_1;
#else
                            unsigned long long _u64x2_274_0;
                            unsigned long long _u64x2_274_1;
#endif
                            asm volatile("ld.global.cg.v2.u64 {%0, %1}, [%2];"
#if __CUDA_ARCH__ == 1210
                                : "=l"(_u64x2_268_0), "=l"(_u64x2_268_1) : "l"((const void*)(tk_partials + ((c_0 * 8 + row_9) * 16 + q_4 * 2))) : "memory");
                            tk_pair[0 + 0] = _u64x2_268_0;
                            tk_pair[0 + 1] = _u64x2_268_1;
#else
                                : "=l"(_u64x2_274_0), "=l"(_u64x2_274_1) : "l"((const void*)(tk_partials + ((c_0 * 8 + row_9) * 16 + q_4 * 2))) : "memory");
                            tk_pair[0 + 0] = _u64x2_274_0;
                            tk_pair[0 + 1] = _u64x2_274_1;
#endif
                        }
                        #pragma unroll
                        for (int h_40 = 0; h_40 < 2; h_40++) {
                            unsigned long long cand = tk_pair[h_40];
                            if (cand > tk_keys[15]) {
                                #pragma unroll
                                for (int i_68 = 0; i_68 < 16; i_68++) {
                                    unsigned long long held_1 = tk_keys[i_68];
                                    tk_keys[i_68] = ((cand > held_1) ? cand : held_1);
                                    cand = ((cand > held_1) ? held_1 : cand);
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
#if __CUDA_ARCH__ == 1210
                            uint32_t _amf_u_269 = (unsigned int)(grid_win >> shift32);
                            uint32_t _amf_mask_269 = ((_amf_u_269 >> 31) - 1u) | 0x80000000u;
                            float value = __uint_as_float(_amf_u_269 ^ _amf_mask_269);
#else
                            uint32_t _amf_u_275 = (unsigned int)(grid_win >> shift32);
                            uint32_t _amf_mask_275 = ((_amf_u_275 >> 31) - 1u) | 0x80000000u;
                            float value = __uint_as_float(_amf_u_275 ^ _amf_mask_275);
#endif
                            if (logit_mult != 1.0f) {
                                value = value * logit_mult;
                            }
                            if (logit_softcap > 0.0f) {
#if __CUDA_ARCH__ == 1210
                                float _fdiv_271 = __fdiv_rn(value, logit_softcap);
                                float _tanh_270 = tanhf(_fdiv_271);
                                value = _tanh_270 * logit_softcap;
#else
                                float _fdiv_277 = __fdiv_rn(value, logit_softcap);
                                float _tanh_276 = tanhf(_fdiv_277);
                                value = _tanh_276 * logit_softcap;
#endif
                            }
                            *(reinterpret_cast<int*>(support_ids) + (row_9 * 16 + rd)) = (int)(mask64 - (grid_win & mask64));
                            *(reinterpret_cast<float*>(unary_values) + (row_9 * 16 + rd)) = value;
                        }
                    }
                }
            }
        }
    }

    // Cleanup
    __syncthreads();
}

} // extern "C"
