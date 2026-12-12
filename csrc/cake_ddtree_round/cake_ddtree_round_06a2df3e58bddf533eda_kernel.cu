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






__device__ __forceinline__ float mul_f32_rn_noftz(float a, float b) {
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

extern "C" {

__global__ __launch_bounds__(160, LAUNCH_MIN_BLOCKS) void
kernel_cake_ddtree_round_06a2df3e58bddf533eda(const __grid_constant__ CUtensorMap Y, const __grid_constant__ CUtensorMap WA, const __grid_constant__ CUtensorMap WB, float* __restrict__ a_log, __half* __restrict__ dt_bias, float* __restrict__ alpha, float* __restrict__ beta, unsigned int* __restrict__ ab, int rows)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int mbar_base = smem;
    #define full_addr (mbar_base + 0)
    #define empty_addr (mbar_base + 32)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    __half* W_stage = reinterpret_cast<__half*>(smem_raw + 1024);
    const int W_addr = smem + 1024;
    __half* X_stage = reinterpret_cast<__half*>(smem_raw + 50176);
    const int X_addr = smem + 50176;

    // Mbarrier init (8 barriers at smem_raw[0..64))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // --- pipeline 'ring' ---
            // full: 4 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            mbarrier_init(smem + 8, 1);
            mbarrier_init(smem + 16, 1);
            mbarrier_init(smem + 24, 1);
            // empty: 4 barriers, init_count=4
            mbarrier_init(smem + 32, 4);
            mbarrier_init(smem + 40, 4);
            mbarrier_init(smem + 48, 4);
            mbarrier_init(smem + 56, 4);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncthreads();

    // ---- Role: producer ----
    if (warp == 0) {
        { // producer_main
            unsigned int load_stage = 0;
            unsigned int _phase_empty = 1;
            if (elect_sync()) {
                #pragma unroll 1
                for (int kt = 0; kt < 80; kt++) {
                    mbarrier_wait_hint(empty_addr + (load_stage) * 8, _phase_empty, 10000000);
                    mbarrier_arrive_expect_tx(full_addr + (load_stage) * 8, 20480);
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3}], [%4], %5;"
                        :: "r"(W_addr + load_stage * 12288), "l"((&WA)), "r"(kt * 64), "r"(0),
                           "r"(full_addr + (load_stage) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3}], [%4], %5;"
                        :: "r"(W_addr + load_stage * 12288 + 6144), "l"((&WB)), "r"(kt * 64), "r"(0),
                           "r"(full_addr + (load_stage) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3}], [%4], %5;"
                        :: "r"(X_addr + load_stage * 8192), "l"((&Y)), "r"(kt * 64), "r"(bid * 64),
                           "r"(full_addr + (load_stage) * 8), "l"(0x12F0000000000000ULL) : "memory");
                    load_stage += 1;
                    if (load_stage == 4) { load_stage = 0; _phase_empty ^= 1; }
                }
            }
        }
    }
    // ---- Role: mma ----
    if (warp >= 1 && warp <= 4) {
        { // mma_main
            unsigned int mma_stage = 0;
            int warp_id_in_role = warp - 1;
            int warp_1 = warp_id_in_role;
            int wm = warp_1 >> 1;
            int wn = warp_1 & 1;
            alignas(8) float acc[48];
            alignas(8) float part[48];
            alignas(8) unsigned int a_frag[8];
            alignas(8) unsigned int b_frag[12];
            #pragma unroll
            for (int r = 0; r < 48; r++) {
                acc[r] = 0.0f;
            }
            unsigned int _phase_full = 0;
            #pragma unroll 1
            for (int chain = 0; chain < 16; chain++) {
                #pragma unroll
                for (int r_1 = 0; r_1 < 48; r_1++) {
                    part[r_1] = 0.0f;
                }
                #pragma unroll 1
                for (int kt_1 = 0; kt_1 < 5; kt_1++) {
                    mbarrier_wait_hint(full_addr + (mma_stage) * 8, _phase_full, 10000000);
                    #pragma unroll
                    for (int ks = 0; ks < 4; ks++) {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(a_frag[0]), "=r"(a_frag[1]), "=r"(a_frag[2]), "=r"(a_frag[3])
                            : "r"(X_addr + mma_stage * 8192 + (unsigned int)((wm * 2 * 16 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks * 32 + (lane >> 4) * 16 ^ (wm * 2 * 16 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(a_frag[4]), "=r"(a_frag[5]), "=r"(a_frag[6]), "=r"(a_frag[7])
                            : "r"(X_addr + mma_stage * 8192 + (unsigned int)(((wm * 2 + 1) * 16 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks * 32 + (lane >> 4) * 16 ^ ((wm * 2 + 1) * 16 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(b_frag[0]), "=r"(b_frag[1]), "=r"(b_frag[2]), "=r"(b_frag[3])
                            : "r"(W_addr + mma_stage * 12288 + (unsigned int)((wn * 48 + (lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks * 32 + (lane >> 3 & 1) * 16 ^ (wn * 48 + (lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(b_frag[4]), "=r"(b_frag[5]), "=r"(b_frag[6]), "=r"(b_frag[7])
                            : "r"(W_addr + mma_stage * 12288 + (unsigned int)((wn * 48 + 16 + (lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks * 32 + (lane >> 3 & 1) * 16 ^ (wn * 48 + 16 + (lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(b_frag[8]), "=r"(b_frag[9]), "=r"(b_frag[10]), "=r"(b_frag[11])
                            : "r"(W_addr + mma_stage * 12288 + (unsigned int)((wn * 48 + 32 + (lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks * 32 + (lane >> 3 & 1) * 16 ^ (wn * 48 + 32 + (lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(part[0]), "+f"(part[1]), "+f"(part[2]), "+f"(part[3])
                            : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b_frag[0]), "r"(b_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(part[4]), "+f"(part[(4) + 1]), "+f"(part[(4) + 2]), "+f"(part[(4) + 3])
                            : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b_frag[2]), "r"(b_frag[(2) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(part[8]), "+f"(part[(8) + 1]), "+f"(part[(8) + 2]), "+f"(part[(8) + 3])
                            : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b_frag[4]), "r"(b_frag[(4) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(part[12]), "+f"(part[(12) + 1]), "+f"(part[(12) + 2]), "+f"(part[(12) + 3])
                            : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b_frag[6]), "r"(b_frag[(6) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(part[16]), "+f"(part[(16) + 1]), "+f"(part[(16) + 2]), "+f"(part[(16) + 3])
                            : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b_frag[8]), "r"(b_frag[(8) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(part[20]), "+f"(part[(20) + 1]), "+f"(part[(20) + 2]), "+f"(part[(20) + 3])
                            : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b_frag[10]), "r"(b_frag[(10) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(part[24]), "+f"(part[(24) + 1]), "+f"(part[(24) + 2]), "+f"(part[(24) + 3])
                            : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[0]), "r"(b_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(part[28]), "+f"(part[(28) + 1]), "+f"(part[(28) + 2]), "+f"(part[(28) + 3])
                            : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[2]), "r"(b_frag[(2) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(part[32]), "+f"(part[(32) + 1]), "+f"(part[(32) + 2]), "+f"(part[(32) + 3])
                            : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[4]), "r"(b_frag[(4) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(part[36]), "+f"(part[(36) + 1]), "+f"(part[(36) + 2]), "+f"(part[(36) + 3])
                            : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[6]), "r"(b_frag[(6) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(part[40]), "+f"(part[(40) + 1]), "+f"(part[(40) + 2]), "+f"(part[(40) + 3])
                            : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[8]), "r"(b_frag[(8) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(part[44]), "+f"(part[(44) + 1]), "+f"(part[(44) + 2]), "+f"(part[(44) + 3])
                            : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[10]), "r"(b_frag[(10) + 1]));
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        mbarrier_arrive(empty_addr + (mma_stage) * 8);
                    }
                    mma_stage += 1;
                    if (mma_stage == 4) { mma_stage = 0; _phase_full ^= 1; }
                }
                #pragma unroll
                for (int r_2 = 0; r_2 < 48; r_2++) {
                    acc[r_2] = acc[r_2] + part[r_2];
                }
            }
            alignas(8) unsigned int words[24];
            alignas(8) float dtv[12];
            alignas(8) float nav[12];
            #pragma unroll
            for (int _lp = 0; _lp < 24; _lp++) {
                __half2 _h2 = __float22half2_rn(make_float2(acc[_lp*2 + 0], acc[_lp*2+1 + 0]));
                words[_lp] = *(uint32_t*)&_h2;
            }
            #pragma unroll
            for (int _pair = 0; _pair < 24; _pair++) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 h_lo, h_hi;\n\t"
                    ".reg .b32 f_lo, f_hi;\n\t"
                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                    "}\n"
                    : "=l"(*reinterpret_cast<unsigned long long*>(&acc[_pair * 2]))
                    : "r"(words[_pair]));
            }
            if (wn == 0) {
                dtv[0] = (float)dt_bias[(lane & 3) * 2];
                float _exp_1 = expf(a_log[(lane & 3) * 2]);
                float _neg_0;
                asm("neg.f32 %0, %1;" : "=f"(_neg_0) : "f"(_exp_1));
                nav[0] = _neg_0;
                dtv[1] = (float)dt_bias[(lane & 3) * 2 + 1];
                float _exp_3 = expf(a_log[(lane & 3) * 2 + 1]);
                float _neg_2;
                asm("neg.f32 %0, %1;" : "=f"(_neg_2) : "f"(_exp_3));
                nav[1] = _neg_2;
                dtv[2] = (float)dt_bias[8 + (lane & 3) * 2];
                float _exp_5 = expf(a_log[8 + (lane & 3) * 2]);
                float _neg_4;
                asm("neg.f32 %0, %1;" : "=f"(_neg_4) : "f"(_exp_5));
                nav[2] = _neg_4;
                dtv[3] = (float)dt_bias[8 + (lane & 3) * 2 + 1];
                float _exp_7 = expf(a_log[8 + (lane & 3) * 2 + 1]);
                float _neg_6;
                asm("neg.f32 %0, %1;" : "=f"(_neg_6) : "f"(_exp_7));
                nav[3] = _neg_6;
                dtv[4] = (float)dt_bias[16 + (lane & 3) * 2];
                float _exp_9 = expf(a_log[16 + (lane & 3) * 2]);
                float _neg_8;
                asm("neg.f32 %0, %1;" : "=f"(_neg_8) : "f"(_exp_9));
                nav[4] = _neg_8;
                dtv[5] = (float)dt_bias[16 + (lane & 3) * 2 + 1];
                float _exp_11 = expf(a_log[16 + (lane & 3) * 2 + 1]);
                float _neg_10;
                asm("neg.f32 %0, %1;" : "=f"(_neg_10) : "f"(_exp_11));
                nav[5] = _neg_10;
                dtv[6] = (float)dt_bias[24 + (lane & 3) * 2];
                float _exp_13 = expf(a_log[24 + (lane & 3) * 2]);
                float _neg_12;
                asm("neg.f32 %0, %1;" : "=f"(_neg_12) : "f"(_exp_13));
                nav[6] = _neg_12;
                dtv[7] = (float)dt_bias[24 + (lane & 3) * 2 + 1];
                float _exp_15 = expf(a_log[24 + (lane & 3) * 2 + 1]);
                float _neg_14;
                asm("neg.f32 %0, %1;" : "=f"(_neg_14) : "f"(_exp_15));
                nav[7] = _neg_14;
                dtv[8] = (float)dt_bias[32 + (lane & 3) * 2];
                float _exp_17 = expf(a_log[32 + (lane & 3) * 2]);
                float _neg_16;
                asm("neg.f32 %0, %1;" : "=f"(_neg_16) : "f"(_exp_17));
                nav[8] = _neg_16;
                dtv[9] = (float)dt_bias[32 + (lane & 3) * 2 + 1];
                float _exp_19 = expf(a_log[32 + (lane & 3) * 2 + 1]);
                float _neg_18;
                asm("neg.f32 %0, %1;" : "=f"(_neg_18) : "f"(_exp_19));
                nav[9] = _neg_18;
                dtv[10] = (float)dt_bias[40 + (lane & 3) * 2];
                float _exp_21 = expf(a_log[40 + (lane & 3) * 2]);
                float _neg_20;
                asm("neg.f32 %0, %1;" : "=f"(_neg_20) : "f"(_exp_21));
                nav[10] = _neg_20;
                dtv[11] = (float)dt_bias[40 + (lane & 3) * 2 + 1];
                float _exp_23 = expf(a_log[40 + (lane & 3) * 2 + 1]);
                float _neg_22;
                asm("neg.f32 %0, %1;" : "=f"(_neg_22) : "f"(_exp_23));
                nav[11] = _neg_22;
                #pragma unroll
                for (int r_3 = 0; r_3 < 48; r_3++) {
                    float x;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(x) : "f"(acc[r_3]), "f"(dtv[r_3 / 4 % 6 * 2 + r_3 % 2]));
                    float _exp_25 = expf(x);
                    float _log1p_24 = log1pf(_exp_25);
                    float softplus = ((x > 20.0f) ? x : _log1p_24);
                    float _exp_26 = expf(mul_f32_rn_noftz(nav[r_3 / 4 % 6 * 2 + r_3 % 2], softplus));
                    acc[r_3] = _exp_26;
                }
            } else {
                #pragma unroll
                for (int r_4 = 0; r_4 < 48; r_4++) {
                    float _neg_30;
                    asm("neg.f32 %0, %1;" : "=f"(_neg_30) : "f"(acc[r_4]));
                    float _exp_29 = expf(_neg_30);
                    float _add_28;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_28) : "f"(_exp_29), "f"(1.0f));
                    float _fdiv_27 = __fdiv_rn(1.0f, _add_28);
                    acc[r_4] = _fdiv_27;
                }
            }
            if (wn == 0) {
                if (bid * 64 + wm * 2 * 16 + (lane >> 2) < rows) {
                    {
                        float2 _v2 = make_float2(acc[0 + 0], acc[0 + 1]);
                        *reinterpret_cast<float2*>(alpha + (bid * 64 + wm * 2 * 16 + (lane >> 2)) * 48 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[4 + 0], acc[4 + 1]);
                        *reinterpret_cast<float2*>(alpha + (bid * 64 + wm * 2 * 16 + (lane >> 2)) * 48 + 8 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[8 + 0], acc[8 + 1]);
                        *reinterpret_cast<float2*>(alpha + (bid * 64 + wm * 2 * 16 + (lane >> 2)) * 48 + 16 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[12 + 0], acc[12 + 1]);
                        *reinterpret_cast<float2*>(alpha + (bid * 64 + wm * 2 * 16 + (lane >> 2)) * 48 + 24 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[16 + 0], acc[16 + 1]);
                        *reinterpret_cast<float2*>(alpha + (bid * 64 + wm * 2 * 16 + (lane >> 2)) * 48 + 32 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[20 + 0], acc[20 + 1]);
                        *reinterpret_cast<float2*>(alpha + (bid * 64 + wm * 2 * 16 + (lane >> 2)) * 48 + 40 + (lane & 3) * 2) = _v2;
                    }
                }
                if (bid * 64 + wm * 2 * 16 + (lane >> 2) + 8 < rows) {
                    {
                        float2 _v2 = make_float2(acc[2 + 0], acc[2 + 1]);
                        *reinterpret_cast<float2*>(alpha + (bid * 64 + wm * 2 * 16 + (lane >> 2) + 8) * 48 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[6 + 0], acc[6 + 1]);
                        *reinterpret_cast<float2*>(alpha + (bid * 64 + wm * 2 * 16 + (lane >> 2) + 8) * 48 + 8 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[10 + 0], acc[10 + 1]);
                        *reinterpret_cast<float2*>(alpha + (bid * 64 + wm * 2 * 16 + (lane >> 2) + 8) * 48 + 16 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[14 + 0], acc[14 + 1]);
                        *reinterpret_cast<float2*>(alpha + (bid * 64 + wm * 2 * 16 + (lane >> 2) + 8) * 48 + 24 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[18 + 0], acc[18 + 1]);
                        *reinterpret_cast<float2*>(alpha + (bid * 64 + wm * 2 * 16 + (lane >> 2) + 8) * 48 + 32 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[22 + 0], acc[22 + 1]);
                        *reinterpret_cast<float2*>(alpha + (bid * 64 + wm * 2 * 16 + (lane >> 2) + 8) * 48 + 40 + (lane & 3) * 2) = _v2;
                    }
                }
                if (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2) < rows) {
                    {
                        float2 _v2 = make_float2(acc[24 + 0], acc[24 + 1]);
                        *reinterpret_cast<float2*>(alpha + (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2)) * 48 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[28 + 0], acc[28 + 1]);
                        *reinterpret_cast<float2*>(alpha + (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2)) * 48 + 8 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[32 + 0], acc[32 + 1]);
                        *reinterpret_cast<float2*>(alpha + (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2)) * 48 + 16 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[36 + 0], acc[36 + 1]);
                        *reinterpret_cast<float2*>(alpha + (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2)) * 48 + 24 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[40 + 0], acc[40 + 1]);
                        *reinterpret_cast<float2*>(alpha + (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2)) * 48 + 32 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[44 + 0], acc[44 + 1]);
                        *reinterpret_cast<float2*>(alpha + (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2)) * 48 + 40 + (lane & 3) * 2) = _v2;
                    }
                }
                if (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2) + 8 < rows) {
                    {
                        float2 _v2 = make_float2(acc[26 + 0], acc[26 + 1]);
                        *reinterpret_cast<float2*>(alpha + (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2) + 8) * 48 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[30 + 0], acc[30 + 1]);
                        *reinterpret_cast<float2*>(alpha + (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2) + 8) * 48 + 8 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[34 + 0], acc[34 + 1]);
                        *reinterpret_cast<float2*>(alpha + (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2) + 8) * 48 + 16 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[38 + 0], acc[38 + 1]);
                        *reinterpret_cast<float2*>(alpha + (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2) + 8) * 48 + 24 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[42 + 0], acc[42 + 1]);
                        *reinterpret_cast<float2*>(alpha + (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2) + 8) * 48 + 32 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[46 + 0], acc[46 + 1]);
                        *reinterpret_cast<float2*>(alpha + (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2) + 8) * 48 + 40 + (lane & 3) * 2) = _v2;
                    }
                }
            } else {
                if (bid * 64 + wm * 2 * 16 + (lane >> 2) < rows) {
                    {
                        float2 _v2 = make_float2(acc[0 + 0], acc[0 + 1]);
                        *reinterpret_cast<float2*>(beta + (bid * 64 + wm * 2 * 16 + (lane >> 2)) * 48 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[4 + 0], acc[4 + 1]);
                        *reinterpret_cast<float2*>(beta + (bid * 64 + wm * 2 * 16 + (lane >> 2)) * 48 + 8 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[8 + 0], acc[8 + 1]);
                        *reinterpret_cast<float2*>(beta + (bid * 64 + wm * 2 * 16 + (lane >> 2)) * 48 + 16 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[12 + 0], acc[12 + 1]);
                        *reinterpret_cast<float2*>(beta + (bid * 64 + wm * 2 * 16 + (lane >> 2)) * 48 + 24 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[16 + 0], acc[16 + 1]);
                        *reinterpret_cast<float2*>(beta + (bid * 64 + wm * 2 * 16 + (lane >> 2)) * 48 + 32 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[20 + 0], acc[20 + 1]);
                        *reinterpret_cast<float2*>(beta + (bid * 64 + wm * 2 * 16 + (lane >> 2)) * 48 + 40 + (lane & 3) * 2) = _v2;
                    }
                }
                if (bid * 64 + wm * 2 * 16 + (lane >> 2) + 8 < rows) {
                    {
                        float2 _v2 = make_float2(acc[2 + 0], acc[2 + 1]);
                        *reinterpret_cast<float2*>(beta + (bid * 64 + wm * 2 * 16 + (lane >> 2) + 8) * 48 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[6 + 0], acc[6 + 1]);
                        *reinterpret_cast<float2*>(beta + (bid * 64 + wm * 2 * 16 + (lane >> 2) + 8) * 48 + 8 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[10 + 0], acc[10 + 1]);
                        *reinterpret_cast<float2*>(beta + (bid * 64 + wm * 2 * 16 + (lane >> 2) + 8) * 48 + 16 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[14 + 0], acc[14 + 1]);
                        *reinterpret_cast<float2*>(beta + (bid * 64 + wm * 2 * 16 + (lane >> 2) + 8) * 48 + 24 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[18 + 0], acc[18 + 1]);
                        *reinterpret_cast<float2*>(beta + (bid * 64 + wm * 2 * 16 + (lane >> 2) + 8) * 48 + 32 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[22 + 0], acc[22 + 1]);
                        *reinterpret_cast<float2*>(beta + (bid * 64 + wm * 2 * 16 + (lane >> 2) + 8) * 48 + 40 + (lane & 3) * 2) = _v2;
                    }
                }
                if (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2) < rows) {
                    {
                        float2 _v2 = make_float2(acc[24 + 0], acc[24 + 1]);
                        *reinterpret_cast<float2*>(beta + (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2)) * 48 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[28 + 0], acc[28 + 1]);
                        *reinterpret_cast<float2*>(beta + (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2)) * 48 + 8 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[32 + 0], acc[32 + 1]);
                        *reinterpret_cast<float2*>(beta + (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2)) * 48 + 16 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[36 + 0], acc[36 + 1]);
                        *reinterpret_cast<float2*>(beta + (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2)) * 48 + 24 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[40 + 0], acc[40 + 1]);
                        *reinterpret_cast<float2*>(beta + (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2)) * 48 + 32 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[44 + 0], acc[44 + 1]);
                        *reinterpret_cast<float2*>(beta + (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2)) * 48 + 40 + (lane & 3) * 2) = _v2;
                    }
                }
                if (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2) + 8 < rows) {
                    {
                        float2 _v2 = make_float2(acc[26 + 0], acc[26 + 1]);
                        *reinterpret_cast<float2*>(beta + (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2) + 8) * 48 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[30 + 0], acc[30 + 1]);
                        *reinterpret_cast<float2*>(beta + (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2) + 8) * 48 + 8 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[34 + 0], acc[34 + 1]);
                        *reinterpret_cast<float2*>(beta + (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2) + 8) * 48 + 16 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[38 + 0], acc[38 + 1]);
                        *reinterpret_cast<float2*>(beta + (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2) + 8) * 48 + 24 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[42 + 0], acc[42 + 1]);
                        *reinterpret_cast<float2*>(beta + (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2) + 8) * 48 + 32 + (lane & 3) * 2) = _v2;
                    }
                    {
                        float2 _v2 = make_float2(acc[46 + 0], acc[46 + 1]);
                        *reinterpret_cast<float2*>(beta + (bid * 64 + (wm * 2 + 1) * 16 + (lane >> 2) + 8) * 48 + 40 + (lane & 3) * 2) = _v2;
                    }
                }
            }
        }
    }

    // Cleanup
}

} // extern "C"
