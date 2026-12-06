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





__device__ __forceinline__ void tma_2d_gmem2smem(
    int dst, const void *tmap_ptr, int x, int y, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global"
        ".mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3}], [%4];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y),
           "r"(mbar_addr) : "memory");
}

extern "C" {

__global__ __launch_bounds__(288, LAUNCH_MIN_BLOCKS) void
kernel_cake_ddtree_round_d62c9a7f0ea272386134(const __grid_constant__ CUtensorMap X, const __grid_constant__ CUtensorMap W, float* __restrict__ y, int rows)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int mbar_base = smem;
    #define full_addr (mbar_base + 0)
    #define empty_addr (mbar_base + 24)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    __half* X_stage = reinterpret_cast<__half*>(smem_raw + 1024);
    const int X_addr = smem + 1024;
    __half* W_stage = reinterpret_cast<__half*>(smem_raw + 50176);
    const int W_addr = smem + 50176;

    // Mbarrier init (6 barriers at smem_raw[0..48))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // --- pipeline 'ring' ---
            // full: 3 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            mbarrier_init(smem + 8, 1);
            mbarrier_init(smem + 16, 1);
            // empty: 3 barriers, init_count=8
            mbarrier_init(smem + 24, 8);
            mbarrier_init(smem + 32, 8);
            mbarrier_init(smem + 40, 8);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncthreads();

    // ---- Role: producer ----
    if (warp == 0) {
        { // producer_main
            unsigned int load_stage = 0;
            int tm = 0;
            int tn = 0;
            int row_tiles = (rows + 128 - 1) / 128;
            int first = bid / 320 * 8;
            int width = row_tiles - first;
            if (width > 8) {
                width = 8;
            }
            tm = first + bid % 320 % width;
            tn = bid % 320 / width;
            unsigned int _phase_empty = 1;
            if (elect_sync()) {
                #pragma unroll 1
                for (int kt = 0; kt < 400; kt++) {
                    mbarrier_wait_hint(empty_addr + (load_stage) * 8, _phase_empty, 10000000);
                    mbarrier_arrive_expect_tx(full_addr + (load_stage) * 8, 32768);
                    tma_2d_gmem2smem(X_addr + load_stage * 16384, (&X), kt * 64, tm * 128, full_addr + (load_stage) * 8);
                    tma_2d_gmem2smem(W_addr + load_stage * 16384, (&W), kt * 64, tn * 128, full_addr + (load_stage) * 8);
                    load_stage += 1;
                    if (load_stage == 3) { load_stage = 0; _phase_empty ^= 1; }
                }
            }
        }
    }
    // ---- Role: mma ----
    if (warp >= 1 && warp <= 8) {
        { // mma_main
            unsigned int mma_stage = 0;
            int warp_id_in_role = warp - 1;
            int warp_1 = warp_id_in_role;
            int wm = warp_1 >> 2;
            int wn = warp_1 & 3;
            int tile_m = 0;
            int tile_n = 0;
            int row_tiles_1 = (rows + 128 - 1) / 128;
            int first_1 = bid / 320 * 8;
            int width_1 = row_tiles_1 - first_1;
            if (width_1 > 8) {
                width_1 = 8;
            }
            tile_m = first_1 + bid % 320 % width_1;
            tile_n = bid % 320 / width_1;
            alignas(8) float acc[64];
            alignas(8) float part[64];
            alignas(8) unsigned int a_frag[16];
            alignas(8) unsigned int b_frag[8];
            #pragma unroll
            for (int r = 0; r < 64; r++) {
                acc[r] = 0.0f;
            }
            unsigned int _phase_full = 0;
            #pragma unroll 1
            for (int chain = 0; chain < 80; chain++) {
                #pragma unroll
                for (int r_1 = 0; r_1 < 64; r_1++) {
                    part[r_1] = 0.0f;
                }
                #pragma unroll 1
                for (int kt_1 = 0; kt_1 < 5; kt_1++) {
                    mbarrier_wait_hint(full_addr + (mma_stage) * 8, _phase_full, 10000000);
                    #pragma unroll
                    for (int ks = 0; ks < 4; ks++) {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(a_frag[0]), "=r"(a_frag[1]), "=r"(a_frag[2]), "=r"(a_frag[3])
                            : "r"(X_addr + mma_stage * 16384 + (unsigned int)((wm * 64 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks * 32 + (lane >> 4) * 16 ^ (wm * 64 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(a_frag[4]), "=r"(a_frag[5]), "=r"(a_frag[6]), "=r"(a_frag[7])
                            : "r"(X_addr + mma_stage * 16384 + (unsigned int)((wm * 64 + 16 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks * 32 + (lane >> 4) * 16 ^ (wm * 64 + 16 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(a_frag[8]), "=r"(a_frag[9]), "=r"(a_frag[10]), "=r"(a_frag[11])
                            : "r"(X_addr + mma_stage * 16384 + (unsigned int)((wm * 64 + 32 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks * 32 + (lane >> 4) * 16 ^ (wm * 64 + 32 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(a_frag[12]), "=r"(a_frag[13]), "=r"(a_frag[14]), "=r"(a_frag[15])
                            : "r"(X_addr + mma_stage * 16384 + (unsigned int)((wm * 64 + 48 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks * 32 + (lane >> 4) * 16 ^ (wm * 64 + 48 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(b_frag[0]), "=r"(b_frag[1]), "=r"(b_frag[2]), "=r"(b_frag[3])
                            : "r"(W_addr + mma_stage * 16384 + (unsigned int)((wn * 32 + (lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks * 32 + (lane >> 3 & 1) * 16 ^ (wn * 32 + (lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(b_frag[4]), "=r"(b_frag[5]), "=r"(b_frag[6]), "=r"(b_frag[7])
                            : "r"(W_addr + mma_stage * 16384 + (unsigned int)((wn * 32 + 16 + (lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks * 32 + (lane >> 3 & 1) * 16 ^ (wn * 32 + 16 + (lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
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
                            : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[0]), "r"(b_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(part[20]), "+f"(part[(20) + 1]), "+f"(part[(20) + 2]), "+f"(part[(20) + 3])
                            : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[2]), "r"(b_frag[(2) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(part[24]), "+f"(part[(24) + 1]), "+f"(part[(24) + 2]), "+f"(part[(24) + 3])
                            : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[4]), "r"(b_frag[(4) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(part[28]), "+f"(part[(28) + 1]), "+f"(part[(28) + 2]), "+f"(part[(28) + 3])
                            : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[6]), "r"(b_frag[(6) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(part[32]), "+f"(part[(32) + 1]), "+f"(part[(32) + 2]), "+f"(part[(32) + 3])
                            : "r"(a_frag[8]), "r"(a_frag[(8) + 1]), "r"(a_frag[(8) + 2]), "r"(a_frag[(8) + 3]), "r"(b_frag[0]), "r"(b_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(part[36]), "+f"(part[(36) + 1]), "+f"(part[(36) + 2]), "+f"(part[(36) + 3])
                            : "r"(a_frag[8]), "r"(a_frag[(8) + 1]), "r"(a_frag[(8) + 2]), "r"(a_frag[(8) + 3]), "r"(b_frag[2]), "r"(b_frag[(2) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(part[40]), "+f"(part[(40) + 1]), "+f"(part[(40) + 2]), "+f"(part[(40) + 3])
                            : "r"(a_frag[8]), "r"(a_frag[(8) + 1]), "r"(a_frag[(8) + 2]), "r"(a_frag[(8) + 3]), "r"(b_frag[4]), "r"(b_frag[(4) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(part[44]), "+f"(part[(44) + 1]), "+f"(part[(44) + 2]), "+f"(part[(44) + 3])
                            : "r"(a_frag[8]), "r"(a_frag[(8) + 1]), "r"(a_frag[(8) + 2]), "r"(a_frag[(8) + 3]), "r"(b_frag[6]), "r"(b_frag[(6) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(part[48]), "+f"(part[(48) + 1]), "+f"(part[(48) + 2]), "+f"(part[(48) + 3])
                            : "r"(a_frag[12]), "r"(a_frag[(12) + 1]), "r"(a_frag[(12) + 2]), "r"(a_frag[(12) + 3]), "r"(b_frag[0]), "r"(b_frag[1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(part[52]), "+f"(part[(52) + 1]), "+f"(part[(52) + 2]), "+f"(part[(52) + 3])
                            : "r"(a_frag[12]), "r"(a_frag[(12) + 1]), "r"(a_frag[(12) + 2]), "r"(a_frag[(12) + 3]), "r"(b_frag[2]), "r"(b_frag[(2) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(part[56]), "+f"(part[(56) + 1]), "+f"(part[(56) + 2]), "+f"(part[(56) + 3])
                            : "r"(a_frag[12]), "r"(a_frag[(12) + 1]), "r"(a_frag[(12) + 2]), "r"(a_frag[(12) + 3]), "r"(b_frag[4]), "r"(b_frag[(4) + 1]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(part[60]), "+f"(part[(60) + 1]), "+f"(part[(60) + 2]), "+f"(part[(60) + 3])
                            : "r"(a_frag[12]), "r"(a_frag[(12) + 1]), "r"(a_frag[(12) + 2]), "r"(a_frag[(12) + 3]), "r"(b_frag[6]), "r"(b_frag[(6) + 1]));
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        mbarrier_arrive(empty_addr + (mma_stage) * 8);
                    }
                    mma_stage += 1;
                    if (mma_stage == 3) { mma_stage = 0; _phase_full ^= 1; }
                }
                #pragma unroll
                for (int r_2 = 0; r_2 < 64; r_2++) {
                    acc[r_2] = acc[r_2] + part[r_2];
                }
            }
            if (tile_m * 128 + wm * 64 + (lane >> 2) < rows) {
                {
                    float2 _v2 = make_float2(acc[0 + 0], acc[0 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + (lane >> 2)) * 5120 + tile_n * 128 + wn * 32 + (lane & 3) * 2) = _v2;
                }
                {
                    float2 _v2 = make_float2(acc[4 + 0], acc[4 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + (lane >> 2)) * 5120 + tile_n * 128 + wn * 32 + 8 + (lane & 3) * 2) = _v2;
                }
                {
                    float2 _v2 = make_float2(acc[8 + 0], acc[8 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + (lane >> 2)) * 5120 + tile_n * 128 + wn * 32 + 16 + (lane & 3) * 2) = _v2;
                }
                {
                    float2 _v2 = make_float2(acc[12 + 0], acc[12 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + (lane >> 2)) * 5120 + tile_n * 128 + wn * 32 + 24 + (lane & 3) * 2) = _v2;
                }
            }
            if (tile_m * 128 + wm * 64 + (lane >> 2) + 8 < rows) {
                {
                    float2 _v2 = make_float2(acc[2 + 0], acc[2 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + (lane >> 2) + 8) * 5120 + tile_n * 128 + wn * 32 + (lane & 3) * 2) = _v2;
                }
                {
                    float2 _v2 = make_float2(acc[6 + 0], acc[6 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + (lane >> 2) + 8) * 5120 + tile_n * 128 + wn * 32 + 8 + (lane & 3) * 2) = _v2;
                }
                {
                    float2 _v2 = make_float2(acc[10 + 0], acc[10 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + (lane >> 2) + 8) * 5120 + tile_n * 128 + wn * 32 + 16 + (lane & 3) * 2) = _v2;
                }
                {
                    float2 _v2 = make_float2(acc[14 + 0], acc[14 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + (lane >> 2) + 8) * 5120 + tile_n * 128 + wn * 32 + 24 + (lane & 3) * 2) = _v2;
                }
            }
            if (tile_m * 128 + wm * 64 + 16 + (lane >> 2) < rows) {
                {
                    float2 _v2 = make_float2(acc[16 + 0], acc[16 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + 16 + (lane >> 2)) * 5120 + tile_n * 128 + wn * 32 + (lane & 3) * 2) = _v2;
                }
                {
                    float2 _v2 = make_float2(acc[20 + 0], acc[20 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + 16 + (lane >> 2)) * 5120 + tile_n * 128 + wn * 32 + 8 + (lane & 3) * 2) = _v2;
                }
                {
                    float2 _v2 = make_float2(acc[24 + 0], acc[24 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + 16 + (lane >> 2)) * 5120 + tile_n * 128 + wn * 32 + 16 + (lane & 3) * 2) = _v2;
                }
                {
                    float2 _v2 = make_float2(acc[28 + 0], acc[28 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + 16 + (lane >> 2)) * 5120 + tile_n * 128 + wn * 32 + 24 + (lane & 3) * 2) = _v2;
                }
            }
            if (tile_m * 128 + wm * 64 + 16 + (lane >> 2) + 8 < rows) {
                {
                    float2 _v2 = make_float2(acc[18 + 0], acc[18 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + 16 + (lane >> 2) + 8) * 5120 + tile_n * 128 + wn * 32 + (lane & 3) * 2) = _v2;
                }
                {
                    float2 _v2 = make_float2(acc[22 + 0], acc[22 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + 16 + (lane >> 2) + 8) * 5120 + tile_n * 128 + wn * 32 + 8 + (lane & 3) * 2) = _v2;
                }
                {
                    float2 _v2 = make_float2(acc[26 + 0], acc[26 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + 16 + (lane >> 2) + 8) * 5120 + tile_n * 128 + wn * 32 + 16 + (lane & 3) * 2) = _v2;
                }
                {
                    float2 _v2 = make_float2(acc[30 + 0], acc[30 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + 16 + (lane >> 2) + 8) * 5120 + tile_n * 128 + wn * 32 + 24 + (lane & 3) * 2) = _v2;
                }
            }
            if (tile_m * 128 + wm * 64 + 32 + (lane >> 2) < rows) {
                {
                    float2 _v2 = make_float2(acc[32 + 0], acc[32 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + 32 + (lane >> 2)) * 5120 + tile_n * 128 + wn * 32 + (lane & 3) * 2) = _v2;
                }
                {
                    float2 _v2 = make_float2(acc[36 + 0], acc[36 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + 32 + (lane >> 2)) * 5120 + tile_n * 128 + wn * 32 + 8 + (lane & 3) * 2) = _v2;
                }
                {
                    float2 _v2 = make_float2(acc[40 + 0], acc[40 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + 32 + (lane >> 2)) * 5120 + tile_n * 128 + wn * 32 + 16 + (lane & 3) * 2) = _v2;
                }
                {
                    float2 _v2 = make_float2(acc[44 + 0], acc[44 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + 32 + (lane >> 2)) * 5120 + tile_n * 128 + wn * 32 + 24 + (lane & 3) * 2) = _v2;
                }
            }
            if (tile_m * 128 + wm * 64 + 32 + (lane >> 2) + 8 < rows) {
                {
                    float2 _v2 = make_float2(acc[34 + 0], acc[34 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + 32 + (lane >> 2) + 8) * 5120 + tile_n * 128 + wn * 32 + (lane & 3) * 2) = _v2;
                }
                {
                    float2 _v2 = make_float2(acc[38 + 0], acc[38 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + 32 + (lane >> 2) + 8) * 5120 + tile_n * 128 + wn * 32 + 8 + (lane & 3) * 2) = _v2;
                }
                {
                    float2 _v2 = make_float2(acc[42 + 0], acc[42 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + 32 + (lane >> 2) + 8) * 5120 + tile_n * 128 + wn * 32 + 16 + (lane & 3) * 2) = _v2;
                }
                {
                    float2 _v2 = make_float2(acc[46 + 0], acc[46 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + 32 + (lane >> 2) + 8) * 5120 + tile_n * 128 + wn * 32 + 24 + (lane & 3) * 2) = _v2;
                }
            }
            if (tile_m * 128 + wm * 64 + 48 + (lane >> 2) < rows) {
                {
                    float2 _v2 = make_float2(acc[48 + 0], acc[48 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + 48 + (lane >> 2)) * 5120 + tile_n * 128 + wn * 32 + (lane & 3) * 2) = _v2;
                }
                {
                    float2 _v2 = make_float2(acc[52 + 0], acc[52 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + 48 + (lane >> 2)) * 5120 + tile_n * 128 + wn * 32 + 8 + (lane & 3) * 2) = _v2;
                }
                {
                    float2 _v2 = make_float2(acc[56 + 0], acc[56 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + 48 + (lane >> 2)) * 5120 + tile_n * 128 + wn * 32 + 16 + (lane & 3) * 2) = _v2;
                }
                {
                    float2 _v2 = make_float2(acc[60 + 0], acc[60 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + 48 + (lane >> 2)) * 5120 + tile_n * 128 + wn * 32 + 24 + (lane & 3) * 2) = _v2;
                }
            }
            if (tile_m * 128 + wm * 64 + 48 + (lane >> 2) + 8 < rows) {
                {
                    float2 _v2 = make_float2(acc[50 + 0], acc[50 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + 48 + (lane >> 2) + 8) * 5120 + tile_n * 128 + wn * 32 + (lane & 3) * 2) = _v2;
                }
                {
                    float2 _v2 = make_float2(acc[54 + 0], acc[54 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + 48 + (lane >> 2) + 8) * 5120 + tile_n * 128 + wn * 32 + 8 + (lane & 3) * 2) = _v2;
                }
                {
                    float2 _v2 = make_float2(acc[58 + 0], acc[58 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + 48 + (lane >> 2) + 8) * 5120 + tile_n * 128 + wn * 32 + 16 + (lane & 3) * 2) = _v2;
                }
                {
                    float2 _v2 = make_float2(acc[62 + 0], acc[62 + 1]);
                    *reinterpret_cast<float2*>(y + (tile_m * 128 + wm * 64 + 48 + (lane >> 2) + 8) * 5120 + tile_n * 128 + wn * 32 + 24 + (lane & 3) * 2) = _v2;
                }
            }
        }
    }

    // Cleanup
}

} // extern "C"
