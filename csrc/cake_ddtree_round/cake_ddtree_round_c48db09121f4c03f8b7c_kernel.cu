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





__device__ __forceinline__ void tma_2d_gmem2smem(
    int dst, const void *tmap_ptr, int x, int y, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global"
        ".mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3}], [%4];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y),
           "r"(mbar_addr) : "memory");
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

extern "C" {

__global__ __launch_bounds__(320, LAUNCH_MIN_BLOCKS) void
kernel_cake_ddtree_round_c48db09121f4c03f8b7c(const __grid_constant__ CUtensorMap X, const __grid_constant__ CUtensorMap W, float* __restrict__ y, int rows)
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
    #define acc_full_addr (mbar_base + 64)
    #define acc_empty_addr (mbar_base + 80)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    __half* W_stage = reinterpret_cast<__half*>(smem_raw + 1024);
    const int W_addr = smem + 1024;
    __half* X_stage = reinterpret_cast<__half*>(smem_raw + 66560);
    const int X_addr = smem + 66560;

    // Mbarrier init (12 barriers at smem_raw[0..96))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // --- pipeline 'ring' ---
            // full: 4 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            mbarrier_init(smem + 8, 1);
            mbarrier_init(smem + 16, 1);
            mbarrier_init(smem + 24, 1);
            // empty: 4 barriers, init_count=1
            mbarrier_init(smem + 32, 1);
            mbarrier_init(smem + 40, 1);
            mbarrier_init(smem + 48, 1);
            mbarrier_init(smem + 56, 1);
            // --- pipeline 'acc_pipe' ---
            // acc_full: 2 barriers, init_count=1
            mbarrier_init(smem + 64, 1);
            mbarrier_init(smem + 72, 1);
            // acc_empty: 2 barriers, init_count=256
            mbarrier_init(smem + 80, 256);
            mbarrier_init(smem + 88, 256);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();

    // TMEM alloc (512 columns, 512 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 96);
    if (warp == 0) {
        int _tmem_hold = smem + 96;
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(512) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    int m_tile = 0;
    int n_tile = 0;
    int row_tiles = (rows + 256 - 1) / 256;
    int first = bid / 160 * 4;
    int width = row_tiles - first;
    if (width > 4) {
        width = 4;
    }
    m_tile = first + bid % 160 % width;
    n_tile = bid % 160 / width;

    const unsigned int taddr = tmem_addr_storage[0];
    const unsigned int tmem_acc = taddr;

    // ---- Role: producer ----
    if (warp == 0) {
        { // producer_main
            unsigned int load_stage = 0;
            unsigned int _phase_empty = 1;
            #pragma unroll 1
            for (int kt = 0; kt < 400; kt++) {
                mbarrier_wait(empty_addr + (load_stage) * 8, _phase_empty);
                if (elect_sync()) {
                    mbarrier_arrive_expect_tx(full_addr + (load_stage) * 8, 49152);
                    tma_2d_gmem2smem(W_addr + load_stage * 16384, (&W), kt * 64, n_tile * 128, full_addr + (load_stage) * 8);
                    tma_2d_gmem2smem(X_addr + load_stage * 32768, (&X), kt * 64, m_tile * 256, full_addr + (load_stage) * 8);
                }
                load_stage += 1;
                if (load_stage == 4) { load_stage = 0; _phase_empty ^= 1; }
            }
            #pragma unroll
            for (int _tail = 0; _tail < 4; _tail++) {
                mbarrier_wait(empty_addr + (load_stage) * 8, _phase_empty);
                load_stage += 1;
                if (load_stage == 4) { load_stage = 0; _phase_empty ^= 1; }
            }
        }
    }
    // ---- Role: mma ----
    if (warp == 1) {
        { // mma_main
            unsigned int mma_stage = 0;
            unsigned int acc_stage = 0;
            unsigned int _phase_acc_empty = 1;
            unsigned int _phase_full = 0;
            #pragma unroll 1
            for (int chain = 0; chain < 80; chain++) {
                mbarrier_wait(acc_empty_addr + (acc_stage) * 8, _phase_acc_empty);
                asm volatile("tcgen05.fence::after_thread_sync;");
                #pragma unroll 1
                for (int kt_1 = 0; kt_1 < 5; kt_1++) {
                    mbarrier_wait(full_addr + (mma_stage) * 8, _phase_full);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int init_flag = ((kt_1 == 0) ? 1 : 0);
                    uint32_t _elected_0 = elect_sync();
                    int _smem_desc_lo_1 = (((W_addr) >> 4) & 0x3FFF) + (mma_stage) * 1024;
                    int _smem_desc_lo_2 = (((X_addr) >> 4) & 0x3FFF) + (mma_stage) * 2048;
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
                    "mov.b32 id, 138412048;\n\t"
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
                    "}\n"
                    :: "r"(_smem_desc_lo_1), "r"(_smem_desc_lo_2), "r"((tmem_acc + (acc_stage * 256))), "r"(((init_flag) ? 0 : 1)), "r"(_elected_0) : "memory");
                    tcgen05_commit_leader(empty_addr + (mma_stage) * 8, _elected_0);
                    mma_stage += 1;
                    if (mma_stage == 4) { mma_stage = 0; _phase_full ^= 1; }
                }
                elect_commit(acc_full_addr + (acc_stage) * 8);
                acc_stage += 1;
                if (acc_stage == 2) { acc_stage = 0; _phase_acc_empty ^= 1; }
            }
            #pragma unroll
            for (int _tail_1 = 0; _tail_1 < 2; _tail_1++) {
                mbarrier_wait(acc_empty_addr + (acc_stage) * 8, _phase_acc_empty);
                acc_stage += 1;
                if (acc_stage == 2) { acc_stage = 0; _phase_acc_empty ^= 1; }
            }
        }
    }
    // ---- Role: epilogue ----
    if (warp >= 2 && warp <= 9) {
        { // epilogue_main
            unsigned int acc_stage_1 = 0;
            const int quarter = warp % 4;
            int half = (warp - 2) / 4;
            alignas(8) float acc[128];
            alignas(8) float chunk[32];
            #pragma unroll
            for (int i = 0; i < 128; i++) {
                acc[i] = 0.0f;
            }
            unsigned int _phase_acc_full = 0;
            #pragma unroll 1
            for (int chain_1 = 0; chain_1 < 80; chain_1++) {
                int lane_addr = taddr + (unsigned int)(quarter * 32 << 16);
                mbarrier_wait(acc_full_addr + (acc_stage_1) * 8, _phase_acc_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(chunk[0]), "=f"(chunk[1]), "=f"(chunk[2]), "=f"(chunk[3]), "=f"(chunk[4]), "=f"(chunk[5]), "=f"(chunk[6]), "=f"(chunk[7]), "=f"(chunk[8]), "=f"(chunk[9]), "=f"(chunk[10]), "=f"(chunk[11]), "=f"(chunk[12]), "=f"(chunk[13]), "=f"(chunk[14]), "=f"(chunk[15]), "=f"(chunk[16]), "=f"(chunk[17]), "=f"(chunk[18]), "=f"(chunk[19]), "=f"(chunk[20]), "=f"(chunk[21]), "=f"(chunk[22]), "=f"(chunk[23]), "=f"(chunk[24]), "=f"(chunk[25]), "=f"(chunk[26]), "=f"(chunk[27]), "=f"(chunk[28]), "=f"(chunk[29]), "=f"(chunk[30]), "=f"(chunk[31])
                    : "r"(lane_addr + (int)acc_stage_1 * 256 + half * 128));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                #pragma unroll
                for (int i_0 = 0; i_0 < 32; i_0++) {
                    acc[i_0] = acc[i_0] + chunk[i_0];
                }
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(chunk[0]), "=f"(chunk[1]), "=f"(chunk[2]), "=f"(chunk[3]), "=f"(chunk[4]), "=f"(chunk[5]), "=f"(chunk[6]), "=f"(chunk[7]), "=f"(chunk[8]), "=f"(chunk[9]), "=f"(chunk[10]), "=f"(chunk[11]), "=f"(chunk[12]), "=f"(chunk[13]), "=f"(chunk[14]), "=f"(chunk[15]), "=f"(chunk[16]), "=f"(chunk[17]), "=f"(chunk[18]), "=f"(chunk[19]), "=f"(chunk[20]), "=f"(chunk[21]), "=f"(chunk[22]), "=f"(chunk[23]), "=f"(chunk[24]), "=f"(chunk[25]), "=f"(chunk[26]), "=f"(chunk[27]), "=f"(chunk[28]), "=f"(chunk[29]), "=f"(chunk[30]), "=f"(chunk[31])
                    : "r"(lane_addr + (int)acc_stage_1 * 256 + half * 128 + 32));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                #pragma unroll
                for (int i_1 = 0; i_1 < 32; i_1++) {
                    acc[32 + i_1] = acc[32 + i_1] + chunk[i_1];
                }
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(chunk[0]), "=f"(chunk[1]), "=f"(chunk[2]), "=f"(chunk[3]), "=f"(chunk[4]), "=f"(chunk[5]), "=f"(chunk[6]), "=f"(chunk[7]), "=f"(chunk[8]), "=f"(chunk[9]), "=f"(chunk[10]), "=f"(chunk[11]), "=f"(chunk[12]), "=f"(chunk[13]), "=f"(chunk[14]), "=f"(chunk[15]), "=f"(chunk[16]), "=f"(chunk[17]), "=f"(chunk[18]), "=f"(chunk[19]), "=f"(chunk[20]), "=f"(chunk[21]), "=f"(chunk[22]), "=f"(chunk[23]), "=f"(chunk[24]), "=f"(chunk[25]), "=f"(chunk[26]), "=f"(chunk[27]), "=f"(chunk[28]), "=f"(chunk[29]), "=f"(chunk[30]), "=f"(chunk[31])
                    : "r"(lane_addr + (int)acc_stage_1 * 256 + half * 128 + 64));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                #pragma unroll
                for (int i_2 = 0; i_2 < 32; i_2++) {
                    acc[64 + i_2] = acc[64 + i_2] + chunk[i_2];
                }
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(chunk[0]), "=f"(chunk[1]), "=f"(chunk[2]), "=f"(chunk[3]), "=f"(chunk[4]), "=f"(chunk[5]), "=f"(chunk[6]), "=f"(chunk[7]), "=f"(chunk[8]), "=f"(chunk[9]), "=f"(chunk[10]), "=f"(chunk[11]), "=f"(chunk[12]), "=f"(chunk[13]), "=f"(chunk[14]), "=f"(chunk[15]), "=f"(chunk[16]), "=f"(chunk[17]), "=f"(chunk[18]), "=f"(chunk[19]), "=f"(chunk[20]), "=f"(chunk[21]), "=f"(chunk[22]), "=f"(chunk[23]), "=f"(chunk[24]), "=f"(chunk[25]), "=f"(chunk[26]), "=f"(chunk[27]), "=f"(chunk[28]), "=f"(chunk[29]), "=f"(chunk[30]), "=f"(chunk[31])
                    : "r"(lane_addr + (int)acc_stage_1 * 256 + half * 128 + 96));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(acc_empty_addr + (acc_stage_1) * 8);
                #pragma unroll
                for (int i_3 = 0; i_3 < 32; i_3++) {
                    acc[96 + i_3] = acc[96 + i_3] + chunk[i_3];
                }
                acc_stage_1 += 1;
                if (acc_stage_1 == 2) { acc_stage_1 = 0; _phase_acc_full ^= 1; }
            }
            int feature = n_tile * 128 + quarter * 32 + lane;
            int row0 = m_tile * 256 + half * 128;
            #pragma unroll
            for (int i_4 = 0; i_4 < 128; i_4++) {
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&y[(row0 + i_4) * 5120 + feature])), "f"(acc[i_4]), "r"((unsigned int)(row0 + i_4 < rows)) : "memory");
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
}

} // extern "C"
