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


extern "C" {

__global__ __launch_bounds__(256, LAUNCH_MIN_BLOCKS) void
kernel_cake_ddtree_round_1efaa3be52108db6a126(const __grid_constant__ CUtensorMap W, const __grid_constant__ CUtensorMap SW, const __grid_constant__ CUtensorMap X, const __grid_constant__ CUtensorMap SX, int* __restrict__ node_argmax, float* __restrict__ node_margin, unsigned long long* __restrict__ keys, unsigned int* __restrict__ ticket, float* __restrict__ pairs, int* __restrict__ valid_count, float g_x, float g_w)
{
    // Grid-dependency payloads: written while the kernel runs, read with coherent loads only.
    asm volatile("" : "+l"(keys));
    __builtin_assume(__isGlobal(keys));

    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int mbar_base = smem;
    #define full_addr (mbar_base + 0)
    #define empty_addr (mbar_base + 48)
    #define acc_full_addr (mbar_base + 96)
    #define acc_empty_addr (mbar_base + 112)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    uint8_t* W_stage = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int W_addr = smem + 1024;
    uint8_t* X_stage = reinterpret_cast<uint8_t*>(smem_raw + 99328);
    const int X_addr = smem + 99328;
    uint8_t* SW_stage = reinterpret_cast<uint8_t*>(smem_raw + 148480);
    const int SW_addr = smem + 148480;
    uint8_t* SX_stage = reinterpret_cast<uint8_t*>(smem_raw + 160768);
    const int SX_addr = smem + 160768;
    uint8_t* SFA_stage = reinterpret_cast<uint8_t*>(smem_raw + 166912);
    const int SFA_addr = smem + 166912;
    uint8_t* SFB_stage = reinterpret_cast<uint8_t*>(smem_raw + 179200);
    const int SFB_addr = smem + 179200;
    int* last = reinterpret_cast<int*>(smem_raw + 191488);
    const int last_addr = smem + 191488;
    float* red_best = reinterpret_cast<float*>(smem_raw + 191616);
    const int red_best_addr = smem + 191616;
    int* red_arg = reinterpret_cast<int*>(smem_raw + 192128);
    const int red_arg_addr = smem + 192128;
    float* red_second = reinterpret_cast<float*>(smem_raw + 192640);
    const int red_second_addr = smem + 192640;

    // Mbarrier init (16 barriers at smem_raw[0..128))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // --- pipeline 'ring' ---
            // full: 6 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            mbarrier_init(smem + 8, 1);
            mbarrier_init(smem + 16, 1);
            mbarrier_init(smem + 24, 1);
            mbarrier_init(smem + 32, 1);
            mbarrier_init(smem + 40, 1);
            // empty: 6 barriers, init_count=2
            mbarrier_init(smem + 48, 2);
            mbarrier_init(smem + 56, 2);
            mbarrier_init(smem + 64, 2);
            mbarrier_init(smem + 72, 2);
            mbarrier_init(smem + 80, 2);
            mbarrier_init(smem + 88, 2);
            // --- pipeline 'acc_pipe' ---
            // acc_full: 2 barriers, init_count=1
            mbarrier_init(smem + 96, 1);
            mbarrier_init(smem + 104, 1);
            // acc_empty: 2 barriers, init_count=128
            mbarrier_init(smem + 112, 128);
            mbarrier_init(smem + 120, 128);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();

    // TMEM alloc (512 columns, 320 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 128);
    if (warp == 0) {
        int _tmem_hold = smem + 128;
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

    // ---- Role: producer ----
    if (warp == 0) {
        { // producer_main
            unsigned int load_stage = 0;
            unsigned int _phase_empty = 1;
            #pragma unroll 1
            for (int item = bid; item < 1940; item += num_bids) {
                int load_tile = item;
                int k_first = 0;
                #pragma unroll 1
                for (int kt = 0; kt < 20; kt++) {
                    mbarrier_wait(empty_addr + (load_stage) * 8, _phase_empty);
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(full_addr + (load_stage) * 8, 27648);
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(W_addr + load_stage * 16384), "l"((&W)), "r"((k_first + kt) * 128), "r"(load_tile * 128),
                               "r"(full_addr + (load_stage) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(SW_addr + load_stage * 2048), "l"((&SW)), "r"((k_first + kt) * 16), "r"(load_tile * 128),
                               "r"(full_addr + (load_stage) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(X_addr + load_stage * 8192), "l"((&X)), "r"((k_first + kt) * 128), "r"(0),
                               "r"(full_addr + (load_stage) * 8), "l"(0x14F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(SX_addr + load_stage * 1024), "l"((&SX)), "r"((k_first + kt) * 16), "r"(0),
                               "r"(full_addr + (load_stage) * 8), "l"(0x14F0000000000000ULL) : "memory");
                    }
                    load_stage += 1;
                    if (load_stage == 6) { load_stage = 0; _phase_empty ^= 1; }
                }
            }
            #pragma unroll
            for (int _tail = 0; _tail < 6; _tail++) {
                mbarrier_wait(empty_addr + (load_stage) * 8, _phase_empty);
                load_stage += 1;
                if (load_stage == 6) { load_stage = 0; _phase_empty ^= 1; }
            }
        }
    }
    // ---- Role: mma ----
    if (warp == 1) {
        { // mma_main
            unsigned int mma_stage = 0;
            unsigned int acc_stage = 0;
            alignas(8) unsigned int sf_rows[24];
            unsigned int _phase_acc_empty = 1;
            unsigned int _phase_full = 0;
            #pragma unroll 1
            for (int item_1 = bid; item_1 < 1940; item_1 += num_bids) {
                int acc_base = (int)acc_stage * 64;
                mbarrier_wait(acc_empty_addr + (acc_stage) * 8, _phase_acc_empty);
                #pragma unroll 1
                for (int kt_1 = 0; kt_1 < 20; kt_1++) {
                    mbarrier_wait(full_addr + (mma_stage) * 8, _phase_full);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sf_rows[0])), "=r"(*reinterpret_cast<uint32_t*>(&sf_rows[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sf_rows[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sf_rows[(0) + 3]))
                        : "r"(SW_addr + mma_stage * 2048 + (unsigned int)(lane * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sf_rows[4])), "=r"(*reinterpret_cast<uint32_t*>(&sf_rows[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sf_rows[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sf_rows[(4) + 3]))
                        : "r"(SW_addr + mma_stage * 2048 + (unsigned int)((32 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sf_rows[8])), "=r"(*reinterpret_cast<uint32_t*>(&sf_rows[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sf_rows[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sf_rows[(8) + 3]))
                        : "r"(SW_addr + mma_stage * 2048 + (unsigned int)((64 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sf_rows[12])), "=r"(*reinterpret_cast<uint32_t*>(&sf_rows[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sf_rows[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sf_rows[(12) + 3]))
                        : "r"(SW_addr + mma_stage * 2048 + (unsigned int)((96 + lane) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sf_rows[16])), "=r"(*reinterpret_cast<uint32_t*>(&sf_rows[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sf_rows[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sf_rows[(16) + 3]))
                        : "r"(SX_addr + mma_stage * 1024 + (unsigned int)(lane * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sf_rows[20])), "=r"(*reinterpret_cast<uint32_t*>(&sf_rows[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sf_rows[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sf_rows[(20) + 3]))
                        : "r"(SX_addr + mma_stage * 1024 + (unsigned int)((32 + lane) * 16)));
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + mma_stage * 2048 + (unsigned int)(lane * 16)), "r"(sf_rows[0]), "r"(sf_rows[4]), "r"(sf_rows[8]), "r"(sf_rows[12]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + mma_stage * 2048 + (unsigned int)(lane * 16)), "r"(sf_rows[16]), "r"(sf_rows[20]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + mma_stage * 2048 + (unsigned int)(512 + lane * 16)), "r"(sf_rows[1]), "r"(sf_rows[5]), "r"(sf_rows[9]), "r"(sf_rows[13]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + mma_stage * 2048 + (unsigned int)(512 + lane * 16)), "r"(sf_rows[17]), "r"(sf_rows[21]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + mma_stage * 2048 + (unsigned int)(1024 + lane * 16)), "r"(sf_rows[2]), "r"(sf_rows[6]), "r"(sf_rows[10]), "r"(sf_rows[14]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + mma_stage * 2048 + (unsigned int)(1024 + lane * 16)), "r"(sf_rows[18]), "r"(sf_rows[22]), "r"(0), "r"(0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFA_addr + mma_stage * 2048 + (unsigned int)(1536 + lane * 16)), "r"(sf_rows[3]), "r"(sf_rows[7]), "r"(sf_rows[11]), "r"(sf_rows[15]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SFB_addr + mma_stage * 2048 + (unsigned int)(1536 + lane * 16)), "r"(sf_rows[19]), "r"(sf_rows[23]), "r"(0), "r"(0) : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    int sf_col = (int)mma_stage * 16;
                    int init_flag = ((kt_1 == 0) ? 1 : 0);
                    if (elect_sync()) {
                        mbarrier_arrive(empty_addr + (mma_stage) * 8);
                        tcgen05_cp_32x128b_warpx4(tmem_sfa + mma_stage * 16, make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (mma_stage) * 128)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + mma_stage * 16 + 4), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (mma_stage) * 128 + 32)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + mma_stage * 16 + 8), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (mma_stage) * 128 + 64)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfa + mma_stage * 16 + 12), make_sf_cp_desc_lo_sbo128((((SFA_addr) >> 4) + (mma_stage) * 128 + 96)));
                        tcgen05_cp_32x128b_warpx4(tmem_sfb + mma_stage * 16, make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (mma_stage) * 128)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + mma_stage * 16 + 4), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (mma_stage) * 128 + 32)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + mma_stage * 16 + 8), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (mma_stage) * 128 + 64)));
                        tcgen05_cp_32x128b_warpx4((tmem_sfb + mma_stage * 16 + 12), make_sf_cp_desc_lo_sbo128((((SFB_addr) >> 4) + (mma_stage) * 128 + 96)));
                        int _smem_desc_lo_0 = (((W_addr) >> 4) & 0x3FFF) + (mma_stage) * 1024;
                        int _smem_desc_lo_1 = (((X_addr) >> 4) & 0x3FFF) + (mma_stage) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_0) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_1) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + sf_col + 0, tmem_sfb + sf_col + 0, ((init_flag) ? 0 : 1));
                        }
                        int _smem_desc_lo_2 = (((W_addr + 32) >> 4) & 0x3FFF) + (mma_stage) * 1024;
                        int _smem_desc_lo_3 = (((X_addr + 32) >> 4) & 0x3FFF) + (mma_stage) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_2) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_3) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col + 4) + 0, tmem_sfb + (sf_col + 4) + 0, 1);
                        }
                        int _smem_desc_lo_4 = (((W_addr + 64) >> 4) & 0x3FFF) + (mma_stage) * 1024;
                        int _smem_desc_lo_5 = (((X_addr + 64) >> 4) & 0x3FFF) + (mma_stage) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_4) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_5) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col + 8) + 0, tmem_sfb + (sf_col + 8) + 0, 1);
                        }
                        int _smem_desc_lo_6 = (((W_addr + 96) >> 4) & 0x3FFF) + (mma_stage) * 1024;
                        int _smem_desc_lo_7 = (((X_addr + 96) >> 4) & 0x3FFF) + (mma_stage) * 512;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_6) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_7) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs((tmem_acc + (acc_base)), a_desc + 0, b_desc + 0,
                                0x8100480U, tmem_sfa + (sf_col + 12) + 0, tmem_sfb + (sf_col + 12) + 0, 1);
                        }
                        tcgen05_commit(empty_addr + (mma_stage) * 8);
                    }
                    mma_stage += 1;
                    if (mma_stage == 6) { mma_stage = 0; _phase_full ^= 1; }
                }
                elect_commit(acc_full_addr + (acc_stage) * 8);
                acc_stage += 1;
                if (acc_stage == 2) { acc_stage = 0; _phase_acc_empty ^= 1; }
            }
        }
    }
    // ---- Role: idle ----
    if (warp >= 2 && warp <= 3) {
        // idle — no tasks assigned
    }
    // ---- Role: epilogue ----
    if (warp >= 4 && warp <= 7) {
        { // epilogue_main
            unsigned int acc_stage_1 = 0;
            const int epi_warp = warp - 4;
            int role_tid = epi_warp * 32 + lane;
            int m_valid = valid_count[0];
            if (m_valid > 32) {
                m_valid = 32;
            }
            float G = g_x * g_w;
            unsigned long long shift32 = 32;
            unsigned long long mask64 = 4294967295ll;
            alignas(8) float chunk[16];
            alignas(8) float best[32];
            alignas(8) int arg[32];
            alignas(8) float second[32];
            alignas(8) float pair[2];
            #pragma unroll
            for (int s = 0; s < 32; s++) {
                best[s] = -CUDART_INF_F;
                arg[s] = 248320;
                second[s] = -CUDART_INF_F;
            }
            unsigned int _phase_acc_full = 0;
            #pragma unroll 1
            for (int tile = bid; tile < 1940; tile += num_bids) {
                int acc_base_1 = (int)acc_stage_1 * 64;
                int lane_addr = taddr + (unsigned int)(epi_warp * 32 << 16) + (unsigned int)acc_base_1;
                mbarrier_wait(acc_full_addr + (acc_stage_1) * 8, _phase_acc_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                #pragma unroll
                for (int c = 0; c < 2; c++) {
                    tmem_ld_x16(&chunk[0], lane_addr + c * 16);
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    #pragma unroll
                    for (int j = 0; j < 16; j++) {
                        float logit = chunk[j] * G;
                        arg[c * 16 + j] = ((logit > best[c * 16 + j]) ? tile * 128 + role_tid : arg[c * 16 + j]);
                        best[c * 16 + j] = ((logit > best[c * 16 + j]) ? logit : best[c * 16 + j]);
                    }
                }
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(acc_empty_addr + (acc_stage_1) * 8);
                acc_stage_1 += 1;
                if (acc_stage_1 == 2) { acc_stage_1 = 0; _phase_acc_full ^= 1; }
            }
            float peer = 0.0f;
            int peer_arg = 0;
            float peer_second = 0.0f;
            #pragma unroll
            for (int s_1 = 0; s_1 < 32; s_1++) {
                float lane_best = best[s_1];
                int lane_arg = arg[s_1];
                float lane_second = second[s_1];
                float _shfl_xor_sync_0 = __shfl_xor_sync(0xFFFFFFFF, lane_best, 1);
                peer = _shfl_xor_sync_0;
                int _shfl_xor_sync_1 = __shfl_xor_sync(0xFFFFFFFF, lane_arg, 1);
                peer_arg = _shfl_xor_sync_1;
                if (peer == lane_best) {
                    if (peer_arg < lane_arg) {
                        lane_arg = peer_arg;
                    }
                }
                if (peer > lane_best) {
                    lane_best = peer;
                    lane_arg = peer_arg;
                }
                float _shfl_xor_sync_2 = __shfl_xor_sync(0xFFFFFFFF, lane_best, 2);
                peer = _shfl_xor_sync_2;
                int _shfl_xor_sync_3 = __shfl_xor_sync(0xFFFFFFFF, lane_arg, 2);
                peer_arg = _shfl_xor_sync_3;
                if (peer == lane_best) {
                    if (peer_arg < lane_arg) {
                        lane_arg = peer_arg;
                    }
                }
                if (peer > lane_best) {
                    lane_best = peer;
                    lane_arg = peer_arg;
                }
                float _shfl_xor_sync_4 = __shfl_xor_sync(0xFFFFFFFF, lane_best, 4);
                peer = _shfl_xor_sync_4;
                int _shfl_xor_sync_5 = __shfl_xor_sync(0xFFFFFFFF, lane_arg, 4);
                peer_arg = _shfl_xor_sync_5;
                if (peer == lane_best) {
                    if (peer_arg < lane_arg) {
                        lane_arg = peer_arg;
                    }
                }
                if (peer > lane_best) {
                    lane_best = peer;
                    lane_arg = peer_arg;
                }
                float _shfl_xor_sync_6 = __shfl_xor_sync(0xFFFFFFFF, lane_best, 8);
                peer = _shfl_xor_sync_6;
                int _shfl_xor_sync_7 = __shfl_xor_sync(0xFFFFFFFF, lane_arg, 8);
                peer_arg = _shfl_xor_sync_7;
                if (peer == lane_best) {
                    if (peer_arg < lane_arg) {
                        lane_arg = peer_arg;
                    }
                }
                if (peer > lane_best) {
                    lane_best = peer;
                    lane_arg = peer_arg;
                }
                float _shfl_xor_sync_8 = __shfl_xor_sync(0xFFFFFFFF, lane_best, 16);
                peer = _shfl_xor_sync_8;
                int _shfl_xor_sync_9 = __shfl_xor_sync(0xFFFFFFFF, lane_arg, 16);
                peer_arg = _shfl_xor_sync_9;
                if (peer == lane_best) {
                    if (peer_arg < lane_arg) {
                        lane_arg = peer_arg;
                    }
                }
                if (peer > lane_best) {
                    lane_best = peer;
                    lane_arg = peer_arg;
                }
                best[s_1] = lane_best;
                arg[s_1] = lane_arg;
                second[s_1] = lane_second;
            }
            if (lane == 0) {
                #pragma unroll
                for (int s_2 = 0; s_2 < 32; s_2++) {
                    red_best[epi_warp * 32 + s_2] = best[s_2];
                    red_arg[epi_warp * 32 + s_2] = arg[s_2];
                }
            }
            asm volatile("barrier.sync 1, 128;" ::: "memory");
            if (role_tid < 32) {
                float row_best = red_best[role_tid];
                int row_arg = red_arg[role_tid];
                float row_second = -CUDART_INF_F;
                #pragma unroll
                for (int w = 1; w < 4; w++) {
                    float other = red_best[w * 32 + role_tid];
                    int other_arg = red_arg[w * 32 + role_tid];
                    if (other == row_best) {
                        if (other_arg < row_arg) {
                            row_arg = other_arg;
                        }
                    }
                    if (other > row_best) {
                        row_best = other;
                        row_arg = other_arg;
                    }
                }
                if (role_tid < m_valid) {
                    uint32_t _amf_u_10 = __float_as_uint(row_best);
                    uint32_t _amf_mask_10 = -int32_t(_amf_u_10 >> 31) | 0x80000000u;
                    unsigned int code = _amf_u_10 ^ _amf_mask_10;
                    if (code == 2147483647) {
                        code = 2147483648u;
                    }
                    unsigned long long key = (unsigned long long)code << shift32 | mask64 - (unsigned long long)row_arg;
                    atomicMax(&keys[role_tid], key);
                }
            }
            __threadfence();
            asm volatile("barrier.sync 1, 128;" ::: "memory");
            if (role_tid == 0) {
                int is_last = 0;
                uint32_t arrival;
                asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
                    : "=r"(arrival) : "l"(ticket), "r"(static_cast<uint32_t>((unsigned int)(num_bids - 1))) : "memory");
                if (arrival == (unsigned int)(num_bids - 1)) {
                    is_last = 1;
                }
                last[0] = is_last;
            }
            asm volatile("barrier.sync 1, 128;" ::: "memory");
            if (last[0] != 0) {
                __threadfence();
                if (role_tid < 32) {
                    unsigned long long _atom_bits_11;
                    asm volatile("atom.relaxed.gpu.global.exch.b64 %0, [%1], %2;" : "=l"(_atom_bits_11) : "l"(&keys[role_tid]), "l"(static_cast<unsigned long long>(0ull)) : "memory");
                    unsigned long long old = _atom_bits_11;
                    if (role_tid < m_valid) {
                        *(reinterpret_cast<int*>(node_argmax) + (role_tid)) = (int)(mask64 - (old & mask64));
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
}

} // extern "C"
