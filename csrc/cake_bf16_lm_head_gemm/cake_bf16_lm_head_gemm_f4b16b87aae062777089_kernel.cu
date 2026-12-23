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

template <typename T, int N>
struct CakeParamArray {
    T v[N];
    __device__ __forceinline__ const T& operator[](int i) const { return v[i]; }
};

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



// Peer arrivals require a cluster-scope acquire. Omitting suspendTimeHint
// keeps a miss on the lightweight TRYWAIT retry path; the
// explicit loop still makes this helper blocking until acquire succeeds.
__device__ __forceinline__ void mbarrier_wait(int mbar_addr, int phase) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64"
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


__device__ __forceinline__ void elect_commit_cg2_multicast(int mbar_addr, uint16_t cta_mask) {
    asm volatile(
        "{\n\t"
        ".reg .pred leader;\n\t"
        "elect.sync _|leader, 0xFFFFFFFF;\n\t"
        "@leader tcgen05.commit.cta_group::2.mbarrier::arrive::one"
        ".shared::cluster.multicast::cluster.b64 [%0], %1;\n\t"
        "}\n"
        :: "r"(mbar_addr), "h"(cta_mask) : "memory");
}


__device__ __forceinline__ void mbarrier_arrive(int mbar_addr) {
    asm volatile(
        "mbarrier.arrive.release.cluster.shared::cta.b64 _, [%0];"
        :: "r"(mbar_addr) : "memory");
}






__device__ __forceinline__ void tma_4d_gmem2smem_cta2(
    int dst, const void *tmap_ptr, int x, int y, int z, int w, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.4d.shared::cluster.global"
        ".mbarrier::complete_tx::bytes.cta_group::2"
        " [%0], [%1, {%2, %3, %4, %5}], [%6];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y), "r"(z), "r"(w),
           "r"(mbar_addr) : "memory");
}


__device__ __forceinline__ void tma_store_3d(
    const void *tmap, int x, int y, int z, unsigned smem_addr) {
    asm volatile(
        "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group"
        " [%0, {%1, %2, %3}], [%4];"
        :: "l"(tmap), "r"(x), "r"(y), "r"(z), "r"(smem_addr) : "memory");
}





__device__ __forceinline__ uint32_t make_warp_uniform(uint32_t val) {
    uint32_t result;
    asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1f, 0xFFFFFFFF;"
        : "=r"(result) : "r"(val));
    return result;
}

extern "C" {

__global__ __launch_bounds__(256) __cluster_dims__(4,1,1) void
kernel_cake_bf16_lm_head_gemm_f4b16b87aae062777089(const __grid_constant__ CUtensorMap B, const __grid_constant__ CUtensorMap C, int M, int N, int K, int L, int M0, const __grid_constant__ CUtensorMap A0, int* __restrict__ counters0, const __grid_constant__ CUtensorMap A1, int* __restrict__ counters1, const CakeParamArray<int, 256> sm_table)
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
    #define full_addr (mbar_base + 0)
    #define empty_addr (mbar_base + 128)
    #define acc_full_addr (mbar_base + 256)
    #define acc_empty_addr (mbar_base + 272)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;
    const unsigned int clusters_x = gridDim.x / 4;
    const unsigned int cluster_id = ((blockIdx.z * gridDim.y + blockIdx.y) * clusters_x) + blockIdx.x / 4;
    const unsigned int num_clusters = clusters_x * gridDim.y * gridDim.z;

    int cta_rank;
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));

    // Prologue
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 296);
    __nv_bfloat16* smem_c = reinterpret_cast<__nv_bfloat16*>(smem_raw + 1024);
    const int smem_c_addr = smem + 1024;
    __nv_bfloat16* smem_a = reinterpret_cast<__nv_bfloat16*>(smem_raw + 5120);
    const int smem_a_addr = smem + 5120;
    __nv_bfloat16* smem_b = reinterpret_cast<__nv_bfloat16*>(smem_raw + 267264);
    const int smem_b_addr = smem + 267264;
    int* words = reinterpret_cast<int*>(smem_raw + 283648);
    const int words_addr = smem + 283648;

    // Kernel setup ops
    int n_tiles_all = (N + 16 - 1) / 16;
    int mc0 = ((M0 + 256 - 1) / 256 + 2 - 1) / 2;
    int mc1 = ((M - M0 + 256 - 1) / 256 + 2 - 1) / 2;
    int items0 = mc0 * n_tiles_all * L;
    int items1 = mc1 * n_tiles_all * L;

    const unsigned int taddr = 0;
    const unsigned int tmem_accum = taddr;

    // Paired allocation requires a live peer. Publish both allocations
    // before any role can consume or deallocate the pair's TMEM.
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (warp == 6) {
        int _tmem_alloc_hold = smem + 296;
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_alloc_hold), "r"(512) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
    }

    // ---- Role: epilogue ----
    if (warp <= 3) {
        { // epilogue_main
            const int epi_warp = warp;
            int m_tiles = (M + 256 - 1) / 256;
            int mc_tiles = (m_tiles + 2 - 1) / 2;
            int n_tiles = (N + 16 - 1) / 16;
            int num_tiles = mc_tiles * n_tiles * L;
            int k_tiles_all = K / 64;
            int k_tiles = k_tiles_all;
            int pair_rank = cta_rank & 1;
            int pair_id = cta_rank >> 1;
            int m_pair_off = 0;
            int k_begin = 0;
            m_pair_off = pair_id;
            int epi_tid = epi_warp * 32 + lane;
            if (epi_tid < 16) {
                mbarrier_init(full_addr + (epi_tid) * 8, 1);
            }
            if (epi_tid < 16) {
                mbarrier_init(empty_addr + (epi_tid) * 8, 2);
            }
            if (epi_tid < 2) {
                mbarrier_init(acc_full_addr + (epi_tid) * 8, 1);
            }
            if (epi_tid < 2) {
                mbarrier_init(acc_empty_addr + (epi_tid) * 8, 2);
            }
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
            asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
            asm volatile("barrier.sync 1, 128;" ::: "memory");
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
            asm volatile("barrier.sync 2, %0;" :: "r"(32 * 5) : "memory");
            int e_die = words[2];
            int e_item = words[3];
            mc_tiles = ((e_die == 1) ? mc1 : mc0);
            int tok_half = 0;
            int row_quad = epi_warp * 32;
            int lane_quad = epi_warp * 32;
            int lane_mat = lane / 8;
            int lane_tok = lane % 8;
            unsigned int acc_buf = 0;
            int tile_i = 0;
            unsigned int _phase_acc_full = 0;
            #pragma unroll 1
            for (unsigned int tile = cluster_id; tile < num_tiles; tile += num_clusters) {
                int tile_idx = e_item;
                int m_tile = tile_idx % mc_tiles * 2 + m_pair_off;
                int n_tile = tile_idx / mc_tiles % n_tiles;
                int l_idx = tile_idx / (mc_tiles * n_tiles);
                int m_idx = (m_tile * 2 + pair_rank) * 128;
                int n_idx = n_tile * 16;
                m_idx = m_idx + M0 * e_die;
                mbarrier_wait(acc_full_addr + (acc_buf) * 8, _phase_acc_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                if (tile_i > 0) {
                    if (epi_warp == 0) {
                        asm volatile("cp.async.bulk.wait_group.read 0;");
                    }
                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                    asm volatile("tcgen05.fence::after_thread_sync;");
                }
                unsigned int tmem_base = taddr + acc_buf * 256;
                int is_store_cta = 1;
                if (is_store_cta != 0) {
                    int g0_1_0 = row_quad;
                    float _tmem_load_0[4];
                    asm volatile(
                        "tcgen05.ld.sync.aligned.16x256b.x1.b32"
                        " {%0, %1, %2, %3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[1])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[2])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[3]))
                        : "r"(tmem_base + (unsigned int)(lane_quad << 16)));
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    __nv_bfloat162 _bf16x2_2 = __float22bfloat162_rn(make_float2(_tmem_load_0[0], _tmem_load_0[1]));
                    __nv_bfloat162 _bf16x2_8_0 = __float22bfloat162_rn(make_float2(_tmem_load_0[2], _tmem_load_0[3]));
                    int tok_2_0 = tok_half + lane_tok;
                    int g_1_0 = g0_1_0 + 8 * lane_mat;
                    int c_off_1_0 = g_1_0 / 64 * 2048 + tok_2_0 * 128 + (g_1_0 % 64 / 8 ^ tok_2_0 % 8) * 16;
                    unsigned int dst_1_0 = smem_c_addr + (unsigned int)c_off_1_0;
                    uint32_t _stmatrix_addr_0 = static_cast<uint32_t>(dst_1_0);
                    asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};\n"
                        :: "r"(_stmatrix_addr_0), "r"(*reinterpret_cast<const uint32_t*>(&_bf16x2_2)), "r"(*reinterpret_cast<const uint32_t*>(&_bf16x2_8_0))
                        : "memory");
                    int g0_1_1 = row_quad + 16;
                    float _tmem_load_1[4];
                    asm volatile(
                        "tcgen05.ld.sync.aligned.16x256b.x1.b32"
                        " {%0, %1, %2, %3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[1])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[2])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[3]))
                        : "r"(tmem_base + (unsigned int)(lane_quad + 16 << 16)));
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    __nv_bfloat162 _bf16x2_3 = __float22bfloat162_rn(make_float2(_tmem_load_1[0], _tmem_load_1[1]));
                    __nv_bfloat162 _bf16x2_8_1 = __float22bfloat162_rn(make_float2(_tmem_load_1[2], _tmem_load_1[3]));
                    int tok_2_1 = tok_half + lane_tok;
                    int g_1_1 = g0_1_1 + 8 * lane_mat;
                    int c_off_1_1 = g_1_1 / 64 * 2048 + tok_2_1 * 128 + (g_1_1 % 64 / 8 ^ tok_2_1 % 8) * 16;
                    unsigned int dst_1_1 = smem_c_addr + (unsigned int)c_off_1_1;
                    uint32_t _stmatrix_addr_1 = static_cast<uint32_t>(dst_1_1);
                    asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};\n"
                        :: "r"(_stmatrix_addr_1), "r"(*reinterpret_cast<const uint32_t*>(&_bf16x2_3)), "r"(*reinterpret_cast<const uint32_t*>(&_bf16x2_8_1))
                        : "memory");
                    int g0_1_2 = row_quad;
                    float _tmem_load_2[4];
                    asm volatile(
                        "tcgen05.ld.sync.aligned.16x256b.x1.b32"
                        " {%0, %1, %2, %3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_2[1])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_2[2])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_2[3]))
                        : "r"(tmem_base + (unsigned int)(8 + (lane_quad << 16))));
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    __nv_bfloat162 _bf16x2_4 = __float22bfloat162_rn(make_float2(_tmem_load_2[0], _tmem_load_2[1]));
                    __nv_bfloat162 _bf16x2_8_2 = __float22bfloat162_rn(make_float2(_tmem_load_2[2], _tmem_load_2[3]));
                    int tok_2_2 = tok_half + 8 + lane_tok;
                    int g_1_2 = g0_1_2 + 8 * lane_mat;
                    int c_off_1_2 = g_1_2 / 64 * 2048 + tok_2_2 * 128 + (g_1_2 % 64 / 8 ^ tok_2_2 % 8) * 16;
                    unsigned int dst_1_2 = smem_c_addr + (unsigned int)c_off_1_2;
                    uint32_t _stmatrix_addr_2 = static_cast<uint32_t>(dst_1_2);
                    asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};\n"
                        :: "r"(_stmatrix_addr_2), "r"(*reinterpret_cast<const uint32_t*>(&_bf16x2_4)), "r"(*reinterpret_cast<const uint32_t*>(&_bf16x2_8_2))
                        : "memory");
                    int g0_1_3 = row_quad + 16;
                    float _tmem_load_3[4];
                    asm volatile(
                        "tcgen05.ld.sync.aligned.16x256b.x1.b32"
                        " {%0, %1, %2, %3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[1])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[2])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_3[3]))
                        : "r"(tmem_base + (unsigned int)(8 + (lane_quad + 16 << 16))));
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    __nv_bfloat162 _bf16x2_5 = __float22bfloat162_rn(make_float2(_tmem_load_3[0], _tmem_load_3[1]));
                    __nv_bfloat162 _bf16x2_8_3 = __float22bfloat162_rn(make_float2(_tmem_load_3[2], _tmem_load_3[3]));
                    int tok_2_3 = tok_half + 8 + lane_tok;
                    int g_1_3 = g0_1_3 + 8 * lane_mat;
                    int c_off_1_3 = g_1_3 / 64 * 2048 + tok_2_3 * 128 + (g_1_3 % 64 / 8 ^ tok_2_3 % 8) * 16;
                    unsigned int dst_1_3 = smem_c_addr + (unsigned int)c_off_1_3;
                    uint32_t _stmatrix_addr_3 = static_cast<uint32_t>(dst_1_3);
                    asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};\n"
                        :: "r"(_stmatrix_addr_3), "r"(*reinterpret_cast<const uint32_t*>(&_bf16x2_5)), "r"(*reinterpret_cast<const uint32_t*>(&_bf16x2_8_3))
                        : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                    if (epi_warp == 0) {
                        if (elect_sync()) {
                            tma_store_3d((&C), m_idx, n_idx, l_idx, smem_c_addr);
                            tma_store_3d((&C), m_idx + 64, n_idx, l_idx, smem_c_addr + 2048);
                            asm volatile("cp.async.bulk.commit_group;");
                        }
                    }
                }
                if (epi_warp == 0) {
                    if (elect_sync()) {
                        if (num_tiles > (int)tile + (int)num_clusters) {
                            if (pair_rank == 0) {
                                asm volatile("tcgen05.fence::before_thread_sync;");
                                mbarrier_arrive(acc_empty_addr + (acc_buf) * 8);
                            } else {
                                asm volatile("tcgen05.fence::before_thread_sync;");
                                asm volatile(
                                    "{\n\t"
                                    ".reg .b32 remAddr32;\n\t"
                                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                                    "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
                                    "}"
                                    :: "r"(acc_empty_addr + (acc_buf) * 8), "r"(cta_rank - 1) : "memory");
                            }
                        }
                    }
                }
                acc_buf += 1;
                if (acc_buf == 2) { acc_buf = 0; _phase_acc_full ^= 1; }
                tile_i += 1;
            }
            if (epi_warp == 0) {
                asm volatile("cp.async.bulk.wait_group.read 0;");
            }
        }
    }
    // ---- Role: dma ----
    if (warp == 4) {
        { // dma_main
            asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&A0))) : "memory");
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&B))) : "memory");
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&A1))) : "memory");
            int m_tiles_1 = (M + 256 - 1) / 256;
            int mc_tiles_1 = (m_tiles_1 + 2 - 1) / 2;
            int n_tiles_1 = (N + 16 - 1) / 16;
            int num_tiles_1 = mc_tiles_1 * n_tiles_1 * L;
            int k_tiles_all_1 = K / 64;
            int k_tiles_1 = k_tiles_all_1;
            int pair_rank_1 = cta_rank & 1;
            int pair_id_1 = cta_rank >> 1;
            int m_pair_off_1 = 0;
            int k_begin_1 = 0;
            m_pair_off_1 = pair_id_1;
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
            int claim[2];
            uint32_t _cluster_mapa_0;
            asm volatile(
                "mapa.shared::cluster.u32 %0, %1, %2;"
                : "=r"(_cluster_mapa_0) : "r"(words_addr), "r"(0));
            asm volatile("ld.shared::cluster.v2.b32 {%0,%1}, [%2];"
                : "=r"(*reinterpret_cast<uint32_t*>(&claim[0])), "=r"(*reinterpret_cast<uint32_t*>(&claim[(0) + 1]))
                : "r"(_cluster_mapa_0) : "memory");
            int item_die = make_warp_uniform(claim[0]);
            int item = make_warp_uniform(claim[1]);
            if (elect_sync()) {
                words[2] = item_die;
                words[3] = item;
            }
            asm volatile("barrier.arrive 2, %0;" :: "r"(32 * 5) : "memory");
            mc_tiles_1 = ((item_die == 1) ? mc1 : mc0);
            unsigned int ring = 0;
            unsigned int _phase_empty = 1;
            if (elect_sync()) {
                #pragma unroll 1
                for (unsigned int tile_1 = cluster_id; tile_1 < num_tiles_1; tile_1 += num_clusters) {
                    int tile_idx_1 = item;
                    int m_tile_d = tile_idx_1 % mc_tiles_1 * 2 + m_pair_off_1;
                    int n_tile_d = tile_idx_1 / mc_tiles_1 % n_tiles_1;
                    int l_idx_d = tile_idx_1 / (mc_tiles_1 * n_tiles_1);
                    int m_idx_d = (m_tile_d * 2 + pair_rank_1) * 128;
                    int n_base_d = n_tile_d * 16;
                    int n_idx_d = n_base_d + pair_rank_1 * 8;
                    #pragma unroll 1
                    for (int k_tile = k_begin_1; k_tile < k_begin_1 + k_tiles_1; k_tile++) {
                        mbarrier_wait(empty_addr + (ring) * 8, _phase_empty);
                        if (item_die == 0) {
                            tma_4d_gmem2smem_cta2(smem_a_addr + ring * 16384, (&A0), 0, m_idx_d, k_tile, l_idx_d, ((full_addr + (ring) * 8) & 0xFEFFFFFF));
                        } else {
                            tma_4d_gmem2smem_cta2(smem_a_addr + ring * 16384, (&A1), 0, m_idx_d, k_tile, l_idx_d, ((full_addr + (ring) * 8) & 0xFEFFFFFF));
                        }
                        if (cta_rank == 0) {
                            asm volatile(
                                "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2"
                                " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                                :: "r"(smem_b_addr + ring * 1024), "l"((&B)), "r"(0), "r"(n_base_d), "r"(k_tile), "r"(l_idx_d),
                                   "r"(((full_addr + (ring) * 8) & 0xFEFFFFFF)), "h"((uint16_t)(5)) : "memory");
                            asm volatile(
                                "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2"
                                " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                                :: "r"(smem_b_addr + ring * 1024), "l"((&B)), "r"(0), "r"(n_base_d + 8), "r"(k_tile), "r"(l_idx_d),
                                   "r"(((full_addr + (ring) * 8) & 0xFEFFFFFF)), "h"((uint16_t)(10)) : "memory");
                        }
                        if (pair_rank_1 == 0) {
                            // TMA complete_tx publishes the payload. This arrival only counts bytes.
                            asm volatile(
                                "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;"
                                :: "r"((full_addr + (ring) * 8) & 0xFEFFFFFF), "r"((uint32_t)(34816)) : "memory");
                        }
                        ring += 1;
                        if (ring == 16) { ring = 0; _phase_empty ^= 1; }
                    }
                }
            }
        }
    }
    // ---- Role: mma ----
    if (warp == 6) {
        { // mma_main
            int m_tiles_2 = (M + 256 - 1) / 256;
            int mc_tiles_2 = (m_tiles_2 + 2 - 1) / 2;
            int n_tiles_2 = (N + 16 - 1) / 16;
            int num_tiles_2 = mc_tiles_2 * n_tiles_2 * L;
            int k_tiles_all_2 = K / 64;
            int k_tiles_2 = k_tiles_all_2;
            int pair_id_2 = cta_rank >> 1;
            int k_begin_2 = 0;
            asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&C))) : "memory");
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
            unsigned int mma_ring = 0;
            unsigned int mma_buf = 0;
            int pair_mask = 3 << pair_id_2 * 2;
            int my_tiles = (int)(((unsigned int)num_tiles_2 - cluster_id + num_clusters - 1) / num_clusters);
            int k_total = my_tiles * k_tiles_2;
            int k_iter = 0;
            unsigned int _phase_acc_empty = 1;
            unsigned int _phase_full = 0;
            if ((cta_rank & 1) == 0) {
                #pragma unroll 1
                for (unsigned int tile_2 = cluster_id; tile_2 < num_tiles_2; tile_2 += num_clusters) {
                    mbarrier_wait(acc_empty_addr + (mma_buf) * 8, _phase_acc_empty);
                    #pragma unroll 1
                    for (int k_tile_1 = k_begin_2; k_tile_1 < k_begin_2 + k_tiles_2; k_tile_1++) {
                        mbarrier_wait(full_addr + (mma_ring) * 8, _phase_full);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int init_flag = ((k_tile_1 == k_begin_2) ? 1 : 0);
                        int _mma_a_lo_0 = (((smem_a_addr) >> 4) & 0x7FFF) + (mma_ring) * 1024;
                        int _mma_b_lo_0 = (((smem_b_addr) >> 4) & 0x7FFF) + (mma_ring) * 64;
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 268698768;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(_mma_a_lo_0), "r"(_mma_b_lo_0), "r"((tmem_accum + (mma_buf * 256))), "r"(((init_flag) ? 0 : 1)) : "memory");
                        // Both pairs must release a slot before DMA reuses it.
                        // No warp would wait for a multicast on its last use.
                        if (k_total > k_iter + 16) {
                            elect_commit_cg2_multicast(empty_addr + (mma_ring) * 8, (uint16_t)(15));
                        }
                        k_iter = k_iter + 1;
                        mma_ring += 1;
                        if (mma_ring == 16) { mma_ring = 0; _phase_full ^= 1; }
                    }
                    elect_commit_cg2_multicast(acc_full_addr + (mma_buf) * 8, (uint16_t)(pair_mask));
                    mma_buf += 1;
                    if (mma_buf == 2) { mma_buf = 0; _phase_acc_empty ^= 1; }
                }
            }
        }
    }
    // ---- Role: idle ----
    if (warp == 5 || warp == 7) {
        { // idle_main
            if (cta_rank == 0) {
                if (warp == 5) {
                    if (lane == 0) {
                        uint32_t _read_special_reg_0;
                        asm volatile("mov.u32 %0, %%smid;" : "=r"(_read_special_reg_0));
                        int sm = (int)_read_special_reg_0;
                        int entry = sm_table[sm];
                        uint32_t _read_special_reg_1;
                        asm("mov.u32 %0, %%locality_domain_id;" : "=r"(_read_special_reg_1));
                        int hw_die = (int)_read_special_reg_1;
                        int table_die = entry >> 20 & 15;
                        int die_xor = table_die ^ hw_die;
                        int home = table_die;
                        int* own = ((home == 1) ? (counters1) : (counters0));
                        int ticket = atomicAdd(own, 1);
                        int got_die = home;
                        int got = ticket;
                        if (home == 0) {
                            if (got >= items0) {
                                got_die = 1;
                                int _atomic_fetch_add_2 = atomicAdd(counters1, 1);
                                got = _atomic_fetch_add_2;
                                if (got >= items1) {
                                    got = -1;
                                }
                            }
                        } else if (got >= items1) {
                            got_die = 0;
                            int _atomic_fetch_add_3 = atomicAdd(counters0, 1);
                            got = _atomic_fetch_add_3;
                            if (got >= items0) {
                                got = -1;
                            }
                        }
                        if (got < 0) {
                            got_die = ((items0 > 0) ? 0 : 1);
                            got = 0;
                        }
                        words[0] = got_die;
                        words[1] = got;
                        asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory");
                    }
                }
            }
            asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
            if (cta_rank == 0) {
                if (warp == 5) {
                    if (lane == 0) {
                        __threadfence();
                        int retired = atomicAdd(counters0 + 1, 1);
                        if (retired == (int)num_clusters - 1) {
                            __threadfence();
                            counters0[0] = 0;
                            counters0[1] = 0;
                            counters1[0] = 0;
                        }
                    }
                }
            }
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        }
    }

    // Both CTA pairs read rank zero's claim. Keep it live through all remote
    // reads and finish the epilogue in both partners before TMEM deallocation.
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (warp == 0) {
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(512));
    }
}

} // extern "C"
