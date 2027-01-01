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

#define HEAD_DIM 128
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


__device__ __forceinline__ void tmem_ld_x4(float* dst, int tmem_addr) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x4.b32"
        " {%0, %1, %2, %3}, [%4];"
        : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3])
        : "r"(tmem_addr));
}



__device__ __forceinline__ void tmem_st_x8_f32(int tmem_addr, const float* src) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x8.b32"
        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
        :: "r"(tmem_addr),
           "f"(src[0]), "f"(src[1]), "f"(src[2]), "f"(src[3]),
           "f"(src[4]), "f"(src[5]), "f"(src[6]), "f"(src[7]));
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




__device__ __forceinline__ void tma_2d_gmem2smem(
    int dst, const void *tmap_ptr, int x, int y, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global"
        ".mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3}], [%4];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y),
           "r"(mbar_addr) : "memory");
}


__device__ __forceinline__ void cp_async_bulk_gmem2smem(
    unsigned smem_addr, const void* gmem_ptr, unsigned bytes, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
        " [%0], [%1], %2, [%3];"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(bytes), "r"(mbar_addr)
        : "memory");
}



__device__ __forceinline__ void tmem_ld_x8(float* dst, int tmem_addr) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32"
        " {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3]),
          "=f"(dst[4]), "=f"(dst[5]), "=f"(dst[6]), "=f"(dst[7])
        : "r"(tmem_addr));
}


__device__ __forceinline__ uint32_t make_warp_uniform(uint32_t val) {
    uint32_t result;
    asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1f, 0xFFFFFFFF;"
        : "=r"(result) : "r"(val));
    return result;
}

extern "C" {

__global__ __launch_bounds__(640, LAUNCH_MIN_BLOCKS) void
kernel_cake_rubin_gqa_nvfp4kv_decode_dbb97f679ceac3e0cd45(const __grid_constant__ CUtensorMap Q, const __grid_constant__ CUtensorMap Kc, const __grid_constant__ CUtensorMap Vc, const __grid_constant__ CUtensorMap Ksf, const __grid_constant__ CUtensorMap Vsf, uint8_t* __restrict__ O, __nv_bfloat16* __restrict__ O16, int* __restrict__ page_table, int max_pages, int* __restrict__ seq_lens, float bmm1_scale, float bmm2_scale, int num_heads_q, int num_heads_kv, int group, int num_splits, int blocks_per_split, int num_work, float* __restrict__ part_o, float* __restrict__ part_ml, int* __restrict__ split_count)
{
    // Grid-dependency payloads: written while the kernel runs, read with coherent loads only.
    asm volatile("" : "+l"(part_o));
    __builtin_assume(__isGlobal(part_o));
    asm volatile("" : "+l"(part_ml));
    __builtin_assume(__isGlobal(part_ml));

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
    #define raw_full_addr (mbar_base + 32)
    #define raw_empty_addr (mbar_base + 64)
    #define k_full_addr (mbar_base + 96)
    #define k_empty_addr (mbar_base + 128)
    #define v_full_addr (mbar_base + 160)
    #define v_empty_addr (mbar_base + 184)
    #define s_full_addr (mbar_base + 208)
    #define s_empty_addr (mbar_base + 224)
    #define p_full_addr (mbar_base + 240)
    #define pv_done_addr (mbar_base + 256)
    #define o_free_addr (mbar_base + 272)
    #define merge_full_addr (mbar_base + 280)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    unsigned int* exch = reinterpret_cast<unsigned int*>(smem_raw + 1024);
    const int exch_addr = smem + 1024;
    float* fin_m = reinterpret_cast<float*>(smem_raw + 1280);
    const int fin_m_addr = smem + 1280;
    float* fin_l = reinterpret_cast<float*>(smem_raw + 1408);
    const int fin_l_addr = smem + 1408;
    float* red = reinterpret_cast<float*>(smem_raw + 1536);
    const int red_addr = smem + 1536;
    int* flag = reinterpret_cast<int*>(smem_raw + 2048);
    const int flag_addr = smem + 2048;
    float* ml = reinterpret_cast<float*>(smem_raw + 11264);
    const int ml_addr = smem + 11264;
    float* mo = reinterpret_cast<float*>(smem_raw + 17408);
    const int mo_addr = smem + 17408;
    uint8_t* smem_q = reinterpret_cast<uint8_t*>(smem_raw + 3072);
    const int smem_q_addr = smem + 3072;
    uint8_t* smem_p = reinterpret_cast<uint8_t*>(smem_raw + 7168);
    const int smem_p_addr = smem + 7168;
    uint8_t* smem_v = reinterpret_cast<uint8_t*>(smem_raw + 82944);
    const int smem_v_addr = smem + 82944;
    uint8_t* raw_codes = reinterpret_cast<uint8_t*>(smem_raw + 132096);
    const int raw_codes_addr = smem + 132096;
    uint8_t* raw_sf = reinterpret_cast<uint8_t*>(smem_raw + 148480);
    const int raw_sf_addr = smem + 148480;

    // Kernel setup ops
    float sl2 = bmm1_scale * 1.442695f;
    int split = blockIdx.x % num_splits;
    int head_kv = blockIdx.x / num_splits % num_heads_kv;
    int batch = blockIdx.x / num_splits / num_heads_kv;
    int len_first = seq_lens[batch];
    int _min_0 = ((split * blocks_per_split * 8 + lane % 8) < (max_pages - 1) ? (split * blocks_per_split * 8 + lane % 8) : (max_pages - 1));
    int pid_first = page_table[batch * max_pages + _min_0];
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&Q))) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&Kc))) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&Vc))) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&Ksf))) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&Vsf))) : "memory");

    // Mbarrier init (37 barriers at smem_raw[0..296))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // --- pipeline 'qp' ---
            // q_full: 2 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            mbarrier_init(smem + 8, 1);
            // q_empty: 2 barriers, init_count=1
            mbarrier_init(smem + 16, 1);
            mbarrier_init(smem + 24, 1);
            // --- pipeline 'raw' ---
            // raw_full: 4 barriers, init_count=1
            mbarrier_init(smem + 32, 1);
            mbarrier_init(smem + 40, 1);
            mbarrier_init(smem + 48, 1);
            mbarrier_init(smem + 56, 1);
            // raw_empty: 4 barriers, init_count=256
            mbarrier_init(smem + 64, 256);
            mbarrier_init(smem + 72, 256);
            mbarrier_init(smem + 80, 256);
            mbarrier_init(smem + 88, 256);
            // --- pipeline 'kp' ---
            // k_full: 4 barriers, init_count=256
            mbarrier_init(smem + 96, 256);
            mbarrier_init(smem + 104, 256);
            mbarrier_init(smem + 112, 256);
            mbarrier_init(smem + 120, 256);
            // k_empty: 4 barriers, init_count=1
            mbarrier_init(smem + 128, 1);
            mbarrier_init(smem + 136, 1);
            mbarrier_init(smem + 144, 1);
            mbarrier_init(smem + 152, 1);
            // --- pipeline 'vp' ---
            // v_full: 3 barriers, init_count=256
            mbarrier_init(smem + 160, 256);
            mbarrier_init(smem + 168, 256);
            mbarrier_init(smem + 176, 256);
            // v_empty: 3 barriers, init_count=1
            mbarrier_init(smem + 184, 1);
            mbarrier_init(smem + 192, 1);
            mbarrier_init(smem + 200, 1);
            // s_full: 2 barriers, init_count=1
            mbarrier_init(smem + 208, 1);
            mbarrier_init(smem + 216, 1);
            // s_empty: 2 barriers, init_count=128
            mbarrier_init(smem + 224, 128);
            mbarrier_init(smem + 232, 128);
            // p_full: 2 barriers, init_count=128
            mbarrier_init(smem + 240, 128);
            mbarrier_init(smem + 248, 128);
            // pv_done: 2 barriers, init_count=1
            mbarrier_init(smem + 256, 1);
            mbarrier_init(smem + 264, 1);
            // o_free: 1 barriers, init_count=256
            mbarrier_init(smem + 272, 256);
            // merge_full: 2 barriers, init_count=1
            mbarrier_init(smem + 280, 1);
            mbarrier_init(smem + 288, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();

    // TMEM alloc (256 columns, 192 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 296);
    if (warp == 0) {
        int _tmem_hold = smem + 296;
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(256) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const unsigned int taddr = tmem_addr_storage[0];
    const unsigned int tmem_s = taddr;
    const unsigned int tmem_o = taddr + 32;
    const unsigned int tmem_k = taddr + 64;

    // Kernel post-init ops
    if (warp >= 8 && warp <= 11) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    }

    // ---- Role: softmax ----
    if (warp <= 7) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 128;");
        { // softmax_main
            int _uniform = make_warp_uniform(warp / 4);
            int inst = (int)_uniform;
            int w4 = warp % 4;
            int tid_1 = w4 * 32 + lane;
            int t2 = inst * 128 + tid_1;
            int cp = lane % 4;
            unsigned int lane_off = (unsigned int)(w4 * 32 << 16);
            int blk = 0;
            int of_gen = 0;
            int seq_len = len_first;
            uint32_t _amf_u_0 = __float_as_uint(-CUDART_INF_F);
            uint32_t _amf_mask_0 = -int32_t(_amf_u_0 >> 31) | 0x80000000u;
            unsigned int neg_inf_enc = _amf_u_0 ^ _amf_mask_0;
            int o_addr = taddr + 32 + (unsigned int)(inst * 16) + lane_off;
            unsigned int _phase_s_full = 0;
            unsigned int _phase_pv_done = 0;
            unsigned int _phase_merge_full_0 = 0;
            unsigned int _phase_merge_full_1 = 0;
            #pragma unroll 1
            for (int w = blockIdx.x; w < num_work; w += gridDim.x) {
                int split_7 = w % num_splits;
                int head_kv_7 = w / num_splits % num_heads_kv;
                int batch_7 = w / num_splits / num_heads_kv;
                int total_blocks = (seq_len + 128 - 1) / 128;
                int blk0 = split_7 * blocks_per_split;
                int _min_1 = ((total_blocks - blk0) < (blocks_per_split) ? (total_blocks - blk0) : (blocks_per_split));
                int n = ((_min_1) > (0) ? (_min_1) : (0));
                int _min_2 = ((w + gridDim.x) < (num_work - 1) ? (w + gridDim.x) : (num_work - 1));
                int split_8 = _min_2 % num_splits;
                int _min_3 = ((w + gridDim.x) < (num_work - 1) ? (w + gridDim.x) : (num_work - 1));
                int head_kv_8 = _min_3 / num_splits % num_heads_kv;
                int _min_4 = ((w + gridDim.x) < (num_work - 1) ? (w + gridDim.x) : (num_work - 1));
                int batch_8 = _min_4 / num_splits / num_heads_kv;
                int len_next = seq_lens[batch_8];
                float rmax[2];
                float rsum[2];
                float mall[8];
                rmax[0] = -CUDART_INF_F;
                rsum[0] = 0.0f;
                rmax[1] = -CUDART_INF_F;
                rsum[1] = 0.0f;
                mall[0] = -CUDART_INF_F;
                mall[1] = -CUDART_INF_F;
                mall[2] = -CUDART_INF_F;
                mall[3] = -CUDART_INF_F;
                mall[4] = -CUDART_INF_F;
                mall[5] = -CUDART_INF_F;
                mall[6] = -CUDART_INF_F;
                mall[7] = -CUDART_INF_F;
                if (tid_1 < 16) {
                    exch[inst * 16 + tid_1] = neg_inf_enc;
                }
                if (inst == 0) {
                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                } else {
                    asm volatile("barrier.sync 2, 128;" ::: "memory");
                }
                #pragma unroll 1
                for (int k = 0; k < (n + 1 - inst) / 2; k++) {
                    int j = 2 * k + inst;
                    mbarrier_wait(s_full_addr + (inst) * 8, _phase_s_full);
                    _phase_s_full ^= 1;
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    float sv[8];
                    int s_addr_0 = taddr + 0 + (unsigned int)(inst * 16) + lane_off;
                    asm volatile(
                        "tcgen05.ld.sync.aligned.16x256b.x1.b32"
                        " {%0, %1, %2, %3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sv[0])), "=r"(*reinterpret_cast<uint32_t*>(&sv[1])), "=r"(*reinterpret_cast<uint32_t*>(&sv[2])), "=r"(*reinterpret_cast<uint32_t*>(&sv[3]))
                        : "r"(s_addr_0));
                    asm volatile(
                        "tcgen05.ld.sync.aligned.16x256b.x1.b32"
                        " {%0, %1, %2, %3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sv[4])), "=r"(*reinterpret_cast<uint32_t*>(&sv[5])), "=r"(*reinterpret_cast<uint32_t*>(&sv[6])), "=r"(*reinterpret_cast<uint32_t*>(&sv[7]))
                        : "r"(s_addr_0 + (16 << 16)));
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    mbarrier_arrive(s_empty_addr + (inst) * 8);
                    int key0 = (blk0 + j) * 128 + w4 * 32 + lane / 4;
                    if (key0 >= seq_len) {
                        sv[0] = -CUDART_INF_F;
                        sv[1] = -CUDART_INF_F;
                    }
                    if (key0 + 8 >= seq_len) {
                        sv[2] = -CUDART_INF_F;
                        sv[3] = -CUDART_INF_F;
                    }
                    if (key0 + 16 >= seq_len) {
                        sv[4] = -CUDART_INF_F;
                        sv[5] = -CUDART_INF_F;
                    }
                    if (key0 + 24 >= seq_len) {
                        sv[6] = -CUDART_INF_F;
                        sv[7] = -CUDART_INF_F;
                    }
                    float m_0;
                    asm("max.f32 %0, %1, %2;" : "=f"(m_0) : "f"(max_noftz(sv[0], sv[2])), "f"(max_noftz(sv[4], sv[6])));
                    float _shfl_xor_sync_5 = __shfl_xor_sync(0xFFFFFFFF, m_0, 16);
                    m_0 = max_noftz(m_0, _shfl_xor_sync_5);
                    float _shfl_xor_sync_6 = __shfl_xor_sync(0xFFFFFFFF, m_0, 8);
                    m_0 = max_noftz(m_0, _shfl_xor_sync_6);
                    float _shfl_xor_sync_7 = __shfl_xor_sync(0xFFFFFFFF, m_0, 4);
                    m_0 = max_noftz(m_0, _shfl_xor_sync_7);
                    if (lane < 4) {
                        uint32_t _amf_u_9 = __float_as_uint(m_0);
                        uint32_t _amf_mask_9 = -int32_t(_amf_u_9 >> 31) | 0x80000000u;
                        unsigned int _atomic_max_float_encode_8 = _amf_u_9 ^ _amf_mask_9;
                        atomicMax(&exch[inst * 16 + 2 * cp], _atomic_max_float_encode_8);
                    }
                    float m_1;
                    asm("max.f32 %0, %1, %2;" : "=f"(m_1) : "f"(max_noftz(sv[1], sv[3])), "f"(max_noftz(sv[5], sv[7])));
                    float _shfl_xor_sync_10 = __shfl_xor_sync(0xFFFFFFFF, m_1, 16);
                    m_1 = max_noftz(m_1, _shfl_xor_sync_10);
                    float _shfl_xor_sync_11 = __shfl_xor_sync(0xFFFFFFFF, m_1, 8);
                    m_1 = max_noftz(m_1, _shfl_xor_sync_11);
                    float _shfl_xor_sync_12 = __shfl_xor_sync(0xFFFFFFFF, m_1, 4);
                    m_1 = max_noftz(m_1, _shfl_xor_sync_12);
                    if (lane < 4) {
                        uint32_t _amf_u_14 = __float_as_uint(m_1);
                        uint32_t _amf_mask_14 = -int32_t(_amf_u_14 >> 31) | 0x80000000u;
                        unsigned int _atomic_max_float_encode_13 = _amf_u_14 ^ _amf_mask_14;
                        atomicMax(&exch[inst * 16 + 2 * cp + 1], _atomic_max_float_encode_13);
                    }
                    if (inst == 0) {
                        asm volatile("barrier.sync 1, 128;" ::: "memory");
                    } else {
                        asm volatile("barrier.sync 2, 128;" ::: "memory");
                    }
                    float acc[2];
                    unsigned int enc_0 = exch[inst * 16 + 2 * cp];
                    uint32_t _amf_u_16 = enc_0;
                    uint32_t _amf_mask_16 = ((_amf_u_16 >> 31) - 1u) | 0x80000000u;
                    float _atomic_max_float_decode_15 = __uint_as_float(_amf_u_16 ^ _amf_mask_16);
                    float new_0 = ((enc_0 == neg_inf_enc) ? -CUDART_INF_F : _atomic_max_float_decode_15);
                    float old_0 = rmax[0];
                    float a_0 = 1.0f;
                    if (old_0 != new_0) {
                        float _exp2_17 = approx_exp2((old_0 - new_0) * sl2);
                        a_0 = _exp2_17;
                    }
                    acc[0] = a_0;
                    rmax[0] = new_0;
                    unsigned int enc_1 = exch[inst * 16 + 2 * cp + 1];
                    uint32_t _amf_u_19 = enc_1;
                    uint32_t _amf_mask_19 = ((_amf_u_19 >> 31) - 1u) | 0x80000000u;
                    float _atomic_max_float_decode_18 = __uint_as_float(_amf_u_19 ^ _amf_mask_19);
                    float new_1 = ((enc_1 == neg_inf_enc) ? -CUDART_INF_F : _atomic_max_float_decode_18);
                    float old_1 = rmax[1];
                    float a_1 = 1.0f;
                    if (old_1 != new_1) {
                        float _exp2_20 = approx_exp2((old_1 - new_1) * sl2);
                        a_1 = _exp2_20;
                    }
                    acc[1] = a_1;
                    rmax[1] = new_1;
                    float f[8];
                    unsigned int enc_h_0 = exch[inst * 16];
                    uint32_t _amf_u_22 = enc_h_0;
                    uint32_t _amf_mask_22 = ((_amf_u_22 >> 31) - 1u) | 0x80000000u;
                    float _atomic_max_float_decode_21 = __uint_as_float(_amf_u_22 ^ _amf_mask_22);
                    float new_h_0 = ((enc_h_0 == neg_inf_enc) ? -CUDART_INF_F : _atomic_max_float_decode_21);
                    f[0] = 1.0f;
                    if (mall[0] != new_h_0) {
                        float _exp2_23 = approx_exp2((mall[0] - new_h_0) * sl2);
                        f[0] = _exp2_23;
                    }
                    mall[0] = new_h_0;
                    unsigned int enc_h_1 = exch[inst * 16 + 1];
                    uint32_t _amf_u_25 = enc_h_1;
                    uint32_t _amf_mask_25 = ((_amf_u_25 >> 31) - 1u) | 0x80000000u;
                    float _atomic_max_float_decode_24 = __uint_as_float(_amf_u_25 ^ _amf_mask_25);
                    float new_h_1 = ((enc_h_1 == neg_inf_enc) ? -CUDART_INF_F : _atomic_max_float_decode_24);
                    f[1] = 1.0f;
                    if (mall[1] != new_h_1) {
                        float _exp2_26 = approx_exp2((mall[1] - new_h_1) * sl2);
                        f[1] = _exp2_26;
                    }
                    mall[1] = new_h_1;
                    unsigned int enc_h_2 = exch[inst * 16 + 2];
                    uint32_t _amf_u_28 = enc_h_2;
                    uint32_t _amf_mask_28 = ((_amf_u_28 >> 31) - 1u) | 0x80000000u;
                    float _atomic_max_float_decode_27 = __uint_as_float(_amf_u_28 ^ _amf_mask_28);
                    float new_h_2 = ((enc_h_2 == neg_inf_enc) ? -CUDART_INF_F : _atomic_max_float_decode_27);
                    f[2] = 1.0f;
                    if (mall[2] != new_h_2) {
                        float _exp2_29 = approx_exp2((mall[2] - new_h_2) * sl2);
                        f[2] = _exp2_29;
                    }
                    mall[2] = new_h_2;
                    unsigned int enc_h_3 = exch[inst * 16 + 3];
                    uint32_t _amf_u_31 = enc_h_3;
                    uint32_t _amf_mask_31 = ((_amf_u_31 >> 31) - 1u) | 0x80000000u;
                    float _atomic_max_float_decode_30 = __uint_as_float(_amf_u_31 ^ _amf_mask_31);
                    float new_h_3 = ((enc_h_3 == neg_inf_enc) ? -CUDART_INF_F : _atomic_max_float_decode_30);
                    f[3] = 1.0f;
                    if (mall[3] != new_h_3) {
                        float _exp2_32 = approx_exp2((mall[3] - new_h_3) * sl2);
                        f[3] = _exp2_32;
                    }
                    mall[3] = new_h_3;
                    unsigned int enc_h_4 = exch[inst * 16 + 4];
                    uint32_t _amf_u_34 = enc_h_4;
                    uint32_t _amf_mask_34 = ((_amf_u_34 >> 31) - 1u) | 0x80000000u;
                    float _atomic_max_float_decode_33 = __uint_as_float(_amf_u_34 ^ _amf_mask_34);
                    float new_h_4 = ((enc_h_4 == neg_inf_enc) ? -CUDART_INF_F : _atomic_max_float_decode_33);
                    f[4] = 1.0f;
                    if (mall[4] != new_h_4) {
                        float _exp2_35 = approx_exp2((mall[4] - new_h_4) * sl2);
                        f[4] = _exp2_35;
                    }
                    mall[4] = new_h_4;
                    unsigned int enc_h_5 = exch[inst * 16 + 5];
                    uint32_t _amf_u_37 = enc_h_5;
                    uint32_t _amf_mask_37 = ((_amf_u_37 >> 31) - 1u) | 0x80000000u;
                    float _atomic_max_float_decode_36 = __uint_as_float(_amf_u_37 ^ _amf_mask_37);
                    float new_h_5 = ((enc_h_5 == neg_inf_enc) ? -CUDART_INF_F : _atomic_max_float_decode_36);
                    f[5] = 1.0f;
                    if (mall[5] != new_h_5) {
                        float _exp2_38 = approx_exp2((mall[5] - new_h_5) * sl2);
                        f[5] = _exp2_38;
                    }
                    mall[5] = new_h_5;
                    unsigned int enc_h_6 = exch[inst * 16 + 6];
                    uint32_t _amf_u_40 = enc_h_6;
                    uint32_t _amf_mask_40 = ((_amf_u_40 >> 31) - 1u) | 0x80000000u;
                    float _atomic_max_float_decode_39 = __uint_as_float(_amf_u_40 ^ _amf_mask_40);
                    float new_h_6 = ((enc_h_6 == neg_inf_enc) ? -CUDART_INF_F : _atomic_max_float_decode_39);
                    f[6] = 1.0f;
                    if (mall[6] != new_h_6) {
                        float _exp2_41 = approx_exp2((mall[6] - new_h_6) * sl2);
                        f[6] = _exp2_41;
                    }
                    mall[6] = new_h_6;
                    unsigned int enc_h_7 = exch[inst * 16 + 7];
                    uint32_t _amf_u_43 = enc_h_7;
                    uint32_t _amf_mask_43 = ((_amf_u_43 >> 31) - 1u) | 0x80000000u;
                    float _atomic_max_float_decode_42 = __uint_as_float(_amf_u_43 ^ _amf_mask_43);
                    float new_h_7 = ((enc_h_7 == neg_inf_enc) ? -CUDART_INF_F : _atomic_max_float_decode_42);
                    f[7] = 1.0f;
                    if (mall[7] != new_h_7) {
                        float _exp2_44 = approx_exp2((mall[7] - new_h_7) * sl2);
                        f[7] = _exp2_44;
                    }
                    mall[7] = new_h_7;
                    unsigned int pw[2];
                    float ev_0[8];
                    float mx_0 = rmax[0];
                    float bias_0 = ((mx_0 == -CUDART_INF_F) ? 0.0f : mx_0) * (-sl2) + 8.807355f;
                    float part_0 = 0.0f;
                    float e_0 = approx_exp2(__fmaf_rn(sv[0], sl2, bias_0));
                    ev_0[0] = e_0;
                    part_0 = part_0 + e_0;
                    float e_1 = approx_exp2(__fmaf_rn(sv[2], sl2, bias_0));
                    ev_0[2] = e_1;
                    part_0 = part_0 + e_1;
                    float e_2 = approx_exp2(__fmaf_rn(sv[4], sl2, bias_0));
                    ev_0[4] = e_2;
                    part_0 = part_0 + e_2;
                    float e_3 = approx_exp2(__fmaf_rn(sv[6], sl2, bias_0));
                    ev_0[6] = e_3;
                    part_0 = part_0 + e_3;
                    rsum[0] = __fmaf_rn(rsum[0], acc[0], part_0);
                    float mx_1 = rmax[1];
                    float bias_1 = ((mx_1 == -CUDART_INF_F) ? 0.0f : mx_1) * (-sl2) + 8.807355f;
                    float part_1 = 0.0f;
                    float e_4 = approx_exp2(__fmaf_rn(sv[1], sl2, bias_1));
                    ev_0[1] = e_4;
                    part_1 = part_1 + e_4;
                    float e_5 = approx_exp2(__fmaf_rn(sv[3], sl2, bias_1));
                    ev_0[3] = e_5;
                    part_1 = part_1 + e_5;
                    float e_6 = approx_exp2(__fmaf_rn(sv[5], sl2, bias_1));
                    ev_0[5] = e_6;
                    part_1 = part_1 + e_6;
                    float e_7 = approx_exp2(__fmaf_rn(sv[7], sl2, bias_1));
                    ev_0[7] = e_7;
                    part_1 = part_1 + e_7;
                    rsum[1] = __fmaf_rn(rsum[1], acc[1], part_1);
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(ev_0[0]), "f"(ev_0[1]),
                                               "f"(ev_0[2]), "f"(ev_0[3]));
                        pw[0] = _packed;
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
                            : "=r"(_packed) : "f"(ev_0[4]), "f"(ev_0[5]),
                                               "f"(ev_0[6]), "f"(ev_0[7]));
                        pw[1] = _packed;
                    }
                    if (k >= 1) {
                        mbarrier_wait(pv_done_addr + (inst) * 8, _phase_pv_done);
                        _phase_pv_done ^= 1;
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        float o[8];
                        tmem_ld_x8(&o[0], o_addr);
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        o[0] = o[0] * f[0];
                        o[1] = o[1] * f[1];
                        o[2] = o[2] * f[2];
                        o[3] = o[3] * f[3];
                        o[4] = o[4] * f[4];
                        o[5] = o[5] * f[5];
                        o[6] = o[6] * f[6];
                        o[7] = o[7] * f[7];
                        tmem_st_x8_f32(o_addr, o);
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    }
                    int mtx = lane / 8;
                    int prow = lane % 8;
                    int p_off = prow * 128 + (w4 * 2 + mtx ^ prow) * 16;
                    const void* _stmatrix_b8_ptr_45 = reinterpret_cast<const void*>(reinterpret_cast<uint8_t*>(smem_p) + (inst * 2048 + p_off));
                    uint64_t _stmatrix_b8_addr64_45;
                    asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(_stmatrix_b8_addr64_45) : "l"(_stmatrix_b8_ptr_45));
                    uint32_t _stmatrix_b8_addr_45;
                    asm volatile("cvt.u32.u64 %0, %1;" : "=r"(_stmatrix_b8_addr_45) : "l"(_stmatrix_b8_addr64_45));
                    asm volatile("stmatrix.sync.aligned.m16n8.x2.trans.shared.b8 [%0], {%1, %2};\n"
                        :: "r"(_stmatrix_b8_addr_45), "r"(pw[0]), "r"(pw[1])
                        : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    mbarrier_arrive(p_full_addr + (inst) * 8);
                    blk += 1;
                }
                if (n > inst) {
                    mbarrier_wait(pv_done_addr + (inst) * 8, _phase_pv_done);
                    _phase_pv_done ^= 1;
                    asm volatile("tcgen05.fence::after_thread_sync;");
                }
                float s_0 = rsum[0];
                float _shfl_xor_sync_46 = __shfl_xor_sync(0xFFFFFFFF, s_0, 16);
                s_0 = s_0 + _shfl_xor_sync_46;
                float _shfl_xor_sync_47 = __shfl_xor_sync(0xFFFFFFFF, s_0, 8);
                s_0 = s_0 + _shfl_xor_sync_47;
                float _shfl_xor_sync_48 = __shfl_xor_sync(0xFFFFFFFF, s_0, 4);
                s_0 = s_0 + _shfl_xor_sync_48;
                if (lane < 4) {
                    red[w4 * 32 + inst * 16 + 2 * cp] = s_0;
                }
                float s_1 = rsum[1];
                float _shfl_xor_sync_49 = __shfl_xor_sync(0xFFFFFFFF, s_1, 16);
                s_1 = s_1 + _shfl_xor_sync_49;
                float _shfl_xor_sync_50 = __shfl_xor_sync(0xFFFFFFFF, s_1, 8);
                s_1 = s_1 + _shfl_xor_sync_50;
                float _shfl_xor_sync_51 = __shfl_xor_sync(0xFFFFFFFF, s_1, 4);
                s_1 = s_1 + _shfl_xor_sync_51;
                if (lane < 4) {
                    red[w4 * 32 + inst * 16 + 2 * cp + 1] = s_1;
                }
                asm volatile("barrier.sync 3, 256;" ::: "memory");
                if (tid_1 < 16) {
                    fin_l[inst * 16 + tid_1] = red[inst * 16 + tid_1] + red[32 + inst * 16 + tid_1] + red[64 + inst * 16 + tid_1] + red[96 + inst * 16 + tid_1];
                    unsigned int enc_f = exch[inst * 16 + tid_1];
                    uint32_t _amf_u_53 = enc_f;
                    uint32_t _amf_mask_53 = ((_amf_u_53 >> 31) - 1u) | 0x80000000u;
                    float _atomic_max_float_decode_52 = __uint_as_float(_amf_u_53 ^ _amf_mask_53);
                    fin_m[inst * 16 + tid_1] = ((enc_f == neg_inf_enc) ? -CUDART_INF_F : _atomic_max_float_decode_52);
                }
                asm volatile("barrier.sync 3, 256;" ::: "memory");
                int h0 = inst * 4;
                float o0[4];
                float o1[4];
                o0[0] = 0.0f;
                o1[0] = 0.0f;
                o0[1] = 0.0f;
                o1[1] = 0.0f;
                o0[2] = 0.0f;
                o1[2] = 0.0f;
                o0[3] = 0.0f;
                o1[3] = 0.0f;
                int o_row = taddr + 32 + (unsigned int)h0 + lane_off;
                if (n > 0) {
                    tmem_ld_x4(&o0[0], o_row);
                }
                if (n > 1) {
                    tmem_ld_x4(&o1[0], o_row + 16);
                }
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                float res[4];
                float mm[4];
                float ll[4];
                float m0_0 = fin_m[h0];
                float m1_0 = fin_m[16 + h0];
                float mx2_0;
                asm("max.f32 %0, %1, %2;" : "=f"(mx2_0) : "f"(m0_0), "f"(m1_0));
                float f0_0 = 0.0f;
                float f1_0 = 0.0f;
                if (m0_0 != -CUDART_INF_F) {
                    float _exp2_54 = approx_exp2((m0_0 - mx2_0) * sl2);
                    f0_0 = _exp2_54;
                }
                if (m1_0 != -CUDART_INF_F) {
                    float _exp2_55 = approx_exp2((m1_0 - mx2_0) * sl2);
                    f1_0 = _exp2_55;
                }
                float l_0 = f0_0 * fin_l[h0] + f1_0 * fin_l[16 + h0];
                float inv_0 = 0.0f;
                if (l_0 > 0.0f) {
                    float _rcp_56 = approx_rcp(l_0);
                    inv_0 = _rcp_56;
                }
                float v_0 = 0.0f;
                if (f0_0 != 0.0f) {
                    v_0 = o0[0] * f0_0;
                }
                if (f1_0 != 0.0f) {
                    v_0 = __fmaf_rn(o1[0], f1_0, v_0);
                }
                res[0] = v_0 * inv_0;
                mm[0] = mx2_0 * sl2;
                ll[0] = l_0;
                float m0_1 = fin_m[h0 + 1];
                float m1_1 = fin_m[16 + h0 + 1];
                float mx2_1;
                asm("max.f32 %0, %1, %2;" : "=f"(mx2_1) : "f"(m0_1), "f"(m1_1));
                float f0_1 = 0.0f;
                float f1_1 = 0.0f;
                if (m0_1 != -CUDART_INF_F) {
                    float _exp2_57 = approx_exp2((m0_1 - mx2_1) * sl2);
                    f0_1 = _exp2_57;
                }
                if (m1_1 != -CUDART_INF_F) {
                    float _exp2_58 = approx_exp2((m1_1 - mx2_1) * sl2);
                    f1_1 = _exp2_58;
                }
                float l_1 = f0_1 * fin_l[h0 + 1] + f1_1 * fin_l[16 + h0 + 1];
                float inv_1 = 0.0f;
                if (l_1 > 0.0f) {
                    float _rcp_59 = approx_rcp(l_1);
                    inv_1 = _rcp_59;
                }
                float v_1 = 0.0f;
                if (f0_1 != 0.0f) {
                    v_1 = o0[1] * f0_1;
                }
                if (f1_1 != 0.0f) {
                    v_1 = __fmaf_rn(o1[1], f1_1, v_1);
                }
                res[1] = v_1 * inv_1;
                mm[1] = mx2_1 * sl2;
                ll[1] = l_1;
                float m0_2 = fin_m[h0 + 2];
                float m1_2 = fin_m[16 + h0 + 2];
                float mx2_2;
                asm("max.f32 %0, %1, %2;" : "=f"(mx2_2) : "f"(m0_2), "f"(m1_2));
                float f0_2 = 0.0f;
                float f1_2 = 0.0f;
                if (m0_2 != -CUDART_INF_F) {
                    float _exp2_60 = approx_exp2((m0_2 - mx2_2) * sl2);
                    f0_2 = _exp2_60;
                }
                if (m1_2 != -CUDART_INF_F) {
                    float _exp2_61 = approx_exp2((m1_2 - mx2_2) * sl2);
                    f1_2 = _exp2_61;
                }
                float l_2 = f0_2 * fin_l[h0 + 2] + f1_2 * fin_l[16 + h0 + 2];
                float inv_2 = 0.0f;
                if (l_2 > 0.0f) {
                    float _rcp_62 = approx_rcp(l_2);
                    inv_2 = _rcp_62;
                }
                float v_2 = 0.0f;
                if (f0_2 != 0.0f) {
                    v_2 = o0[2] * f0_2;
                }
                if (f1_2 != 0.0f) {
                    v_2 = __fmaf_rn(o1[2], f1_2, v_2);
                }
                res[2] = v_2 * inv_2;
                mm[2] = mx2_2 * sl2;
                ll[2] = l_2;
                float m0_3 = fin_m[h0 + 3];
                float m1_3 = fin_m[16 + h0 + 3];
                float mx2_3;
                asm("max.f32 %0, %1, %2;" : "=f"(mx2_3) : "f"(m0_3), "f"(m1_3));
                float f0_3 = 0.0f;
                float f1_3 = 0.0f;
                if (m0_3 != -CUDART_INF_F) {
                    float _exp2_63 = approx_exp2((m0_3 - mx2_3) * sl2);
                    f0_3 = _exp2_63;
                }
                if (m1_3 != -CUDART_INF_F) {
                    float _exp2_64 = approx_exp2((m1_3 - mx2_3) * sl2);
                    f1_3 = _exp2_64;
                }
                float l_3 = f0_3 * fin_l[h0 + 3] + f1_3 * fin_l[16 + h0 + 3];
                float inv_3 = 0.0f;
                if (l_3 > 0.0f) {
                    float _rcp_65 = approx_rcp(l_3);
                    inv_3 = _rcp_65;
                }
                float v_3 = 0.0f;
                if (f0_3 != 0.0f) {
                    v_3 = o0[3] * f0_3;
                }
                if (f1_3 != 0.0f) {
                    v_3 = __fmaf_rn(o1[3], f1_3, v_3);
                }
                res[3] = v_3 * inv_3;
                mm[3] = mx2_3 * sl2;
                ll[3] = l_3;
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(o_free_addr);
                of_gen += 1;
                int head0 = batch_7 * num_heads_q + head_kv_7 * group;
                if (num_splits == 1) {
                    if (h0 < group) {
                        int idx_0 = (head0 + h0) * HEAD_DIM + tid_1;
                        uint16_t _e4m3x2_67;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_67) : "f"(0.0f), "f"(res[0] * bmm2_scale));
                        uint8_t _cvt_satfinite_e4m3_f32_66 = (uint8_t)_e4m3x2_67;
                        *reinterpret_cast<unsigned char*>(O + idx_0) = (unsigned char)((unsigned int)(unsigned char)(_cvt_satfinite_e4m3_f32_66));
                    }
                    if (h0 + 1 < group) {
                        int idx_1 = (head0 + h0 + 1) * HEAD_DIM + tid_1;
                        uint16_t _e4m3x2_69;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_69) : "f"(0.0f), "f"(res[1] * bmm2_scale));
                        uint8_t _cvt_satfinite_e4m3_f32_68 = (uint8_t)_e4m3x2_69;
                        *reinterpret_cast<unsigned char*>(O + idx_1) = (unsigned char)((unsigned int)(unsigned char)(_cvt_satfinite_e4m3_f32_68));
                    }
                    if (h0 + 2 < group) {
                        int idx_2 = (head0 + h0 + 2) * HEAD_DIM + tid_1;
                        uint16_t _e4m3x2_71;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_71) : "f"(0.0f), "f"(res[2] * bmm2_scale));
                        uint8_t _cvt_satfinite_e4m3_f32_70 = (uint8_t)_e4m3x2_71;
                        *reinterpret_cast<unsigned char*>(O + idx_2) = (unsigned char)((unsigned int)(unsigned char)(_cvt_satfinite_e4m3_f32_70));
                    }
                    if (h0 + 3 < group) {
                        int idx_3 = (head0 + h0 + 3) * HEAD_DIM + tid_1;
                        uint16_t _e4m3x2_73;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_73) : "f"(0.0f), "f"(res[3] * bmm2_scale));
                        uint8_t _cvt_satfinite_e4m3_f32_72 = (uint8_t)_e4m3x2_73;
                        *reinterpret_cast<unsigned char*>(O + idx_3) = (unsigned char)((unsigned int)(unsigned char)(_cvt_satfinite_e4m3_f32_72));
                    }
                } else {
                    int item = w / num_splits;
                    if (h0 < group) {
                        *(reinterpret_cast<float*>(part_o + ((w * group + h0) * HEAD_DIM + tid_1)) + (0)) = res[0];
                        if (tid_1 == 0) {
                            *(reinterpret_cast<float*>(part_ml + (w * group + h0) * 2) + (0)) = mm[0];
                            *(reinterpret_cast<float*>(part_ml + ((w * group + h0) * 2 + 1)) + (0)) = ll[0];
                        }
                    }
                    if (h0 + 1 < group) {
                        *(reinterpret_cast<float*>(part_o + ((w * group + h0 + 1) * HEAD_DIM + tid_1)) + (0)) = res[1];
                        if (tid_1 == 1) {
                            *(reinterpret_cast<float*>(part_ml + (w * group + h0 + 1) * 2) + (0)) = mm[1];
                            *(reinterpret_cast<float*>(part_ml + ((w * group + h0 + 1) * 2 + 1)) + (0)) = ll[1];
                        }
                    }
                    if (h0 + 2 < group) {
                        *(reinterpret_cast<float*>(part_o + ((w * group + h0 + 2) * HEAD_DIM + tid_1)) + (0)) = res[2];
                        if (tid_1 == 2) {
                            *(reinterpret_cast<float*>(part_ml + (w * group + h0 + 2) * 2) + (0)) = mm[2];
                            *(reinterpret_cast<float*>(part_ml + ((w * group + h0 + 2) * 2 + 1)) + (0)) = ll[2];
                        }
                    }
                    if (h0 + 3 < group) {
                        *(reinterpret_cast<float*>(part_o + ((w * group + h0 + 3) * HEAD_DIM + tid_1)) + (0)) = res[3];
                        if (tid_1 == 3) {
                            *(reinterpret_cast<float*>(part_ml + (w * group + h0 + 3) * 2) + (0)) = mm[3];
                            *(reinterpret_cast<float*>(part_ml + ((w * group + h0 + 3) * 2 + 1)) + (0)) = ll[3];
                        }
                    }
                    __threadfence();
                    asm volatile("barrier.sync 3, 256;" ::: "memory");
                    if (t2 == 0) {
                        int old_count = atomicAdd(&split_count[item], 1);
                        flag[0] = ((old_count + 1 == num_splits) ? 1 : 0);
                    }
                    asm volatile("barrier.sync 3, 256;" ::: "memory");
                    if (flag[0] != 0) {
                        asm volatile("fence.proxy.async.global;" ::: "memory");
                        int item0 = item * num_splits;
                        if (t2 == 0) {
                            mbarrier_arrive_expect_tx(merge_full_addr, num_splits * group * 8);
                            cp_async_bulk_gmem2smem(ml_addr, part_ml + item0 * group * 2, num_splits * group * 8, merge_full_addr);
                        }
                        mbarrier_wait(merge_full_addr, _phase_merge_full_0);
                        _phase_merge_full_0 ^= 1;
                        int wv = warp;
                        if (wv < group) {
                            int h_0 = wv;
                            float mx_s_0 = -CUDART_INF_F;
                            #pragma unroll 1
                            for (int s_2 = lane; s_2 < num_splits; s_2 += 32) {
                                mx_s_0 = max_noftz(mx_s_0, ml[(s_2 * group + h_0) * 2]);
                            }
                            float _shfl_xor_sync_74 = __shfl_xor_sync(0xFFFFFFFF, mx_s_0, 16);
                            mx_s_0 = max_noftz(mx_s_0, _shfl_xor_sync_74);
                            float _shfl_xor_sync_75 = __shfl_xor_sync(0xFFFFFFFF, mx_s_0, 8);
                            mx_s_0 = max_noftz(mx_s_0, _shfl_xor_sync_75);
                            float _shfl_xor_sync_76 = __shfl_xor_sync(0xFFFFFFFF, mx_s_0, 4);
                            mx_s_0 = max_noftz(mx_s_0, _shfl_xor_sync_76);
                            float _shfl_xor_sync_77 = __shfl_xor_sync(0xFFFFFFFF, mx_s_0, 2);
                            mx_s_0 = max_noftz(mx_s_0, _shfl_xor_sync_77);
                            float _shfl_xor_sync_78 = __shfl_xor_sync(0xFFFFFFFF, mx_s_0, 1);
                            mx_s_0 = max_noftz(mx_s_0, _shfl_xor_sync_78);
                            float ws_0 = 0.0f;
                            #pragma unroll 1
                            for (int s_3 = lane; s_3 < num_splits; s_3 += 32) {
                                float m_s_0 = ml[(s_3 * group + h_0) * 2];
                                if (m_s_0 != -CUDART_INF_F) {
                                    float _exp2_79 = approx_exp2(m_s_0 - mx_s_0);
                                    ws_0 = __fmaf_rn(_exp2_79, ml[(s_3 * group + h_0) * 2 + 1], ws_0);
                                }
                            }
                            float _shfl_xor_sync_80 = __shfl_xor_sync(0xFFFFFFFF, ws_0, 16);
                            ws_0 = ws_0 + _shfl_xor_sync_80;
                            float _shfl_xor_sync_81 = __shfl_xor_sync(0xFFFFFFFF, ws_0, 8);
                            ws_0 = ws_0 + _shfl_xor_sync_81;
                            float _shfl_xor_sync_82 = __shfl_xor_sync(0xFFFFFFFF, ws_0, 4);
                            ws_0 = ws_0 + _shfl_xor_sync_82;
                            float _shfl_xor_sync_83 = __shfl_xor_sync(0xFFFFFFFF, ws_0, 2);
                            ws_0 = ws_0 + _shfl_xor_sync_83;
                            float _shfl_xor_sync_84 = __shfl_xor_sync(0xFFFFFFFF, ws_0, 1);
                            ws_0 = ws_0 + _shfl_xor_sync_84;
                            float _rcp_85 = approx_rcp(ws_0);
                            float inv_ws_0 = ((ws_0 > 0.0f) ? _rcp_85 : 0.0f);
                            #pragma unroll 1
                            for (int s_4 = lane; s_4 < num_splits; s_4 += 32) {
                                float m_s2_0 = ml[(s_4 * group + h_0) * 2];
                                float wt_0 = 0.0f;
                                if (m_s2_0 != -CUDART_INF_F) {
                                    float _exp2_86 = approx_exp2(m_s2_0 - mx_s_0);
                                    wt_0 = _exp2_86 * ml[(s_4 * group + h_0) * 2 + 1] * inv_ws_0;
                                }
                                ml[(s_4 * group + h_0) * 2] = wt_0;
                            }
                        }
                        asm volatile("barrier.sync 3, 256;" ::: "memory");
                        int d4 = t2 % 32;
                        int hq = t2 / 32;
                        float acc_o[4];
                        acc_o[0] = 0.0f;
                        acc_o[1] = 0.0f;
                        acc_o[2] = 0.0f;
                        acc_o[3] = 0.0f;
                        int stage_bytes = 65536;
                        if (w + gridDim.x >= num_work) {
                            stage_bytes = 188416;
                        }
                        int sc = stage_bytes / 512 / group;
                        #pragma unroll 1
                        for (int ci = 0; ci < (num_splits + sc - 1) / sc; ci++) {
                            int c0 = ci * sc;
                            int nc = ((num_splits - c0) < (sc) ? (num_splits - c0) : (sc));
                            if (t2 == 0) {
                                mbarrier_arrive_expect_tx(merge_full_addr + 8, nc * group * 512);
                                cp_async_bulk_gmem2smem(mo_addr, part_o + (item0 + c0) * group * HEAD_DIM, nc * group * 512, merge_full_addr + 8);
                            }
                            mbarrier_wait(merge_full_addr + 8, _phase_merge_full_1);
                            _phase_merge_full_1 ^= 1;
                            #pragma unroll 1
                            for (int s = 0; s < nc; s++) {
                                int h_1 = ((hq) < (group - 1) ? (hq) : (group - 1));
                                float wt2_0 = ml[((c0 + s) * group + h_1) * 2];
                                float part4_0[4];
                                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(*reinterpret_cast<uint32_t*>(&part4_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&part4_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part4_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part4_0[(0) + 3]))
                                    : "r"(mo_addr + (unsigned int)(((s * group + h_1) * HEAD_DIM + 4 * d4) * 4)));
                                acc_o[0] = __fmaf_rn(part4_0[0], wt2_0, acc_o[0]);
                                acc_o[1] = __fmaf_rn(part4_0[1], wt2_0, acc_o[1]);
                                acc_o[2] = __fmaf_rn(part4_0[2], wt2_0, acc_o[2]);
                                acc_o[3] = __fmaf_rn(part4_0[3], wt2_0, acc_o[3]);
                            }
                            asm volatile("barrier.sync 3, 256;" ::: "memory");
                        }
                        int h_2 = hq;
                        if (h_2 < group) {
                            int idx_4 = (head0 + h_2) * HEAD_DIM + 4 * d4;
                            uint16_t _e4m3x2_88;
                            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_88) : "f"(0.0f), "f"(acc_o[0] * bmm2_scale));
                            uint8_t _cvt_satfinite_e4m3_f32_87 = (uint8_t)_e4m3x2_88;
                            uint16_t _e4m3x2_90;
                            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_90) : "f"(0.0f), "f"(acc_o[1] * bmm2_scale));
                            uint8_t _cvt_satfinite_e4m3_f32_89 = (uint8_t)_e4m3x2_90;
                            uint16_t _e4m3x2_92;
                            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_92) : "f"(0.0f), "f"(acc_o[2] * bmm2_scale));
                            uint8_t _cvt_satfinite_e4m3_f32_91 = (uint8_t)_e4m3x2_92;
                            uint16_t _e4m3x2_94;
                            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_94) : "f"(0.0f), "f"(acc_o[3] * bmm2_scale));
                            uint8_t _cvt_satfinite_e4m3_f32_93 = (uint8_t)_e4m3x2_94;
                            uint32_t w8_0;
                            asm("{ .reg .b32 lo, hi; mov.b32 lo, {%1, %2}; mov.b32 hi, {%3, %4}; prmt.b32 %0, lo, hi, 0x6420; }"
                                : "=r"(w8_0) : "h"(_e4m3x2_88), "h"(_e4m3x2_90), "h"(_e4m3x2_92), "h"(_e4m3x2_94));
                            *(reinterpret_cast<unsigned int*>(O + idx_4) + (0)) = w8_0;
                        }
                        if (t2 == 0) {
                            *(reinterpret_cast<int*>(split_count + item) + (0)) = 0;
                        }
                    }
                }
                seq_len = len_next;
            }
        }
    }
    // ---- Role: mma ----
    if (warp == 8) {
        { // mma_main
            unsigned int q_stage = 0;
            unsigned int k_stage = 0;
            unsigned int v_stage = 0;
            int seq_len_1 = len_first;
            unsigned int _phase_q_full = 0;
            unsigned int _phase_k_full = 0;
            unsigned int _phase_s_empty_0 = 1;
            unsigned int _phase_s_empty_1 = 1;
            unsigned int _phase_o_free_0 = 1;
            unsigned int _phase_p_full_0 = 0;
            unsigned int _phase_v_full = 0;
            unsigned int _phase_p_full_1 = 0;
            #pragma unroll 1
            for (int w_1 = blockIdx.x; w_1 < num_work; w_1 += gridDim.x) {
                int split_5 = w_1 % num_splits;
                int head_kv_5 = w_1 / num_splits % num_heads_kv;
                int batch_5 = w_1 / num_splits / num_heads_kv;
                int total_blocks_1 = (seq_len_1 + 128 - 1) / 128;
                int blk0_1 = split_5 * blocks_per_split;
                int _min_0_1 = ((total_blocks_1 - blk0_1) < (blocks_per_split) ? (total_blocks_1 - blk0_1) : (blocks_per_split));
                int n_1 = ((_min_0_1) > (0) ? (_min_0_1) : (0));
                int _min_1_1 = ((w_1 + gridDim.x) < (num_work - 1) ? (w_1 + gridDim.x) : (num_work - 1));
                int split_6 = _min_1_1 % num_splits;
                int _min_2_1 = ((w_1 + gridDim.x) < (num_work - 1) ? (w_1 + gridDim.x) : (num_work - 1));
                int head_kv_6 = _min_2_1 / num_splits % num_heads_kv;
                int _min_3_1 = ((w_1 + gridDim.x) < (num_work - 1) ? (w_1 + gridDim.x) : (num_work - 1));
                int batch_6 = _min_3_1 / num_splits / num_heads_kv;
                int len_next_1 = seq_lens[batch_6];
                if (n_1 > 0) {
                    mbarrier_wait(q_full_addr + (q_stage) * 8, _phase_q_full);
                    int q_lo = make_warp_uniform((((smem_q_addr) >> 4) & 0x7FFF) + (q_stage) * 128);
                    mbarrier_wait(k_full_addr + (k_stage) * 8, _phase_k_full);
                    mbarrier_wait(s_empty_addr, _phase_s_empty_0);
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
                    "mov.b32 id, 671219728;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 16;\n\t"
                    "add.u32 blo, blo, 4;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_s), "r"(q_lo), "r"(tmem_k + k_stage * 32), "r"(0) : "memory");
                    elect_commit(k_empty_addr + (k_stage) * 8);
                    elect_commit(s_full_addr);
                    k_stage += 1;
                    if (k_stage == 4) { k_stage = 0; _phase_k_full ^= 1; }
                    _phase_s_empty_0 ^= 1;
                    if (n_1 > 1) {
                        mbarrier_wait(k_full_addr + (k_stage) * 8, _phase_k_full);
                        mbarrier_wait(s_empty_addr + 8, _phase_s_empty_1);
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
                    "mov.b32 id, 671219728;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 16;\n\t"
                    "add.u32 blo, blo, 4;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"((tmem_s + (16))), "r"(q_lo), "r"(tmem_k + k_stage * 32), "r"(0) : "memory");
                        elect_commit(k_empty_addr + (k_stage) * 8);
                        elect_commit(s_full_addr + 8);
                        k_stage += 1;
                        if (k_stage == 4) { k_stage = 0; _phase_k_full ^= 1; }
                        _phase_s_empty_1 ^= 1;
                    }
                    mbarrier_wait(o_free_addr, _phase_o_free_0);
                    _phase_o_free_0 ^= 1;
                    #pragma unroll 1
                    for (int jp = 0; jp < (n_1 + 1) / 2; jp++) {
                        if (2 * jp < n_1) {
                            mbarrier_wait(p_full_addr, _phase_p_full_0);
                            mbarrier_wait(v_full_addr + (v_stage) * 8, _phase_v_full);
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int a_lo_0 = ((((smem_v_addr) >> 4) & 0x7FFF) | 0x4000000) + (v_stage) * 1024;
                            int b_lo_0 = (((smem_p_addr) >> 4) & 0x7FFF) + (0) * 128;
                            asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 671252496;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 512;\n\t"
                    "add.u32 blo, blo, 4;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(a_lo_0), "r"(b_lo_0), "r"(tmem_o), "r"(((jp == 0) ? 0 : 1)) : "memory");
                            elect_commit(v_empty_addr + (v_stage) * 8);
                            elect_commit(pv_done_addr);
                            v_stage += 1;
                            if (v_stage == 3) { v_stage = 0; _phase_v_full ^= 1; }
                            _phase_p_full_0 ^= 1;
                            if (2 * jp + 2 < n_1) {
                                mbarrier_wait(k_full_addr + (k_stage) * 8, _phase_k_full);
                                mbarrier_wait(s_empty_addr, _phase_s_empty_0);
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
                    "mov.b32 id, 671219728;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 16;\n\t"
                    "add.u32 blo, blo, 4;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_s), "r"(q_lo), "r"(tmem_k + k_stage * 32), "r"(0) : "memory");
                                elect_commit(k_empty_addr + (k_stage) * 8);
                                elect_commit(s_full_addr);
                                k_stage += 1;
                                if (k_stage == 4) { k_stage = 0; _phase_k_full ^= 1; }
                                _phase_s_empty_0 ^= 1;
                            }
                        }
                        if (2 * jp + 1 < n_1) {
                            mbarrier_wait(p_full_addr + 8, _phase_p_full_1);
                            mbarrier_wait(v_full_addr + (v_stage) * 8, _phase_v_full);
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int a_lo_1 = ((((smem_v_addr) >> 4) & 0x7FFF) | 0x4000000) + (v_stage) * 1024;
                            int b_lo_1 = (((smem_p_addr) >> 4) & 0x7FFF) + (1) * 128;
                            asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 671252496;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 512;\n\t"
                    "add.u32 blo, blo, 4;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(a_lo_1), "r"(b_lo_1), "r"((tmem_o + (16))), "r"(((jp == 0) ? 0 : 1)) : "memory");
                            elect_commit(v_empty_addr + (v_stage) * 8);
                            elect_commit(pv_done_addr + 8);
                            v_stage += 1;
                            if (v_stage == 3) { v_stage = 0; _phase_v_full ^= 1; }
                            _phase_p_full_1 ^= 1;
                            if (2 * jp + 1 + 2 < n_1) {
                                mbarrier_wait(k_full_addr + (k_stage) * 8, _phase_k_full);
                                mbarrier_wait(s_empty_addr + 8, _phase_s_empty_1);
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
                    "mov.b32 id, 671219728;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 16;\n\t"
                    "add.u32 blo, blo, 4;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"((tmem_s + (16))), "r"(q_lo), "r"(tmem_k + k_stage * 32), "r"(0) : "memory");
                                elect_commit(k_empty_addr + (k_stage) * 8);
                                elect_commit(s_full_addr + 8);
                                k_stage += 1;
                                if (k_stage == 4) { k_stage = 0; _phase_k_full ^= 1; }
                                _phase_s_empty_1 ^= 1;
                            }
                        }
                    }
                    elect_commit(q_empty_addr + (q_stage) * 8);
                    q_stage += 1;
                    if (q_stage == 2) { q_stage = 0; _phase_q_full ^= 1; }
                } else {
                    mbarrier_wait(o_free_addr, _phase_o_free_0);
                    _phase_o_free_0 ^= 1;
                }
                seq_len_1 = len_next_1;
            }
            mbarrier_wait(o_free_addr, _phase_o_free_0);
            asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(256));
        }
    }
    // ---- Role: load ----
    if (warp == 9) {
        { // load_main
            unsigned int raw_stage = 0;
            unsigned int q_stage_1 = 0;
            int seq_len_2 = len_first;
            int pid_item = pid_first;
            unsigned int _phase_q_empty = 1;
            unsigned int _phase_raw_empty = 1;
            #pragma unroll 1
            for (int w_2 = blockIdx.x; w_2 < num_work; w_2 += gridDim.x) {
                int split_0 = w_2 % num_splits;
                int head_kv_0 = w_2 / num_splits % num_heads_kv;
                int batch_0 = w_2 / num_splits / num_heads_kv;
                int total_blocks_2 = (seq_len_2 + 128 - 1) / 128;
                int blk0_2 = split_0 * blocks_per_split;
                int _min_0_2 = ((total_blocks_2 - blk0_2) < (blocks_per_split) ? (total_blocks_2 - blk0_2) : (blocks_per_split));
                int n_2 = ((_min_0_2) > (0) ? (_min_0_2) : (0));
                int _min_1_2 = ((w_2 + gridDim.x) < (num_work - 1) ? (w_2 + gridDim.x) : (num_work - 1));
                int split_1 = _min_1_2 % num_splits;
                int _min_2_2 = ((w_2 + gridDim.x) < (num_work - 1) ? (w_2 + gridDim.x) : (num_work - 1));
                int head_kv_1 = _min_2_2 / num_splits % num_heads_kv;
                int _min_3_2 = ((w_2 + gridDim.x) < (num_work - 1) ? (w_2 + gridDim.x) : (num_work - 1));
                int batch_1 = _min_3_2 / num_splits / num_heads_kv;
                int len_next_2 = seq_lens[batch_1];
                int last_page = (((seq_len_2 - 1) / 16) > (0) ? ((seq_len_2 - 1) / 16) : (0));
                int pt_row = batch_0 * max_pages;
                if (n_2 > 0) {
                    mbarrier_wait(q_empty_addr + (q_stage_1) * 8, _phase_q_empty);
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(q_full_addr + (q_stage_1) * 8, 1024);
                        tma_2d_gmem2smem(smem_q_addr + q_stage_1 * 2048, (&Q), 0, batch_0 * num_heads_q + head_kv_0 * group, q_full_addr + (q_stage_1) * 8);
                    }
                    q_stage_1 += 1;
                    if (q_stage_1 == 2) { q_stage_1 = 0; _phase_q_empty ^= 1; }
                    int pid = pid_item;
                    #pragma unroll 1
                    for (int j_1 = 0; j_1 < n_2; j_1++) {
                        int nxt = 0;
                        if (j_1 + 1 < n_2) {
                            int _min_4_1 = (((blk0_2 + j_1 + 1) * 8 + lane % 8) < (last_page) ? ((blk0_2 + j_1 + 1) * 8 + lane % 8) : (last_page));
                            nxt = page_table[pt_row + _min_4_1];
                        }
                        mbarrier_wait(raw_empty_addr + (raw_stage) * 8, _phase_raw_empty);
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        unsigned int stage_addr = raw_codes_addr + raw_stage * 18432;
                        unsigned int sf_addr = raw_sf_addr + raw_stage * 18432;
                        int pages[8];
                        int _shfl_sync_5 = __shfl_sync(0xFFFFFFFF, pid, 0);
                        pages[0] = _shfl_sync_5;
                        int _shfl_sync_6 = __shfl_sync(0xFFFFFFFF, pid, 1);
                        pages[1] = _shfl_sync_6;
                        int _shfl_sync_7 = __shfl_sync(0xFFFFFFFF, pid, 2);
                        pages[2] = _shfl_sync_7;
                        int _shfl_sync_8 = __shfl_sync(0xFFFFFFFF, pid, 3);
                        pages[3] = _shfl_sync_8;
                        int _shfl_sync_9 = __shfl_sync(0xFFFFFFFF, pid, 4);
                        pages[4] = _shfl_sync_9;
                        int _shfl_sync_10 = __shfl_sync(0xFFFFFFFF, pid, 5);
                        pages[5] = _shfl_sync_10;
                        int _shfl_sync_11 = __shfl_sync(0xFFFFFFFF, pid, 6);
                        pages[6] = _shfl_sync_11;
                        int _shfl_sync_12 = __shfl_sync(0xFFFFFFFF, pid, 7);
                        pages[7] = _shfl_sync_12;
                        if (elect_sync()) {
                            mbarrier_arrive_expect_tx(raw_full_addr + (raw_stage) * 8, 18432);
                            int row_0 = (pages[0] * num_heads_kv + head_kv_0) * 16;
                            tma_2d_gmem2smem(stage_addr, (&Kc), 0, row_0, raw_full_addr + (raw_stage) * 8);
                            tma_2d_gmem2smem(sf_addr, (&Ksf), 0, row_0 / 16, raw_full_addr + (raw_stage) * 8);
                            tma_2d_gmem2smem(stage_addr + 8192, (&Vc), 0, row_0, raw_full_addr + (raw_stage) * 8);
                            tma_2d_gmem2smem(sf_addr + 1024, (&Vsf), 0, row_0 / 16, raw_full_addr + (raw_stage) * 8);
                            int row_1 = (pages[1] * num_heads_kv + head_kv_0) * 16;
                            tma_2d_gmem2smem(stage_addr + 1024, (&Kc), 0, row_1, raw_full_addr + (raw_stage) * 8);
                            tma_2d_gmem2smem(sf_addr + 128, (&Ksf), 0, row_1 / 16, raw_full_addr + (raw_stage) * 8);
                            tma_2d_gmem2smem(stage_addr + 9216, (&Vc), 0, row_1, raw_full_addr + (raw_stage) * 8);
                            tma_2d_gmem2smem(sf_addr + 1152, (&Vsf), 0, row_1 / 16, raw_full_addr + (raw_stage) * 8);
                            int row_2 = (pages[2] * num_heads_kv + head_kv_0) * 16;
                            tma_2d_gmem2smem(stage_addr + 2048, (&Kc), 0, row_2, raw_full_addr + (raw_stage) * 8);
                            tma_2d_gmem2smem(sf_addr + 256, (&Ksf), 0, row_2 / 16, raw_full_addr + (raw_stage) * 8);
                            tma_2d_gmem2smem(stage_addr + 10240, (&Vc), 0, row_2, raw_full_addr + (raw_stage) * 8);
                            tma_2d_gmem2smem(sf_addr + 1280, (&Vsf), 0, row_2 / 16, raw_full_addr + (raw_stage) * 8);
                            int row_3 = (pages[3] * num_heads_kv + head_kv_0) * 16;
                            tma_2d_gmem2smem(stage_addr + 3072, (&Kc), 0, row_3, raw_full_addr + (raw_stage) * 8);
                            tma_2d_gmem2smem(sf_addr + 384, (&Ksf), 0, row_3 / 16, raw_full_addr + (raw_stage) * 8);
                            tma_2d_gmem2smem(stage_addr + 11264, (&Vc), 0, row_3, raw_full_addr + (raw_stage) * 8);
                            tma_2d_gmem2smem(sf_addr + 1408, (&Vsf), 0, row_3 / 16, raw_full_addr + (raw_stage) * 8);
                            int row_4 = (pages[4] * num_heads_kv + head_kv_0) * 16;
                            tma_2d_gmem2smem(stage_addr + 4096, (&Kc), 0, row_4, raw_full_addr + (raw_stage) * 8);
                            tma_2d_gmem2smem(sf_addr + 512, (&Ksf), 0, row_4 / 16, raw_full_addr + (raw_stage) * 8);
                            tma_2d_gmem2smem(stage_addr + 12288, (&Vc), 0, row_4, raw_full_addr + (raw_stage) * 8);
                            tma_2d_gmem2smem(sf_addr + 1536, (&Vsf), 0, row_4 / 16, raw_full_addr + (raw_stage) * 8);
                            int row_5 = (pages[5] * num_heads_kv + head_kv_0) * 16;
                            tma_2d_gmem2smem(stage_addr + 5120, (&Kc), 0, row_5, raw_full_addr + (raw_stage) * 8);
                            tma_2d_gmem2smem(sf_addr + 640, (&Ksf), 0, row_5 / 16, raw_full_addr + (raw_stage) * 8);
                            tma_2d_gmem2smem(stage_addr + 13312, (&Vc), 0, row_5, raw_full_addr + (raw_stage) * 8);
                            tma_2d_gmem2smem(sf_addr + 1664, (&Vsf), 0, row_5 / 16, raw_full_addr + (raw_stage) * 8);
                            int row_6 = (pages[6] * num_heads_kv + head_kv_0) * 16;
                            tma_2d_gmem2smem(stage_addr + 6144, (&Kc), 0, row_6, raw_full_addr + (raw_stage) * 8);
                            tma_2d_gmem2smem(sf_addr + 768, (&Ksf), 0, row_6 / 16, raw_full_addr + (raw_stage) * 8);
                            tma_2d_gmem2smem(stage_addr + 14336, (&Vc), 0, row_6, raw_full_addr + (raw_stage) * 8);
                            tma_2d_gmem2smem(sf_addr + 1792, (&Vsf), 0, row_6 / 16, raw_full_addr + (raw_stage) * 8);
                            int row_7 = (pages[7] * num_heads_kv + head_kv_0) * 16;
                            tma_2d_gmem2smem(stage_addr + 7168, (&Kc), 0, row_7, raw_full_addr + (raw_stage) * 8);
                            tma_2d_gmem2smem(sf_addr + 896, (&Ksf), 0, row_7 / 16, raw_full_addr + (raw_stage) * 8);
                            tma_2d_gmem2smem(stage_addr + 15360, (&Vc), 0, row_7, raw_full_addr + (raw_stage) * 8);
                            tma_2d_gmem2smem(sf_addr + 1920, (&Vsf), 0, row_7 / 16, raw_full_addr + (raw_stage) * 8);
                        }
                        raw_stage += 1;
                        if (raw_stage == 4) { raw_stage = 0; _phase_raw_empty ^= 1; }
                        pid = nxt;
                    }
                }
                int _min_13 = ((w_2 + gridDim.x) < (num_work - 1) ? (w_2 + gridDim.x) : (num_work - 1));
                int split_2 = _min_13 % num_splits;
                int _min_14 = ((w_2 + gridDim.x) < (num_work - 1) ? (w_2 + gridDim.x) : (num_work - 1));
                int head_kv_2 = _min_14 / num_splits % num_heads_kv;
                int _min_15 = ((w_2 + gridDim.x) < (num_work - 1) ? (w_2 + gridDim.x) : (num_work - 1));
                int batch_2 = _min_15 / num_splits / num_heads_kv;
                int _min_16 = ((split_2 * blocks_per_split * 8 + lane % 8) < (max_pages - 1) ? (split_2 * blocks_per_split * 8 + lane % 8) : (max_pages - 1));
                pid_item = page_table[batch_2 * max_pages + _min_16];
                seq_len_2 = len_next_2;
            }
        }
    }
    // ---- Role: idle ----
    if (warp >= 10 && warp <= 11) {
        // idle — no tasks assigned
    }
    // ---- Role: expander ----
    if (warp >= 12 && warp <= 19) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 88;");
        { // expander_main
            int r = warp % 4 * 32 + lane;
            int hk = (warp - 12) / 4;
            unsigned int lane_off_1 = (unsigned int)(warp % 4 * 32 << 16);
            unsigned int raw_stage_1 = 0;
            unsigned int k_stage_1 = 0;
            unsigned int v_stage_1 = 0;
            int seq_len_3 = len_first;
            unsigned int _phase_raw_full = 0;
            unsigned int _phase_k_empty = 1;
            unsigned int _phase_v_empty = 1;
            #pragma unroll 1
            for (int w_3 = blockIdx.x; w_3 < num_work; w_3 += gridDim.x) {
                int split_3 = w_3 % num_splits;
                int head_kv_3 = w_3 / num_splits % num_heads_kv;
                int batch_3 = w_3 / num_splits / num_heads_kv;
                int total_blocks_3 = (seq_len_3 + 128 - 1) / 128;
                int blk0_3 = split_3 * blocks_per_split;
                int _min_0_3 = ((total_blocks_3 - blk0_3) < (blocks_per_split) ? (total_blocks_3 - blk0_3) : (blocks_per_split));
                int n_3 = ((_min_0_3) > (0) ? (_min_0_3) : (0));
                int _min_1_3 = ((w_3 + gridDim.x) < (num_work - 1) ? (w_3 + gridDim.x) : (num_work - 1));
                int split_4 = _min_1_3 % num_splits;
                int _min_2_3 = ((w_3 + gridDim.x) < (num_work - 1) ? (w_3 + gridDim.x) : (num_work - 1));
                int head_kv_4 = _min_2_3 / num_splits % num_heads_kv;
                int _min_3_3 = ((w_3 + gridDim.x) < (num_work - 1) ? (w_3 + gridDim.x) : (num_work - 1));
                int batch_4 = _min_3_3 / num_splits / num_heads_kv;
                int len_next_3 = seq_lens[batch_4];
                #pragma unroll 1
                for (int j_2 = 0; j_2 < n_3; j_2++) {
                    unsigned int stage_addr_1 = raw_codes_addr + raw_stage_1 * 18432;
                    mbarrier_wait(raw_full_addr + (raw_stage_1) * 8, _phase_raw_full);
                    mbarrier_wait(k_empty_addr + (k_stage_1) * 8, _phase_k_empty);
                    unsigned int ksc[1];
                    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&ksc[0])) : "r"(raw_sf_addr + raw_stage_1 * 18432 + (unsigned int)(r * 8 + hk * 4)));
                    unsigned int wk0[4];
                    unsigned int wk1[4];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&wk0[0])), "=r"(*reinterpret_cast<uint32_t*>(&wk0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&wk0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&wk0[(0) + 3]))
                        : "r"((stage_addr_1 + (unsigned int)(r * 64 + 2 * hk * 16 ^ (r * 64 + 2 * hk * 16 >> 7 & 3) << 4))));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&wk1[0])), "=r"(*reinterpret_cast<uint32_t*>(&wk1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&wk1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&wk1[(0) + 3]))
                        : "r"((stage_addr_1 + (unsigned int)(r * 64 + (2 * hk + 1) * 16 ^ (r * 64 + (2 * hk + 1) * 16 >> 7 & 3) << 4))));
                    unsigned int ek[16];
                    unsigned int word_0 = ksc[0];
                    {
                        uint16_t _qmul4_pair_4_sb0 = (uint16_t)((word_0) & 0xFFu);
                        uint16_t _qmul4_pair_4_s0 = (uint16_t)(_qmul4_pair_4_sb0 | (_qmul4_pair_4_sb0 << 8));
                        uint16_t _qmul4_pair_4_sb1 = (uint16_t)((word_0 >> 8) & 0xFFu);
                        uint16_t _qmul4_pair_4_s1 = (uint16_t)(_qmul4_pair_4_sb1 | (_qmul4_pair_4_sb1 << 8));
                        asm volatile("{\n"
                            ".reg .b8 b0, b1, b2, b3;\n"
                            ".reg .b32 ah0, ah1, ah2, ah3, sh0, sh1;\n"
                            ".reg .b16 e0, e1, e2, e3;\n"
                            "cvt.rn.f16x2.e4m3x2 sh0, %8;\n"
                            "cvt.rn.f16x2.e4m3x2 sh1, %9;\n"
                            "mov.b32 {b0, b1, b2, b3}, %10;\n"
                            "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                            "mul.rn.f16x2 ah0, ah0, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                            "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                            "mul.rn.f16x2 ah1, ah1, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                            "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                            "mul.rn.f16x2 ah2, ah2, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                            "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                            "mul.rn.f16x2 ah3, ah3, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                            "mov.b32 %0, {e0, e1};\n"
                            "mov.b32 %1, {e2, e3};\n"
                            "mov.b32 {b0, b1, b2, b3}, %11;\n"
                            "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                            "mul.rn.f16x2 ah0, ah0, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                            "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                            "mul.rn.f16x2 ah1, ah1, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                            "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                            "mul.rn.f16x2 ah2, ah2, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                            "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                            "mul.rn.f16x2 ah3, ah3, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                            "mov.b32 %2, {e0, e1};\n"
                            "mov.b32 %3, {e2, e3};\n"
                            "mov.b32 {b0, b1, b2, b3}, %12;\n"
                            "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                            "mul.rn.f16x2 ah0, ah0, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                            "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                            "mul.rn.f16x2 ah1, ah1, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                            "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                            "mul.rn.f16x2 ah2, ah2, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                            "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                            "mul.rn.f16x2 ah3, ah3, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                            "mov.b32 %4, {e0, e1};\n"
                            "mov.b32 %5, {e2, e3};\n"
                            "mov.b32 {b0, b1, b2, b3}, %13;\n"
                            "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                            "mul.rn.f16x2 ah0, ah0, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                            "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                            "mul.rn.f16x2 ah1, ah1, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                            "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                            "mul.rn.f16x2 ah2, ah2, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                            "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                            "mul.rn.f16x2 ah3, ah3, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                            "mov.b32 %6, {e0, e1};\n"
                            "mov.b32 %7, {e2, e3};\n"
                            "}\n"
                            : "=&r"(ek[0]), "=&r"(ek[1]), "=&r"(ek[2]), "=&r"(ek[3]), "=&r"(ek[4]), "=&r"(ek[5]), "=&r"(ek[6]), "=&r"(ek[7])
                            : "h"(_qmul4_pair_4_s0), "h"(_qmul4_pair_4_s1), "r"(wk0[0]), "r"(wk0[1]), "r"(wk0[2]), "r"(wk0[3]));
                    }
                    unsigned int word_1 = ksc[0] >> 16;
                    {
                        uint16_t _qmul4_pair_5_sb0 = (uint16_t)((word_1) & 0xFFu);
                        uint16_t _qmul4_pair_5_s0 = (uint16_t)(_qmul4_pair_5_sb0 | (_qmul4_pair_5_sb0 << 8));
                        uint16_t _qmul4_pair_5_sb1 = (uint16_t)((word_1 >> 8) & 0xFFu);
                        uint16_t _qmul4_pair_5_s1 = (uint16_t)(_qmul4_pair_5_sb1 | (_qmul4_pair_5_sb1 << 8));
                        asm volatile("{\n"
                            ".reg .b8 b0, b1, b2, b3;\n"
                            ".reg .b32 ah0, ah1, ah2, ah3, sh0, sh1;\n"
                            ".reg .b16 e0, e1, e2, e3;\n"
                            "cvt.rn.f16x2.e4m3x2 sh0, %8;\n"
                            "cvt.rn.f16x2.e4m3x2 sh1, %9;\n"
                            "mov.b32 {b0, b1, b2, b3}, %10;\n"
                            "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                            "mul.rn.f16x2 ah0, ah0, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                            "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                            "mul.rn.f16x2 ah1, ah1, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                            "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                            "mul.rn.f16x2 ah2, ah2, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                            "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                            "mul.rn.f16x2 ah3, ah3, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                            "mov.b32 %0, {e0, e1};\n"
                            "mov.b32 %1, {e2, e3};\n"
                            "mov.b32 {b0, b1, b2, b3}, %11;\n"
                            "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                            "mul.rn.f16x2 ah0, ah0, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                            "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                            "mul.rn.f16x2 ah1, ah1, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                            "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                            "mul.rn.f16x2 ah2, ah2, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                            "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                            "mul.rn.f16x2 ah3, ah3, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                            "mov.b32 %2, {e0, e1};\n"
                            "mov.b32 %3, {e2, e3};\n"
                            "mov.b32 {b0, b1, b2, b3}, %12;\n"
                            "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                            "mul.rn.f16x2 ah0, ah0, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                            "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                            "mul.rn.f16x2 ah1, ah1, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                            "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                            "mul.rn.f16x2 ah2, ah2, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                            "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                            "mul.rn.f16x2 ah3, ah3, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                            "mov.b32 %4, {e0, e1};\n"
                            "mov.b32 %5, {e2, e3};\n"
                            "mov.b32 {b0, b1, b2, b3}, %13;\n"
                            "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                            "mul.rn.f16x2 ah0, ah0, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                            "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                            "mul.rn.f16x2 ah1, ah1, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                            "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                            "mul.rn.f16x2 ah2, ah2, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                            "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                            "mul.rn.f16x2 ah3, ah3, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                            "mov.b32 %6, {e0, e1};\n"
                            "mov.b32 %7, {e2, e3};\n"
                            "}\n"
                            : "=&r"(ek[8]), "=&r"(ek[9]), "=&r"(ek[10]), "=&r"(ek[11]), "=&r"(ek[12]), "=&r"(ek[13]), "=&r"(ek[14]), "=&r"(ek[15])
                            : "h"(_qmul4_pair_5_s0), "h"(_qmul4_pair_5_s1), "r"(wk1[0]), "r"(wk1[1]), "r"(wk1[2]), "r"(wk1[3]));
                    }
                    asm volatile(
                        "tcgen05.st.sync.aligned.32x32b.x16.b32"
                        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                        :: "r"(taddr + (unsigned int)(64 + hk * 16) + k_stage_1 * 32 + lane_off_1), "r"(*reinterpret_cast<const uint32_t*>(&ek[0])), "r"(*reinterpret_cast<const uint32_t*>(&ek[1])), "r"(*reinterpret_cast<const uint32_t*>(&ek[2])), "r"(*reinterpret_cast<const uint32_t*>(&ek[3])), "r"(*reinterpret_cast<const uint32_t*>(&ek[4])), "r"(*reinterpret_cast<const uint32_t*>(&ek[5])), "r"(*reinterpret_cast<const uint32_t*>(&ek[6])), "r"(*reinterpret_cast<const uint32_t*>(&ek[7])), "r"(*reinterpret_cast<const uint32_t*>(&ek[8])), "r"(*reinterpret_cast<const uint32_t*>(&ek[9])), "r"(*reinterpret_cast<const uint32_t*>(&ek[10])), "r"(*reinterpret_cast<const uint32_t*>(&ek[11])), "r"(*reinterpret_cast<const uint32_t*>(&ek[12])), "r"(*reinterpret_cast<const uint32_t*>(&ek[13])), "r"(*reinterpret_cast<const uint32_t*>(&ek[14])), "r"(*reinterpret_cast<const uint32_t*>(&ek[15])));
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    mbarrier_arrive(k_full_addr + (k_stage_1) * 8);
                    k_stage_1 += 1;
                    if (k_stage_1 == 4) { k_stage_1 = 0; _phase_k_empty ^= 1; }
                    mbarrier_wait(v_empty_addr + (v_stage_1) * 8, _phase_v_empty);
                    unsigned int vsc[4];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&vsc[0])), "=r"(*reinterpret_cast<uint32_t*>(&vsc[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vsc[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vsc[(0) + 3]))
                        : "r"(raw_sf_addr + raw_stage_1 * 18432 + (unsigned int)(1024 + (r & -4) * 8 + hk * 16)));
                    unsigned int sh = (unsigned int)(r % 4 * 8);
                    unsigned int wv0[4];
                    unsigned int wv1[4];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&wv0[0])), "=r"(*reinterpret_cast<uint32_t*>(&wv0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&wv0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&wv0[(0) + 3]))
                        : "r"((stage_addr_1 + (unsigned int)(8192 + (r * 64 + 2 * hk * 16 ^ (r * 64 + 2 * hk * 16 >> 7 & 3) << 4)))));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&wv1[0])), "=r"(*reinterpret_cast<uint32_t*>(&wv1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&wv1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&wv1[(0) + 3]))
                        : "r"((stage_addr_1 + (unsigned int)(8192 + (r * 64 + (2 * hk + 1) * 16 ^ (r * 64 + (2 * hk + 1) * 16 >> 7 & 3) << 4)))));
                    unsigned int ev[16];
                    {
                        uint16_t _qmul4_pair_6_sb0 = (uint16_t)((vsc[0] >> sh) & 0xFFu);
                        uint16_t _qmul4_pair_6_s0 = (uint16_t)(_qmul4_pair_6_sb0 | (_qmul4_pair_6_sb0 << 8));
                        uint16_t _qmul4_pair_6_sb1 = (uint16_t)((vsc[1] >> sh) & 0xFFu);
                        uint16_t _qmul4_pair_6_s1 = (uint16_t)(_qmul4_pair_6_sb1 | (_qmul4_pair_6_sb1 << 8));
                        asm volatile("{\n"
                            ".reg .b8 b0, b1, b2, b3;\n"
                            ".reg .b32 ah0, ah1, ah2, ah3, sh0, sh1;\n"
                            ".reg .b16 e0, e1, e2, e3;\n"
                            "cvt.rn.f16x2.e4m3x2 sh0, %8;\n"
                            "cvt.rn.f16x2.e4m3x2 sh1, %9;\n"
                            "mov.b32 {b0, b1, b2, b3}, %10;\n"
                            "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                            "mul.rn.f16x2 ah0, ah0, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                            "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                            "mul.rn.f16x2 ah1, ah1, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                            "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                            "mul.rn.f16x2 ah2, ah2, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                            "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                            "mul.rn.f16x2 ah3, ah3, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                            "mov.b32 %0, {e0, e1};\n"
                            "mov.b32 %1, {e2, e3};\n"
                            "mov.b32 {b0, b1, b2, b3}, %11;\n"
                            "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                            "mul.rn.f16x2 ah0, ah0, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                            "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                            "mul.rn.f16x2 ah1, ah1, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                            "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                            "mul.rn.f16x2 ah2, ah2, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                            "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                            "mul.rn.f16x2 ah3, ah3, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                            "mov.b32 %2, {e0, e1};\n"
                            "mov.b32 %3, {e2, e3};\n"
                            "mov.b32 {b0, b1, b2, b3}, %12;\n"
                            "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                            "mul.rn.f16x2 ah0, ah0, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                            "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                            "mul.rn.f16x2 ah1, ah1, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                            "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                            "mul.rn.f16x2 ah2, ah2, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                            "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                            "mul.rn.f16x2 ah3, ah3, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                            "mov.b32 %4, {e0, e1};\n"
                            "mov.b32 %5, {e2, e3};\n"
                            "mov.b32 {b0, b1, b2, b3}, %13;\n"
                            "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                            "mul.rn.f16x2 ah0, ah0, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                            "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                            "mul.rn.f16x2 ah1, ah1, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                            "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                            "mul.rn.f16x2 ah2, ah2, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                            "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                            "mul.rn.f16x2 ah3, ah3, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                            "mov.b32 %6, {e0, e1};\n"
                            "mov.b32 %7, {e2, e3};\n"
                            "}\n"
                            : "=&r"(ev[0]), "=&r"(ev[1]), "=&r"(ev[2]), "=&r"(ev[3]), "=&r"(ev[4]), "=&r"(ev[5]), "=&r"(ev[6]), "=&r"(ev[7])
                            : "h"(_qmul4_pair_6_s0), "h"(_qmul4_pair_6_s1), "r"(wv0[0]), "r"(wv0[1]), "r"(wv0[2]), "r"(wv0[3]));
                    }
                    {
                        uint16_t _qmul4_pair_7_sb0 = (uint16_t)((vsc[2] >> sh) & 0xFFu);
                        uint16_t _qmul4_pair_7_s0 = (uint16_t)(_qmul4_pair_7_sb0 | (_qmul4_pair_7_sb0 << 8));
                        uint16_t _qmul4_pair_7_sb1 = (uint16_t)((vsc[3] >> sh) & 0xFFu);
                        uint16_t _qmul4_pair_7_s1 = (uint16_t)(_qmul4_pair_7_sb1 | (_qmul4_pair_7_sb1 << 8));
                        asm volatile("{\n"
                            ".reg .b8 b0, b1, b2, b3;\n"
                            ".reg .b32 ah0, ah1, ah2, ah3, sh0, sh1;\n"
                            ".reg .b16 e0, e1, e2, e3;\n"
                            "cvt.rn.f16x2.e4m3x2 sh0, %8;\n"
                            "cvt.rn.f16x2.e4m3x2 sh1, %9;\n"
                            "mov.b32 {b0, b1, b2, b3}, %10;\n"
                            "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                            "mul.rn.f16x2 ah0, ah0, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                            "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                            "mul.rn.f16x2 ah1, ah1, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                            "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                            "mul.rn.f16x2 ah2, ah2, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                            "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                            "mul.rn.f16x2 ah3, ah3, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                            "mov.b32 %0, {e0, e1};\n"
                            "mov.b32 %1, {e2, e3};\n"
                            "mov.b32 {b0, b1, b2, b3}, %11;\n"
                            "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                            "mul.rn.f16x2 ah0, ah0, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                            "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                            "mul.rn.f16x2 ah1, ah1, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                            "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                            "mul.rn.f16x2 ah2, ah2, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                            "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                            "mul.rn.f16x2 ah3, ah3, sh0;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                            "mov.b32 %2, {e0, e1};\n"
                            "mov.b32 %3, {e2, e3};\n"
                            "mov.b32 {b0, b1, b2, b3}, %12;\n"
                            "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                            "mul.rn.f16x2 ah0, ah0, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                            "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                            "mul.rn.f16x2 ah1, ah1, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                            "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                            "mul.rn.f16x2 ah2, ah2, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                            "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                            "mul.rn.f16x2 ah3, ah3, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                            "mov.b32 %4, {e0, e1};\n"
                            "mov.b32 %5, {e2, e3};\n"
                            "mov.b32 {b0, b1, b2, b3}, %13;\n"
                            "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                            "mul.rn.f16x2 ah0, ah0, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                            "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                            "mul.rn.f16x2 ah1, ah1, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                            "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                            "mul.rn.f16x2 ah2, ah2, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                            "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                            "mul.rn.f16x2 ah3, ah3, sh1;\n"
                            "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                            "mov.b32 %6, {e0, e1};\n"
                            "mov.b32 %7, {e2, e3};\n"
                            "}\n"
                            : "=&r"(ev[8]), "=&r"(ev[9]), "=&r"(ev[10]), "=&r"(ev[11]), "=&r"(ev[12]), "=&r"(ev[13]), "=&r"(ev[14]), "=&r"(ev[15])
                            : "h"(_qmul4_pair_7_s0), "h"(_qmul4_pair_7_s1), "r"(wv1[0]), "r"(wv1[1]), "r"(wv1[2]), "r"(wv1[3]));
                    }
                    if ((blk0_3 + j_2) * 128 + r >= seq_len_3) {
                        ev[0] = 0;
                        ev[1] = 0;
                        ev[2] = 0;
                        ev[3] = 0;
                        ev[4] = 0;
                        ev[5] = 0;
                        ev[6] = 0;
                        ev[7] = 0;
                        ev[8] = 0;
                        ev[9] = 0;
                        ev[10] = 0;
                        ev[11] = 0;
                        ev[12] = 0;
                        ev[13] = 0;
                        ev[14] = 0;
                        ev[15] = 0;
                    }
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((smem_v_addr + v_stage_1 * 16384 + (unsigned int)(r * 128 + 4 * hk * 16 ^ (r * 128 + 4 * hk * 16 >> 7 & 7) << 4))), "r"(ev[0]), "r"(ev[1]), "r"(ev[2]), "r"(ev[3]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((smem_v_addr + v_stage_1 * 16384 + (unsigned int)(r * 128 + (4 * hk + 1) * 16 ^ (r * 128 + (4 * hk + 1) * 16 >> 7 & 7) << 4))), "r"(ev[4]), "r"(ev[5]), "r"(ev[6]), "r"(ev[7]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((smem_v_addr + v_stage_1 * 16384 + (unsigned int)(r * 128 + (4 * hk + 2) * 16 ^ (r * 128 + (4 * hk + 2) * 16 >> 7 & 7) << 4))), "r"(ev[8]), "r"(ev[9]), "r"(ev[10]), "r"(ev[11]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((smem_v_addr + v_stage_1 * 16384 + (unsigned int)(r * 128 + (4 * hk + 3) * 16 ^ (r * 128 + (4 * hk + 3) * 16 >> 7 & 7) << 4))), "r"(ev[12]), "r"(ev[13]), "r"(ev[14]), "r"(ev[15]) : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    mbarrier_arrive(v_full_addr + (v_stage_1) * 8);
                    v_stage_1 += 1;
                    if (v_stage_1 == 3) { v_stage_1 = 0; _phase_v_empty ^= 1; }
                    mbarrier_arrive(raw_empty_addr + (raw_stage_1) * 8);
                    raw_stage_1 += 1;
                    if (raw_stage_1 == 4) { raw_stage_1 = 0; _phase_raw_full ^= 1; }
                }
                seq_len_3 = len_next_3;
            }
        }
    }

    // Cleanup
}

} // extern "C"
