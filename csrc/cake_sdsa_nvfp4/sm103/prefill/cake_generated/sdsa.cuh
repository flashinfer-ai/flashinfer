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
#if defined(__CUDACC_RTC__)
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

#define CAKE_INF CUDART_INF_F
#define TMEM_NCOLS 512
#define TMEM_S_OFFSET 0
#define TMEM_O_OFFSET 256
#define TMEM_P0_OFFSET 0
#define TMEM_P1_OFFSET 128
#define SMEM_Q_S_OFF 1024
#define SMEM_Q_S_STAGE_BYTES 32768
#define SMEM_Q_S_STRIDE 32768
#define SMEM_K_S_OFF 33792
#define SMEM_K_S_STAGE_BYTES 32768
#define SMEM_K_S_STRIDE 32768
#define SMEM_V_S_OFF 99328
#define SMEM_V_S_STAGE_BYTES 32768
#define SMEM_V_S_STRIDE 32768
#define SMEM_SLOTS_OFF 181248
#define SMEM_SLOTS_STAGE_BYTES 32768
#define SMEM_SLOTS_STRIDE 32768
#define SMEM_TMASK_OFF 214016
#define SMEM_TMASK_STAGE_BYTES 4096
#define SMEM_TMASK_STRIDE 4096
#define SMEM_MISC_OFF 218112
#define SMEM_MISC_STAGE_BYTES 256
#define SMEM_MISC_STRIDE 256
#define SMEM_LUT_OFF 164864
#define SMEM_LUT_STAGE_BYTES 2048
#define SMEM_LUT_STRIDE 2048
#define SMEM_TOTAL 218368
#define THREADS 672
#define LAUNCH_MIN_BLOCKS 1

__device__ __forceinline__ uint32_t cvt_bf16x2_e4m3x2(uint16_t src) {
    uint32_t dst;
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(dst) : "h"(src));
#else
    uint32_t _f16x2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2) : "h"(src));
    uint16_t _h0 = (uint16_t)(_f16x2 & 0xFFFFu);
    uint16_t _h1 = (uint16_t)((_f16x2 >> 16) & 0xFFFFu);
    float _f0;
    float _f1;
    asm("cvt.f32.f16 %0, %1;" : "=f"(_f0) : "h"(_h0));
    asm("cvt.f32.f16 %0, %1;" : "=f"(_f1) : "h"(_h1));
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(dst) : "f"(_f1), "f"(_f0));
#endif
    return dst;
}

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



__device__ __forceinline__ void mbarrier_arrive(int mbar_addr) {
    asm volatile(
        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];"
        :: "r"(mbar_addr) : "memory");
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


__device__ __forceinline__ float max_noftz(float a, float b) {
    float c;
    asm("max.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
    return c;
}




__device__ __forceinline__ float row_max_reduce(float2 acc) {
    return max_noftz(acc.x, acc.y);
}


// Stock arithmetic (softmax): S chunk loads, the exact tile max, and P = RN_E4M3(448 p).
__device__ __forceinline__ void tmem_ld_x32_f32(unsigned int addr, float* v) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32"
        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
        : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15]), "=f"(v[16]), "=f"(v[17]), "=f"(v[18]), "=f"(v[19]), "=f"(v[20]), "=f"(v[21]), "=f"(v[22]), "=f"(v[23]), "=f"(v[24]), "=f"(v[25]), "=f"(v[26]), "=f"(v[27]), "=f"(v[28]), "=f"(v[29]), "=f"(v[30]), "=f"(v[31])
        : "r"(addr));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}


// Max of the chunk's live scores (mask bit k: key k is live), folded into tr.
__device__ __forceinline__ float chunk_max(const float* sv, unsigned int m, float tr) {
    if (m == 0xFFFFFFFFu) {
        float2 acc = {-CAKE_INF, -CAKE_INF};
        #pragma unroll
        for (int k = 0; k < 32; k += 4) {
            acc.x = max_noftz(acc.x, max_noftz(sv[k], sv[k + 1]));
            acc.y = max_noftz(acc.y, max_noftz(sv[k + 2], sv[k + 3]));
        }
        tr = max_noftz(tr, row_max_reduce(acc));
    } else {
        #pragma unroll
        for (int k = 0; k < 32; k++) {
            if ((m >> (unsigned int)k & 1) != 0) {
                tr = max_noftz(tr, sv[k]);
            }
        }
    }
    return tr;
}


// p = exp2(s * scale_log2 - m) for the live keys (0 for the others), summed unrounded into
// ps[4]; the PV operand is RN_satfinite_E4M3(448 p), packed 4 keys per word.
__device__ __forceinline__ void chunk_exp(float* sv, unsigned int m, float scale_log2,
                                          float neg_max, float* ps, unsigned int* pw) {
    if (m == 0xFFFFFFFFu) {
        #pragma unroll
        for (int k = 0; k < 32; k++) {
            float p = approx_exp2(__fmaf_rn(sv[k], scale_log2, neg_max));
            ps[k & 3] = ps[k & 3] + p;
            sv[k] = p * 448.0f;
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 32; k++) {
            float p = 0.0f;
            if ((m >> (unsigned int)k & 1) != 0) {
                p = approx_exp2(__fmaf_rn(sv[k], scale_log2, neg_max));
            }
            ps[k & 3] = ps[k & 3] + p;
            sv[k] = p * 448.0f;
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint32_t packed;
        asm volatile("{\n\t"
            ".reg .b16 _lo;\n\t"
            ".reg .b16 _hi;\n\t"
            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
            "mov.b32 %0, {_lo, _hi};\n\t"
            "}"
            : "=r"(packed) : "f"(sv[4 * i]), "f"(sv[4 * i + 1]),
                             "f"(sv[4 * i + 2]), "f"(sv[4 * i + 3]));
        pw[i] = packed;
    }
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
    asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1f, 0xffffffff;"
        : "=r"(result) : "r"(val));
    return result;
}

extern "C" {

__global__ __launch_bounds__(672, LAUNCH_MIN_BLOCKS) void
kernel_kf_prefill_cake_sdsa(uint8_t* __restrict__ query, uint8_t* __restrict__ kv_cache, int* __restrict__ positions, int* __restrict__ block_table, __nv_bfloat16* __restrict__ out, int rows, int table_width, int groups_per_request, float scale_log2, float out_scale)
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
    #define union_full_addr (mbar_base + 8)
    #define k_full_addr (mbar_base + 16)
    #define v_full_addr (mbar_base + 32)
    #define k_empty_addr (mbar_base + 48)
    #define v_empty_addr (mbar_base + 64)
    #define s_full_addr (mbar_base + 80)
    #define p_full_addr (mbar_base + 96)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Kernel setup ops
    uint8_t* q_s = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int q_s_addr = smem + 1024;
    uint8_t* k_s = reinterpret_cast<uint8_t*>(smem_raw + 33792);
    const int k_s_addr = smem + 33792;
    uint8_t* v_s = reinterpret_cast<uint8_t*>(smem_raw + 99328);
    const int v_s_addr = smem + 99328;
    int* slots = reinterpret_cast<int*>(smem_raw + 181248);
    const int slots_addr = smem + 181248;
    unsigned int* tmask = reinterpret_cast<unsigned int*>(smem_raw + 214016);
    const int tmask_addr = smem + 214016;
    int* misc = reinterpret_cast<int*>(smem_raw + 218112);
    const int misc_addr = smem + 218112;
    unsigned int* lut = reinterpret_cast<unsigned int*>(smem_raw + 164864);
    const int lut_addr = smem + 164864;

    // Mbarrier init (8 pipeline groups, 0 ordered-sequence groups, 14 barriers)
    // Mbarriers at smem_raw[0..112)

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // q_full: 1 barriers, init_count=128
            mbarrier_init(smem + 0, 128);
            // union_full: 1 barriers, init_count=512
            mbarrier_init(smem + 8, 512);
            // k_full: 2 barriers, init_count=256
            mbarrier_init(smem + 16, 256);
            mbarrier_init(smem + 24, 256);
            // v_full: 2 barriers, init_count=256
            mbarrier_init(smem + 32, 256);
            mbarrier_init(smem + 40, 256);
            // k_empty: 2 barriers, init_count=1
            mbarrier_init(smem + 48, 1);
            mbarrier_init(smem + 56, 1);
            // v_empty: 2 barriers, init_count=1
            mbarrier_init(smem + 64, 1);
            mbarrier_init(smem + 72, 1);
            // s_full: 2 barriers, init_count=1
            mbarrier_init(smem + 80, 1);
            mbarrier_init(smem + 88, 1);
            // p_full: 2 barriers, init_count=128
            mbarrier_init(smem + 96, 128);
            mbarrier_init(smem + 104, 128);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();

    // TMEM alloc (512 columns, 512 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 112);
    if (warp == 0) {
        int _tmem_hold = smem + 112;
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(512) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const int taddr = tmem_addr_storage[0];

    // Kernel post-init ops
    const int tmem_s = taddr;
    const int tmem_o = taddr + 256;
    const int tmem_p0 = taddr;
    const int tmem_p1 = taddr + 128;
    int group = blockIdx.x;
    int req = group / groups_per_request;
    int g_in = group - req * groups_per_request;
    int row0 = req * rows + g_in * 4;
    int nvalid = rows - g_in * 4;
    if (nvalid > 4) {
        nvalid = 4;
    }

    // ---- Role: softmax ----
    if (warp <= 3) {
        { // softmax_main
            int w = warp;
            int lane_1 = lane;
            int t = tid;
            bool row_ok = w < nvalid;
            int my_row = row0 + ((w < nvalid) ? w : 0);
            uint8_t* qsrc = reinterpret_cast<uint8_t*>(query) + (((long long)my_row * 32 + (long long)lane_1) * 256);
            unsigned int qv_0[4];
            {
                uint4 _uv4_0 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(qsrc + 0) + 0);
                qv_0[0 + 0] = _uv4_0.x;
                qv_0[0 + 1] = _uv4_0.y;
                qv_0[0 + 2] = _uv4_0.z;
                qv_0[0 + 3] = _uv4_0.w;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(q_s_addr + (unsigned int)t * 128 + ((0 ^ (unsigned int)t & 7) << 4)), "r"(qv_0[0]), "r"(qv_0[1]), "r"(qv_0[2]), "r"(qv_0[3]) : "memory");
            unsigned int qv_1[4];
            {
                uint4 _uv4_1 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(qsrc + 16) + 0);
                qv_1[0 + 0] = _uv4_1.x;
                qv_1[0 + 1] = _uv4_1.y;
                qv_1[0 + 2] = _uv4_1.z;
                qv_1[0 + 3] = _uv4_1.w;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(q_s_addr + (unsigned int)t * 128 + ((1 ^ (unsigned int)t & 7) << 4)), "r"(qv_1[0]), "r"(qv_1[1]), "r"(qv_1[2]), "r"(qv_1[3]) : "memory");
            unsigned int qv_2[4];
            {
                uint4 _uv4_2 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(qsrc + 32) + 0);
                qv_2[0 + 0] = _uv4_2.x;
                qv_2[0 + 1] = _uv4_2.y;
                qv_2[0 + 2] = _uv4_2.z;
                qv_2[0 + 3] = _uv4_2.w;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(q_s_addr + (unsigned int)t * 128 + ((2 ^ (unsigned int)t & 7) << 4)), "r"(qv_2[0]), "r"(qv_2[1]), "r"(qv_2[2]), "r"(qv_2[3]) : "memory");
            unsigned int qv_3[4];
            {
                uint4 _uv4_3 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(qsrc + 48) + 0);
                qv_3[0 + 0] = _uv4_3.x;
                qv_3[0 + 1] = _uv4_3.y;
                qv_3[0 + 2] = _uv4_3.z;
                qv_3[0 + 3] = _uv4_3.w;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(q_s_addr + (unsigned int)t * 128 + ((3 ^ (unsigned int)t & 7) << 4)), "r"(qv_3[0]), "r"(qv_3[1]), "r"(qv_3[2]), "r"(qv_3[3]) : "memory");
            unsigned int qv_4[4];
            {
                uint4 _uv4_4 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(qsrc + 64) + 0);
                qv_4[0 + 0] = _uv4_4.x;
                qv_4[0 + 1] = _uv4_4.y;
                qv_4[0 + 2] = _uv4_4.z;
                qv_4[0 + 3] = _uv4_4.w;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(q_s_addr + (unsigned int)t * 128 + ((4 ^ (unsigned int)t & 7) << 4)), "r"(qv_4[0]), "r"(qv_4[1]), "r"(qv_4[2]), "r"(qv_4[3]) : "memory");
            unsigned int qv_5[4];
            {
                uint4 _uv4_5 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(qsrc + 80) + 0);
                qv_5[0 + 0] = _uv4_5.x;
                qv_5[0 + 1] = _uv4_5.y;
                qv_5[0 + 2] = _uv4_5.z;
                qv_5[0 + 3] = _uv4_5.w;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(q_s_addr + (unsigned int)t * 128 + ((5 ^ (unsigned int)t & 7) << 4)), "r"(qv_5[0]), "r"(qv_5[1]), "r"(qv_5[2]), "r"(qv_5[3]) : "memory");
            unsigned int qv_6[4];
            {
                uint4 _uv4_6 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(qsrc + 96) + 0);
                qv_6[0 + 0] = _uv4_6.x;
                qv_6[0 + 1] = _uv4_6.y;
                qv_6[0 + 2] = _uv4_6.z;
                qv_6[0 + 3] = _uv4_6.w;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(q_s_addr + (unsigned int)t * 128 + ((6 ^ (unsigned int)t & 7) << 4)), "r"(qv_6[0]), "r"(qv_6[1]), "r"(qv_6[2]), "r"(qv_6[3]) : "memory");
            unsigned int qv_7[4];
            {
                uint4 _uv4_7 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(qsrc + 112) + 0);
                qv_7[0 + 0] = _uv4_7.x;
                qv_7[0 + 1] = _uv4_7.y;
                qv_7[0 + 2] = _uv4_7.z;
                qv_7[0 + 3] = _uv4_7.w;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(q_s_addr + (unsigned int)t * 128 + ((7 ^ (unsigned int)t & 7) << 4)), "r"(qv_7[0]), "r"(qv_7[1]), "r"(qv_7[2]), "r"(qv_7[3]) : "memory");
            unsigned int qv_8[4];
            {
                uint4 _uv4_8 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(qsrc + 128) + 0);
                qv_8[0 + 0] = _uv4_8.x;
                qv_8[0 + 1] = _uv4_8.y;
                qv_8[0 + 2] = _uv4_8.z;
                qv_8[0 + 3] = _uv4_8.w;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(q_s_addr + 16384 + (unsigned int)t * 128 + ((0 ^ (unsigned int)t & 7) << 4)), "r"(qv_8[0]), "r"(qv_8[1]), "r"(qv_8[2]), "r"(qv_8[3]) : "memory");
            unsigned int qv_9[4];
            {
                uint4 _uv4_9 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(qsrc + 144) + 0);
                qv_9[0 + 0] = _uv4_9.x;
                qv_9[0 + 1] = _uv4_9.y;
                qv_9[0 + 2] = _uv4_9.z;
                qv_9[0 + 3] = _uv4_9.w;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(q_s_addr + 16384 + (unsigned int)t * 128 + ((1 ^ (unsigned int)t & 7) << 4)), "r"(qv_9[0]), "r"(qv_9[1]), "r"(qv_9[2]), "r"(qv_9[3]) : "memory");
            unsigned int qv_10[4];
            {
                uint4 _uv4_10 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(qsrc + 160) + 0);
                qv_10[0 + 0] = _uv4_10.x;
                qv_10[0 + 1] = _uv4_10.y;
                qv_10[0 + 2] = _uv4_10.z;
                qv_10[0 + 3] = _uv4_10.w;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(q_s_addr + 16384 + (unsigned int)t * 128 + ((2 ^ (unsigned int)t & 7) << 4)), "r"(qv_10[0]), "r"(qv_10[1]), "r"(qv_10[2]), "r"(qv_10[3]) : "memory");
            unsigned int qv_11[4];
            {
                uint4 _uv4_11 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(qsrc + 176) + 0);
                qv_11[0 + 0] = _uv4_11.x;
                qv_11[0 + 1] = _uv4_11.y;
                qv_11[0 + 2] = _uv4_11.z;
                qv_11[0 + 3] = _uv4_11.w;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(q_s_addr + 16384 + (unsigned int)t * 128 + ((3 ^ (unsigned int)t & 7) << 4)), "r"(qv_11[0]), "r"(qv_11[1]), "r"(qv_11[2]), "r"(qv_11[3]) : "memory");
            unsigned int qv_12[4];
            {
                uint4 _uv4_12 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(qsrc + 192) + 0);
                qv_12[0 + 0] = _uv4_12.x;
                qv_12[0 + 1] = _uv4_12.y;
                qv_12[0 + 2] = _uv4_12.z;
                qv_12[0 + 3] = _uv4_12.w;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(q_s_addr + 16384 + (unsigned int)t * 128 + ((4 ^ (unsigned int)t & 7) << 4)), "r"(qv_12[0]), "r"(qv_12[1]), "r"(qv_12[2]), "r"(qv_12[3]) : "memory");
            unsigned int qv_13[4];
            {
                uint4 _uv4_13 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(qsrc + 208) + 0);
                qv_13[0 + 0] = _uv4_13.x;
                qv_13[0 + 1] = _uv4_13.y;
                qv_13[0 + 2] = _uv4_13.z;
                qv_13[0 + 3] = _uv4_13.w;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(q_s_addr + 16384 + (unsigned int)t * 128 + ((5 ^ (unsigned int)t & 7) << 4)), "r"(qv_13[0]), "r"(qv_13[1]), "r"(qv_13[2]), "r"(qv_13[3]) : "memory");
            unsigned int qv_14[4];
            {
                uint4 _uv4_14 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(qsrc + 224) + 0);
                qv_14[0 + 0] = _uv4_14.x;
                qv_14[0 + 1] = _uv4_14.y;
                qv_14[0 + 2] = _uv4_14.z;
                qv_14[0 + 3] = _uv4_14.w;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(q_s_addr + 16384 + (unsigned int)t * 128 + ((6 ^ (unsigned int)t & 7) << 4)), "r"(qv_14[0]), "r"(qv_14[1]), "r"(qv_14[2]), "r"(qv_14[3]) : "memory");
            unsigned int qv_15[4];
            {
                uint4 _uv4_15 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(qsrc + 240) + 0);
                qv_15[0 + 0] = _uv4_15.x;
                qv_15[0 + 1] = _uv4_15.y;
                qv_15[0 + 2] = _uv4_15.z;
                qv_15[0 + 3] = _uv4_15.w;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(q_s_addr + 16384 + (unsigned int)t * 128 + ((7 ^ (unsigned int)t & 7) << 4)), "r"(qv_15[0]), "r"(qv_15[1]), "r"(qv_15[2]), "r"(qv_15[3]) : "memory");
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            mbarrier_arrive(q_full_addr);
            mbarrier_wait(union_full_addr, 0);
            int ntl = misc[0];
            unsigned int lane_off = (unsigned int)(w * 32 << 16);
            float row_max = -CUDART_INF_F;
            float row_sum = 0.0f;
            #pragma unroll 1
            for (int j = 0; j < ntl; j++) {
                int sb = j & 1;
                int _stage_s_full = (int)((unsigned int)j % 2);
                int _parity_s_full = (int)((unsigned int)j / 2 % 2);
                mbarrier_wait(s_full_addr + (_stage_s_full) * 8, _parity_s_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                unsigned int mw[4];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&mw[0])), "=r"(*reinterpret_cast<uint32_t*>(&mw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&mw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&mw[(0) + 3]))
                    : "r"(tmask_addr + (unsigned int)((j * 16 + w * 4) * 4)));
                bool act = (mw[0] | mw[1] | mw[2] | mw[3]) != 0;
                unsigned int scol = (unsigned int)tmem_s + (unsigned int)(sb * 128) + lane_off;
                unsigned int pw[32];
                unsigned int pcol = (unsigned int)tmem_s + (unsigned int)(sb * 128) + lane_off;
                float corr = 1.0f;
                float psum = 0.0f;
                if (act) {
                    // Stock softmax: the exact running max first (one pass over S), then
                    // p = exp2(s * scale_log2 - m_new) <= 1 and P = RN_E4M3(448 p) (second pass).
                    float sv[32];
                    float tr = -CUDART_INF_F;
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        if (mw[q] != 0) {
                            tmem_ld_x32_f32(scol + (unsigned int)(q * 32), sv);
                            tr = chunk_max(sv, mw[q], tr);
                        }
                    }
                    float m_new = max_noftz(row_max, tr * scale_log2);
                    if (row_max != -CUDART_INF_F && m_new > row_max) {
                        corr = approx_exp2(row_max - m_new);
                    }
                    row_max = m_new;
                    float ps[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int q = 0; q < 4; q++) {
                        if (mw[q] != 0) {
                            tmem_ld_x32_f32(scol + (unsigned int)(q * 32), sv);
                            chunk_exp(sv, mw[q], scale_log2, -m_new, ps, pw + q * 8);
                        } else {
                            #pragma unroll
                            for (int k = 0; k < 8; k++) {
                                pw[q * 8 + k] = 0;
                            }
                        }
                    }
                    psum = ps[0] + ps[1] + (ps[2] + ps[3]);
                } else {
                    #pragma unroll
                    for (int k_12 = 0; k_12 < 32; k_12++) {
                        pw[k_12] = 0;
                    }
                }
                asm volatile(
                    "tcgen05.st.sync.aligned.32x32b.x32.b32"
                    " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};"
                    :: "r"(pcol), "r"(pw[0]), "r"(pw[1]), "r"(pw[2]), "r"(pw[3]), "r"(pw[4]), "r"(pw[5]), "r"(pw[6]), "r"(pw[7]), "r"(pw[8]), "r"(pw[9]), "r"(pw[10]), "r"(pw[11]), "r"(pw[12]), "r"(pw[13]), "r"(pw[14]), "r"(pw[15]), "r"(pw[16]), "r"(pw[17]), "r"(pw[18]), "r"(pw[19]), "r"(pw[20]), "r"(pw[21]), "r"(pw[22]), "r"(pw[23]), "r"(pw[24]), "r"(pw[25]), "r"(pw[26]), "r"(pw[27]), "r"(pw[28]), "r"(pw[29]), "r"(pw[30]), "r"(pw[31]));
                // Exact rescale: whenever a row's max rose, O (after PV of tile j - 1) takes alpha.
                int moved = __any_sync(0xFFFFFFFF, corr != 1.0f);
                if (moved != 0 && j > 0) {
                    int _stage_v_empty = (int)((unsigned int)(j - 1) % 2);
                    int _parity_v_empty = (int)((unsigned int)(j - 1) / 2 % 2);
                    mbarrier_wait(v_empty_addr + (_stage_v_empty) * 8, _parity_v_empty);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    #pragma unroll 1
                    for (int cc = 0; cc < 8; cc++) {
                        float ov[32];
                        tmem_ld_x32_f32((unsigned int)tmem_o + (unsigned int)(cc * 32) + lane_off, ov);
                        #pragma unroll
                        for (int k = 0; k < 32; k++) {
                            ov[k] = ov[k] * corr;
                        }
                        tmem_st_x32_f32((unsigned int)tmem_o + (unsigned int)(cc * 32) + lane_off, ov);
                    }
                }
                row_sum = row_sum * corr + psum;
                asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(p_full_addr + ((int)((unsigned int)j % 2)) * 8);
                if (j == ntl - 1) {
                    int _stage_v_empty_1 = (int)((unsigned int)j % 2);
                    int _parity_v_empty_1 = (int)((unsigned int)j / 2 % 2);
                    mbarrier_wait(v_empty_addr + (_stage_v_empty_1) * 8, _parity_v_empty_1);
                }
            }
            asm volatile("tcgen05.fence::after_thread_sync;");
            float inv = 0.0f;
            if (row_sum > 0.0f) {
                inv = out_scale / row_sum;
            }
            __nv_bfloat16* odst = out + (((long long)my_row * 32 + (long long)lane_1) * 256);
            #pragma unroll 1
            for (int cc_1 = 0; cc_1 < 8; cc_1++) {
                float ov2[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(ov2[0]), "=f"(ov2[1]), "=f"(ov2[2]), "=f"(ov2[3]), "=f"(ov2[4]), "=f"(ov2[5]), "=f"(ov2[6]), "=f"(ov2[7]), "=f"(ov2[8]), "=f"(ov2[9]), "=f"(ov2[10]), "=f"(ov2[11]), "=f"(ov2[12]), "=f"(ov2[13]), "=f"(ov2[14]), "=f"(ov2[15]), "=f"(ov2[16]), "=f"(ov2[17]), "=f"(ov2[18]), "=f"(ov2[19]), "=f"(ov2[20]), "=f"(ov2[21]), "=f"(ov2[22]), "=f"(ov2[23]), "=f"(ov2[24]), "=f"(ov2[25]), "=f"(ov2[26]), "=f"(ov2[27]), "=f"(ov2[28]), "=f"(ov2[29]), "=f"(ov2[30]), "=f"(ov2[31])
                    : "r"((unsigned int)tmem_o + (unsigned int)(cc_1 * 32) + lane_off));
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                unsigned int ob[16];
                #pragma unroll
                for (int k_13 = 0; k_13 < 32; k_13++) {
                    ov2[k_13] = ov2[k_13] * inv;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 16; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ov2[_lp*2 + 0], ov2[_lp*2+1 + 0]));
                    ob[_lp] = *(uint32_t*)&_bf2;
                }
                if (row_ok) {
                    {
                        auto _gst_297 = reinterpret_cast<unsigned int*>(odst + (cc_1 * 32));
                        __builtin_assume(__isGlobal(_gst_297));
                        reinterpret_cast<int4*>(_gst_297)[0] = reinterpret_cast<int4*>(ob)[0];
                    }
                    {
                        auto _gst_298 = reinterpret_cast<unsigned int*>(odst + (cc_1 * 32 + 8));
                        __builtin_assume(__isGlobal(_gst_298));
                        reinterpret_cast<int4*>(_gst_298)[0] = reinterpret_cast<int4*>(ob + (4))[0];
                    }
                    {
                        auto _gst_299 = reinterpret_cast<unsigned int*>(odst + (cc_1 * 32 + 16));
                        __builtin_assume(__isGlobal(_gst_299));
                        reinterpret_cast<int4*>(_gst_299)[0] = reinterpret_cast<int4*>(ob + (8))[0];
                    }
                    {
                        auto _gst_300 = reinterpret_cast<unsigned int*>(odst + (cc_1 * 32 + 24));
                        __builtin_assume(__isGlobal(_gst_300));
                        reinterpret_cast<int4*>(_gst_300)[0] = reinterpret_cast<int4*>(ob + (12))[0];
                    }
                }
            }
        }
    }
    // ---- Role: mma ----
    if (warp == 4) {
        { // mma_main
            mbarrier_wait(q_full_addr, 0);
            mbarrier_wait(union_full_addr, 0);
            int nt = misc[0];
            int q_lo = make_warp_uniform(((q_s_addr) >> 4) & 0x3FFF);
            #pragma unroll 1
            for (int j0 = 0; j0 < 2; j0++) {
                if (j0 < nt) {
                    int _stage_k_full = (int)((unsigned int)j0 % 2);
                    int _parity_k_full = (int)((unsigned int)j0 / 2 % 2);
                    mbarrier_wait(k_full_addr + (_stage_k_full) * 8, _parity_k_full);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int k_lo0 = make_warp_uniform((((k_s_addr) >> 4) & 0x3FFF) + (j0) * 2048);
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
                    "mov.b32 id, 136314896;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 1018;\n\t"
                    "add.u32 blo, blo, 1018;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(q_lo), "r"(k_lo0), "r"((tmem_s + (j0 * 128))), "r"(0), "r"(_elected_0) : "memory");
                    tcgen05_commit_leader(s_full_addr + ((int)((unsigned int)j0 % 2)) * 8, _elected_0);
                    tcgen05_commit_leader(k_empty_addr + ((int)((unsigned int)j0 % 2)) * 8, _elected_0);
                }
            }
            #pragma unroll 1
            for (int j_1 = 0; j_1 < nt; j_1++) {
                int _stage_v_full = (int)((unsigned int)j_1 % 2);
                int _parity_v_full = (int)((unsigned int)j_1 / 2 % 2);
                mbarrier_wait(v_full_addr + (_stage_v_full) * 8, _parity_v_full);
                int _stage_p_full = (int)((unsigned int)j_1 % 2);
                int _parity_p_full = (int)((unsigned int)j_1 / 2 % 2);
                mbarrier_wait(p_full_addr + (_stage_p_full) * 8, _parity_p_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                int v_lo = make_warp_uniform(((((v_s_addr) >> 4) & 0x3FFF) | 0x4000000) + (j_1 % 2) * 2048);
                if (j_1 % 2 == 0) {
                    uint32_t _elected_1 = elect_sync();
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
                    "mov.b32 id, 138477584;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_o), "r"(v_lo), "r"(tmem_p0), "r"(((j_1 == 0) ? 0 : 1)), "r"(_elected_1) : "memory");
                    tcgen05_commit_leader(v_empty_addr + ((int)((unsigned int)j_1 % 2)) * 8, _elected_1);
                } else {
                    uint32_t _elected_2 = elect_sync();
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
                    "mov.b32 id, 138477584;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_o), "r"(v_lo), "r"(tmem_p1), "r"(((j_1 == 0) ? 0 : 1)), "r"(_elected_2) : "memory");
                    tcgen05_commit_leader(v_empty_addr + ((int)((unsigned int)j_1 % 2)) * 8, _elected_2);
                }
                if (j_1 + 2 < nt) {
                    int _stage_k_full_1 = (int)((unsigned int)j_1 % 2);
                    int _parity_k_full_1 = (int)((unsigned int)j_1 / 2 % 2) ^ 1;
                    mbarrier_wait(k_full_addr + (_stage_k_full_1) * 8, _parity_k_full_1);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int k_lo = make_warp_uniform((((k_s_addr) >> 4) & 0x3FFF) + (j_1 % 2) * 2048);
                    uint32_t _elected_3 = elect_sync();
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
                    "mov.b32 id, 136314896;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 1018;\n\t"
                    "add.u32 blo, blo, 1018;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(q_lo), "r"(k_lo), "r"((tmem_s + (j_1 % 2 * 128))), "r"(0), "r"(_elected_3) : "memory");
                    tcgen05_commit_leader(s_full_addr + ((int)((unsigned int)j_1 % 2)) * 8, _elected_3);
                    tcgen05_commit_leader(k_empty_addr + ((int)((unsigned int)j_1 % 2)) * 8, _elected_3);
                }
            }
        }
    }
    // ---- Role: conv ----
    if (warp >= 5 && warp <= 20) {
        { // conv_main
            int c = tid - 160;
            int* scr = reinterpret_cast<int*>(out) + ((long long)row0 * 4096);
            asm volatile("griddepcontrol.wait;" ::: "memory");
            int ntiles = scr[nvalid * 2304];
            int lim = ((ntiles > 0) ? ntiles * 128 - 1 : 0);
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                int ui = c + 512 * i;
                int sv_i = scr[((ui < lim) ? ui : lim)];
                if (ui < ntiles * 128) {
                    slots[ui] = sv_i;
                }
            }
            #pragma unroll
            for (int i_1 = 0; i_1 < 2; i_1++) {
                int wi = c + 512 * i_1;
                int tw = scr[nvalid * 2048 + ((wi < ntiles * 16) ? wi : 0)];
                if (wi < ntiles * 16) {
                    tmask[wi] = (unsigned int)tw;
                }
            }
            if (c == 0) {
                misc[0] = ntiles;
            }
            if (c < 256) {
                // Stock dequantization table for scale byte c: the E4M3 bytes of
                // (m x sf) x fl(1/6) for the E2M1 magnitudes m = 0, 0.5, 1, 1.5 (lo) and
                // 2, 3, 4, 6 (hi), one rounding each (bit-exact with the stock conversion:
                // 1.5, 3 and 6 give sf / 4, sf / 2 and sf exactly; the others scale fl(1/6)
                // by a power of 2). sf x 0 keeps the sign of a -0 scale and NaN.
                float sf = __uint_as_float(cvt_bf16x2_e4m3x2((uint16_t)(unsigned int)c) << 16);
                unsigned int lo;
                unsigned int hi;
                asm("{\n\t"
                    ".reg .b16 _a, _b, _c, _d;\n\t"
                    ".reg .f32 _z, _h1, _y1, _h3, _t2, _y3, _t4;\n\t"
                    "mul.rn.f32 _z, %2, 0f00000000;\n\t"
                    "mul.rn.f32 _h1, %2, 0f3DAAAAAB;\n\t"
                    "mul.rn.f32 _y1, %2, 0f3E2AAAAB;\n\t"
                    "mul.rn.f32 _h3, %2, 0f3E800000;\n\t"
                    "mul.rn.f32 _t2, %2, 0f3EAAAAAB;\n\t"
                    "mul.rn.f32 _y3, %2, 0f3F000000;\n\t"
                    "mul.rn.f32 _t4, %2, 0f3F2AAAAB;\n\t"
                    "cvt.rn.satfinite.e4m3x2.f32 _a, _h1, _z;\n\t"
                    "cvt.rn.satfinite.e4m3x2.f32 _b, _h3, _y1;\n\t"
                    "cvt.rn.satfinite.e4m3x2.f32 _c, _y3, _t2;\n\t"
                    "cvt.rn.satfinite.e4m3x2.f32 _d, %2, _t4;\n\t"
                    "mov.b32 %0, {_a, _b};\n\t"
                    "mov.b32 %1, {_c, _d};\n\t"
                    "}"
                    : "=r"(lo), "=r"(hi) : "f"(sf));
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(lut_addr + (unsigned int)(c * 8)), "r"(lo), "r"(hi) : "memory");
            }
            asm volatile("barrier.sync 1, 512;" ::: "memory");
            mbarrier_arrive(union_full_addr);
            int kv_sel = c >> 8;
            int lq = c & 7;
            int team = (c & 255) >> 3;
            unsigned int dat_a[16];
            unsigned int scl_a[8];
            unsigned int dat_b[16];
            unsigned int scl_b[8];
            unsigned int tok_a = 0;
            unsigned int tok_b = 0;
            if (ntiles > 0) {
                unsigned int tsel = 0;
                int slot_0 = slots[team];
                long long page_0 = (long long)(slot_0 >> 6);
                int tok_0 = slot_0 & 63;
                uint8_t* pbase_0 = kv_cache + (page_0 * 18432);
                asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %5, 0;\n\t@p ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n\t}" : "+r"(dat_a[0 + 0]), "+r"(dat_a[0 + 1]), "+r"(dat_a[0 + 2]), "+r"(dat_a[0 + 3]) : "l"(reinterpret_cast<unsigned int*>(pbase_0 + (kv_sel * 9216 + tok_0 * 128 + lq * 16)) + 0), "r"((int)(lq >= 0)) : "memory");
                if (kv_sel == 0) {
                    {
                        scl_a[0] = *reinterpret_cast<const unsigned int*>(reinterpret_cast<unsigned int*>(pbase_0 + (8192 + tok_0 * 16 + (lq >> 1) * 4)) + 0);
                    }
                } else {
                    {
                        const uint2* _ivptr_11 = reinterpret_cast<const uint2*>(reinterpret_cast<unsigned int*>(pbase_0 + (17408 + (tok_0 >> 2) * 64 + (lq >> 1) * 16 + (lq & 1) * 8)) + 0);
                        uint2 _ivld_11;
                        _ivld_11 = *_ivptr_11;
                        scl_a[0 + 0] = _ivld_11.x;
                        scl_a[0 + 1] = _ivld_11.y;
                    }
                }
                tsel = tsel | (unsigned int)(tok_0 & 3) << 0;
                int slot_1 = slots[team + 32];
                long long page_1 = (long long)(slot_1 >> 6);
                int tok_1 = slot_1 & 63;
                uint8_t* pbase_1 = kv_cache + (page_1 * 18432);
                asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %5, 0;\n\t@p ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n\t}" : "+r"(dat_a[4 + 0]), "+r"(dat_a[4 + 1]), "+r"(dat_a[4 + 2]), "+r"(dat_a[4 + 3]) : "l"(reinterpret_cast<unsigned int*>(pbase_1 + (kv_sel * 9216 + tok_1 * 128 + lq * 16)) + 0), "r"((int)(lq >= 0)) : "memory");
                if (kv_sel == 0) {
                    {
                        scl_a[2] = *reinterpret_cast<const unsigned int*>(reinterpret_cast<unsigned int*>(pbase_1 + (8192 + tok_1 * 16 + (lq >> 1) * 4)) + 0);
                    }
                } else {
                    {
                        const uint2* _ivptr_12 = reinterpret_cast<const uint2*>(reinterpret_cast<unsigned int*>(pbase_1 + (17408 + (tok_1 >> 2) * 64 + (lq >> 1) * 16 + (lq & 1) * 8)) + 0);
                        uint2 _ivld_12;
                        _ivld_12 = *_ivptr_12;
                        scl_a[2 + 0] = _ivld_12.x;
                        scl_a[2 + 1] = _ivld_12.y;
                    }
                }
                tsel = tsel | (unsigned int)(tok_1 & 3) << 8;
                int slot_2 = slots[team + 64];
                long long page_2 = (long long)(slot_2 >> 6);
                int tok_2 = slot_2 & 63;
                uint8_t* pbase_2 = kv_cache + (page_2 * 18432);
                asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %5, 0;\n\t@p ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n\t}" : "+r"(dat_a[8 + 0]), "+r"(dat_a[8 + 1]), "+r"(dat_a[8 + 2]), "+r"(dat_a[8 + 3]) : "l"(reinterpret_cast<unsigned int*>(pbase_2 + (kv_sel * 9216 + tok_2 * 128 + lq * 16)) + 0), "r"((int)(lq >= 0)) : "memory");
                if (kv_sel == 0) {
                    {
                        scl_a[4] = *reinterpret_cast<const unsigned int*>(reinterpret_cast<unsigned int*>(pbase_2 + (8192 + tok_2 * 16 + (lq >> 1) * 4)) + 0);
                    }
                } else {
                    {
                        const uint2* _ivptr_13 = reinterpret_cast<const uint2*>(reinterpret_cast<unsigned int*>(pbase_2 + (17408 + (tok_2 >> 2) * 64 + (lq >> 1) * 16 + (lq & 1) * 8)) + 0);
                        uint2 _ivld_13;
                        _ivld_13 = *_ivptr_13;
                        scl_a[4 + 0] = _ivld_13.x;
                        scl_a[4 + 1] = _ivld_13.y;
                    }
                }
                tsel = tsel | (unsigned int)(tok_2 & 3) << 16;
                int slot_3 = slots[team + 96];
                long long page_3 = (long long)(slot_3 >> 6);
                int tok_3 = slot_3 & 63;
                uint8_t* pbase_3 = kv_cache + (page_3 * 18432);
                asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %5, 0;\n\t@p ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n\t}" : "+r"(dat_a[12 + 0]), "+r"(dat_a[12 + 1]), "+r"(dat_a[12 + 2]), "+r"(dat_a[12 + 3]) : "l"(reinterpret_cast<unsigned int*>(pbase_3 + (kv_sel * 9216 + tok_3 * 128 + lq * 16)) + 0), "r"((int)(lq >= 0)) : "memory");
                if (kv_sel == 0) {
                    {
                        scl_a[6] = *reinterpret_cast<const unsigned int*>(reinterpret_cast<unsigned int*>(pbase_3 + (8192 + tok_3 * 16 + (lq >> 1) * 4)) + 0);
                    }
                } else {
                    {
                        const uint2* _ivptr_14 = reinterpret_cast<const uint2*>(reinterpret_cast<unsigned int*>(pbase_3 + (17408 + (tok_3 >> 2) * 64 + (lq >> 1) * 16 + (lq & 1) * 8)) + 0);
                        uint2 _ivld_14;
                        _ivld_14 = *_ivptr_14;
                        scl_a[6 + 0] = _ivld_14.x;
                        scl_a[6 + 1] = _ivld_14.y;
                    }
                }
                tsel = tsel | (unsigned int)(tok_3 & 3) << 24;
                tok_a = tsel;
            }
            #pragma unroll 1
            for (int jj = 0; jj < ntiles; jj += 2) {
                if (jj + 1 < ntiles) {
                    unsigned int tsel_1 = 0;
                    int slot_4 = slots[(jj + 1) * 128 + team];
                    long long page_4 = (long long)(slot_4 >> 6);
                    int tok_4 = slot_4 & 63;
                    uint8_t* pbase_4 = kv_cache + (page_4 * 18432);
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %5, 0;\n\t@p ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n\t}" : "+r"(dat_b[0 + 0]), "+r"(dat_b[0 + 1]), "+r"(dat_b[0 + 2]), "+r"(dat_b[0 + 3]) : "l"(reinterpret_cast<unsigned int*>(pbase_4 + (kv_sel * 9216 + tok_4 * 128 + lq * 16)) + 0), "r"((int)(lq >= 0)) : "memory");
                    if (kv_sel == 0) {
                        {
                            scl_b[0] = *reinterpret_cast<const unsigned int*>(reinterpret_cast<unsigned int*>(pbase_4 + (8192 + tok_4 * 16 + (lq >> 1) * 4)) + 0);
                        }
                    } else {
                        {
                            const uint2* _ivptr_15 = reinterpret_cast<const uint2*>(reinterpret_cast<unsigned int*>(pbase_4 + (17408 + (tok_4 >> 2) * 64 + (lq >> 1) * 16 + (lq & 1) * 8)) + 0);
                            uint2 _ivld_15;
                            _ivld_15 = *_ivptr_15;
                            scl_b[0 + 0] = _ivld_15.x;
                            scl_b[0 + 1] = _ivld_15.y;
                        }
                    }
                    tsel_1 = tsel_1 | (unsigned int)(tok_4 & 3) << 0;
                    int slot_5 = slots[(jj + 1) * 128 + team + 32];
                    long long page_5 = (long long)(slot_5 >> 6);
                    int tok_5 = slot_5 & 63;
                    uint8_t* pbase_5 = kv_cache + (page_5 * 18432);
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %5, 0;\n\t@p ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n\t}" : "+r"(dat_b[4 + 0]), "+r"(dat_b[4 + 1]), "+r"(dat_b[4 + 2]), "+r"(dat_b[4 + 3]) : "l"(reinterpret_cast<unsigned int*>(pbase_5 + (kv_sel * 9216 + tok_5 * 128 + lq * 16)) + 0), "r"((int)(lq >= 0)) : "memory");
                    if (kv_sel == 0) {
                        {
                            scl_b[2] = *reinterpret_cast<const unsigned int*>(reinterpret_cast<unsigned int*>(pbase_5 + (8192 + tok_5 * 16 + (lq >> 1) * 4)) + 0);
                        }
                    } else {
                        {
                            const uint2* _ivptr_16 = reinterpret_cast<const uint2*>(reinterpret_cast<unsigned int*>(pbase_5 + (17408 + (tok_5 >> 2) * 64 + (lq >> 1) * 16 + (lq & 1) * 8)) + 0);
                            uint2 _ivld_16;
                            _ivld_16 = *_ivptr_16;
                            scl_b[2 + 0] = _ivld_16.x;
                            scl_b[2 + 1] = _ivld_16.y;
                        }
                    }
                    tsel_1 = tsel_1 | (unsigned int)(tok_5 & 3) << 8;
                    int slot_6 = slots[(jj + 1) * 128 + team + 64];
                    long long page_6 = (long long)(slot_6 >> 6);
                    int tok_6 = slot_6 & 63;
                    uint8_t* pbase_6 = kv_cache + (page_6 * 18432);
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %5, 0;\n\t@p ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n\t}" : "+r"(dat_b[8 + 0]), "+r"(dat_b[8 + 1]), "+r"(dat_b[8 + 2]), "+r"(dat_b[8 + 3]) : "l"(reinterpret_cast<unsigned int*>(pbase_6 + (kv_sel * 9216 + tok_6 * 128 + lq * 16)) + 0), "r"((int)(lq >= 0)) : "memory");
                    if (kv_sel == 0) {
                        {
                            scl_b[4] = *reinterpret_cast<const unsigned int*>(reinterpret_cast<unsigned int*>(pbase_6 + (8192 + tok_6 * 16 + (lq >> 1) * 4)) + 0);
                        }
                    } else {
                        {
                            const uint2* _ivptr_17 = reinterpret_cast<const uint2*>(reinterpret_cast<unsigned int*>(pbase_6 + (17408 + (tok_6 >> 2) * 64 + (lq >> 1) * 16 + (lq & 1) * 8)) + 0);
                            uint2 _ivld_17;
                            _ivld_17 = *_ivptr_17;
                            scl_b[4 + 0] = _ivld_17.x;
                            scl_b[4 + 1] = _ivld_17.y;
                        }
                    }
                    tsel_1 = tsel_1 | (unsigned int)(tok_6 & 3) << 16;
                    int slot_7 = slots[(jj + 1) * 128 + team + 96];
                    long long page_7 = (long long)(slot_7 >> 6);
                    int tok_7 = slot_7 & 63;
                    uint8_t* pbase_7 = kv_cache + (page_7 * 18432);
                    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %5, 0;\n\t@p ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n\t}" : "+r"(dat_b[12 + 0]), "+r"(dat_b[12 + 1]), "+r"(dat_b[12 + 2]), "+r"(dat_b[12 + 3]) : "l"(reinterpret_cast<unsigned int*>(pbase_7 + (kv_sel * 9216 + tok_7 * 128 + lq * 16)) + 0), "r"((int)(lq >= 0)) : "memory");
                    if (kv_sel == 0) {
                        {
                            scl_b[6] = *reinterpret_cast<const unsigned int*>(reinterpret_cast<unsigned int*>(pbase_7 + (8192 + tok_7 * 16 + (lq >> 1) * 4)) + 0);
                        }
                    } else {
                        {
                            const uint2* _ivptr_18 = reinterpret_cast<const uint2*>(reinterpret_cast<unsigned int*>(pbase_7 + (17408 + (tok_7 >> 2) * 64 + (lq >> 1) * 16 + (lq & 1) * 8)) + 0);
                            uint2 _ivld_18;
                            _ivld_18 = *_ivptr_18;
                            scl_b[6 + 0] = _ivld_18.x;
                            scl_b[6 + 1] = _ivld_18.y;
                        }
                    }
                    tsel_1 = tsel_1 | (unsigned int)(tok_7 & 3) << 24;
                    tok_b = tsel_1;
                }
                if (jj >= 2) {
                    if (kv_sel == 0) {
                        int _stage_k_empty = (int)((unsigned int)jj % 2);
                        int _parity_k_empty = (int)((unsigned int)jj / 2 % 2) ^ 1;
                        mbarrier_wait(k_empty_addr + (_stage_k_empty) * 8, _parity_k_empty);
                    } else {
                        int _stage_v_empty_2 = (int)((unsigned int)jj % 2);
                        int _parity_v_empty_2 = (int)((unsigned int)jj / 2 % 2) ^ 1;
                        mbarrier_wait(v_empty_addr + (_stage_v_empty_2) * 8, _parity_v_empty_2);
                    }
                }
                unsigned int dst_base = ((kv_sel == 0) ? k_s_addr : v_s_addr) + (unsigned int)(jj % 2 * 32768 + (lq >> 2) * 16384);
                unsigned int sbyte_0 = 0;
                if (kv_sel == 0) {
                    sbyte_0 = scl_a[0] >> (unsigned int)((lq & 1) * 2 * 8) & 255;
                } else {
                    sbyte_0 = scl_a[0] >> (tok_a >> 0 & 3) * 8 & 255;
                }
                unsigned int lt_0[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&lt_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&lt_0[(0) + 1]))
                    : "r"(lut_addr + (sbyte_0 << 3)));
                unsigned int lo_0 = lt_0[0];
                unsigned int hi_0 = lt_0[1];
                unsigned int sm_0 = ((sbyte_0 & 127u) == 127u) ? 0u : 2155905152u;
                unsigned int msel = dat_a[0] & 2004318071;
                uint32_t mag0;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0) : "r"(lo_0), "r"(hi_0), "r"(msel));
                uint32_t mag1;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1) : "r"(lo_0), "r"(hi_0), "r"(msel >> 16));
                unsigned int w4 = dat_a[0] << 4;
                uint32_t sg0;
                asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0) : "r"(w4), "r"(dat_a[0]));
                uint32_t sg1;
                asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1) : "r"(w4), "r"(dat_a[0]));
                unsigned int e0 = mag0 ^ (sg0 & sm_0);
                unsigned int e1 = mag1 ^ (sg1 & sm_0);
                unsigned int msel_0 = dat_a[1] & 2004318071;
                uint32_t mag0_0;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_0) : "r"(lo_0), "r"(hi_0), "r"(msel_0));
                uint32_t mag1_0;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_0) : "r"(lo_0), "r"(hi_0), "r"(msel_0 >> 16));
                unsigned int w4_0 = dat_a[1] << 4;
                uint32_t sg0_0;
                asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_0) : "r"(w4_0), "r"(dat_a[1]));
                uint32_t sg1_0;
                asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_0) : "r"(w4_0), "r"(dat_a[1]));
                unsigned int e0_0 = mag0_0 ^ (sg0_0 & sm_0);
                unsigned int e1_0 = mag1_0 ^ (sg1_0 & sm_0);
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(dst_base + (unsigned int)team * 128 + (((unsigned int)(lq * 2 & 7) ^ (unsigned int)team & 7) << 4)), "r"(e0), "r"(e1), "r"(e0_0), "r"(e1_0) : "memory");
                unsigned int sbyte_1 = 0;
                if (kv_sel == 0) {
                    sbyte_1 = scl_a[0] >> (unsigned int)(((lq & 1) * 2 + 1) * 8) & 255;
                } else {
                    sbyte_1 = scl_a[1] >> (tok_a >> 0 & 3) * 8 & 255;
                }
                unsigned int lt_1[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&lt_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&lt_1[(0) + 1]))
                    : "r"(lut_addr + (sbyte_1 << 3)));
                unsigned int lo_1 = lt_1[0];
                unsigned int hi_1 = lt_1[1];
                unsigned int sm_1 = ((sbyte_1 & 127u) == 127u) ? 0u : 2155905152u;
                unsigned int msel_1 = dat_a[2] & 2004318071;
                uint32_t mag0_1;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_1) : "r"(lo_1), "r"(hi_1), "r"(msel_1));
                uint32_t mag1_1;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_1) : "r"(lo_1), "r"(hi_1), "r"(msel_1 >> 16));
                unsigned int w4_1 = dat_a[2] << 4;
                uint32_t sg0_1;
                asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_1) : "r"(w4_1), "r"(dat_a[2]));
                uint32_t sg1_1;
                asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_1) : "r"(w4_1), "r"(dat_a[2]));
                unsigned int e0_1 = mag0_1 ^ (sg0_1 & sm_1);
                unsigned int e1_1 = mag1_1 ^ (sg1_1 & sm_1);
                unsigned int msel_2 = dat_a[3] & 2004318071;
                uint32_t mag0_2;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_2) : "r"(lo_1), "r"(hi_1), "r"(msel_2));
                uint32_t mag1_2;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_2) : "r"(lo_1), "r"(hi_1), "r"(msel_2 >> 16));
                unsigned int w4_2 = dat_a[3] << 4;
                uint32_t sg0_2;
                asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_2) : "r"(w4_2), "r"(dat_a[3]));
                uint32_t sg1_2;
                asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_2) : "r"(w4_2), "r"(dat_a[3]));
                unsigned int e0_2 = mag0_2 ^ (sg0_2 & sm_1);
                unsigned int e1_2 = mag1_2 ^ (sg1_2 & sm_1);
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(dst_base + (unsigned int)team * 128 + (((unsigned int)(lq * 2 + 1 & 7) ^ (unsigned int)team & 7) << 4)), "r"(e0_1), "r"(e1_1), "r"(e0_2), "r"(e1_2) : "memory");
                unsigned int sbyte_2 = 0;
                if (kv_sel == 0) {
                    sbyte_2 = scl_a[2] >> (unsigned int)((lq & 1) * 2 * 8) & 255;
                } else {
                    sbyte_2 = scl_a[2] >> (tok_a >> 8 & 3) * 8 & 255;
                }
                unsigned int lt_2[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&lt_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&lt_2[(0) + 1]))
                    : "r"(lut_addr + (sbyte_2 << 3)));
                unsigned int lo_2 = lt_2[0];
                unsigned int hi_2 = lt_2[1];
                unsigned int sm_2 = ((sbyte_2 & 127u) == 127u) ? 0u : 2155905152u;
                unsigned int msel_3 = dat_a[4] & 2004318071;
                uint32_t mag0_3;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_3) : "r"(lo_2), "r"(hi_2), "r"(msel_3));
                uint32_t mag1_3;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_3) : "r"(lo_2), "r"(hi_2), "r"(msel_3 >> 16));
                unsigned int w4_3 = dat_a[4] << 4;
                uint32_t sg0_3;
                asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_3) : "r"(w4_3), "r"(dat_a[4]));
                uint32_t sg1_3;
                asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_3) : "r"(w4_3), "r"(dat_a[4]));
                unsigned int e0_3 = mag0_3 ^ (sg0_3 & sm_2);
                unsigned int e1_3 = mag1_3 ^ (sg1_3 & sm_2);
                unsigned int msel_4 = dat_a[5] & 2004318071;
                uint32_t mag0_4;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_4) : "r"(lo_2), "r"(hi_2), "r"(msel_4));
                uint32_t mag1_4;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_4) : "r"(lo_2), "r"(hi_2), "r"(msel_4 >> 16));
                unsigned int w4_4 = dat_a[5] << 4;
                uint32_t sg0_4;
                asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_4) : "r"(w4_4), "r"(dat_a[5]));
                uint32_t sg1_4;
                asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_4) : "r"(w4_4), "r"(dat_a[5]));
                unsigned int e0_4 = mag0_4 ^ (sg0_4 & sm_2);
                unsigned int e1_4 = mag1_4 ^ (sg1_4 & sm_2);
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(dst_base + (unsigned int)(team + 32) * 128 + (((unsigned int)(lq * 2 & 7) ^ (unsigned int)(team + 32) & 7) << 4)), "r"(e0_3), "r"(e1_3), "r"(e0_4), "r"(e1_4) : "memory");
                unsigned int sbyte_3 = 0;
                if (kv_sel == 0) {
                    sbyte_3 = scl_a[2] >> (unsigned int)(((lq & 1) * 2 + 1) * 8) & 255;
                } else {
                    sbyte_3 = scl_a[3] >> (tok_a >> 8 & 3) * 8 & 255;
                }
                unsigned int lt_3[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&lt_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&lt_3[(0) + 1]))
                    : "r"(lut_addr + (sbyte_3 << 3)));
                unsigned int lo_3 = lt_3[0];
                unsigned int hi_3 = lt_3[1];
                unsigned int sm_3 = ((sbyte_3 & 127u) == 127u) ? 0u : 2155905152u;
                unsigned int msel_5 = dat_a[6] & 2004318071;
                uint32_t mag0_5;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_5) : "r"(lo_3), "r"(hi_3), "r"(msel_5));
                uint32_t mag1_5;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_5) : "r"(lo_3), "r"(hi_3), "r"(msel_5 >> 16));
                unsigned int w4_5 = dat_a[6] << 4;
                uint32_t sg0_5;
                asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_5) : "r"(w4_5), "r"(dat_a[6]));
                uint32_t sg1_5;
                asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_5) : "r"(w4_5), "r"(dat_a[6]));
                unsigned int e0_5 = mag0_5 ^ (sg0_5 & sm_3);
                unsigned int e1_5 = mag1_5 ^ (sg1_5 & sm_3);
                unsigned int msel_6 = dat_a[7] & 2004318071;
                uint32_t mag0_6;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_6) : "r"(lo_3), "r"(hi_3), "r"(msel_6));
                uint32_t mag1_6;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_6) : "r"(lo_3), "r"(hi_3), "r"(msel_6 >> 16));
                unsigned int w4_6 = dat_a[7] << 4;
                uint32_t sg0_6;
                asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_6) : "r"(w4_6), "r"(dat_a[7]));
                uint32_t sg1_6;
                asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_6) : "r"(w4_6), "r"(dat_a[7]));
                unsigned int e0_6 = mag0_6 ^ (sg0_6 & sm_3);
                unsigned int e1_6 = mag1_6 ^ (sg1_6 & sm_3);
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(dst_base + (unsigned int)(team + 32) * 128 + (((unsigned int)(lq * 2 + 1 & 7) ^ (unsigned int)(team + 32) & 7) << 4)), "r"(e0_5), "r"(e1_5), "r"(e0_6), "r"(e1_6) : "memory");
                unsigned int sbyte_4 = 0;
                if (kv_sel == 0) {
                    sbyte_4 = scl_a[4] >> (unsigned int)((lq & 1) * 2 * 8) & 255;
                } else {
                    sbyte_4 = scl_a[4] >> (tok_a >> 16 & 3) * 8 & 255;
                }
                unsigned int lt_4[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&lt_4[0])), "=r"(*reinterpret_cast<uint32_t*>(&lt_4[(0) + 1]))
                    : "r"(lut_addr + (sbyte_4 << 3)));
                unsigned int lo_4 = lt_4[0];
                unsigned int hi_4 = lt_4[1];
                unsigned int sm_4 = ((sbyte_4 & 127u) == 127u) ? 0u : 2155905152u;
                unsigned int msel_7 = dat_a[8] & 2004318071;
                uint32_t mag0_7;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_7) : "r"(lo_4), "r"(hi_4), "r"(msel_7));
                uint32_t mag1_7;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_7) : "r"(lo_4), "r"(hi_4), "r"(msel_7 >> 16));
                unsigned int w4_7 = dat_a[8] << 4;
                uint32_t sg0_7;
                asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_7) : "r"(w4_7), "r"(dat_a[8]));
                uint32_t sg1_7;
                asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_7) : "r"(w4_7), "r"(dat_a[8]));
                unsigned int e0_7 = mag0_7 ^ (sg0_7 & sm_4);
                unsigned int e1_7 = mag1_7 ^ (sg1_7 & sm_4);
                unsigned int msel_8 = dat_a[9] & 2004318071;
                uint32_t mag0_8;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_8) : "r"(lo_4), "r"(hi_4), "r"(msel_8));
                uint32_t mag1_8;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_8) : "r"(lo_4), "r"(hi_4), "r"(msel_8 >> 16));
                unsigned int w4_8 = dat_a[9] << 4;
                uint32_t sg0_8;
                asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_8) : "r"(w4_8), "r"(dat_a[9]));
                uint32_t sg1_8;
                asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_8) : "r"(w4_8), "r"(dat_a[9]));
                unsigned int e0_8 = mag0_8 ^ (sg0_8 & sm_4);
                unsigned int e1_8 = mag1_8 ^ (sg1_8 & sm_4);
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(dst_base + (unsigned int)(team + 64) * 128 + (((unsigned int)(lq * 2 & 7) ^ (unsigned int)(team + 64) & 7) << 4)), "r"(e0_7), "r"(e1_7), "r"(e0_8), "r"(e1_8) : "memory");
                unsigned int sbyte_5 = 0;
                if (kv_sel == 0) {
                    sbyte_5 = scl_a[4] >> (unsigned int)(((lq & 1) * 2 + 1) * 8) & 255;
                } else {
                    sbyte_5 = scl_a[5] >> (tok_a >> 16 & 3) * 8 & 255;
                }
                unsigned int lt_5[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&lt_5[0])), "=r"(*reinterpret_cast<uint32_t*>(&lt_5[(0) + 1]))
                    : "r"(lut_addr + (sbyte_5 << 3)));
                unsigned int lo_5 = lt_5[0];
                unsigned int hi_5 = lt_5[1];
                unsigned int sm_5 = ((sbyte_5 & 127u) == 127u) ? 0u : 2155905152u;
                unsigned int msel_9 = dat_a[10] & 2004318071;
                uint32_t mag0_9;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_9) : "r"(lo_5), "r"(hi_5), "r"(msel_9));
                uint32_t mag1_9;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_9) : "r"(lo_5), "r"(hi_5), "r"(msel_9 >> 16));
                unsigned int w4_9 = dat_a[10] << 4;
                uint32_t sg0_9;
                asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_9) : "r"(w4_9), "r"(dat_a[10]));
                uint32_t sg1_9;
                asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_9) : "r"(w4_9), "r"(dat_a[10]));
                unsigned int e0_9 = mag0_9 ^ (sg0_9 & sm_5);
                unsigned int e1_9 = mag1_9 ^ (sg1_9 & sm_5);
                unsigned int msel_10 = dat_a[11] & 2004318071;
                uint32_t mag0_10;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_10) : "r"(lo_5), "r"(hi_5), "r"(msel_10));
                uint32_t mag1_10;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_10) : "r"(lo_5), "r"(hi_5), "r"(msel_10 >> 16));
                unsigned int w4_10 = dat_a[11] << 4;
                uint32_t sg0_10;
                asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_10) : "r"(w4_10), "r"(dat_a[11]));
                uint32_t sg1_10;
                asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_10) : "r"(w4_10), "r"(dat_a[11]));
                unsigned int e0_10 = mag0_10 ^ (sg0_10 & sm_5);
                unsigned int e1_10 = mag1_10 ^ (sg1_10 & sm_5);
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(dst_base + (unsigned int)(team + 64) * 128 + (((unsigned int)(lq * 2 + 1 & 7) ^ (unsigned int)(team + 64) & 7) << 4)), "r"(e0_9), "r"(e1_9), "r"(e0_10), "r"(e1_10) : "memory");
                unsigned int sbyte_6 = 0;
                if (kv_sel == 0) {
                    sbyte_6 = scl_a[6] >> (unsigned int)((lq & 1) * 2 * 8) & 255;
                } else {
                    sbyte_6 = scl_a[6] >> (tok_a >> 24 & 3) * 8 & 255;
                }
                unsigned int lt_6[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&lt_6[0])), "=r"(*reinterpret_cast<uint32_t*>(&lt_6[(0) + 1]))
                    : "r"(lut_addr + (sbyte_6 << 3)));
                unsigned int lo_6 = lt_6[0];
                unsigned int hi_6 = lt_6[1];
                unsigned int sm_6 = ((sbyte_6 & 127u) == 127u) ? 0u : 2155905152u;
                unsigned int msel_11 = dat_a[12] & 2004318071;
                uint32_t mag0_11;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_11) : "r"(lo_6), "r"(hi_6), "r"(msel_11));
                uint32_t mag1_11;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_11) : "r"(lo_6), "r"(hi_6), "r"(msel_11 >> 16));
                unsigned int w4_11 = dat_a[12] << 4;
                uint32_t sg0_11;
                asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_11) : "r"(w4_11), "r"(dat_a[12]));
                uint32_t sg1_11;
                asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_11) : "r"(w4_11), "r"(dat_a[12]));
                unsigned int e0_11 = mag0_11 ^ (sg0_11 & sm_6);
                unsigned int e1_11 = mag1_11 ^ (sg1_11 & sm_6);
                unsigned int msel_12 = dat_a[13] & 2004318071;
                uint32_t mag0_12;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_12) : "r"(lo_6), "r"(hi_6), "r"(msel_12));
                uint32_t mag1_12;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_12) : "r"(lo_6), "r"(hi_6), "r"(msel_12 >> 16));
                unsigned int w4_12 = dat_a[13] << 4;
                uint32_t sg0_12;
                asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_12) : "r"(w4_12), "r"(dat_a[13]));
                uint32_t sg1_12;
                asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_12) : "r"(w4_12), "r"(dat_a[13]));
                unsigned int e0_12 = mag0_12 ^ (sg0_12 & sm_6);
                unsigned int e1_12 = mag1_12 ^ (sg1_12 & sm_6);
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(dst_base + (unsigned int)(team + 96) * 128 + (((unsigned int)(lq * 2 & 7) ^ (unsigned int)(team + 96) & 7) << 4)), "r"(e0_11), "r"(e1_11), "r"(e0_12), "r"(e1_12) : "memory");
                unsigned int sbyte_7 = 0;
                if (kv_sel == 0) {
                    sbyte_7 = scl_a[6] >> (unsigned int)(((lq & 1) * 2 + 1) * 8) & 255;
                } else {
                    sbyte_7 = scl_a[7] >> (tok_a >> 24 & 3) * 8 & 255;
                }
                unsigned int lt_7[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&lt_7[0])), "=r"(*reinterpret_cast<uint32_t*>(&lt_7[(0) + 1]))
                    : "r"(lut_addr + (sbyte_7 << 3)));
                unsigned int lo_7 = lt_7[0];
                unsigned int hi_7 = lt_7[1];
                unsigned int sm_7 = ((sbyte_7 & 127u) == 127u) ? 0u : 2155905152u;
                unsigned int msel_13 = dat_a[14] & 2004318071;
                uint32_t mag0_13;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_13) : "r"(lo_7), "r"(hi_7), "r"(msel_13));
                uint32_t mag1_13;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_13) : "r"(lo_7), "r"(hi_7), "r"(msel_13 >> 16));
                unsigned int w4_13 = dat_a[14] << 4;
                uint32_t sg0_13;
                asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_13) : "r"(w4_13), "r"(dat_a[14]));
                uint32_t sg1_13;
                asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_13) : "r"(w4_13), "r"(dat_a[14]));
                unsigned int e0_13 = mag0_13 ^ (sg0_13 & sm_7);
                unsigned int e1_13 = mag1_13 ^ (sg1_13 & sm_7);
                unsigned int msel_14 = dat_a[15] & 2004318071;
                uint32_t mag0_14;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_14) : "r"(lo_7), "r"(hi_7), "r"(msel_14));
                uint32_t mag1_14;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_14) : "r"(lo_7), "r"(hi_7), "r"(msel_14 >> 16));
                unsigned int w4_14 = dat_a[15] << 4;
                uint32_t sg0_14;
                asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_14) : "r"(w4_14), "r"(dat_a[15]));
                uint32_t sg1_14;
                asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_14) : "r"(w4_14), "r"(dat_a[15]));
                unsigned int e0_14 = mag0_14 ^ (sg0_14 & sm_7);
                unsigned int e1_14 = mag1_14 ^ (sg1_14 & sm_7);
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(dst_base + (unsigned int)(team + 96) * 128 + (((unsigned int)(lq * 2 + 1 & 7) ^ (unsigned int)(team + 96) & 7) << 4)), "r"(e0_13), "r"(e1_13), "r"(e0_14), "r"(e1_14) : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                if (kv_sel == 0) {
                    mbarrier_arrive(k_full_addr + ((int)((unsigned int)jj % 2)) * 8);
                } else {
                    mbarrier_arrive(v_full_addr + ((int)((unsigned int)jj % 2)) * 8);
                }
                if (jj + 1 < ntiles) {
                    if (jj + 2 < ntiles) {
                        unsigned int tsel_2 = 0;
                        int slot_8 = slots[(jj + 2) * 128 + team];
                        long long page_8 = (long long)(slot_8 >> 6);
                        int tok_8 = slot_8 & 63;
                        uint8_t* pbase_8 = kv_cache + (page_8 * 18432);
                        asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %5, 0;\n\t@p ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n\t}" : "+r"(dat_a[0 + 0]), "+r"(dat_a[0 + 1]), "+r"(dat_a[0 + 2]), "+r"(dat_a[0 + 3]) : "l"(reinterpret_cast<unsigned int*>(pbase_8 + (kv_sel * 9216 + tok_8 * 128 + lq * 16)) + 0), "r"((int)(lq >= 0)) : "memory");
                        if (kv_sel == 0) {
                            {
                                scl_a[0] = *reinterpret_cast<const unsigned int*>(reinterpret_cast<unsigned int*>(pbase_8 + (8192 + tok_8 * 16 + (lq >> 1) * 4)) + 0);
                            }
                        } else {
                            {
                                const uint2* _ivptr_19 = reinterpret_cast<const uint2*>(reinterpret_cast<unsigned int*>(pbase_8 + (17408 + (tok_8 >> 2) * 64 + (lq >> 1) * 16 + (lq & 1) * 8)) + 0);
                                uint2 _ivld_19;
                                _ivld_19 = *_ivptr_19;
                                scl_a[0 + 0] = _ivld_19.x;
                                scl_a[0 + 1] = _ivld_19.y;
                            }
                        }
                        tsel_2 = tsel_2 | (unsigned int)(tok_8 & 3) << 0;
                        int slot_9 = slots[(jj + 2) * 128 + team + 32];
                        long long page_9 = (long long)(slot_9 >> 6);
                        int tok_9 = slot_9 & 63;
                        uint8_t* pbase_9 = kv_cache + (page_9 * 18432);
                        asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %5, 0;\n\t@p ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n\t}" : "+r"(dat_a[4 + 0]), "+r"(dat_a[4 + 1]), "+r"(dat_a[4 + 2]), "+r"(dat_a[4 + 3]) : "l"(reinterpret_cast<unsigned int*>(pbase_9 + (kv_sel * 9216 + tok_9 * 128 + lq * 16)) + 0), "r"((int)(lq >= 0)) : "memory");
                        if (kv_sel == 0) {
                            {
                                scl_a[2] = *reinterpret_cast<const unsigned int*>(reinterpret_cast<unsigned int*>(pbase_9 + (8192 + tok_9 * 16 + (lq >> 1) * 4)) + 0);
                            }
                        } else {
                            {
                                const uint2* _ivptr_20 = reinterpret_cast<const uint2*>(reinterpret_cast<unsigned int*>(pbase_9 + (17408 + (tok_9 >> 2) * 64 + (lq >> 1) * 16 + (lq & 1) * 8)) + 0);
                                uint2 _ivld_20;
                                _ivld_20 = *_ivptr_20;
                                scl_a[2 + 0] = _ivld_20.x;
                                scl_a[2 + 1] = _ivld_20.y;
                            }
                        }
                        tsel_2 = tsel_2 | (unsigned int)(tok_9 & 3) << 8;
                        int slot_10 = slots[(jj + 2) * 128 + team + 64];
                        long long page_10 = (long long)(slot_10 >> 6);
                        int tok_10 = slot_10 & 63;
                        uint8_t* pbase_10 = kv_cache + (page_10 * 18432);
                        asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %5, 0;\n\t@p ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n\t}" : "+r"(dat_a[8 + 0]), "+r"(dat_a[8 + 1]), "+r"(dat_a[8 + 2]), "+r"(dat_a[8 + 3]) : "l"(reinterpret_cast<unsigned int*>(pbase_10 + (kv_sel * 9216 + tok_10 * 128 + lq * 16)) + 0), "r"((int)(lq >= 0)) : "memory");
                        if (kv_sel == 0) {
                            {
                                scl_a[4] = *reinterpret_cast<const unsigned int*>(reinterpret_cast<unsigned int*>(pbase_10 + (8192 + tok_10 * 16 + (lq >> 1) * 4)) + 0);
                            }
                        } else {
                            {
                                const uint2* _ivptr_21 = reinterpret_cast<const uint2*>(reinterpret_cast<unsigned int*>(pbase_10 + (17408 + (tok_10 >> 2) * 64 + (lq >> 1) * 16 + (lq & 1) * 8)) + 0);
                                uint2 _ivld_21;
                                _ivld_21 = *_ivptr_21;
                                scl_a[4 + 0] = _ivld_21.x;
                                scl_a[4 + 1] = _ivld_21.y;
                            }
                        }
                        tsel_2 = tsel_2 | (unsigned int)(tok_10 & 3) << 16;
                        int slot_11 = slots[(jj + 2) * 128 + team + 96];
                        long long page_11 = (long long)(slot_11 >> 6);
                        int tok_11 = slot_11 & 63;
                        uint8_t* pbase_11 = kv_cache + (page_11 * 18432);
                        asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %5, 0;\n\t@p ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n\t}" : "+r"(dat_a[12 + 0]), "+r"(dat_a[12 + 1]), "+r"(dat_a[12 + 2]), "+r"(dat_a[12 + 3]) : "l"(reinterpret_cast<unsigned int*>(pbase_11 + (kv_sel * 9216 + tok_11 * 128 + lq * 16)) + 0), "r"((int)(lq >= 0)) : "memory");
                        if (kv_sel == 0) {
                            {
                                scl_a[6] = *reinterpret_cast<const unsigned int*>(reinterpret_cast<unsigned int*>(pbase_11 + (8192 + tok_11 * 16 + (lq >> 1) * 4)) + 0);
                            }
                        } else {
                            {
                                const uint2* _ivptr_22 = reinterpret_cast<const uint2*>(reinterpret_cast<unsigned int*>(pbase_11 + (17408 + (tok_11 >> 2) * 64 + (lq >> 1) * 16 + (lq & 1) * 8)) + 0);
                                uint2 _ivld_22;
                                _ivld_22 = *_ivptr_22;
                                scl_a[6 + 0] = _ivld_22.x;
                                scl_a[6 + 1] = _ivld_22.y;
                            }
                        }
                        tsel_2 = tsel_2 | (unsigned int)(tok_11 & 3) << 24;
                        tok_a = tsel_2;
                    }
                    if (jj + 1 >= 2) {
                        if (kv_sel == 0) {
                            int _stage_k_empty_1 = (int)((unsigned int)(jj + 1) % 2);
                            int _parity_k_empty_1 = (int)((unsigned int)(jj + 1) / 2 % 2) ^ 1;
                            mbarrier_wait(k_empty_addr + (_stage_k_empty_1) * 8, _parity_k_empty_1);
                        } else {
                            int _stage_v_empty_3 = (int)((unsigned int)(jj + 1) % 2);
                            int _parity_v_empty_3 = (int)((unsigned int)(jj + 1) / 2 % 2) ^ 1;
                            mbarrier_wait(v_empty_addr + (_stage_v_empty_3) * 8, _parity_v_empty_3);
                        }
                    }
                    unsigned int dst_base_0 = ((kv_sel == 0) ? k_s_addr : v_s_addr) + (unsigned int)((jj + 1) % 2 * 32768 + (lq >> 2) * 16384);
                    unsigned int sbyte_8 = 0;
                    if (kv_sel == 0) {
                        sbyte_8 = scl_b[0] >> (unsigned int)((lq & 1) * 2 * 8) & 255;
                    } else {
                        sbyte_8 = scl_b[0] >> (tok_b >> 0 & 3) * 8 & 255;
                    }
                    unsigned int lt_8[2];
                    asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&lt_8[0])), "=r"(*reinterpret_cast<uint32_t*>(&lt_8[(0) + 1]))
                        : "r"(lut_addr + (sbyte_8 << 3)));
                    unsigned int lo_8 = lt_8[0];
                    unsigned int hi_8 = lt_8[1];
                    unsigned int sm_8 = ((sbyte_8 & 127u) == 127u) ? 0u : 2155905152u;
                    unsigned int msel_15 = dat_b[0] & 2004318071;
                    uint32_t mag0_15;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_15) : "r"(lo_8), "r"(hi_8), "r"(msel_15));
                    uint32_t mag1_15;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_15) : "r"(lo_8), "r"(hi_8), "r"(msel_15 >> 16));
                    unsigned int w4_15 = dat_b[0] << 4;
                    uint32_t sg0_15;
                    asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_15) : "r"(w4_15), "r"(dat_b[0]));
                    uint32_t sg1_15;
                    asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_15) : "r"(w4_15), "r"(dat_b[0]));
                    unsigned int e0_15 = mag0_15 ^ (sg0_15 & sm_8);
                    unsigned int e1_15 = mag1_15 ^ (sg1_15 & sm_8);
                    unsigned int msel_16 = dat_b[1] & 2004318071;
                    uint32_t mag0_16;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_16) : "r"(lo_8), "r"(hi_8), "r"(msel_16));
                    uint32_t mag1_16;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_16) : "r"(lo_8), "r"(hi_8), "r"(msel_16 >> 16));
                    unsigned int w4_16 = dat_b[1] << 4;
                    uint32_t sg0_16;
                    asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_16) : "r"(w4_16), "r"(dat_b[1]));
                    uint32_t sg1_16;
                    asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_16) : "r"(w4_16), "r"(dat_b[1]));
                    unsigned int e0_16 = mag0_16 ^ (sg0_16 & sm_8);
                    unsigned int e1_16 = mag1_16 ^ (sg1_16 & sm_8);
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(dst_base_0 + (unsigned int)team * 128 + (((unsigned int)(lq * 2 & 7) ^ (unsigned int)team & 7) << 4)), "r"(e0_15), "r"(e1_15), "r"(e0_16), "r"(e1_16) : "memory");
                    unsigned int sbyte_9 = 0;
                    if (kv_sel == 0) {
                        sbyte_9 = scl_b[0] >> (unsigned int)(((lq & 1) * 2 + 1) * 8) & 255;
                    } else {
                        sbyte_9 = scl_b[1] >> (tok_b >> 0 & 3) * 8 & 255;
                    }
                    unsigned int lt_9[2];
                    asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&lt_9[0])), "=r"(*reinterpret_cast<uint32_t*>(&lt_9[(0) + 1]))
                        : "r"(lut_addr + (sbyte_9 << 3)));
                    unsigned int lo_9 = lt_9[0];
                    unsigned int hi_9 = lt_9[1];
                    unsigned int sm_9 = ((sbyte_9 & 127u) == 127u) ? 0u : 2155905152u;
                    unsigned int msel_17 = dat_b[2] & 2004318071;
                    uint32_t mag0_17;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_17) : "r"(lo_9), "r"(hi_9), "r"(msel_17));
                    uint32_t mag1_17;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_17) : "r"(lo_9), "r"(hi_9), "r"(msel_17 >> 16));
                    unsigned int w4_17 = dat_b[2] << 4;
                    uint32_t sg0_17;
                    asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_17) : "r"(w4_17), "r"(dat_b[2]));
                    uint32_t sg1_17;
                    asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_17) : "r"(w4_17), "r"(dat_b[2]));
                    unsigned int e0_17 = mag0_17 ^ (sg0_17 & sm_9);
                    unsigned int e1_17 = mag1_17 ^ (sg1_17 & sm_9);
                    unsigned int msel_18 = dat_b[3] & 2004318071;
                    uint32_t mag0_18;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_18) : "r"(lo_9), "r"(hi_9), "r"(msel_18));
                    uint32_t mag1_18;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_18) : "r"(lo_9), "r"(hi_9), "r"(msel_18 >> 16));
                    unsigned int w4_18 = dat_b[3] << 4;
                    uint32_t sg0_18;
                    asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_18) : "r"(w4_18), "r"(dat_b[3]));
                    uint32_t sg1_18;
                    asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_18) : "r"(w4_18), "r"(dat_b[3]));
                    unsigned int e0_18 = mag0_18 ^ (sg0_18 & sm_9);
                    unsigned int e1_18 = mag1_18 ^ (sg1_18 & sm_9);
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(dst_base_0 + (unsigned int)team * 128 + (((unsigned int)(lq * 2 + 1 & 7) ^ (unsigned int)team & 7) << 4)), "r"(e0_17), "r"(e1_17), "r"(e0_18), "r"(e1_18) : "memory");
                    unsigned int sbyte_10 = 0;
                    if (kv_sel == 0) {
                        sbyte_10 = scl_b[2] >> (unsigned int)((lq & 1) * 2 * 8) & 255;
                    } else {
                        sbyte_10 = scl_b[2] >> (tok_b >> 8 & 3) * 8 & 255;
                    }
                    unsigned int lt_10[2];
                    asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&lt_10[0])), "=r"(*reinterpret_cast<uint32_t*>(&lt_10[(0) + 1]))
                        : "r"(lut_addr + (sbyte_10 << 3)));
                    unsigned int lo_10 = lt_10[0];
                    unsigned int hi_10 = lt_10[1];
                    unsigned int sm_10 = ((sbyte_10 & 127u) == 127u) ? 0u : 2155905152u;
                    unsigned int msel_19 = dat_b[4] & 2004318071;
                    uint32_t mag0_19;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_19) : "r"(lo_10), "r"(hi_10), "r"(msel_19));
                    uint32_t mag1_19;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_19) : "r"(lo_10), "r"(hi_10), "r"(msel_19 >> 16));
                    unsigned int w4_19 = dat_b[4] << 4;
                    uint32_t sg0_19;
                    asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_19) : "r"(w4_19), "r"(dat_b[4]));
                    uint32_t sg1_19;
                    asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_19) : "r"(w4_19), "r"(dat_b[4]));
                    unsigned int e0_19 = mag0_19 ^ (sg0_19 & sm_10);
                    unsigned int e1_19 = mag1_19 ^ (sg1_19 & sm_10);
                    unsigned int msel_20 = dat_b[5] & 2004318071;
                    uint32_t mag0_20;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_20) : "r"(lo_10), "r"(hi_10), "r"(msel_20));
                    uint32_t mag1_20;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_20) : "r"(lo_10), "r"(hi_10), "r"(msel_20 >> 16));
                    unsigned int w4_20 = dat_b[5] << 4;
                    uint32_t sg0_20;
                    asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_20) : "r"(w4_20), "r"(dat_b[5]));
                    uint32_t sg1_20;
                    asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_20) : "r"(w4_20), "r"(dat_b[5]));
                    unsigned int e0_20 = mag0_20 ^ (sg0_20 & sm_10);
                    unsigned int e1_20 = mag1_20 ^ (sg1_20 & sm_10);
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(dst_base_0 + (unsigned int)(team + 32) * 128 + (((unsigned int)(lq * 2 & 7) ^ (unsigned int)(team + 32) & 7) << 4)), "r"(e0_19), "r"(e1_19), "r"(e0_20), "r"(e1_20) : "memory");
                    unsigned int sbyte_11 = 0;
                    if (kv_sel == 0) {
                        sbyte_11 = scl_b[2] >> (unsigned int)(((lq & 1) * 2 + 1) * 8) & 255;
                    } else {
                        sbyte_11 = scl_b[3] >> (tok_b >> 8 & 3) * 8 & 255;
                    }
                    unsigned int lt_11[2];
                    asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&lt_11[0])), "=r"(*reinterpret_cast<uint32_t*>(&lt_11[(0) + 1]))
                        : "r"(lut_addr + (sbyte_11 << 3)));
                    unsigned int lo_11 = lt_11[0];
                    unsigned int hi_11 = lt_11[1];
                    unsigned int sm_11 = ((sbyte_11 & 127u) == 127u) ? 0u : 2155905152u;
                    unsigned int msel_21 = dat_b[6] & 2004318071;
                    uint32_t mag0_21;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_21) : "r"(lo_11), "r"(hi_11), "r"(msel_21));
                    uint32_t mag1_21;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_21) : "r"(lo_11), "r"(hi_11), "r"(msel_21 >> 16));
                    unsigned int w4_21 = dat_b[6] << 4;
                    uint32_t sg0_21;
                    asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_21) : "r"(w4_21), "r"(dat_b[6]));
                    uint32_t sg1_21;
                    asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_21) : "r"(w4_21), "r"(dat_b[6]));
                    unsigned int e0_21 = mag0_21 ^ (sg0_21 & sm_11);
                    unsigned int e1_21 = mag1_21 ^ (sg1_21 & sm_11);
                    unsigned int msel_22 = dat_b[7] & 2004318071;
                    uint32_t mag0_22;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_22) : "r"(lo_11), "r"(hi_11), "r"(msel_22));
                    uint32_t mag1_22;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_22) : "r"(lo_11), "r"(hi_11), "r"(msel_22 >> 16));
                    unsigned int w4_22 = dat_b[7] << 4;
                    uint32_t sg0_22;
                    asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_22) : "r"(w4_22), "r"(dat_b[7]));
                    uint32_t sg1_22;
                    asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_22) : "r"(w4_22), "r"(dat_b[7]));
                    unsigned int e0_22 = mag0_22 ^ (sg0_22 & sm_11);
                    unsigned int e1_22 = mag1_22 ^ (sg1_22 & sm_11);
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(dst_base_0 + (unsigned int)(team + 32) * 128 + (((unsigned int)(lq * 2 + 1 & 7) ^ (unsigned int)(team + 32) & 7) << 4)), "r"(e0_21), "r"(e1_21), "r"(e0_22), "r"(e1_22) : "memory");
                    unsigned int sbyte_12 = 0;
                    if (kv_sel == 0) {
                        sbyte_12 = scl_b[4] >> (unsigned int)((lq & 1) * 2 * 8) & 255;
                    } else {
                        sbyte_12 = scl_b[4] >> (tok_b >> 16 & 3) * 8 & 255;
                    }
                    unsigned int lt_12[2];
                    asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&lt_12[0])), "=r"(*reinterpret_cast<uint32_t*>(&lt_12[(0) + 1]))
                        : "r"(lut_addr + (sbyte_12 << 3)));
                    unsigned int lo_12 = lt_12[0];
                    unsigned int hi_12 = lt_12[1];
                    unsigned int sm_12 = ((sbyte_12 & 127u) == 127u) ? 0u : 2155905152u;
                    unsigned int msel_23 = dat_b[8] & 2004318071;
                    uint32_t mag0_23;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_23) : "r"(lo_12), "r"(hi_12), "r"(msel_23));
                    uint32_t mag1_23;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_23) : "r"(lo_12), "r"(hi_12), "r"(msel_23 >> 16));
                    unsigned int w4_23 = dat_b[8] << 4;
                    uint32_t sg0_23;
                    asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_23) : "r"(w4_23), "r"(dat_b[8]));
                    uint32_t sg1_23;
                    asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_23) : "r"(w4_23), "r"(dat_b[8]));
                    unsigned int e0_23 = mag0_23 ^ (sg0_23 & sm_12);
                    unsigned int e1_23 = mag1_23 ^ (sg1_23 & sm_12);
                    unsigned int msel_24 = dat_b[9] & 2004318071;
                    uint32_t mag0_24;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_24) : "r"(lo_12), "r"(hi_12), "r"(msel_24));
                    uint32_t mag1_24;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_24) : "r"(lo_12), "r"(hi_12), "r"(msel_24 >> 16));
                    unsigned int w4_24 = dat_b[9] << 4;
                    uint32_t sg0_24;
                    asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_24) : "r"(w4_24), "r"(dat_b[9]));
                    uint32_t sg1_24;
                    asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_24) : "r"(w4_24), "r"(dat_b[9]));
                    unsigned int e0_24 = mag0_24 ^ (sg0_24 & sm_12);
                    unsigned int e1_24 = mag1_24 ^ (sg1_24 & sm_12);
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(dst_base_0 + (unsigned int)(team + 64) * 128 + (((unsigned int)(lq * 2 & 7) ^ (unsigned int)(team + 64) & 7) << 4)), "r"(e0_23), "r"(e1_23), "r"(e0_24), "r"(e1_24) : "memory");
                    unsigned int sbyte_13 = 0;
                    if (kv_sel == 0) {
                        sbyte_13 = scl_b[4] >> (unsigned int)(((lq & 1) * 2 + 1) * 8) & 255;
                    } else {
                        sbyte_13 = scl_b[5] >> (tok_b >> 16 & 3) * 8 & 255;
                    }
                    unsigned int lt_13[2];
                    asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&lt_13[0])), "=r"(*reinterpret_cast<uint32_t*>(&lt_13[(0) + 1]))
                        : "r"(lut_addr + (sbyte_13 << 3)));
                    unsigned int lo_13 = lt_13[0];
                    unsigned int hi_13 = lt_13[1];
                    unsigned int sm_13 = ((sbyte_13 & 127u) == 127u) ? 0u : 2155905152u;
                    unsigned int msel_25 = dat_b[10] & 2004318071;
                    uint32_t mag0_25;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_25) : "r"(lo_13), "r"(hi_13), "r"(msel_25));
                    uint32_t mag1_25;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_25) : "r"(lo_13), "r"(hi_13), "r"(msel_25 >> 16));
                    unsigned int w4_25 = dat_b[10] << 4;
                    uint32_t sg0_25;
                    asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_25) : "r"(w4_25), "r"(dat_b[10]));
                    uint32_t sg1_25;
                    asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_25) : "r"(w4_25), "r"(dat_b[10]));
                    unsigned int e0_25 = mag0_25 ^ (sg0_25 & sm_13);
                    unsigned int e1_25 = mag1_25 ^ (sg1_25 & sm_13);
                    unsigned int msel_26 = dat_b[11] & 2004318071;
                    uint32_t mag0_26;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_26) : "r"(lo_13), "r"(hi_13), "r"(msel_26));
                    uint32_t mag1_26;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_26) : "r"(lo_13), "r"(hi_13), "r"(msel_26 >> 16));
                    unsigned int w4_26 = dat_b[11] << 4;
                    uint32_t sg0_26;
                    asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_26) : "r"(w4_26), "r"(dat_b[11]));
                    uint32_t sg1_26;
                    asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_26) : "r"(w4_26), "r"(dat_b[11]));
                    unsigned int e0_26 = mag0_26 ^ (sg0_26 & sm_13);
                    unsigned int e1_26 = mag1_26 ^ (sg1_26 & sm_13);
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(dst_base_0 + (unsigned int)(team + 64) * 128 + (((unsigned int)(lq * 2 + 1 & 7) ^ (unsigned int)(team + 64) & 7) << 4)), "r"(e0_25), "r"(e1_25), "r"(e0_26), "r"(e1_26) : "memory");
                    unsigned int sbyte_14 = 0;
                    if (kv_sel == 0) {
                        sbyte_14 = scl_b[6] >> (unsigned int)((lq & 1) * 2 * 8) & 255;
                    } else {
                        sbyte_14 = scl_b[6] >> (tok_b >> 24 & 3) * 8 & 255;
                    }
                    unsigned int lt_14[2];
                    asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&lt_14[0])), "=r"(*reinterpret_cast<uint32_t*>(&lt_14[(0) + 1]))
                        : "r"(lut_addr + (sbyte_14 << 3)));
                    unsigned int lo_14 = lt_14[0];
                    unsigned int hi_14 = lt_14[1];
                    unsigned int sm_14 = ((sbyte_14 & 127u) == 127u) ? 0u : 2155905152u;
                    unsigned int msel_27 = dat_b[12] & 2004318071;
                    uint32_t mag0_27;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_27) : "r"(lo_14), "r"(hi_14), "r"(msel_27));
                    uint32_t mag1_27;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_27) : "r"(lo_14), "r"(hi_14), "r"(msel_27 >> 16));
                    unsigned int w4_27 = dat_b[12] << 4;
                    uint32_t sg0_27;
                    asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_27) : "r"(w4_27), "r"(dat_b[12]));
                    uint32_t sg1_27;
                    asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_27) : "r"(w4_27), "r"(dat_b[12]));
                    unsigned int e0_27 = mag0_27 ^ (sg0_27 & sm_14);
                    unsigned int e1_27 = mag1_27 ^ (sg1_27 & sm_14);
                    unsigned int msel_28 = dat_b[13] & 2004318071;
                    uint32_t mag0_28;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_28) : "r"(lo_14), "r"(hi_14), "r"(msel_28));
                    uint32_t mag1_28;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_28) : "r"(lo_14), "r"(hi_14), "r"(msel_28 >> 16));
                    unsigned int w4_28 = dat_b[13] << 4;
                    uint32_t sg0_28;
                    asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_28) : "r"(w4_28), "r"(dat_b[13]));
                    uint32_t sg1_28;
                    asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_28) : "r"(w4_28), "r"(dat_b[13]));
                    unsigned int e0_28 = mag0_28 ^ (sg0_28 & sm_14);
                    unsigned int e1_28 = mag1_28 ^ (sg1_28 & sm_14);
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(dst_base_0 + (unsigned int)(team + 96) * 128 + (((unsigned int)(lq * 2 & 7) ^ (unsigned int)(team + 96) & 7) << 4)), "r"(e0_27), "r"(e1_27), "r"(e0_28), "r"(e1_28) : "memory");
                    unsigned int sbyte_15 = 0;
                    if (kv_sel == 0) {
                        sbyte_15 = scl_b[6] >> (unsigned int)(((lq & 1) * 2 + 1) * 8) & 255;
                    } else {
                        sbyte_15 = scl_b[7] >> (tok_b >> 24 & 3) * 8 & 255;
                    }
                    unsigned int lt_15[2];
                    asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&lt_15[0])), "=r"(*reinterpret_cast<uint32_t*>(&lt_15[(0) + 1]))
                        : "r"(lut_addr + (sbyte_15 << 3)));
                    unsigned int lo_15 = lt_15[0];
                    unsigned int hi_15 = lt_15[1];
                    unsigned int sm_15 = ((sbyte_15 & 127u) == 127u) ? 0u : 2155905152u;
                    unsigned int msel_29 = dat_b[14] & 2004318071;
                    uint32_t mag0_29;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_29) : "r"(lo_15), "r"(hi_15), "r"(msel_29));
                    uint32_t mag1_29;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_29) : "r"(lo_15), "r"(hi_15), "r"(msel_29 >> 16));
                    unsigned int w4_29 = dat_b[14] << 4;
                    uint32_t sg0_29;
                    asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_29) : "r"(w4_29), "r"(dat_b[14]));
                    uint32_t sg1_29;
                    asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_29) : "r"(w4_29), "r"(dat_b[14]));
                    unsigned int e0_29 = mag0_29 ^ (sg0_29 & sm_15);
                    unsigned int e1_29 = mag1_29 ^ (sg1_29 & sm_15);
                    unsigned int msel_30 = dat_b[15] & 2004318071;
                    uint32_t mag0_30;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0_30) : "r"(lo_15), "r"(hi_15), "r"(msel_30));
                    uint32_t mag1_30;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1_30) : "r"(lo_15), "r"(hi_15), "r"(msel_30 >> 16));
                    unsigned int w4_30 = dat_b[15] << 4;
                    uint32_t sg0_30;
                    asm("prmt.b32 %0, %1, %2, 0xd9c8;" : "=r"(sg0_30) : "r"(w4_30), "r"(dat_b[15]));
                    uint32_t sg1_30;
                    asm("prmt.b32 %0, %1, %2, 0xfbea;" : "=r"(sg1_30) : "r"(w4_30), "r"(dat_b[15]));
                    unsigned int e0_30 = mag0_30 ^ (sg0_30 & sm_15);
                    unsigned int e1_30 = mag1_30 ^ (sg1_30 & sm_15);
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(dst_base_0 + (unsigned int)(team + 96) * 128 + (((unsigned int)(lq * 2 + 1 & 7) ^ (unsigned int)(team + 96) & 7) << 4)), "r"(e0_29), "r"(e1_29), "r"(e0_30), "r"(e1_30) : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    if (kv_sel == 0) {
                        mbarrier_arrive(k_full_addr + ((int)((unsigned int)(jj + 1) % 2)) * 8);
                    } else {
                        mbarrier_arrive(v_full_addr + ((int)((unsigned int)(jj + 1) % 2)) * 8);
                    }
                }
            }
        }
    }

    // Cleanup
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads(); // barrier before TMEM dealloc

    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(512));
    }
}

} // extern "C"

