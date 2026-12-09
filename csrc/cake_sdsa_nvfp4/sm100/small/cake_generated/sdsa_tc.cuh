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

__device__ __forceinline__ int make_warp_uniform(int x) {
    int result;
    asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1F, 0xFFFFFFFF;"
                 : "=r"(result) : "r"(x));
    return result;
}

#define CAKE_INF CUDART_INF_F
#define TMEM_NCOLS 352
#define TMEM_K_OFFSET 0
#define TMEM_S_OFFSET 192
#define TMEM_O_OFFSET 288
#define NUM_KPIPE_STAGES 3
#define NUM_VPIPE_STAGES 3
#define NUM_SPIPE_STAGES 3
#define NUM_PPIPE_STAGES 3
#define SMEM_SQ_OFF 1024
#define SMEM_SQ_STAGE_BYTES 8192
#define SMEM_SQ_STRIDE 8192
#define SMEM_SV_OFF 9216
#define SMEM_SV_STAGE_BYTES 32768
#define SMEM_SV_STRIDE 32768
#define SMEM_SP_OFF 107520
#define SMEM_SP_STAGE_BYTES 4096
#define SMEM_SP_STRIDE 4096
#define SMEM_SX_OFF 119808
#define SMEM_SX_STAGE_BYTES 512
#define SMEM_SX_STRIDE 512
#define SMEM_SL_OFF 120320
#define SMEM_SL_STAGE_BYTES 512
#define SMEM_SL_STRIDE 512
#define SMEM_SREF_OFF 120832
#define SMEM_SREF_STAGE_BYTES 128
#define SMEM_SREF_STRIDE 128
#define SMEM_SFLAG_OFF 120960
#define SMEM_SFLAG_STAGE_BYTES 32
#define SMEM_SFLAG_STRIDE 32
#define SMEM_SSLOT_OFF 120992
#define SMEM_SSLOT_STAGE_BYTES 8192
#define SMEM_SSLOT_STRIDE 8192
#define SMEM_SKST_OFF 129184
#define SMEM_SKST_STAGE_BYTES 36864
#define SMEM_SKST_STRIDE 36864
#define SMEM_SVST_OFF 166048
#define SMEM_SVST_STAGE_BYTES 53248
#define SMEM_SVST_STRIDE 53248
#define SMEM_TOTAL 219392
#define THREADS 512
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



__device__ __forceinline__ void mbarrier_arrive(int mbar_addr) {
    asm volatile(
        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];"
        :: "r"(mbar_addr) : "memory");
}




__device__ __forceinline__ void tmem_st_x16_f32(int tmem_addr, const float* src) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x16.b32"
        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8,"
        "  %9, %10, %11, %12, %13, %14, %15, %16};"
        :: "r"(tmem_addr),
           "f"(src[0]),  "f"(src[1]),  "f"(src[2]),  "f"(src[3]),
           "f"(src[4]),  "f"(src[5]),  "f"(src[6]),  "f"(src[7]),
           "f"(src[8]),  "f"(src[9]),  "f"(src[10]), "f"(src[11]),
           "f"(src[12]), "f"(src[13]), "f"(src[14]), "f"(src[15]));
}


__device__ __forceinline__ float approx_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// NVFP4 -> FP8 E4M3, bit-exact to the stock conversion RN_satfinite_E4M3(e * sf / 6), whose FP32 form is
// (e * sf) * fl(1/6). Per 16-value block, fp4_table builds the E4M3 bytes of the 8 magnitudes (lo: 0, 0.5, 1, 1.5;
// hi: 2, 3, 4, 6, each times sf / 6) and the sign mask (0 for a NaN scale). For m = 1.5, 3, 6 the product is exactly
// sf / 4, sf / 2, sf; for the powers of two it is m * fl(sf * fl(1/6)). fp4_select then picks each code's byte with
// prmt and XORs in its sign (from D. Afrimi's Triton kernel, Apache-2.0). gs: the block's E4M3 scale in byte 0.
__device__ __forceinline__ void fp4_table(uint32_t gs, uint32_t& lo, uint32_t& hi, uint32_t& sgn) {
    asm("{\n\t"
        ".reg .b16 sh, sx, a, b, c, d;\n\t"
        ".reg .b32 hx;\n\t"
        ".reg .f32 sf, y1, z, h1, h3, t2, t4, y3;\n\t"
        ".reg .pred isn;\n\t"
        "mov.b32 {sh, sx}, %3;\n\t"
        "cvt.rn.f16x2.e4m3x2 hx, sh;\n\t"
        "mov.b32 {sh, sx}, hx;\n\t"
        "cvt.f32.f16 sf, sh;\n\t"
        "mul.rn.f32 y1, sf, 0f3E2AAAAB;\n\t"
        "mul.rn.f32 z, y1, 0f00000000;\n\t"
        "mul.rn.f32 h1, y1, 0f3F000000;\n\t"
        "mul.rn.f32 t2, y1, 0f40000000;\n\t"
        "mul.rn.f32 t4, y1, 0f40800000;\n\t"
        "mul.rn.f32 h3, sf, 0f3E800000;\n\t"
        "mul.rn.f32 y3, sf, 0f3F000000;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 a, h1, z;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 b, h3, y1;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 c, y3, t2;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 d, sf, t4;\n\t"
        "mov.b32 %0, {a, b};\n\t"
        "mov.b32 %1, {c, d};\n\t"
        "testp.notanumber.f32 isn, sf;\n\t"
        "selp.b32 %2, 0, 0x80808080, isn;\n\t"
        "}"
        : "=r"(lo), "=r"(hi), "=r"(sgn) : "r"(gs));
}

// Packed E2M1 codes (8 dims, low nibble first) -> E4M3 bytes of dims 0-3 (w0) and 4-7 (w1), the byte order of
// mul.rn.satfinite.e4m3x4.e2m1x4.e4m3x4 on the low and high halves.
__device__ __forceinline__ void fp4_select(uint32_t packed, uint32_t lo, uint32_t hi, uint32_t sgn, uint32_t& w0,
                                           uint32_t& w1) {
    asm("{\n\t"
        ".reg .b32 m, h, a, g;\n\t"
        "and.b32 m, %2, 0x77777777;\n\t"
        "prmt.b32 %0, %3, %4, m;\n\t"
        "shr.u32 h, m, 16;\n\t"
        "prmt.b32 %1, %3, %4, h;\n\t"
        "shl.b32 a, %2, 4;\n\t"
        "prmt.b32 g, a, %2, 0xD9C8;\n\t"
        "and.b32 g, g, %5;\n\t"
        "xor.b32 %0, %0, g;\n\t"
        "prmt.b32 g, a, %2, 0xFBEA;\n\t"
        "and.b32 g, g, %5;\n\t"
        "xor.b32 %1, %1, g;\n\t"
        "}"
        : "=&r"(w0), "=&r"(w1) : "r"(packed), "r"(lo), "r"(hi), "r"(sgn));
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

__global__ __launch_bounds__(512, LAUNCH_MIN_BLOCKS) void
kernel_kf_small_cake_sdsa_tc(uint8_t* __restrict__ q, uint8_t* __restrict__ kv, int* __restrict__ pos, int* __restrict__ bt, float* __restrict__ ws, __nv_bfloat16* __restrict__ out, int rows, int tw, int nsplit, int nkeys, int tiles, float sl2, float oscale)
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
    #define k_full_addr (mbar_base + 0)
    #define k_free_addr (mbar_base + 24)
    #define v_full_addr (mbar_base + 48)
    #define v_free_addr (mbar_base + 72)
    #define s_full_addr (mbar_base + 96)
    #define s_free_addr (mbar_base + 120)
    #define p_full_addr (mbar_base + 144)
    #define p_free_addr (mbar_base + 168)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Kernel setup ops
    uint8_t* sQ = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int sQ_addr = smem + 1024;
    uint8_t* sV = reinterpret_cast<uint8_t*>(smem_raw + 9216);
    const int sV_addr = smem + 9216;
    uint8_t* sP = reinterpret_cast<uint8_t*>(smem_raw + 107520);
    const int sP_addr = smem + 107520;
    float* sX = reinterpret_cast<float*>(smem_raw + 119808);
    const int sX_addr = smem + 119808;
    float* sL = reinterpret_cast<float*>(smem_raw + 120320);
    const int sL_addr = smem + 120320;
    float* sRef = reinterpret_cast<float*>(smem_raw + 120832);
    const int sRef_addr = smem + 120832;
    int* sFlag = reinterpret_cast<int*>(smem_raw + 120960);
    const int sFlag_addr = smem + 120960;
    int* sSlot = reinterpret_cast<int*>(smem_raw + 120992);
    const int sSlot_addr = smem + 120992;
    uint8_t* sKst = reinterpret_cast<uint8_t*>(smem_raw + 129184);
    const int sKst_addr = smem + 129184;
    uint8_t* sVst = reinterpret_cast<uint8_t*>(smem_raw + 166048);
    const int sVst_addr = smem + 166048;
    int tid_1 = tid;
    int blk = blockIdx.x;
    int r = blk / nsplit;
    int s = blk - r * nsplit;
    int b = r / rows;
    int qh = tid_1 >> 3 & 31;
    int qp = tid_1 & 7;
    unsigned int qraw[8];
    long long prow = (long long)r * 2048 + (long long)(s * nkeys);
    long long btrow = (long long)b * (long long)tw;
    int pr[8];
    if (tid_1 < 256) {
        long long qsrc = (long long)(r * 32 + qh) * 256 + (long long)(qp * 32);
        {
            uint32_t _iv_0_0;
            uint32_t _iv_0_1;
            uint32_t _iv_0_2;
            uint32_t _iv_0_3;
            uint32_t _iv_0_4;
            uint32_t _iv_0_5;
            uint32_t _iv_0_6;
            uint32_t _iv_0_7;
            asm volatile("ld.global.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];" : "=r"(_iv_0_0), "=r"(_iv_0_1), "=r"(_iv_0_2), "=r"(_iv_0_3), "=r"(_iv_0_4), "=r"(_iv_0_5), "=r"(_iv_0_6), "=r"(_iv_0_7) : "l"((const void*)(reinterpret_cast<unsigned int*>(q + qsrc) + (0))) : "memory");
            qraw[0 + 0] = (uint32_t)_iv_0_0;
            qraw[0 + 1] = (uint32_t)_iv_0_1;
            qraw[0 + 2] = (uint32_t)_iv_0_2;
            qraw[0 + 3] = (uint32_t)_iv_0_3;
            qraw[0 + 4] = (uint32_t)_iv_0_4;
            qraw[0 + 5] = (uint32_t)_iv_0_5;
            qraw[0 + 6] = (uint32_t)_iv_0_6;
            qraw[0 + 7] = (uint32_t)_iv_0_7;
        }
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int kk0 = tid_1 + i * 256;
            pr[i] = -1;
            if (kk0 < nkeys) {
                pr[i] = pos[prow + (long long)kk0];
            }
        }
        int qoff_0 = (qp >> 2) * 4096 + qh * 128 + ((qp & 3) * 2 ^ qh & 7) * 16;
        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(sQ_addr + (unsigned int)qoff_0), "r"(qraw[0]), "r"(qraw[1]), "r"(qraw[2]), "r"(qraw[3]) : "memory");
        int qoff_1 = (qp >> 2) * 4096 + qh * 128 + ((qp & 3) * 2 + 1 ^ qh & 7) * 16;
        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(sQ_addr + (unsigned int)qoff_1), "r"(qraw[4]), "r"(qraw[5]), "r"(qraw[6]), "r"(qraw[7]) : "memory");
        #pragma unroll
        for (int i_1 = 0; i_1 < 8; i_1++) {
            int kk1 = tid_1 + i_1 * 256;
            int pv = pr[i_1];
            int pcl = ((pv >= 0) ? pv : 0);
            int pg0 = 0;
            if (kk1 < nkeys) {
                pg0 = bt[btrow + (long long)(pcl >> 6)];
            }
            sSlot[kk1] = ((pv >= 0) ? pg0 * 64 + (pcl & 63) : -1);
        }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

    // Mbarrier init (8 pipeline groups, 0 ordered-sequence groups, 24 barriers)
    // Mbarriers at smem_raw[0..192)

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // --- pipeline 'kpipe' ---
            // k_full: 3 barriers, init_count=128
            mbarrier_init(smem + 0, 128);
            mbarrier_init(smem + 8, 128);
            mbarrier_init(smem + 16, 128);
            // k_free: 3 barriers, init_count=1
            mbarrier_init(smem + 24, 1);
            mbarrier_init(smem + 32, 1);
            mbarrier_init(smem + 40, 1);
            // --- pipeline 'vpipe' ---
            // v_full: 3 barriers, init_count=128
            mbarrier_init(smem + 48, 128);
            mbarrier_init(smem + 56, 128);
            mbarrier_init(smem + 64, 128);
            // v_free: 3 barriers, init_count=1
            mbarrier_init(smem + 72, 1);
            mbarrier_init(smem + 80, 1);
            mbarrier_init(smem + 88, 1);
            // --- pipeline 'spipe' ---
            // s_full: 3 barriers, init_count=1
            mbarrier_init(smem + 96, 1);
            mbarrier_init(smem + 104, 1);
            mbarrier_init(smem + 112, 1);
            // s_free: 3 barriers, init_count=128
            mbarrier_init(smem + 120, 128);
            mbarrier_init(smem + 128, 128);
            mbarrier_init(smem + 136, 128);
            // --- pipeline 'ppipe' ---
            // p_full: 3 barriers, init_count=128
            mbarrier_init(smem + 144, 128);
            mbarrier_init(smem + 152, 128);
            mbarrier_init(smem + 160, 128);
            // p_free: 3 barriers, init_count=1
            mbarrier_init(smem + 168, 1);
            mbarrier_init(smem + 176, 1);
            mbarrier_init(smem + 184, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();

    // TMEM alloc (512 columns, 352 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 192);
    if (warp == 0) {
        int _tmem_hold = smem + 192;
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(512) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const int taddr = tmem_addr_storage[0];

    // Kernel post-init ops
    const int tmem_k = taddr;
    const int tmem_s = taddr + 192;
    const int tmem_o = taddr + 288;
    if (warp >= 12 && warp <= 15) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 64;");
    }

    // ---- Role: softmax ----
    if (warp <= 3) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 168;");
        { // softmax_main
            int lane_1 = lane;
            int w = warp;
            unsigned int trow = (unsigned int)(w * 32 << 16);
            float sv[32];
            float lsum[32];
            float ob[16];
            unsigned int pk[8];
            #pragma unroll
            for (int h = 0; h < 32; h++) {
                lsum[h] = 0.0f;
            }
            if (w == 0) {
                sRef[lane_1] = -CUDART_INF_F;
            }
            asm volatile("barrier.sync 1, 128;" ::: "memory");
            unsigned int sc = 0;
            unsigned int pc = 0;
            int pkey = w * 32 + lane_1;
            unsigned int _phase_s_full = 0;
            unsigned int _phase_p_free = 1;
            float myref = -CUDART_INF_F;  // running max of head `lane` (log2 units)
            float* sX2 = reinterpret_cast<float*>(smem_raw + SMEM_TOTAL);
            float* sRefW = sX2 + 256;  // per-warp copies of the running max
            float* sDel = sX2 + 384;   // per-warp copies of this tile's max shift
            for (int t = 0; t < tiles; t++) {
                int okey = sSlot[t * 128 + pkey];
                mbarrier_wait(s_full_addr + (sc) * 8, _phase_s_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(sv[0]), "=f"(sv[1]), "=f"(sv[2]), "=f"(sv[3]), "=f"(sv[4]), "=f"(sv[5]), "=f"(sv[6]), "=f"(sv[7]), "=f"(sv[8]), "=f"(sv[9]), "=f"(sv[10]), "=f"(sv[11]), "=f"(sv[12]), "=f"(sv[13]), "=f"(sv[14]), "=f"(sv[15]), "=f"(sv[16]), "=f"(sv[17]), "=f"(sv[18]), "=f"(sv[19]), "=f"(sv[20]), "=f"(sv[21]), "=f"(sv[22]), "=f"(sv[23]), "=f"(sv[24]), "=f"(sv[25]), "=f"(sv[26]), "=f"(sv[27]), "=f"(sv[28]), "=f"(sv[29]), "=f"(sv[30]), "=f"(sv[31])
                    : "r"((unsigned int)tmem_s + sc * 32 + trow));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(s_free_addr + (sc) * 8);
                sc += 1;
                if (sc == 3) { sc = 0; _phase_s_full ^= 1; }
                // Scores (log2 units) relative to each head's running max; absolute until a live key is seen. All
                // heads share the key masks, so whether a max exists is the same for every head.
                const bool has_ref = myref != -CUDART_INF_F;
                #pragma unroll
                for (int h4 = 0; h4 < 8; h4++) {
                    float4 r4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (has_ref) r4 = *reinterpret_cast<const float4*>(sRefW + w * 32 + h4 * 4);
                    sv[4 * h4 + 0] = (okey >= 0) ? __fmaf_rn(sv[4 * h4 + 0], sl2, -r4.x) : -CUDART_INF_F;
                    sv[4 * h4 + 1] = (okey >= 0) ? __fmaf_rn(sv[4 * h4 + 1], sl2, -r4.y) : -CUDART_INF_F;
                    sv[4 * h4 + 2] = (okey >= 0) ? __fmaf_rn(sv[4 * h4 + 2], sl2, -r4.z) : -CUDART_INF_F;
                    sv[4 * h4 + 3] = (okey >= 0) ? __fmaf_rn(sv[4 * h4 + 3], sl2, -r4.w) : -CUDART_INF_F;
                }
                // Warp max per head: butterfly over the 32 keys, ending with head `lane` on each lane.
                float bm[16];
                {
                    const bool up = (lane_1 & 16) != 0;
                    #pragma unroll
                    for (int i = 0; i < 16; i++) {
                        float send = up ? sv[i] : sv[i + 16];
                        float keep = up ? sv[i + 16] : sv[i];
                        bm[i] = fmaxf(keep, __shfl_xor_sync(0xFFFFFFFF, send, 16));
                    }
                }
                #pragma unroll
                for (int o = 8; o >= 1; o >>= 1) {
                    const bool up = (lane_1 & o) != 0;
                    #pragma unroll
                    for (int i = 0; i < o; i++) {
                        float send = up ? bm[i] : bm[i + o];
                        float keep = up ? bm[i + o] : bm[i];
                        bm[i] = fmaxf(keep, __shfl_xor_sync(0xFFFFFFFF, send, o));
                    }
                }
                float* sXb = sX2 + (t & 1) * 128;  // double-buffered: tile t + 2 writes after tile t + 1's barrier
                sXb[w * 32 + lane_1] = bm[0];
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                const float tm = fmaxf(fmaxf(sXb[lane_1], sXb[32 + lane_1]), fmaxf(sXb[64 + lane_1], sXb[96 + lane_1]));
                // New exact max of head `lane`; delta: how far this tile's scores move down.
                float delta;
                float mal = 1.0f;
                if (has_ref) {
                    delta = fmaxf(tm, 0.0f);
                    if (delta > 0.0f) mal = approx_exp2(-delta);
                    myref = myref + delta;
                } else {
                    delta = (tm == -CUDART_INF_F) ? 0.0f : tm;
                    myref = tm;
                }
                const int anych = __any_sync(0xFFFFFFFF, has_ref && delta > 0.0f);
                __syncwarp();
                sRefW[w * 32 + lane_1] = myref;
                sDel[w * 32 + lane_1] = delta;
                __syncwarp();
                float malr = mal;  // this tile's O rescale per head (lane), applied after the P store
                int rescale = anych;
                if (anych != 0) {
                    #pragma unroll
                    for (int h = 0; h < 32; h++) lsum[h] = lsum[h] * __shfl_sync(0xFFFFFFFF, mal, h);
                }
                #pragma unroll
                for (int h4 = 0; h4 < 8; h4++) {
                    const float4 d4 = *reinterpret_cast<const float4*>(sDel + w * 32 + h4 * 4);
                    sv[4 * h4 + 0] -= d4.x;
                    sv[4 * h4 + 1] -= d4.y;
                    sv[4 * h4 + 2] -= d4.z;
                    sv[4 * h4 + 3] -= d4.w;
                }
                #pragma unroll
                for (int h_2 = 0; h_2 < 32; h_2++) {
                    float pe = approx_exp2(sv[h_2]);
                    sv[h_2] = pe * 448.0f;
                    lsum[h_2] = lsum[h_2] + pe;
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
                        : "=r"(_packed) : "f"(sv[0]), "f"(sv[1]),
                                           "f"(sv[2]), "f"(sv[3]));
                    pk[0] = _packed;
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
                        : "=r"(_packed) : "f"(sv[4]), "f"(sv[5]),
                                           "f"(sv[6]), "f"(sv[7]));
                    pk[1] = _packed;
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
                        : "=r"(_packed) : "f"(sv[8]), "f"(sv[9]),
                                           "f"(sv[10]), "f"(sv[11]));
                    pk[2] = _packed;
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
                        : "=r"(_packed) : "f"(sv[12]), "f"(sv[13]),
                                           "f"(sv[14]), "f"(sv[15]));
                    pk[3] = _packed;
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
                        : "=r"(_packed) : "f"(sv[16]), "f"(sv[17]),
                                           "f"(sv[18]), "f"(sv[19]));
                    pk[4] = _packed;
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
                        : "=r"(_packed) : "f"(sv[20]), "f"(sv[21]),
                                           "f"(sv[22]), "f"(sv[23]));
                    pk[5] = _packed;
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
                        : "=r"(_packed) : "f"(sv[24]), "f"(sv[25]),
                                           "f"(sv[26]), "f"(sv[27]));
                    pk[6] = _packed;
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
                        : "=r"(_packed) : "f"(sv[28]), "f"(sv[29]),
                                           "f"(sv[30]), "f"(sv[31]));
                    pk[7] = _packed;
                }
                mbarrier_wait(p_free_addr + (pc) * 8, _phase_p_free);
                unsigned int pbase = sP_addr + pc * 4096 + (unsigned int)(pkey * 32);
                int pch_0 = 0 ^ pkey >> 2 & 1;
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(pbase + (unsigned int)(pch_0 * 16)), "r"(pk[0]), "r"(pk[1]), "r"(pk[2]), "r"(pk[3]));
                int pch_1 = 1 ^ pkey >> 2 & 1;
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(pbase + (unsigned int)(pch_1 * 16)), "r"(pk[4]), "r"(pk[5]), "r"(pk[6]), "r"(pk[7]));
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                // O *= alpha once the previous PV MMA is done, before this tile's PV MMA starts.
                if (rescale != 0 && t > 0) {
                    mbarrier_wait(p_free_addr + (((pc + 2 >= 3) ? pc + 2 - 3 : pc + 2)) * 8, _phase_p_free ^ (unsigned int)(pc + 2 >= 3));
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    tmem_ld_x16(&ob[0], (unsigned int)tmem_o + trow);
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    float _shfl_sync_33 = __shfl_sync(0xFFFFFFFF, malr, 0);
                    ob[0] = ob[0] * _shfl_sync_33;
                    float _shfl_sync_34 = __shfl_sync(0xFFFFFFFF, malr, 1);
                    ob[1] = ob[1] * _shfl_sync_34;
                    float _shfl_sync_35 = __shfl_sync(0xFFFFFFFF, malr, 2);
                    ob[2] = ob[2] * _shfl_sync_35;
                    float _shfl_sync_36 = __shfl_sync(0xFFFFFFFF, malr, 3);
                    ob[3] = ob[3] * _shfl_sync_36;
                    float _shfl_sync_37 = __shfl_sync(0xFFFFFFFF, malr, 4);
                    ob[4] = ob[4] * _shfl_sync_37;
                    float _shfl_sync_38 = __shfl_sync(0xFFFFFFFF, malr, 5);
                    ob[5] = ob[5] * _shfl_sync_38;
                    float _shfl_sync_39 = __shfl_sync(0xFFFFFFFF, malr, 6);
                    ob[6] = ob[6] * _shfl_sync_39;
                    float _shfl_sync_40 = __shfl_sync(0xFFFFFFFF, malr, 7);
                    ob[7] = ob[7] * _shfl_sync_40;
                    float _shfl_sync_41 = __shfl_sync(0xFFFFFFFF, malr, 8);
                    ob[8] = ob[8] * _shfl_sync_41;
                    float _shfl_sync_42 = __shfl_sync(0xFFFFFFFF, malr, 9);
                    ob[9] = ob[9] * _shfl_sync_42;
                    float _shfl_sync_43 = __shfl_sync(0xFFFFFFFF, malr, 10);
                    ob[10] = ob[10] * _shfl_sync_43;
                    float _shfl_sync_44 = __shfl_sync(0xFFFFFFFF, malr, 11);
                    ob[11] = ob[11] * _shfl_sync_44;
                    float _shfl_sync_45 = __shfl_sync(0xFFFFFFFF, malr, 12);
                    ob[12] = ob[12] * _shfl_sync_45;
                    float _shfl_sync_46 = __shfl_sync(0xFFFFFFFF, malr, 13);
                    ob[13] = ob[13] * _shfl_sync_46;
                    float _shfl_sync_47 = __shfl_sync(0xFFFFFFFF, malr, 14);
                    ob[14] = ob[14] * _shfl_sync_47;
                    float _shfl_sync_48 = __shfl_sync(0xFFFFFFFF, malr, 15);
                    ob[15] = ob[15] * _shfl_sync_48;
                    tmem_st_x16_f32((unsigned int)tmem_o + trow, ob);
                    tmem_ld_x16(&ob[0], (unsigned int)tmem_o + trow + 16);
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    float _shfl_sync_49 = __shfl_sync(0xFFFFFFFF, malr, 16);
                    ob[0] = ob[0] * _shfl_sync_49;
                    float _shfl_sync_50 = __shfl_sync(0xFFFFFFFF, malr, 17);
                    ob[1] = ob[1] * _shfl_sync_50;
                    float _shfl_sync_51 = __shfl_sync(0xFFFFFFFF, malr, 18);
                    ob[2] = ob[2] * _shfl_sync_51;
                    float _shfl_sync_52 = __shfl_sync(0xFFFFFFFF, malr, 19);
                    ob[3] = ob[3] * _shfl_sync_52;
                    float _shfl_sync_53 = __shfl_sync(0xFFFFFFFF, malr, 20);
                    ob[4] = ob[4] * _shfl_sync_53;
                    float _shfl_sync_54 = __shfl_sync(0xFFFFFFFF, malr, 21);
                    ob[5] = ob[5] * _shfl_sync_54;
                    float _shfl_sync_55 = __shfl_sync(0xFFFFFFFF, malr, 22);
                    ob[6] = ob[6] * _shfl_sync_55;
                    float _shfl_sync_56 = __shfl_sync(0xFFFFFFFF, malr, 23);
                    ob[7] = ob[7] * _shfl_sync_56;
                    float _shfl_sync_57 = __shfl_sync(0xFFFFFFFF, malr, 24);
                    ob[8] = ob[8] * _shfl_sync_57;
                    float _shfl_sync_58 = __shfl_sync(0xFFFFFFFF, malr, 25);
                    ob[9] = ob[9] * _shfl_sync_58;
                    float _shfl_sync_59 = __shfl_sync(0xFFFFFFFF, malr, 26);
                    ob[10] = ob[10] * _shfl_sync_59;
                    float _shfl_sync_60 = __shfl_sync(0xFFFFFFFF, malr, 27);
                    ob[11] = ob[11] * _shfl_sync_60;
                    float _shfl_sync_61 = __shfl_sync(0xFFFFFFFF, malr, 28);
                    ob[12] = ob[12] * _shfl_sync_61;
                    float _shfl_sync_62 = __shfl_sync(0xFFFFFFFF, malr, 29);
                    ob[13] = ob[13] * _shfl_sync_62;
                    float _shfl_sync_63 = __shfl_sync(0xFFFFFFFF, malr, 30);
                    ob[14] = ob[14] * _shfl_sync_63;
                    float _shfl_sync_64 = __shfl_sync(0xFFFFFFFF, malr, 31);
                    ob[15] = ob[15] * _shfl_sync_64;
                    tmem_st_x16_f32((unsigned int)tmem_o + trow + 16, ob);
                    tmem_ld_x16(&ob[0], (unsigned int)tmem_o + trow + 32);
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    float _shfl_sync_65 = __shfl_sync(0xFFFFFFFF, malr, 0);
                    ob[0] = ob[0] * _shfl_sync_65;
                    float _shfl_sync_66 = __shfl_sync(0xFFFFFFFF, malr, 1);
                    ob[1] = ob[1] * _shfl_sync_66;
                    float _shfl_sync_67 = __shfl_sync(0xFFFFFFFF, malr, 2);
                    ob[2] = ob[2] * _shfl_sync_67;
                    float _shfl_sync_68 = __shfl_sync(0xFFFFFFFF, malr, 3);
                    ob[3] = ob[3] * _shfl_sync_68;
                    float _shfl_sync_69 = __shfl_sync(0xFFFFFFFF, malr, 4);
                    ob[4] = ob[4] * _shfl_sync_69;
                    float _shfl_sync_70 = __shfl_sync(0xFFFFFFFF, malr, 5);
                    ob[5] = ob[5] * _shfl_sync_70;
                    float _shfl_sync_71 = __shfl_sync(0xFFFFFFFF, malr, 6);
                    ob[6] = ob[6] * _shfl_sync_71;
                    float _shfl_sync_72 = __shfl_sync(0xFFFFFFFF, malr, 7);
                    ob[7] = ob[7] * _shfl_sync_72;
                    float _shfl_sync_73 = __shfl_sync(0xFFFFFFFF, malr, 8);
                    ob[8] = ob[8] * _shfl_sync_73;
                    float _shfl_sync_74 = __shfl_sync(0xFFFFFFFF, malr, 9);
                    ob[9] = ob[9] * _shfl_sync_74;
                    float _shfl_sync_75 = __shfl_sync(0xFFFFFFFF, malr, 10);
                    ob[10] = ob[10] * _shfl_sync_75;
                    float _shfl_sync_76 = __shfl_sync(0xFFFFFFFF, malr, 11);
                    ob[11] = ob[11] * _shfl_sync_76;
                    float _shfl_sync_77 = __shfl_sync(0xFFFFFFFF, malr, 12);
                    ob[12] = ob[12] * _shfl_sync_77;
                    float _shfl_sync_78 = __shfl_sync(0xFFFFFFFF, malr, 13);
                    ob[13] = ob[13] * _shfl_sync_78;
                    float _shfl_sync_79 = __shfl_sync(0xFFFFFFFF, malr, 14);
                    ob[14] = ob[14] * _shfl_sync_79;
                    float _shfl_sync_80 = __shfl_sync(0xFFFFFFFF, malr, 15);
                    ob[15] = ob[15] * _shfl_sync_80;
                    tmem_st_x16_f32((unsigned int)tmem_o + trow + 32, ob);
                    tmem_ld_x16(&ob[0], (unsigned int)tmem_o + trow + 48);
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    float _shfl_sync_81 = __shfl_sync(0xFFFFFFFF, malr, 16);
                    ob[0] = ob[0] * _shfl_sync_81;
                    float _shfl_sync_82 = __shfl_sync(0xFFFFFFFF, malr, 17);
                    ob[1] = ob[1] * _shfl_sync_82;
                    float _shfl_sync_83 = __shfl_sync(0xFFFFFFFF, malr, 18);
                    ob[2] = ob[2] * _shfl_sync_83;
                    float _shfl_sync_84 = __shfl_sync(0xFFFFFFFF, malr, 19);
                    ob[3] = ob[3] * _shfl_sync_84;
                    float _shfl_sync_85 = __shfl_sync(0xFFFFFFFF, malr, 20);
                    ob[4] = ob[4] * _shfl_sync_85;
                    float _shfl_sync_86 = __shfl_sync(0xFFFFFFFF, malr, 21);
                    ob[5] = ob[5] * _shfl_sync_86;
                    float _shfl_sync_87 = __shfl_sync(0xFFFFFFFF, malr, 22);
                    ob[6] = ob[6] * _shfl_sync_87;
                    float _shfl_sync_88 = __shfl_sync(0xFFFFFFFF, malr, 23);
                    ob[7] = ob[7] * _shfl_sync_88;
                    float _shfl_sync_89 = __shfl_sync(0xFFFFFFFF, malr, 24);
                    ob[8] = ob[8] * _shfl_sync_89;
                    float _shfl_sync_90 = __shfl_sync(0xFFFFFFFF, malr, 25);
                    ob[9] = ob[9] * _shfl_sync_90;
                    float _shfl_sync_91 = __shfl_sync(0xFFFFFFFF, malr, 26);
                    ob[10] = ob[10] * _shfl_sync_91;
                    float _shfl_sync_92 = __shfl_sync(0xFFFFFFFF, malr, 27);
                    ob[11] = ob[11] * _shfl_sync_92;
                    float _shfl_sync_93 = __shfl_sync(0xFFFFFFFF, malr, 28);
                    ob[12] = ob[12] * _shfl_sync_93;
                    float _shfl_sync_94 = __shfl_sync(0xFFFFFFFF, malr, 29);
                    ob[13] = ob[13] * _shfl_sync_94;
                    float _shfl_sync_95 = __shfl_sync(0xFFFFFFFF, malr, 30);
                    ob[14] = ob[14] * _shfl_sync_95;
                    float _shfl_sync_96 = __shfl_sync(0xFFFFFFFF, malr, 31);
                    ob[15] = ob[15] * _shfl_sync_96;
                    tmem_st_x16_f32((unsigned int)tmem_o + trow + 48, ob);
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                }
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(p_full_addr + (pc) * 8);
                pc += 1;
                if (pc == 3) { pc = 0; _phase_p_free ^= 1; }
            }
            if (w == 0) {
                sRef[lane_1] = myref;
            }
            bool upper_0 = (lane_1 & 16) != 0;
            float lsend_0 = ((upper_0) ? lsum[0] : lsum[16]);
            float lkeep_0 = ((upper_0) ? lsum[16] : lsum[0]);
            float _shfl_xor_sync_97 = __shfl_xor_sync(0xFFFFFFFF, lsend_0, 16);
            lsum[0] = lkeep_0 + _shfl_xor_sync_97;
            float lsend_1 = ((upper_0) ? lsum[1] : lsum[17]);
            float lkeep_1 = ((upper_0) ? lsum[17] : lsum[1]);
            float _shfl_xor_sync_98 = __shfl_xor_sync(0xFFFFFFFF, lsend_1, 16);
            lsum[1] = lkeep_1 + _shfl_xor_sync_98;
            float lsend_2 = ((upper_0) ? lsum[2] : lsum[18]);
            float lkeep_2 = ((upper_0) ? lsum[18] : lsum[2]);
            float _shfl_xor_sync_99 = __shfl_xor_sync(0xFFFFFFFF, lsend_2, 16);
            lsum[2] = lkeep_2 + _shfl_xor_sync_99;
            float lsend_3 = ((upper_0) ? lsum[3] : lsum[19]);
            float lkeep_3 = ((upper_0) ? lsum[19] : lsum[3]);
            float _shfl_xor_sync_100 = __shfl_xor_sync(0xFFFFFFFF, lsend_3, 16);
            lsum[3] = lkeep_3 + _shfl_xor_sync_100;
            float lsend_4 = ((upper_0) ? lsum[4] : lsum[20]);
            float lkeep_4 = ((upper_0) ? lsum[20] : lsum[4]);
            float _shfl_xor_sync_101 = __shfl_xor_sync(0xFFFFFFFF, lsend_4, 16);
            lsum[4] = lkeep_4 + _shfl_xor_sync_101;
            float lsend_5 = ((upper_0) ? lsum[5] : lsum[21]);
            float lkeep_5 = ((upper_0) ? lsum[21] : lsum[5]);
            float _shfl_xor_sync_102 = __shfl_xor_sync(0xFFFFFFFF, lsend_5, 16);
            lsum[5] = lkeep_5 + _shfl_xor_sync_102;
            float lsend_6 = ((upper_0) ? lsum[6] : lsum[22]);
            float lkeep_6 = ((upper_0) ? lsum[22] : lsum[6]);
            float _shfl_xor_sync_103 = __shfl_xor_sync(0xFFFFFFFF, lsend_6, 16);
            lsum[6] = lkeep_6 + _shfl_xor_sync_103;
            float lsend_7 = ((upper_0) ? lsum[7] : lsum[23]);
            float lkeep_7 = ((upper_0) ? lsum[23] : lsum[7]);
            float _shfl_xor_sync_104 = __shfl_xor_sync(0xFFFFFFFF, lsend_7, 16);
            lsum[7] = lkeep_7 + _shfl_xor_sync_104;
            float lsend_8 = ((upper_0) ? lsum[8] : lsum[24]);
            float lkeep_8 = ((upper_0) ? lsum[24] : lsum[8]);
            float _shfl_xor_sync_105 = __shfl_xor_sync(0xFFFFFFFF, lsend_8, 16);
            lsum[8] = lkeep_8 + _shfl_xor_sync_105;
            float lsend_9 = ((upper_0) ? lsum[9] : lsum[25]);
            float lkeep_9 = ((upper_0) ? lsum[25] : lsum[9]);
            float _shfl_xor_sync_106 = __shfl_xor_sync(0xFFFFFFFF, lsend_9, 16);
            lsum[9] = lkeep_9 + _shfl_xor_sync_106;
            float lsend_10 = ((upper_0) ? lsum[10] : lsum[26]);
            float lkeep_10 = ((upper_0) ? lsum[26] : lsum[10]);
            float _shfl_xor_sync_107 = __shfl_xor_sync(0xFFFFFFFF, lsend_10, 16);
            lsum[10] = lkeep_10 + _shfl_xor_sync_107;
            float lsend_11 = ((upper_0) ? lsum[11] : lsum[27]);
            float lkeep_11 = ((upper_0) ? lsum[27] : lsum[11]);
            float _shfl_xor_sync_108 = __shfl_xor_sync(0xFFFFFFFF, lsend_11, 16);
            lsum[11] = lkeep_11 + _shfl_xor_sync_108;
            float lsend_12 = ((upper_0) ? lsum[12] : lsum[28]);
            float lkeep_12 = ((upper_0) ? lsum[28] : lsum[12]);
            float _shfl_xor_sync_109 = __shfl_xor_sync(0xFFFFFFFF, lsend_12, 16);
            lsum[12] = lkeep_12 + _shfl_xor_sync_109;
            float lsend_13 = ((upper_0) ? lsum[13] : lsum[29]);
            float lkeep_13 = ((upper_0) ? lsum[29] : lsum[13]);
            float _shfl_xor_sync_110 = __shfl_xor_sync(0xFFFFFFFF, lsend_13, 16);
            lsum[13] = lkeep_13 + _shfl_xor_sync_110;
            float lsend_14 = ((upper_0) ? lsum[14] : lsum[30]);
            float lkeep_14 = ((upper_0) ? lsum[30] : lsum[14]);
            float _shfl_xor_sync_111 = __shfl_xor_sync(0xFFFFFFFF, lsend_14, 16);
            lsum[14] = lkeep_14 + _shfl_xor_sync_111;
            float lsend_15 = ((upper_0) ? lsum[15] : lsum[31]);
            float lkeep_15 = ((upper_0) ? lsum[31] : lsum[15]);
            float _shfl_xor_sync_112 = __shfl_xor_sync(0xFFFFFFFF, lsend_15, 16);
            lsum[15] = lkeep_15 + _shfl_xor_sync_112;
            bool upper_1 = (lane_1 & 8) != 0;
            float lsend_16 = ((upper_1) ? lsum[0] : lsum[8]);
            float lkeep_16 = ((upper_1) ? lsum[8] : lsum[0]);
            float _shfl_xor_sync_113 = __shfl_xor_sync(0xFFFFFFFF, lsend_16, 8);
            lsum[0] = lkeep_16 + _shfl_xor_sync_113;
            float lsend_17 = ((upper_1) ? lsum[1] : lsum[9]);
            float lkeep_17 = ((upper_1) ? lsum[9] : lsum[1]);
            float _shfl_xor_sync_114 = __shfl_xor_sync(0xFFFFFFFF, lsend_17, 8);
            lsum[1] = lkeep_17 + _shfl_xor_sync_114;
            float lsend_18 = ((upper_1) ? lsum[2] : lsum[10]);
            float lkeep_18 = ((upper_1) ? lsum[10] : lsum[2]);
            float _shfl_xor_sync_115 = __shfl_xor_sync(0xFFFFFFFF, lsend_18, 8);
            lsum[2] = lkeep_18 + _shfl_xor_sync_115;
            float lsend_19 = ((upper_1) ? lsum[3] : lsum[11]);
            float lkeep_19 = ((upper_1) ? lsum[11] : lsum[3]);
            float _shfl_xor_sync_116 = __shfl_xor_sync(0xFFFFFFFF, lsend_19, 8);
            lsum[3] = lkeep_19 + _shfl_xor_sync_116;
            float lsend_20 = ((upper_1) ? lsum[4] : lsum[12]);
            float lkeep_20 = ((upper_1) ? lsum[12] : lsum[4]);
            float _shfl_xor_sync_117 = __shfl_xor_sync(0xFFFFFFFF, lsend_20, 8);
            lsum[4] = lkeep_20 + _shfl_xor_sync_117;
            float lsend_21 = ((upper_1) ? lsum[5] : lsum[13]);
            float lkeep_21 = ((upper_1) ? lsum[13] : lsum[5]);
            float _shfl_xor_sync_118 = __shfl_xor_sync(0xFFFFFFFF, lsend_21, 8);
            lsum[5] = lkeep_21 + _shfl_xor_sync_118;
            float lsend_22 = ((upper_1) ? lsum[6] : lsum[14]);
            float lkeep_22 = ((upper_1) ? lsum[14] : lsum[6]);
            float _shfl_xor_sync_119 = __shfl_xor_sync(0xFFFFFFFF, lsend_22, 8);
            lsum[6] = lkeep_22 + _shfl_xor_sync_119;
            float lsend_23 = ((upper_1) ? lsum[7] : lsum[15]);
            float lkeep_23 = ((upper_1) ? lsum[15] : lsum[7]);
            float _shfl_xor_sync_120 = __shfl_xor_sync(0xFFFFFFFF, lsend_23, 8);
            lsum[7] = lkeep_23 + _shfl_xor_sync_120;
            bool upper_2 = (lane_1 & 4) != 0;
            float lsend_24 = ((upper_2) ? lsum[0] : lsum[4]);
            float lkeep_24 = ((upper_2) ? lsum[4] : lsum[0]);
            float _shfl_xor_sync_121 = __shfl_xor_sync(0xFFFFFFFF, lsend_24, 4);
            lsum[0] = lkeep_24 + _shfl_xor_sync_121;
            float lsend_25 = ((upper_2) ? lsum[1] : lsum[5]);
            float lkeep_25 = ((upper_2) ? lsum[5] : lsum[1]);
            float _shfl_xor_sync_122 = __shfl_xor_sync(0xFFFFFFFF, lsend_25, 4);
            lsum[1] = lkeep_25 + _shfl_xor_sync_122;
            float lsend_26 = ((upper_2) ? lsum[2] : lsum[6]);
            float lkeep_26 = ((upper_2) ? lsum[6] : lsum[2]);
            float _shfl_xor_sync_123 = __shfl_xor_sync(0xFFFFFFFF, lsend_26, 4);
            lsum[2] = lkeep_26 + _shfl_xor_sync_123;
            float lsend_27 = ((upper_2) ? lsum[3] : lsum[7]);
            float lkeep_27 = ((upper_2) ? lsum[7] : lsum[3]);
            float _shfl_xor_sync_124 = __shfl_xor_sync(0xFFFFFFFF, lsend_27, 4);
            lsum[3] = lkeep_27 + _shfl_xor_sync_124;
            bool upper_3 = (lane_1 & 2) != 0;
            float lsend_28 = ((upper_3) ? lsum[0] : lsum[2]);
            float lkeep_28 = ((upper_3) ? lsum[2] : lsum[0]);
            float _shfl_xor_sync_125 = __shfl_xor_sync(0xFFFFFFFF, lsend_28, 2);
            lsum[0] = lkeep_28 + _shfl_xor_sync_125;
            float lsend_29 = ((upper_3) ? lsum[1] : lsum[3]);
            float lkeep_29 = ((upper_3) ? lsum[3] : lsum[1]);
            float _shfl_xor_sync_126 = __shfl_xor_sync(0xFFFFFFFF, lsend_29, 2);
            lsum[1] = lkeep_29 + _shfl_xor_sync_126;
            bool upper_4 = (lane_1 & 1) != 0;
            float lsend_30 = ((upper_4) ? lsum[0] : lsum[1]);
            float lkeep_30 = ((upper_4) ? lsum[1] : lsum[0]);
            float _shfl_xor_sync_127 = __shfl_xor_sync(0xFFFFFFFF, lsend_30, 1);
            lsum[0] = lkeep_30 + _shfl_xor_sync_127;
            sL[w * 32 + lane_1] = lsum[0];
            mbarrier_wait(p_free_addr + (((pc + 2 >= 3) ? pc + 2 - 3 : pc + 2)) * 8, _phase_p_free ^ (unsigned int)(pc + 2 >= 3));
            asm volatile("tcgen05.fence::after_thread_sync;");
            asm volatile("barrier.sync 1, 128;" ::: "memory");
            #pragma unroll
            for (int h_3 = 0; h_3 < 32; h_3++) {
                lsum[h_3] = sL[h_3] + sL[32 + h_3] + sL[64 + h_3] + sL[96 + h_3];
            }
            int d0 = w * 32 + lane_1;
            tmem_ld_x16(&ob[0], (unsigned int)tmem_o + trow);
            asm volatile("tcgen05.wait::ld.sync.aligned;");
            int dd_0 = d0;
            if (nsplit == 1) {
                long long orow_0 = (long long)(r * 32) * 256;
                out[orow_0 + (long long)dd_0] = ob[0] * (oscale / lsum[0]);
                out[orow_0 + (long long)(256 + dd_0)] = ob[1] * (oscale / lsum[1]);
                out[orow_0 + (long long)(512 + dd_0)] = ob[2] * (oscale / lsum[2]);
                out[orow_0 + (long long)(768 + dd_0)] = ob[3] * (oscale / lsum[3]);
                out[orow_0 + (long long)(1024 + dd_0)] = ob[4] * (oscale / lsum[4]);
                out[orow_0 + (long long)(1280 + dd_0)] = ob[5] * (oscale / lsum[5]);
                out[orow_0 + (long long)(1536 + dd_0)] = ob[6] * (oscale / lsum[6]);
                out[orow_0 + (long long)(1792 + dd_0)] = ob[7] * (oscale / lsum[7]);
                out[orow_0 + (long long)(2048 + dd_0)] = ob[8] * (oscale / lsum[8]);
                out[orow_0 + (long long)(2304 + dd_0)] = ob[9] * (oscale / lsum[9]);
                out[orow_0 + (long long)(2560 + dd_0)] = ob[10] * (oscale / lsum[10]);
                out[orow_0 + (long long)(2816 + dd_0)] = ob[11] * (oscale / lsum[11]);
                out[orow_0 + (long long)(3072 + dd_0)] = ob[12] * (oscale / lsum[12]);
                out[orow_0 + (long long)(3328 + dd_0)] = ob[13] * (oscale / lsum[13]);
                out[orow_0 + (long long)(3584 + dd_0)] = ob[14] * (oscale / lsum[14]);
                out[orow_0 + (long long)(3840 + dd_0)] = ob[15] * (oscale / lsum[15]);
            } else {
                long long wrow_0 = (long long)blk * 8256;
                ws[wrow_0 + (long long)dd_0] = ob[0];
                ws[wrow_0 + (long long)(256 + dd_0)] = ob[1];
                ws[wrow_0 + (long long)(512 + dd_0)] = ob[2];
                ws[wrow_0 + (long long)(768 + dd_0)] = ob[3];
                ws[wrow_0 + (long long)(1024 + dd_0)] = ob[4];
                ws[wrow_0 + (long long)(1280 + dd_0)] = ob[5];
                ws[wrow_0 + (long long)(1536 + dd_0)] = ob[6];
                ws[wrow_0 + (long long)(1792 + dd_0)] = ob[7];
                ws[wrow_0 + (long long)(2048 + dd_0)] = ob[8];
                ws[wrow_0 + (long long)(2304 + dd_0)] = ob[9];
                ws[wrow_0 + (long long)(2560 + dd_0)] = ob[10];
                ws[wrow_0 + (long long)(2816 + dd_0)] = ob[11];
                ws[wrow_0 + (long long)(3072 + dd_0)] = ob[12];
                ws[wrow_0 + (long long)(3328 + dd_0)] = ob[13];
                ws[wrow_0 + (long long)(3584 + dd_0)] = ob[14];
                ws[wrow_0 + (long long)(3840 + dd_0)] = ob[15];
            }
            tmem_ld_x16(&ob[0], (unsigned int)tmem_o + trow + 16);
            asm volatile("tcgen05.wait::ld.sync.aligned;");
            int dd_1 = d0;
            if (nsplit == 1) {
                long long orow_1 = (long long)(r * 32) * 256;
                out[orow_1 + (long long)(4096 + dd_1)] = ob[0] * (oscale / lsum[16]);
                out[orow_1 + (long long)(4352 + dd_1)] = ob[1] * (oscale / lsum[17]);
                out[orow_1 + (long long)(4608 + dd_1)] = ob[2] * (oscale / lsum[18]);
                out[orow_1 + (long long)(4864 + dd_1)] = ob[3] * (oscale / lsum[19]);
                out[orow_1 + (long long)(5120 + dd_1)] = ob[4] * (oscale / lsum[20]);
                out[orow_1 + (long long)(5376 + dd_1)] = ob[5] * (oscale / lsum[21]);
                out[orow_1 + (long long)(5632 + dd_1)] = ob[6] * (oscale / lsum[22]);
                out[orow_1 + (long long)(5888 + dd_1)] = ob[7] * (oscale / lsum[23]);
                out[orow_1 + (long long)(6144 + dd_1)] = ob[8] * (oscale / lsum[24]);
                out[orow_1 + (long long)(6400 + dd_1)] = ob[9] * (oscale / lsum[25]);
                out[orow_1 + (long long)(6656 + dd_1)] = ob[10] * (oscale / lsum[26]);
                out[orow_1 + (long long)(6912 + dd_1)] = ob[11] * (oscale / lsum[27]);
                out[orow_1 + (long long)(7168 + dd_1)] = ob[12] * (oscale / lsum[28]);
                out[orow_1 + (long long)(7424 + dd_1)] = ob[13] * (oscale / lsum[29]);
                out[orow_1 + (long long)(7680 + dd_1)] = ob[14] * (oscale / lsum[30]);
                out[orow_1 + (long long)(7936 + dd_1)] = ob[15] * (oscale / lsum[31]);
            } else {
                long long wrow_1 = (long long)blk * 8256;
                ws[wrow_1 + (long long)(4096 + dd_1)] = ob[0];
                ws[wrow_1 + (long long)(4352 + dd_1)] = ob[1];
                ws[wrow_1 + (long long)(4608 + dd_1)] = ob[2];
                ws[wrow_1 + (long long)(4864 + dd_1)] = ob[3];
                ws[wrow_1 + (long long)(5120 + dd_1)] = ob[4];
                ws[wrow_1 + (long long)(5376 + dd_1)] = ob[5];
                ws[wrow_1 + (long long)(5632 + dd_1)] = ob[6];
                ws[wrow_1 + (long long)(5888 + dd_1)] = ob[7];
                ws[wrow_1 + (long long)(6144 + dd_1)] = ob[8];
                ws[wrow_1 + (long long)(6400 + dd_1)] = ob[9];
                ws[wrow_1 + (long long)(6656 + dd_1)] = ob[10];
                ws[wrow_1 + (long long)(6912 + dd_1)] = ob[11];
                ws[wrow_1 + (long long)(7168 + dd_1)] = ob[12];
                ws[wrow_1 + (long long)(7424 + dd_1)] = ob[13];
                ws[wrow_1 + (long long)(7680 + dd_1)] = ob[14];
                ws[wrow_1 + (long long)(7936 + dd_1)] = ob[15];
            }
            tmem_ld_x16(&ob[0], (unsigned int)tmem_o + trow + 32);
            asm volatile("tcgen05.wait::ld.sync.aligned;");
            int dd_2 = d0 + 128;
            if (nsplit == 1) {
                long long orow_2 = (long long)(r * 32) * 256;
                out[orow_2 + (long long)dd_2] = ob[0] * (oscale / lsum[0]);
                out[orow_2 + (long long)(256 + dd_2)] = ob[1] * (oscale / lsum[1]);
                out[orow_2 + (long long)(512 + dd_2)] = ob[2] * (oscale / lsum[2]);
                out[orow_2 + (long long)(768 + dd_2)] = ob[3] * (oscale / lsum[3]);
                out[orow_2 + (long long)(1024 + dd_2)] = ob[4] * (oscale / lsum[4]);
                out[orow_2 + (long long)(1280 + dd_2)] = ob[5] * (oscale / lsum[5]);
                out[orow_2 + (long long)(1536 + dd_2)] = ob[6] * (oscale / lsum[6]);
                out[orow_2 + (long long)(1792 + dd_2)] = ob[7] * (oscale / lsum[7]);
                out[orow_2 + (long long)(2048 + dd_2)] = ob[8] * (oscale / lsum[8]);
                out[orow_2 + (long long)(2304 + dd_2)] = ob[9] * (oscale / lsum[9]);
                out[orow_2 + (long long)(2560 + dd_2)] = ob[10] * (oscale / lsum[10]);
                out[orow_2 + (long long)(2816 + dd_2)] = ob[11] * (oscale / lsum[11]);
                out[orow_2 + (long long)(3072 + dd_2)] = ob[12] * (oscale / lsum[12]);
                out[orow_2 + (long long)(3328 + dd_2)] = ob[13] * (oscale / lsum[13]);
                out[orow_2 + (long long)(3584 + dd_2)] = ob[14] * (oscale / lsum[14]);
                out[orow_2 + (long long)(3840 + dd_2)] = ob[15] * (oscale / lsum[15]);
            } else {
                long long wrow_2 = (long long)blk * 8256;
                ws[wrow_2 + (long long)dd_2] = ob[0];
                ws[wrow_2 + (long long)(256 + dd_2)] = ob[1];
                ws[wrow_2 + (long long)(512 + dd_2)] = ob[2];
                ws[wrow_2 + (long long)(768 + dd_2)] = ob[3];
                ws[wrow_2 + (long long)(1024 + dd_2)] = ob[4];
                ws[wrow_2 + (long long)(1280 + dd_2)] = ob[5];
                ws[wrow_2 + (long long)(1536 + dd_2)] = ob[6];
                ws[wrow_2 + (long long)(1792 + dd_2)] = ob[7];
                ws[wrow_2 + (long long)(2048 + dd_2)] = ob[8];
                ws[wrow_2 + (long long)(2304 + dd_2)] = ob[9];
                ws[wrow_2 + (long long)(2560 + dd_2)] = ob[10];
                ws[wrow_2 + (long long)(2816 + dd_2)] = ob[11];
                ws[wrow_2 + (long long)(3072 + dd_2)] = ob[12];
                ws[wrow_2 + (long long)(3328 + dd_2)] = ob[13];
                ws[wrow_2 + (long long)(3584 + dd_2)] = ob[14];
                ws[wrow_2 + (long long)(3840 + dd_2)] = ob[15];
            }
            tmem_ld_x16(&ob[0], (unsigned int)tmem_o + trow + 48);
            asm volatile("tcgen05.wait::ld.sync.aligned;");
            int dd_3 = d0 + 128;
            if (nsplit == 1) {
                long long orow_3 = (long long)(r * 32) * 256;
                out[orow_3 + (long long)(4096 + dd_3)] = ob[0] * (oscale / lsum[16]);
                out[orow_3 + (long long)(4352 + dd_3)] = ob[1] * (oscale / lsum[17]);
                out[orow_3 + (long long)(4608 + dd_3)] = ob[2] * (oscale / lsum[18]);
                out[orow_3 + (long long)(4864 + dd_3)] = ob[3] * (oscale / lsum[19]);
                out[orow_3 + (long long)(5120 + dd_3)] = ob[4] * (oscale / lsum[20]);
                out[orow_3 + (long long)(5376 + dd_3)] = ob[5] * (oscale / lsum[21]);
                out[orow_3 + (long long)(5632 + dd_3)] = ob[6] * (oscale / lsum[22]);
                out[orow_3 + (long long)(5888 + dd_3)] = ob[7] * (oscale / lsum[23]);
                out[orow_3 + (long long)(6144 + dd_3)] = ob[8] * (oscale / lsum[24]);
                out[orow_3 + (long long)(6400 + dd_3)] = ob[9] * (oscale / lsum[25]);
                out[orow_3 + (long long)(6656 + dd_3)] = ob[10] * (oscale / lsum[26]);
                out[orow_3 + (long long)(6912 + dd_3)] = ob[11] * (oscale / lsum[27]);
                out[orow_3 + (long long)(7168 + dd_3)] = ob[12] * (oscale / lsum[28]);
                out[orow_3 + (long long)(7424 + dd_3)] = ob[13] * (oscale / lsum[29]);
                out[orow_3 + (long long)(7680 + dd_3)] = ob[14] * (oscale / lsum[30]);
                out[orow_3 + (long long)(7936 + dd_3)] = ob[15] * (oscale / lsum[31]);
            } else {
                long long wrow_3 = (long long)blk * 8256;
                ws[wrow_3 + (long long)(4096 + dd_3)] = ob[0];
                ws[wrow_3 + (long long)(4352 + dd_3)] = ob[1];
                ws[wrow_3 + (long long)(4608 + dd_3)] = ob[2];
                ws[wrow_3 + (long long)(4864 + dd_3)] = ob[3];
                ws[wrow_3 + (long long)(5120 + dd_3)] = ob[4];
                ws[wrow_3 + (long long)(5376 + dd_3)] = ob[5];
                ws[wrow_3 + (long long)(5632 + dd_3)] = ob[6];
                ws[wrow_3 + (long long)(5888 + dd_3)] = ob[7];
                ws[wrow_3 + (long long)(6144 + dd_3)] = ob[8];
                ws[wrow_3 + (long long)(6400 + dd_3)] = ob[9];
                ws[wrow_3 + (long long)(6656 + dd_3)] = ob[10];
                ws[wrow_3 + (long long)(6912 + dd_3)] = ob[11];
                ws[wrow_3 + (long long)(7168 + dd_3)] = ob[12];
                ws[wrow_3 + (long long)(7424 + dd_3)] = ob[13];
                ws[wrow_3 + (long long)(7680 + dd_3)] = ob[14];
                ws[wrow_3 + (long long)(7936 + dd_3)] = ob[15];
            }
            if (nsplit != 1) {
                if (w == 0) {
                    long long wrow2 = (long long)blk * 8256;
                    ws[wrow2 + (long long)(8192 + lane_1)] = sRef[lane_1];
                    ws[wrow2 + (long long)(8224 + lane_1)] = sL[lane_1] + sL[32 + lane_1] + sL[64 + lane_1] + sL[96 + lane_1];
                }
            }
            asm volatile("tcgen05.fence::before_thread_sync;");
        }
    }
    // ---- Role: kprod ----
    if (warp >= 4 && warp <= 7) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 112;");
        { // kprod_main
            int lane_2 = lane;
            int kq = warp - 4;
            int kkey = kq * 32 + lane_2;
            unsigned int trow_1 = (unsigned int)(kq * 32 << 16);
            unsigned int kraw[36];
            unsigned int kw[16];
            unsigned int kc = 0;
            unsigned int kstage = sKst_addr + 0;
            int ik_0 = kq * 32 + (lane_2 >> 3);
            int islot_0 = sSlot[ik_0];
            int isv_0 = ((islot_0 >= 0) ? islot_0 : 0);
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(kstage + (unsigned int)(ik_0 * 144 + (lane_2 & 7) * 16)), "l"(kv + ((long long)(isv_0 >> 6) * 18432 + (long long)((isv_0 & 63) * 128 + (lane_2 & 7) * 16))), "r"((unsigned int)(((islot_0 >= 0) ? 16 : 0))));
            int ik_1 = kq * 32 + 4 + (lane_2 >> 3);
            int islot_1 = sSlot[ik_1];
            int isv_1 = ((islot_1 >= 0) ? islot_1 : 0);
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(kstage + (unsigned int)(ik_1 * 144 + (lane_2 & 7) * 16)), "l"(kv + ((long long)(isv_1 >> 6) * 18432 + (long long)((isv_1 & 63) * 128 + (lane_2 & 7) * 16))), "r"((unsigned int)(((islot_1 >= 0) ? 16 : 0))));
            int ik_2 = kq * 32 + 8 + (lane_2 >> 3);
            int islot_2 = sSlot[ik_2];
            int isv_2 = ((islot_2 >= 0) ? islot_2 : 0);
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(kstage + (unsigned int)(ik_2 * 144 + (lane_2 & 7) * 16)), "l"(kv + ((long long)(isv_2 >> 6) * 18432 + (long long)((isv_2 & 63) * 128 + (lane_2 & 7) * 16))), "r"((unsigned int)(((islot_2 >= 0) ? 16 : 0))));
            int ik_3 = kq * 32 + 12 + (lane_2 >> 3);
            int islot_3 = sSlot[ik_3];
            int isv_3 = ((islot_3 >= 0) ? islot_3 : 0);
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(kstage + (unsigned int)(ik_3 * 144 + (lane_2 & 7) * 16)), "l"(kv + ((long long)(isv_3 >> 6) * 18432 + (long long)((isv_3 & 63) * 128 + (lane_2 & 7) * 16))), "r"((unsigned int)(((islot_3 >= 0) ? 16 : 0))));
            int ik_4 = kq * 32 + 16 + (lane_2 >> 3);
            int islot_4 = sSlot[ik_4];
            int isv_4 = ((islot_4 >= 0) ? islot_4 : 0);
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(kstage + (unsigned int)(ik_4 * 144 + (lane_2 & 7) * 16)), "l"(kv + ((long long)(isv_4 >> 6) * 18432 + (long long)((isv_4 & 63) * 128 + (lane_2 & 7) * 16))), "r"((unsigned int)(((islot_4 >= 0) ? 16 : 0))));
            int ik_5 = kq * 32 + 20 + (lane_2 >> 3);
            int islot_5 = sSlot[ik_5];
            int isv_5 = ((islot_5 >= 0) ? islot_5 : 0);
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(kstage + (unsigned int)(ik_5 * 144 + (lane_2 & 7) * 16)), "l"(kv + ((long long)(isv_5 >> 6) * 18432 + (long long)((isv_5 & 63) * 128 + (lane_2 & 7) * 16))), "r"((unsigned int)(((islot_5 >= 0) ? 16 : 0))));
            int ik_6 = kq * 32 + 24 + (lane_2 >> 3);
            int islot_6 = sSlot[ik_6];
            int isv_6 = ((islot_6 >= 0) ? islot_6 : 0);
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(kstage + (unsigned int)(ik_6 * 144 + (lane_2 & 7) * 16)), "l"(kv + ((long long)(isv_6 >> 6) * 18432 + (long long)((isv_6 & 63) * 128 + (lane_2 & 7) * 16))), "r"((unsigned int)(((islot_6 >= 0) ? 16 : 0))));
            int ik_7 = kq * 32 + 28 + (lane_2 >> 3);
            int islot_7 = sSlot[ik_7];
            int isv_7 = ((islot_7 >= 0) ? islot_7 : 0);
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(kstage + (unsigned int)(ik_7 * 144 + (lane_2 & 7) * 16)), "l"(kv + ((long long)(isv_7 >> 6) * 18432 + (long long)((isv_7 & 63) * 128 + (lane_2 & 7) * 16))), "r"((unsigned int)(((islot_7 >= 0) ? 16 : 0))));
            int sslot = sSlot[kkey];
            int ssv = ((sslot >= 0) ? sslot : 0);
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(kstage + (unsigned int)(kkey * 144 + 128)), "l"(kv + ((long long)(ssv >> 6) * 18432 + (long long)(8192 + (ssv & 63) * 16))), "r"((unsigned int)(((sslot >= 0) ? 16 : 0))));
            asm volatile("cp.async.commit_group;");
            if (tiles > 1) {
                unsigned int kstage_0 = sKst_addr + 18432;
                int ik_8 = kq * 32 + (lane_2 >> 3);
                int islot_8 = sSlot[128 + ik_8];
                int isv_8 = ((islot_8 >= 0) ? islot_8 : 0);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(kstage_0 + (unsigned int)(ik_8 * 144 + (lane_2 & 7) * 16)), "l"(kv + ((long long)(isv_8 >> 6) * 18432 + (long long)((isv_8 & 63) * 128 + (lane_2 & 7) * 16))), "r"((unsigned int)(((islot_8 >= 0) ? 16 : 0))));
                int ik_9 = kq * 32 + 4 + (lane_2 >> 3);
                int islot_9 = sSlot[128 + ik_9];
                int isv_9 = ((islot_9 >= 0) ? islot_9 : 0);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(kstage_0 + (unsigned int)(ik_9 * 144 + (lane_2 & 7) * 16)), "l"(kv + ((long long)(isv_9 >> 6) * 18432 + (long long)((isv_9 & 63) * 128 + (lane_2 & 7) * 16))), "r"((unsigned int)(((islot_9 >= 0) ? 16 : 0))));
                int ik_10 = kq * 32 + 8 + (lane_2 >> 3);
                int islot_10 = sSlot[128 + ik_10];
                int isv_10 = ((islot_10 >= 0) ? islot_10 : 0);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(kstage_0 + (unsigned int)(ik_10 * 144 + (lane_2 & 7) * 16)), "l"(kv + ((long long)(isv_10 >> 6) * 18432 + (long long)((isv_10 & 63) * 128 + (lane_2 & 7) * 16))), "r"((unsigned int)(((islot_10 >= 0) ? 16 : 0))));
                int ik_11 = kq * 32 + 12 + (lane_2 >> 3);
                int islot_11 = sSlot[128 + ik_11];
                int isv_11 = ((islot_11 >= 0) ? islot_11 : 0);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(kstage_0 + (unsigned int)(ik_11 * 144 + (lane_2 & 7) * 16)), "l"(kv + ((long long)(isv_11 >> 6) * 18432 + (long long)((isv_11 & 63) * 128 + (lane_2 & 7) * 16))), "r"((unsigned int)(((islot_11 >= 0) ? 16 : 0))));
                int ik_12 = kq * 32 + 16 + (lane_2 >> 3);
                int islot_12 = sSlot[128 + ik_12];
                int isv_12 = ((islot_12 >= 0) ? islot_12 : 0);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(kstage_0 + (unsigned int)(ik_12 * 144 + (lane_2 & 7) * 16)), "l"(kv + ((long long)(isv_12 >> 6) * 18432 + (long long)((isv_12 & 63) * 128 + (lane_2 & 7) * 16))), "r"((unsigned int)(((islot_12 >= 0) ? 16 : 0))));
                int ik_13 = kq * 32 + 20 + (lane_2 >> 3);
                int islot_13 = sSlot[128 + ik_13];
                int isv_13 = ((islot_13 >= 0) ? islot_13 : 0);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(kstage_0 + (unsigned int)(ik_13 * 144 + (lane_2 & 7) * 16)), "l"(kv + ((long long)(isv_13 >> 6) * 18432 + (long long)((isv_13 & 63) * 128 + (lane_2 & 7) * 16))), "r"((unsigned int)(((islot_13 >= 0) ? 16 : 0))));
                int ik_14 = kq * 32 + 24 + (lane_2 >> 3);
                int islot_14 = sSlot[128 + ik_14];
                int isv_14 = ((islot_14 >= 0) ? islot_14 : 0);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(kstage_0 + (unsigned int)(ik_14 * 144 + (lane_2 & 7) * 16)), "l"(kv + ((long long)(isv_14 >> 6) * 18432 + (long long)((isv_14 & 63) * 128 + (lane_2 & 7) * 16))), "r"((unsigned int)(((islot_14 >= 0) ? 16 : 0))));
                int ik_15 = kq * 32 + 28 + (lane_2 >> 3);
                int islot_15 = sSlot[128 + ik_15];
                int isv_15 = ((islot_15 >= 0) ? islot_15 : 0);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(kstage_0 + (unsigned int)(ik_15 * 144 + (lane_2 & 7) * 16)), "l"(kv + ((long long)(isv_15 >> 6) * 18432 + (long long)((isv_15 & 63) * 128 + (lane_2 & 7) * 16))), "r"((unsigned int)(((islot_15 >= 0) ? 16 : 0))));
                int sslot_0 = sSlot[128 + kkey];
                int ssv_0 = ((sslot_0 >= 0) ? sslot_0 : 0);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(kstage_0 + (unsigned int)(kkey * 144 + 128)), "l"(kv + ((long long)(ssv_0 >> 6) * 18432 + (long long)(8192 + (ssv_0 & 63) * 16))), "r"((unsigned int)(((sslot_0 >= 0) ? 16 : 0))));
                asm volatile("cp.async.commit_group;");
            }
            unsigned int _phase_k_free = 1;
            for (int t_1 = 0; t_1 < tiles; t_1++) {
                if (t_1 + 1 < tiles) {
                    asm volatile("cp.async.wait_group 1;");
                } else {
                    asm volatile("cp.async.wait_group 0;");
                }
                __syncwarp();
                unsigned int krd = sKst_addr + (unsigned int)((t_1 & 1) * 18432 + kkey * 144);
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&kraw[0])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(0) + 3]))
                    : "r"(krd + 0));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&kraw[4])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(4) + 3]))
                    : "r"(krd + 16));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&kraw[8])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(8) + 3]))
                    : "r"(krd + 32));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&kraw[12])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(12) + 3]))
                    : "r"(krd + 48));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&kraw[16])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(16) + 3]))
                    : "r"(krd + 64));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&kraw[20])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(20) + 3]))
                    : "r"(krd + 80));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&kraw[24])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(24) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(24) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(24) + 3]))
                    : "r"(krd + 96));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&kraw[28])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(28) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(28) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(28) + 3]))
                    : "r"(krd + 112));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&kraw[32])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(32) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(32) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(32) + 3]))
                    : "r"(krd + 128));
                __syncwarp();
                if (t_1 + 2 < tiles) {
                    unsigned int kstage_1 = sKst_addr + (unsigned int)((t_1 + 2 & 1) * 18432);
                    int ik_16 = kq * 32 + (lane_2 >> 3);
                    int islot_16 = sSlot[(t_1 + 2) * 128 + ik_16];
                    int isv_16 = ((islot_16 >= 0) ? islot_16 : 0);
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(kstage_1 + (unsigned int)(ik_16 * 144 + (lane_2 & 7) * 16)), "l"(kv + ((long long)(isv_16 >> 6) * 18432 + (long long)((isv_16 & 63) * 128 + (lane_2 & 7) * 16))), "r"((unsigned int)(((islot_16 >= 0) ? 16 : 0))));
                    int ik_17 = kq * 32 + 4 + (lane_2 >> 3);
                    int islot_17 = sSlot[(t_1 + 2) * 128 + ik_17];
                    int isv_17 = ((islot_17 >= 0) ? islot_17 : 0);
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(kstage_1 + (unsigned int)(ik_17 * 144 + (lane_2 & 7) * 16)), "l"(kv + ((long long)(isv_17 >> 6) * 18432 + (long long)((isv_17 & 63) * 128 + (lane_2 & 7) * 16))), "r"((unsigned int)(((islot_17 >= 0) ? 16 : 0))));
                    int ik_18 = kq * 32 + 8 + (lane_2 >> 3);
                    int islot_18 = sSlot[(t_1 + 2) * 128 + ik_18];
                    int isv_18 = ((islot_18 >= 0) ? islot_18 : 0);
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(kstage_1 + (unsigned int)(ik_18 * 144 + (lane_2 & 7) * 16)), "l"(kv + ((long long)(isv_18 >> 6) * 18432 + (long long)((isv_18 & 63) * 128 + (lane_2 & 7) * 16))), "r"((unsigned int)(((islot_18 >= 0) ? 16 : 0))));
                    int ik_19 = kq * 32 + 12 + (lane_2 >> 3);
                    int islot_19 = sSlot[(t_1 + 2) * 128 + ik_19];
                    int isv_19 = ((islot_19 >= 0) ? islot_19 : 0);
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(kstage_1 + (unsigned int)(ik_19 * 144 + (lane_2 & 7) * 16)), "l"(kv + ((long long)(isv_19 >> 6) * 18432 + (long long)((isv_19 & 63) * 128 + (lane_2 & 7) * 16))), "r"((unsigned int)(((islot_19 >= 0) ? 16 : 0))));
                    int ik_20 = kq * 32 + 16 + (lane_2 >> 3);
                    int islot_20 = sSlot[(t_1 + 2) * 128 + ik_20];
                    int isv_20 = ((islot_20 >= 0) ? islot_20 : 0);
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(kstage_1 + (unsigned int)(ik_20 * 144 + (lane_2 & 7) * 16)), "l"(kv + ((long long)(isv_20 >> 6) * 18432 + (long long)((isv_20 & 63) * 128 + (lane_2 & 7) * 16))), "r"((unsigned int)(((islot_20 >= 0) ? 16 : 0))));
                    int ik_21 = kq * 32 + 20 + (lane_2 >> 3);
                    int islot_21 = sSlot[(t_1 + 2) * 128 + ik_21];
                    int isv_21 = ((islot_21 >= 0) ? islot_21 : 0);
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(kstage_1 + (unsigned int)(ik_21 * 144 + (lane_2 & 7) * 16)), "l"(kv + ((long long)(isv_21 >> 6) * 18432 + (long long)((isv_21 & 63) * 128 + (lane_2 & 7) * 16))), "r"((unsigned int)(((islot_21 >= 0) ? 16 : 0))));
                    int ik_22 = kq * 32 + 24 + (lane_2 >> 3);
                    int islot_22 = sSlot[(t_1 + 2) * 128 + ik_22];
                    int isv_22 = ((islot_22 >= 0) ? islot_22 : 0);
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(kstage_1 + (unsigned int)(ik_22 * 144 + (lane_2 & 7) * 16)), "l"(kv + ((long long)(isv_22 >> 6) * 18432 + (long long)((isv_22 & 63) * 128 + (lane_2 & 7) * 16))), "r"((unsigned int)(((islot_22 >= 0) ? 16 : 0))));
                    int ik_23 = kq * 32 + 28 + (lane_2 >> 3);
                    int islot_23 = sSlot[(t_1 + 2) * 128 + ik_23];
                    int isv_23 = ((islot_23 >= 0) ? islot_23 : 0);
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(kstage_1 + (unsigned int)(ik_23 * 144 + (lane_2 & 7) * 16)), "l"(kv + ((long long)(isv_23 >> 6) * 18432 + (long long)((isv_23 & 63) * 128 + (lane_2 & 7) * 16))), "r"((unsigned int)(((islot_23 >= 0) ? 16 : 0))));
                    int sslot_1 = sSlot[(t_1 + 2) * 128 + kkey];
                    int ssv_1 = ((sslot_1 >= 0) ? sslot_1 : 0);
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(kstage_1 + (unsigned int)(kkey * 144 + 128)), "l"(kv + ((long long)(ssv_1 >> 6) * 18432 + (long long)(8192 + (ssv_1 & 63) * 16))), "r"((unsigned int)(((sslot_1 >= 0) ? 16 : 0))));
                    asm volatile("cp.async.commit_group;");
                }
                mbarrier_wait(k_free_addr + (kc) * 8, _phase_k_free);
                asm volatile("tcgen05.fence::after_thread_sync;");
                if (__any_sync(0xFFFFFFFF, sSlot[t_1 * 128 + kkey] >= 0)) {
                uint32_t gs_0;
                asm("prmt.b32 %0, %1, %2, 0x0000;" : "=r"(gs_0) : "r"(kraw[32]), "r"(0));
                uint32_t gs_0_lo, gs_0_hi, gs_0_sg;
                fp4_table(gs_0, gs_0_lo, gs_0_hi, gs_0_sg);
                uint32_t kq4_0, kq4_1;
                fp4_select(kraw[0], gs_0_lo, gs_0_hi, gs_0_sg, kq4_0, kq4_1);
                kw[0] = kq4_0;
                kw[1] = kq4_1;
                uint32_t kq4_2, kq4_3;
                fp4_select(kraw[1], gs_0_lo, gs_0_hi, gs_0_sg, kq4_2, kq4_3);
                kw[2] = kq4_2;
                kw[3] = kq4_3;
                uint32_t gs_1;
                asm("prmt.b32 %0, %1, %2, 0x1111;" : "=r"(gs_1) : "r"(kraw[32]), "r"(0));
                uint32_t gs_1_lo, gs_1_hi, gs_1_sg;
                fp4_table(gs_1, gs_1_lo, gs_1_hi, gs_1_sg);
                uint32_t kq4_4, kq4_5;
                fp4_select(kraw[2], gs_1_lo, gs_1_hi, gs_1_sg, kq4_4, kq4_5);
                kw[4] = kq4_4;
                kw[5] = kq4_5;
                uint32_t kq4_6, kq4_7;
                fp4_select(kraw[3], gs_1_lo, gs_1_hi, gs_1_sg, kq4_6, kq4_7);
                kw[6] = kq4_6;
                kw[7] = kq4_7;
                uint32_t gs_2;
                asm("prmt.b32 %0, %1, %2, 0x2222;" : "=r"(gs_2) : "r"(kraw[32]), "r"(0));
                uint32_t gs_2_lo, gs_2_hi, gs_2_sg;
                fp4_table(gs_2, gs_2_lo, gs_2_hi, gs_2_sg);
                uint32_t kq4_8, kq4_9;
                fp4_select(kraw[4], gs_2_lo, gs_2_hi, gs_2_sg, kq4_8, kq4_9);
                kw[8] = kq4_8;
                kw[9] = kq4_9;
                uint32_t kq4_10, kq4_11;
                fp4_select(kraw[5], gs_2_lo, gs_2_hi, gs_2_sg, kq4_10, kq4_11);
                kw[10] = kq4_10;
                kw[11] = kq4_11;
                uint32_t gs_3;
                asm("prmt.b32 %0, %1, %2, 0x3333;" : "=r"(gs_3) : "r"(kraw[32]), "r"(0));
                uint32_t gs_3_lo, gs_3_hi, gs_3_sg;
                fp4_table(gs_3, gs_3_lo, gs_3_hi, gs_3_sg);
                uint32_t kq4_12, kq4_13;
                fp4_select(kraw[6], gs_3_lo, gs_3_hi, gs_3_sg, kq4_12, kq4_13);
                kw[12] = kq4_12;
                kw[13] = kq4_13;
                uint32_t kq4_14, kq4_15;
                fp4_select(kraw[7], gs_3_lo, gs_3_hi, gs_3_sg, kq4_14, kq4_15);
                kw[14] = kq4_14;
                kw[15] = kq4_15;
                asm volatile(
                    "tcgen05.st.sync.aligned.32x32b.x16.b32"
                    " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                    :: "r"((unsigned int)tmem_k + kc * 64 + trow_1), "r"(kw[0]), "r"(kw[1]), "r"(kw[2]), "r"(kw[3]), "r"(kw[4]), "r"(kw[5]), "r"(kw[6]), "r"(kw[7]), "r"(kw[8]), "r"(kw[9]), "r"(kw[10]), "r"(kw[11]), "r"(kw[12]), "r"(kw[13]), "r"(kw[14]), "r"(kw[15]));
                uint32_t gs_4;
                asm("prmt.b32 %0, %1, %2, 0x0000;" : "=r"(gs_4) : "r"(kraw[33]), "r"(0));
                uint32_t gs_4_lo, gs_4_hi, gs_4_sg;
                fp4_table(gs_4, gs_4_lo, gs_4_hi, gs_4_sg);
                uint32_t kq4_16, kq4_17;
                fp4_select(kraw[8], gs_4_lo, gs_4_hi, gs_4_sg, kq4_16, kq4_17);
                kw[0] = kq4_16;
                kw[1] = kq4_17;
                uint32_t kq4_18, kq4_19;
                fp4_select(kraw[9], gs_4_lo, gs_4_hi, gs_4_sg, kq4_18, kq4_19);
                kw[2] = kq4_18;
                kw[3] = kq4_19;
                uint32_t gs_5;
                asm("prmt.b32 %0, %1, %2, 0x1111;" : "=r"(gs_5) : "r"(kraw[33]), "r"(0));
                uint32_t gs_5_lo, gs_5_hi, gs_5_sg;
                fp4_table(gs_5, gs_5_lo, gs_5_hi, gs_5_sg);
                uint32_t kq4_20, kq4_21;
                fp4_select(kraw[10], gs_5_lo, gs_5_hi, gs_5_sg, kq4_20, kq4_21);
                kw[4] = kq4_20;
                kw[5] = kq4_21;
                uint32_t kq4_22, kq4_23;
                fp4_select(kraw[11], gs_5_lo, gs_5_hi, gs_5_sg, kq4_22, kq4_23);
                kw[6] = kq4_22;
                kw[7] = kq4_23;
                uint32_t gs_6;
                asm("prmt.b32 %0, %1, %2, 0x2222;" : "=r"(gs_6) : "r"(kraw[33]), "r"(0));
                uint32_t gs_6_lo, gs_6_hi, gs_6_sg;
                fp4_table(gs_6, gs_6_lo, gs_6_hi, gs_6_sg);
                uint32_t kq4_24, kq4_25;
                fp4_select(kraw[12], gs_6_lo, gs_6_hi, gs_6_sg, kq4_24, kq4_25);
                kw[8] = kq4_24;
                kw[9] = kq4_25;
                uint32_t kq4_26, kq4_27;
                fp4_select(kraw[13], gs_6_lo, gs_6_hi, gs_6_sg, kq4_26, kq4_27);
                kw[10] = kq4_26;
                kw[11] = kq4_27;
                uint32_t gs_7;
                asm("prmt.b32 %0, %1, %2, 0x3333;" : "=r"(gs_7) : "r"(kraw[33]), "r"(0));
                uint32_t gs_7_lo, gs_7_hi, gs_7_sg;
                fp4_table(gs_7, gs_7_lo, gs_7_hi, gs_7_sg);
                uint32_t kq4_28, kq4_29;
                fp4_select(kraw[14], gs_7_lo, gs_7_hi, gs_7_sg, kq4_28, kq4_29);
                kw[12] = kq4_28;
                kw[13] = kq4_29;
                uint32_t kq4_30, kq4_31;
                fp4_select(kraw[15], gs_7_lo, gs_7_hi, gs_7_sg, kq4_30, kq4_31);
                kw[14] = kq4_30;
                kw[15] = kq4_31;
                asm volatile(
                    "tcgen05.st.sync.aligned.32x32b.x16.b32"
                    " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                    :: "r"((unsigned int)tmem_k + kc * 64 + trow_1 + 16), "r"(kw[0]), "r"(kw[1]), "r"(kw[2]), "r"(kw[3]), "r"(kw[4]), "r"(kw[5]), "r"(kw[6]), "r"(kw[7]), "r"(kw[8]), "r"(kw[9]), "r"(kw[10]), "r"(kw[11]), "r"(kw[12]), "r"(kw[13]), "r"(kw[14]), "r"(kw[15]));
                uint32_t gs_8;
                asm("prmt.b32 %0, %1, %2, 0x0000;" : "=r"(gs_8) : "r"(kraw[34]), "r"(0));
                uint32_t gs_8_lo, gs_8_hi, gs_8_sg;
                fp4_table(gs_8, gs_8_lo, gs_8_hi, gs_8_sg);
                uint32_t kq4_32, kq4_33;
                fp4_select(kraw[16], gs_8_lo, gs_8_hi, gs_8_sg, kq4_32, kq4_33);
                kw[0] = kq4_32;
                kw[1] = kq4_33;
                uint32_t kq4_34, kq4_35;
                fp4_select(kraw[17], gs_8_lo, gs_8_hi, gs_8_sg, kq4_34, kq4_35);
                kw[2] = kq4_34;
                kw[3] = kq4_35;
                uint32_t gs_9;
                asm("prmt.b32 %0, %1, %2, 0x1111;" : "=r"(gs_9) : "r"(kraw[34]), "r"(0));
                uint32_t gs_9_lo, gs_9_hi, gs_9_sg;
                fp4_table(gs_9, gs_9_lo, gs_9_hi, gs_9_sg);
                uint32_t kq4_36, kq4_37;
                fp4_select(kraw[18], gs_9_lo, gs_9_hi, gs_9_sg, kq4_36, kq4_37);
                kw[4] = kq4_36;
                kw[5] = kq4_37;
                uint32_t kq4_38, kq4_39;
                fp4_select(kraw[19], gs_9_lo, gs_9_hi, gs_9_sg, kq4_38, kq4_39);
                kw[6] = kq4_38;
                kw[7] = kq4_39;
                uint32_t gs_10;
                asm("prmt.b32 %0, %1, %2, 0x2222;" : "=r"(gs_10) : "r"(kraw[34]), "r"(0));
                uint32_t gs_10_lo, gs_10_hi, gs_10_sg;
                fp4_table(gs_10, gs_10_lo, gs_10_hi, gs_10_sg);
                uint32_t kq4_40, kq4_41;
                fp4_select(kraw[20], gs_10_lo, gs_10_hi, gs_10_sg, kq4_40, kq4_41);
                kw[8] = kq4_40;
                kw[9] = kq4_41;
                uint32_t kq4_42, kq4_43;
                fp4_select(kraw[21], gs_10_lo, gs_10_hi, gs_10_sg, kq4_42, kq4_43);
                kw[10] = kq4_42;
                kw[11] = kq4_43;
                uint32_t gs_11;
                asm("prmt.b32 %0, %1, %2, 0x3333;" : "=r"(gs_11) : "r"(kraw[34]), "r"(0));
                uint32_t gs_11_lo, gs_11_hi, gs_11_sg;
                fp4_table(gs_11, gs_11_lo, gs_11_hi, gs_11_sg);
                uint32_t kq4_44, kq4_45;
                fp4_select(kraw[22], gs_11_lo, gs_11_hi, gs_11_sg, kq4_44, kq4_45);
                kw[12] = kq4_44;
                kw[13] = kq4_45;
                uint32_t kq4_46, kq4_47;
                fp4_select(kraw[23], gs_11_lo, gs_11_hi, gs_11_sg, kq4_46, kq4_47);
                kw[14] = kq4_46;
                kw[15] = kq4_47;
                asm volatile(
                    "tcgen05.st.sync.aligned.32x32b.x16.b32"
                    " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                    :: "r"((unsigned int)tmem_k + kc * 64 + trow_1 + 32), "r"(kw[0]), "r"(kw[1]), "r"(kw[2]), "r"(kw[3]), "r"(kw[4]), "r"(kw[5]), "r"(kw[6]), "r"(kw[7]), "r"(kw[8]), "r"(kw[9]), "r"(kw[10]), "r"(kw[11]), "r"(kw[12]), "r"(kw[13]), "r"(kw[14]), "r"(kw[15]));
                uint32_t gs_12;
                asm("prmt.b32 %0, %1, %2, 0x0000;" : "=r"(gs_12) : "r"(kraw[35]), "r"(0));
                uint32_t gs_12_lo, gs_12_hi, gs_12_sg;
                fp4_table(gs_12, gs_12_lo, gs_12_hi, gs_12_sg);
                uint32_t kq4_48, kq4_49;
                fp4_select(kraw[24], gs_12_lo, gs_12_hi, gs_12_sg, kq4_48, kq4_49);
                kw[0] = kq4_48;
                kw[1] = kq4_49;
                uint32_t kq4_50, kq4_51;
                fp4_select(kraw[25], gs_12_lo, gs_12_hi, gs_12_sg, kq4_50, kq4_51);
                kw[2] = kq4_50;
                kw[3] = kq4_51;
                uint32_t gs_13;
                asm("prmt.b32 %0, %1, %2, 0x1111;" : "=r"(gs_13) : "r"(kraw[35]), "r"(0));
                uint32_t gs_13_lo, gs_13_hi, gs_13_sg;
                fp4_table(gs_13, gs_13_lo, gs_13_hi, gs_13_sg);
                uint32_t kq4_52, kq4_53;
                fp4_select(kraw[26], gs_13_lo, gs_13_hi, gs_13_sg, kq4_52, kq4_53);
                kw[4] = kq4_52;
                kw[5] = kq4_53;
                uint32_t kq4_54, kq4_55;
                fp4_select(kraw[27], gs_13_lo, gs_13_hi, gs_13_sg, kq4_54, kq4_55);
                kw[6] = kq4_54;
                kw[7] = kq4_55;
                uint32_t gs_14;
                asm("prmt.b32 %0, %1, %2, 0x2222;" : "=r"(gs_14) : "r"(kraw[35]), "r"(0));
                uint32_t gs_14_lo, gs_14_hi, gs_14_sg;
                fp4_table(gs_14, gs_14_lo, gs_14_hi, gs_14_sg);
                uint32_t kq4_56, kq4_57;
                fp4_select(kraw[28], gs_14_lo, gs_14_hi, gs_14_sg, kq4_56, kq4_57);
                kw[8] = kq4_56;
                kw[9] = kq4_57;
                uint32_t kq4_58, kq4_59;
                fp4_select(kraw[29], gs_14_lo, gs_14_hi, gs_14_sg, kq4_58, kq4_59);
                kw[10] = kq4_58;
                kw[11] = kq4_59;
                uint32_t gs_15;
                asm("prmt.b32 %0, %1, %2, 0x3333;" : "=r"(gs_15) : "r"(kraw[35]), "r"(0));
                uint32_t gs_15_lo, gs_15_hi, gs_15_sg;
                fp4_table(gs_15, gs_15_lo, gs_15_hi, gs_15_sg);
                uint32_t kq4_60, kq4_61;
                fp4_select(kraw[30], gs_15_lo, gs_15_hi, gs_15_sg, kq4_60, kq4_61);
                kw[12] = kq4_60;
                kw[13] = kq4_61;
                uint32_t kq4_62, kq4_63;
                fp4_select(kraw[31], gs_15_lo, gs_15_hi, gs_15_sg, kq4_62, kq4_63);
                kw[14] = kq4_62;
                kw[15] = kq4_63;
                asm volatile(
                    "tcgen05.st.sync.aligned.32x32b.x16.b32"
                    " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                    :: "r"((unsigned int)tmem_k + kc * 64 + trow_1 + 48), "r"(kw[0]), "r"(kw[1]), "r"(kw[2]), "r"(kw[3]), "r"(kw[4]), "r"(kw[5]), "r"(kw[6]), "r"(kw[7]), "r"(kw[8]), "r"(kw[9]), "r"(kw[10]), "r"(kw[11]), "r"(kw[12]), "r"(kw[13]), "r"(kw[14]), "r"(kw[15]));
                } else {
                    // Every key of this warp is dead (slot -1): their scores are masked, store zeros.
                    #pragma unroll
                    for (int c = 0; c < 4; c++) {
                        asm volatile(
                            "tcgen05.st.sync.aligned.32x32b.x16.b32"
                            " [%0], {%1, %1, %1, %1, %1, %1, %1, %1, %1, %1, %1, %1, %1, %1, %1, %1};"
                            :: "r"((unsigned int)tmem_k + kc * 64 + trow_1 + c * 16), "r"(0u));
                    }
                }
                asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(k_full_addr + (kc) * 8);
                kc += 1;
                if (kc == 3) { kc = 0; _phase_k_free ^= 1; }
            }
        }
    }
    // ---- Role: vprod ----
    if (warp >= 8 && warp <= 11) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 128;");
        { // vprod_main
            int lane_3 = lane;
            int vq = warp - 8;
            int vkey = vq * 32 + lane_3;
            unsigned int vraw[48];
            unsigned int vw[4];
            unsigned int vc = 0;
            unsigned int vstg = sVst_addr + 0;
            int ik_24 = vq * 32 + (lane_3 >> 3);
            int islot_24 = sSlot[ik_24];
            int isv_24 = ((islot_24 >= 0) ? islot_24 : 0);
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(vstg + (unsigned int)(ik_24 * 208 + (lane_3 & 7) * 16)), "l"(kv + ((long long)(isv_24 >> 6) * 18432 + (long long)(9216 + (isv_24 & 63) * 128 + (lane_3 & 7) * 16))), "r"((unsigned int)(((islot_24 >= 0) ? 16 : 0))));
            int ik_25 = vq * 32 + 4 + (lane_3 >> 3);
            int islot_25 = sSlot[ik_25];
            int isv_25 = ((islot_25 >= 0) ? islot_25 : 0);
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(vstg + (unsigned int)(ik_25 * 208 + (lane_3 & 7) * 16)), "l"(kv + ((long long)(isv_25 >> 6) * 18432 + (long long)(9216 + (isv_25 & 63) * 128 + (lane_3 & 7) * 16))), "r"((unsigned int)(((islot_25 >= 0) ? 16 : 0))));
            int ik_26 = vq * 32 + 8 + (lane_3 >> 3);
            int islot_26 = sSlot[ik_26];
            int isv_26 = ((islot_26 >= 0) ? islot_26 : 0);
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(vstg + (unsigned int)(ik_26 * 208 + (lane_3 & 7) * 16)), "l"(kv + ((long long)(isv_26 >> 6) * 18432 + (long long)(9216 + (isv_26 & 63) * 128 + (lane_3 & 7) * 16))), "r"((unsigned int)(((islot_26 >= 0) ? 16 : 0))));
            int ik_27 = vq * 32 + 12 + (lane_3 >> 3);
            int islot_27 = sSlot[ik_27];
            int isv_27 = ((islot_27 >= 0) ? islot_27 : 0);
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(vstg + (unsigned int)(ik_27 * 208 + (lane_3 & 7) * 16)), "l"(kv + ((long long)(isv_27 >> 6) * 18432 + (long long)(9216 + (isv_27 & 63) * 128 + (lane_3 & 7) * 16))), "r"((unsigned int)(((islot_27 >= 0) ? 16 : 0))));
            int ik_28 = vq * 32 + 16 + (lane_3 >> 3);
            int islot_28 = sSlot[ik_28];
            int isv_28 = ((islot_28 >= 0) ? islot_28 : 0);
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(vstg + (unsigned int)(ik_28 * 208 + (lane_3 & 7) * 16)), "l"(kv + ((long long)(isv_28 >> 6) * 18432 + (long long)(9216 + (isv_28 & 63) * 128 + (lane_3 & 7) * 16))), "r"((unsigned int)(((islot_28 >= 0) ? 16 : 0))));
            int ik_29 = vq * 32 + 20 + (lane_3 >> 3);
            int islot_29 = sSlot[ik_29];
            int isv_29 = ((islot_29 >= 0) ? islot_29 : 0);
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(vstg + (unsigned int)(ik_29 * 208 + (lane_3 & 7) * 16)), "l"(kv + ((long long)(isv_29 >> 6) * 18432 + (long long)(9216 + (isv_29 & 63) * 128 + (lane_3 & 7) * 16))), "r"((unsigned int)(((islot_29 >= 0) ? 16 : 0))));
            int ik_30 = vq * 32 + 24 + (lane_3 >> 3);
            int islot_30 = sSlot[ik_30];
            int isv_30 = ((islot_30 >= 0) ? islot_30 : 0);
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(vstg + (unsigned int)(ik_30 * 208 + (lane_3 & 7) * 16)), "l"(kv + ((long long)(isv_30 >> 6) * 18432 + (long long)(9216 + (isv_30 & 63) * 128 + (lane_3 & 7) * 16))), "r"((unsigned int)(((islot_30 >= 0) ? 16 : 0))));
            int ik_31 = vq * 32 + 28 + (lane_3 >> 3);
            int islot_31 = sSlot[ik_31];
            int isv_31 = ((islot_31 >= 0) ? islot_31 : 0);
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(vstg + (unsigned int)(ik_31 * 208 + (lane_3 & 7) * 16)), "l"(kv + ((long long)(isv_31 >> 6) * 18432 + (long long)(9216 + (isv_31 & 63) * 128 + (lane_3 & 7) * 16))), "r"((unsigned int)(((islot_31 >= 0) ? 16 : 0))));
            int jk_0 = vq * 32 + (lane_3 >> 2);
            int jslot_0 = sSlot[jk_0];
            int jsv_0 = ((jslot_0 >= 0) ? jslot_0 : 0);
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(vstg + (unsigned int)(jk_0 * 208 + 128 + (lane_3 & 3) * 16)), "l"(kv + ((long long)(jsv_0 >> 6) * 18432 + (long long)(17408 + ((jsv_0 & 63) >> 2) * 64 + (lane_3 & 3) * 16))), "r"((unsigned int)(((jslot_0 >= 0) ? 16 : 0))));
            int jk_1 = vq * 32 + 8 + (lane_3 >> 2);
            int jslot_1 = sSlot[jk_1];
            int jsv_1 = ((jslot_1 >= 0) ? jslot_1 : 0);
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(vstg + (unsigned int)(jk_1 * 208 + 128 + (lane_3 & 3) * 16)), "l"(kv + ((long long)(jsv_1 >> 6) * 18432 + (long long)(17408 + ((jsv_1 & 63) >> 2) * 64 + (lane_3 & 3) * 16))), "r"((unsigned int)(((jslot_1 >= 0) ? 16 : 0))));
            int jk_2 = vq * 32 + 16 + (lane_3 >> 2);
            int jslot_2 = sSlot[jk_2];
            int jsv_2 = ((jslot_2 >= 0) ? jslot_2 : 0);
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(vstg + (unsigned int)(jk_2 * 208 + 128 + (lane_3 & 3) * 16)), "l"(kv + ((long long)(jsv_2 >> 6) * 18432 + (long long)(17408 + ((jsv_2 & 63) >> 2) * 64 + (lane_3 & 3) * 16))), "r"((unsigned int)(((jslot_2 >= 0) ? 16 : 0))));
            int jk_3 = vq * 32 + 24 + (lane_3 >> 2);
            int jslot_3 = sSlot[jk_3];
            int jsv_3 = ((jslot_3 >= 0) ? jslot_3 : 0);
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(vstg + (unsigned int)(jk_3 * 208 + 128 + (lane_3 & 3) * 16)), "l"(kv + ((long long)(jsv_3 >> 6) * 18432 + (long long)(17408 + ((jsv_3 & 63) >> 2) * 64 + (lane_3 & 3) * 16))), "r"((unsigned int)(((jslot_3 >= 0) ? 16 : 0))));
            asm volatile("cp.async.commit_group;");
            if (tiles > 1) {
                unsigned int vstg_0 = sVst_addr + 26624;
                int ik_32 = vq * 32 + (lane_3 >> 3);
                int islot_32 = sSlot[128 + ik_32];
                int isv_32 = ((islot_32 >= 0) ? islot_32 : 0);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(vstg_0 + (unsigned int)(ik_32 * 208 + (lane_3 & 7) * 16)), "l"(kv + ((long long)(isv_32 >> 6) * 18432 + (long long)(9216 + (isv_32 & 63) * 128 + (lane_3 & 7) * 16))), "r"((unsigned int)(((islot_32 >= 0) ? 16 : 0))));
                int ik_33 = vq * 32 + 4 + (lane_3 >> 3);
                int islot_33 = sSlot[128 + ik_33];
                int isv_33 = ((islot_33 >= 0) ? islot_33 : 0);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(vstg_0 + (unsigned int)(ik_33 * 208 + (lane_3 & 7) * 16)), "l"(kv + ((long long)(isv_33 >> 6) * 18432 + (long long)(9216 + (isv_33 & 63) * 128 + (lane_3 & 7) * 16))), "r"((unsigned int)(((islot_33 >= 0) ? 16 : 0))));
                int ik_34 = vq * 32 + 8 + (lane_3 >> 3);
                int islot_34 = sSlot[128 + ik_34];
                int isv_34 = ((islot_34 >= 0) ? islot_34 : 0);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(vstg_0 + (unsigned int)(ik_34 * 208 + (lane_3 & 7) * 16)), "l"(kv + ((long long)(isv_34 >> 6) * 18432 + (long long)(9216 + (isv_34 & 63) * 128 + (lane_3 & 7) * 16))), "r"((unsigned int)(((islot_34 >= 0) ? 16 : 0))));
                int ik_35 = vq * 32 + 12 + (lane_3 >> 3);
                int islot_35 = sSlot[128 + ik_35];
                int isv_35 = ((islot_35 >= 0) ? islot_35 : 0);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(vstg_0 + (unsigned int)(ik_35 * 208 + (lane_3 & 7) * 16)), "l"(kv + ((long long)(isv_35 >> 6) * 18432 + (long long)(9216 + (isv_35 & 63) * 128 + (lane_3 & 7) * 16))), "r"((unsigned int)(((islot_35 >= 0) ? 16 : 0))));
                int ik_36 = vq * 32 + 16 + (lane_3 >> 3);
                int islot_36 = sSlot[128 + ik_36];
                int isv_36 = ((islot_36 >= 0) ? islot_36 : 0);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(vstg_0 + (unsigned int)(ik_36 * 208 + (lane_3 & 7) * 16)), "l"(kv + ((long long)(isv_36 >> 6) * 18432 + (long long)(9216 + (isv_36 & 63) * 128 + (lane_3 & 7) * 16))), "r"((unsigned int)(((islot_36 >= 0) ? 16 : 0))));
                int ik_37 = vq * 32 + 20 + (lane_3 >> 3);
                int islot_37 = sSlot[128 + ik_37];
                int isv_37 = ((islot_37 >= 0) ? islot_37 : 0);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(vstg_0 + (unsigned int)(ik_37 * 208 + (lane_3 & 7) * 16)), "l"(kv + ((long long)(isv_37 >> 6) * 18432 + (long long)(9216 + (isv_37 & 63) * 128 + (lane_3 & 7) * 16))), "r"((unsigned int)(((islot_37 >= 0) ? 16 : 0))));
                int ik_38 = vq * 32 + 24 + (lane_3 >> 3);
                int islot_38 = sSlot[128 + ik_38];
                int isv_38 = ((islot_38 >= 0) ? islot_38 : 0);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(vstg_0 + (unsigned int)(ik_38 * 208 + (lane_3 & 7) * 16)), "l"(kv + ((long long)(isv_38 >> 6) * 18432 + (long long)(9216 + (isv_38 & 63) * 128 + (lane_3 & 7) * 16))), "r"((unsigned int)(((islot_38 >= 0) ? 16 : 0))));
                int ik_39 = vq * 32 + 28 + (lane_3 >> 3);
                int islot_39 = sSlot[128 + ik_39];
                int isv_39 = ((islot_39 >= 0) ? islot_39 : 0);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(vstg_0 + (unsigned int)(ik_39 * 208 + (lane_3 & 7) * 16)), "l"(kv + ((long long)(isv_39 >> 6) * 18432 + (long long)(9216 + (isv_39 & 63) * 128 + (lane_3 & 7) * 16))), "r"((unsigned int)(((islot_39 >= 0) ? 16 : 0))));
                int jk_4 = vq * 32 + (lane_3 >> 2);
                int jslot_4 = sSlot[128 + jk_4];
                int jsv_4 = ((jslot_4 >= 0) ? jslot_4 : 0);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(vstg_0 + (unsigned int)(jk_4 * 208 + 128 + (lane_3 & 3) * 16)), "l"(kv + ((long long)(jsv_4 >> 6) * 18432 + (long long)(17408 + ((jsv_4 & 63) >> 2) * 64 + (lane_3 & 3) * 16))), "r"((unsigned int)(((jslot_4 >= 0) ? 16 : 0))));
                int jk_5 = vq * 32 + 8 + (lane_3 >> 2);
                int jslot_5 = sSlot[128 + jk_5];
                int jsv_5 = ((jslot_5 >= 0) ? jslot_5 : 0);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(vstg_0 + (unsigned int)(jk_5 * 208 + 128 + (lane_3 & 3) * 16)), "l"(kv + ((long long)(jsv_5 >> 6) * 18432 + (long long)(17408 + ((jsv_5 & 63) >> 2) * 64 + (lane_3 & 3) * 16))), "r"((unsigned int)(((jslot_5 >= 0) ? 16 : 0))));
                int jk_6 = vq * 32 + 16 + (lane_3 >> 2);
                int jslot_6 = sSlot[128 + jk_6];
                int jsv_6 = ((jslot_6 >= 0) ? jslot_6 : 0);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(vstg_0 + (unsigned int)(jk_6 * 208 + 128 + (lane_3 & 3) * 16)), "l"(kv + ((long long)(jsv_6 >> 6) * 18432 + (long long)(17408 + ((jsv_6 & 63) >> 2) * 64 + (lane_3 & 3) * 16))), "r"((unsigned int)(((jslot_6 >= 0) ? 16 : 0))));
                int jk_7 = vq * 32 + 24 + (lane_3 >> 2);
                int jslot_7 = sSlot[128 + jk_7];
                int jsv_7 = ((jslot_7 >= 0) ? jslot_7 : 0);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(vstg_0 + (unsigned int)(jk_7 * 208 + 128 + (lane_3 & 3) * 16)), "l"(kv + ((long long)(jsv_7 >> 6) * 18432 + (long long)(17408 + ((jsv_7 & 63) >> 2) * 64 + (lane_3 & 3) * 16))), "r"((unsigned int)(((jslot_7 >= 0) ? 16 : 0))));
                asm volatile("cp.async.commit_group;");
            }
            unsigned int _phase_v_free = 1;
            for (int t_2 = 0; t_2 < tiles; t_2++) {
                unsigned int vtok3 = (unsigned int)(sSlot[t_2 * 128 + vkey] & 3);
                if (t_2 + 1 < tiles) {
                    asm volatile("cp.async.wait_group 1;");
                } else {
                    asm volatile("cp.async.wait_group 0;");
                }
                __syncwarp();
                unsigned int vrd = sVst_addr + (unsigned int)((t_2 & 1) * 26624 + vkey * 208);
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vraw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(0) + 3]))
                    : "r"(vrd + 0));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vraw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(4) + 3]))
                    : "r"(vrd + 16));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vraw[8])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(8) + 3]))
                    : "r"(vrd + 32));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vraw[12])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(12) + 3]))
                    : "r"(vrd + 48));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vraw[16])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(16) + 3]))
                    : "r"(vrd + 64));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vraw[20])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(20) + 3]))
                    : "r"(vrd + 80));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vraw[24])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(24) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(24) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(24) + 3]))
                    : "r"(vrd + 96));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vraw[28])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(28) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(28) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(28) + 3]))
                    : "r"(vrd + 112));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vraw[32])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(32) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(32) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(32) + 3]))
                    : "r"(vrd + 128));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vraw[36])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(36) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(36) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(36) + 3]))
                    : "r"(vrd + 144));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vraw[40])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(40) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(40) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(40) + 3]))
                    : "r"(vrd + 160));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vraw[44])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(44) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(44) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(44) + 3]))
                    : "r"(vrd + 176));
                __syncwarp();
                if (t_2 + 2 < tiles) {
                    unsigned int vstg_1 = sVst_addr + (unsigned int)((t_2 + 2 & 1) * 26624);
                    int ik_40 = vq * 32 + (lane_3 >> 3);
                    int islot_40 = sSlot[(t_2 + 2) * 128 + ik_40];
                    int isv_40 = ((islot_40 >= 0) ? islot_40 : 0);
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(vstg_1 + (unsigned int)(ik_40 * 208 + (lane_3 & 7) * 16)), "l"(kv + ((long long)(isv_40 >> 6) * 18432 + (long long)(9216 + (isv_40 & 63) * 128 + (lane_3 & 7) * 16))), "r"((unsigned int)(((islot_40 >= 0) ? 16 : 0))));
                    int ik_41 = vq * 32 + 4 + (lane_3 >> 3);
                    int islot_41 = sSlot[(t_2 + 2) * 128 + ik_41];
                    int isv_41 = ((islot_41 >= 0) ? islot_41 : 0);
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(vstg_1 + (unsigned int)(ik_41 * 208 + (lane_3 & 7) * 16)), "l"(kv + ((long long)(isv_41 >> 6) * 18432 + (long long)(9216 + (isv_41 & 63) * 128 + (lane_3 & 7) * 16))), "r"((unsigned int)(((islot_41 >= 0) ? 16 : 0))));
                    int ik_42 = vq * 32 + 8 + (lane_3 >> 3);
                    int islot_42 = sSlot[(t_2 + 2) * 128 + ik_42];
                    int isv_42 = ((islot_42 >= 0) ? islot_42 : 0);
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(vstg_1 + (unsigned int)(ik_42 * 208 + (lane_3 & 7) * 16)), "l"(kv + ((long long)(isv_42 >> 6) * 18432 + (long long)(9216 + (isv_42 & 63) * 128 + (lane_3 & 7) * 16))), "r"((unsigned int)(((islot_42 >= 0) ? 16 : 0))));
                    int ik_43 = vq * 32 + 12 + (lane_3 >> 3);
                    int islot_43 = sSlot[(t_2 + 2) * 128 + ik_43];
                    int isv_43 = ((islot_43 >= 0) ? islot_43 : 0);
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(vstg_1 + (unsigned int)(ik_43 * 208 + (lane_3 & 7) * 16)), "l"(kv + ((long long)(isv_43 >> 6) * 18432 + (long long)(9216 + (isv_43 & 63) * 128 + (lane_3 & 7) * 16))), "r"((unsigned int)(((islot_43 >= 0) ? 16 : 0))));
                    int ik_44 = vq * 32 + 16 + (lane_3 >> 3);
                    int islot_44 = sSlot[(t_2 + 2) * 128 + ik_44];
                    int isv_44 = ((islot_44 >= 0) ? islot_44 : 0);
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(vstg_1 + (unsigned int)(ik_44 * 208 + (lane_3 & 7) * 16)), "l"(kv + ((long long)(isv_44 >> 6) * 18432 + (long long)(9216 + (isv_44 & 63) * 128 + (lane_3 & 7) * 16))), "r"((unsigned int)(((islot_44 >= 0) ? 16 : 0))));
                    int ik_45 = vq * 32 + 20 + (lane_3 >> 3);
                    int islot_45 = sSlot[(t_2 + 2) * 128 + ik_45];
                    int isv_45 = ((islot_45 >= 0) ? islot_45 : 0);
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(vstg_1 + (unsigned int)(ik_45 * 208 + (lane_3 & 7) * 16)), "l"(kv + ((long long)(isv_45 >> 6) * 18432 + (long long)(9216 + (isv_45 & 63) * 128 + (lane_3 & 7) * 16))), "r"((unsigned int)(((islot_45 >= 0) ? 16 : 0))));
                    int ik_46 = vq * 32 + 24 + (lane_3 >> 3);
                    int islot_46 = sSlot[(t_2 + 2) * 128 + ik_46];
                    int isv_46 = ((islot_46 >= 0) ? islot_46 : 0);
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(vstg_1 + (unsigned int)(ik_46 * 208 + (lane_3 & 7) * 16)), "l"(kv + ((long long)(isv_46 >> 6) * 18432 + (long long)(9216 + (isv_46 & 63) * 128 + (lane_3 & 7) * 16))), "r"((unsigned int)(((islot_46 >= 0) ? 16 : 0))));
                    int ik_47 = vq * 32 + 28 + (lane_3 >> 3);
                    int islot_47 = sSlot[(t_2 + 2) * 128 + ik_47];
                    int isv_47 = ((islot_47 >= 0) ? islot_47 : 0);
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(vstg_1 + (unsigned int)(ik_47 * 208 + (lane_3 & 7) * 16)), "l"(kv + ((long long)(isv_47 >> 6) * 18432 + (long long)(9216 + (isv_47 & 63) * 128 + (lane_3 & 7) * 16))), "r"((unsigned int)(((islot_47 >= 0) ? 16 : 0))));
                    int jk_8 = vq * 32 + (lane_3 >> 2);
                    int jslot_8 = sSlot[(t_2 + 2) * 128 + jk_8];
                    int jsv_8 = ((jslot_8 >= 0) ? jslot_8 : 0);
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(vstg_1 + (unsigned int)(jk_8 * 208 + 128 + (lane_3 & 3) * 16)), "l"(kv + ((long long)(jsv_8 >> 6) * 18432 + (long long)(17408 + ((jsv_8 & 63) >> 2) * 64 + (lane_3 & 3) * 16))), "r"((unsigned int)(((jslot_8 >= 0) ? 16 : 0))));
                    int jk_9 = vq * 32 + 8 + (lane_3 >> 2);
                    int jslot_9 = sSlot[(t_2 + 2) * 128 + jk_9];
                    int jsv_9 = ((jslot_9 >= 0) ? jslot_9 : 0);
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(vstg_1 + (unsigned int)(jk_9 * 208 + 128 + (lane_3 & 3) * 16)), "l"(kv + ((long long)(jsv_9 >> 6) * 18432 + (long long)(17408 + ((jsv_9 & 63) >> 2) * 64 + (lane_3 & 3) * 16))), "r"((unsigned int)(((jslot_9 >= 0) ? 16 : 0))));
                    int jk_10 = vq * 32 + 16 + (lane_3 >> 2);
                    int jslot_10 = sSlot[(t_2 + 2) * 128 + jk_10];
                    int jsv_10 = ((jslot_10 >= 0) ? jslot_10 : 0);
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(vstg_1 + (unsigned int)(jk_10 * 208 + 128 + (lane_3 & 3) * 16)), "l"(kv + ((long long)(jsv_10 >> 6) * 18432 + (long long)(17408 + ((jsv_10 & 63) >> 2) * 64 + (lane_3 & 3) * 16))), "r"((unsigned int)(((jslot_10 >= 0) ? 16 : 0))));
                    int jk_11 = vq * 32 + 24 + (lane_3 >> 2);
                    int jslot_11 = sSlot[(t_2 + 2) * 128 + jk_11];
                    int jsv_11 = ((jslot_11 >= 0) ? jslot_11 : 0);
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(vstg_1 + (unsigned int)(jk_11 * 208 + 128 + (lane_3 & 3) * 16)), "l"(kv + ((long long)(jsv_11 >> 6) * 18432 + (long long)(17408 + ((jsv_11 & 63) >> 2) * 64 + (lane_3 & 3) * 16))), "r"((unsigned int)(((jslot_11 >= 0) ? 16 : 0))));
                    asm volatile("cp.async.commit_group;");
                }
                mbarrier_wait(v_free_addr + (vc) * 8, _phase_v_free);
                unsigned int vstage = sV_addr + vc * 32768;
                if (__any_sync(0xFFFFFFFF, sSlot[t_2 * 128 + vkey] >= 0)) {
                uint32_t gs_16;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(gs_16) : "r"(vraw[32]), "r"(0), "r"(0 + vtok3 * 4369));
                uint32_t gs_16_lo, gs_16_hi, gs_16_sg;
                fp4_table(gs_16, gs_16_lo, gs_16_hi, gs_16_sg);
                uint32_t vq4_0, vq4_1;
                fp4_select(vraw[0], gs_16_lo, gs_16_hi, gs_16_sg, vq4_0, vq4_1);
                vw[0] = vq4_0;
                vw[1] = vq4_1;
                uint32_t vq4_2, vq4_3;
                fp4_select(vraw[1], gs_16_lo, gs_16_hi, gs_16_sg, vq4_2, vq4_3);
                vw[2] = vq4_2;
                vw[3] = vq4_3;
                int ch_0 = 0 ^ vkey & 7;
                unsigned int vaddr_0 = vstage + (unsigned int)(vkey * 128 + ch_0 * 16);
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(vaddr_0), "r"(vw[0]), "r"(vw[1]), "r"(vw[2]), "r"(vw[3]));
                uint32_t gs_17;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(gs_17) : "r"(vraw[33]), "r"(0), "r"(0 + vtok3 * 4369));
                uint32_t gs_17_lo, gs_17_hi, gs_17_sg;
                fp4_table(gs_17, gs_17_lo, gs_17_hi, gs_17_sg);
                uint32_t vq4_4, vq4_5;
                fp4_select(vraw[2], gs_17_lo, gs_17_hi, gs_17_sg, vq4_4, vq4_5);
                vw[0] = vq4_4;
                vw[1] = vq4_5;
                uint32_t vq4_6, vq4_7;
                fp4_select(vraw[3], gs_17_lo, gs_17_hi, gs_17_sg, vq4_6, vq4_7);
                vw[2] = vq4_6;
                vw[3] = vq4_7;
                int ch_1 = 1 ^ vkey & 7;
                unsigned int vaddr_1 = vstage + (unsigned int)(vkey * 128 + ch_1 * 16);
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(vaddr_1), "r"(vw[0]), "r"(vw[1]), "r"(vw[2]), "r"(vw[3]));
                uint32_t gs_18;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(gs_18) : "r"(vraw[34]), "r"(0), "r"(0 + vtok3 * 4369));
                uint32_t gs_18_lo, gs_18_hi, gs_18_sg;
                fp4_table(gs_18, gs_18_lo, gs_18_hi, gs_18_sg);
                uint32_t vq4_8, vq4_9;
                fp4_select(vraw[4], gs_18_lo, gs_18_hi, gs_18_sg, vq4_8, vq4_9);
                vw[0] = vq4_8;
                vw[1] = vq4_9;
                uint32_t vq4_10, vq4_11;
                fp4_select(vraw[5], gs_18_lo, gs_18_hi, gs_18_sg, vq4_10, vq4_11);
                vw[2] = vq4_10;
                vw[3] = vq4_11;
                int ch_2 = 2 ^ vkey & 7;
                unsigned int vaddr_2 = vstage + (unsigned int)(vkey * 128 + ch_2 * 16);
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(vaddr_2), "r"(vw[0]), "r"(vw[1]), "r"(vw[2]), "r"(vw[3]));
                uint32_t gs_19;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(gs_19) : "r"(vraw[35]), "r"(0), "r"(0 + vtok3 * 4369));
                uint32_t gs_19_lo, gs_19_hi, gs_19_sg;
                fp4_table(gs_19, gs_19_lo, gs_19_hi, gs_19_sg);
                uint32_t vq4_12, vq4_13;
                fp4_select(vraw[6], gs_19_lo, gs_19_hi, gs_19_sg, vq4_12, vq4_13);
                vw[0] = vq4_12;
                vw[1] = vq4_13;
                uint32_t vq4_14, vq4_15;
                fp4_select(vraw[7], gs_19_lo, gs_19_hi, gs_19_sg, vq4_14, vq4_15);
                vw[2] = vq4_14;
                vw[3] = vq4_15;
                int ch_3 = 3 ^ vkey & 7;
                unsigned int vaddr_3 = vstage + (unsigned int)(vkey * 128 + ch_3 * 16);
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(vaddr_3), "r"(vw[0]), "r"(vw[1]), "r"(vw[2]), "r"(vw[3]));
                uint32_t gs_20;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(gs_20) : "r"(vraw[36]), "r"(0), "r"(0 + vtok3 * 4369));
                uint32_t gs_20_lo, gs_20_hi, gs_20_sg;
                fp4_table(gs_20, gs_20_lo, gs_20_hi, gs_20_sg);
                uint32_t vq4_16, vq4_17;
                fp4_select(vraw[8], gs_20_lo, gs_20_hi, gs_20_sg, vq4_16, vq4_17);
                vw[0] = vq4_16;
                vw[1] = vq4_17;
                uint32_t vq4_18, vq4_19;
                fp4_select(vraw[9], gs_20_lo, gs_20_hi, gs_20_sg, vq4_18, vq4_19);
                vw[2] = vq4_18;
                vw[3] = vq4_19;
                int ch_4 = 4 ^ vkey & 7;
                unsigned int vaddr_4 = vstage + (unsigned int)(vkey * 128 + ch_4 * 16);
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(vaddr_4), "r"(vw[0]), "r"(vw[1]), "r"(vw[2]), "r"(vw[3]));
                uint32_t gs_21;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(gs_21) : "r"(vraw[37]), "r"(0), "r"(0 + vtok3 * 4369));
                uint32_t gs_21_lo, gs_21_hi, gs_21_sg;
                fp4_table(gs_21, gs_21_lo, gs_21_hi, gs_21_sg);
                uint32_t vq4_20, vq4_21;
                fp4_select(vraw[10], gs_21_lo, gs_21_hi, gs_21_sg, vq4_20, vq4_21);
                vw[0] = vq4_20;
                vw[1] = vq4_21;
                uint32_t vq4_22, vq4_23;
                fp4_select(vraw[11], gs_21_lo, gs_21_hi, gs_21_sg, vq4_22, vq4_23);
                vw[2] = vq4_22;
                vw[3] = vq4_23;
                int ch_5 = 5 ^ vkey & 7;
                unsigned int vaddr_5 = vstage + (unsigned int)(vkey * 128 + ch_5 * 16);
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(vaddr_5), "r"(vw[0]), "r"(vw[1]), "r"(vw[2]), "r"(vw[3]));
                uint32_t gs_22;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(gs_22) : "r"(vraw[38]), "r"(0), "r"(0 + vtok3 * 4369));
                uint32_t gs_22_lo, gs_22_hi, gs_22_sg;
                fp4_table(gs_22, gs_22_lo, gs_22_hi, gs_22_sg);
                uint32_t vq4_24, vq4_25;
                fp4_select(vraw[12], gs_22_lo, gs_22_hi, gs_22_sg, vq4_24, vq4_25);
                vw[0] = vq4_24;
                vw[1] = vq4_25;
                uint32_t vq4_26, vq4_27;
                fp4_select(vraw[13], gs_22_lo, gs_22_hi, gs_22_sg, vq4_26, vq4_27);
                vw[2] = vq4_26;
                vw[3] = vq4_27;
                int ch_6 = 6 ^ vkey & 7;
                unsigned int vaddr_6 = vstage + (unsigned int)(vkey * 128 + ch_6 * 16);
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(vaddr_6), "r"(vw[0]), "r"(vw[1]), "r"(vw[2]), "r"(vw[3]));
                uint32_t gs_23;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(gs_23) : "r"(vraw[39]), "r"(0), "r"(0 + vtok3 * 4369));
                uint32_t gs_23_lo, gs_23_hi, gs_23_sg;
                fp4_table(gs_23, gs_23_lo, gs_23_hi, gs_23_sg);
                uint32_t vq4_28, vq4_29;
                fp4_select(vraw[14], gs_23_lo, gs_23_hi, gs_23_sg, vq4_28, vq4_29);
                vw[0] = vq4_28;
                vw[1] = vq4_29;
                uint32_t vq4_30, vq4_31;
                fp4_select(vraw[15], gs_23_lo, gs_23_hi, gs_23_sg, vq4_30, vq4_31);
                vw[2] = vq4_30;
                vw[3] = vq4_31;
                int ch_7 = 7 ^ vkey & 7;
                unsigned int vaddr_7 = vstage + (unsigned int)(vkey * 128 + ch_7 * 16);
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(vaddr_7), "r"(vw[0]), "r"(vw[1]), "r"(vw[2]), "r"(vw[3]));
                uint32_t gs_24;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(gs_24) : "r"(vraw[40]), "r"(0), "r"(0 + vtok3 * 4369));
                uint32_t gs_24_lo, gs_24_hi, gs_24_sg;
                fp4_table(gs_24, gs_24_lo, gs_24_hi, gs_24_sg);
                uint32_t vq4_32, vq4_33;
                fp4_select(vraw[16], gs_24_lo, gs_24_hi, gs_24_sg, vq4_32, vq4_33);
                vw[0] = vq4_32;
                vw[1] = vq4_33;
                uint32_t vq4_34, vq4_35;
                fp4_select(vraw[17], gs_24_lo, gs_24_hi, gs_24_sg, vq4_34, vq4_35);
                vw[2] = vq4_34;
                vw[3] = vq4_35;
                int ch_8 = 0 ^ vkey & 7;
                unsigned int vaddr_8 = vstage + (unsigned int)(16384 + vkey * 128 + ch_8 * 16);
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(vaddr_8), "r"(vw[0]), "r"(vw[1]), "r"(vw[2]), "r"(vw[3]));
                uint32_t gs_25;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(gs_25) : "r"(vraw[41]), "r"(0), "r"(0 + vtok3 * 4369));
                uint32_t gs_25_lo, gs_25_hi, gs_25_sg;
                fp4_table(gs_25, gs_25_lo, gs_25_hi, gs_25_sg);
                uint32_t vq4_36, vq4_37;
                fp4_select(vraw[18], gs_25_lo, gs_25_hi, gs_25_sg, vq4_36, vq4_37);
                vw[0] = vq4_36;
                vw[1] = vq4_37;
                uint32_t vq4_38, vq4_39;
                fp4_select(vraw[19], gs_25_lo, gs_25_hi, gs_25_sg, vq4_38, vq4_39);
                vw[2] = vq4_38;
                vw[3] = vq4_39;
                int ch_9 = 1 ^ vkey & 7;
                unsigned int vaddr_9 = vstage + (unsigned int)(16384 + vkey * 128 + ch_9 * 16);
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(vaddr_9), "r"(vw[0]), "r"(vw[1]), "r"(vw[2]), "r"(vw[3]));
                uint32_t gs_26;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(gs_26) : "r"(vraw[42]), "r"(0), "r"(0 + vtok3 * 4369));
                uint32_t gs_26_lo, gs_26_hi, gs_26_sg;
                fp4_table(gs_26, gs_26_lo, gs_26_hi, gs_26_sg);
                uint32_t vq4_40, vq4_41;
                fp4_select(vraw[20], gs_26_lo, gs_26_hi, gs_26_sg, vq4_40, vq4_41);
                vw[0] = vq4_40;
                vw[1] = vq4_41;
                uint32_t vq4_42, vq4_43;
                fp4_select(vraw[21], gs_26_lo, gs_26_hi, gs_26_sg, vq4_42, vq4_43);
                vw[2] = vq4_42;
                vw[3] = vq4_43;
                int ch_10 = 2 ^ vkey & 7;
                unsigned int vaddr_10 = vstage + (unsigned int)(16384 + vkey * 128 + ch_10 * 16);
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(vaddr_10), "r"(vw[0]), "r"(vw[1]), "r"(vw[2]), "r"(vw[3]));
                uint32_t gs_27;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(gs_27) : "r"(vraw[43]), "r"(0), "r"(0 + vtok3 * 4369));
                uint32_t gs_27_lo, gs_27_hi, gs_27_sg;
                fp4_table(gs_27, gs_27_lo, gs_27_hi, gs_27_sg);
                uint32_t vq4_44, vq4_45;
                fp4_select(vraw[22], gs_27_lo, gs_27_hi, gs_27_sg, vq4_44, vq4_45);
                vw[0] = vq4_44;
                vw[1] = vq4_45;
                uint32_t vq4_46, vq4_47;
                fp4_select(vraw[23], gs_27_lo, gs_27_hi, gs_27_sg, vq4_46, vq4_47);
                vw[2] = vq4_46;
                vw[3] = vq4_47;
                int ch_11 = 3 ^ vkey & 7;
                unsigned int vaddr_11 = vstage + (unsigned int)(16384 + vkey * 128 + ch_11 * 16);
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(vaddr_11), "r"(vw[0]), "r"(vw[1]), "r"(vw[2]), "r"(vw[3]));
                uint32_t gs_28;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(gs_28) : "r"(vraw[44]), "r"(0), "r"(0 + vtok3 * 4369));
                uint32_t gs_28_lo, gs_28_hi, gs_28_sg;
                fp4_table(gs_28, gs_28_lo, gs_28_hi, gs_28_sg);
                uint32_t vq4_48, vq4_49;
                fp4_select(vraw[24], gs_28_lo, gs_28_hi, gs_28_sg, vq4_48, vq4_49);
                vw[0] = vq4_48;
                vw[1] = vq4_49;
                uint32_t vq4_50, vq4_51;
                fp4_select(vraw[25], gs_28_lo, gs_28_hi, gs_28_sg, vq4_50, vq4_51);
                vw[2] = vq4_50;
                vw[3] = vq4_51;
                int ch_12 = 4 ^ vkey & 7;
                unsigned int vaddr_12 = vstage + (unsigned int)(16384 + vkey * 128 + ch_12 * 16);
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(vaddr_12), "r"(vw[0]), "r"(vw[1]), "r"(vw[2]), "r"(vw[3]));
                uint32_t gs_29;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(gs_29) : "r"(vraw[45]), "r"(0), "r"(0 + vtok3 * 4369));
                uint32_t gs_29_lo, gs_29_hi, gs_29_sg;
                fp4_table(gs_29, gs_29_lo, gs_29_hi, gs_29_sg);
                uint32_t vq4_52, vq4_53;
                fp4_select(vraw[26], gs_29_lo, gs_29_hi, gs_29_sg, vq4_52, vq4_53);
                vw[0] = vq4_52;
                vw[1] = vq4_53;
                uint32_t vq4_54, vq4_55;
                fp4_select(vraw[27], gs_29_lo, gs_29_hi, gs_29_sg, vq4_54, vq4_55);
                vw[2] = vq4_54;
                vw[3] = vq4_55;
                int ch_13 = 5 ^ vkey & 7;
                unsigned int vaddr_13 = vstage + (unsigned int)(16384 + vkey * 128 + ch_13 * 16);
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(vaddr_13), "r"(vw[0]), "r"(vw[1]), "r"(vw[2]), "r"(vw[3]));
                uint32_t gs_30;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(gs_30) : "r"(vraw[46]), "r"(0), "r"(0 + vtok3 * 4369));
                uint32_t gs_30_lo, gs_30_hi, gs_30_sg;
                fp4_table(gs_30, gs_30_lo, gs_30_hi, gs_30_sg);
                uint32_t vq4_56, vq4_57;
                fp4_select(vraw[28], gs_30_lo, gs_30_hi, gs_30_sg, vq4_56, vq4_57);
                vw[0] = vq4_56;
                vw[1] = vq4_57;
                uint32_t vq4_58, vq4_59;
                fp4_select(vraw[29], gs_30_lo, gs_30_hi, gs_30_sg, vq4_58, vq4_59);
                vw[2] = vq4_58;
                vw[3] = vq4_59;
                int ch_14 = 6 ^ vkey & 7;
                unsigned int vaddr_14 = vstage + (unsigned int)(16384 + vkey * 128 + ch_14 * 16);
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(vaddr_14), "r"(vw[0]), "r"(vw[1]), "r"(vw[2]), "r"(vw[3]));
                uint32_t gs_31;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(gs_31) : "r"(vraw[47]), "r"(0), "r"(0 + vtok3 * 4369));
                uint32_t gs_31_lo, gs_31_hi, gs_31_sg;
                fp4_table(gs_31, gs_31_lo, gs_31_hi, gs_31_sg);
                uint32_t vq4_60, vq4_61;
                fp4_select(vraw[30], gs_31_lo, gs_31_hi, gs_31_sg, vq4_60, vq4_61);
                vw[0] = vq4_60;
                vw[1] = vq4_61;
                uint32_t vq4_62, vq4_63;
                fp4_select(vraw[31], gs_31_lo, gs_31_hi, gs_31_sg, vq4_62, vq4_63);
                vw[2] = vq4_62;
                vw[3] = vq4_63;
                int ch_15 = 7 ^ vkey & 7;
                unsigned int vaddr_15 = vstage + (unsigned int)(16384 + vkey * 128 + ch_15 * 16);
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(vaddr_15), "r"(vw[0]), "r"(vw[1]), "r"(vw[2]), "r"(vw[3]));
                } else {
                    // Every key of this warp is dead: zeros (their P is 0).
                    #pragma unroll
                    for (int j = 0; j < 16; j++) {
                        const unsigned int va = vstage + (unsigned int)((j >> 3) * 16384 + vkey * 128 + ((j & 7) ^ (vkey & 7)) * 16);
                        asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};" :: "r"(va), "r"(0u));
                    }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbarrier_arrive(v_full_addr + (vc) * 8);
                vc += 1;
                if (vc == 3) { vc = 0; _phase_v_free ^= 1; }
            }
        }
    }
    // ---- Role: mma ----
    if (warp == 12) {
        { // mma_main
            unsigned int kc_1 = 0;
            unsigned int vc_1 = 0;
            unsigned int sc_1 = 0;
            unsigned int pc_1 = 0;
            unsigned int _phase_k_full = 0;
            unsigned int _phase_s_free = 1;
            unsigned int _phase_p_full = 0;
            unsigned int _phase_v_full = 0;
            if (elect_sync()) {
                for (int t_3 = 0; t_3 < tiles + 2; t_3++) {
                    if (t_3 < tiles) {
                        mbarrier_wait(k_full_addr + (kc_1) * 8, _phase_k_full);
                        mbarrier_wait(s_free_addr + (sc_1) * 8, _phase_s_free);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int _smem_desc_lo_0 = ((sQ_addr) >> 4) & 0x3FFF;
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
                    "mov.b32 id, 134742032;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 250;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"((tmem_s + (sc_1 * 32))), "r"(_smem_desc_lo_0), "r"((unsigned int)tmem_k + kc_1 * 64), "r"(0) : "memory");
                        tcgen05_commit(k_free_addr + (kc_1) * 8);
                        tcgen05_commit(s_full_addr + (sc_1) * 8);
                        kc_1 += 1;
                        if (kc_1 == 3) { kc_1 = 0; _phase_k_full ^= 1; }
                        sc_1 += 1;
                        if (sc_1 == 3) { sc_1 = 0; _phase_s_free ^= 1; }
                    }
                    if (t_3 > 1) {
                        mbarrier_wait(p_full_addr + (pc_1) * 8, _phase_p_full);
                        mbarrier_wait(v_full_addr + (vc_1) * 8, _phase_v_full);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int _smem_desc_lo_1 = ((((sV_addr) >> 4) & 0x3FFF) | 0x4000000) + (vc_1) * 2048;
                        int _smem_desc_lo_2 = ((((sP_addr) >> 4) & 0x3FFF) | 0x1000000) + (pc_1) * 256;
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
                    "mov.b32 bdhi, 0xC0004010;\n\t"
                    "mov.b32 id, 134840336;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 256;\n\t"
                    "add.u32 blo, blo, 64;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 256;\n\t"
                    "add.u32 blo, blo, 64;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 256;\n\t"
                    "add.u32 blo, blo, 64;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(_smem_desc_lo_1), "r"(_smem_desc_lo_2), "r"(tmem_o), "r"(((t_3 == 2) ? 0 : 1)) : "memory");
                        int _smem_desc_lo_3 = ((((sV_addr + 16384) >> 4) & 0x3FFF) | 0x4000000) + (vc_1) * 2048;
                        int _smem_desc_lo_4 = ((((sP_addr) >> 4) & 0x3FFF) | 0x1000000) + (pc_1) * 256;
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
                    "mov.b32 bdhi, 0xC0004010;\n\t"
                    "mov.b32 id, 134840336;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p0;\n\t"
                    "add.u32 alo, alo, 256;\n\t"
                    "add.u32 blo, blo, 64;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 256;\n\t"
                    "add.u32 blo, blo, 64;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "add.u32 alo, alo, 256;\n\t"
                    "add.u32 blo, blo, 64;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
                    "}\n"
                    :: "r"(_smem_desc_lo_3), "r"(_smem_desc_lo_4), "r"((tmem_o + (32))), "r"(((t_3 == 2) ? 0 : 1)) : "memory");
                        tcgen05_commit(v_free_addr + (vc_1) * 8);
                        tcgen05_commit(p_free_addr + (pc_1) * 8);
                        vc_1 += 1;
                        if (vc_1 == 3) { vc_1 = 0; _phase_v_full ^= 1; }
                        pc_1 += 1;
                        if (pc_1 == 3) { pc_1 = 0; _phase_p_full ^= 1; }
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

