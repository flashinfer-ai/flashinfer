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
#define TMEM_NCOLS 480
#define TMEM_O_OFFSET 0
#define TMEM_S_OFFSET 256
#define TMEM_P_OFFSET 384
#define TMEM_Q_OFFSET 416
#define NUM_RAW_PIPE_STAGES 4
#define NUM_K_PIPE_STAGES 2
#define NUM_V_PIPE_STAGES 3
#define NUM_S_PIPE_STAGES 2
#define NUM_P_PIPE_STAGES 2
#define SMEM_Q_SMEM_OFF 1024
#define SMEM_Q_SMEM_STAGE_BYTES 32768
#define SMEM_Q_SMEM_STRIDE 32768
#define SMEM_K_SMEM_OFF 33792
#define SMEM_K_SMEM_STAGE_BYTES 16384
#define SMEM_K_SMEM_STRIDE 16384
#define SMEM_V_SMEM_OFF 66560
#define SMEM_V_SMEM_STAGE_BYTES 16384
#define SMEM_V_SMEM_STRIDE 16384
#define SMEM_P_SMEM_OFF 115712
#define SMEM_P_SMEM_STAGE_BYTES 8192
#define SMEM_P_SMEM_STRIDE 8192
#define SMEM_RAW_OFF 132096
#define SMEM_RAW_STAGE_BYTES 95232
#define SMEM_RAW_STRIDE 95232
#define SMEM_KMASK_OFF 227328
#define SMEM_KMASK_STAGE_BYTES 1024
#define SMEM_KMASK_STRIDE 1024
#define SMEM_TOTAL 228352
#define THREADS 576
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





__device__ __forceinline__ void mbarrier_arrive(int mbar_addr) {
    asm volatile(
        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];"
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

// NVFP4 -> FP8 E4M3, bit-exact to the stock conversion RN_satfinite_E4M3(e * sf / 6) (FlashInfer
// compact_nvfp4_kv_cache). Per block scale, the E4M3 bytes of the 8 E2M1 magnitudes form a table,
// and prmt selects each code's byte (vLLM PR 71618's dequantization). The conv warps build the
// tables of all 256 scales once per CTA in shared memory, so a block costs one table load.
// BEGIN NVFP4_DEQUANT
// Four E4M3 block scales (one byte each, the low byte first) as f32 (exact).
__device__ __forceinline__ void nvfp4_scales_f32(uint32_t w, float* sf) {
    asm("{ .reg .b16 l, h, a0, a1, b0, b1; .reg .b32 pa, pb;\n\t"
        "  mov.b32 {l, h}, %4;\n\t"
        "  cvt.rn.f16x2.e4m3x2 pa, l;\n\t"
        "  cvt.rn.f16x2.e4m3x2 pb, h;\n\t"
        "  mov.b32 {a0, a1}, pa;\n\t"
        "  mov.b32 {b0, b1}, pb;\n\t"
        "  cvt.f32.f16 %0, a0;\n\t"
        "  cvt.f32.f16 %1, a1;\n\t"
        "  cvt.f32.f16 %2, b0;\n\t"
        "  cvt.f32.f16 %3, b1;\n\t"
        "}"
        : "=f"(sf[0]), "=f"(sf[1]), "=f"(sf[2]), "=f"(sf[3]) : "r"(w));
}

// The E4M3 bytes of magnitudes 0, 0.5, 1, 1.5 (lo) and 2, 3, 4, 6 (hi) times sf / 6, and the sign
// mask (0x80808080; 0 for a NaN scale, whose bytes stay 0x7F). The conversion computes
// (m * sf) * fl(1/6): for m = 0.5, 1, 2, 4 that is m * y1 with y1 = sf * fl(1/6) (exact scaling);
// for m = 1.5, 3, 6 it is exactly sf / 4, sf / 2, sf (sf has 4 significant bits and fl(1/6)'s
// 2^-25 relative excess is below half an f32 ulp).
__device__ __forceinline__ void nvfp4_table(float sf, uint32_t& lo, uint32_t& hi, uint32_t& sgn) {
    asm("{ .reg .b16 a, b, c, d; .reg .f32 y1, z, h1, h3, t2, t4, y3; .reg .pred isn;\n\t"
        "  mul.rn.f32 y1, %3, 0f3E2AAAAB;\n\t"
        "  mul.rn.f32 z, y1, 0f00000000;\n\t"
        "  mul.rn.f32 h1, y1, 0f3F000000;\n\t"
        "  mul.rn.f32 t2, y1, 0f40000000;\n\t"
        "  mul.rn.f32 t4, y1, 0f40800000;\n\t"
        "  mul.rn.f32 h3, %3, 0f3E800000;\n\t"
        "  mul.rn.f32 y3, %3, 0f3F000000;\n\t"
        "  cvt.rn.satfinite.e4m3x2.f32 a, h1, z;\n\t"
        "  cvt.rn.satfinite.e4m3x2.f32 b, h3, y1;\n\t"
        "  cvt.rn.satfinite.e4m3x2.f32 c, y3, t2;\n\t"
        "  cvt.rn.satfinite.e4m3x2.f32 d, %3, t4;\n\t"
        "  mov.b32 %0, {a, b};\n\t"
        "  mov.b32 %1, {c, d};\n\t"
        "  testp.notanumber.f32 isn, %3;\n\t"
        "  selp.b32 %2, 0, 0x80808080, isn;\n\t"
        "}"
        : "=r"(lo), "=r"(hi), "=r"(sgn) : "f"(sf));
}

// 8 packed E2M1 codes (the low nibble first) -> E4M3 bytes of codes 0-3 (o0) and 4-7 (o1): prmt
// picks each code's magnitude byte (code & 7) from the table; each nibble's bit 3, replicated by
// prmt's sign mode and masked by sgn, is XORed in as the sign.
__device__ __forceinline__ void nvfp4_select(uint32_t p, uint32_t lo, uint32_t hi, uint32_t sgn,
                                             uint32_t& o0, uint32_t& o1) {
    asm("{ .reg .b32 m, h, a, g;\n\t"
        "  and.b32 m, %2, 0x77777777;\n\t"
        "  prmt.b32 %0, %3, %4, m;\n\t"
        "  shr.u32 h, m, 16;\n\t"
        "  prmt.b32 %1, %3, %4, h;\n\t"
        "  shl.b32 a, %2, 4;\n\t"
        "  prmt.b32 g, a, %2, 0xD9C8;\n\t"
        "  and.b32 g, g, %5;\n\t"
        "  xor.b32 %0, %0, g;\n\t"
        "  prmt.b32 g, a, %2, 0xFBEA;\n\t"
        "  and.b32 g, g, %5;\n\t"
        "  xor.b32 %1, %1, g;\n\t"
        "}"
        : "=r"(o0), "=r"(o1) : "r"(p), "r"(lo), "r"(hi), "r"(sgn));
}

// Four blocks under the four scale bytes of sw (the low byte first), with each scale's {lo, hi, sign} from the
// CTA's table of all 256 scales (16 bytes per scale, built with nvfp4_table): 8 packed words -> 16 output words.
__device__ __forceinline__ void nvfp4_blocks4_smem(const unsigned int* w, uint32_t sw, int tab_addr,
                                                   unsigned int* o) {
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        uint32_t lo, hi, sgn, pad;
        int a = tab_addr + (int)(__byte_perm(sw, 0u, 0x4440 + k) << 4);
        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(lo), "=r"(hi), "=r"(sgn), "=r"(pad) : "r"(a));
        nvfp4_select(w[2 * k], lo, hi, sgn, o[4 * k], o[4 * k + 1]);
        nvfp4_select(w[2 * k + 1], lo, hi, sgn, o[4 * k + 2], o[4 * k + 3]);
    }
}
// END NVFP4_DEQUANT



__device__ __forceinline__ void tcgen05_commit(int mbar_addr) {
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one"
        ".shared::cluster.b64 [%0];"
        :: "r"(mbar_addr) : "memory");
}

extern "C" {

__global__ __launch_bounds__(576, LAUNCH_MIN_BLOCKS) void
kernel_kf_large_cake_attn(unsigned int* __restrict__ query, unsigned int* __restrict__ kv, int* __restrict__ positions, int* __restrict__ block_table, unsigned int* __restrict__ out, unsigned int* __restrict__ ws_o, float* __restrict__ ws_lse, int num_rows, int rows, int table_width, int tiles, float scale_log2, float out_scale)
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
    #define raw_full_addr (mbar_base + 8)
    #define raw_empty_addr (mbar_base + 40)
    #define k_full_addr (mbar_base + 72)
    #define k_empty_addr (mbar_base + 88)
    #define v_full_addr (mbar_base + 104)
    #define v_empty_addr (mbar_base + 128)
    #define s_full_addr (mbar_base + 152)
    #define s_empty_addr (mbar_base + 168)
    #define p_full_addr (mbar_base + 184)
    #define p_empty_addr (mbar_base + 200)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Kernel setup ops
    uint8_t* q_smem = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int q_smem_addr = smem + 1024;
    uint8_t* k_smem = reinterpret_cast<uint8_t*>(smem_raw + 33792);
    const int k_smem_addr = smem + 33792;
    uint8_t* v_smem = reinterpret_cast<uint8_t*>(smem_raw + 66560);
    const int v_smem_addr = smem + 66560;
    uint8_t* p_smem = reinterpret_cast<uint8_t*>(smem_raw + 115712);
    const int p_smem_addr = smem + 115712;
    unsigned int* raw = reinterpret_cast<unsigned int*>(smem_raw + 132096);
    const int raw_addr = smem + 132096;
    unsigned int* kmask = reinterpret_cast<unsigned int*>(smem_raw + 227328);
    const int kmask_addr = smem + 227328;

    // Mbarrier init (11 pipeline groups, 0 ordered-sequence groups, 27 barriers)
    // Mbarriers at smem_raw[0..216)

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // q_full: 1 barriers, init_count=4
            mbarrier_init(smem + 0, 4);
            // --- pipeline 'raw_pipe' ---
            // raw_full: 4 barriers, init_count=32
            mbarrier_init(smem + 8, 32);
            mbarrier_init(smem + 16, 32);
            mbarrier_init(smem + 24, 32);
            mbarrier_init(smem + 32, 32);
            // raw_empty: 4 barriers, init_count=4
            mbarrier_init(smem + 40, 4);
            mbarrier_init(smem + 48, 4);
            mbarrier_init(smem + 56, 4);
            mbarrier_init(smem + 64, 4);
            // --- pipeline 'k_pipe' ---
            // k_full: 2 barriers, init_count=4
            mbarrier_init(smem + 72, 4);
            mbarrier_init(smem + 80, 4);
            // k_empty: 2 barriers, init_count=1
            mbarrier_init(smem + 88, 1);
            mbarrier_init(smem + 96, 1);
            // --- pipeline 'v_pipe' ---
            // v_full: 3 barriers, init_count=4
            mbarrier_init(smem + 104, 4);
            mbarrier_init(smem + 112, 4);
            mbarrier_init(smem + 120, 4);
            // v_empty: 3 barriers, init_count=1
            mbarrier_init(smem + 128, 1);
            mbarrier_init(smem + 136, 1);
            mbarrier_init(smem + 144, 1);
            // --- pipeline 's_pipe' ---
            // s_full: 2 barriers, init_count=1
            mbarrier_init(smem + 152, 1);
            mbarrier_init(smem + 160, 1);
            // s_empty: 2 barriers, init_count=4
            mbarrier_init(smem + 168, 4);
            mbarrier_init(smem + 176, 4);
            // --- pipeline 'p_pipe' ---
            // p_full: 2 barriers, init_count=4
            mbarrier_init(smem + 184, 4);
            mbarrier_init(smem + 192, 4);
            // p_empty: 2 barriers, init_count=1
            mbarrier_init(smem + 200, 1);
            mbarrier_init(smem + 208, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();

    // TMEM alloc (512 columns, 480 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 216);
    if (warp == 4) {
        int _tmem_hold = smem + 216;
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(512) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const int taddr = tmem_addr_storage[0];

    // Kernel post-init ops
    const int tmem_o = taddr;
    const int tmem_s = taddr + 256;
    const int tmem_p = taddr + 384;
    const int tmem_q = taddr + 416;

    // ---- Role: softmax ----
    if (warp <= 3) {
        { // softmax_main
            int w = warp;
            int row_g = blockIdx.x * 4 + w;
            int rr = ((row_g < num_rows) ? row_g : num_rows - 1);
            int pos_base = rr * 2048 + blockIdx.y * (tiles * 16) + (lane & 15);
            int qr = w * 32 + lane;
            unsigned int lane_q = (unsigned int)(w * 32 << 16);
            unsigned int qv[64];
            int q_row_words = (rr * 32 + lane) * 64;
            {
                uint4 _uv4_0 = *reinterpret_cast<const uint4*>(query + q_row_words + 0);
                qv[0 + 0] = _uv4_0.x;
                qv[0 + 1] = _uv4_0.y;
                qv[0 + 2] = _uv4_0.z;
                qv[0 + 3] = _uv4_0.w;
            }
            {
                uint4 _uv4_1 = *reinterpret_cast<const uint4*>(query + (q_row_words + 4) + 0);
                qv[4 + 0] = _uv4_1.x;
                qv[4 + 1] = _uv4_1.y;
                qv[4 + 2] = _uv4_1.z;
                qv[4 + 3] = _uv4_1.w;
            }
            {
                uint4 _uv4_2 = *reinterpret_cast<const uint4*>(query + (q_row_words + 8) + 0);
                qv[8 + 0] = _uv4_2.x;
                qv[8 + 1] = _uv4_2.y;
                qv[8 + 2] = _uv4_2.z;
                qv[8 + 3] = _uv4_2.w;
            }
            {
                uint4 _uv4_3 = *reinterpret_cast<const uint4*>(query + (q_row_words + 12) + 0);
                qv[12 + 0] = _uv4_3.x;
                qv[12 + 1] = _uv4_3.y;
                qv[12 + 2] = _uv4_3.z;
                qv[12 + 3] = _uv4_3.w;
            }
            {
                uint4 _uv4_4 = *reinterpret_cast<const uint4*>(query + (q_row_words + 16) + 0);
                qv[16 + 0] = _uv4_4.x;
                qv[16 + 1] = _uv4_4.y;
                qv[16 + 2] = _uv4_4.z;
                qv[16 + 3] = _uv4_4.w;
            }
            {
                uint4 _uv4_5 = *reinterpret_cast<const uint4*>(query + (q_row_words + 20) + 0);
                qv[20 + 0] = _uv4_5.x;
                qv[20 + 1] = _uv4_5.y;
                qv[20 + 2] = _uv4_5.z;
                qv[20 + 3] = _uv4_5.w;
            }
            {
                uint4 _uv4_6 = *reinterpret_cast<const uint4*>(query + (q_row_words + 24) + 0);
                qv[24 + 0] = _uv4_6.x;
                qv[24 + 1] = _uv4_6.y;
                qv[24 + 2] = _uv4_6.z;
                qv[24 + 3] = _uv4_6.w;
            }
            {
                uint4 _uv4_7 = *reinterpret_cast<const uint4*>(query + (q_row_words + 28) + 0);
                qv[28 + 0] = _uv4_7.x;
                qv[28 + 1] = _uv4_7.y;
                qv[28 + 2] = _uv4_7.z;
                qv[28 + 3] = _uv4_7.w;
            }
            {
                uint4 _uv4_8 = *reinterpret_cast<const uint4*>(query + (q_row_words + 32) + 0);
                qv[32 + 0] = _uv4_8.x;
                qv[32 + 1] = _uv4_8.y;
                qv[32 + 2] = _uv4_8.z;
                qv[32 + 3] = _uv4_8.w;
            }
            {
                uint4 _uv4_9 = *reinterpret_cast<const uint4*>(query + (q_row_words + 36) + 0);
                qv[36 + 0] = _uv4_9.x;
                qv[36 + 1] = _uv4_9.y;
                qv[36 + 2] = _uv4_9.z;
                qv[36 + 3] = _uv4_9.w;
            }
            {
                uint4 _uv4_10 = *reinterpret_cast<const uint4*>(query + (q_row_words + 40) + 0);
                qv[40 + 0] = _uv4_10.x;
                qv[40 + 1] = _uv4_10.y;
                qv[40 + 2] = _uv4_10.z;
                qv[40 + 3] = _uv4_10.w;
            }
            {
                uint4 _uv4_11 = *reinterpret_cast<const uint4*>(query + (q_row_words + 44) + 0);
                qv[44 + 0] = _uv4_11.x;
                qv[44 + 1] = _uv4_11.y;
                qv[44 + 2] = _uv4_11.z;
                qv[44 + 3] = _uv4_11.w;
            }
            {
                uint4 _uv4_12 = *reinterpret_cast<const uint4*>(query + (q_row_words + 48) + 0);
                qv[48 + 0] = _uv4_12.x;
                qv[48 + 1] = _uv4_12.y;
                qv[48 + 2] = _uv4_12.z;
                qv[48 + 3] = _uv4_12.w;
            }
            {
                uint4 _uv4_13 = *reinterpret_cast<const uint4*>(query + (q_row_words + 52) + 0);
                qv[52 + 0] = _uv4_13.x;
                qv[52 + 1] = _uv4_13.y;
                qv[52 + 2] = _uv4_13.z;
                qv[52 + 3] = _uv4_13.w;
            }
            {
                uint4 _uv4_14 = *reinterpret_cast<const uint4*>(query + (q_row_words + 56) + 0);
                qv[56 + 0] = _uv4_14.x;
                qv[56 + 1] = _uv4_14.y;
                qv[56 + 2] = _uv4_14.z;
                qv[56 + 3] = _uv4_14.w;
            }
            {
                uint4 _uv4_15 = *reinterpret_cast<const uint4*>(query + (q_row_words + 60) + 0);
                qv[60 + 0] = _uv4_15.x;
                qv[60 + 1] = _uv4_15.y;
                qv[60 + 2] = _uv4_15.z;
                qv[60 + 3] = _uv4_15.w;
            }
            asm volatile(
                "tcgen05.st.sync.aligned.32x32b.x64.b32"
                " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64};"
                :: "r"((unsigned int)tmem_q + lane_q), "r"(qv[0]), "r"(qv[1]), "r"(qv[2]), "r"(qv[3]), "r"(qv[4]), "r"(qv[5]), "r"(qv[6]), "r"(qv[7]), "r"(qv[8]), "r"(qv[9]), "r"(qv[10]), "r"(qv[11]), "r"(qv[12]), "r"(qv[13]), "r"(qv[14]), "r"(qv[15]), "r"(qv[16]), "r"(qv[17]), "r"(qv[18]), "r"(qv[19]), "r"(qv[20]), "r"(qv[21]), "r"(qv[22]), "r"(qv[23]), "r"(qv[24]), "r"(qv[25]), "r"(qv[26]), "r"(qv[27]), "r"(qv[28]), "r"(qv[29]), "r"(qv[30]), "r"(qv[31]), "r"(qv[32]), "r"(qv[33]), "r"(qv[34]), "r"(qv[35]), "r"(qv[36]), "r"(qv[37]), "r"(qv[38]), "r"(qv[39]), "r"(qv[40]), "r"(qv[41]), "r"(qv[42]), "r"(qv[43]), "r"(qv[44]), "r"(qv[45]), "r"(qv[46]), "r"(qv[47]), "r"(qv[48]), "r"(qv[49]), "r"(qv[50]), "r"(qv[51]), "r"(qv[52]), "r"(qv[53]), "r"(qv[54]), "r"(qv[55]), "r"(qv[56]), "r"(qv[57]), "r"(qv[58]), "r"(qv[59]), "r"(qv[60]), "r"(qv[61]), "r"(qv[62]), "r"(qv[63]));
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
            asm volatile("tcgen05.fence::before_thread_sync;");
            __syncwarp();
            if (elect_sync()) {
                mbarrier_arrive(q_full_addr);
            }
            unsigned int pz[32] = {0};
            asm volatile(
                "tcgen05.st.sync.aligned.32x32b.x32.b32"
                " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};"
                :: "r"((unsigned int)tmem_p + lane_q), "r"(pz[0]), "r"(pz[1]), "r"(pz[2]), "r"(pz[3]), "r"(pz[4]), "r"(pz[5]), "r"(pz[6]), "r"(pz[7]), "r"(pz[8]), "r"(pz[9]), "r"(pz[10]), "r"(pz[11]), "r"(pz[12]), "r"(pz[13]), "r"(pz[14]), "r"(pz[15]), "r"(pz[16]), "r"(pz[17]), "r"(pz[18]), "r"(pz[19]), "r"(pz[20]), "r"(pz[21]), "r"(pz[22]), "r"(pz[23]), "r"(pz[24]), "r"(pz[25]), "r"(pz[26]), "r"(pz[27]), "r"(pz[28]), "r"(pz[29]), "r"(pz[30]), "r"(pz[31]));
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
            int nwords = tiles * 16 + 31 >> 5;
            for (int c = 0; c < nwords; c++) {
                int pc = positions[pos_base - (lane & 15) + 32 * c + lane];
                unsigned int word = __ballot_sync(0xFFFFFFFF, pc >= 0);
                if (lane == 0) {
                    kmask[w * 64 + c] = word;
                }
            }
            __syncwarp();
            float m = -CUDART_INF_F;
            float l = 0.0f;
            float sv[16];
            unsigned int pv[4];
            float ob[32];
            for (int i = 0; i < tiles; i++) {
                unsigned int vmask = kmask[w * 64 + (i >> 1)] >> (unsigned int)(16 * (i & 1));
                int _stage_s_full = (int)((unsigned int)i % 2);
                int _parity_s_full = (int)((unsigned int)i / 2 % 2);
                mbarrier_wait(s_full_addr + (_stage_s_full) * 8, _parity_s_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                tmem_ld_x16(&sv[0], (unsigned int)tmem_s + (unsigned int)(64 * (i & 1) + 16 * w) + lane_q);
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;");
                __syncwarp();
                if (elect_sync()) {
                    mbarrier_arrive(s_empty_addr + ((int)((unsigned int)i % 2)) * 8);
                }
                float tmax = -CUDART_INF_F;
                sv[0] = (((vmask >> 0 & 1) != 0) ? sv[0] * scale_log2 : -CUDART_INF_F);
                tmax = max_noftz(tmax, sv[0]);
                sv[1] = (((vmask >> 1 & 1) != 0) ? sv[1] * scale_log2 : -CUDART_INF_F);
                tmax = max_noftz(tmax, sv[1]);
                sv[2] = (((vmask >> 2 & 1) != 0) ? sv[2] * scale_log2 : -CUDART_INF_F);
                tmax = max_noftz(tmax, sv[2]);
                sv[3] = (((vmask >> 3 & 1) != 0) ? sv[3] * scale_log2 : -CUDART_INF_F);
                tmax = max_noftz(tmax, sv[3]);
                sv[4] = (((vmask >> 4 & 1) != 0) ? sv[4] * scale_log2 : -CUDART_INF_F);
                tmax = max_noftz(tmax, sv[4]);
                sv[5] = (((vmask >> 5 & 1) != 0) ? sv[5] * scale_log2 : -CUDART_INF_F);
                tmax = max_noftz(tmax, sv[5]);
                sv[6] = (((vmask >> 6 & 1) != 0) ? sv[6] * scale_log2 : -CUDART_INF_F);
                tmax = max_noftz(tmax, sv[6]);
                sv[7] = (((vmask >> 7 & 1) != 0) ? sv[7] * scale_log2 : -CUDART_INF_F);
                tmax = max_noftz(tmax, sv[7]);
                sv[8] = (((vmask >> 8 & 1) != 0) ? sv[8] * scale_log2 : -CUDART_INF_F);
                tmax = max_noftz(tmax, sv[8]);
                sv[9] = (((vmask >> 9 & 1) != 0) ? sv[9] * scale_log2 : -CUDART_INF_F);
                tmax = max_noftz(tmax, sv[9]);
                sv[10] = (((vmask >> 10 & 1) != 0) ? sv[10] * scale_log2 : -CUDART_INF_F);
                tmax = max_noftz(tmax, sv[10]);
                sv[11] = (((vmask >> 11 & 1) != 0) ? sv[11] * scale_log2 : -CUDART_INF_F);
                tmax = max_noftz(tmax, sv[11]);
                sv[12] = (((vmask >> 12 & 1) != 0) ? sv[12] * scale_log2 : -CUDART_INF_F);
                tmax = max_noftz(tmax, sv[12]);
                sv[13] = (((vmask >> 13 & 1) != 0) ? sv[13] * scale_log2 : -CUDART_INF_F);
                tmax = max_noftz(tmax, sv[13]);
                sv[14] = (((vmask >> 14 & 1) != 0) ? sv[14] * scale_log2 : -CUDART_INF_F);
                tmax = max_noftz(tmax, sv[14]);
                sv[15] = (((vmask >> 15 & 1) != 0) ? sv[15] * scale_log2 : -CUDART_INF_F);
                tmax = max_noftz(tmax, sv[15]);
                bool grow = tmax > m;  // exact running max: p <= 1
                // No key yet: the accumulator is empty and must not be rescaled. Any other alpha
                // != 1, including one that underflows to 0, rescales it.
                bool empty = m == -CUDART_INF_F;
                float alpha = 1.0f;
                if (grow) {
                    float _exp2_16 = approx_exp2(m - tmax);
                    alpha = (empty ? 0.0f : _exp2_16);
                    m = tmax;
                }
                int _warp_vote_17 = __any_sync(0xFFFFFFFF, alpha != 1.0f && !empty);
                unsigned int rescale = _warp_vote_17;
                l = l * alpha;
                float msh = 0.0f - ((m == -CUDART_INF_F) ? 0.0f : m);
                float _exp2_18 = approx_exp2(sv[0] + msh);
                sv[0] = _exp2_18;
                l = l + sv[0];
                float _exp2_19 = approx_exp2(sv[1] + msh);
                sv[1] = _exp2_19;
                l = l + sv[1];
                float _exp2_20 = approx_exp2(sv[2] + msh);
                sv[2] = _exp2_20;
                l = l + sv[2];
                float _exp2_21 = approx_exp2(sv[3] + msh);
                sv[3] = _exp2_21;
                l = l + sv[3];
                float _exp2_22 = approx_exp2(sv[4] + msh);
                sv[4] = _exp2_22;
                l = l + sv[4];
                float _exp2_23 = approx_exp2(sv[5] + msh);
                sv[5] = _exp2_23;
                l = l + sv[5];
                float _exp2_24 = approx_exp2(sv[6] + msh);
                sv[6] = _exp2_24;
                l = l + sv[6];
                float _exp2_25 = approx_exp2(sv[7] + msh);
                sv[7] = _exp2_25;
                l = l + sv[7];
                float _exp2_26 = approx_exp2(sv[8] + msh);
                sv[8] = _exp2_26;
                l = l + sv[8];
                float _exp2_27 = approx_exp2(sv[9] + msh);
                sv[9] = _exp2_27;
                l = l + sv[9];
                float _exp2_28 = approx_exp2(sv[10] + msh);
                sv[10] = _exp2_28;
                l = l + sv[10];
                float _exp2_29 = approx_exp2(sv[11] + msh);
                sv[11] = _exp2_29;
                l = l + sv[11];
                float _exp2_30 = approx_exp2(sv[12] + msh);
                sv[12] = _exp2_30;
                l = l + sv[12];
                float _exp2_31 = approx_exp2(sv[13] + msh);
                sv[13] = _exp2_31;
                l = l + sv[13];
                float _exp2_32 = approx_exp2(sv[14] + msh);
                sv[14] = _exp2_32;
                l = l + sv[14];
                float _exp2_33 = approx_exp2(sv[15] + msh);
                sv[15] = _exp2_33;
                l = l + sv[15];
                sv[0] = sv[0] * 448.0f;
                sv[1] = sv[1] * 448.0f;
                sv[2] = sv[2] * 448.0f;
                sv[3] = sv[3] * 448.0f;
                sv[4] = sv[4] * 448.0f;
                sv[5] = sv[5] * 448.0f;
                sv[6] = sv[6] * 448.0f;
                sv[7] = sv[7] * 448.0f;
                sv[8] = sv[8] * 448.0f;
                sv[9] = sv[9] * 448.0f;
                sv[10] = sv[10] * 448.0f;
                sv[11] = sv[11] * 448.0f;
                sv[12] = sv[12] * 448.0f;
                sv[13] = sv[13] * 448.0f;
                sv[14] = sv[14] * 448.0f;
                sv[15] = sv[15] * 448.0f;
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
                    pv[0] = _packed;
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
                    pv[1] = _packed;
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
                    pv[2] = _packed;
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
                    pv[3] = _packed;
                }
                // Rescale O (after PV(i - 1)) once P is ready, so P's exps overlap PV(i - 1).
                if (rescale != 0) {
                    int _stage_p_empty = (int)((unsigned int)(i - 1) % 2);
                    int _parity_p_empty = (int)((unsigned int)(i - 1) / 2 % 2);
                    mbarrier_wait(p_empty_addr + (_stage_p_empty) * 8, _parity_p_empty);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                        : "=f"(ob[0]), "=f"(ob[1]), "=f"(ob[2]), "=f"(ob[3]), "=f"(ob[4]), "=f"(ob[5]), "=f"(ob[6]), "=f"(ob[7]), "=f"(ob[8]), "=f"(ob[9]), "=f"(ob[10]), "=f"(ob[11]), "=f"(ob[12]), "=f"(ob[13]), "=f"(ob[14]), "=f"(ob[15]), "=f"(ob[16]), "=f"(ob[17]), "=f"(ob[18]), "=f"(ob[19]), "=f"(ob[20]), "=f"(ob[21]), "=f"(ob[22]), "=f"(ob[23]), "=f"(ob[24]), "=f"(ob[25]), "=f"(ob[26]), "=f"(ob[27]), "=f"(ob[28]), "=f"(ob[29]), "=f"(ob[30]), "=f"(ob[31])
                        : "r"((unsigned int)(tmem_o) + lane_q));
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    ob[0] = ob[0] * alpha;
                    ob[1] = ob[1] * alpha;
                    ob[2] = ob[2] * alpha;
                    ob[3] = ob[3] * alpha;
                    ob[4] = ob[4] * alpha;
                    ob[5] = ob[5] * alpha;
                    ob[6] = ob[6] * alpha;
                    ob[7] = ob[7] * alpha;
                    ob[8] = ob[8] * alpha;
                    ob[9] = ob[9] * alpha;
                    ob[10] = ob[10] * alpha;
                    ob[11] = ob[11] * alpha;
                    ob[12] = ob[12] * alpha;
                    ob[13] = ob[13] * alpha;
                    ob[14] = ob[14] * alpha;
                    ob[15] = ob[15] * alpha;
                    ob[16] = ob[16] * alpha;
                    ob[17] = ob[17] * alpha;
                    ob[18] = ob[18] * alpha;
                    ob[19] = ob[19] * alpha;
                    ob[20] = ob[20] * alpha;
                    ob[21] = ob[21] * alpha;
                    ob[22] = ob[22] * alpha;
                    ob[23] = ob[23] * alpha;
                    ob[24] = ob[24] * alpha;
                    ob[25] = ob[25] * alpha;
                    ob[26] = ob[26] * alpha;
                    ob[27] = ob[27] * alpha;
                    ob[28] = ob[28] * alpha;
                    ob[29] = ob[29] * alpha;
                    ob[30] = ob[30] * alpha;
                    ob[31] = ob[31] * alpha;
                    tmem_st_x32_f32((unsigned int)(tmem_o) + lane_q, ob);
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                        : "=f"(ob[0]), "=f"(ob[1]), "=f"(ob[2]), "=f"(ob[3]), "=f"(ob[4]), "=f"(ob[5]), "=f"(ob[6]), "=f"(ob[7]), "=f"(ob[8]), "=f"(ob[9]), "=f"(ob[10]), "=f"(ob[11]), "=f"(ob[12]), "=f"(ob[13]), "=f"(ob[14]), "=f"(ob[15]), "=f"(ob[16]), "=f"(ob[17]), "=f"(ob[18]), "=f"(ob[19]), "=f"(ob[20]), "=f"(ob[21]), "=f"(ob[22]), "=f"(ob[23]), "=f"(ob[24]), "=f"(ob[25]), "=f"(ob[26]), "=f"(ob[27]), "=f"(ob[28]), "=f"(ob[29]), "=f"(ob[30]), "=f"(ob[31])
                        : "r"((unsigned int)tmem_o + 32 + lane_q));
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    ob[0] = ob[0] * alpha;
                    ob[1] = ob[1] * alpha;
                    ob[2] = ob[2] * alpha;
                    ob[3] = ob[3] * alpha;
                    ob[4] = ob[4] * alpha;
                    ob[5] = ob[5] * alpha;
                    ob[6] = ob[6] * alpha;
                    ob[7] = ob[7] * alpha;
                    ob[8] = ob[8] * alpha;
                    ob[9] = ob[9] * alpha;
                    ob[10] = ob[10] * alpha;
                    ob[11] = ob[11] * alpha;
                    ob[12] = ob[12] * alpha;
                    ob[13] = ob[13] * alpha;
                    ob[14] = ob[14] * alpha;
                    ob[15] = ob[15] * alpha;
                    ob[16] = ob[16] * alpha;
                    ob[17] = ob[17] * alpha;
                    ob[18] = ob[18] * alpha;
                    ob[19] = ob[19] * alpha;
                    ob[20] = ob[20] * alpha;
                    ob[21] = ob[21] * alpha;
                    ob[22] = ob[22] * alpha;
                    ob[23] = ob[23] * alpha;
                    ob[24] = ob[24] * alpha;
                    ob[25] = ob[25] * alpha;
                    ob[26] = ob[26] * alpha;
                    ob[27] = ob[27] * alpha;
                    ob[28] = ob[28] * alpha;
                    ob[29] = ob[29] * alpha;
                    ob[30] = ob[30] * alpha;
                    ob[31] = ob[31] * alpha;
                    tmem_st_x32_f32((unsigned int)tmem_o + 32 + lane_q, ob);
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                        : "=f"(ob[0]), "=f"(ob[1]), "=f"(ob[2]), "=f"(ob[3]), "=f"(ob[4]), "=f"(ob[5]), "=f"(ob[6]), "=f"(ob[7]), "=f"(ob[8]), "=f"(ob[9]), "=f"(ob[10]), "=f"(ob[11]), "=f"(ob[12]), "=f"(ob[13]), "=f"(ob[14]), "=f"(ob[15]), "=f"(ob[16]), "=f"(ob[17]), "=f"(ob[18]), "=f"(ob[19]), "=f"(ob[20]), "=f"(ob[21]), "=f"(ob[22]), "=f"(ob[23]), "=f"(ob[24]), "=f"(ob[25]), "=f"(ob[26]), "=f"(ob[27]), "=f"(ob[28]), "=f"(ob[29]), "=f"(ob[30]), "=f"(ob[31])
                        : "r"((unsigned int)tmem_o + 64 + lane_q));
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    ob[0] = ob[0] * alpha;
                    ob[1] = ob[1] * alpha;
                    ob[2] = ob[2] * alpha;
                    ob[3] = ob[3] * alpha;
                    ob[4] = ob[4] * alpha;
                    ob[5] = ob[5] * alpha;
                    ob[6] = ob[6] * alpha;
                    ob[7] = ob[7] * alpha;
                    ob[8] = ob[8] * alpha;
                    ob[9] = ob[9] * alpha;
                    ob[10] = ob[10] * alpha;
                    ob[11] = ob[11] * alpha;
                    ob[12] = ob[12] * alpha;
                    ob[13] = ob[13] * alpha;
                    ob[14] = ob[14] * alpha;
                    ob[15] = ob[15] * alpha;
                    ob[16] = ob[16] * alpha;
                    ob[17] = ob[17] * alpha;
                    ob[18] = ob[18] * alpha;
                    ob[19] = ob[19] * alpha;
                    ob[20] = ob[20] * alpha;
                    ob[21] = ob[21] * alpha;
                    ob[22] = ob[22] * alpha;
                    ob[23] = ob[23] * alpha;
                    ob[24] = ob[24] * alpha;
                    ob[25] = ob[25] * alpha;
                    ob[26] = ob[26] * alpha;
                    ob[27] = ob[27] * alpha;
                    ob[28] = ob[28] * alpha;
                    ob[29] = ob[29] * alpha;
                    ob[30] = ob[30] * alpha;
                    ob[31] = ob[31] * alpha;
                    tmem_st_x32_f32((unsigned int)tmem_o + 64 + lane_q, ob);
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                        : "=f"(ob[0]), "=f"(ob[1]), "=f"(ob[2]), "=f"(ob[3]), "=f"(ob[4]), "=f"(ob[5]), "=f"(ob[6]), "=f"(ob[7]), "=f"(ob[8]), "=f"(ob[9]), "=f"(ob[10]), "=f"(ob[11]), "=f"(ob[12]), "=f"(ob[13]), "=f"(ob[14]), "=f"(ob[15]), "=f"(ob[16]), "=f"(ob[17]), "=f"(ob[18]), "=f"(ob[19]), "=f"(ob[20]), "=f"(ob[21]), "=f"(ob[22]), "=f"(ob[23]), "=f"(ob[24]), "=f"(ob[25]), "=f"(ob[26]), "=f"(ob[27]), "=f"(ob[28]), "=f"(ob[29]), "=f"(ob[30]), "=f"(ob[31])
                        : "r"((unsigned int)tmem_o + 96 + lane_q));
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    ob[0] = ob[0] * alpha;
                    ob[1] = ob[1] * alpha;
                    ob[2] = ob[2] * alpha;
                    ob[3] = ob[3] * alpha;
                    ob[4] = ob[4] * alpha;
                    ob[5] = ob[5] * alpha;
                    ob[6] = ob[6] * alpha;
                    ob[7] = ob[7] * alpha;
                    ob[8] = ob[8] * alpha;
                    ob[9] = ob[9] * alpha;
                    ob[10] = ob[10] * alpha;
                    ob[11] = ob[11] * alpha;
                    ob[12] = ob[12] * alpha;
                    ob[13] = ob[13] * alpha;
                    ob[14] = ob[14] * alpha;
                    ob[15] = ob[15] * alpha;
                    ob[16] = ob[16] * alpha;
                    ob[17] = ob[17] * alpha;
                    ob[18] = ob[18] * alpha;
                    ob[19] = ob[19] * alpha;
                    ob[20] = ob[20] * alpha;
                    ob[21] = ob[21] * alpha;
                    ob[22] = ob[22] * alpha;
                    ob[23] = ob[23] * alpha;
                    ob[24] = ob[24] * alpha;
                    ob[25] = ob[25] * alpha;
                    ob[26] = ob[26] * alpha;
                    ob[27] = ob[27] * alpha;
                    ob[28] = ob[28] * alpha;
                    ob[29] = ob[29] * alpha;
                    ob[30] = ob[30] * alpha;
                    ob[31] = ob[31] * alpha;
                    tmem_st_x32_f32((unsigned int)tmem_o + 96 + lane_q, ob);
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                        : "=f"(ob[0]), "=f"(ob[1]), "=f"(ob[2]), "=f"(ob[3]), "=f"(ob[4]), "=f"(ob[5]), "=f"(ob[6]), "=f"(ob[7]), "=f"(ob[8]), "=f"(ob[9]), "=f"(ob[10]), "=f"(ob[11]), "=f"(ob[12]), "=f"(ob[13]), "=f"(ob[14]), "=f"(ob[15]), "=f"(ob[16]), "=f"(ob[17]), "=f"(ob[18]), "=f"(ob[19]), "=f"(ob[20]), "=f"(ob[21]), "=f"(ob[22]), "=f"(ob[23]), "=f"(ob[24]), "=f"(ob[25]), "=f"(ob[26]), "=f"(ob[27]), "=f"(ob[28]), "=f"(ob[29]), "=f"(ob[30]), "=f"(ob[31])
                        : "r"((unsigned int)tmem_o + 128 + lane_q));
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    ob[0] = ob[0] * alpha;
                    ob[1] = ob[1] * alpha;
                    ob[2] = ob[2] * alpha;
                    ob[3] = ob[3] * alpha;
                    ob[4] = ob[4] * alpha;
                    ob[5] = ob[5] * alpha;
                    ob[6] = ob[6] * alpha;
                    ob[7] = ob[7] * alpha;
                    ob[8] = ob[8] * alpha;
                    ob[9] = ob[9] * alpha;
                    ob[10] = ob[10] * alpha;
                    ob[11] = ob[11] * alpha;
                    ob[12] = ob[12] * alpha;
                    ob[13] = ob[13] * alpha;
                    ob[14] = ob[14] * alpha;
                    ob[15] = ob[15] * alpha;
                    ob[16] = ob[16] * alpha;
                    ob[17] = ob[17] * alpha;
                    ob[18] = ob[18] * alpha;
                    ob[19] = ob[19] * alpha;
                    ob[20] = ob[20] * alpha;
                    ob[21] = ob[21] * alpha;
                    ob[22] = ob[22] * alpha;
                    ob[23] = ob[23] * alpha;
                    ob[24] = ob[24] * alpha;
                    ob[25] = ob[25] * alpha;
                    ob[26] = ob[26] * alpha;
                    ob[27] = ob[27] * alpha;
                    ob[28] = ob[28] * alpha;
                    ob[29] = ob[29] * alpha;
                    ob[30] = ob[30] * alpha;
                    ob[31] = ob[31] * alpha;
                    tmem_st_x32_f32((unsigned int)tmem_o + 128 + lane_q, ob);
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                        : "=f"(ob[0]), "=f"(ob[1]), "=f"(ob[2]), "=f"(ob[3]), "=f"(ob[4]), "=f"(ob[5]), "=f"(ob[6]), "=f"(ob[7]), "=f"(ob[8]), "=f"(ob[9]), "=f"(ob[10]), "=f"(ob[11]), "=f"(ob[12]), "=f"(ob[13]), "=f"(ob[14]), "=f"(ob[15]), "=f"(ob[16]), "=f"(ob[17]), "=f"(ob[18]), "=f"(ob[19]), "=f"(ob[20]), "=f"(ob[21]), "=f"(ob[22]), "=f"(ob[23]), "=f"(ob[24]), "=f"(ob[25]), "=f"(ob[26]), "=f"(ob[27]), "=f"(ob[28]), "=f"(ob[29]), "=f"(ob[30]), "=f"(ob[31])
                        : "r"((unsigned int)tmem_o + 160 + lane_q));
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    ob[0] = ob[0] * alpha;
                    ob[1] = ob[1] * alpha;
                    ob[2] = ob[2] * alpha;
                    ob[3] = ob[3] * alpha;
                    ob[4] = ob[4] * alpha;
                    ob[5] = ob[5] * alpha;
                    ob[6] = ob[6] * alpha;
                    ob[7] = ob[7] * alpha;
                    ob[8] = ob[8] * alpha;
                    ob[9] = ob[9] * alpha;
                    ob[10] = ob[10] * alpha;
                    ob[11] = ob[11] * alpha;
                    ob[12] = ob[12] * alpha;
                    ob[13] = ob[13] * alpha;
                    ob[14] = ob[14] * alpha;
                    ob[15] = ob[15] * alpha;
                    ob[16] = ob[16] * alpha;
                    ob[17] = ob[17] * alpha;
                    ob[18] = ob[18] * alpha;
                    ob[19] = ob[19] * alpha;
                    ob[20] = ob[20] * alpha;
                    ob[21] = ob[21] * alpha;
                    ob[22] = ob[22] * alpha;
                    ob[23] = ob[23] * alpha;
                    ob[24] = ob[24] * alpha;
                    ob[25] = ob[25] * alpha;
                    ob[26] = ob[26] * alpha;
                    ob[27] = ob[27] * alpha;
                    ob[28] = ob[28] * alpha;
                    ob[29] = ob[29] * alpha;
                    ob[30] = ob[30] * alpha;
                    ob[31] = ob[31] * alpha;
                    tmem_st_x32_f32((unsigned int)tmem_o + 160 + lane_q, ob);
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                        : "=f"(ob[0]), "=f"(ob[1]), "=f"(ob[2]), "=f"(ob[3]), "=f"(ob[4]), "=f"(ob[5]), "=f"(ob[6]), "=f"(ob[7]), "=f"(ob[8]), "=f"(ob[9]), "=f"(ob[10]), "=f"(ob[11]), "=f"(ob[12]), "=f"(ob[13]), "=f"(ob[14]), "=f"(ob[15]), "=f"(ob[16]), "=f"(ob[17]), "=f"(ob[18]), "=f"(ob[19]), "=f"(ob[20]), "=f"(ob[21]), "=f"(ob[22]), "=f"(ob[23]), "=f"(ob[24]), "=f"(ob[25]), "=f"(ob[26]), "=f"(ob[27]), "=f"(ob[28]), "=f"(ob[29]), "=f"(ob[30]), "=f"(ob[31])
                        : "r"((unsigned int)tmem_o + 192 + lane_q));
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    ob[0] = ob[0] * alpha;
                    ob[1] = ob[1] * alpha;
                    ob[2] = ob[2] * alpha;
                    ob[3] = ob[3] * alpha;
                    ob[4] = ob[4] * alpha;
                    ob[5] = ob[5] * alpha;
                    ob[6] = ob[6] * alpha;
                    ob[7] = ob[7] * alpha;
                    ob[8] = ob[8] * alpha;
                    ob[9] = ob[9] * alpha;
                    ob[10] = ob[10] * alpha;
                    ob[11] = ob[11] * alpha;
                    ob[12] = ob[12] * alpha;
                    ob[13] = ob[13] * alpha;
                    ob[14] = ob[14] * alpha;
                    ob[15] = ob[15] * alpha;
                    ob[16] = ob[16] * alpha;
                    ob[17] = ob[17] * alpha;
                    ob[18] = ob[18] * alpha;
                    ob[19] = ob[19] * alpha;
                    ob[20] = ob[20] * alpha;
                    ob[21] = ob[21] * alpha;
                    ob[22] = ob[22] * alpha;
                    ob[23] = ob[23] * alpha;
                    ob[24] = ob[24] * alpha;
                    ob[25] = ob[25] * alpha;
                    ob[26] = ob[26] * alpha;
                    ob[27] = ob[27] * alpha;
                    ob[28] = ob[28] * alpha;
                    ob[29] = ob[29] * alpha;
                    ob[30] = ob[30] * alpha;
                    ob[31] = ob[31] * alpha;
                    tmem_st_x32_f32((unsigned int)tmem_o + 192 + lane_q, ob);
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                        : "=f"(ob[0]), "=f"(ob[1]), "=f"(ob[2]), "=f"(ob[3]), "=f"(ob[4]), "=f"(ob[5]), "=f"(ob[6]), "=f"(ob[7]), "=f"(ob[8]), "=f"(ob[9]), "=f"(ob[10]), "=f"(ob[11]), "=f"(ob[12]), "=f"(ob[13]), "=f"(ob[14]), "=f"(ob[15]), "=f"(ob[16]), "=f"(ob[17]), "=f"(ob[18]), "=f"(ob[19]), "=f"(ob[20]), "=f"(ob[21]), "=f"(ob[22]), "=f"(ob[23]), "=f"(ob[24]), "=f"(ob[25]), "=f"(ob[26]), "=f"(ob[27]), "=f"(ob[28]), "=f"(ob[29]), "=f"(ob[30]), "=f"(ob[31])
                        : "r"((unsigned int)tmem_o + 224 + lane_q));
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    ob[0] = ob[0] * alpha;
                    ob[1] = ob[1] * alpha;
                    ob[2] = ob[2] * alpha;
                    ob[3] = ob[3] * alpha;
                    ob[4] = ob[4] * alpha;
                    ob[5] = ob[5] * alpha;
                    ob[6] = ob[6] * alpha;
                    ob[7] = ob[7] * alpha;
                    ob[8] = ob[8] * alpha;
                    ob[9] = ob[9] * alpha;
                    ob[10] = ob[10] * alpha;
                    ob[11] = ob[11] * alpha;
                    ob[12] = ob[12] * alpha;
                    ob[13] = ob[13] * alpha;
                    ob[14] = ob[14] * alpha;
                    ob[15] = ob[15] * alpha;
                    ob[16] = ob[16] * alpha;
                    ob[17] = ob[17] * alpha;
                    ob[18] = ob[18] * alpha;
                    ob[19] = ob[19] * alpha;
                    ob[20] = ob[20] * alpha;
                    ob[21] = ob[21] * alpha;
                    ob[22] = ob[22] * alpha;
                    ob[23] = ob[23] * alpha;
                    ob[24] = ob[24] * alpha;
                    ob[25] = ob[25] * alpha;
                    ob[26] = ob[26] * alpha;
                    ob[27] = ob[27] * alpha;
                    ob[28] = ob[28] * alpha;
                    ob[29] = ob[29] * alpha;
                    ob[30] = ob[30] * alpha;
                    ob[31] = ob[31] * alpha;
                    tmem_st_x32_f32((unsigned int)tmem_o + 224 + lane_q, ob);
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                }
                int _stage_p_empty_1 = (int)((unsigned int)i % 2);
                int _parity_p_empty_1 = (int)((unsigned int)i / 2 % 2) ^ 1;
                mbarrier_wait(p_empty_addr + (_stage_p_empty_1) * 8, _parity_p_empty_1);
                asm volatile("tcgen05.fence::after_thread_sync;");
                asm volatile(
                    "tcgen05.st.sync.aligned.32x32b.x4.b32"
                    " [%0], {%1, %2, %3, %4};"
                    :: "r"((unsigned int)tmem_p + (unsigned int)(16 * (i & 1) + 4 * w) + lane_q), "r"(pv[0]), "r"(pv[1]), "r"(pv[2]), "r"(pv[3]));
                asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;");
                __syncwarp();
                if (elect_sync()) {
                    mbarrier_arrive(p_full_addr + ((int)((unsigned int)i % 2)) * 8);
                }
            }
            int _stage_p_empty_2 = (int)((unsigned int)(tiles - 1) % 2);
            int _parity_p_empty_2 = (int)((unsigned int)(tiles - 1) / 2 % 2);
            mbarrier_wait(p_empty_addr + (_stage_p_empty_2) * 8, _parity_p_empty_2);
            asm volatile("tcgen05.fence::after_thread_sync;");
            float inv = ((l == 0.0f) ? 0.0f : 1.0f / l);
            int head_row = row_g * 32 + lane;
            asm volatile(
                "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                : "=f"(ob[0]), "=f"(ob[1]), "=f"(ob[2]), "=f"(ob[3]), "=f"(ob[4]), "=f"(ob[5]), "=f"(ob[6]), "=f"(ob[7]), "=f"(ob[8]), "=f"(ob[9]), "=f"(ob[10]), "=f"(ob[11]), "=f"(ob[12]), "=f"(ob[13]), "=f"(ob[14]), "=f"(ob[15]), "=f"(ob[16]), "=f"(ob[17]), "=f"(ob[18]), "=f"(ob[19]), "=f"(ob[20]), "=f"(ob[21]), "=f"(ob[22]), "=f"(ob[23]), "=f"(ob[24]), "=f"(ob[25]), "=f"(ob[26]), "=f"(ob[27]), "=f"(ob[28]), "=f"(ob[29]), "=f"(ob[30]), "=f"(ob[31])
                : "r"((unsigned int)(tmem_o) + lane_q));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            if (row_g < num_rows) {
                if (gridDim.y == 1) {
                    ob[0] = ob[0] * (inv * out_scale);
                    ob[1] = ob[1] * (inv * out_scale);
                    ob[2] = ob[2] * (inv * out_scale);
                    ob[3] = ob[3] * (inv * out_scale);
                    ob[4] = ob[4] * (inv * out_scale);
                    ob[5] = ob[5] * (inv * out_scale);
                    ob[6] = ob[6] * (inv * out_scale);
                    ob[7] = ob[7] * (inv * out_scale);
                    ob[8] = ob[8] * (inv * out_scale);
                    ob[9] = ob[9] * (inv * out_scale);
                    ob[10] = ob[10] * (inv * out_scale);
                    ob[11] = ob[11] * (inv * out_scale);
                    ob[12] = ob[12] * (inv * out_scale);
                    ob[13] = ob[13] * (inv * out_scale);
                    ob[14] = ob[14] * (inv * out_scale);
                    ob[15] = ob[15] * (inv * out_scale);
                    ob[16] = ob[16] * (inv * out_scale);
                    ob[17] = ob[17] * (inv * out_scale);
                    ob[18] = ob[18] * (inv * out_scale);
                    ob[19] = ob[19] * (inv * out_scale);
                    ob[20] = ob[20] * (inv * out_scale);
                    ob[21] = ob[21] * (inv * out_scale);
                    ob[22] = ob[22] * (inv * out_scale);
                    ob[23] = ob[23] * (inv * out_scale);
                    ob[24] = ob[24] * (inv * out_scale);
                    ob[25] = ob[25] * (inv * out_scale);
                    ob[26] = ob[26] * (inv * out_scale);
                    ob[27] = ob[27] * (inv * out_scale);
                    ob[28] = ob[28] * (inv * out_scale);
                    ob[29] = ob[29] * (inv * out_scale);
                    ob[30] = ob[30] * (inv * out_scale);
                    ob[31] = ob[31] * (inv * out_scale);
                    unsigned int packed_0[16];
                    #pragma unroll
                    for (int _lp = 0; _lp < 16; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ob[_lp*2 + 0], ob[_lp*2+1 + 0]));
                        packed_0[_lp] = *(uint32_t*)&_bf2;
                    }
                    reinterpret_cast<int4*>(out + (head_row * 128))[0] = reinterpret_cast<int4*>(packed_0)[0];
                    reinterpret_cast<int4*>(out + (head_row * 128 + 4))[0] = reinterpret_cast<int4*>(packed_0 + (4))[0];
                    reinterpret_cast<int4*>(out + (head_row * 128 + 8))[0] = reinterpret_cast<int4*>(packed_0 + (8))[0];
                    reinterpret_cast<int4*>(out + (head_row * 128 + 12))[0] = reinterpret_cast<int4*>(packed_0 + (12))[0];
                } else {
                    ob[0] = ob[0] * inv;
                    ob[1] = ob[1] * inv;
                    ob[2] = ob[2] * inv;
                    ob[3] = ob[3] * inv;
                    ob[4] = ob[4] * inv;
                    ob[5] = ob[5] * inv;
                    ob[6] = ob[6] * inv;
                    ob[7] = ob[7] * inv;
                    ob[8] = ob[8] * inv;
                    ob[9] = ob[9] * inv;
                    ob[10] = ob[10] * inv;
                    ob[11] = ob[11] * inv;
                    ob[12] = ob[12] * inv;
                    ob[13] = ob[13] * inv;
                    ob[14] = ob[14] * inv;
                    ob[15] = ob[15] * inv;
                    ob[16] = ob[16] * inv;
                    ob[17] = ob[17] * inv;
                    ob[18] = ob[18] * inv;
                    ob[19] = ob[19] * inv;
                    ob[20] = ob[20] * inv;
                    ob[21] = ob[21] * inv;
                    ob[22] = ob[22] * inv;
                    ob[23] = ob[23] * inv;
                    ob[24] = ob[24] * inv;
                    ob[25] = ob[25] * inv;
                    ob[26] = ob[26] * inv;
                    ob[27] = ob[27] * inv;
                    ob[28] = ob[28] * inv;
                    ob[29] = ob[29] * inv;
                    ob[30] = ob[30] * inv;
                    ob[31] = ob[31] * inv;
                    unsigned int wpacked_0[16];
                    #pragma unroll
                    for (int _lp = 0; _lp < 16; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ob[_lp*2 + 0], ob[_lp*2+1 + 0]));
                        wpacked_0[_lp] = *(uint32_t*)&_bf2;
                    }
                    int ws_word_0 = (blockIdx.y * num_rows * 32 + head_row) * 128;
                    reinterpret_cast<int4*>(ws_o + (ws_word_0))[0] = reinterpret_cast<int4*>(wpacked_0)[0];
                    reinterpret_cast<int4*>(ws_o + (ws_word_0 + 4))[0] = reinterpret_cast<int4*>(wpacked_0 + (4))[0];
                    reinterpret_cast<int4*>(ws_o + (ws_word_0 + 8))[0] = reinterpret_cast<int4*>(wpacked_0 + (8))[0];
                    reinterpret_cast<int4*>(ws_o + (ws_word_0 + 12))[0] = reinterpret_cast<int4*>(wpacked_0 + (12))[0];
                }
            }
            asm volatile(
                "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                : "=f"(ob[0]), "=f"(ob[1]), "=f"(ob[2]), "=f"(ob[3]), "=f"(ob[4]), "=f"(ob[5]), "=f"(ob[6]), "=f"(ob[7]), "=f"(ob[8]), "=f"(ob[9]), "=f"(ob[10]), "=f"(ob[11]), "=f"(ob[12]), "=f"(ob[13]), "=f"(ob[14]), "=f"(ob[15]), "=f"(ob[16]), "=f"(ob[17]), "=f"(ob[18]), "=f"(ob[19]), "=f"(ob[20]), "=f"(ob[21]), "=f"(ob[22]), "=f"(ob[23]), "=f"(ob[24]), "=f"(ob[25]), "=f"(ob[26]), "=f"(ob[27]), "=f"(ob[28]), "=f"(ob[29]), "=f"(ob[30]), "=f"(ob[31])
                : "r"((unsigned int)tmem_o + 32 + lane_q));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            if (row_g < num_rows) {
                if (gridDim.y == 1) {
                    ob[0] = ob[0] * (inv * out_scale);
                    ob[1] = ob[1] * (inv * out_scale);
                    ob[2] = ob[2] * (inv * out_scale);
                    ob[3] = ob[3] * (inv * out_scale);
                    ob[4] = ob[4] * (inv * out_scale);
                    ob[5] = ob[5] * (inv * out_scale);
                    ob[6] = ob[6] * (inv * out_scale);
                    ob[7] = ob[7] * (inv * out_scale);
                    ob[8] = ob[8] * (inv * out_scale);
                    ob[9] = ob[9] * (inv * out_scale);
                    ob[10] = ob[10] * (inv * out_scale);
                    ob[11] = ob[11] * (inv * out_scale);
                    ob[12] = ob[12] * (inv * out_scale);
                    ob[13] = ob[13] * (inv * out_scale);
                    ob[14] = ob[14] * (inv * out_scale);
                    ob[15] = ob[15] * (inv * out_scale);
                    ob[16] = ob[16] * (inv * out_scale);
                    ob[17] = ob[17] * (inv * out_scale);
                    ob[18] = ob[18] * (inv * out_scale);
                    ob[19] = ob[19] * (inv * out_scale);
                    ob[20] = ob[20] * (inv * out_scale);
                    ob[21] = ob[21] * (inv * out_scale);
                    ob[22] = ob[22] * (inv * out_scale);
                    ob[23] = ob[23] * (inv * out_scale);
                    ob[24] = ob[24] * (inv * out_scale);
                    ob[25] = ob[25] * (inv * out_scale);
                    ob[26] = ob[26] * (inv * out_scale);
                    ob[27] = ob[27] * (inv * out_scale);
                    ob[28] = ob[28] * (inv * out_scale);
                    ob[29] = ob[29] * (inv * out_scale);
                    ob[30] = ob[30] * (inv * out_scale);
                    ob[31] = ob[31] * (inv * out_scale);
                    unsigned int packed_1[16];
                    #pragma unroll
                    for (int _lp = 0; _lp < 16; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ob[_lp*2 + 0], ob[_lp*2+1 + 0]));
                        packed_1[_lp] = *(uint32_t*)&_bf2;
                    }
                    reinterpret_cast<int4*>(out + (head_row * 128 + 16))[0] = reinterpret_cast<int4*>(packed_1)[0];
                    reinterpret_cast<int4*>(out + (head_row * 128 + 16 + 4))[0] = reinterpret_cast<int4*>(packed_1 + (4))[0];
                    reinterpret_cast<int4*>(out + (head_row * 128 + 16 + 8))[0] = reinterpret_cast<int4*>(packed_1 + (8))[0];
                    reinterpret_cast<int4*>(out + (head_row * 128 + 16 + 12))[0] = reinterpret_cast<int4*>(packed_1 + (12))[0];
                } else {
                    ob[0] = ob[0] * inv;
                    ob[1] = ob[1] * inv;
                    ob[2] = ob[2] * inv;
                    ob[3] = ob[3] * inv;
                    ob[4] = ob[4] * inv;
                    ob[5] = ob[5] * inv;
                    ob[6] = ob[6] * inv;
                    ob[7] = ob[7] * inv;
                    ob[8] = ob[8] * inv;
                    ob[9] = ob[9] * inv;
                    ob[10] = ob[10] * inv;
                    ob[11] = ob[11] * inv;
                    ob[12] = ob[12] * inv;
                    ob[13] = ob[13] * inv;
                    ob[14] = ob[14] * inv;
                    ob[15] = ob[15] * inv;
                    ob[16] = ob[16] * inv;
                    ob[17] = ob[17] * inv;
                    ob[18] = ob[18] * inv;
                    ob[19] = ob[19] * inv;
                    ob[20] = ob[20] * inv;
                    ob[21] = ob[21] * inv;
                    ob[22] = ob[22] * inv;
                    ob[23] = ob[23] * inv;
                    ob[24] = ob[24] * inv;
                    ob[25] = ob[25] * inv;
                    ob[26] = ob[26] * inv;
                    ob[27] = ob[27] * inv;
                    ob[28] = ob[28] * inv;
                    ob[29] = ob[29] * inv;
                    ob[30] = ob[30] * inv;
                    ob[31] = ob[31] * inv;
                    unsigned int wpacked_1[16];
                    #pragma unroll
                    for (int _lp = 0; _lp < 16; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ob[_lp*2 + 0], ob[_lp*2+1 + 0]));
                        wpacked_1[_lp] = *(uint32_t*)&_bf2;
                    }
                    int ws_word_1 = (blockIdx.y * num_rows * 32 + head_row) * 128 + 16;
                    reinterpret_cast<int4*>(ws_o + (ws_word_1))[0] = reinterpret_cast<int4*>(wpacked_1)[0];
                    reinterpret_cast<int4*>(ws_o + (ws_word_1 + 4))[0] = reinterpret_cast<int4*>(wpacked_1 + (4))[0];
                    reinterpret_cast<int4*>(ws_o + (ws_word_1 + 8))[0] = reinterpret_cast<int4*>(wpacked_1 + (8))[0];
                    reinterpret_cast<int4*>(ws_o + (ws_word_1 + 12))[0] = reinterpret_cast<int4*>(wpacked_1 + (12))[0];
                }
            }
            asm volatile(
                "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                : "=f"(ob[0]), "=f"(ob[1]), "=f"(ob[2]), "=f"(ob[3]), "=f"(ob[4]), "=f"(ob[5]), "=f"(ob[6]), "=f"(ob[7]), "=f"(ob[8]), "=f"(ob[9]), "=f"(ob[10]), "=f"(ob[11]), "=f"(ob[12]), "=f"(ob[13]), "=f"(ob[14]), "=f"(ob[15]), "=f"(ob[16]), "=f"(ob[17]), "=f"(ob[18]), "=f"(ob[19]), "=f"(ob[20]), "=f"(ob[21]), "=f"(ob[22]), "=f"(ob[23]), "=f"(ob[24]), "=f"(ob[25]), "=f"(ob[26]), "=f"(ob[27]), "=f"(ob[28]), "=f"(ob[29]), "=f"(ob[30]), "=f"(ob[31])
                : "r"((unsigned int)tmem_o + 64 + lane_q));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            if (row_g < num_rows) {
                if (gridDim.y == 1) {
                    ob[0] = ob[0] * (inv * out_scale);
                    ob[1] = ob[1] * (inv * out_scale);
                    ob[2] = ob[2] * (inv * out_scale);
                    ob[3] = ob[3] * (inv * out_scale);
                    ob[4] = ob[4] * (inv * out_scale);
                    ob[5] = ob[5] * (inv * out_scale);
                    ob[6] = ob[6] * (inv * out_scale);
                    ob[7] = ob[7] * (inv * out_scale);
                    ob[8] = ob[8] * (inv * out_scale);
                    ob[9] = ob[9] * (inv * out_scale);
                    ob[10] = ob[10] * (inv * out_scale);
                    ob[11] = ob[11] * (inv * out_scale);
                    ob[12] = ob[12] * (inv * out_scale);
                    ob[13] = ob[13] * (inv * out_scale);
                    ob[14] = ob[14] * (inv * out_scale);
                    ob[15] = ob[15] * (inv * out_scale);
                    ob[16] = ob[16] * (inv * out_scale);
                    ob[17] = ob[17] * (inv * out_scale);
                    ob[18] = ob[18] * (inv * out_scale);
                    ob[19] = ob[19] * (inv * out_scale);
                    ob[20] = ob[20] * (inv * out_scale);
                    ob[21] = ob[21] * (inv * out_scale);
                    ob[22] = ob[22] * (inv * out_scale);
                    ob[23] = ob[23] * (inv * out_scale);
                    ob[24] = ob[24] * (inv * out_scale);
                    ob[25] = ob[25] * (inv * out_scale);
                    ob[26] = ob[26] * (inv * out_scale);
                    ob[27] = ob[27] * (inv * out_scale);
                    ob[28] = ob[28] * (inv * out_scale);
                    ob[29] = ob[29] * (inv * out_scale);
                    ob[30] = ob[30] * (inv * out_scale);
                    ob[31] = ob[31] * (inv * out_scale);
                    unsigned int packed_2[16];
                    #pragma unroll
                    for (int _lp = 0; _lp < 16; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ob[_lp*2 + 0], ob[_lp*2+1 + 0]));
                        packed_2[_lp] = *(uint32_t*)&_bf2;
                    }
                    reinterpret_cast<int4*>(out + (head_row * 128 + 32))[0] = reinterpret_cast<int4*>(packed_2)[0];
                    reinterpret_cast<int4*>(out + (head_row * 128 + 32 + 4))[0] = reinterpret_cast<int4*>(packed_2 + (4))[0];
                    reinterpret_cast<int4*>(out + (head_row * 128 + 32 + 8))[0] = reinterpret_cast<int4*>(packed_2 + (8))[0];
                    reinterpret_cast<int4*>(out + (head_row * 128 + 32 + 12))[0] = reinterpret_cast<int4*>(packed_2 + (12))[0];
                } else {
                    ob[0] = ob[0] * inv;
                    ob[1] = ob[1] * inv;
                    ob[2] = ob[2] * inv;
                    ob[3] = ob[3] * inv;
                    ob[4] = ob[4] * inv;
                    ob[5] = ob[5] * inv;
                    ob[6] = ob[6] * inv;
                    ob[7] = ob[7] * inv;
                    ob[8] = ob[8] * inv;
                    ob[9] = ob[9] * inv;
                    ob[10] = ob[10] * inv;
                    ob[11] = ob[11] * inv;
                    ob[12] = ob[12] * inv;
                    ob[13] = ob[13] * inv;
                    ob[14] = ob[14] * inv;
                    ob[15] = ob[15] * inv;
                    ob[16] = ob[16] * inv;
                    ob[17] = ob[17] * inv;
                    ob[18] = ob[18] * inv;
                    ob[19] = ob[19] * inv;
                    ob[20] = ob[20] * inv;
                    ob[21] = ob[21] * inv;
                    ob[22] = ob[22] * inv;
                    ob[23] = ob[23] * inv;
                    ob[24] = ob[24] * inv;
                    ob[25] = ob[25] * inv;
                    ob[26] = ob[26] * inv;
                    ob[27] = ob[27] * inv;
                    ob[28] = ob[28] * inv;
                    ob[29] = ob[29] * inv;
                    ob[30] = ob[30] * inv;
                    ob[31] = ob[31] * inv;
                    unsigned int wpacked_2[16];
                    #pragma unroll
                    for (int _lp = 0; _lp < 16; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ob[_lp*2 + 0], ob[_lp*2+1 + 0]));
                        wpacked_2[_lp] = *(uint32_t*)&_bf2;
                    }
                    int ws_word_2 = (blockIdx.y * num_rows * 32 + head_row) * 128 + 32;
                    reinterpret_cast<int4*>(ws_o + (ws_word_2))[0] = reinterpret_cast<int4*>(wpacked_2)[0];
                    reinterpret_cast<int4*>(ws_o + (ws_word_2 + 4))[0] = reinterpret_cast<int4*>(wpacked_2 + (4))[0];
                    reinterpret_cast<int4*>(ws_o + (ws_word_2 + 8))[0] = reinterpret_cast<int4*>(wpacked_2 + (8))[0];
                    reinterpret_cast<int4*>(ws_o + (ws_word_2 + 12))[0] = reinterpret_cast<int4*>(wpacked_2 + (12))[0];
                }
            }
            asm volatile(
                "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                : "=f"(ob[0]), "=f"(ob[1]), "=f"(ob[2]), "=f"(ob[3]), "=f"(ob[4]), "=f"(ob[5]), "=f"(ob[6]), "=f"(ob[7]), "=f"(ob[8]), "=f"(ob[9]), "=f"(ob[10]), "=f"(ob[11]), "=f"(ob[12]), "=f"(ob[13]), "=f"(ob[14]), "=f"(ob[15]), "=f"(ob[16]), "=f"(ob[17]), "=f"(ob[18]), "=f"(ob[19]), "=f"(ob[20]), "=f"(ob[21]), "=f"(ob[22]), "=f"(ob[23]), "=f"(ob[24]), "=f"(ob[25]), "=f"(ob[26]), "=f"(ob[27]), "=f"(ob[28]), "=f"(ob[29]), "=f"(ob[30]), "=f"(ob[31])
                : "r"((unsigned int)tmem_o + 96 + lane_q));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            if (row_g < num_rows) {
                if (gridDim.y == 1) {
                    ob[0] = ob[0] * (inv * out_scale);
                    ob[1] = ob[1] * (inv * out_scale);
                    ob[2] = ob[2] * (inv * out_scale);
                    ob[3] = ob[3] * (inv * out_scale);
                    ob[4] = ob[4] * (inv * out_scale);
                    ob[5] = ob[5] * (inv * out_scale);
                    ob[6] = ob[6] * (inv * out_scale);
                    ob[7] = ob[7] * (inv * out_scale);
                    ob[8] = ob[8] * (inv * out_scale);
                    ob[9] = ob[9] * (inv * out_scale);
                    ob[10] = ob[10] * (inv * out_scale);
                    ob[11] = ob[11] * (inv * out_scale);
                    ob[12] = ob[12] * (inv * out_scale);
                    ob[13] = ob[13] * (inv * out_scale);
                    ob[14] = ob[14] * (inv * out_scale);
                    ob[15] = ob[15] * (inv * out_scale);
                    ob[16] = ob[16] * (inv * out_scale);
                    ob[17] = ob[17] * (inv * out_scale);
                    ob[18] = ob[18] * (inv * out_scale);
                    ob[19] = ob[19] * (inv * out_scale);
                    ob[20] = ob[20] * (inv * out_scale);
                    ob[21] = ob[21] * (inv * out_scale);
                    ob[22] = ob[22] * (inv * out_scale);
                    ob[23] = ob[23] * (inv * out_scale);
                    ob[24] = ob[24] * (inv * out_scale);
                    ob[25] = ob[25] * (inv * out_scale);
                    ob[26] = ob[26] * (inv * out_scale);
                    ob[27] = ob[27] * (inv * out_scale);
                    ob[28] = ob[28] * (inv * out_scale);
                    ob[29] = ob[29] * (inv * out_scale);
                    ob[30] = ob[30] * (inv * out_scale);
                    ob[31] = ob[31] * (inv * out_scale);
                    unsigned int packed_3[16];
                    #pragma unroll
                    for (int _lp = 0; _lp < 16; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ob[_lp*2 + 0], ob[_lp*2+1 + 0]));
                        packed_3[_lp] = *(uint32_t*)&_bf2;
                    }
                    reinterpret_cast<int4*>(out + (head_row * 128 + 48))[0] = reinterpret_cast<int4*>(packed_3)[0];
                    reinterpret_cast<int4*>(out + (head_row * 128 + 48 + 4))[0] = reinterpret_cast<int4*>(packed_3 + (4))[0];
                    reinterpret_cast<int4*>(out + (head_row * 128 + 48 + 8))[0] = reinterpret_cast<int4*>(packed_3 + (8))[0];
                    reinterpret_cast<int4*>(out + (head_row * 128 + 48 + 12))[0] = reinterpret_cast<int4*>(packed_3 + (12))[0];
                } else {
                    ob[0] = ob[0] * inv;
                    ob[1] = ob[1] * inv;
                    ob[2] = ob[2] * inv;
                    ob[3] = ob[3] * inv;
                    ob[4] = ob[4] * inv;
                    ob[5] = ob[5] * inv;
                    ob[6] = ob[6] * inv;
                    ob[7] = ob[7] * inv;
                    ob[8] = ob[8] * inv;
                    ob[9] = ob[9] * inv;
                    ob[10] = ob[10] * inv;
                    ob[11] = ob[11] * inv;
                    ob[12] = ob[12] * inv;
                    ob[13] = ob[13] * inv;
                    ob[14] = ob[14] * inv;
                    ob[15] = ob[15] * inv;
                    ob[16] = ob[16] * inv;
                    ob[17] = ob[17] * inv;
                    ob[18] = ob[18] * inv;
                    ob[19] = ob[19] * inv;
                    ob[20] = ob[20] * inv;
                    ob[21] = ob[21] * inv;
                    ob[22] = ob[22] * inv;
                    ob[23] = ob[23] * inv;
                    ob[24] = ob[24] * inv;
                    ob[25] = ob[25] * inv;
                    ob[26] = ob[26] * inv;
                    ob[27] = ob[27] * inv;
                    ob[28] = ob[28] * inv;
                    ob[29] = ob[29] * inv;
                    ob[30] = ob[30] * inv;
                    ob[31] = ob[31] * inv;
                    unsigned int wpacked_3[16];
                    #pragma unroll
                    for (int _lp = 0; _lp < 16; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ob[_lp*2 + 0], ob[_lp*2+1 + 0]));
                        wpacked_3[_lp] = *(uint32_t*)&_bf2;
                    }
                    int ws_word_3 = (blockIdx.y * num_rows * 32 + head_row) * 128 + 48;
                    reinterpret_cast<int4*>(ws_o + (ws_word_3))[0] = reinterpret_cast<int4*>(wpacked_3)[0];
                    reinterpret_cast<int4*>(ws_o + (ws_word_3 + 4))[0] = reinterpret_cast<int4*>(wpacked_3 + (4))[0];
                    reinterpret_cast<int4*>(ws_o + (ws_word_3 + 8))[0] = reinterpret_cast<int4*>(wpacked_3 + (8))[0];
                    reinterpret_cast<int4*>(ws_o + (ws_word_3 + 12))[0] = reinterpret_cast<int4*>(wpacked_3 + (12))[0];
                }
            }
            asm volatile(
                "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                : "=f"(ob[0]), "=f"(ob[1]), "=f"(ob[2]), "=f"(ob[3]), "=f"(ob[4]), "=f"(ob[5]), "=f"(ob[6]), "=f"(ob[7]), "=f"(ob[8]), "=f"(ob[9]), "=f"(ob[10]), "=f"(ob[11]), "=f"(ob[12]), "=f"(ob[13]), "=f"(ob[14]), "=f"(ob[15]), "=f"(ob[16]), "=f"(ob[17]), "=f"(ob[18]), "=f"(ob[19]), "=f"(ob[20]), "=f"(ob[21]), "=f"(ob[22]), "=f"(ob[23]), "=f"(ob[24]), "=f"(ob[25]), "=f"(ob[26]), "=f"(ob[27]), "=f"(ob[28]), "=f"(ob[29]), "=f"(ob[30]), "=f"(ob[31])
                : "r"((unsigned int)tmem_o + 128 + lane_q));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            if (row_g < num_rows) {
                if (gridDim.y == 1) {
                    ob[0] = ob[0] * (inv * out_scale);
                    ob[1] = ob[1] * (inv * out_scale);
                    ob[2] = ob[2] * (inv * out_scale);
                    ob[3] = ob[3] * (inv * out_scale);
                    ob[4] = ob[4] * (inv * out_scale);
                    ob[5] = ob[5] * (inv * out_scale);
                    ob[6] = ob[6] * (inv * out_scale);
                    ob[7] = ob[7] * (inv * out_scale);
                    ob[8] = ob[8] * (inv * out_scale);
                    ob[9] = ob[9] * (inv * out_scale);
                    ob[10] = ob[10] * (inv * out_scale);
                    ob[11] = ob[11] * (inv * out_scale);
                    ob[12] = ob[12] * (inv * out_scale);
                    ob[13] = ob[13] * (inv * out_scale);
                    ob[14] = ob[14] * (inv * out_scale);
                    ob[15] = ob[15] * (inv * out_scale);
                    ob[16] = ob[16] * (inv * out_scale);
                    ob[17] = ob[17] * (inv * out_scale);
                    ob[18] = ob[18] * (inv * out_scale);
                    ob[19] = ob[19] * (inv * out_scale);
                    ob[20] = ob[20] * (inv * out_scale);
                    ob[21] = ob[21] * (inv * out_scale);
                    ob[22] = ob[22] * (inv * out_scale);
                    ob[23] = ob[23] * (inv * out_scale);
                    ob[24] = ob[24] * (inv * out_scale);
                    ob[25] = ob[25] * (inv * out_scale);
                    ob[26] = ob[26] * (inv * out_scale);
                    ob[27] = ob[27] * (inv * out_scale);
                    ob[28] = ob[28] * (inv * out_scale);
                    ob[29] = ob[29] * (inv * out_scale);
                    ob[30] = ob[30] * (inv * out_scale);
                    ob[31] = ob[31] * (inv * out_scale);
                    unsigned int packed_4[16];
                    #pragma unroll
                    for (int _lp = 0; _lp < 16; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ob[_lp*2 + 0], ob[_lp*2+1 + 0]));
                        packed_4[_lp] = *(uint32_t*)&_bf2;
                    }
                    reinterpret_cast<int4*>(out + (head_row * 128 + 64))[0] = reinterpret_cast<int4*>(packed_4)[0];
                    reinterpret_cast<int4*>(out + (head_row * 128 + 64 + 4))[0] = reinterpret_cast<int4*>(packed_4 + (4))[0];
                    reinterpret_cast<int4*>(out + (head_row * 128 + 64 + 8))[0] = reinterpret_cast<int4*>(packed_4 + (8))[0];
                    reinterpret_cast<int4*>(out + (head_row * 128 + 64 + 12))[0] = reinterpret_cast<int4*>(packed_4 + (12))[0];
                } else {
                    ob[0] = ob[0] * inv;
                    ob[1] = ob[1] * inv;
                    ob[2] = ob[2] * inv;
                    ob[3] = ob[3] * inv;
                    ob[4] = ob[4] * inv;
                    ob[5] = ob[5] * inv;
                    ob[6] = ob[6] * inv;
                    ob[7] = ob[7] * inv;
                    ob[8] = ob[8] * inv;
                    ob[9] = ob[9] * inv;
                    ob[10] = ob[10] * inv;
                    ob[11] = ob[11] * inv;
                    ob[12] = ob[12] * inv;
                    ob[13] = ob[13] * inv;
                    ob[14] = ob[14] * inv;
                    ob[15] = ob[15] * inv;
                    ob[16] = ob[16] * inv;
                    ob[17] = ob[17] * inv;
                    ob[18] = ob[18] * inv;
                    ob[19] = ob[19] * inv;
                    ob[20] = ob[20] * inv;
                    ob[21] = ob[21] * inv;
                    ob[22] = ob[22] * inv;
                    ob[23] = ob[23] * inv;
                    ob[24] = ob[24] * inv;
                    ob[25] = ob[25] * inv;
                    ob[26] = ob[26] * inv;
                    ob[27] = ob[27] * inv;
                    ob[28] = ob[28] * inv;
                    ob[29] = ob[29] * inv;
                    ob[30] = ob[30] * inv;
                    ob[31] = ob[31] * inv;
                    unsigned int wpacked_4[16];
                    #pragma unroll
                    for (int _lp = 0; _lp < 16; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ob[_lp*2 + 0], ob[_lp*2+1 + 0]));
                        wpacked_4[_lp] = *(uint32_t*)&_bf2;
                    }
                    int ws_word_4 = (blockIdx.y * num_rows * 32 + head_row) * 128 + 64;
                    reinterpret_cast<int4*>(ws_o + (ws_word_4))[0] = reinterpret_cast<int4*>(wpacked_4)[0];
                    reinterpret_cast<int4*>(ws_o + (ws_word_4 + 4))[0] = reinterpret_cast<int4*>(wpacked_4 + (4))[0];
                    reinterpret_cast<int4*>(ws_o + (ws_word_4 + 8))[0] = reinterpret_cast<int4*>(wpacked_4 + (8))[0];
                    reinterpret_cast<int4*>(ws_o + (ws_word_4 + 12))[0] = reinterpret_cast<int4*>(wpacked_4 + (12))[0];
                }
            }
            asm volatile(
                "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                : "=f"(ob[0]), "=f"(ob[1]), "=f"(ob[2]), "=f"(ob[3]), "=f"(ob[4]), "=f"(ob[5]), "=f"(ob[6]), "=f"(ob[7]), "=f"(ob[8]), "=f"(ob[9]), "=f"(ob[10]), "=f"(ob[11]), "=f"(ob[12]), "=f"(ob[13]), "=f"(ob[14]), "=f"(ob[15]), "=f"(ob[16]), "=f"(ob[17]), "=f"(ob[18]), "=f"(ob[19]), "=f"(ob[20]), "=f"(ob[21]), "=f"(ob[22]), "=f"(ob[23]), "=f"(ob[24]), "=f"(ob[25]), "=f"(ob[26]), "=f"(ob[27]), "=f"(ob[28]), "=f"(ob[29]), "=f"(ob[30]), "=f"(ob[31])
                : "r"((unsigned int)tmem_o + 160 + lane_q));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            if (row_g < num_rows) {
                if (gridDim.y == 1) {
                    ob[0] = ob[0] * (inv * out_scale);
                    ob[1] = ob[1] * (inv * out_scale);
                    ob[2] = ob[2] * (inv * out_scale);
                    ob[3] = ob[3] * (inv * out_scale);
                    ob[4] = ob[4] * (inv * out_scale);
                    ob[5] = ob[5] * (inv * out_scale);
                    ob[6] = ob[6] * (inv * out_scale);
                    ob[7] = ob[7] * (inv * out_scale);
                    ob[8] = ob[8] * (inv * out_scale);
                    ob[9] = ob[9] * (inv * out_scale);
                    ob[10] = ob[10] * (inv * out_scale);
                    ob[11] = ob[11] * (inv * out_scale);
                    ob[12] = ob[12] * (inv * out_scale);
                    ob[13] = ob[13] * (inv * out_scale);
                    ob[14] = ob[14] * (inv * out_scale);
                    ob[15] = ob[15] * (inv * out_scale);
                    ob[16] = ob[16] * (inv * out_scale);
                    ob[17] = ob[17] * (inv * out_scale);
                    ob[18] = ob[18] * (inv * out_scale);
                    ob[19] = ob[19] * (inv * out_scale);
                    ob[20] = ob[20] * (inv * out_scale);
                    ob[21] = ob[21] * (inv * out_scale);
                    ob[22] = ob[22] * (inv * out_scale);
                    ob[23] = ob[23] * (inv * out_scale);
                    ob[24] = ob[24] * (inv * out_scale);
                    ob[25] = ob[25] * (inv * out_scale);
                    ob[26] = ob[26] * (inv * out_scale);
                    ob[27] = ob[27] * (inv * out_scale);
                    ob[28] = ob[28] * (inv * out_scale);
                    ob[29] = ob[29] * (inv * out_scale);
                    ob[30] = ob[30] * (inv * out_scale);
                    ob[31] = ob[31] * (inv * out_scale);
                    unsigned int packed_5[16];
                    #pragma unroll
                    for (int _lp = 0; _lp < 16; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ob[_lp*2 + 0], ob[_lp*2+1 + 0]));
                        packed_5[_lp] = *(uint32_t*)&_bf2;
                    }
                    reinterpret_cast<int4*>(out + (head_row * 128 + 80))[0] = reinterpret_cast<int4*>(packed_5)[0];
                    reinterpret_cast<int4*>(out + (head_row * 128 + 80 + 4))[0] = reinterpret_cast<int4*>(packed_5 + (4))[0];
                    reinterpret_cast<int4*>(out + (head_row * 128 + 80 + 8))[0] = reinterpret_cast<int4*>(packed_5 + (8))[0];
                    reinterpret_cast<int4*>(out + (head_row * 128 + 80 + 12))[0] = reinterpret_cast<int4*>(packed_5 + (12))[0];
                } else {
                    ob[0] = ob[0] * inv;
                    ob[1] = ob[1] * inv;
                    ob[2] = ob[2] * inv;
                    ob[3] = ob[3] * inv;
                    ob[4] = ob[4] * inv;
                    ob[5] = ob[5] * inv;
                    ob[6] = ob[6] * inv;
                    ob[7] = ob[7] * inv;
                    ob[8] = ob[8] * inv;
                    ob[9] = ob[9] * inv;
                    ob[10] = ob[10] * inv;
                    ob[11] = ob[11] * inv;
                    ob[12] = ob[12] * inv;
                    ob[13] = ob[13] * inv;
                    ob[14] = ob[14] * inv;
                    ob[15] = ob[15] * inv;
                    ob[16] = ob[16] * inv;
                    ob[17] = ob[17] * inv;
                    ob[18] = ob[18] * inv;
                    ob[19] = ob[19] * inv;
                    ob[20] = ob[20] * inv;
                    ob[21] = ob[21] * inv;
                    ob[22] = ob[22] * inv;
                    ob[23] = ob[23] * inv;
                    ob[24] = ob[24] * inv;
                    ob[25] = ob[25] * inv;
                    ob[26] = ob[26] * inv;
                    ob[27] = ob[27] * inv;
                    ob[28] = ob[28] * inv;
                    ob[29] = ob[29] * inv;
                    ob[30] = ob[30] * inv;
                    ob[31] = ob[31] * inv;
                    unsigned int wpacked_5[16];
                    #pragma unroll
                    for (int _lp = 0; _lp < 16; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ob[_lp*2 + 0], ob[_lp*2+1 + 0]));
                        wpacked_5[_lp] = *(uint32_t*)&_bf2;
                    }
                    int ws_word_5 = (blockIdx.y * num_rows * 32 + head_row) * 128 + 80;
                    reinterpret_cast<int4*>(ws_o + (ws_word_5))[0] = reinterpret_cast<int4*>(wpacked_5)[0];
                    reinterpret_cast<int4*>(ws_o + (ws_word_5 + 4))[0] = reinterpret_cast<int4*>(wpacked_5 + (4))[0];
                    reinterpret_cast<int4*>(ws_o + (ws_word_5 + 8))[0] = reinterpret_cast<int4*>(wpacked_5 + (8))[0];
                    reinterpret_cast<int4*>(ws_o + (ws_word_5 + 12))[0] = reinterpret_cast<int4*>(wpacked_5 + (12))[0];
                }
            }
            asm volatile(
                "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                : "=f"(ob[0]), "=f"(ob[1]), "=f"(ob[2]), "=f"(ob[3]), "=f"(ob[4]), "=f"(ob[5]), "=f"(ob[6]), "=f"(ob[7]), "=f"(ob[8]), "=f"(ob[9]), "=f"(ob[10]), "=f"(ob[11]), "=f"(ob[12]), "=f"(ob[13]), "=f"(ob[14]), "=f"(ob[15]), "=f"(ob[16]), "=f"(ob[17]), "=f"(ob[18]), "=f"(ob[19]), "=f"(ob[20]), "=f"(ob[21]), "=f"(ob[22]), "=f"(ob[23]), "=f"(ob[24]), "=f"(ob[25]), "=f"(ob[26]), "=f"(ob[27]), "=f"(ob[28]), "=f"(ob[29]), "=f"(ob[30]), "=f"(ob[31])
                : "r"((unsigned int)tmem_o + 192 + lane_q));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            if (row_g < num_rows) {
                if (gridDim.y == 1) {
                    ob[0] = ob[0] * (inv * out_scale);
                    ob[1] = ob[1] * (inv * out_scale);
                    ob[2] = ob[2] * (inv * out_scale);
                    ob[3] = ob[3] * (inv * out_scale);
                    ob[4] = ob[4] * (inv * out_scale);
                    ob[5] = ob[5] * (inv * out_scale);
                    ob[6] = ob[6] * (inv * out_scale);
                    ob[7] = ob[7] * (inv * out_scale);
                    ob[8] = ob[8] * (inv * out_scale);
                    ob[9] = ob[9] * (inv * out_scale);
                    ob[10] = ob[10] * (inv * out_scale);
                    ob[11] = ob[11] * (inv * out_scale);
                    ob[12] = ob[12] * (inv * out_scale);
                    ob[13] = ob[13] * (inv * out_scale);
                    ob[14] = ob[14] * (inv * out_scale);
                    ob[15] = ob[15] * (inv * out_scale);
                    ob[16] = ob[16] * (inv * out_scale);
                    ob[17] = ob[17] * (inv * out_scale);
                    ob[18] = ob[18] * (inv * out_scale);
                    ob[19] = ob[19] * (inv * out_scale);
                    ob[20] = ob[20] * (inv * out_scale);
                    ob[21] = ob[21] * (inv * out_scale);
                    ob[22] = ob[22] * (inv * out_scale);
                    ob[23] = ob[23] * (inv * out_scale);
                    ob[24] = ob[24] * (inv * out_scale);
                    ob[25] = ob[25] * (inv * out_scale);
                    ob[26] = ob[26] * (inv * out_scale);
                    ob[27] = ob[27] * (inv * out_scale);
                    ob[28] = ob[28] * (inv * out_scale);
                    ob[29] = ob[29] * (inv * out_scale);
                    ob[30] = ob[30] * (inv * out_scale);
                    ob[31] = ob[31] * (inv * out_scale);
                    unsigned int packed_6[16];
                    #pragma unroll
                    for (int _lp = 0; _lp < 16; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ob[_lp*2 + 0], ob[_lp*2+1 + 0]));
                        packed_6[_lp] = *(uint32_t*)&_bf2;
                    }
                    reinterpret_cast<int4*>(out + (head_row * 128 + 96))[0] = reinterpret_cast<int4*>(packed_6)[0];
                    reinterpret_cast<int4*>(out + (head_row * 128 + 96 + 4))[0] = reinterpret_cast<int4*>(packed_6 + (4))[0];
                    reinterpret_cast<int4*>(out + (head_row * 128 + 96 + 8))[0] = reinterpret_cast<int4*>(packed_6 + (8))[0];
                    reinterpret_cast<int4*>(out + (head_row * 128 + 96 + 12))[0] = reinterpret_cast<int4*>(packed_6 + (12))[0];
                } else {
                    ob[0] = ob[0] * inv;
                    ob[1] = ob[1] * inv;
                    ob[2] = ob[2] * inv;
                    ob[3] = ob[3] * inv;
                    ob[4] = ob[4] * inv;
                    ob[5] = ob[5] * inv;
                    ob[6] = ob[6] * inv;
                    ob[7] = ob[7] * inv;
                    ob[8] = ob[8] * inv;
                    ob[9] = ob[9] * inv;
                    ob[10] = ob[10] * inv;
                    ob[11] = ob[11] * inv;
                    ob[12] = ob[12] * inv;
                    ob[13] = ob[13] * inv;
                    ob[14] = ob[14] * inv;
                    ob[15] = ob[15] * inv;
                    ob[16] = ob[16] * inv;
                    ob[17] = ob[17] * inv;
                    ob[18] = ob[18] * inv;
                    ob[19] = ob[19] * inv;
                    ob[20] = ob[20] * inv;
                    ob[21] = ob[21] * inv;
                    ob[22] = ob[22] * inv;
                    ob[23] = ob[23] * inv;
                    ob[24] = ob[24] * inv;
                    ob[25] = ob[25] * inv;
                    ob[26] = ob[26] * inv;
                    ob[27] = ob[27] * inv;
                    ob[28] = ob[28] * inv;
                    ob[29] = ob[29] * inv;
                    ob[30] = ob[30] * inv;
                    ob[31] = ob[31] * inv;
                    unsigned int wpacked_6[16];
                    #pragma unroll
                    for (int _lp = 0; _lp < 16; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ob[_lp*2 + 0], ob[_lp*2+1 + 0]));
                        wpacked_6[_lp] = *(uint32_t*)&_bf2;
                    }
                    int ws_word_6 = (blockIdx.y * num_rows * 32 + head_row) * 128 + 96;
                    reinterpret_cast<int4*>(ws_o + (ws_word_6))[0] = reinterpret_cast<int4*>(wpacked_6)[0];
                    reinterpret_cast<int4*>(ws_o + (ws_word_6 + 4))[0] = reinterpret_cast<int4*>(wpacked_6 + (4))[0];
                    reinterpret_cast<int4*>(ws_o + (ws_word_6 + 8))[0] = reinterpret_cast<int4*>(wpacked_6 + (8))[0];
                    reinterpret_cast<int4*>(ws_o + (ws_word_6 + 12))[0] = reinterpret_cast<int4*>(wpacked_6 + (12))[0];
                }
            }
            asm volatile(
                "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                : "=f"(ob[0]), "=f"(ob[1]), "=f"(ob[2]), "=f"(ob[3]), "=f"(ob[4]), "=f"(ob[5]), "=f"(ob[6]), "=f"(ob[7]), "=f"(ob[8]), "=f"(ob[9]), "=f"(ob[10]), "=f"(ob[11]), "=f"(ob[12]), "=f"(ob[13]), "=f"(ob[14]), "=f"(ob[15]), "=f"(ob[16]), "=f"(ob[17]), "=f"(ob[18]), "=f"(ob[19]), "=f"(ob[20]), "=f"(ob[21]), "=f"(ob[22]), "=f"(ob[23]), "=f"(ob[24]), "=f"(ob[25]), "=f"(ob[26]), "=f"(ob[27]), "=f"(ob[28]), "=f"(ob[29]), "=f"(ob[30]), "=f"(ob[31])
                : "r"((unsigned int)tmem_o + 224 + lane_q));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            if (row_g < num_rows) {
                if (gridDim.y == 1) {
                    ob[0] = ob[0] * (inv * out_scale);
                    ob[1] = ob[1] * (inv * out_scale);
                    ob[2] = ob[2] * (inv * out_scale);
                    ob[3] = ob[3] * (inv * out_scale);
                    ob[4] = ob[4] * (inv * out_scale);
                    ob[5] = ob[5] * (inv * out_scale);
                    ob[6] = ob[6] * (inv * out_scale);
                    ob[7] = ob[7] * (inv * out_scale);
                    ob[8] = ob[8] * (inv * out_scale);
                    ob[9] = ob[9] * (inv * out_scale);
                    ob[10] = ob[10] * (inv * out_scale);
                    ob[11] = ob[11] * (inv * out_scale);
                    ob[12] = ob[12] * (inv * out_scale);
                    ob[13] = ob[13] * (inv * out_scale);
                    ob[14] = ob[14] * (inv * out_scale);
                    ob[15] = ob[15] * (inv * out_scale);
                    ob[16] = ob[16] * (inv * out_scale);
                    ob[17] = ob[17] * (inv * out_scale);
                    ob[18] = ob[18] * (inv * out_scale);
                    ob[19] = ob[19] * (inv * out_scale);
                    ob[20] = ob[20] * (inv * out_scale);
                    ob[21] = ob[21] * (inv * out_scale);
                    ob[22] = ob[22] * (inv * out_scale);
                    ob[23] = ob[23] * (inv * out_scale);
                    ob[24] = ob[24] * (inv * out_scale);
                    ob[25] = ob[25] * (inv * out_scale);
                    ob[26] = ob[26] * (inv * out_scale);
                    ob[27] = ob[27] * (inv * out_scale);
                    ob[28] = ob[28] * (inv * out_scale);
                    ob[29] = ob[29] * (inv * out_scale);
                    ob[30] = ob[30] * (inv * out_scale);
                    ob[31] = ob[31] * (inv * out_scale);
                    unsigned int packed_7[16];
                    #pragma unroll
                    for (int _lp = 0; _lp < 16; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ob[_lp*2 + 0], ob[_lp*2+1 + 0]));
                        packed_7[_lp] = *(uint32_t*)&_bf2;
                    }
                    reinterpret_cast<int4*>(out + (head_row * 128 + 112))[0] = reinterpret_cast<int4*>(packed_7)[0];
                    reinterpret_cast<int4*>(out + (head_row * 128 + 112 + 4))[0] = reinterpret_cast<int4*>(packed_7 + (4))[0];
                    reinterpret_cast<int4*>(out + (head_row * 128 + 112 + 8))[0] = reinterpret_cast<int4*>(packed_7 + (8))[0];
                    reinterpret_cast<int4*>(out + (head_row * 128 + 112 + 12))[0] = reinterpret_cast<int4*>(packed_7 + (12))[0];
                } else {
                    ob[0] = ob[0] * inv;
                    ob[1] = ob[1] * inv;
                    ob[2] = ob[2] * inv;
                    ob[3] = ob[3] * inv;
                    ob[4] = ob[4] * inv;
                    ob[5] = ob[5] * inv;
                    ob[6] = ob[6] * inv;
                    ob[7] = ob[7] * inv;
                    ob[8] = ob[8] * inv;
                    ob[9] = ob[9] * inv;
                    ob[10] = ob[10] * inv;
                    ob[11] = ob[11] * inv;
                    ob[12] = ob[12] * inv;
                    ob[13] = ob[13] * inv;
                    ob[14] = ob[14] * inv;
                    ob[15] = ob[15] * inv;
                    ob[16] = ob[16] * inv;
                    ob[17] = ob[17] * inv;
                    ob[18] = ob[18] * inv;
                    ob[19] = ob[19] * inv;
                    ob[20] = ob[20] * inv;
                    ob[21] = ob[21] * inv;
                    ob[22] = ob[22] * inv;
                    ob[23] = ob[23] * inv;
                    ob[24] = ob[24] * inv;
                    ob[25] = ob[25] * inv;
                    ob[26] = ob[26] * inv;
                    ob[27] = ob[27] * inv;
                    ob[28] = ob[28] * inv;
                    ob[29] = ob[29] * inv;
                    ob[30] = ob[30] * inv;
                    ob[31] = ob[31] * inv;
                    unsigned int wpacked_7[16];
                    #pragma unroll
                    for (int _lp = 0; _lp < 16; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ob[_lp*2 + 0], ob[_lp*2+1 + 0]));
                        wpacked_7[_lp] = *(uint32_t*)&_bf2;
                    }
                    int ws_word_7 = (blockIdx.y * num_rows * 32 + head_row) * 128 + 112;
                    reinterpret_cast<int4*>(ws_o + (ws_word_7))[0] = reinterpret_cast<int4*>(wpacked_7)[0];
                    reinterpret_cast<int4*>(ws_o + (ws_word_7 + 4))[0] = reinterpret_cast<int4*>(wpacked_7 + (4))[0];
                    reinterpret_cast<int4*>(ws_o + (ws_word_7 + 8))[0] = reinterpret_cast<int4*>(wpacked_7 + (8))[0];
                    reinterpret_cast<int4*>(ws_o + (ws_word_7 + 12))[0] = reinterpret_cast<int4*>(wpacked_7 + (12))[0];
                }
            }
            if (row_g < num_rows) {
                if (gridDim.y != 1) {
                    float _log2_34;
                    asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(_log2_34) : "f"(l));
                    float lse = ((l == 0.0f) ? -CUDART_INF_F : m + _log2_34);
                    ws_lse[blockIdx.y * num_rows * 32 + head_row] = lse;
                }
            }
        }
    }
    // ---- Role: mma_qk ----
    if (warp == 4) {
        { // mma_qk_main
            if (elect_sync()) {
                mbarrier_wait(q_full_addr, 0);
                for (int i_1 = 0; i_1 < tiles; i_1++) {
                    int _stage_k_full = (int)((unsigned int)i_1 % 2);
                    int _parity_k_full = (int)((unsigned int)i_1 / 2 % 2);
                    mbarrier_wait(k_full_addr + (_stage_k_full) * 8, _parity_k_full);
                    int _stage_s_empty = (int)((unsigned int)i_1 % 2);
                    int _parity_s_empty = (int)((unsigned int)i_1 / 2 % 2) ^ 1;
                    mbarrier_wait(s_empty_addr + (_stage_s_empty) * 8, _parity_s_empty);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int _smem_desc_lo_0 = (((k_smem_addr) >> 4) & 0x3FFF) + ((unsigned int)(i_1 & 1)) * 1024;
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
                    "mov.b32 id, 135266320;\n\t"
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
                    "add.u32 blo, blo, 506;\n\t"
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
                    :: "r"((tmem_s + (64 * (i_1 & 1)))), "r"(_smem_desc_lo_0), "r"(tmem_q), "r"(0) : "memory");
                    tcgen05_commit(s_full_addr + ((int)((unsigned int)i_1 % 2)) * 8);
                    tcgen05_commit(k_empty_addr + ((int)((unsigned int)i_1 % 2)) * 8);
                }
            }
        }
    }
    // ---- Role: mma_pv ----
    if (warp == 5) {
        { // mma_pv_main
            if (elect_sync()) {
                for (int i_2 = 0; i_2 < tiles; i_2++) {
                    int _stage_v_full = (int)((unsigned int)i_2 % 3);
                    int _parity_v_full = (int)((unsigned int)i_2 / 3 % 2);
                    mbarrier_wait(v_full_addr + (_stage_v_full) * 8, _parity_v_full);
                    int _stage_p_full = (int)((unsigned int)i_2 % 2);
                    int _parity_p_full = (int)((unsigned int)i_2 / 2 % 2);
                    mbarrier_wait(p_full_addr + (_stage_p_full) * 8, _parity_p_full);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int _smem_desc_lo_0_1 = ((((v_smem_addr) >> 4) & 0x3FFF) | 0x2000000) + ((unsigned int)(i_2 % 3)) * 1024;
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
                    "mov.b32 id, 138477584;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_o), "r"(_smem_desc_lo_0_1), "r"((unsigned int)tmem_p + (unsigned int)(16 * (i_2 & 1))), "r"(((i_2 == 0) ? 0 : 1)) : "memory");
                    tcgen05_commit(v_empty_addr + ((int)((unsigned int)i_2 % 3)) * 8);
                    tcgen05_commit(p_empty_addr + ((int)((unsigned int)i_2 % 2)) * 8);
                }
            }
        }
    }
    // ---- Role: load ----
    if (warp >= 6 && warp <= 9) {
        { // load_main
            int lw = warp - 6;
            int lpage[2];
            int lbase[2];
            int lrow_g_0 = blockIdx.x * 4 + (lane >> 4);
            int lrr_0 = ((lrow_g_0 < num_rows) ? lrow_g_0 : num_rows - 1);
            lpage[0] = lrr_0 / rows * table_width;
            lbase[0] = lrr_0 * 2048 + blockIdx.y * (tiles * 16) + (lane & 15);
            int lrow_g_1 = blockIdx.x * 4 + 2 + (lane >> 4);
            int lrr_1 = ((lrow_g_1 < num_rows) ? lrow_g_1 : num_rows - 1);
            lpage[1] = lrr_1 / rows * table_width;
            lbase[1] = lrr_1 * 2048 + blockIdx.y * (tiles * 16) + (lane & 15);
            // A -1 position (padding) loads cache slot 0, which always exists; its key is masked
            // and conv zeroes its V scales.
            int slot_c[2];
            int pos_n[2];
            slot_c[0] = (positions[lbase[0] + ((lw < tiles) ? lw : tiles - 1) * 16] < 0) ? 0 : block_table[lpage[0] + (positions[lbase[0] + ((lw < tiles) ? lw : tiles - 1) * 16] >> 6)] * 64 + (positions[lbase[0] + ((lw < tiles) ? lw : tiles - 1) * 16] & 63);
            pos_n[0] = positions[lbase[0] + ((lw + 4 < tiles) ? lw + 4 : tiles - 1) * 16];
            slot_c[1] = (positions[lbase[1] + ((lw < tiles) ? lw : tiles - 1) * 16] < 0) ? 0 : block_table[lpage[1] + (positions[lbase[1] + ((lw < tiles) ? lw : tiles - 1) * 16] >> 6)] * 64 + (positions[lbase[1] + ((lw < tiles) ? lw : tiles - 1) * 16] & 63);
            pos_n[1] = positions[lbase[1] + ((lw + 4 < tiles) ? lw + 4 : tiles - 1) * 16];
            for (int j = lw; j < tiles; j += 4) {
                int _stage_raw_empty = (int)((unsigned int)j % 4);
                int _parity_raw_empty = (int)((unsigned int)j / 4 % 2) ^ 1;
                mbarrier_wait(raw_empty_addr + (_stage_raw_empty) * 8, _parity_raw_empty);
                unsigned int stage_addr = raw_addr + (unsigned int)(j % 4 * 23808);
                int rk_0 = lane >> 3;
                int r_slot_0 = __shfl_sync(0xFFFFFFFF, slot_c[0], rk_0);
                long long r_off_0 = (long long)(r_slot_0 >> 6) * 4608 + (long long)((r_slot_0 & 63) * 32 + 4 * (lane & 7));
                unsigned int r_dst_0 = stage_addr + (unsigned int)(rk_0 * 144 + 16 * (lane & 7));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_0 + 0), "l"(kv + r_off_0));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_0 + 9216), "l"(kv + (r_off_0 + 2304)));
                int rk_1 = (lane >> 3) + 4;
                int r_slot_1 = __shfl_sync(0xFFFFFFFF, slot_c[0], rk_1);
                long long r_off_1 = (long long)(r_slot_1 >> 6) * 4608 + (long long)((r_slot_1 & 63) * 32 + 4 * (lane & 7));
                unsigned int r_dst_1 = stage_addr + (unsigned int)(rk_1 * 144 + 16 * (lane & 7));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_1 + 0), "l"(kv + r_off_1));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_1 + 9216), "l"(kv + (r_off_1 + 2304)));
                int rk_2 = (lane >> 3) + 8;
                int r_slot_2 = __shfl_sync(0xFFFFFFFF, slot_c[0], rk_2);
                long long r_off_2 = (long long)(r_slot_2 >> 6) * 4608 + (long long)((r_slot_2 & 63) * 32 + 4 * (lane & 7));
                unsigned int r_dst_2 = stage_addr + (unsigned int)(rk_2 * 144 + 16 * (lane & 7));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_2 + 0), "l"(kv + r_off_2));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_2 + 9216), "l"(kv + (r_off_2 + 2304)));
                int rk_3 = (lane >> 3) + 12;
                int r_slot_3 = __shfl_sync(0xFFFFFFFF, slot_c[0], rk_3);
                long long r_off_3 = (long long)(r_slot_3 >> 6) * 4608 + (long long)((r_slot_3 & 63) * 32 + 4 * (lane & 7));
                unsigned int r_dst_3 = stage_addr + (unsigned int)(rk_3 * 144 + 16 * (lane & 7));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_3 + 0), "l"(kv + r_off_3));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_3 + 9216), "l"(kv + (r_off_3 + 2304)));
                int rk_4 = (lane >> 3) + 16;
                int r_slot_4 = __shfl_sync(0xFFFFFFFF, slot_c[0], rk_4);
                long long r_off_4 = (long long)(r_slot_4 >> 6) * 4608 + (long long)((r_slot_4 & 63) * 32 + 4 * (lane & 7));
                unsigned int r_dst_4 = stage_addr + (unsigned int)(rk_4 * 144 + 16 * (lane & 7));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_4 + 0), "l"(kv + r_off_4));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_4 + 9216), "l"(kv + (r_off_4 + 2304)));
                int rk_5 = (lane >> 3) + 20;
                int r_slot_5 = __shfl_sync(0xFFFFFFFF, slot_c[0], rk_5);
                long long r_off_5 = (long long)(r_slot_5 >> 6) * 4608 + (long long)((r_slot_5 & 63) * 32 + 4 * (lane & 7));
                unsigned int r_dst_5 = stage_addr + (unsigned int)(rk_5 * 144 + 16 * (lane & 7));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_5 + 0), "l"(kv + r_off_5));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_5 + 9216), "l"(kv + (r_off_5 + 2304)));
                int rk_6 = (lane >> 3) + 24;
                int r_slot_6 = __shfl_sync(0xFFFFFFFF, slot_c[0], rk_6);
                long long r_off_6 = (long long)(r_slot_6 >> 6) * 4608 + (long long)((r_slot_6 & 63) * 32 + 4 * (lane & 7));
                unsigned int r_dst_6 = stage_addr + (unsigned int)(rk_6 * 144 + 16 * (lane & 7));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_6 + 0), "l"(kv + r_off_6));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_6 + 9216), "l"(kv + (r_off_6 + 2304)));
                int rk_7 = (lane >> 3) + 28;
                int r_slot_7 = __shfl_sync(0xFFFFFFFF, slot_c[0], rk_7);
                long long r_off_7 = (long long)(r_slot_7 >> 6) * 4608 + (long long)((r_slot_7 & 63) * 32 + 4 * (lane & 7));
                unsigned int r_dst_7 = stage_addr + (unsigned int)(rk_7 * 144 + 16 * (lane & 7));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_7 + 0), "l"(kv + r_off_7));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_7 + 9216), "l"(kv + (r_off_7 + 2304)));
                int rk_8 = lane >> 3;
                int r_slot_8 = __shfl_sync(0xFFFFFFFF, slot_c[1], rk_8);
                long long r_off_8 = (long long)(r_slot_8 >> 6) * 4608 + (long long)((r_slot_8 & 63) * 32 + 4 * (lane & 7));
                unsigned int r_dst_8 = stage_addr + (unsigned int)((32 + rk_8) * 144 + 16 * (lane & 7));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_8 + 0), "l"(kv + r_off_8));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_8 + 9216), "l"(kv + (r_off_8 + 2304)));
                int rk_9 = (lane >> 3) + 4;
                int r_slot_9 = __shfl_sync(0xFFFFFFFF, slot_c[1], rk_9);
                long long r_off_9 = (long long)(r_slot_9 >> 6) * 4608 + (long long)((r_slot_9 & 63) * 32 + 4 * (lane & 7));
                unsigned int r_dst_9 = stage_addr + (unsigned int)((32 + rk_9) * 144 + 16 * (lane & 7));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_9 + 0), "l"(kv + r_off_9));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_9 + 9216), "l"(kv + (r_off_9 + 2304)));
                int rk_10 = (lane >> 3) + 8;
                int r_slot_10 = __shfl_sync(0xFFFFFFFF, slot_c[1], rk_10);
                long long r_off_10 = (long long)(r_slot_10 >> 6) * 4608 + (long long)((r_slot_10 & 63) * 32 + 4 * (lane & 7));
                unsigned int r_dst_10 = stage_addr + (unsigned int)((32 + rk_10) * 144 + 16 * (lane & 7));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_10 + 0), "l"(kv + r_off_10));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_10 + 9216), "l"(kv + (r_off_10 + 2304)));
                int rk_11 = (lane >> 3) + 12;
                int r_slot_11 = __shfl_sync(0xFFFFFFFF, slot_c[1], rk_11);
                long long r_off_11 = (long long)(r_slot_11 >> 6) * 4608 + (long long)((r_slot_11 & 63) * 32 + 4 * (lane & 7));
                unsigned int r_dst_11 = stage_addr + (unsigned int)((32 + rk_11) * 144 + 16 * (lane & 7));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_11 + 0), "l"(kv + r_off_11));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_11 + 9216), "l"(kv + (r_off_11 + 2304)));
                int rk_12 = (lane >> 3) + 16;
                int r_slot_12 = __shfl_sync(0xFFFFFFFF, slot_c[1], rk_12);
                long long r_off_12 = (long long)(r_slot_12 >> 6) * 4608 + (long long)((r_slot_12 & 63) * 32 + 4 * (lane & 7));
                unsigned int r_dst_12 = stage_addr + (unsigned int)((32 + rk_12) * 144 + 16 * (lane & 7));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_12 + 0), "l"(kv + r_off_12));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_12 + 9216), "l"(kv + (r_off_12 + 2304)));
                int rk_13 = (lane >> 3) + 20;
                int r_slot_13 = __shfl_sync(0xFFFFFFFF, slot_c[1], rk_13);
                long long r_off_13 = (long long)(r_slot_13 >> 6) * 4608 + (long long)((r_slot_13 & 63) * 32 + 4 * (lane & 7));
                unsigned int r_dst_13 = stage_addr + (unsigned int)((32 + rk_13) * 144 + 16 * (lane & 7));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_13 + 0), "l"(kv + r_off_13));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_13 + 9216), "l"(kv + (r_off_13 + 2304)));
                int rk_14 = (lane >> 3) + 24;
                int r_slot_14 = __shfl_sync(0xFFFFFFFF, slot_c[1], rk_14);
                long long r_off_14 = (long long)(r_slot_14 >> 6) * 4608 + (long long)((r_slot_14 & 63) * 32 + 4 * (lane & 7));
                unsigned int r_dst_14 = stage_addr + (unsigned int)((32 + rk_14) * 144 + 16 * (lane & 7));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_14 + 0), "l"(kv + r_off_14));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_14 + 9216), "l"(kv + (r_off_14 + 2304)));
                int rk_15 = (lane >> 3) + 28;
                int r_slot_15 = __shfl_sync(0xFFFFFFFF, slot_c[1], rk_15);
                long long r_off_15 = (long long)(r_slot_15 >> 6) * 4608 + (long long)((r_slot_15 & 63) * 32 + 4 * (lane & 7));
                unsigned int r_dst_15 = stage_addr + (unsigned int)((32 + rk_15) * 144 + 16 * (lane & 7));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_15 + 0), "l"(kv + r_off_15));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(r_dst_15 + 9216), "l"(kv + (r_off_15 + 2304)));
                int sk_0 = lane >> 2;
                int s_slot_0 = __shfl_sync(0xFFFFFFFF, slot_c[0], sk_0);
                long long s_off_0 = (long long)(s_slot_0 >> 6) * 4608 + (long long)(4352 + ((s_slot_0 & 63) >> 2) * 16 + 4 * (lane & 3));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(stage_addr + (unsigned int)(19456 + sk_0 * 64 + 16 * (lane & 3))), "l"(kv + s_off_0));
                int sk_1 = (lane >> 2) + 8;
                int s_slot_1 = __shfl_sync(0xFFFFFFFF, slot_c[0], sk_1);
                long long s_off_1 = (long long)(s_slot_1 >> 6) * 4608 + (long long)(4352 + ((s_slot_1 & 63) >> 2) * 16 + 4 * (lane & 3));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(stage_addr + (unsigned int)(19456 + sk_1 * 64 + 16 * (lane & 3))), "l"(kv + s_off_1));
                int sk_2 = (lane >> 2) + 16;
                int s_slot_2 = __shfl_sync(0xFFFFFFFF, slot_c[0], sk_2);
                long long s_off_2 = (long long)(s_slot_2 >> 6) * 4608 + (long long)(4352 + ((s_slot_2 & 63) >> 2) * 16 + 4 * (lane & 3));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(stage_addr + (unsigned int)(19456 + sk_2 * 64 + 16 * (lane & 3))), "l"(kv + s_off_2));
                int sk_3 = (lane >> 2) + 24;
                int s_slot_3 = __shfl_sync(0xFFFFFFFF, slot_c[0], sk_3);
                long long s_off_3 = (long long)(s_slot_3 >> 6) * 4608 + (long long)(4352 + ((s_slot_3 & 63) >> 2) * 16 + 4 * (lane & 3));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(stage_addr + (unsigned int)(19456 + sk_3 * 64 + 16 * (lane & 3))), "l"(kv + s_off_3));
                int sk_4 = lane >> 2;
                int s_slot_4 = __shfl_sync(0xFFFFFFFF, slot_c[1], sk_4);
                long long s_off_4 = (long long)(s_slot_4 >> 6) * 4608 + (long long)(4352 + ((s_slot_4 & 63) >> 2) * 16 + 4 * (lane & 3));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(stage_addr + (unsigned int)(19456 + (32 + sk_4) * 64 + 16 * (lane & 3))), "l"(kv + s_off_4));
                int sk_5 = (lane >> 2) + 8;
                int s_slot_5 = __shfl_sync(0xFFFFFFFF, slot_c[1], sk_5);
                long long s_off_5 = (long long)(s_slot_5 >> 6) * 4608 + (long long)(4352 + ((s_slot_5 & 63) >> 2) * 16 + 4 * (lane & 3));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(stage_addr + (unsigned int)(19456 + (32 + sk_5) * 64 + 16 * (lane & 3))), "l"(kv + s_off_5));
                int sk_6 = (lane >> 2) + 16;
                int s_slot_6 = __shfl_sync(0xFFFFFFFF, slot_c[1], sk_6);
                long long s_off_6 = (long long)(s_slot_6 >> 6) * 4608 + (long long)(4352 + ((s_slot_6 & 63) >> 2) * 16 + 4 * (lane & 3));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(stage_addr + (unsigned int)(19456 + (32 + sk_6) * 64 + 16 * (lane & 3))), "l"(kv + s_off_6));
                int sk_7 = (lane >> 2) + 24;
                int s_slot_7 = __shfl_sync(0xFFFFFFFF, slot_c[1], sk_7);
                long long s_off_7 = (long long)(s_slot_7 >> 6) * 4608 + (long long)(4352 + ((s_slot_7 & 63) >> 2) * 16 + 4 * (lane & 3));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(stage_addr + (unsigned int)(19456 + (32 + sk_7) * 64 + 16 * (lane & 3))), "l"(kv + s_off_7));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(stage_addr + (unsigned int)(18432 + lane * 16)), "l"(kv + ((long long)(slot_c[0] >> 6) * 4608 + (long long)(2048 + (slot_c[0] & 63) * 4))));
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 4;"
                    :: "r"(stage_addr + (unsigned int)(23552 + lane * 4)), "l"(positions + (lbase[0] + j * 16)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(stage_addr + (unsigned int)(18432 + (lane + 32) * 16)), "l"(kv + ((long long)(slot_c[1] >> 6) * 4608 + (long long)(2048 + (slot_c[1] & 63) * 4))));
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 4;"
                    :: "r"(stage_addr + (unsigned int)(23552 + (lane + 32) * 4)), "l"(positions + (lbase[1] + j * 16)));
                asm volatile(
                    "{\n\t"
                    "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                    "}"
                    :: "r"(raw_full_addr + ((int)((unsigned int)j % 4)) * 8) : "memory");
                slot_c[0] = (pos_n[0] < 0) ? 0 : block_table[lpage[0] + (pos_n[0] >> 6)] * 64 + (pos_n[0] & 63);
                pos_n[0] = positions[lbase[0] + ((j + 8 < tiles) ? j + 8 : tiles - 1) * 16];
                slot_c[1] = (pos_n[1] < 0) ? 0 : block_table[lpage[1] + (pos_n[1] >> 6)] * 64 + (pos_n[1] & 63);
                pos_n[1] = positions[lbase[1] + ((j + 8 < tiles) ? j + 8 : tiles - 1) * 16];
            }
        }
    }
    // ---- Role: conv ----
    if (warp >= 10 && warp <= 17) {
        { // conv_main
            int ctid = tid - 320;
            // The E4M3 tables of all 256 block scales, one per conv thread, in the (unused) q_smem region.
            const int tab_addr = q_smem_addr;
            {
                float sfs[4];
                nvfp4_scales_f32((uint32_t)ctid, sfs);
                uint32_t lo, hi, sgn;
                nvfp4_table(sfs[0], lo, hi, sgn);
                asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};"
                             :: "r"(tab_addr + ctid * 16), "r"(lo), "r"(hi), "r"(sgn), "r"(0u) : "memory");
                asm volatile("bar.sync 1, 256;" ::: "memory");
            }
            int kk = ctid >> 2;
            int q = ctid & 3;
            int kw = kk >> 4;
            int row_g_1 = blockIdx.x * 4 + kw;
            int rr_1 = ((row_g_1 < num_rows) ? row_g_1 : num_rows - 1);
            int pos_base_1 = rr_1 * 2048 + blockIdx.y * (tiles * 16) + (kk & 15);
            int cg = ctid >> 7;
            int ct = ctid & 127;
            int ck = ct >> 1;
            int chalf = ct & 1;
            for (int i_3 = cg; i_3 < tiles; i_3 += 2) {
                int _stage_raw_full = (int)((unsigned int)i_3 % 4);
                int _parity_raw_full = (int)((unsigned int)i_3 / 4 % 2);
                mbarrier_wait(raw_full_addr + (_stage_raw_full) * 8, _parity_raw_full);
                unsigned int stage_raw = raw_addr + (unsigned int)(i_3 % 4 * 23808);
                unsigned int kraw[16];
                unsigned int vraw[16];
                unsigned int vsc[8];
                unsigned int ksw[4];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&kraw[0])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(0) + 3]))
                    : "r"(stage_raw + (unsigned int)(ck * 144 + 64 * chalf)));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vraw[0])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(0) + 3]))
                    : "r"(stage_raw + (unsigned int)(9216 + ck * 144 + 64 * chalf)));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&kraw[4])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(4) + 3]))
                    : "r"(stage_raw + (unsigned int)(ck * 144 + 64 * chalf + 16)));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vraw[4])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(4) + 3]))
                    : "r"(stage_raw + (unsigned int)(9216 + ck * 144 + 64 * chalf + 16)));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&kraw[8])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(8) + 3]))
                    : "r"(stage_raw + (unsigned int)(ck * 144 + 64 * chalf + 32)));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vraw[8])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(8) + 3]))
                    : "r"(stage_raw + (unsigned int)(9216 + ck * 144 + 64 * chalf + 32)));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&kraw[12])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&kraw[(12) + 3]))
                    : "r"(stage_raw + (unsigned int)(ck * 144 + 64 * chalf + 48)));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vraw[12])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vraw[(12) + 3]))
                    : "r"(stage_raw + (unsigned int)(9216 + ck * 144 + 64 * chalf + 48)));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vsc[0])), "=r"(*reinterpret_cast<uint32_t*>(&vsc[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vsc[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vsc[(0) + 3]))
                    : "r"(stage_raw + (unsigned int)(19456 + ck * 64 + 32 * chalf)));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vsc[4])), "=r"(*reinterpret_cast<uint32_t*>(&vsc[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vsc[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vsc[(4) + 3]))
                    : "r"(stage_raw + (unsigned int)(19456 + ck * 64 + 32 * chalf + 16)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&ksw[0])), "=r"(*reinterpret_cast<uint32_t*>(&ksw[(0) + 1]))
                    : "r"(stage_raw + (unsigned int)(18432 + ck * 16 + 8 * chalf)));
                asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&ksw[2])) : "r"(stage_raw + (unsigned int)(23552 + ck * 4)));
                __syncwarp();
                if (elect_sync()) {
                    mbarrier_arrive(raw_empty_addr + ((int)((unsigned int)i_3 % 4)) * 8);
                }
                unsigned int vt = ksw[2] & ~(unsigned int)((int)ksw[2] >> 31) & 3;
                unsigned int vsel = vt | vt + 4 << 4;
                unsigned int kout[32];
                unsigned int vout[32];
                uint32_t v01_0;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(v01_0) : "r"(vsc[0]), "r"(vsc[1]), "r"(vsel));
                uint32_t v23_0;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(v23_0) : "r"(vsc[2]), "r"(vsc[3]), "r"(vsel));
                uint32_t vsw_0;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(vsw_0) : "r"(v01_0), "r"(v23_0));
                // A padding key (position -1) was loaded from cache slot 0, whose contents the
                // caller need not initialize. Its P is 0, but 0 x NaN = NaN, so its V scales are
                // zeroed (scale 0 gives V = 0).
                bool vpad = (int)ksw[2] < 0;
                vsw_0 = (vpad ? 0u : vsw_0);
                unsigned int off_0 = (unsigned int)((128 * chalf >> 7) * 8192 + ck * 128 + (128 * chalf & 127) ^ (ck & 7) << 4);
                unsigned int off_1 = (unsigned int)((128 * chalf + 16 >> 7) * 8192 + ck * 128 + (128 * chalf + 16 & 127) ^ (ck & 7) << 4);
                unsigned int off_2 = (unsigned int)((128 * chalf + 32 >> 7) * 8192 + ck * 128 + (128 * chalf + 32 & 127) ^ (ck & 7) << 4);
                unsigned int off_3 = (unsigned int)((128 * chalf + 48 >> 7) * 8192 + ck * 128 + (128 * chalf + 48 & 127) ^ (ck & 7) << 4);
                unsigned int off_4 = (unsigned int)((128 * chalf + 64 >> 7) * 8192 + ck * 128 + (128 * chalf + 64 & 127) ^ (ck & 7) << 4);
                unsigned int off_5 = (unsigned int)((128 * chalf + 80 >> 7) * 8192 + ck * 128 + (128 * chalf + 80 & 127) ^ (ck & 7) << 4);
                unsigned int off_6 = (unsigned int)((128 * chalf + 96 >> 7) * 8192 + ck * 128 + (128 * chalf + 96 & 127) ^ (ck & 7) << 4);
                unsigned int off_7 = (unsigned int)((128 * chalf + 112 >> 7) * 8192 + ck * 128 + (128 * chalf + 112 & 127) ^ (ck & 7) << 4);
                // K first: QK can start while V is still being converted.
                nvfp4_blocks4_smem(&kraw[0], ksw[0], tab_addr, &kout[0]);
                nvfp4_blocks4_smem(&kraw[8], ksw[1], tab_addr, &kout[16]);
                int _stage_k_empty = (int)((unsigned int)i_3 % 2);
                int _parity_k_empty = (int)((unsigned int)i_3 / 2 % 2) ^ 1;
                mbarrier_wait(k_empty_addr + (_stage_k_empty) * 8, _parity_k_empty);
                unsigned int k_stage = (unsigned int)((i_3 & 1) * 16384);
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(k_smem_addr + k_stage + off_0), "r"(kout[0]), "r"(kout[1]), "r"(kout[2]), "r"(kout[3]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(k_smem_addr + k_stage + off_1), "r"(kout[4]), "r"(kout[5]), "r"(kout[6]), "r"(kout[7]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(k_smem_addr + k_stage + off_2), "r"(kout[8]), "r"(kout[9]), "r"(kout[10]), "r"(kout[11]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(k_smem_addr + k_stage + off_3), "r"(kout[12]), "r"(kout[13]), "r"(kout[14]), "r"(kout[15]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(k_smem_addr + k_stage + off_4), "r"(kout[16]), "r"(kout[17]), "r"(kout[18]), "r"(kout[19]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(k_smem_addr + k_stage + off_5), "r"(kout[20]), "r"(kout[21]), "r"(kout[22]), "r"(kout[23]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(k_smem_addr + k_stage + off_6), "r"(kout[24]), "r"(kout[25]), "r"(kout[26]), "r"(kout[27]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(k_smem_addr + k_stage + off_7), "r"(kout[28]), "r"(kout[29]), "r"(kout[30]), "r"(kout[31]) : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (elect_sync()) {
                    mbarrier_arrive(k_full_addr + ((int)((unsigned int)i_3 % 2)) * 8);
                }
                nvfp4_blocks4_smem(&vraw[0], vsw_0, tab_addr, &vout[0]);
                uint32_t v01_1;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(v01_1) : "r"(vsc[4]), "r"(vsc[5]), "r"(vsel));
                uint32_t v23_1;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(v23_1) : "r"(vsc[6]), "r"(vsc[7]), "r"(vsel));
                uint32_t vsw_1;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(vsw_1) : "r"(v01_1), "r"(v23_1));
                vsw_1 = (vpad ? 0u : vsw_1);
                nvfp4_blocks4_smem(&vraw[8], vsw_1, tab_addr, &vout[16]);
                int _stage_v_empty = (int)((unsigned int)i_3 % 3);
                int _parity_v_empty = (int)((unsigned int)i_3 / 3 % 2) ^ 1;
                mbarrier_wait(v_empty_addr + (_stage_v_empty) * 8, _parity_v_empty);
                unsigned int v_stage = (unsigned int)(i_3 % 3 * 16384);
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(v_smem_addr + v_stage + off_0), "r"(vout[0]), "r"(vout[1]), "r"(vout[2]), "r"(vout[3]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(v_smem_addr + v_stage + off_1), "r"(vout[4]), "r"(vout[5]), "r"(vout[6]), "r"(vout[7]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(v_smem_addr + v_stage + off_2), "r"(vout[8]), "r"(vout[9]), "r"(vout[10]), "r"(vout[11]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(v_smem_addr + v_stage + off_3), "r"(vout[12]), "r"(vout[13]), "r"(vout[14]), "r"(vout[15]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(v_smem_addr + v_stage + off_4), "r"(vout[16]), "r"(vout[17]), "r"(vout[18]), "r"(vout[19]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(v_smem_addr + v_stage + off_5), "r"(vout[20]), "r"(vout[21]), "r"(vout[22]), "r"(vout[23]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(v_smem_addr + v_stage + off_6), "r"(vout[24]), "r"(vout[25]), "r"(vout[26]), "r"(vout[27]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(v_smem_addr + v_stage + off_7), "r"(vout[28]), "r"(vout[29]), "r"(vout[30]), "r"(vout[31]) : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (elect_sync()) {
                    mbarrier_arrive(v_full_addr + ((int)((unsigned int)i_3 % 3)) * 8);
                }
            }
        }
    }

    // Cleanup
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads(); // barrier before TMEM dealloc

    if (warp == 4) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(512));
    }
}

} // extern "C"

