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
#define TMEM_NCOLS 512
#define TMEM_S_OFFSET 0
#define TMEM_Q_OFFSET 128
#define TMEM_O_OFFSET 256
#define SMEM_SMEM_Q_OFF 1024
#define SMEM_SMEM_Q_STAGE_BYTES 32768
#define SMEM_SMEM_Q_STRIDE 32768
#define SMEM_SMEM_K_OFF 33792
#define SMEM_SMEM_K_STAGE_BYTES 16384
#define SMEM_SMEM_K_STRIDE 16384
#define SMEM_SMEM_V_OFF 66560
#define SMEM_SMEM_V_STAGE_BYTES 16384
#define SMEM_SMEM_V_STRIDE 16384
#define SMEM_SMEM_P_OFF 180224
#define SMEM_SMEM_P_STAGE_BYTES 8192
#define SMEM_SMEM_P_STRIDE 8192
#define SMEM_RAW_OFF 115712
#define SMEM_RAW_STAGE_BYTES 64512
#define SMEM_RAW_STRIDE 64512
#define SMEM_BMAP_OFF 33792
#define SMEM_BMAP_STAGE_BYTES 131072
#define SMEM_BMAP_STRIDE 131072
#define SMEM_BTAB_OFF 164864
#define SMEM_BTAB_STAGE_BYTES 16384
#define SMEM_BTAB_STRIDE 16384
#define SMEM_LSLOT_OFF 188416
#define SMEM_LSLOT_STAGE_BYTES 32768
#define SMEM_LSLOT_STRIDE 32768
#define SMEM_TMASK_OFF 221184
#define SMEM_TMASK_STAGE_BYTES 384
#define SMEM_TMASK_STRIDE 384
#define SMEM_MISC_OFF 221568
#define SMEM_MISC_STAGE_BYTES 64
#define SMEM_MISC_STRIDE 64
#define SMEM_STATS_OFF 180224
#define SMEM_STATS_STAGE_BYTES 1024
#define SMEM_STATS_STRIDE 1024
#define SMEM_OBUF_OFF 33792
#define SMEM_OBUF_STAGE_BYTES 131072
#define SMEM_OBUF_STRIDE 131072
#define SMEM_TOTAL 223744
#define THREADS 288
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


__device__ __forceinline__ void row_max_x32_accum(const float* sv, float2& acc) {
    #pragma unroll
    for (int j = 0; j < 16; j++) {
        if (j % 2 == 0)
            acc.x = max_noftz(acc.x, max_noftz(sv[j*2], sv[j*2+1]));
        else
            acc.y = max_noftz(acc.y, max_noftz(sv[j*2], sv[j*2+1]));
    }
}




__device__ __forceinline__ void softmax_block_sum(const float* sv, float2* acc) {
    const float2* sv2 = reinterpret_cast<const float2*>(sv);
    #pragma unroll
    for (int j = 0; j < 16; j++) {
        asm("add.rn.ftz.f32x2 %0, %1, %2;"
            : "+l"(reinterpret_cast<uint64_t&>(*acc))
            : "l"(reinterpret_cast<uint64_t&>(*acc)),
              "l"(reinterpret_cast<const uint64_t&>(sv2[j])));
    }
}


__device__ __forceinline__ void fma_f32x2_inplace(float2* a, float2 b, float2 c) {
    unsigned long long r;
    asm("fma.rn.ftz.f32x2 %0, %1, %2, %3;"
        : "=l"(r)
        : "l"(*(unsigned long long*)a), "l"(*(unsigned long long*)&b),
          "l"(*(unsigned long long*)&c));
    *(unsigned long long*)a = r;
}

__device__ __forceinline__ void mul_f32x2_inplace(float2* a, float2 b) {
    asm("mul.rn.ftz.f32x2 %0, %0, %1;"
        : "+l"(*(unsigned long long*)a) : "l"(*(unsigned long long*)&b));
}


// ex2_emulation_f32x2 defined in softmax_frag_exp2_cast helper (or standalone)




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


// BEGIN nvfp4_e4m3 (stock NVFP4 -> FP8 E4M3 conversion, bit-exact)
// The stock conversion computes RN_satfinite_E4M3((e * sf) * fl(1/6)) for an E2M1 value e and its E4M3 block scale
// sf. Per block (one scale), the E4M3 bytes of the 8 magnitudes form a table: lo holds magnitudes 0, 0.5, 1, 1.5
// (byte = code), hi holds 2, 3, 4, 6. For m = 1.5, 3, 6 the product is exactly sf / 4, sf / 2, sf (fl(1/6) exceeds
// 1/6 by less than half an FP32 ulp of these); for m = 0.5, 1, 2, 4 it is m * fl(sf * fl(1/6)), an exact scaling.
// m = 0 is computed as y1 * 0 so that a NaN scale gives NaN, as in the conversion; the sign mask is then 0.
// Two blocks at once: the scale bytes are the low two bytes of sf2 (block 0 first).
__device__ __forceinline__ void nvfp4_e4m3_tables(uint32_t sf2, uint32_t& lo0, uint32_t& hi0, uint32_t& sg0,
                                                  uint32_t& lo1, uint32_t& hi1, uint32_t& sg1) {
    float s0, s1;
    asm("{\n\t"
        ".reg .b16 s16, h0, h1;\n\t"
        ".reg .b32 hh;\n\t"
        "cvt.u16.u32 s16, %2;\n\t"
        "cvt.rn.f16x2.e4m3x2 hh, s16;\n\t"
        "mov.b32 {h0, h1}, hh;\n\t"
        "cvt.f32.f16 %0, h0;\n\t"
        "cvt.f32.f16 %1, h1;\n\t"
        "}" : "=f"(s0), "=f"(s1) : "r"(sf2));
#define NVFP4_E4M3_TABLE(SF, LO, HI, SG)                                  \
    asm("{\n\t"                                                           \
        ".reg .b16 a, b, c, d;\n\t"                                       \
        ".reg .f32 y1, z, h1, h3, t2, t4, y3;\n\t"                        \
        ".reg .pred isn;\n\t"                                             \
        "mul.rn.f32 y1, %3, 0f3E2AAAAB;\n\t"                              \
        "mul.rn.f32 z, y1, 0f00000000;\n\t"                               \
        "mul.rn.f32 h1, y1, 0f3F000000;\n\t"                              \
        "mul.rn.f32 t2, y1, 0f40000000;\n\t"                              \
        "mul.rn.f32 t4, y1, 0f40800000;\n\t"                              \
        "mul.rn.f32 h3, %3, 0f3E800000;\n\t"                              \
        "mul.rn.f32 y3, %3, 0f3F000000;\n\t"                              \
        "cvt.rn.satfinite.e4m3x2.f32 a, h1, z;\n\t"                       \
        "cvt.rn.satfinite.e4m3x2.f32 b, h3, y1;\n\t"                      \
        "cvt.rn.satfinite.e4m3x2.f32 c, y3, t2;\n\t"                      \
        "cvt.rn.satfinite.e4m3x2.f32 d, %3, t4;\n\t"                      \
        "mov.b32 %0, {a, b};\n\t"                                         \
        "mov.b32 %1, {c, d};\n\t"                                         \
        "testp.notanumber.f32 isn, %3;\n\t"                               \
        "selp.b32 %2, 0, 0x80808080, isn;\n\t"                            \
        "}" : "=r"(LO), "=r"(HI), "=r"(SG) : "f"(SF))
    NVFP4_E4M3_TABLE(s0, lo0, hi0, sg0);
    NVFP4_E4M3_TABLE(s1, lo1, hi1, sg1);
#undef NVFP4_E4M3_TABLE
}

// 4 packed bytes (8 E2M1 codes, low nibble first) -> the E4M3 bytes of values 0-3 (first) and 4-7 (second), the
// layout of mul.e4m3x4.e2m1x4.e4m3x4 on the low and high halves. prmt picks each code's magnitude byte (code & 7)
// from the block's table; the sign comes from the fused multiply by 1.0 (bit 7 of each byte: the code's sign), masked
// by sg and XORed in.
__device__ __forceinline__ void nvfp4_e4m3_select(uint32_t packed, uint32_t lo, uint32_t hi, uint32_t sg,
                                                  uint32_t& first, uint32_t& second) {
#if __CUDA_ARCH__ >= 1070
    // sm_107a (VR200) has no mul.e4m3x4.e2m1x4.e4m3x4: the signs come from prmt, which replicates the sign bit of
    // the selected byte (nibble i's sign is bit 4i+3, so bytes of (packed << 4) and packed, sign-replicated).
    asm("{\n\t"
        ".reg .b32 m, h, g, a;\n\t"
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
        "}" : "=&r"(first), "=&r"(second) : "r"(packed), "r"(lo), "r"(hi), "r"(sg));
#else
    asm("{\n\t"
        ".reg .b32 m, h, g;\n\t"
        ".reg .b16 pl, ph;\n\t"
        "and.b32 m, %2, 0x77777777;\n\t"
        "prmt.b32 %0, %3, %4, m;\n\t"
        "shr.u32 h, m, 16;\n\t"
        "prmt.b32 %1, %3, %4, h;\n\t"
        "mov.b32 {pl, ph}, %2;\n\t"
        "mul.e4m3x4.e2m1x4.e4m3x4.satfinite g, pl, %6;\n\t"
        "and.b32 g, g, %5;\n\t"
        "xor.b32 %0, %0, g;\n\t"
        "mul.e4m3x4.e2m1x4.e4m3x4.satfinite g, ph, %6;\n\t"
        "and.b32 g, g, %5;\n\t"
        "xor.b32 %1, %1, g;\n\t"
        "}" : "=&r"(first), "=&r"(second) : "r"(packed), "r"(lo), "r"(hi), "r"(sg), "r"(0x38383838u));
#endif
}
// The (lo, hi) table of scale byte sf from the CTA's shared-memory copy (built by nvfp4_e4m3_tables); the sign mask
// is 0 for a NaN scale, whose magnitude bytes are all 0x7F.
__device__ __forceinline__ void nvfp4_e4m3_lut(uint32_t lut_addr, uint32_t sf, uint32_t& lo, uint32_t& hi,
                                               uint32_t& sg) {
    asm("ld.shared.v2.b32 {%0, %1}, [%2];" : "=r"(lo), "=r"(hi) : "r"(lut_addr + sf * 8));
    sg = (lo & 0xFFu) == 0x7Fu ? 0u : 0x80808080u;
}
// END nvfp4_e4m3

extern "C" {

__global__ __launch_bounds__(288, LAUNCH_MIN_BLOCKS) __cluster_dims__(4,1,1) void
kernel_kf_large_cake_sdsa_attn_c4(uint8_t* __restrict__ query, uint8_t* __restrict__ kv, int* __restrict__ positions, int* __restrict__ block_table, __nv_bfloat16* __restrict__ out, int rows, int table_width, int num_splits, int groups_per_req, float scale_log2, float out_scale, int neg_q)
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
    #define kv_full_addr (mbar_base + 0)
    #define k_empty_addr (mbar_base + 16)
    #define v_empty_addr (mbar_base + 32)
    #define s_full_addr (mbar_base + 56)
    #define s_free_addr (mbar_base + 72)
    #define p_full_addr (mbar_base + 88)
    #define pv_done_addr (mbar_base + 96)
    #define raw_full_addr (mbar_base + 104)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;
    const unsigned int clusters_x = gridDim.x / 4;
    const unsigned int cluster_id = ((blockIdx.z * gridDim.y + blockIdx.y) * clusters_x) + blockIdx.x / 4;
    const unsigned int num_clusters = clusters_x * gridDim.y * gridDim.z;

    int cta_rank;
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));

    // Kernel setup ops
    uint8_t* smem_q = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int smem_q_addr = smem + 1024;
    uint8_t* smem_k = reinterpret_cast<uint8_t*>(smem_raw + 33792);
    const int smem_k_addr = smem + 33792;
    uint8_t* smem_v = reinterpret_cast<uint8_t*>(smem_raw + 66560);
    const int smem_v_addr = smem + 66560;
    uint8_t* smem_p = reinterpret_cast<uint8_t*>(smem_raw + 180224);
    const int smem_p_addr = smem + 180224;
    uint8_t* raw = reinterpret_cast<uint8_t*>(smem_raw + 115712);
    const int raw_addr = smem + 115712;
    unsigned int* bmap = reinterpret_cast<unsigned int*>(smem_raw + 33792);
    const int bmap_addr = smem + 33792;
    int* btab = reinterpret_cast<int*>(smem_raw + 164864);
    const int btab_addr = smem + 164864;
    unsigned int* lslot = reinterpret_cast<unsigned int*>(smem_raw + 188416);
    const int lslot_addr = smem + 188416;
    unsigned int* tmask = reinterpret_cast<unsigned int*>(smem_raw + 221184);
    const int tmask_addr = smem + 221184;
    unsigned int* misc = reinterpret_cast<unsigned int*>(smem_raw + 221568);
    const int misc_addr = smem + 221568;
    float* stats = reinterpret_cast<float*>(smem_raw + 180224);
    const int stats_addr = smem + 180224;
    float* obuf = reinterpret_cast<float*>(smem_raw + 33792);
    const int obuf_addr = smem + 33792;

    // Mbarrier init (8 pipeline groups, 0 ordered-sequence groups, 17 barriers)
    // Mbarriers at smem_raw[0..136)

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // kv_full: 2 barriers, init_count=128
            mbarrier_init(smem + 0, 128);
            mbarrier_init(smem + 8, 128);
            // k_empty: 2 barriers, init_count=1
            mbarrier_init(smem + 16, 1);
            mbarrier_init(smem + 24, 1);
            // v_empty: 3 barriers, init_count=1
            mbarrier_init(smem + 32, 1);
            mbarrier_init(smem + 40, 1);
            mbarrier_init(smem + 48, 1);
            // s_full: 2 barriers, init_count=1
            mbarrier_init(smem + 56, 1);
            mbarrier_init(smem + 64, 1);
            // s_free: 2 barriers, init_count=128
            mbarrier_init(smem + 72, 128);
            mbarrier_init(smem + 80, 128);
            // p_full: 1 barriers, init_count=128
            mbarrier_init(smem + 88, 128);
            // pv_done: 1 barriers, init_count=1
            mbarrier_init(smem + 96, 1);
            // raw_full: 4 barriers, init_count=128
            mbarrier_init(smem + 104, 128);
            mbarrier_init(smem + 112, 128);
            mbarrier_init(smem + 120, 128);
            mbarrier_init(smem + 128, 128);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();

    // TMEM alloc (512 columns, 512 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 136);
    if (warp == 0) {
        int _tmem_hold = smem + 136;
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(512) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }

    __syncthreads();
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const int taddr = tmem_addr_storage[0];

    // Kernel post-init ops
    const int tmem_s = taddr;
    const int tmem_q = taddr + 128;
    const int tmem_o = taddr + 256;

    // === Task calls (declaration order) ===
    int tid_1 = tid;
    int warp_1 = warp;
    int lane_1 = lane;
    int cta = blockIdx.x;
    int split = cta % num_splits;
    int group = cta / num_splits;
    int req = group / groups_per_req;
    int tok0 = (group - req * groups_per_req) * 4;
    int ntok = rows - tok0;
    if (ntok > 4) {
        ntok = 4;
    }
    int row0 = req * rows + tok0;
    int lo = (int)((long long)table_width * (long long)split / (long long)num_splits) * 64;
    int hi = (int)((long long)table_width * (long long)(split + 1) / (long long)num_splits) * 64;
    bool setup = tid_1 < 256;
    #pragma unroll
    for (int it = 0; it < ((setup) ? 8 : 0); it++) {
        int qc = it * 256 + tid_1;
        int qr = qc / 16;
        int qk = qc % 16;
        unsigned int q_dst = smem_q_addr + (unsigned int)(qk / 8 * 16384 + qr * 128 + (qk % 8 ^ qr % 8) * 16);
        int q_tok = qr / 32;
        bool q_ok = q_tok < ntok;
        long long q_row = (long long)(row0 + ((q_ok) ? q_tok : 0)) * 32 + (long long)(qr % 32);
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
            :: "r"(q_dst), "l"(query + (q_row * 256 + (long long)(qk * 16))), "r"((unsigned int)(((q_ok) ? 16 : 0))));
    }
    asm volatile("cp.async.commit_group;");
    int pr[32];
    #pragma unroll
    for (int it_1 = 0; it_1 < 32; it_1++) {
        pr[it_1] = -1;
        if (it_1 / 8 < ntok && setup) {
            pr[it_1] = positions[(long long)(row0 + it_1 / 8) * 2048 + (long long)(it_1 % 8 * 256 + tid_1)];
        }
    }
    if (tid_1 == 0) {
        misc[0] = 0;
    }
    for (int wlo = lo; wlo < hi; wlo += 262144) {
        int whi = hi;
        if (hi - wlo > 262144) {
            whi = wlo + 262144;
        }
        int nw = (whi - wlo) / 32;
        int pg0 = wlo / 64;
        for (int wv_0 = tid_1 * 4; wv_0 < ((setup) ? nw : 0); wv_0 += 1024) {
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(bmap_addr + (unsigned int)(wv_0 * 4)), "r"(0), "r"(0), "r"(0), "r"(0) : "memory");
        }
        for (int wv_1 = tid_1 * 4; wv_1 < ((setup) ? nw : 0); wv_1 += 1024) {
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(bmap_addr + (unsigned int)((8192 + wv_1) * 4)), "r"(0), "r"(0), "r"(0), "r"(0) : "memory");
        }
        for (int wv_2 = tid_1 * 4; wv_2 < ((setup) ? nw : 0); wv_2 += 1024) {
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(bmap_addr + (unsigned int)((16384 + wv_2) * 4)), "r"(0), "r"(0), "r"(0), "r"(0) : "memory");
        }
        for (int wv_3 = tid_1 * 4; wv_3 < ((setup) ? nw : 0); wv_3 += 1024) {
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(bmap_addr + (unsigned int)((24576 + wv_3) * 4)), "r"(0), "r"(0), "r"(0), "r"(0) : "memory");
        }
        for (int pi = tid_1; pi < ((setup) ? nw / 2 : 0); pi += 256) {
            btab[pi] = block_table[(long long)req * (long long)table_width + (long long)(pg0 + pi)];
        }
        __syncthreads();
        #pragma unroll
        for (int it_2 = 0; it_2 < 32; it_2++) {
            int bp = pr[it_2];
            if (bp >= wlo && bp < whi) {
                asm volatile("red.shared.or.b32 [%0], %1;" :: "r"(bmap_addr + (unsigned int)((it_2 / 8 * 8192 + (bp - wlo >> 5)) * 4)), "r"(1 << (unsigned int)(bp & 31)) : "memory");
            }
        }
        __syncthreads();
        int cnt = 0;
        for (int w = tid_1; w < ((setup) ? nw : 0); w += 256) {
            cnt += (unsigned int)__popc(bmap[w] | bmap[8192 + w] | bmap[16384 + w] | bmap[24576 + w]);
        }
        int incl = cnt;
        int up_0 = __shfl_up_sync(0xFFFFFFFF, incl, 1, 32);
        if (lane_1 >= 1) {
            incl += up_0;
        }
        int up_1 = __shfl_up_sync(0xFFFFFFFF, incl, 2, 32);
        if (lane_1 >= 2) {
            incl += up_1;
        }
        int up_2 = __shfl_up_sync(0xFFFFFFFF, incl, 4, 32);
        if (lane_1 >= 4) {
            incl += up_2;
        }
        int up_3 = __shfl_up_sync(0xFFFFFFFF, incl, 8, 32);
        if (lane_1 >= 8) {
            incl += up_3;
        }
        int up_4 = __shfl_up_sync(0xFFFFFFFF, incl, 16, 32);
        if (lane_1 >= 16) {
            incl += up_4;
        }
        if (lane_1 == 31 && setup) {
            misc[8 + warp_1] = (unsigned int)incl;
        }
        __syncthreads();
        unsigned int at = misc[0] + (unsigned int)(incl - cnt);
        unsigned int total = 0;
        #pragma unroll
        for (int ww = 0; ww < 8; ww++) {
            unsigned int wsum = misc[8 + ww];
            total += wsum;
            if (ww < warp_1) {
                at += wsum;
            }
        }
        for (int w_1 = tid_1; w_1 < ((setup) ? nw : 0); w_1 += 256) {
            unsigned int b0 = bmap[w_1];
            unsigned int b1 = bmap[8192 + w_1];
            unsigned int b2 = bmap[16384 + w_1];
            unsigned int b3 = bmap[24576 + w_1];
            unsigned int bits = b0 | b1 | b2 | b3;
            while (bits != 0) {
                int _find_first_set_0 = __ffs(bits);
                unsigned int bit = (unsigned int)(_find_first_set_0 - 1);
                bits = bits & bits - 1;
                int kpos = wlo + w_1 * 32 + (int)bit;
                lslot[at] = (unsigned int)btab[(kpos >> 6) - pg0] * 64 + (unsigned int)(kpos & 63) | (b0 >> bit & 1) << 28 | (b1 >> bit & 1) << 29 | (b2 >> bit & 1) << 30 | (b3 >> bit & 1) << 31;
                at += 1;
            }
        }
        __syncthreads();
        if (tid_1 == 0) {
            misc[0] = misc[0] + total;
        }
    }
    asm volatile("cp.async.wait_group 0;");
    if (neg_q != 0 && setup) {
        #pragma unroll
        for (int it_3 = 0; it_3 < 8; it_3++) {
            int qx_c = it_3 * 256 + tid_1;
            unsigned int qx_at = smem_q_addr + (unsigned int)(qx_c % 16 / 8 * 16384 + qx_c / 16 * 128 + (qx_c % 8 ^ qx_c / 16 % 8) * 16);
            unsigned int qx[4];
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&qx[0])), "=r"(*reinterpret_cast<uint32_t*>(&qx[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&qx[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&qx[(0) + 3]))
                : "r"(qx_at));
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(qx_at), "r"(qx[0] ^ 2155905152u), "r"(qx[1] ^ 2155905152u), "r"(qx[2] ^ 2155905152u), "r"(qx[3] ^ 2155905152u) : "memory");
        }
    }
    if (tid_1 < 128) {
        // Shared table of the stock conversion's magnitude bytes per scale byte (2 per thread).
        uint32_t lo0, hi0, sg0, lo1, hi1, sg1;
        nvfp4_e4m3_tables((unsigned int)tid_1 | (unsigned int)(tid_1 + 128) << 8, lo0, hi0, sg0, lo1, hi1, sg1);
        asm volatile("st.shared.v2.b32 [%0], {%1, %2};" :: "r"(smem + 221696 + tid_1 * 8), "r"(lo0), "r"(hi0) : "memory");
        asm volatile("st.shared.v2.b32 [%0], {%1, %2};" :: "r"(smem + 221696 + (tid_1 + 128) * 8), "r"(lo1), "r"(hi1) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    int nkeys = (int)misc[0];
    int ntiles = (nkeys + 64 - 1) / 64;
    if (warp_1 < 4) {
        int qrow = warp_1 * 32 + lane_1;
        unsigned int qv[64];
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&qv[0])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(0) + 3]))
            : "r"(smem_q_addr + (unsigned int)(qrow * 128 + (0 ^ qrow % 8) * 16)));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&qv[4])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(4) + 3]))
            : "r"(smem_q_addr + (unsigned int)(qrow * 128 + (1 ^ qrow % 8) * 16)));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&qv[8])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(8) + 3]))
            : "r"(smem_q_addr + (unsigned int)(qrow * 128 + (2 ^ qrow % 8) * 16)));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&qv[12])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(12) + 3]))
            : "r"(smem_q_addr + (unsigned int)(qrow * 128 + (3 ^ qrow % 8) * 16)));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&qv[16])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(16) + 3]))
            : "r"(smem_q_addr + (unsigned int)(qrow * 128 + (4 ^ qrow % 8) * 16)));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&qv[20])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(20) + 3]))
            : "r"(smem_q_addr + (unsigned int)(qrow * 128 + (5 ^ qrow % 8) * 16)));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&qv[24])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(24) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(24) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(24) + 3]))
            : "r"(smem_q_addr + (unsigned int)(qrow * 128 + (6 ^ qrow % 8) * 16)));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&qv[28])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(28) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(28) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(28) + 3]))
            : "r"(smem_q_addr + (unsigned int)(qrow * 128 + (7 ^ qrow % 8) * 16)));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&qv[32])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(32) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(32) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(32) + 3]))
            : "r"(smem_q_addr + (unsigned int)(16384 + qrow * 128 + (0 ^ qrow % 8) * 16)));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&qv[36])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(36) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(36) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(36) + 3]))
            : "r"(smem_q_addr + (unsigned int)(16384 + qrow * 128 + (1 ^ qrow % 8) * 16)));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&qv[40])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(40) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(40) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(40) + 3]))
            : "r"(smem_q_addr + (unsigned int)(16384 + qrow * 128 + (2 ^ qrow % 8) * 16)));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&qv[44])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(44) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(44) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(44) + 3]))
            : "r"(smem_q_addr + (unsigned int)(16384 + qrow * 128 + (3 ^ qrow % 8) * 16)));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&qv[48])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(48) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(48) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(48) + 3]))
            : "r"(smem_q_addr + (unsigned int)(16384 + qrow * 128 + (4 ^ qrow % 8) * 16)));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&qv[52])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(52) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(52) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(52) + 3]))
            : "r"(smem_q_addr + (unsigned int)(16384 + qrow * 128 + (5 ^ qrow % 8) * 16)));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&qv[56])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(56) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(56) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(56) + 3]))
            : "r"(smem_q_addr + (unsigned int)(16384 + qrow * 128 + (6 ^ qrow % 8) * 16)));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&qv[60])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(60) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(60) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&qv[(60) + 3]))
            : "r"(smem_q_addr + (unsigned int)(16384 + qrow * 128 + (7 ^ qrow % 8) * 16)));
        unsigned int q_t = taddr + (unsigned int)(warp_1 * 32 << 16) + 128;
        asm volatile(
            "tcgen05.st.sync.aligned.32x32b.x32.b32"
            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};"
            :: "r"(q_t), "r"(qv[0]), "r"(qv[1]), "r"(qv[2]), "r"(qv[3]), "r"(qv[4]), "r"(qv[5]), "r"(qv[6]), "r"(qv[7]), "r"(qv[8]), "r"(qv[9]), "r"(qv[10]), "r"(qv[11]), "r"(qv[12]), "r"(qv[13]), "r"(qv[14]), "r"(qv[15]), "r"(qv[16]), "r"(qv[17]), "r"(qv[18]), "r"(qv[19]), "r"(qv[20]), "r"(qv[21]), "r"(qv[22]), "r"(qv[23]), "r"(qv[24]), "r"(qv[25]), "r"(qv[26]), "r"(qv[27]), "r"(qv[28]), "r"(qv[29]), "r"(qv[30]), "r"(qv[31]));
        asm volatile(
            "tcgen05.st.sync.aligned.32x32b.x32.b32"
            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};"
            :: "r"(q_t + 32), "r"((qv + 32)[0]), "r"((qv + 32)[1]), "r"((qv + 32)[2]), "r"((qv + 32)[3]), "r"((qv + 32)[4]), "r"((qv + 32)[5]), "r"((qv + 32)[6]), "r"((qv + 32)[7]), "r"((qv + 32)[8]), "r"((qv + 32)[9]), "r"((qv + 32)[10]), "r"((qv + 32)[11]), "r"((qv + 32)[12]), "r"((qv + 32)[13]), "r"((qv + 32)[14]), "r"((qv + 32)[15]), "r"((qv + 32)[16]), "r"((qv + 32)[17]), "r"((qv + 32)[18]), "r"((qv + 32)[19]), "r"((qv + 32)[20]), "r"((qv + 32)[21]), "r"((qv + 32)[22]), "r"((qv + 32)[23]), "r"((qv + 32)[24]), "r"((qv + 32)[25]), "r"((qv + 32)[26]), "r"((qv + 32)[27]), "r"((qv + 32)[28]), "r"((qv + 32)[29]), "r"((qv + 32)[30]), "r"((qv + 32)[31]));
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    }
    asm volatile("tcgen05.fence::before_thread_sync;");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;");
    int row = warp_1 * 32 + lane_1;
    unsigned int t_row = taddr + (unsigned int)(warp_1 % 4 * 32 << 16);
    float m_run = -CUDART_INF_F;
    float l_run = 0.0f;
    float ov[32];
    unsigned int ob[16];
    if (warp_1 >= 4 && warp_1 < 8) {
        int ct = tid_1 - 128;
        int ck = ct / 2;
        int ch = ct % 2;
        unsigned int rk[16];
        unsigned int rv[16];
        unsigned int ksb[4];
        unsigned int vsb[8];
        unsigned int c_ents[4];
        int i_part = ct % 8;
        for (int t0 = 0; t0 < 3; t0++) {
            if (t0 < ntiles) {
                unsigned int r_dst = ((t0 % 4 == 3) ? 0 + smem_q_addr : raw_addr + (unsigned int)(t0 % 4 * 21504));
                unsigned int r_ents[4];
                #pragma unroll
                for (int ip = 0; ip < 4.0f; ip++) {
                    int r_i = t0 * 64 + ip * 16 + ct / 8;
                    r_ents[ip] = lslot[((r_i < nkeys) ? r_i : 0)] & 268435455;
                }
                #pragma unroll
                for (int ip_1 = 0; ip_1 < 4.0f; ip_1++) {
                    int r_key = ip_1 * 16 + ct / 8;
                    unsigned int r_ent = r_ents[ip_1];
                    long long r_tok = (long long)(r_ent % 64);
                    long long r_page = (long long)(r_ent / 64) * 18432;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(r_dst + (unsigned int)(r_key * 128 + i_part * 16)), "l"(kv + (r_page + r_tok * 128 + (long long)(i_part * 16))));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(r_dst + (unsigned int)(8192 + r_key * 128 + i_part * 16)), "l"(kv + (r_page + 9216 + r_tok * 128 + (long long)(i_part * 16))));
                    if (i_part < 4) {
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                            :: "r"(r_dst + (unsigned int)(17408 + r_key * 64 + i_part * 16)), "l"(kv + (r_page + 17408 + r_tok / 4 * 64 + (long long)(i_part * 16))));
                    }
                    if (i_part == 4) {
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                            :: "r"(r_dst + (unsigned int)(16384 + r_key * 16)), "l"(kv + (r_page + 8192 + r_tok * 16)));
                    }
                }
                asm volatile(
                    "{\n\t"
                    "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                    "}"
                    :: "r"(raw_full_addr + ((int)((unsigned int)t0 % 4)) * 8) : "memory");
            }
        }
        for (int t = 0; t < ntiles; t++) {
            if (t + 4 - 1 < ntiles) {
                unsigned int r_dst_1 = (((t + 4 - 1) % 4 == 3) ? 0 + smem_q_addr : raw_addr + (unsigned int)((t + 4 - 1) % 4 * 21504));
                unsigned int r_ents_1[4];
                #pragma unroll
                for (int ip_2 = 0; ip_2 < 4.0f; ip_2++) {
                    int r_i_1 = (t + 4 - 1) * 64 + ip_2 * 16 + ct / 8;
                    r_ents_1[ip_2] = lslot[((r_i_1 < nkeys) ? r_i_1 : 0)] & 268435455;
                }
                #pragma unroll
                for (int ip_3 = 0; ip_3 < 4.0f; ip_3++) {
                    int r_key_1 = ip_3 * 16 + ct / 8;
                    unsigned int r_ent_1 = r_ents_1[ip_3];
                    long long r_tok_1 = (long long)(r_ent_1 % 64);
                    long long r_page_1 = (long long)(r_ent_1 / 64) * 18432;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(r_dst_1 + (unsigned int)(r_key_1 * 128 + i_part * 16)), "l"(kv + (r_page_1 + r_tok_1 * 128 + (long long)(i_part * 16))));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(r_dst_1 + (unsigned int)(8192 + r_key_1 * 128 + i_part * 16)), "l"(kv + (r_page_1 + 9216 + r_tok_1 * 128 + (long long)(i_part * 16))));
                    if (i_part < 4) {
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                            :: "r"(r_dst_1 + (unsigned int)(17408 + r_key_1 * 64 + i_part * 16)), "l"(kv + (r_page_1 + 17408 + r_tok_1 / 4 * 64 + (long long)(i_part * 16))));
                    }
                    if (i_part == 4) {
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                            :: "r"(r_dst_1 + (unsigned int)(16384 + r_key_1 * 16)), "l"(kv + (r_page_1 + 8192 + r_tok_1 * 16)));
                    }
                }
                asm volatile(
                    "{\n\t"
                    "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                    "}"
                    :: "r"(raw_full_addr + ((int)((unsigned int)(t + 4 - 1) % 4)) * 8) : "memory");
            }
            int _stage_raw_full = (int)((unsigned int)t % 4);
            int _parity_raw_full = (int)((unsigned int)t / 4 % 2);
            mbarrier_wait(raw_full_addr + (_stage_raw_full) * 8, _parity_raw_full);
            unsigned int r_src = ((t % 4 == 3) ? 0 + smem_q_addr : raw_addr + (unsigned int)(t % 4 * 21504));
            int _stage_k_empty = (int)((unsigned int)t % 2);
            int _parity_k_empty = (int)((unsigned int)t / 2 % 2) ^ 1;
            mbarrier_wait(k_empty_addr + (_stage_k_empty) * 8, _parity_k_empty);
            int _stage_v_empty = (int)((unsigned int)t % 3);
            int _parity_v_empty = (int)((unsigned int)t / 3 % 2) ^ 1;
            mbarrier_wait(v_empty_addr + (_stage_v_empty) * 8, _parity_v_empty);
            #pragma unroll
            for (int ip_4 = 0; ip_4 < 4.0f; ip_4++) {
                int e_idx = t * 64 + ip_4 * 16 + ct / 8;
                c_ents[ip_4] = lslot[((e_idx < nkeys) ? e_idx : 0)];
            }
            #pragma unroll
            for (int ip_5 = 0; ip_5 < 4.0f; ip_5++) {
                int c_key = ip_5 * 16 + ct / 8;
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&rk[ip_5 * 4])), "=r"(*reinterpret_cast<uint32_t*>(&rk[(ip_5 * 4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rk[(ip_5 * 4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rk[(ip_5 * 4) + 3]))
                    : "r"(r_src + (unsigned int)(c_key * 128 + i_part * 16)));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&rv[ip_5 * 4])), "=r"(*reinterpret_cast<uint32_t*>(&rv[(ip_5 * 4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rv[(ip_5 * 4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rv[(ip_5 * 4) + 3]))
                    : "r"(r_src + (unsigned int)(8192 + c_key * 128 + i_part * 16)));
                asm volatile("ld.shared.u16 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&ksb[ip_5])) : "r"(r_src + (unsigned int)(16384 + c_key * 16 + i_part * 2)));
                unsigned int vs_at = r_src + (unsigned int)(17408 + c_key * 64 + i_part / 2 * 16 + i_part % 2 * 8) + (c_ents[ip_5] & 3);
                asm volatile("ld.shared.u8 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&vsb[2 * ip_5])) : "r"(vs_at));
                asm volatile("ld.shared.u8 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&vsb[2 * ip_5 + 1])) : "r"(vs_at + 4));
            }
            #pragma unroll
            for (int ip_6 = 0; ip_6 < 4.0f; ip_6++) {
                int c_key_1 = ip_6 * 16 + ct / 8;
                int c_idx = t * 64 + c_key_1;
                unsigned int c_live = ((c_idx < nkeys) ? 255 : 0);
                unsigned int a_row = smem_k_addr + (unsigned int)(t % 2 * 16384 + i_part / 4 * 8192 + c_key_1 * 128);
                unsigned int c_even = a_row + (unsigned int)((i_part * 2 % 8 ^ c_key_1 % 8) * 16);
                unsigned int c_odd = a_row + (unsigned int)((i_part * 2 % 8 + 1 ^ c_key_1 % 8) * 16);
                uint32_t e0, e1, e2, e3, o0, o1, o2, o3;
                {
                    // Stock NVFP4 -> E4M3 conversion, bit-exact: RN_satfinite_E4M3(e * sf / 6) (the 6 is in the scales).
                    uint32_t lo0, hi0, sg0, lo1, hi1, sg1;
                    nvfp4_e4m3_lut((unsigned int)(smem + 221696), (ksb[ip_6] & c_live), lo0, hi0, sg0);
                    nvfp4_e4m3_lut((unsigned int)(smem + 221696), (ksb[ip_6] >> 8 & c_live), lo1, hi1, sg1);
                    nvfp4_e4m3_select(rk[ip_6 * 4], lo0, hi0, sg0, e0, e1);
                    nvfp4_e4m3_select(rk[ip_6 * 4 + 1], lo0, hi0, sg0, e2, e3);
                    nvfp4_e4m3_select(rk[ip_6 * 4 + 2], lo1, hi1, sg1, o0, o1);
                    nvfp4_e4m3_select(rk[ip_6 * 4 + 3], lo1, hi1, sg1, o2, o3);
                }
                if (i_part < 4) {
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(c_even), "r"(e0), "r"(e1), "r"(e2), "r"(e3) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(c_odd), "r"(o0), "r"(o1), "r"(o2), "r"(o3) : "memory");
                } else {
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(c_odd), "r"(o0), "r"(o1), "r"(o2), "r"(o3) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(c_even), "r"(e0), "r"(e1), "r"(e2), "r"(e3) : "memory");
                }
                unsigned int a_row_0 = smem_v_addr + (unsigned int)(t % 3 * 16384 + i_part / 4 * 8192 + c_key_1 * 128);
                unsigned int c_even_0 = a_row_0 + (unsigned int)((i_part * 2 % 8 ^ c_key_1 % 8) * 16);
                unsigned int c_odd_0 = a_row_0 + (unsigned int)((i_part * 2 % 8 + 1 ^ c_key_1 % 8) * 16);
                uint32_t e0_0, e1_0, e2_0, e3_0, o0_0, o1_0, o2_0, o3_0;
                {
                    // Stock NVFP4 -> E4M3 conversion, bit-exact: RN_satfinite_E4M3(e * sf / 6) (the 6 is in the scales).
                    uint32_t lo0, hi0, sg0, lo1, hi1, sg1;
                    nvfp4_e4m3_lut((unsigned int)(smem + 221696), (vsb[2 * ip_6] & c_live), lo0, hi0, sg0);
                    nvfp4_e4m3_lut((unsigned int)(smem + 221696), (vsb[2 * ip_6 + 1] & c_live), lo1, hi1, sg1);
                    nvfp4_e4m3_select(rv[ip_6 * 4], lo0, hi0, sg0, e0_0, e1_0);
                    nvfp4_e4m3_select(rv[ip_6 * 4 + 1], lo0, hi0, sg0, e2_0, e3_0);
                    nvfp4_e4m3_select(rv[ip_6 * 4 + 2], lo1, hi1, sg1, o0_0, o1_0);
                    nvfp4_e4m3_select(rv[ip_6 * 4 + 3], lo1, hi1, sg1, o2_0, o3_0);
                }
                if (i_part < 4) {
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(c_even_0), "r"(e0_0), "r"(e1_0), "r"(e2_0), "r"(e3_0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(c_odd_0), "r"(o0_0), "r"(o1_0), "r"(o2_0), "r"(o3_0) : "memory");
                } else {
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(c_odd_0), "r"(o0_0), "r"(o1_0), "r"(o2_0), "r"(o3_0) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(c_even_0), "r"(e0_0), "r"(e1_0), "r"(e2_0), "r"(e3_0) : "memory");
                }
                if (i_part == 0) {
                    {
                        uint32_t _byte_1 = static_cast<uint32_t>(((c_idx < nkeys) ? c_ents[ip_6] >> 28 : 0)) & 0xFFu;
                        uint32_t _addr_1 = static_cast<uint32_t>(tmask_addr + (unsigned int)(t % 3 * 128 + c_key_1 % 32 * 4 + c_key_1 / 32));
                        asm volatile("st.shared.u8 [%0], %1;" :: "r"(_addr_1), "r"(_byte_1) : "memory");
                    }
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            mbarrier_arrive(kv_full_addr + ((int)((unsigned int)t % 2)) * 8);
            asm volatile("barrier.sync 2, 128;" ::: "memory");
        }
    } else if (warp_1 == 8) {
        for (int t_1 = 0; t_1 < ntiles; t_1++) {
            int _stage_kv_full = (int)((unsigned int)t_1 % 2);
            int _parity_kv_full = (int)((unsigned int)t_1 / 2 % 2);
            mbarrier_wait(kv_full_addr + (_stage_kv_full) * 8, _parity_kv_full);
            int _stage_s_free = (int)((unsigned int)t_1 % 2);
            int _parity_s_free = (int)((unsigned int)t_1 / 2 % 2) ^ 1;
            mbarrier_wait(s_free_addr + (_stage_s_free) * 8, _parity_s_free);
            asm volatile("tcgen05.fence::after_thread_sync;");
            int kb_lo0 = (((smem_k_addr) >> 4) & 0x3FFF) + (t_1 % 2) * 1024;
            int kb_lo1 = (((smem_k_addr + 8192) >> 4) & 0x3FFF) + (t_1 % 2) * 1024;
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
            "mov.b32 id, 135266320;\n\t"
            "mov.b32 ta, %2;\n\t"
            "mov.b32 blo, %1;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p0;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
            "}\n"
            :: "r"((tmem_s + (t_1 % 2 * 64))), "r"(kb_lo0), "r"(tmem_q), "r"(0), "r"(_elected_2) : "memory");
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
            "mov.b32 id, 135266320;\n\t"
            "mov.b32 ta, %2;\n\t"
            "mov.b32 blo, %1;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p0;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
            "}\n"
            :: "r"((tmem_s + (t_1 % 2 * 64))), "r"(kb_lo1), "r"(tmem_q + 32), "r"(1), "r"(_elected_2) : "memory");
            tcgen05_commit_leader(s_full_addr + ((int)((unsigned int)t_1 % 2)) * 8, _elected_2);
            tcgen05_commit_leader(k_empty_addr + ((int)((unsigned int)t_1 % 2)) * 8, _elected_2);
            if (t_1 > 0) {
                int _parity_p_full = (int)((unsigned int)t_1 % 2) ^ 1;
                mbarrier_wait(p_full_addr, _parity_p_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                int p_lo = ((smem_p_addr) >> 4) & 0x3FFF;
                int vb_lo0 = ((((smem_v_addr) >> 4) & 0x3FFF) | 0x2000000) + ((t_1 - 1) % 3) * 1024;
                int vb_lo1 = ((((smem_v_addr + 8192) >> 4) & 0x3FFF) | 0x2000000) + ((t_1 - 1) % 3) * 1024;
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
            "mov.b32 adhi, 0x80004020;\n\t"
            "mov.b32 bdhi, 0x40004040;\n\t"
            "mov.b32 id, 136380432;\n\t"
            "mov.b32 alo, %0;\n\t"
            "mov.b32 blo, %1;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p0;\n\t"
            "add.u32 alo, alo, 2;\n\t"
            "add.u32 blo, blo, 256;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
            "}\n"
            :: "r"(p_lo), "r"(vb_lo0), "r"(tmem_o), "r"(((t_1 - 1 == 0) ? 0 : 1)), "r"(_elected_3) : "memory");
                asm volatile(
            "{\n\t"
            ".reg .pred leader, p0, p1;\n\t"
            ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
            ".reg .b64 da, db;\n\t"
            "setp.ne.b32 leader, %4, 0;\n\t"
            "setp.ne.b32 p0, %3, 0;\n\t"
            "setp.ne.b32 p1, 1, 0;\n\t"
            ""
            "mov.b32 adhi, 0x80004020;\n\t"
            "mov.b32 bdhi, 0x40004040;\n\t"
            "mov.b32 id, 136380432;\n\t"
            "mov.b32 alo, %0;\n\t"
            "mov.b32 blo, %1;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p0;\n\t"
            "add.u32 alo, alo, 2;\n\t"
            "add.u32 blo, blo, 256;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
            "}\n"
            :: "r"(p_lo), "r"(vb_lo1), "r"((tmem_o + (128))), "r"(((t_1 - 1 == 0) ? 0 : 1)), "r"(_elected_3) : "memory");
                tcgen05_commit_leader(pv_done_addr, _elected_3);
                tcgen05_commit_leader(v_empty_addr + ((int)((unsigned int)(t_1 - 1) % 3)) * 8, _elected_3);
            }
            if (t_1 == ntiles - 1) {
                int _parity_p_full_1 = (int)((unsigned int)t_1 % 2);
                mbarrier_wait(p_full_addr, _parity_p_full_1);
                asm volatile("tcgen05.fence::after_thread_sync;");
                int p_lo_1 = ((smem_p_addr) >> 4) & 0x3FFF;
                int vb_lo0_1 = ((((smem_v_addr) >> 4) & 0x3FFF) | 0x2000000) + (t_1 % 3) * 1024;
                int vb_lo1_1 = ((((smem_v_addr + 8192) >> 4) & 0x3FFF) | 0x2000000) + (t_1 % 3) * 1024;
                uint32_t _elected_4 = elect_sync();
                asm volatile(
            "{\n\t"
            ".reg .pred leader, p0, p1;\n\t"
            ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
            ".reg .b64 da, db;\n\t"
            "setp.ne.b32 leader, %4, 0;\n\t"
            "setp.ne.b32 p0, %3, 0;\n\t"
            "setp.ne.b32 p1, 1, 0;\n\t"
            ""
            "mov.b32 adhi, 0x80004020;\n\t"
            "mov.b32 bdhi, 0x40004040;\n\t"
            "mov.b32 id, 136380432;\n\t"
            "mov.b32 alo, %0;\n\t"
            "mov.b32 blo, %1;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p0;\n\t"
            "add.u32 alo, alo, 2;\n\t"
            "add.u32 blo, blo, 256;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
            "}\n"
            :: "r"(p_lo_1), "r"(vb_lo0_1), "r"(tmem_o), "r"(((t_1 == 0) ? 0 : 1)), "r"(_elected_4) : "memory");
                asm volatile(
            "{\n\t"
            ".reg .pred leader, p0, p1;\n\t"
            ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
            ".reg .b64 da, db;\n\t"
            "setp.ne.b32 leader, %4, 0;\n\t"
            "setp.ne.b32 p0, %3, 0;\n\t"
            "setp.ne.b32 p1, 1, 0;\n\t"
            ""
            "mov.b32 adhi, 0x80004020;\n\t"
            "mov.b32 bdhi, 0x40004040;\n\t"
            "mov.b32 id, 136380432;\n\t"
            "mov.b32 alo, %0;\n\t"
            "mov.b32 blo, %1;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p0;\n\t"
            "add.u32 alo, alo, 2;\n\t"
            "add.u32 blo, blo, 256;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
            "}\n"
            :: "r"(p_lo_1), "r"(vb_lo1_1), "r"((tmem_o + (128))), "r"(((t_1 == 0) ? 0 : 1)), "r"(_elected_4) : "memory");
                tcgen05_commit_leader(pv_done_addr, _elected_4);
                tcgen05_commit_leader(v_empty_addr + ((int)((unsigned int)t_1 % 3)) * 8, _elected_4);
            }
        }
    } else {
        if (warp_1 < 4) {
            float sv[64];
            unsigned int pw[16];
            for (int t_2 = 0; t_2 < ntiles; t_2++) {
                int st = t_2 % 2;
                int _stage_s_full = (int)((unsigned int)t_2 % 2);
                int _parity_s_full = (int)((unsigned int)t_2 / 2 % 2);
                mbarrier_wait(s_full_addr + (_stage_s_full) * 8, _parity_s_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(sv[0]), "=f"(sv[1]), "=f"(sv[2]), "=f"(sv[3]), "=f"(sv[4]), "=f"(sv[5]), "=f"(sv[6]), "=f"(sv[7]), "=f"(sv[8]), "=f"(sv[9]), "=f"(sv[10]), "=f"(sv[11]), "=f"(sv[12]), "=f"(sv[13]), "=f"(sv[14]), "=f"(sv[15]), "=f"(sv[16]), "=f"(sv[17]), "=f"(sv[18]), "=f"(sv[19]), "=f"(sv[20]), "=f"(sv[21]), "=f"(sv[22]), "=f"(sv[23]), "=f"(sv[24]), "=f"(sv[25]), "=f"(sv[26]), "=f"(sv[27]), "=f"(sv[28]), "=f"(sv[29]), "=f"(sv[30]), "=f"(sv[31])
                    : "r"(t_row + (unsigned int)(st * 64)));
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(sv[32]), "=f"(sv[33]), "=f"(sv[34]), "=f"(sv[35]), "=f"(sv[36]), "=f"(sv[37]), "=f"(sv[38]), "=f"(sv[39]), "=f"(sv[40]), "=f"(sv[41]), "=f"(sv[42]), "=f"(sv[43]), "=f"(sv[44]), "=f"(sv[45]), "=f"(sv[46]), "=f"(sv[47]), "=f"(sv[48]), "=f"(sv[49]), "=f"(sv[50]), "=f"(sv[51]), "=f"(sv[52]), "=f"(sv[53]), "=f"(sv[54]), "=f"(sv[55]), "=f"(sv[56]), "=f"(sv[57]), "=f"(sv[58]), "=f"(sv[59]), "=f"(sv[60]), "=f"(sv[61]), "=f"(sv[62]), "=f"(sv[63])
                    : "r"(t_row + (unsigned int)(st * 64 + 32)));
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(s_free_addr + ((int)((unsigned int)t_2 % 2)) * 8);
                unsigned int mword = tmask[t_2 % 3 * 32 + lane_1];
                unsigned int sel_0 = __ballot_sync(0xFFFFFFFF, (mword >> (unsigned int)warp_1 & 1) != 0);
                if (!(sel_0 & (1u << 0))) sv[0] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 1))) sv[1] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 2))) sv[2] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 3))) sv[3] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 4))) sv[4] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 5))) sv[5] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 6))) sv[6] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 7))) sv[7] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 8))) sv[8] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 9))) sv[9] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 10))) sv[10] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 11))) sv[11] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 12))) sv[12] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 13))) sv[13] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 14))) sv[14] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 15))) sv[15] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 16))) sv[16] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 17))) sv[17] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 18))) sv[18] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 19))) sv[19] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 20))) sv[20] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 21))) sv[21] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 22))) sv[22] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 23))) sv[23] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 24))) sv[24] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 25))) sv[25] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 26))) sv[26] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 27))) sv[27] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 28))) sv[28] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 29))) sv[29] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 30))) sv[30] = -CUDART_INF_F;
                if (!(sel_0 & (1u << 31))) sv[31] = -CUDART_INF_F;
                unsigned int sel_1 = __ballot_sync(0xFFFFFFFF, (mword >> (unsigned int)(8 + warp_1) & 1) != 0);
                if (!(sel_1 & (1u << 0))) sv[32] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 1))) sv[33] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 2))) sv[34] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 3))) sv[35] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 4))) sv[36] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 5))) sv[37] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 6))) sv[38] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 7))) sv[39] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 8))) sv[40] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 9))) sv[41] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 10))) sv[42] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 11))) sv[43] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 12))) sv[44] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 13))) sv[45] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 14))) sv[46] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 15))) sv[47] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 16))) sv[48] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 17))) sv[49] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 18))) sv[50] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 19))) sv[51] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 20))) sv[52] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 21))) sv[53] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 22))) sv[54] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 23))) sv[55] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 24))) sv[56] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 25))) sv[57] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 26))) sv[58] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 27))) sv[59] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 28))) sv[60] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 29))) sv[61] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 30))) sv[62] = -CUDART_INF_F;
                if (!(sel_1 & (1u << 31))) sv[63] = -CUDART_INF_F;
                float2 _reg_reduce_max2_6 = {-CAKE_INF, -CAKE_INF};
                row_max_x32_accum(&sv[0], _reg_reduce_max2_6);
                row_max_x32_accum(&sv[32], _reg_reduce_max2_6);
                float _reg_array_reduce_5 = row_max_reduce(_reg_reduce_max2_6);
                float tile_max = _reg_array_reduce_5 * scale_log2;
                float m_new = m_run;
                if (tile_max > m_run) {
                    m_new = tile_max;
                }
                float m_use = ((m_new != -CUDART_INF_F) ? m_new : 0.0f);
                float alpha = approx_exp2(m_run - m_use);
                int grow = __any_sync(0xFFFFFFFF, m_new > m_run);
                float neg_off = 8.807354922057604f - m_use;  // log2(448)
                const float2 _fma_b2_7 = {scale_log2, scale_log2};
                const float2 _fma_c2_8 = {neg_off, neg_off};
                #pragma unroll
                for (int _lf = 0; _lf < 32; _lf++)
                    fma_f32x2_inplace(&reinterpret_cast<float2*>(sv)[_lf], _fma_b2_7, _fma_c2_8);
                #pragma unroll
                for (int _le = 0; _le < 64; _le++) {
                    sv[_le] = approx_exp2(sv[_le]);
                }
                float2 _reg_reduce_sum2_9 = make_float2(0.0f, 0.0f);
                softmax_block_sum(&sv[0], &_reg_reduce_sum2_9);
                softmax_block_sum(&sv[32], &_reg_reduce_sum2_9);
                float tile_sum = _reg_reduce_sum2_9.x + _reg_reduce_sum2_9.y;
                l_run = l_run * alpha + tile_sum;
                m_run = m_new;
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
                        : "=r"(_packed) : "f"(sv[4]), "f"(sv[5]),
                                           "f"(sv[6]), "f"(sv[7]));
                    pw[1] = _packed;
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
                    pw[2] = _packed;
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
                    pw[3] = _packed;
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
                    pw[4] = _packed;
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
                    pw[5] = _packed;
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
                    pw[6] = _packed;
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
                    pw[7] = _packed;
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
                        : "=r"(_packed) : "f"(sv[32]), "f"(sv[33]),
                                           "f"(sv[34]), "f"(sv[35]));
                    pw[8] = _packed;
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
                        : "=r"(_packed) : "f"(sv[36]), "f"(sv[37]),
                                           "f"(sv[38]), "f"(sv[39]));
                    pw[9] = _packed;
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
                        : "=r"(_packed) : "f"(sv[40]), "f"(sv[41]),
                                           "f"(sv[42]), "f"(sv[43]));
                    pw[10] = _packed;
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
                        : "=r"(_packed) : "f"(sv[44]), "f"(sv[45]),
                                           "f"(sv[46]), "f"(sv[47]));
                    pw[11] = _packed;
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
                        : "=r"(_packed) : "f"(sv[48]), "f"(sv[49]),
                                           "f"(sv[50]), "f"(sv[51]));
                    pw[12] = _packed;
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
                        : "=r"(_packed) : "f"(sv[52]), "f"(sv[53]),
                                           "f"(sv[54]), "f"(sv[55]));
                    pw[13] = _packed;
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
                        : "=r"(_packed) : "f"(sv[56]), "f"(sv[57]),
                                           "f"(sv[58]), "f"(sv[59]));
                    pw[14] = _packed;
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
                        : "=r"(_packed) : "f"(sv[60]), "f"(sv[61]),
                                           "f"(sv[62]), "f"(sv[63]));
                    pw[15] = _packed;
                }
                int _parity_pv_done = (int)((unsigned int)t_2 % 2) ^ 1;
                mbarrier_wait(pv_done_addr, _parity_pv_done);
                asm volatile("tcgen05.fence::after_thread_sync;");
                if (t_2 > 0 && grow != 0) {
                    for (int q = 0; q < 8; q++) {
                        unsigned int o_addr = t_row + (unsigned int)(256 + q * 32);
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(ov[0]), "=f"(ov[1]), "=f"(ov[2]), "=f"(ov[3]), "=f"(ov[4]), "=f"(ov[5]), "=f"(ov[6]), "=f"(ov[7]), "=f"(ov[8]), "=f"(ov[9]), "=f"(ov[10]), "=f"(ov[11]), "=f"(ov[12]), "=f"(ov[13]), "=f"(ov[14]), "=f"(ov[15]), "=f"(ov[16]), "=f"(ov[17]), "=f"(ov[18]), "=f"(ov[19]), "=f"(ov[20]), "=f"(ov[21]), "=f"(ov[22]), "=f"(ov[23]), "=f"(ov[24]), "=f"(ov[25]), "=f"(ov[26]), "=f"(ov[27]), "=f"(ov[28]), "=f"(ov[29]), "=f"(ov[30]), "=f"(ov[31])
                            : "r"(o_addr));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        const float2 _scale2_10 = {alpha, alpha};
                        #pragma unroll
                        for (int _ls = 0; _ls < 16; _ls++)
                            mul_f32x2_inplace(&reinterpret_cast<float2*>(ov)[_ls], _scale2_10);
                        tmem_st_x32_f32(o_addr, ov);
                    }
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                }
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_p_addr + (unsigned int)(row * 64 + (0 ^ row / 2 % 4) * 16)), "r"(pw[0]), "r"(pw[1]), "r"(pw[2]), "r"(pw[3]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_p_addr + (unsigned int)(row * 64 + (1 ^ row / 2 % 4) * 16)), "r"(pw[4]), "r"(pw[5]), "r"(pw[6]), "r"(pw[7]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_p_addr + (unsigned int)(row * 64 + (2 ^ row / 2 % 4) * 16)), "r"(pw[8]), "r"(pw[9]), "r"(pw[10]), "r"(pw[11]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_p_addr + (unsigned int)(row * 64 + (3 ^ row / 2 % 4) * 16)), "r"(pw[12]), "r"(pw[13]), "r"(pw[14]), "r"(pw[15]) : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(p_full_addr);
                if (t_2 == ntiles - 1) {
                    int _parity_pv_done_1 = (int)((unsigned int)t_2 % 2);
                    mbarrier_wait(pv_done_addr, _parity_pv_done_1);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                }
            }
        }
    }
    if (warp_1 < 4) {
        stats[2 * row] = m_run;
        stats[2 * row + 1] = l_run;
    }
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    __syncthreads();
    int rank = cta % 4;
    if (warp_1 < 4) {
        float peer[8];
        uint32_t _cluster_mapa_11;
        asm volatile(
            "mapa.shared::cluster.u32 %0, %1, %2;"
            : "=r"(_cluster_mapa_11) : "r"(stats_addr + (unsigned int)(row * 8)), "r"(0));
        asm volatile("ld.shared::cluster.v2.b32 {%0,%1}, [%2];"
            : "=r"(*reinterpret_cast<uint32_t*>(&peer[0])), "=r"(*reinterpret_cast<uint32_t*>(&peer[(0) + 1]))
            : "r"(_cluster_mapa_11));
        uint32_t _cluster_mapa_12;
        asm volatile(
            "mapa.shared::cluster.u32 %0, %1, %2;"
            : "=r"(_cluster_mapa_12) : "r"(stats_addr + (unsigned int)(row * 8)), "r"(1));
        asm volatile("ld.shared::cluster.v2.b32 {%0,%1}, [%2];"
            : "=r"(*reinterpret_cast<uint32_t*>(&peer[2])), "=r"(*reinterpret_cast<uint32_t*>(&peer[(2) + 1]))
            : "r"(_cluster_mapa_12));
        uint32_t _cluster_mapa_13;
        asm volatile(
            "mapa.shared::cluster.u32 %0, %1, %2;"
            : "=r"(_cluster_mapa_13) : "r"(stats_addr + (unsigned int)(row * 8)), "r"(2));
        asm volatile("ld.shared::cluster.v2.b32 {%0,%1}, [%2];"
            : "=r"(*reinterpret_cast<uint32_t*>(&peer[4])), "=r"(*reinterpret_cast<uint32_t*>(&peer[(4) + 1]))
            : "r"(_cluster_mapa_13));
        uint32_t _cluster_mapa_14;
        asm volatile(
            "mapa.shared::cluster.u32 %0, %1, %2;"
            : "=r"(_cluster_mapa_14) : "r"(stats_addr + (unsigned int)(row * 8)), "r"(3));
        asm volatile("ld.shared::cluster.v2.b32 {%0,%1}, [%2];"
            : "=r"(*reinterpret_cast<uint32_t*>(&peer[6])), "=r"(*reinterpret_cast<uint32_t*>(&peer[(6) + 1]))
            : "r"(_cluster_mapa_14));
        float m_all = -CUDART_INF_F;
        m_all = fmaxf(m_all, peer[0]);
        m_all = fmaxf(m_all, peer[2]);
        m_all = fmaxf(m_all, peer[4]);
        m_all = fmaxf(m_all, peer[6]);
        float m_ref = ((m_all != -CUDART_INF_F) ? m_all : 0.0f);
        float l_all = 0.0f;
        float _exp2_15 = approx_exp2(peer[0] - m_ref);
        l_all = l_all + peer[1] * _exp2_15;
        float _exp2_16 = approx_exp2(peer[2] - m_ref);
        l_all = l_all + peer[3] * _exp2_16;
        float _exp2_17 = approx_exp2(peer[4] - m_ref);
        l_all = l_all + peer[5] * _exp2_17;
        float _exp2_18 = approx_exp2(peer[6] - m_ref);
        l_all = l_all + peer[7] * _exp2_18;
        float f_row = 0.0f;
        if (l_all > 0.0f) {
            float _exp2_19 = approx_exp2(m_run - m_ref);
            f_row = _exp2_19 * (out_scale / l_all);
        }
        for (int q_1 = 0; q_1 < 8; q_1++) {
            if (ntiles > 0) {
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(ov[0]), "=f"(ov[1]), "=f"(ov[2]), "=f"(ov[3]), "=f"(ov[4]), "=f"(ov[5]), "=f"(ov[6]), "=f"(ov[7]), "=f"(ov[8]), "=f"(ov[9]), "=f"(ov[10]), "=f"(ov[11]), "=f"(ov[12]), "=f"(ov[13]), "=f"(ov[14]), "=f"(ov[15]), "=f"(ov[16]), "=f"(ov[17]), "=f"(ov[18]), "=f"(ov[19]), "=f"(ov[20]), "=f"(ov[21]), "=f"(ov[22]), "=f"(ov[23]), "=f"(ov[24]), "=f"(ov[25]), "=f"(ov[26]), "=f"(ov[27]), "=f"(ov[28]), "=f"(ov[29]), "=f"(ov[30]), "=f"(ov[31])
                    : "r"(t_row + (unsigned int)(256 + q_1 * 32)));
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            } else {
                #pragma unroll
                for (int c = 0; c < 32; c++) {
                    ov[c] = 0.0f;
                }
            }
            const float2 _scale2_20 = {f_row, f_row};
            #pragma unroll
            for (int _ls = 0; _ls < 16; _ls++)
                mul_f32x2_inplace(&reinterpret_cast<float2*>(ov)[_ls], _scale2_20);
            #pragma unroll
            for (int _lp = 0; _lp < 16; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ov[_lp*2 + 0], ov[_lp*2+1 + 0]));
                ob[_lp] = *(uint32_t*)&_bf2;
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(obuf_addr + (unsigned int)(row * 512 + (q_1 * 4 ^ row % 8) * 16)), "r"(ob[0]), "r"(ob[1]), "r"(ob[2]), "r"(ob[3]) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(obuf_addr + (unsigned int)(row * 512 + (q_1 * 4 + 1 ^ row % 8) * 16)), "r"(ob[4]), "r"(ob[5]), "r"(ob[6]), "r"(ob[7]) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(obuf_addr + (unsigned int)(row * 512 + (q_1 * 4 + 2 ^ row % 8) * 16)), "r"(ob[8]), "r"(ob[9]), "r"(ob[10]), "r"(ob[11]) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(obuf_addr + (unsigned int)(row * 512 + (q_1 * 4 + 3 ^ row % 8) * 16)), "r"(ob[12]), "r"(ob[13]), "r"(ob[14]), "r"(ob[15]) : "memory");
        }
    }
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    __syncthreads();
    float acc[8];
    unsigned int got[4];
    float gotf[8];
    unsigned int pk[4];
    for (int item = tid_1; item < 1024; item += 288) {
        int r = item / 8;
        int j = rank * 8 + item % 8;
        if (r / 32 < ntok) {
            unsigned int o_at = obuf_addr + (unsigned int)(r * 512 + (j ^ r % 8) * 16);
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&got[0])), "=r"(*reinterpret_cast<uint32_t*>(&got[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&got[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&got[(0) + 3]))
                : "r"(o_at));
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                (&acc[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(got[_pair]) << 16);
                (&acc[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(got[_pair]) & 0xffff0000u);
            }
            uint32_t _cluster_mapa_21;
            asm volatile(
                "mapa.shared::cluster.u32 %0, %1, %2;"
                : "=r"(_cluster_mapa_21) : "r"(o_at), "r"((rank + 1) % 4));
            asm volatile("ld.shared::cluster.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&got[0])), "=r"(*reinterpret_cast<uint32_t*>(&got[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&got[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&got[(0) + 3]))
                : "r"(_cluster_mapa_21));
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                (&gotf[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(got[_pair]) << 16);
                (&gotf[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(got[_pair]) & 0xffff0000u);
            }
            #pragma unroll
            for (int _la = 0; _la < 8; _la++)
                acc[_la] = acc[_la] + gotf[_la];
            uint32_t _cluster_mapa_22;
            asm volatile(
                "mapa.shared::cluster.u32 %0, %1, %2;"
                : "=r"(_cluster_mapa_22) : "r"(o_at), "r"((rank + 2) % 4));
            asm volatile("ld.shared::cluster.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&got[0])), "=r"(*reinterpret_cast<uint32_t*>(&got[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&got[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&got[(0) + 3]))
                : "r"(_cluster_mapa_22));
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                (&gotf[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(got[_pair]) << 16);
                (&gotf[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(got[_pair]) & 0xffff0000u);
            }
            #pragma unroll
            for (int _la = 0; _la < 8; _la++)
                acc[_la] = acc[_la] + gotf[_la];
            uint32_t _cluster_mapa_23;
            asm volatile(
                "mapa.shared::cluster.u32 %0, %1, %2;"
                : "=r"(_cluster_mapa_23) : "r"(o_at), "r"((rank + 3) % 4));
            asm volatile("ld.shared::cluster.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&got[0])), "=r"(*reinterpret_cast<uint32_t*>(&got[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&got[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&got[(0) + 3]))
                : "r"(_cluster_mapa_23));
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                (&gotf[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(got[_pair]) << 16);
                (&gotf[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(got[_pair]) & 0xffff0000u);
            }
            #pragma unroll
            for (int _la = 0; _la < 8; _la++)
                acc[_la] = acc[_la] + gotf[_la];
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc[_lp*2 + 0], acc[_lp*2+1 + 0]));
                pk[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(reinterpret_cast<unsigned int*>(out + (((long long)row0 * 32 + (long long)r) * 256 + (long long)(j * 8))))[0] = reinterpret_cast<int4*>(pk)[0];
        }
    }
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    __syncthreads();

    // Cleanup
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    asm volatile("barrier.cluster.arrive.release.aligned;");
    asm volatile("barrier.cluster.wait.acquire.aligned;");

    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(512));
    }
}

} // extern "C"

