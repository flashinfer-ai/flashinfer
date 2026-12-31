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
#define TMEM_NCOLS 192
#define TMEM_S_OFFSET 0
#define TMEM_O0_OFFSET 32
#define TMEM_O1_OFFSET 64
#define TMEM_K_OFFSET 128
#define SMEM_SMEM_Q_OFF 1024
#define SMEM_SMEM_Q_STAGE_BYTES 8192
#define SMEM_SMEM_Q_STRIDE 8192
#define SMEM_SMEM_V_OFF 9216
#define SMEM_SMEM_V_STAGE_BYTES 32768
#define SMEM_SMEM_V_STRIDE 32768
#define SMEM_SMEM_P_OFF 41984
#define SMEM_SMEM_P_STAGE_BYTES 4096
#define SMEM_SMEM_P_STRIDE 4096
#define SMEM_SMEM_RAW_OFF 46080
#define SMEM_SMEM_RAW_STAGE_BYTES 43008
#define SMEM_SMEM_RAW_STRIDE 43008
#define SMEM_SMEM_SLOT_OFF 89088
#define SMEM_SMEM_SLOT_STAGE_BYTES 8704
#define SMEM_SMEM_SLOT_STRIDE 8704
#define SMEM_SMEM_RED_OFF 97792
#define SMEM_SMEM_RED_STAGE_BYTES 512
#define SMEM_SMEM_RED_STRIDE 512
#define SMEM_SMEM_STAT_OFF 98304
#define SMEM_SMEM_STAT_STAGE_BYTES 1024
#define SMEM_SMEM_STAT_STRIDE 1024
#define SMEM_SMEM_LSUM_OFF 99328
#define SMEM_SMEM_LSUM_STAGE_BYTES 128
#define SMEM_SMEM_LSUM_STRIDE 128
#define SMEM_SMEM_MLT_OFF 99456
#define SMEM_SMEM_MLT_STAGE_BYTES 4096
#define SMEM_SMEM_MLT_STRIDE 4096
#define SMEM_SMEM_WGT_OFF 103552
#define SMEM_SMEM_WGT_STAGE_BYTES 128
#define SMEM_SMEM_WGT_STRIDE 128
#define SMEM_SMEM_FLAG_OFF 103680
#define SMEM_SMEM_FLAG_STAGE_BYTES 32
#define SMEM_SMEM_FLAG_STRIDE 32
#define SMEM_SMEM_RECV_OFF 9216
#define SMEM_SMEM_RECV_STAGE_BYTES 32768
#define SMEM_SMEM_RECV_STRIDE 32768
#define SMEM_TOTAL 107904
#define THREADS 256
#define LAUNCH_MIN_BLOCKS 2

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


// NVFP4 -> FP8 E4M3 with the stock conversion's bits: RN_satfinite_E4M3((e * sf) * fl(1/6)), as
// FlashInfer's compact_nvfp4_kv_cache computes it. Per block of 16 values, a table of the E4M3
// bytes of the 8 E2M1 magnitudes under the block scale; prmt then picks each code's byte and
// the code's sign bit is XORed in (the method of vLLM's nvfp4_native Triton kernel).

// Two E4M3 scale bytes (low byte first) as exact FP32 values.
__device__ __forceinline__ void e4m3x2_to_f32x2(uint16_t b, float& lo, float& hi) {
    asm("{\n\t"
        ".reg .b32 h;\n\t"
        ".reg .b16 l, u;\n\t"
        "cvt.rn.f16x2.e4m3x2 h, %2;\n\t"
        "mov.b32 {l, u}, h;\n\t"
        "cvt.f32.f16 %0, l;\n\t"
        "cvt.f32.f16 %1, u;\n\t"
        "}" : "=f"(lo), "=f"(hi) : "h"(b));
}

// The E4M3 bytes of m * sf / 6 for m = 0, 0.5, 1, 1.5 (lo, byte i for code i) and 2, 3, 4, 6
// (hi), and the sign mask (0 for a NaN scale). With c = fl(1/6) = (1 + 2^-25) / 6 and y = fl(sf c),
// fl(m sf c) is m y for m = 0, 0.5, 1, 2, 4 and sf / 4, sf / 2, sf for m = 1.5, 3, 6.
__device__ __forceinline__ void nvfp4_table(float sf, uint32_t& lo, uint32_t& hi, uint32_t& sgn) {
    asm("{\n\t"
        ".reg .b16 a, b, c, d;\n\t"
        ".reg .f32 y, z, h1, h3, t2, t4, y3;\n\t"
        ".reg .pred isn;\n\t"
        "mul.rn.f32 y, %3, 0f3E2AAAAB;\n\t"
        "mul.rn.f32 z, y, 0f00000000;\n\t"
        "mul.rn.f32 h1, y, 0f3F000000;\n\t"
        "mul.rn.f32 t2, y, 0f40000000;\n\t"
        "mul.rn.f32 t4, y, 0f40800000;\n\t"
        "mul.rn.f32 h3, %3, 0f3E800000;\n\t"
        "mul.rn.f32 y3, %3, 0f3F000000;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 a, h1, z;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 b, h3, y;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 c, y3, t2;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 d, %3, t4;\n\t"
        "mov.b32 %0, {a, b};\n\t"
        "mov.b32 %1, {c, d};\n\t"
        "testp.notanumber.f32 isn, %3;\n\t"
        "selp.b32 %2, 0, 0x80808080, isn;\n\t"
        "}" : "=r"(lo), "=r"(hi), "=r"(sgn) : "f"(sf));
}

// A scale byte's table entry, built once per CTA into shared memory by nvfp4_table.
__device__ __forceinline__ uint4 nvfp4_lookup(const char* table, uint32_t scale_byte) {
    return *reinterpret_cast<const uint4*>(table + scale_byte * 16);
}

// One packed word (8 E2M1 codes, low nibble first) -> the E4M3 bytes of dims 0-3 (d0), 4-7 (d1).
__device__ __forceinline__ void nvfp4_select(uint32_t p, uint32_t lo, uint32_t hi, uint32_t sgn,
                                             uint32_t& d0, uint32_t& d1) {
    asm("{\n\t"
        ".reg .b32 m, h, a, g;\n\t"
        "and.b32 m, %2, 0x77777777;\n\t"
        "prmt.b32 %0, %3, %4, m;\n\t"
        "shr.u32 h, m, 16;\n\t"
        "prmt.b32 %1, %3, %4, h;\n\t"
        "shl.b32 a, %2, 4;\n\t"
        "prmt.b32 g, a, %2, 0x5140;\n\t"
        "and.b32 g, g, %5;\n\t"
        "xor.b32 %0, %0, g;\n\t"
        "prmt.b32 g, a, %2, 0x7362;\n\t"
        "and.b32 g, g, %5;\n\t"
        "xor.b32 %1, %1, g;\n\t"
        "}" : "=&r"(d0), "=&r"(d1) : "r"(p), "r"(lo), "r"(hi), "r"(sgn));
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


__device__ __forceinline__ float safe_div(float a, float b) { return b > 0.0f ? a / b : 0.0f; }

extern "C" {

__global__ __launch_bounds__(256, LAUNCH_MIN_BLOCKS) void
kernel_kf_mtp0_cake_attn(uint8_t* __restrict__ query, uint8_t* __restrict__ kv_cache, int* __restrict__ positions, int* __restrict__ block_table, __nv_bfloat16* __restrict__ part_o, float* __restrict__ part_ml, __nv_bfloat16* __restrict__ out, int rows, int table_width, int num_splits, int keys_per_split, float qk_scale_log2, float out_scale, float* __restrict__ lse, int* __restrict__ lengths)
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
    #define bar_s_addr (mbar_base + 0)
    #define bar_o_addr (mbar_base + 8)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Kernel setup ops
    uint8_t* smem_q = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int smem_q_addr = smem + 1024;
    uint8_t* smem_v = reinterpret_cast<uint8_t*>(smem_raw + 9216);
    const int smem_v_addr = smem + 9216;
    uint8_t* smem_p = reinterpret_cast<uint8_t*>(smem_raw + 41984);
    const int smem_p_addr = smem + 41984;
    uint8_t* smem_raw_1 = reinterpret_cast<uint8_t*>(smem_raw + 46080);
    const int smem_raw_addr = smem + 46080;
    int* smem_slot = reinterpret_cast<int*>(smem_raw + 89088);
    const int smem_slot_addr = smem + 89088;
    float* smem_red = reinterpret_cast<float*>(smem_raw + 97792);
    const int smem_red_addr = smem + 97792;
    float* smem_stat = reinterpret_cast<float*>(smem_raw + 98304);
    const int smem_stat_addr = smem + 98304;
    float* smem_lsum = reinterpret_cast<float*>(smem_raw + 99328);
    const int smem_lsum_addr = smem + 99328;
    float* smem_mlt = reinterpret_cast<float*>(smem_raw + 99456);
    const int smem_mlt_addr = smem + 99456;
    float* smem_wgt = reinterpret_cast<float*>(smem_raw + 103552);
    const int smem_wgt_addr = smem + 103552;
    int* smem_flag = reinterpret_cast<int*>(smem_raw + 103680);
    const int smem_flag_addr = smem + 103680;
    // The dequantization table: entry s (16 bytes) is nvfp4_table's {lo, hi, sign mask} for scale byte s.
    const char* smem_dq = smem_raw + 103808;
    float* smem_recv = reinterpret_cast<float*>(smem_raw + 9216);
    const int smem_recv_addr = smem + 9216;

    // Mbarrier init (2 pipeline groups, 0 ordered-sequence groups, 2 barriers)
    // Mbarriers at smem_raw[0..16)

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // bar_s: 1 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            // bar_o: 1 barriers, init_count=1
            mbarrier_init(smem + 8, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();

    // TMEM alloc (256 columns, 192 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 16);
    if (warp == 0) {
        int _tmem_hold = smem + 16;
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(256) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const int taddr = tmem_addr_storage[0];

    // Kernel post-init ops
    const int tmem_s = taddr;
    const int tmem_o0 = taddr + 32;
    const int tmem_o1 = taddr + 64;
    const int tmem_k = taddr + 128;

    // === Task calls (declaration order) ===
    int unit = blockIdx.x;
    int row = unit / num_splits;
    int split = unit - row * num_splits;
    int req = row / rows;
    int key_begin = split * keys_per_split;
    int key_count = ((keys_per_split) < (2048 - key_begin) ? (keys_per_split) : (2048 - key_begin));
    bool empty = false;
    if (lengths != nullptr) {
        // Valid keys come first in positions. Split them evenly over the splits: the chunk is
        // ceil(len / num_splits) rounded up to whole 128-key tiles (so keys_per_split is not
        // used here). A split past the last valid key is empty: it runs one all-masked tile
        // and contributes (max -inf, sum 0) to the combine, as a fully masked split did before.
        int len = lengths[row];
        len = len < 0 ? 0 : (len > 2048 ? 2048 : len);
        int chunk = ((len + num_splits - 1) / num_splits + 127) / 128 * 128;
        chunk = chunk < 128 ? 128 : chunk;
        const int kb = split * chunk;
        empty = kb >= len;
        key_begin = empty ? 0 : kb;
        key_count = empty ? 1 : ((chunk) < (len - kb) ? (chunk) : (len - kb));
    }
    int num_tiles = (key_count + 127) / 128;
    int t = tid;
    int w = warp;
    int l = lane;
    int key = t % 128;
    int half = t / 128;
    int quarter = w % 4;
    long long pos_base = (long long)row * 2048 + (long long)key_begin;
    long long bt_base = (long long)req * (long long)table_width;
    if (t < 128) {
        int _min_0 = ((t) < (key_count - 1) ? (t) : (key_count - 1));
        int p0 = positions[pos_base + (long long)_min_0];
        int _max_1 = ((p0) > (0) ? (p0) : (0));
        int pg0 = block_table[bt_base + (long long)(_max_1 / 64)];
        smem_slot[t] = ((p0 >= 0 && t < key_count && !empty) ? pg0 * 64 + p0 % 64 : -1);
    }
    long long q_base = (long long)row * 8192;
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        int chunk = j * 256 + t;
        int h = chunk / 16;
        int c = chunk % 16;
        unsigned int dst = smem_q_addr + (unsigned int)(c / 8 * 4096 + h * 128 + (c % 8 ^ h % 8) * 16);
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
            :: "r"(dst), "l"(query + (q_base + (long long)(h * 256 + c * 16))));
    }
    asm volatile("cp.async.commit_group;");
    {
        float sf_t, sf_u;
        e4m3x2_to_f32x2((uint16_t)(tid | tid << 8), sf_t, sf_u);
        uint4 e;
        nvfp4_table(sf_t, e.x, e.y, e.z);
        e.w = 0;
        *reinterpret_cast<uint4*>(smem_raw + 103808 + tid * 16) = e;
    }
    __syncthreads();
    float m_run = -CUDART_INF_F;
    float lpart[16] = {0};
    float sc[16];
    float tmp[8];
    float mu[16];
    float mref[16] = {0};
    float al[16];
    float ob[32];
    unsigned int rk[16];
    unsigned int kw[32];
    unsigned int sw[8];
    unsigned int rv[16];
    unsigned int sv[8];
    unsigned int pw[4];
    unsigned int lane_off = (unsigned int)(quarter * 32 << 16);
    unsigned int taddr_s = (unsigned int)tmem_s + lane_off + (unsigned int)(half * 16);
    unsigned int taddr_k = (unsigned int)tmem_k + lane_off + (unsigned int)(half * 32);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int idx = i * 256 + t;
        int kd = idx / 8;
        int cd = idx % 8;
        int sd = smem_slot[kd];
        int sd0 = ((sd) > (0) ? (sd) : (0));
        long long based = (long long)(sd0 / 64) * 18432 + (long long)(sd0 % 64 * 128 + cd * 16);
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
            :: "r"(smem_raw_addr + (unsigned int)(kd * 128 + (cd ^ kd % 8) * 16)), "l"(kv_cache + based), "r"((unsigned int)(((sd >= 0) ? 16 : 0))));
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
            :: "r"(smem_raw_addr + (unsigned int)(18432 + kd * 128 + (cd ^ kd % 8) * 16)), "l"(kv_cache + (based + 9216)), "r"((unsigned int)(((sd >= 0) ? 16 : 0))));
    }
    #pragma unroll
    for (int i_1 = 0; i_1 < 2; i_1++) {
        int idv = i_1 * 256 + t;
        int kvs = idv / 4;
        int cvs = idv % 4;
        int svs = smem_slot[kvs];
        int svs0 = ((svs) > (0) ? (svs) : (0));
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
            :: "r"(smem_raw_addr + (unsigned int)(34816 + kvs * 64 + (cvs ^ kvs / 2 % 4) * 16)), "l"(kv_cache + ((long long)(svs0 / 64) * 18432 + (long long)(17408 + svs0 % 64 / 4 * 64 + cvs * 16))), "r"((unsigned int)(((svs >= 0) ? 16 : 0))));
    }
    if (t < 128) {
        int sks = smem_slot[t];
        int sks0 = ((sks) > (0) ? (sks) : (0));
        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
            :: "r"(smem_raw_addr + (unsigned int)(16384 + t * 16)), "l"(kv_cache + ((long long)(sks0 / 64) * 18432 + (long long)(8192 + sks0 % 64 * 16))), "r"((unsigned int)(((sks >= 0) ? 16 : 0))));
    }
    asm volatile("cp.async.commit_group;");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    int prest[8];
    int kr_0 = 128 + t;
    int _min_2 = ((kr_0) < (key_count - 1) ? (kr_0) : (key_count - 1));
    prest[0] = positions[pos_base + (long long)_min_2];
    int kr_1 = 384 + t;
    int _min_3 = ((kr_1) < (key_count - 1) ? (kr_1) : (key_count - 1));
    prest[1] = positions[pos_base + (long long)_min_3];
    int kr_2 = 640 + t;
    int _min_4 = ((kr_2) < (key_count - 1) ? (kr_2) : (key_count - 1));
    prest[2] = positions[pos_base + (long long)_min_4];
    int kr_3 = 896 + t;
    int _min_5 = ((kr_3) < (key_count - 1) ? (kr_3) : (key_count - 1));
    prest[3] = positions[pos_base + (long long)_min_5];
    int kr_4 = 1152 + t;
    int _min_6 = ((kr_4) < (key_count - 1) ? (kr_4) : (key_count - 1));
    prest[4] = positions[pos_base + (long long)_min_6];
    int kr_5 = 1408 + t;
    int _min_7 = ((kr_5) < (key_count - 1) ? (kr_5) : (key_count - 1));
    prest[5] = positions[pos_base + (long long)_min_7];
    int kr_6 = 1664 + t;
    int _min_8 = ((kr_6) < (key_count - 1) ? (kr_6) : (key_count - 1));
    prest[6] = positions[pos_base + (long long)_min_8];
    int kr_7 = 1920 + t;
    int _min_9 = ((kr_7) < (key_count - 1) ? (kr_7) : (key_count - 1));
    prest[7] = positions[pos_base + (long long)_min_9];
    int kr2_0 = 128 + t;
    int _max_10 = ((prest[0]) > (0) ? (prest[0]) : (0));
    int pgr_0 = block_table[bt_base + (long long)(_max_10 / 64)];
    smem_slot[kr2_0] = ((prest[0] >= 0 && kr2_0 < key_count) ? pgr_0 * 64 + prest[0] % 64 : -1);
    int kr2_1 = 384 + t;
    int _max_11 = ((prest[1]) > (0) ? (prest[1]) : (0));
    int pgr_1 = block_table[bt_base + (long long)(_max_11 / 64)];
    smem_slot[kr2_1] = ((prest[1] >= 0 && kr2_1 < key_count) ? pgr_1 * 64 + prest[1] % 64 : -1);
    int kr2_2 = 640 + t;
    int _max_12 = ((prest[2]) > (0) ? (prest[2]) : (0));
    int pgr_2 = block_table[bt_base + (long long)(_max_12 / 64)];
    smem_slot[kr2_2] = ((prest[2] >= 0 && kr2_2 < key_count) ? pgr_2 * 64 + prest[2] % 64 : -1);
    int kr2_3 = 896 + t;
    int _max_13 = ((prest[3]) > (0) ? (prest[3]) : (0));
    int pgr_3 = block_table[bt_base + (long long)(_max_13 / 64)];
    smem_slot[kr2_3] = ((prest[3] >= 0 && kr2_3 < key_count) ? pgr_3 * 64 + prest[3] % 64 : -1);
    int kr2_4 = 1152 + t;
    int _max_14 = ((prest[4]) > (0) ? (prest[4]) : (0));
    int pgr_4 = block_table[bt_base + (long long)(_max_14 / 64)];
    smem_slot[kr2_4] = ((prest[4] >= 0 && kr2_4 < key_count) ? pgr_4 * 64 + prest[4] % 64 : -1);
    int kr2_5 = 1408 + t;
    int _max_15 = ((prest[5]) > (0) ? (prest[5]) : (0));
    int pgr_5 = block_table[bt_base + (long long)(_max_15 / 64)];
    smem_slot[kr2_5] = ((prest[5] >= 0 && kr2_5 < key_count) ? pgr_5 * 64 + prest[5] % 64 : -1);
    int kr2_6 = 1664 + t;
    int _max_16 = ((prest[6]) > (0) ? (prest[6]) : (0));
    int pgr_6 = block_table[bt_base + (long long)(_max_16 / 64)];
    smem_slot[kr2_6] = ((prest[6] >= 0 && kr2_6 < key_count) ? pgr_6 * 64 + prest[6] % 64 : -1);
    int kr2_7 = 1920 + t;
    int _max_17 = ((prest[7]) > (0) ? (prest[7]) : (0));
    int pgr_7 = block_table[bt_base + (long long)(_max_17 / 64)];
    smem_slot[kr2_7] = ((prest[7] >= 0 && kr2_7 < key_count) ? pgr_7 * 64 + prest[7] % 64 : -1);
    #pragma unroll 1
    for (int tile = 0; tile < num_tiles; tile++) {
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        int my_slot = smem_slot[tile * 128 + key];
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&rk[0])), "=r"(*reinterpret_cast<uint32_t*>(&rk[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rk[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rk[(0) + 3]))
            : "r"(smem_raw_addr + (unsigned int)(key * 128 + (half * 4 ^ key % 8) * 16)));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&rk[4])), "=r"(*reinterpret_cast<uint32_t*>(&rk[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rk[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rk[(4) + 3]))
            : "r"(smem_raw_addr + (unsigned int)(key * 128 + (half * 4 + 1 ^ key % 8) * 16)));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&rk[8])), "=r"(*reinterpret_cast<uint32_t*>(&rk[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rk[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rk[(8) + 3]))
            : "r"(smem_raw_addr + (unsigned int)(key * 128 + (half * 4 + 2 ^ key % 8) * 16)));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&rk[12])), "=r"(*reinterpret_cast<uint32_t*>(&rk[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rk[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rk[(12) + 3]))
            : "r"(smem_raw_addr + (unsigned int)(key * 128 + (half * 4 + 3 ^ key % 8) * 16)));
        asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
            : "=r"(*reinterpret_cast<uint32_t*>(&sw[0])), "=r"(*reinterpret_cast<uint32_t*>(&sw[(0) + 1]))
            : "r"(smem_raw_addr + (unsigned int)(16384 + key * 16 + half * 8)));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&rv[0])), "=r"(*reinterpret_cast<uint32_t*>(&rv[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rv[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rv[(0) + 3]))
            : "r"(smem_raw_addr + (unsigned int)(18432 + key * 128 + (half * 4 ^ key % 8) * 16)));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&rv[4])), "=r"(*reinterpret_cast<uint32_t*>(&rv[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rv[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rv[(4) + 3]))
            : "r"(smem_raw_addr + (unsigned int)(18432 + key * 128 + (half * 4 + 1 ^ key % 8) * 16)));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&rv[8])), "=r"(*reinterpret_cast<uint32_t*>(&rv[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rv[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rv[(8) + 3]))
            : "r"(smem_raw_addr + (unsigned int)(18432 + key * 128 + (half * 4 + 2 ^ key % 8) * 16)));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&rv[12])), "=r"(*reinterpret_cast<uint32_t*>(&rv[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rv[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rv[(12) + 3]))
            : "r"(smem_raw_addr + (unsigned int)(18432 + key * 128 + (half * 4 + 3 ^ key % 8) * 16)));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&sv[0])), "=r"(*reinterpret_cast<uint32_t*>(&sv[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sv[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sv[(0) + 3]))
            : "r"(smem_raw_addr + (unsigned int)(34816 + key * 64 + (half * 2 ^ key / 2 % 4) * 16)));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&sv[4])), "=r"(*reinterpret_cast<uint32_t*>(&sv[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sv[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sv[(4) + 3]))
            : "r"(smem_raw_addr + (unsigned int)(34816 + key * 64 + (half * 2 + 1 ^ key / 2 % 4) * 16)));
        // Raw words in registers: the next tile's loads overwrite the raw buffer while this one converts.
        __syncthreads();
        if (tile + 1 < num_tiles) {
            #pragma unroll
            for (int i_2 = 0; i_2 < 4; i_2++) {
                int idx_1 = i_2 * 256 + t;
                int kd_1 = idx_1 / 8;
                int cd_1 = idx_1 % 8;
                int sd_1 = smem_slot[(tile + 1) * 128 + kd_1];
                int sd0_1 = ((sd_1) > (0) ? (sd_1) : (0));
                long long based_1 = (long long)(sd0_1 / 64) * 18432 + (long long)(sd0_1 % 64 * 128 + cd_1 * 16);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(smem_raw_addr + (unsigned int)(kd_1 * 128 + (cd_1 ^ kd_1 % 8) * 16)), "l"(kv_cache + based_1), "r"((unsigned int)(((sd_1 >= 0) ? 16 : 0))));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(smem_raw_addr + (unsigned int)(18432 + kd_1 * 128 + (cd_1 ^ kd_1 % 8) * 16)), "l"(kv_cache + (based_1 + 9216)), "r"((unsigned int)(((sd_1 >= 0) ? 16 : 0))));
            }
            #pragma unroll
            for (int i_3 = 0; i_3 < 2; i_3++) {
                int idv_1 = i_3 * 256 + t;
                int kvs_1 = idv_1 / 4;
                int cvs_1 = idv_1 % 4;
                int svs_1 = smem_slot[(tile + 1) * 128 + kvs_1];
                int svs0_1 = ((svs_1) > (0) ? (svs_1) : (0));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(smem_raw_addr + (unsigned int)(34816 + kvs_1 * 64 + (cvs_1 ^ kvs_1 / 2 % 4) * 16)), "l"(kv_cache + ((long long)(svs0_1 / 64) * 18432 + (long long)(17408 + svs0_1 % 64 / 4 * 64 + cvs_1 * 16))), "r"((unsigned int)(((svs_1 >= 0) ? 16 : 0))));
            }
            if (t < 128) {
                int sks_1 = smem_slot[(tile + 1) * 128 + t];
                int sks0_1 = ((sks_1) > (0) ? (sks_1) : (0));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(smem_raw_addr + (unsigned int)(16384 + t * 16)), "l"(kv_cache + ((long long)(sks0_1 / 64) * 18432 + (long long)(8192 + sks0_1 % 64 * 16))), "r"((unsigned int)(((sks_1 >= 0) ? 16 : 0))));
            }
        }
        asm volatile("cp.async.commit_group;");
        // K: the stock conversion's bytes, RN_E4M3(e * sf / 6), per block of 16 values (2 words).
        #pragma unroll
        for (int b = 0; b < 8; b += 2) {
            const uint4 ke0 = nvfp4_lookup(smem_dq, sw[b / 4] >> (b % 4 * 8) & 255);
            const uint4 ke1 = nvfp4_lookup(smem_dq, sw[b / 4] >> (b % 4 * 8 + 8) & 255);
            const uint32_t klo0 = ke0.x, khi0 = ke0.y, ksg0 = ke0.z, klo1 = ke1.x, khi1 = ke1.y, ksg1 = ke1.z;
            nvfp4_select(rk[2 * b], klo0, khi0, ksg0, kw[4 * b], kw[4 * b + 1]);
            nvfp4_select(rk[2 * b + 1], klo0, khi0, ksg0, kw[4 * b + 2], kw[4 * b + 3]);
            nvfp4_select(rk[2 * b + 2], klo1, khi1, ksg1, kw[4 * b + 4], kw[4 * b + 5]);
            nvfp4_select(rk[2 * b + 3], klo1, khi1, ksg1, kw[4 * b + 6], kw[4 * b + 7]);
        }
        asm volatile(
            "tcgen05.st.sync.aligned.32x32b.x32.b32"
            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};"
            :: "r"(taddr_k), "r"(kw[0]), "r"(kw[1]), "r"(kw[2]), "r"(kw[3]), "r"(kw[4]), "r"(kw[5]), "r"(kw[6]), "r"(kw[7]), "r"(kw[8]), "r"(kw[9]), "r"(kw[10]), "r"(kw[11]), "r"(kw[12]), "r"(kw[13]), "r"(kw[14]), "r"(kw[15]), "r"(kw[16]), "r"(kw[17]), "r"(kw[18]), "r"(kw[19]), "r"(kw[20]), "r"(kw[21]), "r"(kw[22]), "r"(kw[23]), "r"(kw[24]), "r"(kw[25]), "r"(kw[26]), "r"(kw[27]), "r"(kw[28]), "r"(kw[29]), "r"(kw[30]), "r"(kw[31]));
        int _max_26 = ((my_slot) > (0) ? (my_slot) : (0));
        unsigned int vsel = (unsigned int)(_max_26 % 4);
        unsigned int vsel2 = vsel | vsel + 4 << 4;
        // V: the same conversion; scales of blocks 2 g and 2 g + 1 for this key.
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            uint32_t sb;
            asm("prmt.b32 %0, %1, %2, %3;" : "=r"(sb) : "r"(sv[2 * g]), "r"(sv[2 * g + 1]), "r"(vsel2));
            const uint4 ve0 = nvfp4_lookup(smem_dq, sb & 255);
            const uint4 ve1 = nvfp4_lookup(smem_dq, sb >> 8 & 255);
            const uint32_t vlo0 = ve0.x, vhi0 = ve0.y, vsg0 = ve0.z, vlo1 = ve1.x, vhi1 = ve1.y, vsg1 = ve1.z;
            uint32_t vw[8];
            nvfp4_select(rv[4 * g], vlo0, vhi0, vsg0, vw[0], vw[1]);
            nvfp4_select(rv[4 * g + 1], vlo0, vhi0, vsg0, vw[2], vw[3]);
            nvfp4_select(rv[4 * g + 2], vlo1, vhi1, vsg1, vw[4], vw[5]);
            nvfp4_select(rv[4 * g + 3], vlo1, vhi1, vsg1, vw[6], vw[7]);
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v_addr + (unsigned int)(half * 16384 + key * 128 + (2 * g ^ key % 8) * 16)), "r"(vw[0]), "r"(vw[1]), "r"(vw[2]), "r"(vw[3]) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_v_addr + (unsigned int)(half * 16384 + key * 128 + (2 * g + 1 ^ key % 8) * 16)), "r"(vw[4]), "r"(vw[5]), "r"(vw[6]), "r"(vw[7]) : "memory");
        }
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("tcgen05.fence::before_thread_sync;");
        __syncthreads();
        if (w == 0) {
            asm volatile("tcgen05.fence::after_thread_sync;");
            uint32_t _elected_31 = elect_sync();
            int _smem_desc_lo_32 = ((smem_q_addr) >> 4) & 0x3FFF;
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
            "mov.b32 id, 134742032;\n\t"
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
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 250;\n\t"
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
            "add.u32 ta, ta, 8;\n\t"
            "add.u32 blo, blo, 2;\n\t"
            "mov.b64 db, {blo, dhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
            "}\n"
            :: "r"(tmem_s), "r"(_smem_desc_lo_32), "r"(tmem_k), "r"(0), "r"(_elected_31) : "memory");
            tcgen05_commit_leader(bar_s_addr, _elected_31);
        }
        int _parity_bar_s = (int)((unsigned int)tile % 2);
        mbarrier_wait(bar_s_addr, _parity_bar_s);
        asm volatile("tcgen05.fence::after_thread_sync;");
        tmem_ld_x16(&sc[0], taddr_s);
        asm volatile("tcgen05.wait::ld.sync.aligned;");
        bool valid = my_slot >= 0;
        #pragma unroll
        for (int h_1 = 0; h_1 < 16; h_1++) {
            sc[h_1] = ((valid) ? sc[h_1] * qk_scale_log2 : -CUDART_INF_F);
        }
        // Softmax against the exact running max: every tile reduces its max, so p <= 1; the
        // sums and the output are rescaled only when some head's max grew.
        {
            // Each head's max over the warp's 32 keys, in every lane; lane 0 stores the warp's 16.
            float rmax[16];
            #pragma unroll
            for (int h_2 = 0; h_2 < 16; h_2++) {
                asm volatile("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(rmax[h_2]) : "f"(sc[h_2]));
            }
            if (l == 0) {
                #pragma unroll
                for (int h_3 = 0; h_3 < 4; h_3++) {
                    *reinterpret_cast<float4*>(&smem_red[w * 16 + h_3 * 4]) =
                        make_float4(rmax[4 * h_3], rmax[4 * h_3 + 1], rmax[4 * h_3 + 2], rmax[4 * h_3 + 3]);
                }
            }
            if (half == 0) {
                asm volatile("barrier.sync 1, 128;" ::: "memory");
            } else {
                asm volatile("barrier.sync 2, 128;" ::: "memory");
            }
            int rb = half * 64 + l % 16;
            float tmax = fmaxf(fmaxf(smem_red[rb], smem_red[rb + 16]), fmaxf(smem_red[rb + 32], smem_red[rb + 48]));
            float m_new = fmaxf(m_run, tmax);
            // Nothing to update unless some head's max grew (the 4 warps of a half agree).
            if (__any_sync(0xFFFFFFFF, m_new != m_run)) {
            float m_use = ((m_new == -CUDART_INF_F) ? 0.0f : m_new);
            float alpha = ((m_run == -CUDART_INF_F) ? 1.0f : approx_exp2(m_run - m_use));
            m_run = m_new;
            if (l < 16) {
                smem_stat[w * 32 + l] = m_use;
                smem_stat[w * 32 + 16 + l] = alpha;
            }
            __syncwarp();
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&mref[0])), "=r"(*reinterpret_cast<uint32_t*>(&mref[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&mref[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&mref[(0) + 3]))
                : "r"(smem_stat_addr + (unsigned int)(w * 128)));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&al[0])), "=r"(*reinterpret_cast<uint32_t*>(&al[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&al[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&al[(0) + 3]))
                : "r"(smem_stat_addr + (unsigned int)(w * 128 + 64)));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&mref[4])), "=r"(*reinterpret_cast<uint32_t*>(&mref[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&mref[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&mref[(4) + 3]))
                : "r"(smem_stat_addr + (unsigned int)(w * 128 + 16)));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&al[4])), "=r"(*reinterpret_cast<uint32_t*>(&al[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&al[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&al[(4) + 3]))
                : "r"(smem_stat_addr + (unsigned int)(w * 128 + 64 + 16)));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&mref[8])), "=r"(*reinterpret_cast<uint32_t*>(&mref[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&mref[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&mref[(8) + 3]))
                : "r"(smem_stat_addr + (unsigned int)(w * 128 + 32)));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&al[8])), "=r"(*reinterpret_cast<uint32_t*>(&al[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&al[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&al[(8) + 3]))
                : "r"(smem_stat_addr + (unsigned int)(w * 128 + 64 + 32)));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&mref[12])), "=r"(*reinterpret_cast<uint32_t*>(&mref[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&mref[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&mref[(12) + 3]))
                : "r"(smem_stat_addr + (unsigned int)(w * 128 + 48)));
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                : "=r"(*reinterpret_cast<uint32_t*>(&al[12])), "=r"(*reinterpret_cast<uint32_t*>(&al[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&al[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&al[(12) + 3]))
                : "r"(smem_stat_addr + (unsigned int)(w * 128 + 64 + 48)));
            #pragma unroll
            for (int h_5 = 0; h_5 < 16; h_5++) {
                lpart[h_5] = lpart[h_5] * al[h_5];
            }
            if (tile > 0) {
                tmem_ld_x16(&ob[0], (unsigned int)tmem_o0 + lane_off + (unsigned int)(half * 16));
                tmem_ld_x16(&ob[16], (unsigned int)tmem_o1 + lane_off + (unsigned int)(half * 16));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                #pragma unroll
                for (int h_6 = 0; h_6 < 16; h_6++) {
                    ob[h_6] = ob[h_6] * al[h_6];
                    ob[h_6 + 16] = ob[h_6 + 16] * al[h_6];
                }
                tmem_st_x16_f32((unsigned int)tmem_o0 + lane_off + (unsigned int)(half * 16), ob);
                tmem_st_x16_f32((unsigned int)tmem_o1 + lane_off + (unsigned int)(half * 16), (ob + 16));
                asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
            }
            }
        }
        #pragma unroll
        for (int h_7 = 0; h_7 < 16; h_7++) {
            float pv = approx_exp2(sc[h_7] - mref[h_7]);
            lpart[h_7] = lpart[h_7] + pv;
            sc[h_7] = pv * 448.0f;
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
                : "=r"(_packed) : "f"(sc[0]), "f"(sc[1]),
                                   "f"(sc[2]), "f"(sc[3]));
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
                : "=r"(_packed) : "f"(sc[4]), "f"(sc[5]),
                                   "f"(sc[6]), "f"(sc[7]));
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
                : "=r"(_packed) : "f"(sc[8]), "f"(sc[9]),
                                   "f"(sc[10]), "f"(sc[11]));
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
                : "=r"(_packed) : "f"(sc[12]), "f"(sc[13]),
                                   "f"(sc[14]), "f"(sc[15]));
            pw[3] = _packed;
        }
        unsigned int p_sw = (unsigned int)half ^ (unsigned int)(key >> 2 & 1);
        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_p_addr + (unsigned int)(key * 32) + (p_sw << 4)), "r"(pw[0]), "r"(pw[1]), "r"(pw[2]), "r"(pw[3]) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("tcgen05.fence::before_thread_sync;");
        __syncthreads();
        if (w == 0) {
            asm volatile("tcgen05.fence::after_thread_sync;");
            uint32_t _elected_34 = elect_sync();
            int _smem_desc_lo_35 = (((smem_v_addr) >> 4) & 0x3FFF) | 0x4000000;
            int _smem_desc_lo_36 = (((smem_p_addr) >> 4) & 0x3FFF) | 0x1000000;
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
            "mov.b32 bdhi, 0xC0004010;\n\t"
            "mov.b32 id, 134840336;\n\t"
            "mov.b32 alo, %0;\n\t"
            "mov.b32 blo, %1;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p0;\n\t"
            "add.u32 alo, alo, 256;\n\t"
            "add.u32 blo, blo, 64;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
            "add.u32 alo, alo, 256;\n\t"
            "add.u32 blo, blo, 64;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
            "add.u32 alo, alo, 256;\n\t"
            "add.u32 blo, blo, 64;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
            "}\n"
            :: "r"(_smem_desc_lo_35), "r"(_smem_desc_lo_36), "r"(tmem_o0), "r"(((tile == 0) ? 0 : 1)), "r"(_elected_34) : "memory");
            int _smem_desc_lo_37 = (((smem_v_addr + 16384) >> 4) & 0x3FFF) | 0x4000000;
            int _smem_desc_lo_38 = (((smem_p_addr) >> 4) & 0x3FFF) | 0x1000000;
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
            "mov.b32 bdhi, 0xC0004010;\n\t"
            "mov.b32 id, 134840336;\n\t"
            "mov.b32 alo, %0;\n\t"
            "mov.b32 blo, %1;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p0;\n\t"
            "add.u32 alo, alo, 256;\n\t"
            "add.u32 blo, blo, 64;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
            "add.u32 alo, alo, 256;\n\t"
            "add.u32 blo, blo, 64;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
            "add.u32 alo, alo, 256;\n\t"
            "add.u32 blo, blo, 64;\n\t"
            "mov.b64 da, {alo, adhi};\n\t"
            "mov.b64 db, {blo, bdhi};\n\t"
            "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p1;\n\t"
            "}\n"
            :: "r"(_smem_desc_lo_37), "r"(_smem_desc_lo_38), "r"(tmem_o1), "r"(((tile == 0) ? 0 : 1)), "r"(_elected_34) : "memory");
            tcgen05_commit_leader(bar_o_addr, _elected_34);
        }
        int _parity_bar_o = (int)((unsigned int)tile % 2);
        mbarrier_wait(bar_o_addr, _parity_bar_o);
        asm volatile("tcgen05.fence::after_thread_sync;");
    }
    #pragma unroll
    for (int h_8 = 0; h_8 < 8; h_8++) {
        bool up_4 = (lane & 8) != 0;
        float send_4 = ((up_4) ? lpart[h_8] : lpart[h_8 + 8]);
        float keep_4 = ((up_4) ? lpart[h_8 + 8] : lpart[h_8]);
        float other_4 = __shfl_xor_sync(0xFFFFFFFF, send_4, 8);
        tmp[h_8] = ((0) ? fmaxf(keep_4, other_4) : keep_4 + other_4);
    }
    #pragma unroll
    for (int h_9 = 0; h_9 < 4; h_9++) {
        bool up_5 = (lane & 4) != 0;
        float send_5 = ((up_5) ? tmp[h_9] : tmp[h_9 + 4]);
        float keep_5 = ((up_5) ? tmp[h_9 + 4] : tmp[h_9]);
        float other_5 = __shfl_xor_sync(0xFFFFFFFF, send_5, 4);
        tmp[h_9] = ((0) ? fmaxf(keep_5, other_5) : keep_5 + other_5);
    }
    #pragma unroll
    for (int h_10 = 0; h_10 < 2; h_10++) {
        bool up_6 = (lane & 2) != 0;
        float send_6 = ((up_6) ? tmp[h_10] : tmp[h_10 + 2]);
        float keep_6 = ((up_6) ? tmp[h_10 + 2] : tmp[h_10]);
        float other_6 = __shfl_xor_sync(0xFFFFFFFF, send_6, 2);
        tmp[h_10] = ((0) ? fmaxf(keep_6, other_6) : keep_6 + other_6);
    }
    bool up_7 = (lane & 1) != 0;
    float send_7 = ((up_7) ? tmp[0] : tmp[1]);
    float keep_7 = ((up_7) ? tmp[1] : tmp[0]);
    float other_7 = __shfl_xor_sync(0xFFFFFFFF, send_7, 1);
    tmp[0] = ((0) ? fmaxf(keep_7, other_7) : keep_7 + other_7);
    float other2_1 = __shfl_xor_sync(0xFFFFFFFF, tmp[0], 16);
    tmp[0] = ((0) ? fmaxf(tmp[0], other2_1) : tmp[0] + other2_1);
    smem_red[w * 16 + l % 16] = tmp[0];
    __syncthreads();
    int rbe = half * 64 + l % 16;
    float lsum = smem_red[rbe] + smem_red[rbe + 16] + (smem_red[rbe + 32] + smem_red[rbe + 48]);
    if (quarter == 0 && l < 16) {
        smem_lsum[half * 16 + l] = lsum;
        if (lse != nullptr && num_splits == 1) lse[(long long)row * 32 + half * 16 + l] = (lsum > 0.0f) ? m_run + __log2f(lsum) : -CUDART_INF_F;
        if (num_splits > 1) {
            part_ml[(long long)unit * 64 + (long long)(half * 16 + l)] = m_run;
            part_ml[(long long)unit * 64 + (long long)(32 + half * 16 + l)] = lsum;
        }
    }
    __syncthreads();
    unsigned int o_addr = ((half == 0) ? (unsigned int)tmem_o0 + lane_off : (unsigned int)tmem_o1 + lane_off);
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32"
        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
        : "=f"(ob[0]), "=f"(ob[1]), "=f"(ob[2]), "=f"(ob[3]), "=f"(ob[4]), "=f"(ob[5]), "=f"(ob[6]), "=f"(ob[7]), "=f"(ob[8]), "=f"(ob[9]), "=f"(ob[10]), "=f"(ob[11]), "=f"(ob[12]), "=f"(ob[13]), "=f"(ob[14]), "=f"(ob[15]), "=f"(ob[16]), "=f"(ob[17]), "=f"(ob[18]), "=f"(ob[19]), "=f"(ob[20]), "=f"(ob[21]), "=f"(ob[22]), "=f"(ob[23]), "=f"(ob[24]), "=f"(ob[25]), "=f"(ob[26]), "=f"(ob[27]), "=f"(ob[28]), "=f"(ob[29]), "=f"(ob[30]), "=f"(ob[31])
        : "r"(o_addr));
    asm volatile("tcgen05.wait::ld.sync.aligned;");
    int d = half * 128 + key;
    if (num_splits == 1) {
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&mu[0])), "=r"(*reinterpret_cast<uint32_t*>(&mu[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&mu[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&mu[(0) + 3]))
            : "r"(smem_lsum_addr + 0));
        out[(long long)row * 8192 + 0 + (long long)d] = (__nv_bfloat16)(ob[0] * safe_div(out_scale, mu[0]));
        out[(long long)row * 8192 + 256 + (long long)d] = (__nv_bfloat16)(ob[1] * safe_div(out_scale, mu[1]));
        out[(long long)row * 8192 + 512 + (long long)d] = (__nv_bfloat16)(ob[2] * safe_div(out_scale, mu[2]));
        out[(long long)row * 8192 + 768 + (long long)d] = (__nv_bfloat16)(ob[3] * safe_div(out_scale, mu[3]));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&mu[4])), "=r"(*reinterpret_cast<uint32_t*>(&mu[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&mu[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&mu[(4) + 3]))
            : "r"(smem_lsum_addr + 16));
        out[(long long)row * 8192 + 1024 + (long long)d] = (__nv_bfloat16)(ob[4] * safe_div(out_scale, mu[4]));
        out[(long long)row * 8192 + 1280 + (long long)d] = (__nv_bfloat16)(ob[5] * safe_div(out_scale, mu[5]));
        out[(long long)row * 8192 + 1536 + (long long)d] = (__nv_bfloat16)(ob[6] * safe_div(out_scale, mu[6]));
        out[(long long)row * 8192 + 1792 + (long long)d] = (__nv_bfloat16)(ob[7] * safe_div(out_scale, mu[7]));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&mu[8])), "=r"(*reinterpret_cast<uint32_t*>(&mu[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&mu[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&mu[(8) + 3]))
            : "r"(smem_lsum_addr + 32));
        out[(long long)row * 8192 + 2048 + (long long)d] = (__nv_bfloat16)(ob[8] * safe_div(out_scale, mu[8]));
        out[(long long)row * 8192 + 2304 + (long long)d] = (__nv_bfloat16)(ob[9] * safe_div(out_scale, mu[9]));
        out[(long long)row * 8192 + 2560 + (long long)d] = (__nv_bfloat16)(ob[10] * safe_div(out_scale, mu[10]));
        out[(long long)row * 8192 + 2816 + (long long)d] = (__nv_bfloat16)(ob[11] * safe_div(out_scale, mu[11]));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&mu[12])), "=r"(*reinterpret_cast<uint32_t*>(&mu[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&mu[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&mu[(12) + 3]))
            : "r"(smem_lsum_addr + 48));
        out[(long long)row * 8192 + 3072 + (long long)d] = (__nv_bfloat16)(ob[12] * safe_div(out_scale, mu[12]));
        out[(long long)row * 8192 + 3328 + (long long)d] = (__nv_bfloat16)(ob[13] * safe_div(out_scale, mu[13]));
        out[(long long)row * 8192 + 3584 + (long long)d] = (__nv_bfloat16)(ob[14] * safe_div(out_scale, mu[14]));
        out[(long long)row * 8192 + 3840 + (long long)d] = (__nv_bfloat16)(ob[15] * safe_div(out_scale, mu[15]));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&mu[0])), "=r"(*reinterpret_cast<uint32_t*>(&mu[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&mu[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&mu[(0) + 3]))
            : "r"(smem_lsum_addr + 64));
        out[(long long)row * 8192 + 4096 + (long long)d] = (__nv_bfloat16)(ob[16] * safe_div(out_scale, mu[0]));
        out[(long long)row * 8192 + 4352 + (long long)d] = (__nv_bfloat16)(ob[17] * safe_div(out_scale, mu[1]));
        out[(long long)row * 8192 + 4608 + (long long)d] = (__nv_bfloat16)(ob[18] * safe_div(out_scale, mu[2]));
        out[(long long)row * 8192 + 4864 + (long long)d] = (__nv_bfloat16)(ob[19] * safe_div(out_scale, mu[3]));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&mu[4])), "=r"(*reinterpret_cast<uint32_t*>(&mu[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&mu[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&mu[(4) + 3]))
            : "r"(smem_lsum_addr + 80));
        out[(long long)row * 8192 + 5120 + (long long)d] = (__nv_bfloat16)(ob[20] * safe_div(out_scale, mu[4]));
        out[(long long)row * 8192 + 5376 + (long long)d] = (__nv_bfloat16)(ob[21] * safe_div(out_scale, mu[5]));
        out[(long long)row * 8192 + 5632 + (long long)d] = (__nv_bfloat16)(ob[22] * safe_div(out_scale, mu[6]));
        out[(long long)row * 8192 + 5888 + (long long)d] = (__nv_bfloat16)(ob[23] * safe_div(out_scale, mu[7]));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&mu[8])), "=r"(*reinterpret_cast<uint32_t*>(&mu[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&mu[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&mu[(8) + 3]))
            : "r"(smem_lsum_addr + 96));
        out[(long long)row * 8192 + 6144 + (long long)d] = (__nv_bfloat16)(ob[24] * safe_div(out_scale, mu[8]));
        out[(long long)row * 8192 + 6400 + (long long)d] = (__nv_bfloat16)(ob[25] * safe_div(out_scale, mu[9]));
        out[(long long)row * 8192 + 6656 + (long long)d] = (__nv_bfloat16)(ob[26] * safe_div(out_scale, mu[10]));
        out[(long long)row * 8192 + 6912 + (long long)d] = (__nv_bfloat16)(ob[27] * safe_div(out_scale, mu[11]));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&mu[12])), "=r"(*reinterpret_cast<uint32_t*>(&mu[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&mu[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&mu[(12) + 3]))
            : "r"(smem_lsum_addr + 112));
        out[(long long)row * 8192 + 7168 + (long long)d] = (__nv_bfloat16)(ob[28] * safe_div(out_scale, mu[12]));
        out[(long long)row * 8192 + 7424 + (long long)d] = (__nv_bfloat16)(ob[29] * safe_div(out_scale, mu[13]));
        out[(long long)row * 8192 + 7680 + (long long)d] = (__nv_bfloat16)(ob[30] * safe_div(out_scale, mu[14]));
        out[(long long)row * 8192 + 7936 + (long long)d] = (__nv_bfloat16)(ob[31] * safe_div(out_scale, mu[15]));
    } else {
        long long p_base = (long long)unit * 8192 + (long long)d;
        #pragma unroll
        for (int h_11 = 0; h_11 < 32; h_11++) {
            part_o[p_base + (long long)(h_11 * 256)] = (__nv_bfloat16)ob[h_11];
        }
    }

    // Cleanup
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();

    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(256));
    }
}

} // extern "C"

