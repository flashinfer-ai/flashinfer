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
#define TMEM_NCOLS 256
#define TMEM_S_OFFSET 0
#define TMEM_O_OFFSET 64
#define SMEM_Q_S_OFF 1024
#define SMEM_Q_S_STAGE_BYTES 8192
#define SMEM_Q_S_STRIDE 8192
#define SMEM_K_S_OFF 9216
#define SMEM_K_S_STAGE_BYTES 32768
#define SMEM_K_S_STRIDE 32768
#define SMEM_V_S_OFF 74752
#define SMEM_V_S_STAGE_BYTES 32768
#define SMEM_V_S_STRIDE 32768
#define SMEM_P_S_OFF 140288
#define SMEM_P_S_STAGE_BYTES 4096
#define SMEM_P_S_STRIDE 4096
#define SMEM_SLOT_TAB_OFF 150528
#define SMEM_SLOT_TAB_STAGE_BYTES 8192
#define SMEM_SLOT_TAB_STRIDE 8192
#define SMEM_RED_OFF 158720
#define SMEM_RED_STAGE_BYTES 1024
#define SMEM_RED_STRIDE 1024
#define SMEM_BC_OFF 159744
#define SMEM_BC_STAGE_BYTES 1536
#define SMEM_BC_STRIDE 1536
#define SMEM_FLAGS_OFF 161280
#define SMEM_FLAGS_STAGE_BYTES 32
#define SMEM_FLAGS_STRIDE 32
#define SMEM_RML_OFF 161440
#define SMEM_RML_STAGE_BYTES 256
#define SMEM_RML_STRIDE 256
#define SMEM_WTS_OFF 161312
#define SMEM_WTS_STAGE_BYTES 128
#define SMEM_WTS_STRIDE 128
#define SMEM_TOTAL 161792
#define THREADS 448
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


// Stock NVFP4 -> E4M3 dequantization: RN_satfinite_E4M3((e * sf) * fl(1/6)), bit-exact to the stock
// conversion (compact_nvfp4_kv_cache). Per block scale sf, the E4M3 bytes of the 8 E2M1 magnitudes
// (lo: 0, 0.5, 1, 1.5; hi: 2, 3, 4, 6, each times sf / 6) and the sign mask (0 for a NaN scale);
// prmt then selects each code's byte and the code's sign bit is XORed in. The products 1.5, 3 and 6
// times sf * fl(1/6) are sf / 4, sf / 2 and sf exactly; the others are power-of-2 multiples of
// y1 = sf * fl(1/6) (after Daniel Afrimi's Triton kernel, vLLM PR 71618, Apache-2.0).
struct Nvfp4Tab {
    unsigned int lo, hi, sign;
};

__device__ __forceinline__ Nvfp4Tab nvfp4_tab(float sf) {
    Nvfp4Tab t;
    asm("{\n\t"
        ".reg .b16 a, b, c, d;\n\t"
        ".reg .f32 y1, z, h1, h3, t2, t4, y3;\n\t"
        ".reg .pred isn;\n\t"
        "mul.rn.f32 y1, %3, 0f3E2AAAAB;\n\t"
        "mul.rn.f32 z, y1, 0f00000000;\n\t"
        "mul.rn.f32 h1, y1, 0f3F000000;\n\t"
        "mul.rn.f32 t2, y1, 0f40000000;\n\t"
        "mul.rn.f32 t4, y1, 0f40800000;\n\t"
        "mul.rn.f32 h3, %3, 0f3E800000;\n\t"
        "mul.rn.f32 y3, %3, 0f3F000000;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 a, h1, z;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 b, h3, y1;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 c, y3, t2;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 d, %3, t4;\n\t"
        "mov.b32 %0, {a, b};\n\t"
        "mov.b32 %1, {c, d};\n\t"
        "testp.notanumber.f32 isn, %3;\n\t"
        "selp.b32 %2, 0, 0x80808080, isn;\n\t"
        "}"
        : "=r"(t.lo), "=r"(t.hi), "=r"(t.sign) : "f"(sf));
    return t;
}

// The tables of a 16-bit pair of E4M3 block scales (low byte: the first block).
__device__ __forceinline__ void nvfp4_tabs(unsigned int s16, Nvfp4Tab& t0, Nvfp4Tab& t1) {
    float sf0, sf1;
    asm("{\n\t"
        ".reg .b16 s, l, h;\n\t"
        ".reg .b32 x;\n\t"
        "cvt.u16.u32 s, %2;\n\t"
        "cvt.rn.f16x2.e4m3x2 x, s;\n\t"
        "mov.b32 {l, h}, x;\n\t"
        "cvt.f32.f16 %0, l;\n\t"
        "cvt.f32.f16 %1, h;\n\t"
        "}"
        : "=f"(sf0), "=f"(sf1) : "r"(s16));
    t0 = nvfp4_tab(sf0);
    t1 = nvfp4_tab(sf1);
}

// E4M3 bytes of the codes in nibbles 0-3 (lo) or 4-7 (hi) of a packed E2M1 word, in nibble order.
__device__ __forceinline__ unsigned int nvfp4_lo(unsigned int q, const Nvfp4Tab& t) {
    unsigned int r;
    asm("{\n\t"
        ".reg .b32 m, a, g;\n\t"
        "and.b32 m, %1, 0x77777777;\n\t"
        "prmt.b32 %0, %2, %3, m;\n\t"
        "shl.b32 a, %1, 4;\n\t"
        "prmt.b32 g, a, %1, 0xD9C8;\n\t"
        "and.b32 g, g, %4;\n\t"
        "xor.b32 %0, %0, g;\n\t"
        "}"
        : "=r"(r) : "r"(q), "r"(t.lo), "r"(t.hi), "r"(t.sign));
    return r;
}

__device__ __forceinline__ unsigned int nvfp4_hi(unsigned int q, const Nvfp4Tab& t) {
    unsigned int r;
    asm("{\n\t"
        ".reg .b32 m, a, g;\n\t"
        "and.b32 m, %1, 0x77777777;\n\t"
        "shr.u32 m, m, 16;\n\t"
        "prmt.b32 %0, %2, %3, m;\n\t"
        "shl.b32 a, %1, 4;\n\t"
        "prmt.b32 g, a, %1, 0xFBEA;\n\t"
        "and.b32 g, g, %4;\n\t"
        "xor.b32 %0, %0, g;\n\t"
        "}"
        : "=r"(r) : "r"(q), "r"(t.lo), "r"(t.hi), "r"(t.sign));
    return r;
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


__device__ __forceinline__ unsigned int __as_u32(float v) {
    unsigned int u;
    asm("mov.b32 %0, %1;" : "=r"(u) : "f"(v));
    return u;
}
__device__ __forceinline__ unsigned int __as_u32(__nv_bfloat162 v) {
    return *reinterpret_cast<const unsigned int*>(&v);
}
__device__ __forceinline__ unsigned int __as_u32(unsigned int v) { return v; }
__device__ __forceinline__ unsigned int __as_u32(int v) {
    unsigned int u;
    asm("mov.b32 %0, %1;" : "=r"(u) : "r"(v));
    return u;
}

extern "C" {

__global__ __launch_bounds__(448, LAUNCH_MIN_BLOCKS) void
kernel_kf_mtp0_cake_sdsa1(uint8_t* __restrict__ query, uint8_t* __restrict__ kv_cache, int* __restrict__ positions, int* __restrict__ block_table, __nv_bfloat16* __restrict__ out, int table_width, int rows, float scale_log2, float out_scale)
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
    #define k_empty_addr (mbar_base + 16)
    #define v_full_addr (mbar_base + 32)
    #define v_empty_addr (mbar_base + 48)
    #define s_full_addr (mbar_base + 64)
    #define s_empty_addr (mbar_base + 80)
    #define p_full_addr (mbar_base + 96)
    #define o_done_addr (mbar_base + 112)
    #define q_full_addr (mbar_base + 128)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Kernel setup ops
    uint8_t* q_s = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int q_s_addr = smem + 1024;
    uint8_t* k_s = reinterpret_cast<uint8_t*>(smem_raw + 9216);
    const int k_s_addr = smem + 9216;
    uint8_t* v_s = reinterpret_cast<uint8_t*>(smem_raw + 74752);
    const int v_s_addr = smem + 74752;
    uint8_t* p_s = reinterpret_cast<uint8_t*>(smem_raw + 140288);
    const int p_s_addr = smem + 140288;
    unsigned int* slot_tab = reinterpret_cast<unsigned int*>(smem_raw + 150528);
    const int slot_tab_addr = smem + 150528;
    float* red = reinterpret_cast<float*>(smem_raw + 158720);
    const int red_addr = smem + 158720;
    float* bc = reinterpret_cast<float*>(smem_raw + 159744);
    const int bc_addr = smem + 159744;
    unsigned int* flags = reinterpret_cast<unsigned int*>(smem_raw + 161280);
    const int flags_addr = smem + 161280;
    float* rml = reinterpret_cast<float*>(smem_raw + 161440);
    const int rml_addr = smem + 161440;
    float* wts = reinterpret_cast<float*>(smem_raw + 161312);
    const int wts_addr = smem + 161312;

    // Mbarrier init (9 pipeline groups, 0 ordered-sequence groups, 17 barriers)
    // Mbarriers at smem_raw[0..136)

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // k_full: 2 barriers, init_count=4
            mbarrier_init(smem + 0, 4);
            mbarrier_init(smem + 8, 4);
            // k_empty: 2 barriers, init_count=1
            mbarrier_init(smem + 16, 1);
            mbarrier_init(smem + 24, 1);
            // v_full: 2 barriers, init_count=4
            mbarrier_init(smem + 32, 4);
            mbarrier_init(smem + 40, 4);
            // v_empty: 2 barriers, init_count=1
            mbarrier_init(smem + 48, 1);
            mbarrier_init(smem + 56, 1);
            // s_full: 2 barriers, init_count=1
            mbarrier_init(smem + 64, 1);
            mbarrier_init(smem + 72, 1);
            // s_empty: 2 barriers, init_count=4
            mbarrier_init(smem + 80, 4);
            mbarrier_init(smem + 88, 4);
            // p_full: 2 barriers, init_count=4
            mbarrier_init(smem + 96, 4);
            mbarrier_init(smem + 104, 4);
            // o_done: 2 barriers, init_count=1
            mbarrier_init(smem + 112, 1);
            mbarrier_init(smem + 120, 1);
            // q_full: 1 barriers, init_count=4
            mbarrier_init(smem + 128, 4);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();

    // TMEM alloc (256 columns: S, O0, -, O1)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 136);
    if (warp == 0) {
        int _tmem_hold = smem + 136;
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(256) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const int taddr = tmem_addr_storage[0];

    // Kernel post-init ops
    const int tmem_s = taddr;
    const int tmem_o = taddr + 64;

    // ---- Role: softmax ----
    if (warp <= 3) {
        { // softmax_main
            int row = blockIdx.x;
            int rank = blockIdx.x - row;
            int w = warp;
            int lane_1 = lane;
            unsigned int tlane = (unsigned int)(w * 32) << 16;
            long long key0 = (long long)row * 2048 + (long long)(rank * 2048 + w * 32 + lane_1);
            float sv[32];
            float tr[32];
            float l_run[32] = {0};
            float mu4[4];
            float al4[4];
            float ov[32];
            unsigned int pw[8];
            float m_l = -CUDART_INF_F;
            float al_prev = 1.0f;
            int qh = tid >> 2;
            int qp = tid & 3;
            float qwf[16];
            float* qptr = reinterpret_cast<float*>(query + ((long long)(row * 32 + qh) * 256 + (long long)(qp * 64)));
            #pragma unroll
            for (int g = 0; g < 4; g++) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(qptr + (g * 4) + 0);
                    qwf[g * 4 + 0] = _v4.x;
                    qwf[g * 4 + 1] = _v4.y;
                    qwf[g * 4 + 2] = _v4.z;
                    qwf[g * 4 + 3] = _v4.w;
                }
            }
            unsigned int q_row = q_s_addr + (unsigned int)((qp >> 1) * 4096 + qh * 128);
            #pragma unroll
            for (int g_1 = 0; g_1 < 4; g_1++) {
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(q_row + (unsigned int)(((qp & 1) * 4 + g_1 ^ qh & 7) * 16)), "r"(__as_u32(qwf[4 * g_1])), "r"(__as_u32(qwf[4 * g_1 + 1])), "r"(__as_u32(qwf[4 * g_1 + 2])), "r"(__as_u32(qwf[4 * g_1 + 3])) : "memory");
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (elect_sync()) {
                mbarrier_arrive(q_full_addr);
            }
            int kt = w * 32 + lane_1;
            unsigned int p_dst = p_s_addr + (unsigned int)(kt * 32);
            int psw = kt >> 2 & 1;
            unsigned int vmask = 0;
            int pos_r[16];
            #pragma unroll
            for (int tt = 0; tt < 16; tt++) {
                pos_r[tt] = positions[key0 + (long long)(tt * 128)];
            }
            #pragma unroll
            for (int tt_1 = 0; tt_1 < 16; tt_1++) {
                vmask = vmask | ((pos_r[tt_1] >= 0) ? 1 << (unsigned int)tt_1 : 0);
            }
            #pragma unroll 1
            for (int t = 0; t < 16; t++) {
                bool kvalid = (vmask >> (unsigned int)t & 1) != 0;
                bool kpad = (vmask >> (unsigned int)t & 1) == 0;
                int _stage_s_full = (int)((unsigned int)t % 2);
                int _parity_s_full = (int)((unsigned int)t / 2 % 2);
                mbarrier_wait(s_full_addr + (_stage_s_full) * 8, _parity_s_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                unsigned int s_addr = (unsigned int)tmem_s + (unsigned int)(t % 2 * 32) + tlane;
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(sv[0]), "=f"(sv[1]), "=f"(sv[2]), "=f"(sv[3]), "=f"(sv[4]), "=f"(sv[5]), "=f"(sv[6]), "=f"(sv[7]), "=f"(sv[8]), "=f"(sv[9]), "=f"(sv[10]), "=f"(sv[11]), "=f"(sv[12]), "=f"(sv[13]), "=f"(sv[14]), "=f"(sv[15]), "=f"(sv[16]), "=f"(sv[17]), "=f"(sv[18]), "=f"(sv[19]), "=f"(sv[20]), "=f"(sv[21]), "=f"(sv[22]), "=f"(sv[23]), "=f"(sv[24]), "=f"(sv[25]), "=f"(sv[26]), "=f"(sv[27]), "=f"(sv[28]), "=f"(sv[29]), "=f"(sv[30]), "=f"(sv[31])
                    : "r"(s_addr));
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                bool rescale = 0;
                {  // the exact running max, every tile
                    #pragma unroll
                    for (int h = 0; h < 32; h++) {
                        sv[h] = ((kvalid) ? sv[h] * scale_log2 : -CUDART_INF_F);
                        tr[h] = sv[h];
                    }
                    bool hi_0 = (lane_1 & 16) != 0;
                    #pragma unroll
                    for (int k_0 = 0; k_0 < 16; k_0++) {
                        float send_0 = ((hi_0) ? tr[k_0] : tr[k_0 + 16]);
                        float keep_0 = ((hi_0) ? tr[k_0 + 16] : tr[k_0]);
                        float recv_0 = __shfl_xor_sync(0xFFFFFFFF, send_0, 16);
                        tr[k_0] = max_noftz(keep_0, recv_0);
                    }
                    bool hi_1 = (lane_1 & 8) != 0;
                    #pragma unroll
                    for (int k_1 = 0; k_1 < 8; k_1++) {
                        float send_1 = ((hi_1) ? tr[k_1] : tr[k_1 + 8]);
                        float keep_1 = ((hi_1) ? tr[k_1 + 8] : tr[k_1]);
                        float recv_1 = __shfl_xor_sync(0xFFFFFFFF, send_1, 8);
                        tr[k_1] = max_noftz(keep_1, recv_1);
                    }
                    bool hi_2 = (lane_1 & 4) != 0;
                    #pragma unroll
                    for (int k_2 = 0; k_2 < 4; k_2++) {
                        float send_2 = ((hi_2) ? tr[k_2] : tr[k_2 + 4]);
                        float keep_2 = ((hi_2) ? tr[k_2 + 4] : tr[k_2]);
                        float recv_2 = __shfl_xor_sync(0xFFFFFFFF, send_2, 4);
                        tr[k_2] = max_noftz(keep_2, recv_2);
                    }
                    bool hi_3 = (lane_1 & 2) != 0;
                    #pragma unroll
                    for (int k_3 = 0; k_3 < 2; k_3++) {
                        float send_3 = ((hi_3) ? tr[k_3] : tr[k_3 + 2]);
                        float keep_3 = ((hi_3) ? tr[k_3 + 2] : tr[k_3]);
                        float recv_3 = __shfl_xor_sync(0xFFFFFFFF, send_3, 2);
                        tr[k_3] = max_noftz(keep_3, recv_3);
                    }
                    bool hi_4 = (lane_1 & 1) != 0;
                    #pragma unroll
                    for (int k_4 = 0; k_4 < 1; k_4++) {
                        float send_4 = ((hi_4) ? tr[k_4] : tr[k_4 + 1]);
                        float keep_4 = ((hi_4) ? tr[k_4 + 1] : tr[k_4]);
                        float recv_4 = __shfl_xor_sync(0xFFFFFFFF, send_4, 1);
                        tr[k_4] = max_noftz(keep_4, recv_4);
                    }
                    red[t % 2 * 128 + w * 32 + lane_1] = tr[0];
                    asm volatile("barrier.sync 1, 128;" ::: "memory");
                    float tmax;
                    asm("max.f32 %0, %1, %2;" : "=f"(tmax) : "f"(max_noftz(red[t % 2 * 128 + lane_1], red[t % 2 * 128 + 32 + lane_1])), "f"(max_noftz(red[t % 2 * 128 + 64 + lane_1], red[t % 2 * 128 + 96 + lane_1])));
                    bool grow = tmax > m_l;
                    float m_new = ((grow) ? tmax : m_l);
                    float m_use = ((m_new == -CUDART_INF_F) ? 0.0f : m_new);
                    // An empty accumulator (no key yet) takes alpha = 1: exp2 of the gap to 0 can overflow.
                    float m_old_use = ((m_l == -CUDART_INF_F) ? m_use : m_l);
                    float _exp2_2 = approx_exp2(m_old_use - m_use);
                    float alpha = ((grow) ? _exp2_2 : 1.0f);
                    m_l = m_new;
                    float fac = alpha * al_prev;
                    al_prev = alpha;
                    rescale = __any_sync(0xFFFFFFFF, fac != 1.0f);
                    bc[w * 96 + lane_1] = fac;
                    bc[w * 96 + 32 + lane_1] = m_use;
                    bc[w * 96 + 64 + lane_1] = alpha;
                    __syncwarp();
                    #pragma unroll
                    for (int g_3 = 0; g_3 < 8; g_3++) {
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&mu4[0])), "=r"(*reinterpret_cast<uint32_t*>(&mu4[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&mu4[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&mu4[(0) + 3]))
                            : "r"(bc_addr + (unsigned int)(w * 384 + 128 + g_3 * 16)));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&al4[0])), "=r"(*reinterpret_cast<uint32_t*>(&al4[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&al4[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&al4[(0) + 3]))
                            : "r"(bc_addr + (unsigned int)(w * 384 + 256 + g_3 * 16)));
                        #pragma unroll
                        for (int k_5 = 0; k_5 < 4; k_5++) {
                            float pv = approx_exp2(sv[g_3 * 4 + k_5] - mu4[k_5]);
                            l_run[g_3 * 4 + k_5] = __fmaf_rn(l_run[g_3 * 4 + k_5], al4[k_5], pv);
                            sv[g_3 * 4 + k_5] = pv;
                        }
                    }
                }
                asm volatile("tcgen05.fence::before_thread_sync;");
                __syncwarp();
                if (elect_sync()) {
                    mbarrier_arrive(s_empty_addr + ((int)((unsigned int)t % 2)) * 8);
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
                        : "=r"(_packed) : "f"(sv[0] * 448.0f), "f"(sv[1] * 448.0f),
                                           "f"(sv[2] * 448.0f), "f"(sv[3] * 448.0f));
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
                        : "=r"(_packed) : "f"(sv[4] * 448.0f), "f"(sv[5] * 448.0f),
                                           "f"(sv[6] * 448.0f), "f"(sv[7] * 448.0f));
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
                        : "=r"(_packed) : "f"(sv[8] * 448.0f), "f"(sv[9] * 448.0f),
                                           "f"(sv[10] * 448.0f), "f"(sv[11] * 448.0f));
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
                        : "=r"(_packed) : "f"(sv[12] * 448.0f), "f"(sv[13] * 448.0f),
                                           "f"(sv[14] * 448.0f), "f"(sv[15] * 448.0f));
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
                        : "=r"(_packed) : "f"(sv[16] * 448.0f), "f"(sv[17] * 448.0f),
                                           "f"(sv[18] * 448.0f), "f"(sv[19] * 448.0f));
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
                        : "=r"(_packed) : "f"(sv[20] * 448.0f), "f"(sv[21] * 448.0f),
                                           "f"(sv[22] * 448.0f), "f"(sv[23] * 448.0f));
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
                        : "=r"(_packed) : "f"(sv[24] * 448.0f), "f"(sv[25] * 448.0f),
                                           "f"(sv[26] * 448.0f), "f"(sv[27] * 448.0f));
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
                        : "=r"(_packed) : "f"(sv[28] * 448.0f), "f"(sv[29] * 448.0f),
                                           "f"(sv[30] * 448.0f), "f"(sv[31] * 448.0f));
                    pw[7] = _packed;
                }
                int _stage_o_done = (int)((unsigned int)t % 2);
                int _parity_o_done = (int)((unsigned int)t / 2 % 2) ^ 1;
                mbarrier_wait(o_done_addr + (_stage_o_done) * 8, _parity_o_done);
                unsigned int pst = p_dst + (unsigned int)(t % 2 * 4096);
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(pst + (unsigned int)(psw * 16)), "r"(pw[0]), "r"(pw[1]), "r"(pw[2]), "r"(pw[3]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(pst + (unsigned int)((psw ^ 1) * 16)), "r"(pw[4]), "r"(pw[5]), "r"(pw[6]), "r"(pw[7]) : "memory");
                if (rescale && t > 1) {
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    #pragma unroll
                    for (int hh = 0; hh < 2; hh++) {
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(ov[0]), "=f"(ov[1]), "=f"(ov[2]), "=f"(ov[3]), "=f"(ov[4]), "=f"(ov[5]), "=f"(ov[6]), "=f"(ov[7]), "=f"(ov[8]), "=f"(ov[9]), "=f"(ov[10]), "=f"(ov[11]), "=f"(ov[12]), "=f"(ov[13]), "=f"(ov[14]), "=f"(ov[15]), "=f"(ov[16]), "=f"(ov[17]), "=f"(ov[18]), "=f"(ov[19]), "=f"(ov[20]), "=f"(ov[21]), "=f"(ov[22]), "=f"(ov[23]), "=f"(ov[24]), "=f"(ov[25]), "=f"(ov[26]), "=f"(ov[27]), "=f"(ov[28]), "=f"(ov[29]), "=f"(ov[30]), "=f"(ov[31])
                            : "r"((unsigned int)tmem_o + (unsigned int)(t % 2 * 128 + hh * 32) + tlane));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        #pragma unroll
                        for (int g_4 = 0; g_4 < 8; g_4++) {
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&al4[0])), "=r"(*reinterpret_cast<uint32_t*>(&al4[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&al4[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&al4[(0) + 3]))
                                : "r"(bc_addr + (unsigned int)(w * 384 + g_4 * 16)));
                            #pragma unroll
                            for (int k_6 = 0; k_6 < 4; k_6++) {
                                ov[g_4 * 4 + k_6] = ov[g_4 * 4 + k_6] * al4[k_6];
                            }
                        }
                        tmem_st_x32_f32((unsigned int)tmem_o + (unsigned int)(t % 2 * 128 + hh * 32) + tlane, ov);
                    }
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;");
                __syncwarp();
                if (elect_sync()) {
                    mbarrier_arrive(p_full_addr + ((int)((unsigned int)t % 2)) * 8);
                }
            }
            mbarrier_wait(o_done_addr + 8, 1);
            asm volatile("tcgen05.fence::after_thread_sync;");
            bool hi_5 = (lane_1 & 16) != 0;
            #pragma unroll
            for (int k_5_1 = 0; k_5_1 < 16; k_5_1++) {
                float send_5 = ((hi_5) ? l_run[k_5_1] : l_run[k_5_1 + 16]);
                float keep_5 = ((hi_5) ? l_run[k_5_1 + 16] : l_run[k_5_1]);
                float recv_5 = __shfl_xor_sync(0xFFFFFFFF, send_5, 16);
                l_run[k_5_1] = keep_5 + recv_5;
            }
            bool hi_6 = (lane_1 & 8) != 0;
            #pragma unroll
            for (int k_6_1 = 0; k_6_1 < 8; k_6_1++) {
                float send_6 = ((hi_6) ? l_run[k_6_1] : l_run[k_6_1 + 8]);
                float keep_6 = ((hi_6) ? l_run[k_6_1 + 8] : l_run[k_6_1]);
                float recv_6 = __shfl_xor_sync(0xFFFFFFFF, send_6, 8);
                l_run[k_6_1] = keep_6 + recv_6;
            }
            bool hi_7 = (lane_1 & 4) != 0;
            #pragma unroll
            for (int k_7 = 0; k_7 < 4; k_7++) {
                float send_7 = ((hi_7) ? l_run[k_7] : l_run[k_7 + 4]);
                float keep_7 = ((hi_7) ? l_run[k_7 + 4] : l_run[k_7]);
                float recv_7 = __shfl_xor_sync(0xFFFFFFFF, send_7, 4);
                l_run[k_7] = keep_7 + recv_7;
            }
            bool hi_8 = (lane_1 & 2) != 0;
            #pragma unroll
            for (int k_8 = 0; k_8 < 2; k_8++) {
                float send_8 = ((hi_8) ? l_run[k_8] : l_run[k_8 + 2]);
                float keep_8 = ((hi_8) ? l_run[k_8 + 2] : l_run[k_8]);
                float recv_8 = __shfl_xor_sync(0xFFFFFFFF, send_8, 2);
                l_run[k_8] = keep_8 + recv_8;
            }
            bool hi_9 = (lane_1 & 1) != 0;
            #pragma unroll
            for (int k_9 = 0; k_9 < 1; k_9++) {
                float send_9 = ((hi_9) ? l_run[k_9] : l_run[k_9 + 1]);
                float keep_9 = ((hi_9) ? l_run[k_9 + 1] : l_run[k_9]);
                float recv_9 = __shfl_xor_sync(0xFFFFFFFF, send_9, 1);
                l_run[k_9] = keep_9 + recv_9;
            }
            red[w * 32 + lane_1] = l_run[0];
            asm volatile("barrier.sync 1, 128;" ::: "memory");
            float l_l = red[lane_1] + red[32 + lane_1] + (red[64 + lane_1] + red[96 + lane_1]);
            float inv = ((l_l > 0.0f) ? out_scale / l_l : 0.0f);
            bc[w * 96 + lane_1] = inv;
            __syncwarp();
            #pragma unroll
            for (int hh_1 = 0; hh_1 < 2; hh_1++) {
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(ov[0]), "=f"(ov[1]), "=f"(ov[2]), "=f"(ov[3]), "=f"(ov[4]), "=f"(ov[5]), "=f"(ov[6]), "=f"(ov[7]), "=f"(ov[8]), "=f"(ov[9]), "=f"(ov[10]), "=f"(ov[11]), "=f"(ov[12]), "=f"(ov[13]), "=f"(ov[14]), "=f"(ov[15]), "=f"(ov[16]), "=f"(ov[17]), "=f"(ov[18]), "=f"(ov[19]), "=f"(ov[20]), "=f"(ov[21]), "=f"(ov[22]), "=f"(ov[23]), "=f"(ov[24]), "=f"(ov[25]), "=f"(ov[26]), "=f"(ov[27]), "=f"(ov[28]), "=f"(ov[29]), "=f"(ov[30]), "=f"(ov[31])
                    : "r"((unsigned int)tmem_o + (unsigned int)(hh_1 * 32) + tlane));
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(tr[0]), "=f"(tr[1]), "=f"(tr[2]), "=f"(tr[3]), "=f"(tr[4]), "=f"(tr[5]), "=f"(tr[6]), "=f"(tr[7]), "=f"(tr[8]), "=f"(tr[9]), "=f"(tr[10]), "=f"(tr[11]), "=f"(tr[12]), "=f"(tr[13]), "=f"(tr[14]), "=f"(tr[15]), "=f"(tr[16]), "=f"(tr[17]), "=f"(tr[18]), "=f"(tr[19]), "=f"(tr[20]), "=f"(tr[21]), "=f"(tr[22]), "=f"(tr[23]), "=f"(tr[24]), "=f"(tr[25]), "=f"(tr[26]), "=f"(tr[27]), "=f"(tr[28]), "=f"(tr[29]), "=f"(tr[30]), "=f"(tr[31])
                    : "r"((unsigned int)tmem_o + (unsigned int)(128 + hh_1 * 32) + tlane));
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                #pragma unroll
                for (int g_o = 0; g_o < 8; g_o++) {
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&al4[0])), "=r"(*reinterpret_cast<uint32_t*>(&al4[1])), "=r"(*reinterpret_cast<uint32_t*>(&al4[2])), "=r"(*reinterpret_cast<uint32_t*>(&al4[3]))
                        : "r"(bc_addr + (unsigned int)(w * 384 + 256 + g_o * 16)));
                    #pragma unroll
                    for (int k_o = 0; k_o < 4; k_o++) {
                        ov[g_o * 4 + k_o] = __fmaf_rn(ov[g_o * 4 + k_o], al4[k_o], tr[g_o * 4 + k_o]);
                    }
                }
                int d = hh_1 * 128 + w * 32 + lane_1;
                #pragma unroll
                for (int g_5 = 0; g_5 < 8; g_5++) {
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&al4[0])), "=r"(*reinterpret_cast<uint32_t*>(&al4[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&al4[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&al4[(0) + 3]))
                        : "r"(bc_addr + (unsigned int)(w * 384 + g_5 * 16)));
                    #pragma unroll
                    for (int k_10 = 0; k_10 < 4; k_10++) {
                        out[((long long)row * 32 + (long long)(g_5 * 4 + k_10)) * 256 + (long long)d] = (__nv_bfloat16)(ov[g_5 * 4 + k_10] * al4[k_10]);
                    }
                }
            }
        }
    }
    // ---- Role: mma ----
    if (warp == 4) {
        { // mma_main
            mbarrier_wait(q_full_addr, 0);
            #pragma unroll 1
            for (int t_1 = 0; t_1 < 16; t_1++) {
                int _stage_k_full = (int)((unsigned int)t_1 % 2);
                int _parity_k_full = (int)((unsigned int)t_1 / 2 % 2);
                mbarrier_wait(k_full_addr + (_stage_k_full) * 8, _parity_k_full);
                int _stage_s_empty = (int)((unsigned int)t_1 % 2);
                int _parity_s_empty = (int)((unsigned int)t_1 / 2 % 2) ^ 1;
                mbarrier_wait(s_empty_addr + (_stage_s_empty) * 8, _parity_s_empty);
                asm volatile("tcgen05.fence::after_thread_sync;");
                int a_lo = (((k_s_addr) >> 4) & 0x3FFF) + (t_1 % 2) * 2048;
                int b_lo = ((q_s_addr) >> 4) & 0x3FFF;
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
                    "mov.b32 id, 134742032;\n\t"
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
                    "add.u32 blo, blo, 250;\n\t"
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
                    :: "r"(a_lo), "r"(b_lo), "r"((tmem_s + (t_1 % 2 * 32))), "r"(0), "r"(_elected_0) : "memory");
                tcgen05_commit_leader(s_full_addr + ((int)((unsigned int)t_1 % 2)) * 8, _elected_0);
                tcgen05_commit_leader(k_empty_addr + ((int)((unsigned int)t_1 % 2)) * 8, _elected_0);
            }
        }
    }
    // ---- Role: pvmma ----
    if (warp == 5) {
        { // pvmma_main
            #pragma unroll 1
            for (int t_2 = 0; t_2 < 16; t_2++) {
                int _stage_p_full = (int)((unsigned int)t_2 % 2);
                int _parity_p_full = (int)((unsigned int)t_2 / 2 % 2);
                mbarrier_wait(p_full_addr + (_stage_p_full) * 8, _parity_p_full);
                int _stage_v_full = (int)((unsigned int)t_2 % 2);
                int _parity_v_full = (int)((unsigned int)t_2 / 2 % 2);
                mbarrier_wait(v_full_addr + (_stage_v_full) * 8, _parity_v_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                int pb_lo = ((((p_s_addr) >> 4) & 0x3FFF) | 0x1000000) + (t_2 % 2) * 256;
                int va_lo_0 = ((((v_s_addr) >> 4) & 0x3FFF) | 0x4000000) + (t_2 % 2) * 2048;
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
                    :: "r"(va_lo_0), "r"(pb_lo), "r"(tmem_o + (t_2 % 2) * 128), "r"(((t_2 < 2) ? 0 : 1)) : "memory");
                int va_lo_1 = ((((v_s_addr + 16384) >> 4) & 0x3FFF) | 0x4000000) + (t_2 % 2) * 2048;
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
                    :: "r"(va_lo_1), "r"(pb_lo), "r"((tmem_o + (t_2 % 2) * 128 + (32))), "r"(((t_2 < 2) ? 0 : 1)) : "memory");
                uint32_t _elected_0 = elect_sync();
                tcgen05_commit_leader(o_done_addr + ((int)((unsigned int)t_2 % 2)) * 8, _elected_0);
                tcgen05_commit_leader(v_empty_addr + ((int)((unsigned int)t_2 % 2)) * 8, _elected_0);
            }
        }
    }
    // ---- Role: kconv ----
    if (warp >= 6 && warp <= 9) {
        { // kconv_main
            int j = tid - 192;
            int row_1 = blockIdx.x;
            int rank_1 = blockIdx.x - row_1;
            int req = row_1 / rows;
            long long pos_base = (long long)row_1 * 2048 + (long long)(rank_1 * 2048);
            long long bt_base = (long long)req * (long long)table_width;
            int pos_r_1[8];
            #pragma unroll
            for (int it = 0; it < 8; it++) {
                int n0 = it * 256 + j;
                int nc = ((n0 < 2048) ? n0 : 2047);
                pos_r_1[it] = positions[pos_base + (long long)nc];
            }
            #pragma unroll 1
            for (int li = j; li < table_width + 31 >> 5; li += 256) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"((uint64_t)(block_table + (bt_base + (long long)(li * 32)))));
            }
            #pragma unroll
            for (int it_1 = 0; it_1 < 8; it_1++) {
                int n1 = it_1 * 256 + j;
                int p = pos_r_1[it_1];
                int pc = ((p >= 0) ? p : 0);
                int page = block_table[bt_base + (long long)(pc >> 6)];
                if (n1 < 2048) {
                    slot_tab[n1] = ((p >= 0) ? (unsigned int)page * 64 + (unsigned int)(pc & 63) : 4294967295u);
                }
            }
            asm volatile("barrier.sync 4, 256;" ::: "memory");
            float q0[16];
            float q1[16];
            float q2[16];
            float q3[16];
            float q4[16];
            unsigned int e0[4];
            unsigned int e1[4];
            unsigned int e2[4];
            unsigned int e3[4];
            unsigned int e4[4];
            {
                unsigned int okm = 0;
                #pragma unroll
                for (int uu = 0; uu < 4; uu++) {
                    int key = (uu >> 1) * 32 + (j >> 2);
                    int c = (uu & 1) * 4 + (j & 3);
                    unsigned int sl = slot_tab[key];
                    bool ok = sl != 4294967295u;
                    unsigned int slc = ((ok) ? sl : 0);
                    unsigned int tok = slc & 63;
                    long long base = (long long)(slc >> 6) * 18432;
                    long long rb = base + (long long)(tok * 128 + (unsigned int)(c * 16));
                    {
                        float4 _v4 = *reinterpret_cast<const float4*>(reinterpret_cast<float*>(kv_cache + rb) + 0);
                        q0[uu * 4 + 0] = _v4.x;
                        q0[uu * 4 + 1] = _v4.y;
                        q0[uu * 4 + 2] = _v4.z;
                        q0[uu * 4 + 3] = _v4.w;
                    }
                    long long kb = base + (long long)(8192 + tok * 16 + (unsigned int)((c >> 1) * 4));
                    e0[uu] = *reinterpret_cast<unsigned int*>(kv_cache + kb);
                }
            }
            {
                unsigned int okm_1 = 0;
                #pragma unroll
                for (int uu_1 = 0; uu_1 < 4; uu_1++) {
                    int key_1 = (2 + (uu_1 >> 1)) * 32 + (j >> 2);
                    int c_1 = (uu_1 & 1) * 4 + (j & 3);
                    unsigned int sl_1 = slot_tab[key_1];
                    bool ok_1 = sl_1 != 4294967295u;
                    unsigned int slc_1 = ((ok_1) ? sl_1 : 0);
                    unsigned int tok_1 = slc_1 & 63;
                    long long base_1 = (long long)(slc_1 >> 6) * 18432;
                    long long rb_1 = base_1 + (long long)(tok_1 * 128 + (unsigned int)(c_1 * 16));
                    {
                        float4 _v4 = *reinterpret_cast<const float4*>(reinterpret_cast<float*>(kv_cache + rb_1) + 0);
                        q1[uu_1 * 4 + 0] = _v4.x;
                        q1[uu_1 * 4 + 1] = _v4.y;
                        q1[uu_1 * 4 + 2] = _v4.z;
                        q1[uu_1 * 4 + 3] = _v4.w;
                    }
                    long long kb_1 = base_1 + (long long)(8192 + tok_1 * 16 + (unsigned int)((c_1 >> 1) * 4));
                    e1[uu_1] = *reinterpret_cast<unsigned int*>(kv_cache + kb_1);
                }
            }
            {
                unsigned int okm_2 = 0;
                #pragma unroll
                for (int uu_2 = 0; uu_2 < 4; uu_2++) {
                    int key_2 = (uu_2 >> 1) * 32 + (j >> 2);
                    int c_2 = (uu_2 & 1) * 4 + (j & 3);
                    unsigned int sl_2 = slot_tab[128 + key_2];
                    bool ok_2 = sl_2 != 4294967295u;
                    unsigned int slc_2 = ((ok_2) ? sl_2 : 0);
                    unsigned int tok_2 = slc_2 & 63;
                    long long base_2 = (long long)(slc_2 >> 6) * 18432;
                    long long rb_2 = base_2 + (long long)(tok_2 * 128 + (unsigned int)(c_2 * 16));
                    {
                        float4 _v4 = *reinterpret_cast<const float4*>(reinterpret_cast<float*>(kv_cache + rb_2) + 0);
                        q2[uu_2 * 4 + 0] = _v4.x;
                        q2[uu_2 * 4 + 1] = _v4.y;
                        q2[uu_2 * 4 + 2] = _v4.z;
                        q2[uu_2 * 4 + 3] = _v4.w;
                    }
                    long long kb_2 = base_2 + (long long)(8192 + tok_2 * 16 + (unsigned int)((c_2 >> 1) * 4));
                    e2[uu_2] = *reinterpret_cast<unsigned int*>(kv_cache + kb_2);
                }
            }
            {
                unsigned int okm_3 = 0;
                #pragma unroll
                for (int uu_3 = 0; uu_3 < 4; uu_3++) {
                    int key_3 = (2 + (uu_3 >> 1)) * 32 + (j >> 2);
                    int c_3 = (uu_3 & 1) * 4 + (j & 3);
                    unsigned int sl_3 = slot_tab[128 + key_3];
                    bool ok_3 = sl_3 != 4294967295u;
                    unsigned int slc_3 = ((ok_3) ? sl_3 : 0);
                    unsigned int tok_3 = slc_3 & 63;
                    long long base_3 = (long long)(slc_3 >> 6) * 18432;
                    long long rb_3 = base_3 + (long long)(tok_3 * 128 + (unsigned int)(c_3 * 16));
                    {
                        float4 _v4 = *reinterpret_cast<const float4*>(reinterpret_cast<float*>(kv_cache + rb_3) + 0);
                        q3[uu_3 * 4 + 0] = _v4.x;
                        q3[uu_3 * 4 + 1] = _v4.y;
                        q3[uu_3 * 4 + 2] = _v4.z;
                        q3[uu_3 * 4 + 3] = _v4.w;
                    }
                    long long kb_3 = base_3 + (long long)(8192 + tok_3 * 16 + (unsigned int)((c_3 >> 1) * 4));
                    e3[uu_3] = *reinterpret_cast<unsigned int*>(kv_cache + kb_3);
                }
            }
            #pragma unroll 1
            for (int t5 = 0; t5 < 16; t5 += 5) {
                if (t5 < 16) {
                    if (t5 + 2 < 16) {
                        unsigned int okm_4 = 0;
                        #pragma unroll
                        for (int uu_4 = 0; uu_4 < 4; uu_4++) {
                            int key_4 = (uu_4 >> 1) * 32 + (j >> 2);
                            int c_4 = (uu_4 & 1) * 4 + (j & 3);
                            unsigned int sl_4 = slot_tab[(t5 + 2) * 128 + key_4];
                            bool ok_4 = sl_4 != 4294967295u;
                            unsigned int slc_4 = ((ok_4) ? sl_4 : 0);
                            unsigned int tok_4 = slc_4 & 63;
                            long long base_4 = (long long)(slc_4 >> 6) * 18432;
                            long long rb_4 = base_4 + (long long)(tok_4 * 128 + (unsigned int)(c_4 * 16));
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(reinterpret_cast<float*>(kv_cache + rb_4) + 0);
                                q4[uu_4 * 4 + 0] = _v4.x;
                                q4[uu_4 * 4 + 1] = _v4.y;
                                q4[uu_4 * 4 + 2] = _v4.z;
                                q4[uu_4 * 4 + 3] = _v4.w;
                            }
                            long long kb_4 = base_4 + (long long)(8192 + tok_4 * 16 + (unsigned int)((c_4 >> 1) * 4));
                            e4[uu_4] = *reinterpret_cast<unsigned int*>(kv_cache + kb_4);
                        }
                    }
                    int _stage_k_empty = (int)((unsigned int)t5 % 2);
                    int _parity_k_empty = (int)((unsigned int)t5 / 2 % 2) ^ 1;
                    mbarrier_wait(k_empty_addr + (_stage_k_empty) * 8, _parity_k_empty);
                    unsigned int dst_q_0 = k_s_addr + (unsigned int)(t5 % 2 * 32768);
                    unsigned int ow[8];
                    #pragma unroll
                    for (int uu_5 = 0; uu_5 < 4; uu_5++) {
                        int key_5 = (uu_5 >> 1) * 32 + (j >> 2);
                        int c_5 = (uu_5 & 1) * 4 + (j & 3);
                        unsigned int info = 0 >> (unsigned int)(4 * uu_5) & 15;
                        unsigned int s16 = 0;
                        s16 = e0[uu_5] >> (unsigned int)((c_5 & 1) * 16) & 65535;
                        Nvfp4Tab sc0, sc1;
                        nvfp4_tabs(s16, sc0, sc1);
                        uint32_t _mul_e4m3x4_e2m1x4_5 = nvfp4_lo(__as_u32(q0[uu_5 * 4]), sc0);
                        ow[0] = _mul_e4m3x4_e2m1x4_5;
                        uint32_t _mul_e4m3x4_e2m1x4_6 = nvfp4_hi(__as_u32(q0[uu_5 * 4]), sc0);
                        ow[1] = _mul_e4m3x4_e2m1x4_6;
                        uint32_t _mul_e4m3x4_e2m1x4_7 = nvfp4_lo(__as_u32(q0[uu_5 * 4 + 1]), sc0);
                        ow[2] = _mul_e4m3x4_e2m1x4_7;
                        uint32_t _mul_e4m3x4_e2m1x4_8 = nvfp4_hi(__as_u32(q0[uu_5 * 4 + 1]), sc0);
                        ow[3] = _mul_e4m3x4_e2m1x4_8;
                        uint32_t _mul_e4m3x4_e2m1x4_9 = nvfp4_lo(__as_u32(q0[uu_5 * 4 + 2]), sc1);
                        ow[4] = _mul_e4m3x4_e2m1x4_9;
                        uint32_t _mul_e4m3x4_e2m1x4_10 = nvfp4_hi(__as_u32(q0[uu_5 * 4 + 2]), sc1);
                        ow[5] = _mul_e4m3x4_e2m1x4_10;
                        uint32_t _mul_e4m3x4_e2m1x4_11 = nvfp4_lo(__as_u32(q0[uu_5 * 4 + 3]), sc1);
                        ow[6] = _mul_e4m3x4_e2m1x4_11;
                        uint32_t _mul_e4m3x4_e2m1x4_12 = nvfp4_hi(__as_u32(q0[uu_5 * 4 + 3]), sc1);
                        ow[7] = _mul_e4m3x4_e2m1x4_12;
                        unsigned int drow = dst_q_0 + (unsigned int)((c_5 >> 2) * 16384 + key_5 * 128);
                        int ch = (c_5 & 3) * 2;
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow + (unsigned int)((ch ^ key_5 & 7) * 16)), "r"(ow[0]), "r"(ow[1]), "r"(ow[2]), "r"(ow[3]) : "memory");
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow + (unsigned int)((ch + 1 ^ key_5 & 7) * 16)), "r"(ow[4]), "r"(ow[5]), "r"(ow[6]), "r"(ow[7]) : "memory");
                    }
                    if (t5 + 2 < 16) {
                        unsigned int okm_5 = 0;
                        #pragma unroll
                        for (int uu_6 = 0; uu_6 < 4; uu_6++) {
                            int key_6 = (2 + (uu_6 >> 1)) * 32 + (j >> 2);
                            int c_6 = (uu_6 & 1) * 4 + (j & 3);
                            unsigned int sl_5 = slot_tab[(t5 + 2) * 128 + key_6];
                            bool ok_5 = sl_5 != 4294967295u;
                            unsigned int slc_5 = ((ok_5) ? sl_5 : 0);
                            unsigned int tok_5 = slc_5 & 63;
                            long long base_5 = (long long)(slc_5 >> 6) * 18432;
                            long long rb_5 = base_5 + (long long)(tok_5 * 128 + (unsigned int)(c_6 * 16));
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(reinterpret_cast<float*>(kv_cache + rb_5) + 0);
                                q0[uu_6 * 4 + 0] = _v4.x;
                                q0[uu_6 * 4 + 1] = _v4.y;
                                q0[uu_6 * 4 + 2] = _v4.z;
                                q0[uu_6 * 4 + 3] = _v4.w;
                            }
                            long long kb_5 = base_5 + (long long)(8192 + tok_5 * 16 + (unsigned int)((c_6 >> 1) * 4));
                            e0[uu_6] = *reinterpret_cast<unsigned int*>(kv_cache + kb_5);
                        }
                    }
                    unsigned int ow_0[8];
                    #pragma unroll
                    for (int uu_7 = 0; uu_7 < 4; uu_7++) {
                        int key_7 = (2 + (uu_7 >> 1)) * 32 + (j >> 2);
                        int c_7 = (uu_7 & 1) * 4 + (j & 3);
                        unsigned int info_1 = 0 >> (unsigned int)(4 * uu_7) & 15;
                        unsigned int s16_1 = 0;
                        s16_1 = e1[uu_7] >> (unsigned int)((c_7 & 1) * 16) & 65535;
                        Nvfp4Tab sc0_1, sc1_1;
                        nvfp4_tabs(s16_1, sc0_1, sc1_1);
                        uint32_t _mul_e4m3x4_e2m1x4_14 = nvfp4_lo(__as_u32(q1[uu_7 * 4]), sc0_1);
                        ow_0[0] = _mul_e4m3x4_e2m1x4_14;
                        uint32_t _mul_e4m3x4_e2m1x4_15 = nvfp4_hi(__as_u32(q1[uu_7 * 4]), sc0_1);
                        ow_0[1] = _mul_e4m3x4_e2m1x4_15;
                        uint32_t _mul_e4m3x4_e2m1x4_16 = nvfp4_lo(__as_u32(q1[uu_7 * 4 + 1]), sc0_1);
                        ow_0[2] = _mul_e4m3x4_e2m1x4_16;
                        uint32_t _mul_e4m3x4_e2m1x4_17 = nvfp4_hi(__as_u32(q1[uu_7 * 4 + 1]), sc0_1);
                        ow_0[3] = _mul_e4m3x4_e2m1x4_17;
                        uint32_t _mul_e4m3x4_e2m1x4_18 = nvfp4_lo(__as_u32(q1[uu_7 * 4 + 2]), sc1_1);
                        ow_0[4] = _mul_e4m3x4_e2m1x4_18;
                        uint32_t _mul_e4m3x4_e2m1x4_19 = nvfp4_hi(__as_u32(q1[uu_7 * 4 + 2]), sc1_1);
                        ow_0[5] = _mul_e4m3x4_e2m1x4_19;
                        uint32_t _mul_e4m3x4_e2m1x4_20 = nvfp4_lo(__as_u32(q1[uu_7 * 4 + 3]), sc1_1);
                        ow_0[6] = _mul_e4m3x4_e2m1x4_20;
                        uint32_t _mul_e4m3x4_e2m1x4_21 = nvfp4_hi(__as_u32(q1[uu_7 * 4 + 3]), sc1_1);
                        ow_0[7] = _mul_e4m3x4_e2m1x4_21;
                        unsigned int drow_1 = dst_q_0 + (unsigned int)((c_7 >> 2) * 16384 + key_7 * 128);
                        int ch_1 = (c_7 & 3) * 2;
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow_1 + (unsigned int)((ch_1 ^ key_7 & 7) * 16)), "r"(ow_0[0]), "r"(ow_0[1]), "r"(ow_0[2]), "r"(ow_0[3]) : "memory");
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow_1 + (unsigned int)((ch_1 + 1 ^ key_7 & 7) * 16)), "r"(ow_0[4]), "r"(ow_0[5]), "r"(ow_0[6]), "r"(ow_0[7]) : "memory");
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        mbarrier_arrive(k_full_addr + ((int)((unsigned int)t5 % 2)) * 8);
                    }
                }
                if (t5 + 1 < 16) {
                    if (t5 + 1 + 2 < 16) {
                        unsigned int okm_6 = 0;
                        #pragma unroll
                        for (int uu_8 = 0; uu_8 < 4; uu_8++) {
                            int key_8 = (uu_8 >> 1) * 32 + (j >> 2);
                            int c_8 = (uu_8 & 1) * 4 + (j & 3);
                            unsigned int sl_6 = slot_tab[(t5 + 1 + 2) * 128 + key_8];
                            bool ok_6 = sl_6 != 4294967295u;
                            unsigned int slc_6 = ((ok_6) ? sl_6 : 0);
                            unsigned int tok_6 = slc_6 & 63;
                            long long base_6 = (long long)(slc_6 >> 6) * 18432;
                            long long rb_6 = base_6 + (long long)(tok_6 * 128 + (unsigned int)(c_8 * 16));
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(reinterpret_cast<float*>(kv_cache + rb_6) + 0);
                                q1[uu_8 * 4 + 0] = _v4.x;
                                q1[uu_8 * 4 + 1] = _v4.y;
                                q1[uu_8 * 4 + 2] = _v4.z;
                                q1[uu_8 * 4 + 3] = _v4.w;
                            }
                            long long kb_6 = base_6 + (long long)(8192 + tok_6 * 16 + (unsigned int)((c_8 >> 1) * 4));
                            e1[uu_8] = *reinterpret_cast<unsigned int*>(kv_cache + kb_6);
                        }
                    }
                    int _stage_k_empty_1 = (int)((unsigned int)(t5 + 1) % 2);
                    int _parity_k_empty_1 = (int)((unsigned int)(t5 + 1) / 2 % 2) ^ 1;
                    mbarrier_wait(k_empty_addr + (_stage_k_empty_1) * 8, _parity_k_empty_1);
                    unsigned int dst_q_1 = k_s_addr + (unsigned int)((t5 + 1) % 2 * 32768);
                    unsigned int ow_1[8];
                    #pragma unroll
                    for (int uu_9 = 0; uu_9 < 4; uu_9++) {
                        int key_9 = (uu_9 >> 1) * 32 + (j >> 2);
                        int c_9 = (uu_9 & 1) * 4 + (j & 3);
                        unsigned int info_2 = 0 >> (unsigned int)(4 * uu_9) & 15;
                        unsigned int s16_2 = 0;
                        s16_2 = e2[uu_9] >> (unsigned int)((c_9 & 1) * 16) & 65535;
                        Nvfp4Tab sc0_2, sc1_2;
                        nvfp4_tabs(s16_2, sc0_2, sc1_2);
                        uint32_t _mul_e4m3x4_e2m1x4_23 = nvfp4_lo(__as_u32(q2[uu_9 * 4]), sc0_2);
                        ow_1[0] = _mul_e4m3x4_e2m1x4_23;
                        uint32_t _mul_e4m3x4_e2m1x4_24 = nvfp4_hi(__as_u32(q2[uu_9 * 4]), sc0_2);
                        ow_1[1] = _mul_e4m3x4_e2m1x4_24;
                        uint32_t _mul_e4m3x4_e2m1x4_25 = nvfp4_lo(__as_u32(q2[uu_9 * 4 + 1]), sc0_2);
                        ow_1[2] = _mul_e4m3x4_e2m1x4_25;
                        uint32_t _mul_e4m3x4_e2m1x4_26 = nvfp4_hi(__as_u32(q2[uu_9 * 4 + 1]), sc0_2);
                        ow_1[3] = _mul_e4m3x4_e2m1x4_26;
                        uint32_t _mul_e4m3x4_e2m1x4_27 = nvfp4_lo(__as_u32(q2[uu_9 * 4 + 2]), sc1_2);
                        ow_1[4] = _mul_e4m3x4_e2m1x4_27;
                        uint32_t _mul_e4m3x4_e2m1x4_28 = nvfp4_hi(__as_u32(q2[uu_9 * 4 + 2]), sc1_2);
                        ow_1[5] = _mul_e4m3x4_e2m1x4_28;
                        uint32_t _mul_e4m3x4_e2m1x4_29 = nvfp4_lo(__as_u32(q2[uu_9 * 4 + 3]), sc1_2);
                        ow_1[6] = _mul_e4m3x4_e2m1x4_29;
                        uint32_t _mul_e4m3x4_e2m1x4_30 = nvfp4_hi(__as_u32(q2[uu_9 * 4 + 3]), sc1_2);
                        ow_1[7] = _mul_e4m3x4_e2m1x4_30;
                        unsigned int drow_2 = dst_q_1 + (unsigned int)((c_9 >> 2) * 16384 + key_9 * 128);
                        int ch_2 = (c_9 & 3) * 2;
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow_2 + (unsigned int)((ch_2 ^ key_9 & 7) * 16)), "r"(ow_1[0]), "r"(ow_1[1]), "r"(ow_1[2]), "r"(ow_1[3]) : "memory");
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow_2 + (unsigned int)((ch_2 + 1 ^ key_9 & 7) * 16)), "r"(ow_1[4]), "r"(ow_1[5]), "r"(ow_1[6]), "r"(ow_1[7]) : "memory");
                    }
                    if (t5 + 1 + 2 < 16) {
                        unsigned int okm_7 = 0;
                        #pragma unroll
                        for (int uu_10 = 0; uu_10 < 4; uu_10++) {
                            int key_10 = (2 + (uu_10 >> 1)) * 32 + (j >> 2);
                            int c_10 = (uu_10 & 1) * 4 + (j & 3);
                            unsigned int sl_7 = slot_tab[(t5 + 1 + 2) * 128 + key_10];
                            bool ok_7 = sl_7 != 4294967295u;
                            unsigned int slc_7 = ((ok_7) ? sl_7 : 0);
                            unsigned int tok_7 = slc_7 & 63;
                            long long base_7 = (long long)(slc_7 >> 6) * 18432;
                            long long rb_7 = base_7 + (long long)(tok_7 * 128 + (unsigned int)(c_10 * 16));
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(reinterpret_cast<float*>(kv_cache + rb_7) + 0);
                                q2[uu_10 * 4 + 0] = _v4.x;
                                q2[uu_10 * 4 + 1] = _v4.y;
                                q2[uu_10 * 4 + 2] = _v4.z;
                                q2[uu_10 * 4 + 3] = _v4.w;
                            }
                            long long kb_7 = base_7 + (long long)(8192 + tok_7 * 16 + (unsigned int)((c_10 >> 1) * 4));
                            e2[uu_10] = *reinterpret_cast<unsigned int*>(kv_cache + kb_7);
                        }
                    }
                    unsigned int ow_1_1[8];
                    #pragma unroll
                    for (int uu_11 = 0; uu_11 < 4; uu_11++) {
                        int key_11 = (2 + (uu_11 >> 1)) * 32 + (j >> 2);
                        int c_11 = (uu_11 & 1) * 4 + (j & 3);
                        unsigned int info_3 = 0 >> (unsigned int)(4 * uu_11) & 15;
                        unsigned int s16_3 = 0;
                        s16_3 = e3[uu_11] >> (unsigned int)((c_11 & 1) * 16) & 65535;
                        Nvfp4Tab sc0_3, sc1_3;
                        nvfp4_tabs(s16_3, sc0_3, sc1_3);
                        uint32_t _mul_e4m3x4_e2m1x4_32 = nvfp4_lo(__as_u32(q3[uu_11 * 4]), sc0_3);
                        ow_1_1[0] = _mul_e4m3x4_e2m1x4_32;
                        uint32_t _mul_e4m3x4_e2m1x4_33 = nvfp4_hi(__as_u32(q3[uu_11 * 4]), sc0_3);
                        ow_1_1[1] = _mul_e4m3x4_e2m1x4_33;
                        uint32_t _mul_e4m3x4_e2m1x4_34 = nvfp4_lo(__as_u32(q3[uu_11 * 4 + 1]), sc0_3);
                        ow_1_1[2] = _mul_e4m3x4_e2m1x4_34;
                        uint32_t _mul_e4m3x4_e2m1x4_35 = nvfp4_hi(__as_u32(q3[uu_11 * 4 + 1]), sc0_3);
                        ow_1_1[3] = _mul_e4m3x4_e2m1x4_35;
                        uint32_t _mul_e4m3x4_e2m1x4_36 = nvfp4_lo(__as_u32(q3[uu_11 * 4 + 2]), sc1_3);
                        ow_1_1[4] = _mul_e4m3x4_e2m1x4_36;
                        uint32_t _mul_e4m3x4_e2m1x4_37 = nvfp4_hi(__as_u32(q3[uu_11 * 4 + 2]), sc1_3);
                        ow_1_1[5] = _mul_e4m3x4_e2m1x4_37;
                        uint32_t _mul_e4m3x4_e2m1x4_38 = nvfp4_lo(__as_u32(q3[uu_11 * 4 + 3]), sc1_3);
                        ow_1_1[6] = _mul_e4m3x4_e2m1x4_38;
                        uint32_t _mul_e4m3x4_e2m1x4_39 = nvfp4_hi(__as_u32(q3[uu_11 * 4 + 3]), sc1_3);
                        ow_1_1[7] = _mul_e4m3x4_e2m1x4_39;
                        unsigned int drow_3 = dst_q_1 + (unsigned int)((c_11 >> 2) * 16384 + key_11 * 128);
                        int ch_3 = (c_11 & 3) * 2;
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow_3 + (unsigned int)((ch_3 ^ key_11 & 7) * 16)), "r"(ow_1_1[0]), "r"(ow_1_1[1]), "r"(ow_1_1[2]), "r"(ow_1_1[3]) : "memory");
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow_3 + (unsigned int)((ch_3 + 1 ^ key_11 & 7) * 16)), "r"(ow_1_1[4]), "r"(ow_1_1[5]), "r"(ow_1_1[6]), "r"(ow_1_1[7]) : "memory");
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        mbarrier_arrive(k_full_addr + ((int)((unsigned int)(t5 + 1) % 2)) * 8);
                    }
                }
                if (t5 + 2 < 16) {
                    if (t5 + 2 + 2 < 16) {
                        unsigned int okm_8 = 0;
                        #pragma unroll
                        for (int uu_12 = 0; uu_12 < 4; uu_12++) {
                            int key_12 = (uu_12 >> 1) * 32 + (j >> 2);
                            int c_12 = (uu_12 & 1) * 4 + (j & 3);
                            unsigned int sl_8 = slot_tab[(t5 + 2 + 2) * 128 + key_12];
                            bool ok_8 = sl_8 != 4294967295u;
                            unsigned int slc_8 = ((ok_8) ? sl_8 : 0);
                            unsigned int tok_8 = slc_8 & 63;
                            long long base_8 = (long long)(slc_8 >> 6) * 18432;
                            long long rb_8 = base_8 + (long long)(tok_8 * 128 + (unsigned int)(c_12 * 16));
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(reinterpret_cast<float*>(kv_cache + rb_8) + 0);
                                q3[uu_12 * 4 + 0] = _v4.x;
                                q3[uu_12 * 4 + 1] = _v4.y;
                                q3[uu_12 * 4 + 2] = _v4.z;
                                q3[uu_12 * 4 + 3] = _v4.w;
                            }
                            long long kb_8 = base_8 + (long long)(8192 + tok_8 * 16 + (unsigned int)((c_12 >> 1) * 4));
                            e3[uu_12] = *reinterpret_cast<unsigned int*>(kv_cache + kb_8);
                        }
                    }
                    int _stage_k_empty_2 = (int)((unsigned int)(t5 + 2) % 2);
                    int _parity_k_empty_2 = (int)((unsigned int)(t5 + 2) / 2 % 2) ^ 1;
                    mbarrier_wait(k_empty_addr + (_stage_k_empty_2) * 8, _parity_k_empty_2);
                    unsigned int dst_q_2 = k_s_addr + (unsigned int)((t5 + 2) % 2 * 32768);
                    unsigned int ow_2[8];
                    #pragma unroll
                    for (int uu_13 = 0; uu_13 < 4; uu_13++) {
                        int key_13 = (uu_13 >> 1) * 32 + (j >> 2);
                        int c_13 = (uu_13 & 1) * 4 + (j & 3);
                        unsigned int info_4 = 0 >> (unsigned int)(4 * uu_13) & 15;
                        unsigned int s16_4 = 0;
                        s16_4 = e4[uu_13] >> (unsigned int)((c_13 & 1) * 16) & 65535;
                        Nvfp4Tab sc0_4, sc1_4;
                        nvfp4_tabs(s16_4, sc0_4, sc1_4);
                        uint32_t _mul_e4m3x4_e2m1x4_41 = nvfp4_lo(__as_u32(q4[uu_13 * 4]), sc0_4);
                        ow_2[0] = _mul_e4m3x4_e2m1x4_41;
                        uint32_t _mul_e4m3x4_e2m1x4_42 = nvfp4_hi(__as_u32(q4[uu_13 * 4]), sc0_4);
                        ow_2[1] = _mul_e4m3x4_e2m1x4_42;
                        uint32_t _mul_e4m3x4_e2m1x4_43 = nvfp4_lo(__as_u32(q4[uu_13 * 4 + 1]), sc0_4);
                        ow_2[2] = _mul_e4m3x4_e2m1x4_43;
                        uint32_t _mul_e4m3x4_e2m1x4_44 = nvfp4_hi(__as_u32(q4[uu_13 * 4 + 1]), sc0_4);
                        ow_2[3] = _mul_e4m3x4_e2m1x4_44;
                        uint32_t _mul_e4m3x4_e2m1x4_45 = nvfp4_lo(__as_u32(q4[uu_13 * 4 + 2]), sc1_4);
                        ow_2[4] = _mul_e4m3x4_e2m1x4_45;
                        uint32_t _mul_e4m3x4_e2m1x4_46 = nvfp4_hi(__as_u32(q4[uu_13 * 4 + 2]), sc1_4);
                        ow_2[5] = _mul_e4m3x4_e2m1x4_46;
                        uint32_t _mul_e4m3x4_e2m1x4_47 = nvfp4_lo(__as_u32(q4[uu_13 * 4 + 3]), sc1_4);
                        ow_2[6] = _mul_e4m3x4_e2m1x4_47;
                        uint32_t _mul_e4m3x4_e2m1x4_48 = nvfp4_hi(__as_u32(q4[uu_13 * 4 + 3]), sc1_4);
                        ow_2[7] = _mul_e4m3x4_e2m1x4_48;
                        unsigned int drow_4 = dst_q_2 + (unsigned int)((c_13 >> 2) * 16384 + key_13 * 128);
                        int ch_4 = (c_13 & 3) * 2;
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow_4 + (unsigned int)((ch_4 ^ key_13 & 7) * 16)), "r"(ow_2[0]), "r"(ow_2[1]), "r"(ow_2[2]), "r"(ow_2[3]) : "memory");
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow_4 + (unsigned int)((ch_4 + 1 ^ key_13 & 7) * 16)), "r"(ow_2[4]), "r"(ow_2[5]), "r"(ow_2[6]), "r"(ow_2[7]) : "memory");
                    }
                    if (t5 + 2 + 2 < 16) {
                        unsigned int okm_9 = 0;
                        #pragma unroll
                        for (int uu_14 = 0; uu_14 < 4; uu_14++) {
                            int key_14 = (2 + (uu_14 >> 1)) * 32 + (j >> 2);
                            int c_14 = (uu_14 & 1) * 4 + (j & 3);
                            unsigned int sl_9 = slot_tab[(t5 + 2 + 2) * 128 + key_14];
                            bool ok_9 = sl_9 != 4294967295u;
                            unsigned int slc_9 = ((ok_9) ? sl_9 : 0);
                            unsigned int tok_9 = slc_9 & 63;
                            long long base_9 = (long long)(slc_9 >> 6) * 18432;
                            long long rb_9 = base_9 + (long long)(tok_9 * 128 + (unsigned int)(c_14 * 16));
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(reinterpret_cast<float*>(kv_cache + rb_9) + 0);
                                q4[uu_14 * 4 + 0] = _v4.x;
                                q4[uu_14 * 4 + 1] = _v4.y;
                                q4[uu_14 * 4 + 2] = _v4.z;
                                q4[uu_14 * 4 + 3] = _v4.w;
                            }
                            long long kb_9 = base_9 + (long long)(8192 + tok_9 * 16 + (unsigned int)((c_14 >> 1) * 4));
                            e4[uu_14] = *reinterpret_cast<unsigned int*>(kv_cache + kb_9);
                        }
                    }
                    unsigned int ow_2_1[8];
                    #pragma unroll
                    for (int uu_15 = 0; uu_15 < 4; uu_15++) {
                        int key_15 = (2 + (uu_15 >> 1)) * 32 + (j >> 2);
                        int c_15 = (uu_15 & 1) * 4 + (j & 3);
                        unsigned int info_5 = 0 >> (unsigned int)(4 * uu_15) & 15;
                        unsigned int s16_5 = 0;
                        s16_5 = e0[uu_15] >> (unsigned int)((c_15 & 1) * 16) & 65535;
                        Nvfp4Tab sc0_5, sc1_5;
                        nvfp4_tabs(s16_5, sc0_5, sc1_5);
                        uint32_t _mul_e4m3x4_e2m1x4_50 = nvfp4_lo(__as_u32(q0[uu_15 * 4]), sc0_5);
                        ow_2_1[0] = _mul_e4m3x4_e2m1x4_50;
                        uint32_t _mul_e4m3x4_e2m1x4_51 = nvfp4_hi(__as_u32(q0[uu_15 * 4]), sc0_5);
                        ow_2_1[1] = _mul_e4m3x4_e2m1x4_51;
                        uint32_t _mul_e4m3x4_e2m1x4_52 = nvfp4_lo(__as_u32(q0[uu_15 * 4 + 1]), sc0_5);
                        ow_2_1[2] = _mul_e4m3x4_e2m1x4_52;
                        uint32_t _mul_e4m3x4_e2m1x4_53 = nvfp4_hi(__as_u32(q0[uu_15 * 4 + 1]), sc0_5);
                        ow_2_1[3] = _mul_e4m3x4_e2m1x4_53;
                        uint32_t _mul_e4m3x4_e2m1x4_54 = nvfp4_lo(__as_u32(q0[uu_15 * 4 + 2]), sc1_5);
                        ow_2_1[4] = _mul_e4m3x4_e2m1x4_54;
                        uint32_t _mul_e4m3x4_e2m1x4_55 = nvfp4_hi(__as_u32(q0[uu_15 * 4 + 2]), sc1_5);
                        ow_2_1[5] = _mul_e4m3x4_e2m1x4_55;
                        uint32_t _mul_e4m3x4_e2m1x4_56 = nvfp4_lo(__as_u32(q0[uu_15 * 4 + 3]), sc1_5);
                        ow_2_1[6] = _mul_e4m3x4_e2m1x4_56;
                        uint32_t _mul_e4m3x4_e2m1x4_57 = nvfp4_hi(__as_u32(q0[uu_15 * 4 + 3]), sc1_5);
                        ow_2_1[7] = _mul_e4m3x4_e2m1x4_57;
                        unsigned int drow_5 = dst_q_2 + (unsigned int)((c_15 >> 2) * 16384 + key_15 * 128);
                        int ch_5 = (c_15 & 3) * 2;
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow_5 + (unsigned int)((ch_5 ^ key_15 & 7) * 16)), "r"(ow_2_1[0]), "r"(ow_2_1[1]), "r"(ow_2_1[2]), "r"(ow_2_1[3]) : "memory");
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow_5 + (unsigned int)((ch_5 + 1 ^ key_15 & 7) * 16)), "r"(ow_2_1[4]), "r"(ow_2_1[5]), "r"(ow_2_1[6]), "r"(ow_2_1[7]) : "memory");
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        mbarrier_arrive(k_full_addr + ((int)((unsigned int)(t5 + 2) % 2)) * 8);
                    }
                }
                if (t5 + 3 < 16) {
                    if (t5 + 3 + 2 < 16) {
                        unsigned int okm_10 = 0;
                        #pragma unroll
                        for (int uu_16 = 0; uu_16 < 4; uu_16++) {
                            int key_16 = (uu_16 >> 1) * 32 + (j >> 2);
                            int c_16 = (uu_16 & 1) * 4 + (j & 3);
                            unsigned int sl_10 = slot_tab[(t5 + 3 + 2) * 128 + key_16];
                            bool ok_10 = sl_10 != 4294967295u;
                            unsigned int slc_10 = ((ok_10) ? sl_10 : 0);
                            unsigned int tok_10 = slc_10 & 63;
                            long long base_10 = (long long)(slc_10 >> 6) * 18432;
                            long long rb_10 = base_10 + (long long)(tok_10 * 128 + (unsigned int)(c_16 * 16));
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(reinterpret_cast<float*>(kv_cache + rb_10) + 0);
                                q0[uu_16 * 4 + 0] = _v4.x;
                                q0[uu_16 * 4 + 1] = _v4.y;
                                q0[uu_16 * 4 + 2] = _v4.z;
                                q0[uu_16 * 4 + 3] = _v4.w;
                            }
                            long long kb_10 = base_10 + (long long)(8192 + tok_10 * 16 + (unsigned int)((c_16 >> 1) * 4));
                            e0[uu_16] = *reinterpret_cast<unsigned int*>(kv_cache + kb_10);
                        }
                    }
                    int _stage_k_empty_3 = (int)((unsigned int)(t5 + 3) % 2);
                    int _parity_k_empty_3 = (int)((unsigned int)(t5 + 3) / 2 % 2) ^ 1;
                    mbarrier_wait(k_empty_addr + (_stage_k_empty_3) * 8, _parity_k_empty_3);
                    unsigned int dst_q_3 = k_s_addr + (unsigned int)((t5 + 3) % 2 * 32768);
                    unsigned int ow_3[8];
                    #pragma unroll
                    for (int uu_17 = 0; uu_17 < 4; uu_17++) {
                        int key_17 = (uu_17 >> 1) * 32 + (j >> 2);
                        int c_17 = (uu_17 & 1) * 4 + (j & 3);
                        unsigned int info_6 = 0 >> (unsigned int)(4 * uu_17) & 15;
                        unsigned int s16_6 = 0;
                        s16_6 = e1[uu_17] >> (unsigned int)((c_17 & 1) * 16) & 65535;
                        Nvfp4Tab sc0_6, sc1_6;
                        nvfp4_tabs(s16_6, sc0_6, sc1_6);
                        uint32_t _mul_e4m3x4_e2m1x4_59 = nvfp4_lo(__as_u32(q1[uu_17 * 4]), sc0_6);
                        ow_3[0] = _mul_e4m3x4_e2m1x4_59;
                        uint32_t _mul_e4m3x4_e2m1x4_60 = nvfp4_hi(__as_u32(q1[uu_17 * 4]), sc0_6);
                        ow_3[1] = _mul_e4m3x4_e2m1x4_60;
                        uint32_t _mul_e4m3x4_e2m1x4_61 = nvfp4_lo(__as_u32(q1[uu_17 * 4 + 1]), sc0_6);
                        ow_3[2] = _mul_e4m3x4_e2m1x4_61;
                        uint32_t _mul_e4m3x4_e2m1x4_62 = nvfp4_hi(__as_u32(q1[uu_17 * 4 + 1]), sc0_6);
                        ow_3[3] = _mul_e4m3x4_e2m1x4_62;
                        uint32_t _mul_e4m3x4_e2m1x4_63 = nvfp4_lo(__as_u32(q1[uu_17 * 4 + 2]), sc1_6);
                        ow_3[4] = _mul_e4m3x4_e2m1x4_63;
                        uint32_t _mul_e4m3x4_e2m1x4_64 = nvfp4_hi(__as_u32(q1[uu_17 * 4 + 2]), sc1_6);
                        ow_3[5] = _mul_e4m3x4_e2m1x4_64;
                        uint32_t _mul_e4m3x4_e2m1x4_65 = nvfp4_lo(__as_u32(q1[uu_17 * 4 + 3]), sc1_6);
                        ow_3[6] = _mul_e4m3x4_e2m1x4_65;
                        uint32_t _mul_e4m3x4_e2m1x4_66 = nvfp4_hi(__as_u32(q1[uu_17 * 4 + 3]), sc1_6);
                        ow_3[7] = _mul_e4m3x4_e2m1x4_66;
                        unsigned int drow_6 = dst_q_3 + (unsigned int)((c_17 >> 2) * 16384 + key_17 * 128);
                        int ch_6 = (c_17 & 3) * 2;
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow_6 + (unsigned int)((ch_6 ^ key_17 & 7) * 16)), "r"(ow_3[0]), "r"(ow_3[1]), "r"(ow_3[2]), "r"(ow_3[3]) : "memory");
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow_6 + (unsigned int)((ch_6 + 1 ^ key_17 & 7) * 16)), "r"(ow_3[4]), "r"(ow_3[5]), "r"(ow_3[6]), "r"(ow_3[7]) : "memory");
                    }
                    if (t5 + 3 + 2 < 16) {
                        unsigned int okm_11 = 0;
                        #pragma unroll
                        for (int uu_18 = 0; uu_18 < 4; uu_18++) {
                            int key_18 = (2 + (uu_18 >> 1)) * 32 + (j >> 2);
                            int c_18 = (uu_18 & 1) * 4 + (j & 3);
                            unsigned int sl_11 = slot_tab[(t5 + 3 + 2) * 128 + key_18];
                            bool ok_11 = sl_11 != 4294967295u;
                            unsigned int slc_11 = ((ok_11) ? sl_11 : 0);
                            unsigned int tok_11 = slc_11 & 63;
                            long long base_11 = (long long)(slc_11 >> 6) * 18432;
                            long long rb_11 = base_11 + (long long)(tok_11 * 128 + (unsigned int)(c_18 * 16));
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(reinterpret_cast<float*>(kv_cache + rb_11) + 0);
                                q1[uu_18 * 4 + 0] = _v4.x;
                                q1[uu_18 * 4 + 1] = _v4.y;
                                q1[uu_18 * 4 + 2] = _v4.z;
                                q1[uu_18 * 4 + 3] = _v4.w;
                            }
                            long long kb_11 = base_11 + (long long)(8192 + tok_11 * 16 + (unsigned int)((c_18 >> 1) * 4));
                            e1[uu_18] = *reinterpret_cast<unsigned int*>(kv_cache + kb_11);
                        }
                    }
                    unsigned int ow_3_1[8];
                    #pragma unroll
                    for (int uu_19 = 0; uu_19 < 4; uu_19++) {
                        int key_19 = (2 + (uu_19 >> 1)) * 32 + (j >> 2);
                        int c_19 = (uu_19 & 1) * 4 + (j & 3);
                        unsigned int info_7 = 0 >> (unsigned int)(4 * uu_19) & 15;
                        unsigned int s16_7 = 0;
                        s16_7 = e2[uu_19] >> (unsigned int)((c_19 & 1) * 16) & 65535;
                        Nvfp4Tab sc0_7, sc1_7;
                        nvfp4_tabs(s16_7, sc0_7, sc1_7);
                        uint32_t _mul_e4m3x4_e2m1x4_68 = nvfp4_lo(__as_u32(q2[uu_19 * 4]), sc0_7);
                        ow_3_1[0] = _mul_e4m3x4_e2m1x4_68;
                        uint32_t _mul_e4m3x4_e2m1x4_69 = nvfp4_hi(__as_u32(q2[uu_19 * 4]), sc0_7);
                        ow_3_1[1] = _mul_e4m3x4_e2m1x4_69;
                        uint32_t _mul_e4m3x4_e2m1x4_70 = nvfp4_lo(__as_u32(q2[uu_19 * 4 + 1]), sc0_7);
                        ow_3_1[2] = _mul_e4m3x4_e2m1x4_70;
                        uint32_t _mul_e4m3x4_e2m1x4_71 = nvfp4_hi(__as_u32(q2[uu_19 * 4 + 1]), sc0_7);
                        ow_3_1[3] = _mul_e4m3x4_e2m1x4_71;
                        uint32_t _mul_e4m3x4_e2m1x4_72 = nvfp4_lo(__as_u32(q2[uu_19 * 4 + 2]), sc1_7);
                        ow_3_1[4] = _mul_e4m3x4_e2m1x4_72;
                        uint32_t _mul_e4m3x4_e2m1x4_73 = nvfp4_hi(__as_u32(q2[uu_19 * 4 + 2]), sc1_7);
                        ow_3_1[5] = _mul_e4m3x4_e2m1x4_73;
                        uint32_t _mul_e4m3x4_e2m1x4_74 = nvfp4_lo(__as_u32(q2[uu_19 * 4 + 3]), sc1_7);
                        ow_3_1[6] = _mul_e4m3x4_e2m1x4_74;
                        uint32_t _mul_e4m3x4_e2m1x4_75 = nvfp4_hi(__as_u32(q2[uu_19 * 4 + 3]), sc1_7);
                        ow_3_1[7] = _mul_e4m3x4_e2m1x4_75;
                        unsigned int drow_7 = dst_q_3 + (unsigned int)((c_19 >> 2) * 16384 + key_19 * 128);
                        int ch_7 = (c_19 & 3) * 2;
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow_7 + (unsigned int)((ch_7 ^ key_19 & 7) * 16)), "r"(ow_3_1[0]), "r"(ow_3_1[1]), "r"(ow_3_1[2]), "r"(ow_3_1[3]) : "memory");
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow_7 + (unsigned int)((ch_7 + 1 ^ key_19 & 7) * 16)), "r"(ow_3_1[4]), "r"(ow_3_1[5]), "r"(ow_3_1[6]), "r"(ow_3_1[7]) : "memory");
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        mbarrier_arrive(k_full_addr + ((int)((unsigned int)(t5 + 3) % 2)) * 8);
                    }
                }
                if (t5 + 4 < 16) {
                    if (t5 + 4 + 2 < 16) {
                        unsigned int okm_12 = 0;
                        #pragma unroll
                        for (int uu_20 = 0; uu_20 < 4; uu_20++) {
                            int key_20 = (uu_20 >> 1) * 32 + (j >> 2);
                            int c_20 = (uu_20 & 1) * 4 + (j & 3);
                            unsigned int sl_12 = slot_tab[(t5 + 4 + 2) * 128 + key_20];
                            bool ok_12 = sl_12 != 4294967295u;
                            unsigned int slc_12 = ((ok_12) ? sl_12 : 0);
                            unsigned int tok_12 = slc_12 & 63;
                            long long base_12 = (long long)(slc_12 >> 6) * 18432;
                            long long rb_12 = base_12 + (long long)(tok_12 * 128 + (unsigned int)(c_20 * 16));
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(reinterpret_cast<float*>(kv_cache + rb_12) + 0);
                                q2[uu_20 * 4 + 0] = _v4.x;
                                q2[uu_20 * 4 + 1] = _v4.y;
                                q2[uu_20 * 4 + 2] = _v4.z;
                                q2[uu_20 * 4 + 3] = _v4.w;
                            }
                            long long kb_12 = base_12 + (long long)(8192 + tok_12 * 16 + (unsigned int)((c_20 >> 1) * 4));
                            e2[uu_20] = *reinterpret_cast<unsigned int*>(kv_cache + kb_12);
                        }
                    }
                    int _stage_k_empty_4 = (int)((unsigned int)(t5 + 4) % 2);
                    int _parity_k_empty_4 = (int)((unsigned int)(t5 + 4) / 2 % 2) ^ 1;
                    mbarrier_wait(k_empty_addr + (_stage_k_empty_4) * 8, _parity_k_empty_4);
                    unsigned int dst_q_4 = k_s_addr + (unsigned int)((t5 + 4) % 2 * 32768);
                    unsigned int ow_4[8];
                    #pragma unroll
                    for (int uu_21 = 0; uu_21 < 4; uu_21++) {
                        int key_21 = (uu_21 >> 1) * 32 + (j >> 2);
                        int c_21 = (uu_21 & 1) * 4 + (j & 3);
                        unsigned int info_8 = 0 >> (unsigned int)(4 * uu_21) & 15;
                        unsigned int s16_8 = 0;
                        s16_8 = e3[uu_21] >> (unsigned int)((c_21 & 1) * 16) & 65535;
                        Nvfp4Tab sc0_8, sc1_8;
                        nvfp4_tabs(s16_8, sc0_8, sc1_8);
                        uint32_t _mul_e4m3x4_e2m1x4_77 = nvfp4_lo(__as_u32(q3[uu_21 * 4]), sc0_8);
                        ow_4[0] = _mul_e4m3x4_e2m1x4_77;
                        uint32_t _mul_e4m3x4_e2m1x4_78 = nvfp4_hi(__as_u32(q3[uu_21 * 4]), sc0_8);
                        ow_4[1] = _mul_e4m3x4_e2m1x4_78;
                        uint32_t _mul_e4m3x4_e2m1x4_79 = nvfp4_lo(__as_u32(q3[uu_21 * 4 + 1]), sc0_8);
                        ow_4[2] = _mul_e4m3x4_e2m1x4_79;
                        uint32_t _mul_e4m3x4_e2m1x4_80 = nvfp4_hi(__as_u32(q3[uu_21 * 4 + 1]), sc0_8);
                        ow_4[3] = _mul_e4m3x4_e2m1x4_80;
                        uint32_t _mul_e4m3x4_e2m1x4_81 = nvfp4_lo(__as_u32(q3[uu_21 * 4 + 2]), sc1_8);
                        ow_4[4] = _mul_e4m3x4_e2m1x4_81;
                        uint32_t _mul_e4m3x4_e2m1x4_82 = nvfp4_hi(__as_u32(q3[uu_21 * 4 + 2]), sc1_8);
                        ow_4[5] = _mul_e4m3x4_e2m1x4_82;
                        uint32_t _mul_e4m3x4_e2m1x4_83 = nvfp4_lo(__as_u32(q3[uu_21 * 4 + 3]), sc1_8);
                        ow_4[6] = _mul_e4m3x4_e2m1x4_83;
                        uint32_t _mul_e4m3x4_e2m1x4_84 = nvfp4_hi(__as_u32(q3[uu_21 * 4 + 3]), sc1_8);
                        ow_4[7] = _mul_e4m3x4_e2m1x4_84;
                        unsigned int drow_8 = dst_q_4 + (unsigned int)((c_21 >> 2) * 16384 + key_21 * 128);
                        int ch_8 = (c_21 & 3) * 2;
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow_8 + (unsigned int)((ch_8 ^ key_21 & 7) * 16)), "r"(ow_4[0]), "r"(ow_4[1]), "r"(ow_4[2]), "r"(ow_4[3]) : "memory");
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow_8 + (unsigned int)((ch_8 + 1 ^ key_21 & 7) * 16)), "r"(ow_4[4]), "r"(ow_4[5]), "r"(ow_4[6]), "r"(ow_4[7]) : "memory");
                    }
                    if (t5 + 4 + 2 < 16) {
                        unsigned int okm_13 = 0;
                        #pragma unroll
                        for (int uu_22 = 0; uu_22 < 4; uu_22++) {
                            int key_22 = (2 + (uu_22 >> 1)) * 32 + (j >> 2);
                            int c_22 = (uu_22 & 1) * 4 + (j & 3);
                            unsigned int sl_13 = slot_tab[(t5 + 4 + 2) * 128 + key_22];
                            bool ok_13 = sl_13 != 4294967295u;
                            unsigned int slc_13 = ((ok_13) ? sl_13 : 0);
                            unsigned int tok_13 = slc_13 & 63;
                            long long base_13 = (long long)(slc_13 >> 6) * 18432;
                            long long rb_13 = base_13 + (long long)(tok_13 * 128 + (unsigned int)(c_22 * 16));
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(reinterpret_cast<float*>(kv_cache + rb_13) + 0);
                                q3[uu_22 * 4 + 0] = _v4.x;
                                q3[uu_22 * 4 + 1] = _v4.y;
                                q3[uu_22 * 4 + 2] = _v4.z;
                                q3[uu_22 * 4 + 3] = _v4.w;
                            }
                            long long kb_13 = base_13 + (long long)(8192 + tok_13 * 16 + (unsigned int)((c_22 >> 1) * 4));
                            e3[uu_22] = *reinterpret_cast<unsigned int*>(kv_cache + kb_13);
                        }
                    }
                    unsigned int ow_4_1[8];
                    #pragma unroll
                    for (int uu_23 = 0; uu_23 < 4; uu_23++) {
                        int key_23 = (2 + (uu_23 >> 1)) * 32 + (j >> 2);
                        int c_23 = (uu_23 & 1) * 4 + (j & 3);
                        unsigned int info_9 = 0 >> (unsigned int)(4 * uu_23) & 15;
                        unsigned int s16_9 = 0;
                        s16_9 = e4[uu_23] >> (unsigned int)((c_23 & 1) * 16) & 65535;
                        Nvfp4Tab sc0_9, sc1_9;
                        nvfp4_tabs(s16_9, sc0_9, sc1_9);
                        uint32_t _mul_e4m3x4_e2m1x4_86 = nvfp4_lo(__as_u32(q4[uu_23 * 4]), sc0_9);
                        ow_4_1[0] = _mul_e4m3x4_e2m1x4_86;
                        uint32_t _mul_e4m3x4_e2m1x4_87 = nvfp4_hi(__as_u32(q4[uu_23 * 4]), sc0_9);
                        ow_4_1[1] = _mul_e4m3x4_e2m1x4_87;
                        uint32_t _mul_e4m3x4_e2m1x4_88 = nvfp4_lo(__as_u32(q4[uu_23 * 4 + 1]), sc0_9);
                        ow_4_1[2] = _mul_e4m3x4_e2m1x4_88;
                        uint32_t _mul_e4m3x4_e2m1x4_89 = nvfp4_hi(__as_u32(q4[uu_23 * 4 + 1]), sc0_9);
                        ow_4_1[3] = _mul_e4m3x4_e2m1x4_89;
                        uint32_t _mul_e4m3x4_e2m1x4_90 = nvfp4_lo(__as_u32(q4[uu_23 * 4 + 2]), sc1_9);
                        ow_4_1[4] = _mul_e4m3x4_e2m1x4_90;
                        uint32_t _mul_e4m3x4_e2m1x4_91 = nvfp4_hi(__as_u32(q4[uu_23 * 4 + 2]), sc1_9);
                        ow_4_1[5] = _mul_e4m3x4_e2m1x4_91;
                        uint32_t _mul_e4m3x4_e2m1x4_92 = nvfp4_lo(__as_u32(q4[uu_23 * 4 + 3]), sc1_9);
                        ow_4_1[6] = _mul_e4m3x4_e2m1x4_92;
                        uint32_t _mul_e4m3x4_e2m1x4_93 = nvfp4_hi(__as_u32(q4[uu_23 * 4 + 3]), sc1_9);
                        ow_4_1[7] = _mul_e4m3x4_e2m1x4_93;
                        unsigned int drow_9 = dst_q_4 + (unsigned int)((c_23 >> 2) * 16384 + key_23 * 128);
                        int ch_9 = (c_23 & 3) * 2;
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow_9 + (unsigned int)((ch_9 ^ key_23 & 7) * 16)), "r"(ow_4_1[0]), "r"(ow_4_1[1]), "r"(ow_4_1[2]), "r"(ow_4_1[3]) : "memory");
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow_9 + (unsigned int)((ch_9 + 1 ^ key_23 & 7) * 16)), "r"(ow_4_1[4]), "r"(ow_4_1[5]), "r"(ow_4_1[6]), "r"(ow_4_1[7]) : "memory");
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        mbarrier_arrive(k_full_addr + ((int)((unsigned int)(t5 + 4) % 2)) * 8);
                    }
                }
            }
        }
    }
    // ---- Role: vconv ----
    if (warp >= 10 && warp <= 13) {
        { // vconv_main
            int j_1 = tid - 320;
            int row_2 = blockIdx.x;
            int rank_2 = blockIdx.x - row_2;
            int req_1 = row_2 / rows;
            long long pos_base_1 = (long long)row_2 * 2048 + (long long)(rank_2 * 2048);
            long long bt_base_1 = (long long)req_1 * (long long)table_width;
            int pos_r_2[8];
            #pragma unroll
            for (int it_2 = 0; it_2 < 8; it_2++) {
                int n0_1 = it_2 * 256 + 128 + j_1;
                int nc_1 = ((n0_1 < 2048) ? n0_1 : 2047);
                pos_r_2[it_2] = positions[pos_base_1 + (long long)nc_1];
            }
            #pragma unroll 1
            for (int li_1 = 128 + j_1; li_1 < table_width + 31 >> 5; li_1 += 256) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"((uint64_t)(block_table + (bt_base_1 + (long long)(li_1 * 32)))));
            }
            #pragma unroll
            for (int it_3 = 0; it_3 < 8; it_3++) {
                int n1_1 = it_3 * 256 + 128 + j_1;
                int p_1 = pos_r_2[it_3];
                int pc_1 = ((p_1 >= 0) ? p_1 : 0);
                int page_1 = block_table[bt_base_1 + (long long)(pc_1 >> 6)];
                if (n1_1 < 2048) {
                    slot_tab[n1_1] = ((p_1 >= 0) ? (unsigned int)page_1 * 64 + (unsigned int)(pc_1 & 63) : 4294967295u);
                }
            }
            asm volatile("barrier.sync 4, 256;" ::: "memory");
            float r0[16];
            float r1[16];
            float r2[16];
            float r3[16];
            unsigned int w0[8];
            unsigned int w1[8];
            unsigned int w2[8];
            unsigned int w3[8];
            unsigned int okm_14 = 0;
            #pragma unroll
            for (int uu_24 = 0; uu_24 < 4; uu_24++) {
                int key_24 = (uu_24 >> 1) * 32 + (j_1 >> 2);
                int c_24 = (uu_24 & 1) * 4 + (j_1 & 3);
                unsigned int sl_14 = slot_tab[key_24];
                bool ok_14 = sl_14 != 4294967295u;
                unsigned int slc_14 = ((ok_14) ? sl_14 : 0);
                unsigned int tok_14 = slc_14 & 63;
                long long base_14 = (long long)(slc_14 >> 6) * 18432;
                long long rb_14 = base_14 + (long long)(tok_14 * 128 + (unsigned int)(9216 + c_24 * 16));
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(reinterpret_cast<float*>(kv_cache + rb_14) + 0);
                    r0[uu_24 * 4 + 0] = _v4.x;
                    r0[uu_24 * 4 + 1] = _v4.y;
                    r0[uu_24 * 4 + 2] = _v4.z;
                    r0[uu_24 * 4 + 3] = _v4.w;
                }
                long long vb = base_14 + (long long)(17408 + (tok_14 >> 2) * 64 + (unsigned int)((c_24 >> 1) * 16 + (c_24 & 1) * 8));
                unsigned int* vp = reinterpret_cast<unsigned int*>(kv_cache + vb);
                w0[2 * uu_24] = vp[0];
                w0[2 * uu_24 + 1] = vp[1];
                okm_14 = okm_14 | (tok_14 & 3) << (unsigned int)(4 * uu_24) | ((ok_14) ? 8 << (unsigned int)(4 * uu_24) : 0);
            }
            unsigned int ok0 = okm_14;
            unsigned int okm_0 = 0;
            #pragma unroll
            for (int uu_25 = 0; uu_25 < 4; uu_25++) {
                int key_25 = (2 + (uu_25 >> 1)) * 32 + (j_1 >> 2);
                int c_25 = (uu_25 & 1) * 4 + (j_1 & 3);
                unsigned int sl_15 = slot_tab[key_25];
                bool ok_15 = sl_15 != 4294967295u;
                unsigned int slc_15 = ((ok_15) ? sl_15 : 0);
                unsigned int tok_15 = slc_15 & 63;
                long long base_15 = (long long)(slc_15 >> 6) * 18432;
                long long rb_15 = base_15 + (long long)(tok_15 * 128 + (unsigned int)(9216 + c_25 * 16));
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(reinterpret_cast<float*>(kv_cache + rb_15) + 0);
                    r1[uu_25 * 4 + 0] = _v4.x;
                    r1[uu_25 * 4 + 1] = _v4.y;
                    r1[uu_25 * 4 + 2] = _v4.z;
                    r1[uu_25 * 4 + 3] = _v4.w;
                }
                long long vb_1 = base_15 + (long long)(17408 + (tok_15 >> 2) * 64 + (unsigned int)((c_25 >> 1) * 16 + (c_25 & 1) * 8));
                unsigned int* vp_1 = reinterpret_cast<unsigned int*>(kv_cache + vb_1);
                w1[2 * uu_25] = vp_1[0];
                w1[2 * uu_25 + 1] = vp_1[1];
                okm_0 = okm_0 | (tok_15 & 3) << (unsigned int)(4 * uu_25) | ((ok_15) ? 8 << (unsigned int)(4 * uu_25) : 0);
            }
            unsigned int ok1 = okm_0;
            unsigned int ok2 = 0;
            unsigned int ok3 = 0;
            {
                unsigned int okm_1_1 = 0;
                #pragma unroll
                for (int uu_26 = 0; uu_26 < 4; uu_26++) {
                    int key_26 = (uu_26 >> 1) * 32 + (j_1 >> 2);
                    int c_26 = (uu_26 & 1) * 4 + (j_1 & 3);
                    unsigned int sl_16 = slot_tab[128 + key_26];
                    bool ok_16 = sl_16 != 4294967295u;
                    unsigned int slc_16 = ((ok_16) ? sl_16 : 0);
                    unsigned int tok_16 = slc_16 & 63;
                    long long base_16 = (long long)(slc_16 >> 6) * 18432;
                    long long rb_16 = base_16 + (long long)(tok_16 * 128 + (unsigned int)(9216 + c_26 * 16));
                    {
                        float4 _v4 = *reinterpret_cast<const float4*>(reinterpret_cast<float*>(kv_cache + rb_16) + 0);
                        r2[uu_26 * 4 + 0] = _v4.x;
                        r2[uu_26 * 4 + 1] = _v4.y;
                        r2[uu_26 * 4 + 2] = _v4.z;
                        r2[uu_26 * 4 + 3] = _v4.w;
                    }
                    long long vb_2 = base_16 + (long long)(17408 + (tok_16 >> 2) * 64 + (unsigned int)((c_26 >> 1) * 16 + (c_26 & 1) * 8));
                    unsigned int* vp_2 = reinterpret_cast<unsigned int*>(kv_cache + vb_2);
                    w2[2 * uu_26] = vp_2[0];
                    w2[2 * uu_26 + 1] = vp_2[1];
                    okm_1_1 = okm_1_1 | (tok_16 & 3) << (unsigned int)(4 * uu_26) | ((ok_16) ? 8 << (unsigned int)(4 * uu_26) : 0);
                }
                ok2 = okm_1_1;
            }
            #pragma unroll 1
            for (int t2 = 0; t2 < 16; t2 += 2) {
                if (t2 + 1 < 16) {
                    unsigned int okm_2_1 = 0;
                    #pragma unroll
                    for (int uu_27 = 0; uu_27 < 4; uu_27++) {
                        int key_27 = (2 + (uu_27 >> 1)) * 32 + (j_1 >> 2);
                        int c_27 = (uu_27 & 1) * 4 + (j_1 & 3);
                        unsigned int sl_17 = slot_tab[(t2 + 1) * 128 + key_27];
                        bool ok_17 = sl_17 != 4294967295u;
                        unsigned int slc_17 = ((ok_17) ? sl_17 : 0);
                        unsigned int tok_17 = slc_17 & 63;
                        long long base_17 = (long long)(slc_17 >> 6) * 18432;
                        long long rb_17 = base_17 + (long long)(tok_17 * 128 + (unsigned int)(9216 + c_27 * 16));
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(reinterpret_cast<float*>(kv_cache + rb_17) + 0);
                            r3[uu_27 * 4 + 0] = _v4.x;
                            r3[uu_27 * 4 + 1] = _v4.y;
                            r3[uu_27 * 4 + 2] = _v4.z;
                            r3[uu_27 * 4 + 3] = _v4.w;
                        }
                        long long vb_3 = base_17 + (long long)(17408 + (tok_17 >> 2) * 64 + (unsigned int)((c_27 >> 1) * 16 + (c_27 & 1) * 8));
                        unsigned int* vp_3 = reinterpret_cast<unsigned int*>(kv_cache + vb_3);
                        w3[2 * uu_27] = vp_3[0];
                        w3[2 * uu_27 + 1] = vp_3[1];
                        okm_2_1 = okm_2_1 | (tok_17 & 3) << (unsigned int)(4 * uu_27) | ((ok_17) ? 8 << (unsigned int)(4 * uu_27) : 0);
                    }
                    ok3 = okm_2_1;
                }
                int _stage_v_empty = (int)((unsigned int)t2 % 2);
                int _parity_v_empty = (int)((unsigned int)t2 / 2 % 2) ^ 1;
                mbarrier_wait(v_empty_addr + (_stage_v_empty) * 8, _parity_v_empty);
                unsigned int dst_e = v_s_addr + (unsigned int)(t2 % 2 * 32768);
                unsigned int ow_5[8];
                #pragma unroll
                for (int uu_28 = 0; uu_28 < 4; uu_28++) {
                    int key_28 = (uu_28 >> 1) * 32 + (j_1 >> 2);
                    int c_28 = (uu_28 & 1) * 4 + (j_1 & 3);
                    unsigned int info_10 = ok0 >> (unsigned int)(4 * uu_28) & 15;
                    unsigned int s16_10 = 0;
                    unsigned int vsel = info_10 & 3;
                    uint32_t _prmt_4;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_4) : "r"(w0[2 * uu_28]), "r"(w0[2 * uu_28 + 1]), "r"(vsel | vsel + 4 << 4));
                    s16_10 = _prmt_4 & 65535;
                    s16_10 = (((info_10 & 8) != 0) ? s16_10 : 0);
                    Nvfp4Tab sc0_10, sc1_10;
                    nvfp4_tabs(s16_10, sc0_10, sc1_10);
                    uint32_t _mul_e4m3x4_e2m1x4_5_1 = nvfp4_lo(__as_u32(r0[uu_28 * 4]), sc0_10);
                    ow_5[0] = _mul_e4m3x4_e2m1x4_5_1;
                    uint32_t _mul_e4m3x4_e2m1x4_6_1 = nvfp4_hi(__as_u32(r0[uu_28 * 4]), sc0_10);
                    ow_5[1] = _mul_e4m3x4_e2m1x4_6_1;
                    uint32_t _mul_e4m3x4_e2m1x4_7_1 = nvfp4_lo(__as_u32(r0[uu_28 * 4 + 1]), sc0_10);
                    ow_5[2] = _mul_e4m3x4_e2m1x4_7_1;
                    uint32_t _mul_e4m3x4_e2m1x4_8_1 = nvfp4_hi(__as_u32(r0[uu_28 * 4 + 1]), sc0_10);
                    ow_5[3] = _mul_e4m3x4_e2m1x4_8_1;
                    uint32_t _mul_e4m3x4_e2m1x4_9_1 = nvfp4_lo(__as_u32(r0[uu_28 * 4 + 2]), sc1_10);
                    ow_5[4] = _mul_e4m3x4_e2m1x4_9_1;
                    uint32_t _mul_e4m3x4_e2m1x4_10_1 = nvfp4_hi(__as_u32(r0[uu_28 * 4 + 2]), sc1_10);
                    ow_5[5] = _mul_e4m3x4_e2m1x4_10_1;
                    uint32_t _mul_e4m3x4_e2m1x4_11_1 = nvfp4_lo(__as_u32(r0[uu_28 * 4 + 3]), sc1_10);
                    ow_5[6] = _mul_e4m3x4_e2m1x4_11_1;
                    uint32_t _mul_e4m3x4_e2m1x4_12_1 = nvfp4_hi(__as_u32(r0[uu_28 * 4 + 3]), sc1_10);
                    ow_5[7] = _mul_e4m3x4_e2m1x4_12_1;
                    unsigned int drow_10 = dst_e + (unsigned int)((c_28 >> 2) * 16384 + key_28 * 128);
                    int ch_10 = (c_28 & 3) * 2;
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow_10 + (unsigned int)((ch_10 ^ key_28 & 7) * 16)), "r"(ow_5[0]), "r"(ow_5[1]), "r"(ow_5[2]), "r"(ow_5[3]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow_10 + (unsigned int)((ch_10 + 1 ^ key_28 & 7) * 16)), "r"(ow_5[4]), "r"(ow_5[5]), "r"(ow_5[6]), "r"(ow_5[7]) : "memory");
                }
                if (t2 + 2 < 16) {
                    unsigned int okm_3_1 = 0;
                    #pragma unroll
                    for (int uu_29 = 0; uu_29 < 4; uu_29++) {
                        int key_29 = (uu_29 >> 1) * 32 + (j_1 >> 2);
                        int c_29 = (uu_29 & 1) * 4 + (j_1 & 3);
                        unsigned int sl_18 = slot_tab[(t2 + 2) * 128 + key_29];
                        bool ok_18 = sl_18 != 4294967295u;
                        unsigned int slc_18 = ((ok_18) ? sl_18 : 0);
                        unsigned int tok_18 = slc_18 & 63;
                        long long base_18 = (long long)(slc_18 >> 6) * 18432;
                        long long rb_18 = base_18 + (long long)(tok_18 * 128 + (unsigned int)(9216 + c_29 * 16));
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(reinterpret_cast<float*>(kv_cache + rb_18) + 0);
                            r0[uu_29 * 4 + 0] = _v4.x;
                            r0[uu_29 * 4 + 1] = _v4.y;
                            r0[uu_29 * 4 + 2] = _v4.z;
                            r0[uu_29 * 4 + 3] = _v4.w;
                        }
                        long long vb_4 = base_18 + (long long)(17408 + (tok_18 >> 2) * 64 + (unsigned int)((c_29 >> 1) * 16 + (c_29 & 1) * 8));
                        unsigned int* vp_4 = reinterpret_cast<unsigned int*>(kv_cache + vb_4);
                        w0[2 * uu_29] = vp_4[0];
                        w0[2 * uu_29 + 1] = vp_4[1];
                        okm_3_1 = okm_3_1 | (tok_18 & 3) << (unsigned int)(4 * uu_29) | ((ok_18) ? 8 << (unsigned int)(4 * uu_29) : 0);
                    }
                    ok0 = okm_3_1;
                }
                unsigned int ow_5_1[8];
                #pragma unroll
                for (int uu_30 = 0; uu_30 < 4; uu_30++) {
                    int key_30 = (2 + (uu_30 >> 1)) * 32 + (j_1 >> 2);
                    int c_30 = (uu_30 & 1) * 4 + (j_1 & 3);
                    unsigned int info_11 = ok1 >> (unsigned int)(4 * uu_30) & 15;
                    unsigned int s16_11 = 0;
                    unsigned int vsel_1 = info_11 & 3;
                    uint32_t _prmt_14;
                    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_14) : "r"(w1[2 * uu_30]), "r"(w1[2 * uu_30 + 1]), "r"(vsel_1 | vsel_1 + 4 << 4));
                    s16_11 = _prmt_14 & 65535;
                    s16_11 = (((info_11 & 8) != 0) ? s16_11 : 0);
                    Nvfp4Tab sc0_11, sc1_11;
                    nvfp4_tabs(s16_11, sc0_11, sc1_11);
                    uint32_t _mul_e4m3x4_e2m1x4_15_1 = nvfp4_lo(__as_u32(r1[uu_30 * 4]), sc0_11);
                    ow_5_1[0] = _mul_e4m3x4_e2m1x4_15_1;
                    uint32_t _mul_e4m3x4_e2m1x4_16_1 = nvfp4_hi(__as_u32(r1[uu_30 * 4]), sc0_11);
                    ow_5_1[1] = _mul_e4m3x4_e2m1x4_16_1;
                    uint32_t _mul_e4m3x4_e2m1x4_17_1 = nvfp4_lo(__as_u32(r1[uu_30 * 4 + 1]), sc0_11);
                    ow_5_1[2] = _mul_e4m3x4_e2m1x4_17_1;
                    uint32_t _mul_e4m3x4_e2m1x4_18_1 = nvfp4_hi(__as_u32(r1[uu_30 * 4 + 1]), sc0_11);
                    ow_5_1[3] = _mul_e4m3x4_e2m1x4_18_1;
                    uint32_t _mul_e4m3x4_e2m1x4_19_1 = nvfp4_lo(__as_u32(r1[uu_30 * 4 + 2]), sc1_11);
                    ow_5_1[4] = _mul_e4m3x4_e2m1x4_19_1;
                    uint32_t _mul_e4m3x4_e2m1x4_20_1 = nvfp4_hi(__as_u32(r1[uu_30 * 4 + 2]), sc1_11);
                    ow_5_1[5] = _mul_e4m3x4_e2m1x4_20_1;
                    uint32_t _mul_e4m3x4_e2m1x4_21_1 = nvfp4_lo(__as_u32(r1[uu_30 * 4 + 3]), sc1_11);
                    ow_5_1[6] = _mul_e4m3x4_e2m1x4_21_1;
                    uint32_t _mul_e4m3x4_e2m1x4_22 = nvfp4_hi(__as_u32(r1[uu_30 * 4 + 3]), sc1_11);
                    ow_5_1[7] = _mul_e4m3x4_e2m1x4_22;
                    unsigned int drow_11 = dst_e + (unsigned int)((c_30 >> 2) * 16384 + key_30 * 128);
                    int ch_11 = (c_30 & 3) * 2;
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow_11 + (unsigned int)((ch_11 ^ key_30 & 7) * 16)), "r"(ow_5_1[0]), "r"(ow_5_1[1]), "r"(ow_5_1[2]), "r"(ow_5_1[3]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow_11 + (unsigned int)((ch_11 + 1 ^ key_30 & 7) * 16)), "r"(ow_5_1[4]), "r"(ow_5_1[5]), "r"(ow_5_1[6]), "r"(ow_5_1[7]) : "memory");
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (elect_sync()) {
                    mbarrier_arrive(v_full_addr + ((int)((unsigned int)t2 % 2)) * 8);
                }
                if (t2 + 2 < 16) {
                    unsigned int okm_4_1 = 0;
                    #pragma unroll
                    for (int uu_31 = 0; uu_31 < 4; uu_31++) {
                        int key_31 = (2 + (uu_31 >> 1)) * 32 + (j_1 >> 2);
                        int c_31 = (uu_31 & 1) * 4 + (j_1 & 3);
                        unsigned int sl_19 = slot_tab[(t2 + 2) * 128 + key_31];
                        bool ok_19 = sl_19 != 4294967295u;
                        unsigned int slc_19 = ((ok_19) ? sl_19 : 0);
                        unsigned int tok_19 = slc_19 & 63;
                        long long base_19 = (long long)(slc_19 >> 6) * 18432;
                        long long rb_19 = base_19 + (long long)(tok_19 * 128 + (unsigned int)(9216 + c_31 * 16));
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(reinterpret_cast<float*>(kv_cache + rb_19) + 0);
                            r1[uu_31 * 4 + 0] = _v4.x;
                            r1[uu_31 * 4 + 1] = _v4.y;
                            r1[uu_31 * 4 + 2] = _v4.z;
                            r1[uu_31 * 4 + 3] = _v4.w;
                        }
                        long long vb_5 = base_19 + (long long)(17408 + (tok_19 >> 2) * 64 + (unsigned int)((c_31 >> 1) * 16 + (c_31 & 1) * 8));
                        unsigned int* vp_5 = reinterpret_cast<unsigned int*>(kv_cache + vb_5);
                        w1[2 * uu_31] = vp_5[0];
                        w1[2 * uu_31 + 1] = vp_5[1];
                        okm_4_1 = okm_4_1 | (tok_19 & 3) << (unsigned int)(4 * uu_31) | ((ok_19) ? 8 << (unsigned int)(4 * uu_31) : 0);
                    }
                    ok1 = okm_4_1;
                }
                if (t2 + 1 < 16) {
                    int _stage_v_empty_1 = (int)((unsigned int)(t2 + 1) % 2);
                    int _parity_v_empty_1 = (int)((unsigned int)(t2 + 1) / 2 % 2) ^ 1;
                    mbarrier_wait(v_empty_addr + (_stage_v_empty_1) * 8, _parity_v_empty_1);
                    unsigned int dst_o = v_s_addr + (unsigned int)((t2 + 1) % 2 * 32768);
                    unsigned int ow_6[8];
                    #pragma unroll
                    for (int uu_32 = 0; uu_32 < 4; uu_32++) {
                        int key_32 = (uu_32 >> 1) * 32 + (j_1 >> 2);
                        int c_32 = (uu_32 & 1) * 4 + (j_1 & 3);
                        unsigned int info_12 = ok2 >> (unsigned int)(4 * uu_32) & 15;
                        unsigned int s16_12 = 0;
                        unsigned int vsel_2 = info_12 & 3;
                        uint32_t _prmt_24;
                        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_24) : "r"(w2[2 * uu_32]), "r"(w2[2 * uu_32 + 1]), "r"(vsel_2 | vsel_2 + 4 << 4));
                        s16_12 = _prmt_24 & 65535;
                        s16_12 = (((info_12 & 8) != 0) ? s16_12 : 0);
                        Nvfp4Tab sc0_12, sc1_12;
                        nvfp4_tabs(s16_12, sc0_12, sc1_12);
                        uint32_t _mul_e4m3x4_e2m1x4_25_1 = nvfp4_lo(__as_u32(r2[uu_32 * 4]), sc0_12);
                        ow_6[0] = _mul_e4m3x4_e2m1x4_25_1;
                        uint32_t _mul_e4m3x4_e2m1x4_26_1 = nvfp4_hi(__as_u32(r2[uu_32 * 4]), sc0_12);
                        ow_6[1] = _mul_e4m3x4_e2m1x4_26_1;
                        uint32_t _mul_e4m3x4_e2m1x4_27_1 = nvfp4_lo(__as_u32(r2[uu_32 * 4 + 1]), sc0_12);
                        ow_6[2] = _mul_e4m3x4_e2m1x4_27_1;
                        uint32_t _mul_e4m3x4_e2m1x4_28_1 = nvfp4_hi(__as_u32(r2[uu_32 * 4 + 1]), sc0_12);
                        ow_6[3] = _mul_e4m3x4_e2m1x4_28_1;
                        uint32_t _mul_e4m3x4_e2m1x4_29_1 = nvfp4_lo(__as_u32(r2[uu_32 * 4 + 2]), sc1_12);
                        ow_6[4] = _mul_e4m3x4_e2m1x4_29_1;
                        uint32_t _mul_e4m3x4_e2m1x4_30_1 = nvfp4_hi(__as_u32(r2[uu_32 * 4 + 2]), sc1_12);
                        ow_6[5] = _mul_e4m3x4_e2m1x4_30_1;
                        uint32_t _mul_e4m3x4_e2m1x4_31 = nvfp4_lo(__as_u32(r2[uu_32 * 4 + 3]), sc1_12);
                        ow_6[6] = _mul_e4m3x4_e2m1x4_31;
                        uint32_t _mul_e4m3x4_e2m1x4_32_1 = nvfp4_hi(__as_u32(r2[uu_32 * 4 + 3]), sc1_12);
                        ow_6[7] = _mul_e4m3x4_e2m1x4_32_1;
                        unsigned int drow_12 = dst_o + (unsigned int)((c_32 >> 2) * 16384 + key_32 * 128);
                        int ch_12 = (c_32 & 3) * 2;
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow_12 + (unsigned int)((ch_12 ^ key_32 & 7) * 16)), "r"(ow_6[0]), "r"(ow_6[1]), "r"(ow_6[2]), "r"(ow_6[3]) : "memory");
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow_12 + (unsigned int)((ch_12 + 1 ^ key_32 & 7) * 16)), "r"(ow_6[4]), "r"(ow_6[5]), "r"(ow_6[6]), "r"(ow_6[7]) : "memory");
                    }
                    if (t2 + 3 < 16) {
                        unsigned int okm_5_1 = 0;
                        #pragma unroll
                        for (int uu_33 = 0; uu_33 < 4; uu_33++) {
                            int key_33 = (uu_33 >> 1) * 32 + (j_1 >> 2);
                            int c_33 = (uu_33 & 1) * 4 + (j_1 & 3);
                            unsigned int sl_20 = slot_tab[(t2 + 3) * 128 + key_33];
                            bool ok_20 = sl_20 != 4294967295u;
                            unsigned int slc_20 = ((ok_20) ? sl_20 : 0);
                            unsigned int tok_20 = slc_20 & 63;
                            long long base_20 = (long long)(slc_20 >> 6) * 18432;
                            long long rb_20 = base_20 + (long long)(tok_20 * 128 + (unsigned int)(9216 + c_33 * 16));
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(reinterpret_cast<float*>(kv_cache + rb_20) + 0);
                                r2[uu_33 * 4 + 0] = _v4.x;
                                r2[uu_33 * 4 + 1] = _v4.y;
                                r2[uu_33 * 4 + 2] = _v4.z;
                                r2[uu_33 * 4 + 3] = _v4.w;
                            }
                            long long vb_6 = base_20 + (long long)(17408 + (tok_20 >> 2) * 64 + (unsigned int)((c_33 >> 1) * 16 + (c_33 & 1) * 8));
                            unsigned int* vp_6 = reinterpret_cast<unsigned int*>(kv_cache + vb_6);
                            w2[2 * uu_33] = vp_6[0];
                            w2[2 * uu_33 + 1] = vp_6[1];
                            okm_5_1 = okm_5_1 | (tok_20 & 3) << (unsigned int)(4 * uu_33) | ((ok_20) ? 8 << (unsigned int)(4 * uu_33) : 0);
                        }
                        ok2 = okm_5_1;
                    }
                    unsigned int ow_7[8];
                    #pragma unroll
                    for (int uu_34 = 0; uu_34 < 4; uu_34++) {
                        int key_34 = (2 + (uu_34 >> 1)) * 32 + (j_1 >> 2);
                        int c_34 = (uu_34 & 1) * 4 + (j_1 & 3);
                        unsigned int info_13 = ok3 >> (unsigned int)(4 * uu_34) & 15;
                        unsigned int s16_13 = 0;
                        unsigned int vsel_3 = info_13 & 3;
                        uint32_t _prmt_34;
                        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_34) : "r"(w3[2 * uu_34]), "r"(w3[2 * uu_34 + 1]), "r"(vsel_3 | vsel_3 + 4 << 4));
                        s16_13 = _prmt_34 & 65535;
                        s16_13 = (((info_13 & 8) != 0) ? s16_13 : 0);
                        Nvfp4Tab sc0_13, sc1_13;
                        nvfp4_tabs(s16_13, sc0_13, sc1_13);
                        uint32_t _mul_e4m3x4_e2m1x4_35_1 = nvfp4_lo(__as_u32(r3[uu_34 * 4]), sc0_13);
                        ow_7[0] = _mul_e4m3x4_e2m1x4_35_1;
                        uint32_t _mul_e4m3x4_e2m1x4_36_1 = nvfp4_hi(__as_u32(r3[uu_34 * 4]), sc0_13);
                        ow_7[1] = _mul_e4m3x4_e2m1x4_36_1;
                        uint32_t _mul_e4m3x4_e2m1x4_37_1 = nvfp4_lo(__as_u32(r3[uu_34 * 4 + 1]), sc0_13);
                        ow_7[2] = _mul_e4m3x4_e2m1x4_37_1;
                        uint32_t _mul_e4m3x4_e2m1x4_38_1 = nvfp4_hi(__as_u32(r3[uu_34 * 4 + 1]), sc0_13);
                        ow_7[3] = _mul_e4m3x4_e2m1x4_38_1;
                        uint32_t _mul_e4m3x4_e2m1x4_39_1 = nvfp4_lo(__as_u32(r3[uu_34 * 4 + 2]), sc1_13);
                        ow_7[4] = _mul_e4m3x4_e2m1x4_39_1;
                        uint32_t _mul_e4m3x4_e2m1x4_40 = nvfp4_hi(__as_u32(r3[uu_34 * 4 + 2]), sc1_13);
                        ow_7[5] = _mul_e4m3x4_e2m1x4_40;
                        uint32_t _mul_e4m3x4_e2m1x4_41_1 = nvfp4_lo(__as_u32(r3[uu_34 * 4 + 3]), sc1_13);
                        ow_7[6] = _mul_e4m3x4_e2m1x4_41_1;
                        uint32_t _mul_e4m3x4_e2m1x4_42_1 = nvfp4_hi(__as_u32(r3[uu_34 * 4 + 3]), sc1_13);
                        ow_7[7] = _mul_e4m3x4_e2m1x4_42_1;
                        unsigned int drow_13 = dst_o + (unsigned int)((c_34 >> 2) * 16384 + key_34 * 128);
                        int ch_13 = (c_34 & 3) * 2;
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow_13 + (unsigned int)((ch_13 ^ key_34 & 7) * 16)), "r"(ow_7[0]), "r"(ow_7[1]), "r"(ow_7[2]), "r"(ow_7[3]) : "memory");
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(drow_13 + (unsigned int)((ch_13 + 1 ^ key_34 & 7) * 16)), "r"(ow_7[4]), "r"(ow_7[5]), "r"(ow_7[6]), "r"(ow_7[7]) : "memory");
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        mbarrier_arrive(v_full_addr + ((int)((unsigned int)(t2 + 1) % 2)) * 8);
                    }
                }
            }
        }
    }

    // Cleanup
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads(); // barrier before TMEM dealloc

    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(256));
    }
}

} // extern "C"

