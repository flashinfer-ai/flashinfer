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
#define THREADS 256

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


__device__ __forceinline__ float mul_f32_rn_noftz(float a, float b) {
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

extern "C" {

__global__ __launch_bounds__(256) void
kernel_kf_cake_sdsa_convert(uint8_t* __restrict__ kv, int* __restrict__ block_table, unsigned int* __restrict__ kvws, int table_width)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;


    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // === Task calls (declaration order) ===
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    int cb = blockIdx.x;
    int b = cb / table_width;
    int j = cb - b * table_width;
    int page = max(block_table[b * table_width + j], 0);  // FlashInfer: -1 padding reads page 0
    uint8_t* pg = kv + ((long long)page * 18432);
    unsigned int* ws = kvws + ((long long)cb * 8192);
    unsigned int kd[8];
    unsigned int vd[8];
    unsigned int ksc[4];
    unsigned int vsc[4];
    unsigned int* pg32 = reinterpret_cast<unsigned int*>(pg);
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int g = tid + 256 * k;
        int t = g >> 4;
        int s = g & 15;
        {
            const uint2* _ivptr_0 = reinterpret_cast<const uint2*>(pg32 + t * 32 + s * 2);
            uint2 _ivld_0;
            _ivld_0 = *_ivptr_0;
            kd[2 * k + 0] = _ivld_0.x;
            kd[2 * k + 1] = _ivld_0.y;
        }
        {
            const uint2* _ivptr_1 = reinterpret_cast<const uint2*>(pg32 + 2304 + t * 32 + s * 2);
            uint2 _ivld_1;
            _ivld_1 = *_ivptr_1;
            vd[2 * k + 0] = _ivld_1.x;
            vd[2 * k + 1] = _ivld_1.y;
        }
        ksc[k] = (unsigned int)pg[8192 + t * 16 + s];
        vsc[k] = (unsigned int)pg[17408 + (t >> 2) * 64 + s * 4 + (t & 3)];
    }
    #pragma unroll
    for (int k_1 = 0; k_1 < 4; k_1++) {
        int g_1 = tid + 256 * k_1;
        int t_1 = g_1 >> 4;
        int s_1 = g_1 & 15;
        unsigned int o[8];
        unsigned int kt0 = 0;
        unsigned int kt1 = 0;
        uint32_t sf_bits = cvt_bf16x2_e4m3x2((uint16_t)ksc[k_1]);
        float sf = __uint_as_float(sf_bits << 16);
        float mags[8];
        mags[0] = mul_f32_rn_noftz(mul_f32_rn_noftz(0.0f, sf), 0.16666667f);
        mags[1] = mul_f32_rn_noftz(mul_f32_rn_noftz(0.5f, sf), 0.16666667f);
        mags[2] = mul_f32_rn_noftz(mul_f32_rn_noftz(1.0f, sf), 0.16666667f);
        mags[3] = mul_f32_rn_noftz(mul_f32_rn_noftz(1.5f, sf), 0.16666667f);
        mags[4] = mul_f32_rn_noftz(mul_f32_rn_noftz(2.0f, sf), 0.16666667f);
        mags[5] = mul_f32_rn_noftz(mul_f32_rn_noftz(3.0f, sf), 0.16666667f);
        mags[6] = mul_f32_rn_noftz(mul_f32_rn_noftz(4.0f, sf), 0.16666667f);
        mags[7] = mul_f32_rn_noftz(mul_f32_rn_noftz(6.0f, sf), 0.16666667f);
        uint16_t _cvt_satfinite_e4m3x2_f32_2;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_2) : "f"(mags[1]), "f"(mags[0]));
        uint16_t _cvt_satfinite_e4m3x2_f32_3;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_3) : "f"(mags[3]), "f"(mags[2]));
        kt0 = (unsigned int)_cvt_satfinite_e4m3x2_f32_2 | (unsigned int)_cvt_satfinite_e4m3x2_f32_3 << 16;
        uint16_t _cvt_satfinite_e4m3x2_f32_4;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_4) : "f"(mags[5]), "f"(mags[4]));
        uint16_t _cvt_satfinite_e4m3x2_f32_5;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_5) : "f"(mags[7]), "f"(mags[6]));
        kt1 = (unsigned int)_cvt_satfinite_e4m3x2_f32_4 | (unsigned int)_cvt_satfinite_e4m3x2_f32_5 << 16;
        unsigned int vt0 = 0;
        unsigned int vt1 = 0;
        uint32_t sf_bits_0 = cvt_bf16x2_e4m3x2((uint16_t)vsc[k_1]);
        float sf_0 = __uint_as_float(sf_bits_0 << 16);
        float mags_0[8];
        mags_0[0] = mul_f32_rn_noftz(mul_f32_rn_noftz(0.0f, sf_0), 0.16666667f);
        mags_0[1] = mul_f32_rn_noftz(mul_f32_rn_noftz(0.5f, sf_0), 0.16666667f);
        mags_0[2] = mul_f32_rn_noftz(mul_f32_rn_noftz(1.0f, sf_0), 0.16666667f);
        mags_0[3] = mul_f32_rn_noftz(mul_f32_rn_noftz(1.5f, sf_0), 0.16666667f);
        mags_0[4] = mul_f32_rn_noftz(mul_f32_rn_noftz(2.0f, sf_0), 0.16666667f);
        mags_0[5] = mul_f32_rn_noftz(mul_f32_rn_noftz(3.0f, sf_0), 0.16666667f);
        mags_0[6] = mul_f32_rn_noftz(mul_f32_rn_noftz(4.0f, sf_0), 0.16666667f);
        mags_0[7] = mul_f32_rn_noftz(mul_f32_rn_noftz(6.0f, sf_0), 0.16666667f);
        uint16_t _cvt_satfinite_e4m3x2_f32_6;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_6) : "f"(mags_0[1]), "f"(mags_0[0]));
        uint16_t _cvt_satfinite_e4m3x2_f32_7;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_7) : "f"(mags_0[3]), "f"(mags_0[2]));
        vt0 = (unsigned int)_cvt_satfinite_e4m3x2_f32_6 | (unsigned int)_cvt_satfinite_e4m3x2_f32_7 << 16;
        uint16_t _cvt_satfinite_e4m3x2_f32_8;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_8) : "f"(mags_0[5]), "f"(mags_0[4]));
        uint16_t _cvt_satfinite_e4m3x2_f32_9;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_9) : "f"(mags_0[7]), "f"(mags_0[6]));
        vt1 = (unsigned int)_cvt_satfinite_e4m3x2_f32_8 | (unsigned int)_cvt_satfinite_e4m3x2_f32_9 << 16;
        uint32_t _prmt_10;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_10) : "r"(kt0), "r"(kt1), "r"(kd[2 * k_1] & 65535 & 30583));
        uint32_t _prmt_11;
        asm("prmt.b32 %0, %1, %2, 0x4140;" : "=r"(_prmt_11) : "r"(kd[2 * k_1] & 65535), "r"(0));
        uint32_t _prmt_12;
        asm("prmt.b32 %0, %1, %2, 0x4140;" : "=r"(_prmt_12) : "r"(kd[2 * k_1] & 65535), "r"(0));
        o[0] = _prmt_10 | (_prmt_11 << 4 | _prmt_12 << 8) & 2155905152u;
        uint32_t _prmt_13;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_13) : "r"(kt0), "r"(kt1), "r"(kd[2 * k_1] >> 16 & 30583));
        uint32_t _prmt_14;
        asm("prmt.b32 %0, %1, %2, 0x4140;" : "=r"(_prmt_14) : "r"(kd[2 * k_1] >> 16), "r"(0));
        uint32_t _prmt_15;
        asm("prmt.b32 %0, %1, %2, 0x4140;" : "=r"(_prmt_15) : "r"(kd[2 * k_1] >> 16), "r"(0));
        o[1] = _prmt_13 | (_prmt_14 << 4 | _prmt_15 << 8) & 2155905152u;
        uint32_t _prmt_16;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_16) : "r"(kt0), "r"(kt1), "r"(kd[2 * k_1 + 1] & 65535 & 30583));
        uint32_t _prmt_17;
        asm("prmt.b32 %0, %1, %2, 0x4140;" : "=r"(_prmt_17) : "r"(kd[2 * k_1 + 1] & 65535), "r"(0));
        uint32_t _prmt_18;
        asm("prmt.b32 %0, %1, %2, 0x4140;" : "=r"(_prmt_18) : "r"(kd[2 * k_1 + 1] & 65535), "r"(0));
        o[2] = _prmt_16 | (_prmt_17 << 4 | _prmt_18 << 8) & 2155905152u;
        uint32_t _prmt_19;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_19) : "r"(kt0), "r"(kt1), "r"(kd[2 * k_1 + 1] >> 16 & 30583));
        uint32_t _prmt_20;
        asm("prmt.b32 %0, %1, %2, 0x4140;" : "=r"(_prmt_20) : "r"(kd[2 * k_1 + 1] >> 16), "r"(0));
        uint32_t _prmt_21;
        asm("prmt.b32 %0, %1, %2, 0x4140;" : "=r"(_prmt_21) : "r"(kd[2 * k_1 + 1] >> 16), "r"(0));
        o[3] = _prmt_19 | (_prmt_20 << 4 | _prmt_21 << 8) & 2155905152u;
        uint32_t _prmt_22;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_22) : "r"(vt0), "r"(vt1), "r"(vd[2 * k_1] & 65535 & 30583));
        uint32_t _prmt_23;
        asm("prmt.b32 %0, %1, %2, 0x4140;" : "=r"(_prmt_23) : "r"(vd[2 * k_1] & 65535), "r"(0));
        uint32_t _prmt_24;
        asm("prmt.b32 %0, %1, %2, 0x4140;" : "=r"(_prmt_24) : "r"(vd[2 * k_1] & 65535), "r"(0));
        o[4] = _prmt_22 | (_prmt_23 << 4 | _prmt_24 << 8) & 2155905152u;
        uint32_t _prmt_25;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_25) : "r"(vt0), "r"(vt1), "r"(vd[2 * k_1] >> 16 & 30583));
        uint32_t _prmt_26;
        asm("prmt.b32 %0, %1, %2, 0x4140;" : "=r"(_prmt_26) : "r"(vd[2 * k_1] >> 16), "r"(0));
        uint32_t _prmt_27;
        asm("prmt.b32 %0, %1, %2, 0x4140;" : "=r"(_prmt_27) : "r"(vd[2 * k_1] >> 16), "r"(0));
        o[5] = _prmt_25 | (_prmt_26 << 4 | _prmt_27 << 8) & 2155905152u;
        uint32_t _prmt_28;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_28) : "r"(vt0), "r"(vt1), "r"(vd[2 * k_1 + 1] & 65535 & 30583));
        uint32_t _prmt_29;
        asm("prmt.b32 %0, %1, %2, 0x4140;" : "=r"(_prmt_29) : "r"(vd[2 * k_1 + 1] & 65535), "r"(0));
        uint32_t _prmt_30;
        asm("prmt.b32 %0, %1, %2, 0x4140;" : "=r"(_prmt_30) : "r"(vd[2 * k_1 + 1] & 65535), "r"(0));
        o[6] = _prmt_28 | (_prmt_29 << 4 | _prmt_30 << 8) & 2155905152u;
        uint32_t _prmt_31;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_31) : "r"(vt0), "r"(vt1), "r"(vd[2 * k_1 + 1] >> 16 & 30583));
        uint32_t _prmt_32;
        asm("prmt.b32 %0, %1, %2, 0x4140;" : "=r"(_prmt_32) : "r"(vd[2 * k_1 + 1] >> 16), "r"(0));
        uint32_t _prmt_33;
        asm("prmt.b32 %0, %1, %2, 0x4140;" : "=r"(_prmt_33) : "r"(vd[2 * k_1 + 1] >> 16), "r"(0));
        o[7] = _prmt_31 | (_prmt_32 << 4 | _prmt_33 << 8) & 2155905152u;
        {
            auto _gst_34 = ws;
            __builtin_assume(__isGlobal(_gst_34));
            reinterpret_cast<int4*>(_gst_34 + (t_1 * 128 + s_1 * 4))[0] = reinterpret_cast<int4*>(o)[0];
        }
        {
            auto _gst_35 = ws;
            __builtin_assume(__isGlobal(_gst_35));
            reinterpret_cast<int4*>(_gst_35 + (t_1 * 128 + 64 + s_1 * 4))[0] = reinterpret_cast<int4*>(o + (4))[0];
        }
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

} // extern "C"

