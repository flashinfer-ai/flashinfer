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
#define SMEM_BM_OFF 0
#define SMEM_BM_STAGE_BYTES 65536
#define SMEM_BM_STRIDE 65536
#define SMEM_STG_OFF 0
#define SMEM_STG_STAGE_BYTES 66048
#define SMEM_STG_STRIDE 66048
#define SMEM_MBYTE_OFF 66048
#define SMEM_MBYTE_STAGE_BYTES 16512
#define SMEM_MBYTE_STRIDE 16512
#define SMEM_SCH_OFF 82560
#define SMEM_SCH_STAGE_BYTES 1032
#define SMEM_SCH_STRIDE 1032
#define SMEM_RED_OFF 83592
#define SMEM_RED_STAGE_BYTES 128
#define SMEM_RED_STRIDE 128
#define SMEM_TOTAL 83840
#define THREADS 512

#include <math_constants.h>

extern "C" {

__global__ __launch_bounds__(512) void
kernel_kf_cake_sdsa_union_h16(int* __restrict__ positions, unsigned int* __restrict__ ul, uint8_t* __restrict__ mb, int* __restrict__ nt_g, int rows, int Lp, const int* __restrict__ bt, int tw)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(128) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Kernel setup ops
    unsigned int* bm = reinterpret_cast<unsigned int*>(smem_raw + 0);
    const int bm_addr = smem + 0;
    unsigned int* stg = reinterpret_cast<unsigned int*>(smem_raw + 0);
    const int stg_addr = smem + 0;
    uint8_t* mbyte = reinterpret_cast<uint8_t*>(smem_raw + 66048);
    const int mbyte_addr = smem + 66048;
    unsigned int* sch = reinterpret_cast<unsigned int*>(smem_raw + 82560);
    const int sch_addr = smem + 82560;
    unsigned int* red = reinterpret_cast<unsigned int*>(smem_raw + 83592);
    const int red_addr = smem + 83592;

    // === Task calls (declaration order) ===
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    int tid_1 = tid;
    int lane_1 = lane;
    int wid = warp;
    int q = blockIdx.x;
    int qpr = (rows + 8 - 1) / 8;
    int b = q / qpr;
    int lrow0 = 8 * (q - b * qpr);
    int row0 = b * rows + lrow0;
    int nr = ((8) < (rows - lrow0) ? (8) : (rows - lrow0));
    int pos[32];
    if (0 < nr) {
        {
            const int4* _ivptr_0 = reinterpret_cast<const int4*>(positions + row0 * 2048 + 4 * tid_1);
            int4 _ivld_0;
            _ivld_0 = *_ivptr_0;
            pos[0 + 0] = _ivld_0.x;
            pos[0 + 1] = _ivld_0.y;
            pos[0 + 2] = _ivld_0.z;
            pos[0 + 3] = _ivld_0.w;
        }
    } else {
        pos[0] = -1;
        pos[1] = -1;
        pos[2] = -1;
        pos[3] = -1;
    }
    if (1 < nr) {
        {
            const int4* _ivptr_1 = reinterpret_cast<const int4*>(positions + (row0 + 1) * 2048 + 4 * tid_1);
            int4 _ivld_1;
            _ivld_1 = *_ivptr_1;
            pos[4 + 0] = _ivld_1.x;
            pos[4 + 1] = _ivld_1.y;
            pos[4 + 2] = _ivld_1.z;
            pos[4 + 3] = _ivld_1.w;
        }
    } else {
        pos[4] = -1;
        pos[5] = -1;
        pos[6] = -1;
        pos[7] = -1;
    }
    if (2 < nr) {
        {
            const int4* _ivptr_2 = reinterpret_cast<const int4*>(positions + (row0 + 2) * 2048 + 4 * tid_1);
            int4 _ivld_2;
            _ivld_2 = *_ivptr_2;
            pos[8 + 0] = _ivld_2.x;
            pos[8 + 1] = _ivld_2.y;
            pos[8 + 2] = _ivld_2.z;
            pos[8 + 3] = _ivld_2.w;
        }
    } else {
        pos[8] = -1;
        pos[9] = -1;
        pos[10] = -1;
        pos[11] = -1;
    }
    if (3 < nr) {
        {
            const int4* _ivptr_3 = reinterpret_cast<const int4*>(positions + (row0 + 3) * 2048 + 4 * tid_1);
            int4 _ivld_3;
            _ivld_3 = *_ivptr_3;
            pos[12 + 0] = _ivld_3.x;
            pos[12 + 1] = _ivld_3.y;
            pos[12 + 2] = _ivld_3.z;
            pos[12 + 3] = _ivld_3.w;
        }
    } else {
        pos[12] = -1;
        pos[13] = -1;
        pos[14] = -1;
        pos[15] = -1;
    }
    if (4 < nr) {
        {
            const int4* _ivptr_4 = reinterpret_cast<const int4*>(positions + (row0 + 4) * 2048 + 4 * tid_1);
            int4 _ivld_4;
            _ivld_4 = *_ivptr_4;
            pos[16 + 0] = _ivld_4.x;
            pos[16 + 1] = _ivld_4.y;
            pos[16 + 2] = _ivld_4.z;
            pos[16 + 3] = _ivld_4.w;
        }
    } else {
        pos[16] = -1;
        pos[17] = -1;
        pos[18] = -1;
        pos[19] = -1;
    }
    if (5 < nr) {
        {
            const int4* _ivptr_5 = reinterpret_cast<const int4*>(positions + (row0 + 5) * 2048 + 4 * tid_1);
            int4 _ivld_5;
            _ivld_5 = *_ivptr_5;
            pos[20 + 0] = _ivld_5.x;
            pos[20 + 1] = _ivld_5.y;
            pos[20 + 2] = _ivld_5.z;
            pos[20 + 3] = _ivld_5.w;
        }
    } else {
        pos[20] = -1;
        pos[21] = -1;
        pos[22] = -1;
        pos[23] = -1;
    }
    if (6 < nr) {
        {
            const int4* _ivptr_6 = reinterpret_cast<const int4*>(positions + (row0 + 6) * 2048 + 4 * tid_1);
            int4 _ivld_6;
            _ivld_6 = *_ivptr_6;
            pos[24 + 0] = _ivld_6.x;
            pos[24 + 1] = _ivld_6.y;
            pos[24 + 2] = _ivld_6.z;
            pos[24 + 3] = _ivld_6.w;
        }
    } else {
        pos[24] = -1;
        pos[25] = -1;
        pos[26] = -1;
        pos[27] = -1;
    }
    if (7 < nr) {
        {
            const int4* _ivptr_7 = reinterpret_cast<const int4*>(positions + (row0 + 7) * 2048 + 4 * tid_1);
            int4 _ivld_7;
            _ivld_7 = *_ivptr_7;
            pos[28 + 0] = _ivld_7.x;
            pos[28 + 1] = _ivld_7.y;
            pos[28 + 2] = _ivld_7.z;
            pos[28 + 3] = _ivld_7.w;
        }
    } else {
        pos[28] = -1;
        pos[29] = -1;
        pos[30] = -1;
        pos[31] = -1;
    }
    unsigned int m4[8];
    m4[0] = 0;
    m4[1] = 0;
    m4[2] = 0;
    m4[3] = 0;
    m4[4] = 0;
    m4[5] = 0;
    m4[6] = 0;
    m4[7] = 0;
    #pragma unroll 1
    for (int win = 0; win < Lp; win += 65536) {
        int wn = ((65536) < (Lp - win) ? (65536) : (Lp - win));
        #pragma unroll 1
        for (int i = tid_1; i < (wn + 16 - 1) / 16; i += 512) {
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(bm_addr + (unsigned int)(16 * i)), "r"(0), "r"(0), "r"(0), "r"(0) : "memory");
        }
        __syncthreads();
        int p_0 = pos[0] - win;
        if (p_0 >= 0 && p_0 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_0 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_0 & 3))) : "memory");
        }
        int p_1 = pos[1] - win;
        if (p_1 >= 0 && p_1 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_1 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_1 & 3))) : "memory");
        }
        int p_2 = pos[2] - win;
        if (p_2 >= 0 && p_2 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_2 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_2 & 3))) : "memory");
        }
        int p_3 = pos[3] - win;
        if (p_3 >= 0 && p_3 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_3 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_3 & 3))) : "memory");
        }
        int p_4 = pos[4] - win;
        if (p_4 >= 0 && p_4 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_4 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_4 & 3) + 1)) : "memory");
        }
        int p_5 = pos[5] - win;
        if (p_5 >= 0 && p_5 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_5 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_5 & 3) + 1)) : "memory");
        }
        int p_6 = pos[6] - win;
        if (p_6 >= 0 && p_6 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_6 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_6 & 3) + 1)) : "memory");
        }
        int p_7 = pos[7] - win;
        if (p_7 >= 0 && p_7 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_7 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_7 & 3) + 1)) : "memory");
        }
        int p_8 = pos[8] - win;
        if (p_8 >= 0 && p_8 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_8 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_8 & 3) + 2)) : "memory");
        }
        int p_9 = pos[9] - win;
        if (p_9 >= 0 && p_9 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_9 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_9 & 3) + 2)) : "memory");
        }
        int p_10 = pos[10] - win;
        if (p_10 >= 0 && p_10 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_10 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_10 & 3) + 2)) : "memory");
        }
        int p_11 = pos[11] - win;
        if (p_11 >= 0 && p_11 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_11 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_11 & 3) + 2)) : "memory");
        }
        int p_12 = pos[12] - win;
        if (p_12 >= 0 && p_12 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_12 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_12 & 3) + 3)) : "memory");
        }
        int p_13 = pos[13] - win;
        if (p_13 >= 0 && p_13 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_13 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_13 & 3) + 3)) : "memory");
        }
        int p_14 = pos[14] - win;
        if (p_14 >= 0 && p_14 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_14 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_14 & 3) + 3)) : "memory");
        }
        int p_15 = pos[15] - win;
        if (p_15 >= 0 && p_15 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_15 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_15 & 3) + 3)) : "memory");
        }
        int p_16 = pos[16] - win;
        if (p_16 >= 0 && p_16 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_16 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_16 & 3) + 4)) : "memory");
        }
        int p_17 = pos[17] - win;
        if (p_17 >= 0 && p_17 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_17 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_17 & 3) + 4)) : "memory");
        }
        int p_18 = pos[18] - win;
        if (p_18 >= 0 && p_18 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_18 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_18 & 3) + 4)) : "memory");
        }
        int p_19 = pos[19] - win;
        if (p_19 >= 0 && p_19 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_19 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_19 & 3) + 4)) : "memory");
        }
        int p_20 = pos[20] - win;
        if (p_20 >= 0 && p_20 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_20 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_20 & 3) + 5)) : "memory");
        }
        int p_21 = pos[21] - win;
        if (p_21 >= 0 && p_21 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_21 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_21 & 3) + 5)) : "memory");
        }
        int p_22 = pos[22] - win;
        if (p_22 >= 0 && p_22 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_22 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_22 & 3) + 5)) : "memory");
        }
        int p_23 = pos[23] - win;
        if (p_23 >= 0 && p_23 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_23 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_23 & 3) + 5)) : "memory");
        }
        int p_24 = pos[24] - win;
        if (p_24 >= 0 && p_24 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_24 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_24 & 3) + 6)) : "memory");
        }
        int p_25 = pos[25] - win;
        if (p_25 >= 0 && p_25 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_25 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_25 & 3) + 6)) : "memory");
        }
        int p_26 = pos[26] - win;
        if (p_26 >= 0 && p_26 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_26 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_26 & 3) + 6)) : "memory");
        }
        int p_27 = pos[27] - win;
        if (p_27 >= 0 && p_27 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_27 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_27 & 3) + 6)) : "memory");
        }
        int p_28 = pos[28] - win;
        if (p_28 >= 0 && p_28 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_28 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_28 & 3) + 7)) : "memory");
        }
        int p_29 = pos[29] - win;
        if (p_29 >= 0 && p_29 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_29 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_29 & 3) + 7)) : "memory");
        }
        int p_30 = pos[30] - win;
        if (p_30 >= 0 && p_30 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_30 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_30 & 3) + 7)) : "memory");
        }
        int p_31 = pos[31] - win;
        if (p_31 >= 0 && p_31 < 65536) {
            asm volatile("{ .reg .u32 a; mad.lo.u32 a, %0, 4, %1; red.relaxed.cta.shared.or.b32 [a], %2; }" :: "r"(p_31 >> 2), "r"(bm_addr), "r"(1 << (unsigned int)(8 * (p_31 & 3) + 7)) : "memory");
        }
        __syncthreads();
        int p2_0 = pos[0] - win;
        if (p2_0 >= 0 && p2_0 < 65536) {
            m4[0] = m4[0] | bm[p2_0 >> 2] >> (unsigned int)(8 * (p2_0 & 3)) & 255;
        }
        int p2_1 = pos[1] - win;
        if (p2_1 >= 0 && p2_1 < 65536) {
            m4[0] = m4[0] | (bm[p2_1 >> 2] >> (unsigned int)(8 * (p2_1 & 3)) & 255) << 8;
        }
        int p2_2 = pos[2] - win;
        if (p2_2 >= 0 && p2_2 < 65536) {
            m4[0] = m4[0] | (bm[p2_2 >> 2] >> (unsigned int)(8 * (p2_2 & 3)) & 255) << 16;
        }
        int p2_3 = pos[3] - win;
        if (p2_3 >= 0 && p2_3 < 65536) {
            m4[0] = m4[0] | (bm[p2_3 >> 2] >> (unsigned int)(8 * (p2_3 & 3)) & 255) << 24;
        }
        int p2_4 = pos[4] - win;
        if (p2_4 >= 0 && p2_4 < 65536) {
            m4[1] = m4[1] | bm[p2_4 >> 2] >> (unsigned int)(8 * (p2_4 & 3)) & 255;
        }
        int p2_5 = pos[5] - win;
        if (p2_5 >= 0 && p2_5 < 65536) {
            m4[1] = m4[1] | (bm[p2_5 >> 2] >> (unsigned int)(8 * (p2_5 & 3)) & 255) << 8;
        }
        int p2_6 = pos[6] - win;
        if (p2_6 >= 0 && p2_6 < 65536) {
            m4[1] = m4[1] | (bm[p2_6 >> 2] >> (unsigned int)(8 * (p2_6 & 3)) & 255) << 16;
        }
        int p2_7 = pos[7] - win;
        if (p2_7 >= 0 && p2_7 < 65536) {
            m4[1] = m4[1] | (bm[p2_7 >> 2] >> (unsigned int)(8 * (p2_7 & 3)) & 255) << 24;
        }
        int p2_8 = pos[8] - win;
        if (p2_8 >= 0 && p2_8 < 65536) {
            m4[2] = m4[2] | bm[p2_8 >> 2] >> (unsigned int)(8 * (p2_8 & 3)) & 255;
        }
        int p2_9 = pos[9] - win;
        if (p2_9 >= 0 && p2_9 < 65536) {
            m4[2] = m4[2] | (bm[p2_9 >> 2] >> (unsigned int)(8 * (p2_9 & 3)) & 255) << 8;
        }
        int p2_10 = pos[10] - win;
        if (p2_10 >= 0 && p2_10 < 65536) {
            m4[2] = m4[2] | (bm[p2_10 >> 2] >> (unsigned int)(8 * (p2_10 & 3)) & 255) << 16;
        }
        int p2_11 = pos[11] - win;
        if (p2_11 >= 0 && p2_11 < 65536) {
            m4[2] = m4[2] | (bm[p2_11 >> 2] >> (unsigned int)(8 * (p2_11 & 3)) & 255) << 24;
        }
        int p2_12 = pos[12] - win;
        if (p2_12 >= 0 && p2_12 < 65536) {
            m4[3] = m4[3] | bm[p2_12 >> 2] >> (unsigned int)(8 * (p2_12 & 3)) & 255;
        }
        int p2_13 = pos[13] - win;
        if (p2_13 >= 0 && p2_13 < 65536) {
            m4[3] = m4[3] | (bm[p2_13 >> 2] >> (unsigned int)(8 * (p2_13 & 3)) & 255) << 8;
        }
        int p2_14 = pos[14] - win;
        if (p2_14 >= 0 && p2_14 < 65536) {
            m4[3] = m4[3] | (bm[p2_14 >> 2] >> (unsigned int)(8 * (p2_14 & 3)) & 255) << 16;
        }
        int p2_15 = pos[15] - win;
        if (p2_15 >= 0 && p2_15 < 65536) {
            m4[3] = m4[3] | (bm[p2_15 >> 2] >> (unsigned int)(8 * (p2_15 & 3)) & 255) << 24;
        }
        int p2_16 = pos[16] - win;
        if (p2_16 >= 0 && p2_16 < 65536) {
            m4[4] = m4[4] | bm[p2_16 >> 2] >> (unsigned int)(8 * (p2_16 & 3)) & 255;
        }
        int p2_17 = pos[17] - win;
        if (p2_17 >= 0 && p2_17 < 65536) {
            m4[4] = m4[4] | (bm[p2_17 >> 2] >> (unsigned int)(8 * (p2_17 & 3)) & 255) << 8;
        }
        int p2_18 = pos[18] - win;
        if (p2_18 >= 0 && p2_18 < 65536) {
            m4[4] = m4[4] | (bm[p2_18 >> 2] >> (unsigned int)(8 * (p2_18 & 3)) & 255) << 16;
        }
        int p2_19 = pos[19] - win;
        if (p2_19 >= 0 && p2_19 < 65536) {
            m4[4] = m4[4] | (bm[p2_19 >> 2] >> (unsigned int)(8 * (p2_19 & 3)) & 255) << 24;
        }
        int p2_20 = pos[20] - win;
        if (p2_20 >= 0 && p2_20 < 65536) {
            m4[5] = m4[5] | bm[p2_20 >> 2] >> (unsigned int)(8 * (p2_20 & 3)) & 255;
        }
        int p2_21 = pos[21] - win;
        if (p2_21 >= 0 && p2_21 < 65536) {
            m4[5] = m4[5] | (bm[p2_21 >> 2] >> (unsigned int)(8 * (p2_21 & 3)) & 255) << 8;
        }
        int p2_22 = pos[22] - win;
        if (p2_22 >= 0 && p2_22 < 65536) {
            m4[5] = m4[5] | (bm[p2_22 >> 2] >> (unsigned int)(8 * (p2_22 & 3)) & 255) << 16;
        }
        int p2_23 = pos[23] - win;
        if (p2_23 >= 0 && p2_23 < 65536) {
            m4[5] = m4[5] | (bm[p2_23 >> 2] >> (unsigned int)(8 * (p2_23 & 3)) & 255) << 24;
        }
        int p2_24 = pos[24] - win;
        if (p2_24 >= 0 && p2_24 < 65536) {
            m4[6] = m4[6] | bm[p2_24 >> 2] >> (unsigned int)(8 * (p2_24 & 3)) & 255;
        }
        int p2_25 = pos[25] - win;
        if (p2_25 >= 0 && p2_25 < 65536) {
            m4[6] = m4[6] | (bm[p2_25 >> 2] >> (unsigned int)(8 * (p2_25 & 3)) & 255) << 8;
        }
        int p2_26 = pos[26] - win;
        if (p2_26 >= 0 && p2_26 < 65536) {
            m4[6] = m4[6] | (bm[p2_26 >> 2] >> (unsigned int)(8 * (p2_26 & 3)) & 255) << 16;
        }
        int p2_27 = pos[27] - win;
        if (p2_27 >= 0 && p2_27 < 65536) {
            m4[6] = m4[6] | (bm[p2_27 >> 2] >> (unsigned int)(8 * (p2_27 & 3)) & 255) << 24;
        }
        int p2_28 = pos[28] - win;
        if (p2_28 >= 0 && p2_28 < 65536) {
            m4[7] = m4[7] | bm[p2_28 >> 2] >> (unsigned int)(8 * (p2_28 & 3)) & 255;
        }
        int p2_29 = pos[29] - win;
        if (p2_29 >= 0 && p2_29 < 65536) {
            m4[7] = m4[7] | (bm[p2_29 >> 2] >> (unsigned int)(8 * (p2_29 & 3)) & 255) << 8;
        }
        int p2_30 = pos[30] - win;
        if (p2_30 >= 0 && p2_30 < 65536) {
            m4[7] = m4[7] | (bm[p2_30 >> 2] >> (unsigned int)(8 * (p2_30 & 3)) & 255) << 16;
        }
        int p2_31 = pos[31] - win;
        if (p2_31 >= 0 && p2_31 < 65536) {
            m4[7] = m4[7] | (bm[p2_31 >> 2] >> (unsigned int)(8 * (p2_31 & 3)) & 255) << 24;
        }
        __syncthreads();
    }
    unsigned int cls[8];
    unsigned int cnt_lo = 0;
    unsigned int cnt_hi = 0;
    cls[0] = 0;
    unsigned int mm_0 = m4[0] & 255;
    if (pos[0] >= 0 && (mm_0 & 0) == 0) {
        unsigned int c_0 = 2;
        if ((mm_0 & 15) != 0) {
            c_0 = 1;
            if ((mm_0 & 240) != 0) {
                c_0 = 0;
            }
        }
        cls[0] = cls[0] | c_0 + 1;
        if (c_0 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_0);
        }
    }
    unsigned int mm_1 = m4[0] >> 8 & 255;
    if (pos[1] >= 0 && (mm_1 & 0) == 0) {
        unsigned int c_1 = 2;
        if ((mm_1 & 15) != 0) {
            c_1 = 1;
            if ((mm_1 & 240) != 0) {
                c_1 = 0;
            }
        }
        cls[0] = cls[0] | c_1 + 1 << 2;
        if (c_1 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_1);
        }
    }
    unsigned int mm_2 = m4[0] >> 16 & 255;
    if (pos[2] >= 0 && (mm_2 & 0) == 0) {
        unsigned int c_2 = 2;
        if ((mm_2 & 15) != 0) {
            c_2 = 1;
            if ((mm_2 & 240) != 0) {
                c_2 = 0;
            }
        }
        cls[0] = cls[0] | c_2 + 1 << 4;
        if (c_2 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_2);
        }
    }
    unsigned int mm_3 = m4[0] >> 24 & 255;
    if (pos[3] >= 0 && (mm_3 & 0) == 0) {
        unsigned int c_3 = 2;
        if ((mm_3 & 15) != 0) {
            c_3 = 1;
            if ((mm_3 & 240) != 0) {
                c_3 = 0;
            }
        }
        cls[0] = cls[0] | c_3 + 1 << 6;
        if (c_3 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_3);
        }
    }
    cls[1] = 0;
    unsigned int mm_4 = m4[1] & 255;
    if (pos[4] >= 0 && (mm_4 & 1) == 0) {
        unsigned int c_4 = 2;
        if ((mm_4 & 15) != 0) {
            c_4 = 1;
            if ((mm_4 & 240) != 0) {
                c_4 = 0;
            }
        }
        cls[1] = cls[1] | c_4 + 1;
        if (c_4 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_4);
        }
    }
    unsigned int mm_5 = m4[1] >> 8 & 255;
    if (pos[5] >= 0 && (mm_5 & 1) == 0) {
        unsigned int c_5 = 2;
        if ((mm_5 & 15) != 0) {
            c_5 = 1;
            if ((mm_5 & 240) != 0) {
                c_5 = 0;
            }
        }
        cls[1] = cls[1] | c_5 + 1 << 2;
        if (c_5 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_5);
        }
    }
    unsigned int mm_6 = m4[1] >> 16 & 255;
    if (pos[6] >= 0 && (mm_6 & 1) == 0) {
        unsigned int c_6 = 2;
        if ((mm_6 & 15) != 0) {
            c_6 = 1;
            if ((mm_6 & 240) != 0) {
                c_6 = 0;
            }
        }
        cls[1] = cls[1] | c_6 + 1 << 4;
        if (c_6 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_6);
        }
    }
    unsigned int mm_7 = m4[1] >> 24 & 255;
    if (pos[7] >= 0 && (mm_7 & 1) == 0) {
        unsigned int c_7 = 2;
        if ((mm_7 & 15) != 0) {
            c_7 = 1;
            if ((mm_7 & 240) != 0) {
                c_7 = 0;
            }
        }
        cls[1] = cls[1] | c_7 + 1 << 6;
        if (c_7 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_7);
        }
    }
    cls[2] = 0;
    unsigned int mm_8 = m4[2] & 255;
    if (pos[8] >= 0 && (mm_8 & 3) == 0) {
        unsigned int c_8 = 2;
        if ((mm_8 & 15) != 0) {
            c_8 = 1;
            if ((mm_8 & 240) != 0) {
                c_8 = 0;
            }
        }
        cls[2] = cls[2] | c_8 + 1;
        if (c_8 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_8);
        }
    }
    unsigned int mm_9 = m4[2] >> 8 & 255;
    if (pos[9] >= 0 && (mm_9 & 3) == 0) {
        unsigned int c_9 = 2;
        if ((mm_9 & 15) != 0) {
            c_9 = 1;
            if ((mm_9 & 240) != 0) {
                c_9 = 0;
            }
        }
        cls[2] = cls[2] | c_9 + 1 << 2;
        if (c_9 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_9);
        }
    }
    unsigned int mm_10 = m4[2] >> 16 & 255;
    if (pos[10] >= 0 && (mm_10 & 3) == 0) {
        unsigned int c_10 = 2;
        if ((mm_10 & 15) != 0) {
            c_10 = 1;
            if ((mm_10 & 240) != 0) {
                c_10 = 0;
            }
        }
        cls[2] = cls[2] | c_10 + 1 << 4;
        if (c_10 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_10);
        }
    }
    unsigned int mm_11 = m4[2] >> 24 & 255;
    if (pos[11] >= 0 && (mm_11 & 3) == 0) {
        unsigned int c_11 = 2;
        if ((mm_11 & 15) != 0) {
            c_11 = 1;
            if ((mm_11 & 240) != 0) {
                c_11 = 0;
            }
        }
        cls[2] = cls[2] | c_11 + 1 << 6;
        if (c_11 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_11);
        }
    }
    cls[3] = 0;
    unsigned int mm_12 = m4[3] & 255;
    if (pos[12] >= 0 && (mm_12 & 7) == 0) {
        unsigned int c_12 = 2;
        if ((mm_12 & 15) != 0) {
            c_12 = 1;
            if ((mm_12 & 240) != 0) {
                c_12 = 0;
            }
        }
        cls[3] = cls[3] | c_12 + 1;
        if (c_12 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_12);
        }
    }
    unsigned int mm_13 = m4[3] >> 8 & 255;
    if (pos[13] >= 0 && (mm_13 & 7) == 0) {
        unsigned int c_13 = 2;
        if ((mm_13 & 15) != 0) {
            c_13 = 1;
            if ((mm_13 & 240) != 0) {
                c_13 = 0;
            }
        }
        cls[3] = cls[3] | c_13 + 1 << 2;
        if (c_13 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_13);
        }
    }
    unsigned int mm_14 = m4[3] >> 16 & 255;
    if (pos[14] >= 0 && (mm_14 & 7) == 0) {
        unsigned int c_14 = 2;
        if ((mm_14 & 15) != 0) {
            c_14 = 1;
            if ((mm_14 & 240) != 0) {
                c_14 = 0;
            }
        }
        cls[3] = cls[3] | c_14 + 1 << 4;
        if (c_14 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_14);
        }
    }
    unsigned int mm_15 = m4[3] >> 24 & 255;
    if (pos[15] >= 0 && (mm_15 & 7) == 0) {
        unsigned int c_15 = 2;
        if ((mm_15 & 15) != 0) {
            c_15 = 1;
            if ((mm_15 & 240) != 0) {
                c_15 = 0;
            }
        }
        cls[3] = cls[3] | c_15 + 1 << 6;
        if (c_15 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_15);
        }
    }
    cls[4] = 0;
    unsigned int mm_16 = m4[4] & 255;
    if (pos[16] >= 0 && (mm_16 & 15) == 0) {
        unsigned int c_16 = 2;
        if ((mm_16 & 15) != 0) {
            c_16 = 1;
            if ((mm_16 & 240) != 0) {
                c_16 = 0;
            }
        }
        cls[4] = cls[4] | c_16 + 1;
        if (c_16 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_16);
        }
    }
    unsigned int mm_17 = m4[4] >> 8 & 255;
    if (pos[17] >= 0 && (mm_17 & 15) == 0) {
        unsigned int c_17 = 2;
        if ((mm_17 & 15) != 0) {
            c_17 = 1;
            if ((mm_17 & 240) != 0) {
                c_17 = 0;
            }
        }
        cls[4] = cls[4] | c_17 + 1 << 2;
        if (c_17 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_17);
        }
    }
    unsigned int mm_18 = m4[4] >> 16 & 255;
    if (pos[18] >= 0 && (mm_18 & 15) == 0) {
        unsigned int c_18 = 2;
        if ((mm_18 & 15) != 0) {
            c_18 = 1;
            if ((mm_18 & 240) != 0) {
                c_18 = 0;
            }
        }
        cls[4] = cls[4] | c_18 + 1 << 4;
        if (c_18 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_18);
        }
    }
    unsigned int mm_19 = m4[4] >> 24 & 255;
    if (pos[19] >= 0 && (mm_19 & 15) == 0) {
        unsigned int c_19 = 2;
        if ((mm_19 & 15) != 0) {
            c_19 = 1;
            if ((mm_19 & 240) != 0) {
                c_19 = 0;
            }
        }
        cls[4] = cls[4] | c_19 + 1 << 6;
        if (c_19 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_19);
        }
    }
    cls[5] = 0;
    unsigned int mm_20 = m4[5] & 255;
    if (pos[20] >= 0 && (mm_20 & 31) == 0) {
        unsigned int c_20 = 2;
        if ((mm_20 & 15) != 0) {
            c_20 = 1;
            if ((mm_20 & 240) != 0) {
                c_20 = 0;
            }
        }
        cls[5] = cls[5] | c_20 + 1;
        if (c_20 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_20);
        }
    }
    unsigned int mm_21 = m4[5] >> 8 & 255;
    if (pos[21] >= 0 && (mm_21 & 31) == 0) {
        unsigned int c_21 = 2;
        if ((mm_21 & 15) != 0) {
            c_21 = 1;
            if ((mm_21 & 240) != 0) {
                c_21 = 0;
            }
        }
        cls[5] = cls[5] | c_21 + 1 << 2;
        if (c_21 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_21);
        }
    }
    unsigned int mm_22 = m4[5] >> 16 & 255;
    if (pos[22] >= 0 && (mm_22 & 31) == 0) {
        unsigned int c_22 = 2;
        if ((mm_22 & 15) != 0) {
            c_22 = 1;
            if ((mm_22 & 240) != 0) {
                c_22 = 0;
            }
        }
        cls[5] = cls[5] | c_22 + 1 << 4;
        if (c_22 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_22);
        }
    }
    unsigned int mm_23 = m4[5] >> 24 & 255;
    if (pos[23] >= 0 && (mm_23 & 31) == 0) {
        unsigned int c_23 = 2;
        if ((mm_23 & 15) != 0) {
            c_23 = 1;
            if ((mm_23 & 240) != 0) {
                c_23 = 0;
            }
        }
        cls[5] = cls[5] | c_23 + 1 << 6;
        if (c_23 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_23);
        }
    }
    cls[6] = 0;
    unsigned int mm_24 = m4[6] & 255;
    if (pos[24] >= 0 && (mm_24 & 63) == 0) {
        unsigned int c_24 = 2;
        if ((mm_24 & 15) != 0) {
            c_24 = 1;
            if ((mm_24 & 240) != 0) {
                c_24 = 0;
            }
        }
        cls[6] = cls[6] | c_24 + 1;
        if (c_24 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_24);
        }
    }
    unsigned int mm_25 = m4[6] >> 8 & 255;
    if (pos[25] >= 0 && (mm_25 & 63) == 0) {
        unsigned int c_25 = 2;
        if ((mm_25 & 15) != 0) {
            c_25 = 1;
            if ((mm_25 & 240) != 0) {
                c_25 = 0;
            }
        }
        cls[6] = cls[6] | c_25 + 1 << 2;
        if (c_25 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_25);
        }
    }
    unsigned int mm_26 = m4[6] >> 16 & 255;
    if (pos[26] >= 0 && (mm_26 & 63) == 0) {
        unsigned int c_26 = 2;
        if ((mm_26 & 15) != 0) {
            c_26 = 1;
            if ((mm_26 & 240) != 0) {
                c_26 = 0;
            }
        }
        cls[6] = cls[6] | c_26 + 1 << 4;
        if (c_26 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_26);
        }
    }
    unsigned int mm_27 = m4[6] >> 24 & 255;
    if (pos[27] >= 0 && (mm_27 & 63) == 0) {
        unsigned int c_27 = 2;
        if ((mm_27 & 15) != 0) {
            c_27 = 1;
            if ((mm_27 & 240) != 0) {
                c_27 = 0;
            }
        }
        cls[6] = cls[6] | c_27 + 1 << 6;
        if (c_27 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_27);
        }
    }
    cls[7] = 0;
    unsigned int mm_28 = m4[7] & 255;
    if (pos[28] >= 0 && (mm_28 & 127) == 0) {
        unsigned int c_28 = 2;
        if ((mm_28 & 15) != 0) {
            c_28 = 1;
            if ((mm_28 & 240) != 0) {
                c_28 = 0;
            }
        }
        cls[7] = cls[7] | c_28 + 1;
        if (c_28 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_28);
        }
    }
    unsigned int mm_29 = m4[7] >> 8 & 255;
    if (pos[29] >= 0 && (mm_29 & 127) == 0) {
        unsigned int c_29 = 2;
        if ((mm_29 & 15) != 0) {
            c_29 = 1;
            if ((mm_29 & 240) != 0) {
                c_29 = 0;
            }
        }
        cls[7] = cls[7] | c_29 + 1 << 2;
        if (c_29 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_29);
        }
    }
    unsigned int mm_30 = m4[7] >> 16 & 255;
    if (pos[30] >= 0 && (mm_30 & 127) == 0) {
        unsigned int c_30 = 2;
        if ((mm_30 & 15) != 0) {
            c_30 = 1;
            if ((mm_30 & 240) != 0) {
                c_30 = 0;
            }
        }
        cls[7] = cls[7] | c_30 + 1 << 4;
        if (c_30 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_30);
        }
    }
    unsigned int mm_31 = m4[7] >> 24 & 255;
    if (pos[31] >= 0 && (mm_31 & 127) == 0) {
        unsigned int c_31 = 2;
        if ((mm_31 & 15) != 0) {
            c_31 = 1;
            if ((mm_31 & 240) != 0) {
                c_31 = 0;
            }
        }
        cls[7] = cls[7] | c_31 + 1 << 6;
        if (c_31 == 2) {
            cnt_hi = cnt_hi + 1;
        } else {
            cnt_lo = cnt_lo + (1 << 16 * c_31);
        }
    }
    unsigned int sc_lo = cnt_lo;
    unsigned int sc_hi = cnt_hi;
    unsigned int y_lo_0 = __shfl_up_sync(0xFFFFFFFF, sc_lo, 1, 32);
    unsigned int y_hi_0 = __shfl_up_sync(0xFFFFFFFF, sc_hi, 1, 32);
    if (lane_1 >= 1) {
        sc_lo = sc_lo + y_lo_0;
        sc_hi = sc_hi + y_hi_0;
    }
    unsigned int y_lo_1 = __shfl_up_sync(0xFFFFFFFF, sc_lo, 2, 32);
    unsigned int y_hi_1 = __shfl_up_sync(0xFFFFFFFF, sc_hi, 2, 32);
    if (lane_1 >= 2) {
        sc_lo = sc_lo + y_lo_1;
        sc_hi = sc_hi + y_hi_1;
    }
    unsigned int y_lo_2 = __shfl_up_sync(0xFFFFFFFF, sc_lo, 4, 32);
    unsigned int y_hi_2 = __shfl_up_sync(0xFFFFFFFF, sc_hi, 4, 32);
    if (lane_1 >= 4) {
        sc_lo = sc_lo + y_lo_2;
        sc_hi = sc_hi + y_hi_2;
    }
    unsigned int y_lo_3 = __shfl_up_sync(0xFFFFFFFF, sc_lo, 8, 32);
    unsigned int y_hi_3 = __shfl_up_sync(0xFFFFFFFF, sc_hi, 8, 32);
    if (lane_1 >= 8) {
        sc_lo = sc_lo + y_lo_3;
        sc_hi = sc_hi + y_hi_3;
    }
    unsigned int y_lo_4 = __shfl_up_sync(0xFFFFFFFF, sc_lo, 16, 32);
    unsigned int y_hi_4 = __shfl_up_sync(0xFFFFFFFF, sc_hi, 16, 32);
    if (lane_1 >= 16) {
        sc_lo = sc_lo + y_lo_4;
        sc_hi = sc_hi + y_hi_4;
    }
    if (lane_1 == 31) {
        red[2 * wid] = sc_lo;
        red[2 * wid + 1] = sc_hi;
    }
    __syncthreads();
    unsigned int tot_lo = 0;
    unsigned int tot_hi = 0;
    unsigned int pre_lo = sc_lo - cnt_lo;
    unsigned int pre_hi = sc_hi - cnt_hi;
    unsigned int a_lo_0 = red[0];
    unsigned int a_hi_0 = red[1];
    if (0 < wid) {
        pre_lo = pre_lo + a_lo_0;
        pre_hi = pre_hi + a_hi_0;
    }
    tot_lo = tot_lo + a_lo_0;
    tot_hi = tot_hi + a_hi_0;
    unsigned int a_lo_1 = red[2];
    unsigned int a_hi_1 = red[3];
    if (1 < wid) {
        pre_lo = pre_lo + a_lo_1;
        pre_hi = pre_hi + a_hi_1;
    }
    tot_lo = tot_lo + a_lo_1;
    tot_hi = tot_hi + a_hi_1;
    unsigned int a_lo_2 = red[4];
    unsigned int a_hi_2 = red[5];
    if (2 < wid) {
        pre_lo = pre_lo + a_lo_2;
        pre_hi = pre_hi + a_hi_2;
    }
    tot_lo = tot_lo + a_lo_2;
    tot_hi = tot_hi + a_hi_2;
    unsigned int a_lo_3 = red[6];
    unsigned int a_hi_3 = red[7];
    if (3 < wid) {
        pre_lo = pre_lo + a_lo_3;
        pre_hi = pre_hi + a_hi_3;
    }
    tot_lo = tot_lo + a_lo_3;
    tot_hi = tot_hi + a_hi_3;
    unsigned int a_lo_4 = red[8];
    unsigned int a_hi_4 = red[9];
    if (4 < wid) {
        pre_lo = pre_lo + a_lo_4;
        pre_hi = pre_hi + a_hi_4;
    }
    tot_lo = tot_lo + a_lo_4;
    tot_hi = tot_hi + a_hi_4;
    unsigned int a_lo_5 = red[10];
    unsigned int a_hi_5 = red[11];
    if (5 < wid) {
        pre_lo = pre_lo + a_lo_5;
        pre_hi = pre_hi + a_hi_5;
    }
    tot_lo = tot_lo + a_lo_5;
    tot_hi = tot_hi + a_hi_5;
    unsigned int a_lo_6 = red[12];
    unsigned int a_hi_6 = red[13];
    if (6 < wid) {
        pre_lo = pre_lo + a_lo_6;
        pre_hi = pre_hi + a_hi_6;
    }
    tot_lo = tot_lo + a_lo_6;
    tot_hi = tot_hi + a_hi_6;
    unsigned int a_lo_7 = red[14];
    unsigned int a_hi_7 = red[15];
    if (7 < wid) {
        pre_lo = pre_lo + a_lo_7;
        pre_hi = pre_hi + a_hi_7;
    }
    tot_lo = tot_lo + a_lo_7;
    tot_hi = tot_hi + a_hi_7;
    unsigned int a_lo_8 = red[16];
    unsigned int a_hi_8 = red[17];
    if (8 < wid) {
        pre_lo = pre_lo + a_lo_8;
        pre_hi = pre_hi + a_hi_8;
    }
    tot_lo = tot_lo + a_lo_8;
    tot_hi = tot_hi + a_hi_8;
    unsigned int a_lo_9 = red[18];
    unsigned int a_hi_9 = red[19];
    if (9 < wid) {
        pre_lo = pre_lo + a_lo_9;
        pre_hi = pre_hi + a_hi_9;
    }
    tot_lo = tot_lo + a_lo_9;
    tot_hi = tot_hi + a_hi_9;
    unsigned int a_lo_10 = red[20];
    unsigned int a_hi_10 = red[21];
    if (10 < wid) {
        pre_lo = pre_lo + a_lo_10;
        pre_hi = pre_hi + a_hi_10;
    }
    tot_lo = tot_lo + a_lo_10;
    tot_hi = tot_hi + a_hi_10;
    unsigned int a_lo_11 = red[22];
    unsigned int a_hi_11 = red[23];
    if (11 < wid) {
        pre_lo = pre_lo + a_lo_11;
        pre_hi = pre_hi + a_hi_11;
    }
    tot_lo = tot_lo + a_lo_11;
    tot_hi = tot_hi + a_hi_11;
    unsigned int a_lo_12 = red[24];
    unsigned int a_hi_12 = red[25];
    if (12 < wid) {
        pre_lo = pre_lo + a_lo_12;
        pre_hi = pre_hi + a_hi_12;
    }
    tot_lo = tot_lo + a_lo_12;
    tot_hi = tot_hi + a_hi_12;
    unsigned int a_lo_13 = red[26];
    unsigned int a_hi_13 = red[27];
    if (13 < wid) {
        pre_lo = pre_lo + a_lo_13;
        pre_hi = pre_hi + a_hi_13;
    }
    tot_lo = tot_lo + a_lo_13;
    tot_hi = tot_hi + a_hi_13;
    unsigned int a_lo_14 = red[28];
    unsigned int a_hi_14 = red[29];
    if (14 < wid) {
        pre_lo = pre_lo + a_lo_14;
        pre_hi = pre_hi + a_hi_14;
    }
    tot_lo = tot_lo + a_lo_14;
    tot_hi = tot_hi + a_hi_14;
    unsigned int a_lo_15 = red[30];
    unsigned int a_hi_15 = red[31];
    if (15 < wid) {
        pre_lo = pre_lo + a_lo_15;
        pre_hi = pre_hi + a_hi_15;
    }
    tot_lo = tot_lo + a_lo_15;
    tot_hi = tot_hi + a_hi_15;
    int c0n = (int)(tot_lo & 65535);
    int c1n = (int)(tot_lo >> 16);
    int c2n = (int)tot_hi;
    int nb = (c0n + 64 - 1) / 64;
    int n1 = (c1n + 64 - 1) / 64;
    int n2 = (c2n + 64 - 1) / 64;
    int nt = nb + n1 + n2;
    #pragma unroll 1
    for (int i_1 = tid_1; i_1 < nt * 16; i_1 += 512) {
        asm volatile("st.shared.b32 [%0], %1;" :: "r"(mbyte_addr + (unsigned int)(4 * i_1)), "r"(0) : "memory");
    }
    __syncthreads();
    unsigned int* ulq = ul + ((long long)q * 16512);
    unsigned int base = (unsigned int)(b * Lp);
    // FlashInfer (FP8 K/V, bt set): the attention reads each key from its cache slot instead of its
    // converted row; padding takes the slot of position 0
    auto key_row = [&](int p) -> unsigned int {
        return bt != nullptr ? (unsigned int)bt[(long long)b * tw + (p >> 6)] * 64u + (unsigned int)(p & 63)
                             : base + (unsigned int)p;
    };
    const unsigned int pad_row = bt != nullptr ? (unsigned int)bt[(long long)b * tw] * 64u : base;
    int k0 = (int)(pre_lo & 65535);
    int k1 = (int)(pre_lo >> 16) + nb * 64;
    int k2 = (int)pre_hi + (nb + n1) * 64;
    unsigned int c1v_0 = cls[0] & 3;
    if (c1v_0 != 0) {
        int gi_0 = k2;
        if (c1v_0 == 1) {
            gi_0 = k0;
        }
        if (c1v_0 == 2) {
            gi_0 = k1;
        }
        k0 = k0 + (int)(c1v_0 == 1);
        k1 = k1 + (int)(c1v_0 == 2);
        k2 = k2 + (int)(c1v_0 == 3);
        stg[gi_0] = key_row(pos[0]);
        mbyte[gi_0] = (uint8_t)(m4[0] & 255);
    }
    unsigned int c1v_1 = cls[0] >> 2 & 3;
    if (c1v_1 != 0) {
        int gi_1 = k2;
        if (c1v_1 == 1) {
            gi_1 = k0;
        }
        if (c1v_1 == 2) {
            gi_1 = k1;
        }
        k0 = k0 + (int)(c1v_1 == 1);
        k1 = k1 + (int)(c1v_1 == 2);
        k2 = k2 + (int)(c1v_1 == 3);
        stg[gi_1] = key_row(pos[1]);
        mbyte[gi_1] = (uint8_t)(m4[0] >> 8 & 255);
    }
    unsigned int c1v_2 = cls[0] >> 4 & 3;
    if (c1v_2 != 0) {
        int gi_2 = k2;
        if (c1v_2 == 1) {
            gi_2 = k0;
        }
        if (c1v_2 == 2) {
            gi_2 = k1;
        }
        k0 = k0 + (int)(c1v_2 == 1);
        k1 = k1 + (int)(c1v_2 == 2);
        k2 = k2 + (int)(c1v_2 == 3);
        stg[gi_2] = key_row(pos[2]);
        mbyte[gi_2] = (uint8_t)(m4[0] >> 16 & 255);
    }
    unsigned int c1v_3 = cls[0] >> 6 & 3;
    if (c1v_3 != 0) {
        int gi_3 = k2;
        if (c1v_3 == 1) {
            gi_3 = k0;
        }
        if (c1v_3 == 2) {
            gi_3 = k1;
        }
        k0 = k0 + (int)(c1v_3 == 1);
        k1 = k1 + (int)(c1v_3 == 2);
        k2 = k2 + (int)(c1v_3 == 3);
        stg[gi_3] = key_row(pos[3]);
        mbyte[gi_3] = (uint8_t)(m4[0] >> 24 & 255);
    }
    unsigned int c1v_4 = cls[1] & 3;
    if (c1v_4 != 0) {
        int gi_4 = k2;
        if (c1v_4 == 1) {
            gi_4 = k0;
        }
        if (c1v_4 == 2) {
            gi_4 = k1;
        }
        k0 = k0 + (int)(c1v_4 == 1);
        k1 = k1 + (int)(c1v_4 == 2);
        k2 = k2 + (int)(c1v_4 == 3);
        stg[gi_4] = key_row(pos[4]);
        mbyte[gi_4] = (uint8_t)(m4[1] & 255);
    }
    unsigned int c1v_5 = cls[1] >> 2 & 3;
    if (c1v_5 != 0) {
        int gi_5 = k2;
        if (c1v_5 == 1) {
            gi_5 = k0;
        }
        if (c1v_5 == 2) {
            gi_5 = k1;
        }
        k0 = k0 + (int)(c1v_5 == 1);
        k1 = k1 + (int)(c1v_5 == 2);
        k2 = k2 + (int)(c1v_5 == 3);
        stg[gi_5] = key_row(pos[5]);
        mbyte[gi_5] = (uint8_t)(m4[1] >> 8 & 255);
    }
    unsigned int c1v_6 = cls[1] >> 4 & 3;
    if (c1v_6 != 0) {
        int gi_6 = k2;
        if (c1v_6 == 1) {
            gi_6 = k0;
        }
        if (c1v_6 == 2) {
            gi_6 = k1;
        }
        k0 = k0 + (int)(c1v_6 == 1);
        k1 = k1 + (int)(c1v_6 == 2);
        k2 = k2 + (int)(c1v_6 == 3);
        stg[gi_6] = key_row(pos[6]);
        mbyte[gi_6] = (uint8_t)(m4[1] >> 16 & 255);
    }
    unsigned int c1v_7 = cls[1] >> 6 & 3;
    if (c1v_7 != 0) {
        int gi_7 = k2;
        if (c1v_7 == 1) {
            gi_7 = k0;
        }
        if (c1v_7 == 2) {
            gi_7 = k1;
        }
        k0 = k0 + (int)(c1v_7 == 1);
        k1 = k1 + (int)(c1v_7 == 2);
        k2 = k2 + (int)(c1v_7 == 3);
        stg[gi_7] = key_row(pos[7]);
        mbyte[gi_7] = (uint8_t)(m4[1] >> 24 & 255);
    }
    unsigned int c1v_8 = cls[2] & 3;
    if (c1v_8 != 0) {
        int gi_8 = k2;
        if (c1v_8 == 1) {
            gi_8 = k0;
        }
        if (c1v_8 == 2) {
            gi_8 = k1;
        }
        k0 = k0 + (int)(c1v_8 == 1);
        k1 = k1 + (int)(c1v_8 == 2);
        k2 = k2 + (int)(c1v_8 == 3);
        stg[gi_8] = key_row(pos[8]);
        mbyte[gi_8] = (uint8_t)(m4[2] & 255);
    }
    unsigned int c1v_9 = cls[2] >> 2 & 3;
    if (c1v_9 != 0) {
        int gi_9 = k2;
        if (c1v_9 == 1) {
            gi_9 = k0;
        }
        if (c1v_9 == 2) {
            gi_9 = k1;
        }
        k0 = k0 + (int)(c1v_9 == 1);
        k1 = k1 + (int)(c1v_9 == 2);
        k2 = k2 + (int)(c1v_9 == 3);
        stg[gi_9] = key_row(pos[9]);
        mbyte[gi_9] = (uint8_t)(m4[2] >> 8 & 255);
    }
    unsigned int c1v_10 = cls[2] >> 4 & 3;
    if (c1v_10 != 0) {
        int gi_10 = k2;
        if (c1v_10 == 1) {
            gi_10 = k0;
        }
        if (c1v_10 == 2) {
            gi_10 = k1;
        }
        k0 = k0 + (int)(c1v_10 == 1);
        k1 = k1 + (int)(c1v_10 == 2);
        k2 = k2 + (int)(c1v_10 == 3);
        stg[gi_10] = key_row(pos[10]);
        mbyte[gi_10] = (uint8_t)(m4[2] >> 16 & 255);
    }
    unsigned int c1v_11 = cls[2] >> 6 & 3;
    if (c1v_11 != 0) {
        int gi_11 = k2;
        if (c1v_11 == 1) {
            gi_11 = k0;
        }
        if (c1v_11 == 2) {
            gi_11 = k1;
        }
        k0 = k0 + (int)(c1v_11 == 1);
        k1 = k1 + (int)(c1v_11 == 2);
        k2 = k2 + (int)(c1v_11 == 3);
        stg[gi_11] = key_row(pos[11]);
        mbyte[gi_11] = (uint8_t)(m4[2] >> 24 & 255);
    }
    unsigned int c1v_12 = cls[3] & 3;
    if (c1v_12 != 0) {
        int gi_12 = k2;
        if (c1v_12 == 1) {
            gi_12 = k0;
        }
        if (c1v_12 == 2) {
            gi_12 = k1;
        }
        k0 = k0 + (int)(c1v_12 == 1);
        k1 = k1 + (int)(c1v_12 == 2);
        k2 = k2 + (int)(c1v_12 == 3);
        stg[gi_12] = key_row(pos[12]);
        mbyte[gi_12] = (uint8_t)(m4[3] & 255);
    }
    unsigned int c1v_13 = cls[3] >> 2 & 3;
    if (c1v_13 != 0) {
        int gi_13 = k2;
        if (c1v_13 == 1) {
            gi_13 = k0;
        }
        if (c1v_13 == 2) {
            gi_13 = k1;
        }
        k0 = k0 + (int)(c1v_13 == 1);
        k1 = k1 + (int)(c1v_13 == 2);
        k2 = k2 + (int)(c1v_13 == 3);
        stg[gi_13] = key_row(pos[13]);
        mbyte[gi_13] = (uint8_t)(m4[3] >> 8 & 255);
    }
    unsigned int c1v_14 = cls[3] >> 4 & 3;
    if (c1v_14 != 0) {
        int gi_14 = k2;
        if (c1v_14 == 1) {
            gi_14 = k0;
        }
        if (c1v_14 == 2) {
            gi_14 = k1;
        }
        k0 = k0 + (int)(c1v_14 == 1);
        k1 = k1 + (int)(c1v_14 == 2);
        k2 = k2 + (int)(c1v_14 == 3);
        stg[gi_14] = key_row(pos[14]);
        mbyte[gi_14] = (uint8_t)(m4[3] >> 16 & 255);
    }
    unsigned int c1v_15 = cls[3] >> 6 & 3;
    if (c1v_15 != 0) {
        int gi_15 = k2;
        if (c1v_15 == 1) {
            gi_15 = k0;
        }
        if (c1v_15 == 2) {
            gi_15 = k1;
        }
        k0 = k0 + (int)(c1v_15 == 1);
        k1 = k1 + (int)(c1v_15 == 2);
        k2 = k2 + (int)(c1v_15 == 3);
        stg[gi_15] = key_row(pos[15]);
        mbyte[gi_15] = (uint8_t)(m4[3] >> 24 & 255);
    }
    unsigned int c1v_16 = cls[4] & 3;
    if (c1v_16 != 0) {
        int gi_16 = k2;
        if (c1v_16 == 1) {
            gi_16 = k0;
        }
        if (c1v_16 == 2) {
            gi_16 = k1;
        }
        k0 = k0 + (int)(c1v_16 == 1);
        k1 = k1 + (int)(c1v_16 == 2);
        k2 = k2 + (int)(c1v_16 == 3);
        stg[gi_16] = key_row(pos[16]);
        mbyte[gi_16] = (uint8_t)(m4[4] & 255);
    }
    unsigned int c1v_17 = cls[4] >> 2 & 3;
    if (c1v_17 != 0) {
        int gi_17 = k2;
        if (c1v_17 == 1) {
            gi_17 = k0;
        }
        if (c1v_17 == 2) {
            gi_17 = k1;
        }
        k0 = k0 + (int)(c1v_17 == 1);
        k1 = k1 + (int)(c1v_17 == 2);
        k2 = k2 + (int)(c1v_17 == 3);
        stg[gi_17] = key_row(pos[17]);
        mbyte[gi_17] = (uint8_t)(m4[4] >> 8 & 255);
    }
    unsigned int c1v_18 = cls[4] >> 4 & 3;
    if (c1v_18 != 0) {
        int gi_18 = k2;
        if (c1v_18 == 1) {
            gi_18 = k0;
        }
        if (c1v_18 == 2) {
            gi_18 = k1;
        }
        k0 = k0 + (int)(c1v_18 == 1);
        k1 = k1 + (int)(c1v_18 == 2);
        k2 = k2 + (int)(c1v_18 == 3);
        stg[gi_18] = key_row(pos[18]);
        mbyte[gi_18] = (uint8_t)(m4[4] >> 16 & 255);
    }
    unsigned int c1v_19 = cls[4] >> 6 & 3;
    if (c1v_19 != 0) {
        int gi_19 = k2;
        if (c1v_19 == 1) {
            gi_19 = k0;
        }
        if (c1v_19 == 2) {
            gi_19 = k1;
        }
        k0 = k0 + (int)(c1v_19 == 1);
        k1 = k1 + (int)(c1v_19 == 2);
        k2 = k2 + (int)(c1v_19 == 3);
        stg[gi_19] = key_row(pos[19]);
        mbyte[gi_19] = (uint8_t)(m4[4] >> 24 & 255);
    }
    unsigned int c1v_20 = cls[5] & 3;
    if (c1v_20 != 0) {
        int gi_20 = k2;
        if (c1v_20 == 1) {
            gi_20 = k0;
        }
        if (c1v_20 == 2) {
            gi_20 = k1;
        }
        k0 = k0 + (int)(c1v_20 == 1);
        k1 = k1 + (int)(c1v_20 == 2);
        k2 = k2 + (int)(c1v_20 == 3);
        stg[gi_20] = key_row(pos[20]);
        mbyte[gi_20] = (uint8_t)(m4[5] & 255);
    }
    unsigned int c1v_21 = cls[5] >> 2 & 3;
    if (c1v_21 != 0) {
        int gi_21 = k2;
        if (c1v_21 == 1) {
            gi_21 = k0;
        }
        if (c1v_21 == 2) {
            gi_21 = k1;
        }
        k0 = k0 + (int)(c1v_21 == 1);
        k1 = k1 + (int)(c1v_21 == 2);
        k2 = k2 + (int)(c1v_21 == 3);
        stg[gi_21] = key_row(pos[21]);
        mbyte[gi_21] = (uint8_t)(m4[5] >> 8 & 255);
    }
    unsigned int c1v_22 = cls[5] >> 4 & 3;
    if (c1v_22 != 0) {
        int gi_22 = k2;
        if (c1v_22 == 1) {
            gi_22 = k0;
        }
        if (c1v_22 == 2) {
            gi_22 = k1;
        }
        k0 = k0 + (int)(c1v_22 == 1);
        k1 = k1 + (int)(c1v_22 == 2);
        k2 = k2 + (int)(c1v_22 == 3);
        stg[gi_22] = key_row(pos[22]);
        mbyte[gi_22] = (uint8_t)(m4[5] >> 16 & 255);
    }
    unsigned int c1v_23 = cls[5] >> 6 & 3;
    if (c1v_23 != 0) {
        int gi_23 = k2;
        if (c1v_23 == 1) {
            gi_23 = k0;
        }
        if (c1v_23 == 2) {
            gi_23 = k1;
        }
        k0 = k0 + (int)(c1v_23 == 1);
        k1 = k1 + (int)(c1v_23 == 2);
        k2 = k2 + (int)(c1v_23 == 3);
        stg[gi_23] = key_row(pos[23]);
        mbyte[gi_23] = (uint8_t)(m4[5] >> 24 & 255);
    }
    unsigned int c1v_24 = cls[6] & 3;
    if (c1v_24 != 0) {
        int gi_24 = k2;
        if (c1v_24 == 1) {
            gi_24 = k0;
        }
        if (c1v_24 == 2) {
            gi_24 = k1;
        }
        k0 = k0 + (int)(c1v_24 == 1);
        k1 = k1 + (int)(c1v_24 == 2);
        k2 = k2 + (int)(c1v_24 == 3);
        stg[gi_24] = key_row(pos[24]);
        mbyte[gi_24] = (uint8_t)(m4[6] & 255);
    }
    unsigned int c1v_25 = cls[6] >> 2 & 3;
    if (c1v_25 != 0) {
        int gi_25 = k2;
        if (c1v_25 == 1) {
            gi_25 = k0;
        }
        if (c1v_25 == 2) {
            gi_25 = k1;
        }
        k0 = k0 + (int)(c1v_25 == 1);
        k1 = k1 + (int)(c1v_25 == 2);
        k2 = k2 + (int)(c1v_25 == 3);
        stg[gi_25] = key_row(pos[25]);
        mbyte[gi_25] = (uint8_t)(m4[6] >> 8 & 255);
    }
    unsigned int c1v_26 = cls[6] >> 4 & 3;
    if (c1v_26 != 0) {
        int gi_26 = k2;
        if (c1v_26 == 1) {
            gi_26 = k0;
        }
        if (c1v_26 == 2) {
            gi_26 = k1;
        }
        k0 = k0 + (int)(c1v_26 == 1);
        k1 = k1 + (int)(c1v_26 == 2);
        k2 = k2 + (int)(c1v_26 == 3);
        stg[gi_26] = key_row(pos[26]);
        mbyte[gi_26] = (uint8_t)(m4[6] >> 16 & 255);
    }
    unsigned int c1v_27 = cls[6] >> 6 & 3;
    if (c1v_27 != 0) {
        int gi_27 = k2;
        if (c1v_27 == 1) {
            gi_27 = k0;
        }
        if (c1v_27 == 2) {
            gi_27 = k1;
        }
        k0 = k0 + (int)(c1v_27 == 1);
        k1 = k1 + (int)(c1v_27 == 2);
        k2 = k2 + (int)(c1v_27 == 3);
        stg[gi_27] = key_row(pos[27]);
        mbyte[gi_27] = (uint8_t)(m4[6] >> 24 & 255);
    }
    unsigned int c1v_28 = cls[7] & 3;
    if (c1v_28 != 0) {
        int gi_28 = k2;
        if (c1v_28 == 1) {
            gi_28 = k0;
        }
        if (c1v_28 == 2) {
            gi_28 = k1;
        }
        k0 = k0 + (int)(c1v_28 == 1);
        k1 = k1 + (int)(c1v_28 == 2);
        k2 = k2 + (int)(c1v_28 == 3);
        stg[gi_28] = key_row(pos[28]);
        mbyte[gi_28] = (uint8_t)(m4[7] & 255);
    }
    unsigned int c1v_29 = cls[7] >> 2 & 3;
    if (c1v_29 != 0) {
        int gi_29 = k2;
        if (c1v_29 == 1) {
            gi_29 = k0;
        }
        if (c1v_29 == 2) {
            gi_29 = k1;
        }
        k0 = k0 + (int)(c1v_29 == 1);
        k1 = k1 + (int)(c1v_29 == 2);
        k2 = k2 + (int)(c1v_29 == 3);
        stg[gi_29] = key_row(pos[29]);
        mbyte[gi_29] = (uint8_t)(m4[7] >> 8 & 255);
    }
    unsigned int c1v_30 = cls[7] >> 4 & 3;
    if (c1v_30 != 0) {
        int gi_30 = k2;
        if (c1v_30 == 1) {
            gi_30 = k0;
        }
        if (c1v_30 == 2) {
            gi_30 = k1;
        }
        k0 = k0 + (int)(c1v_30 == 1);
        k1 = k1 + (int)(c1v_30 == 2);
        k2 = k2 + (int)(c1v_30 == 3);
        stg[gi_30] = key_row(pos[30]);
        mbyte[gi_30] = (uint8_t)(m4[7] >> 16 & 255);
    }
    unsigned int c1v_31 = cls[7] >> 6 & 3;
    if (c1v_31 != 0) {
        int gi_31 = k2;
        if (c1v_31 == 1) {
            gi_31 = k0;
        }
        if (c1v_31 == 2) {
            gi_31 = k1;
        }
        k0 = k0 + (int)(c1v_31 == 1);
        k1 = k1 + (int)(c1v_31 == 2);
        k2 = k2 + (int)(c1v_31 == 3);
        stg[gi_31] = key_row(pos[31]);
        mbyte[gi_31] = (uint8_t)(m4[7] >> 24 & 255);
    }
    #pragma unroll 1
    for (int k = c0n + tid_1; k < nb * 64; k += 512) {
        stg[k] = pad_row;
    }
    #pragma unroll 1
    for (int k_1 = c1n + tid_1; k_1 < n1 * 64; k_1 += 512) {
        stg[nb * 64 + k_1] = pad_row;
    }
    #pragma unroll 1
    for (int k_2 = c2n + tid_1; k_2 < n2 * 64; k_2 += 512) {
        stg[(nb + n1) * 64 + k_2] = pad_row;
    }
    int _max_9 = ((n1) > (n2) ? (n1) : (n2));
    int _max_8 = ((nb) > (_max_9) ? (nb) : (_max_9));
    if (tid_1 < _max_8) {
        int _min_10 = ((tid_1) < (nb) ? (tid_1) : (nb));
        int _min_11 = ((tid_1) < (n1) ? (tid_1) : (n1));
        int _min_12 = ((tid_1) < (n2) ? (tid_1) : (n2));
        int st = _min_10 + _min_11 + _min_12;
        if (tid_1 < nb) {
            sch[st] = (unsigned int)tid_1;
            st = st + 1;
        }
        if (tid_1 < n1) {
            sch[st] = (unsigned int)(nb + tid_1);
            st = st + 1;
        }
        if (tid_1 < n2) {
            sch[st] = (unsigned int)(nb + n1 + tid_1);
        }
    }
    __syncthreads();
    unsigned int vec[4];
    #pragma unroll 1
    for (int i_2 = tid_1; i_2 < nt * 16; i_2 += 512) {
        unsigned int src_tile = sch[i_2 >> 4];
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&vec[0])), "=r"(*reinterpret_cast<uint32_t*>(&vec[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vec[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vec[(0) + 3]))
            : "r"(stg_addr + src_tile * 256 + (unsigned int)(16 * (i_2 & 15))));
        {
            auto _gst_13 = ulq;
            __builtin_assume(__isGlobal(_gst_13));
            reinterpret_cast<int4*>(_gst_13 + (4 * i_2))[0] = reinterpret_cast<int4*>(vec)[0];
        }
    }
    unsigned int* mbq = reinterpret_cast<unsigned int*>(mb + ((long long)q * 16512));
    #pragma unroll 1
    for (int i_3 = tid_1; i_3 < nt * 4; i_3 += 512) {
        unsigned int src_m = sch[i_3 >> 2];
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&vec[0])), "=r"(*reinterpret_cast<uint32_t*>(&vec[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vec[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vec[(0) + 3]))
            : "r"(mbyte_addr + src_m * 64 + (unsigned int)(16 * (i_3 & 3))));
        {
            auto _gst_14 = mbq;
            __builtin_assume(__isGlobal(_gst_14));
            reinterpret_cast<int4*>(_gst_14 + (4 * i_3))[0] = reinterpret_cast<int4*>(vec)[0];
        }
    }
    if (tid_1 == 0) {
        nt_g[q] = nt;
    }
}

} // extern "C"

