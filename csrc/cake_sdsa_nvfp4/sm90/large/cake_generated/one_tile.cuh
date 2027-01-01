#include <cooperative_groups.h>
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
#define NUM_CV_PIPE_STAGES 1
#define SMEM_SCV_OFF 1024
#define SMEM_SCV_STAGE_BYTES 16384
#define SMEM_SCV_STRIDE 16384
#define SMEM_SRAW_OFF 17408
#define SMEM_SRAW_STAGE_BYTES 24576
#define SMEM_SRAW_STRIDE 24576
#define SMEM_STAB_OFF 41984
#define SMEM_STAB_STAGE_BYTES 2048
#define SMEM_STAB_STRIDE 2048
#define SMEM_SLIST_OFF 44032
#define SMEM_SLIST_STAGE_BYTES 128
#define SMEM_SLIST_STRIDE 128
#define SMEM_SOFF_OFF 44160
#define SMEM_SOFF_STAGE_BYTES 128
#define SMEM_SOFF_STRIDE 128
#define SMEM_SVB_OFF 44288
#define SMEM_SVB_STAGE_BYTES 8
#define SMEM_SVB_STRIDE 8
#define SMEM_STOK_OFF 44296
#define SMEM_STOK_STAGE_BYTES 32
#define SMEM_STOK_STRIDE 32
#define SMEM_SBT_OFF 29696
#define SMEM_SBT_STAGE_BYTES 12288
#define SMEM_SBT_STRIDE 12288
#define SMEM_SRED_OFF 1024
#define SMEM_SRED_STAGE_BYTES 32896
#define SMEM_SRED_STRIDE 32896
#define SMEM_TOTAL 44416
#define THREADS 256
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



__device__ __forceinline__ float mul_f32_rn_noftz(float a, float b) {
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

extern "C" {

__global__ __launch_bounds__(256, LAUNCH_MIN_BLOCKS) void
kernel_kf_cake_one_tile(uint8_t* __restrict__ q, uint8_t* __restrict__ kv, int* __restrict__ pos, int* __restrict__ bt, unsigned int* __restrict__ out, float* __restrict__ ws, unsigned int* __restrict__ cnt, float sc1, float sc2, int rows, int tw, int S, int nh)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int mbar_base = smem;
    #define full_addr (mbar_base + 0)
    #define empty_addr (mbar_base + 8)
    #define raw_full_addr (mbar_base + 16)
    #define raw_empty_addr (mbar_base + 32)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Kernel setup ops
    uint8_t* sCV = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int sCV_addr = smem + 1024;
    uint8_t* sRaw = reinterpret_cast<uint8_t*>(smem_raw + 17408);
    const int sRaw_addr = smem + 17408;
    unsigned int* sTab = reinterpret_cast<unsigned int*>(smem_raw + 41984);
    const int sTab_addr = smem + 41984;
    int* sList = reinterpret_cast<int*>(smem_raw + 44032);
    const int sList_addr = smem + 44032;
    unsigned int* sOff = reinterpret_cast<unsigned int*>(smem_raw + 44160);
    const int sOff_addr = smem + 44160;
    unsigned int* sVb = reinterpret_cast<unsigned int*>(smem_raw + 44288);
    const int sVb_addr = smem + 44288;
    unsigned int* sTok = reinterpret_cast<unsigned int*>(smem_raw + 44296);
    const int sTok_addr = smem + 44296;
    int* sBt = reinterpret_cast<int*>(smem_raw + 29696);
    const int sBt_addr = smem + 29696;
    float* sRed = reinterpret_cast<float*>(smem_raw + 1024);
    const int sRed_addr = smem + 1024;

    // Mbarrier init (4 pipeline groups, 0 ordered-sequence groups, 6 barriers)
    // Mbarriers at smem_raw[0..48)

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // --- pipeline 'cv_pipe' ---
            // full: 1 barriers, init_count=128
            mbarrier_init(smem + 0, 128);
            // empty: 1 barriers, init_count=128
            mbarrier_init(smem + 8, 128);
            // raw_full: 2 barriers, init_count=132
            mbarrier_init(smem + 16, 132);
            mbarrier_init(smem + 24, 132);
            // raw_empty: 2 barriers, init_count=128
            mbarrier_init(smem + 32, 128);
            mbarrier_init(smem + 40, 128);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncthreads();

    // Kernel post-init ops
    int row = 0;
    int jsplit = blockIdx.x;
    int b = 0;
    int lo = jsplit * 32;
    int n = 32;
    int ntiles = 1;
    int splits = 64;

    // ---- Role: cons ----
    if (warp <= 3) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 216;");
        { // cons_main
            long long q_row = (long long)row * (long long)nh * 256;
            int wq = warp;
            int g = lane >> 2;
            int qd = lane & 3;
            unsigned int qa[32] = {0};
            int h = 8 * wq + g;
            if (h < nh) {
                uint8_t* q_head = q + q_row + (long long)(h * 256);
                {
                    qa[0] = *reinterpret_cast<const unsigned int*>(q_head + (long long)(4 * qd) + 0);
                }
                {
                    qa[2] = *reinterpret_cast<const unsigned int*>(q_head + (long long)(16 + 4 * qd) + 0);
                }
                {
                    qa[4] = *reinterpret_cast<const unsigned int*>(q_head + (long long)(32 + 4 * qd) + 0);
                }
                {
                    qa[6] = *reinterpret_cast<const unsigned int*>(q_head + (long long)(48 + 4 * qd) + 0);
                }
                {
                    qa[8] = *reinterpret_cast<const unsigned int*>(q_head + (long long)(64 + 4 * qd) + 0);
                }
                {
                    qa[10] = *reinterpret_cast<const unsigned int*>(q_head + (long long)(80 + 4 * qd) + 0);
                }
                {
                    qa[12] = *reinterpret_cast<const unsigned int*>(q_head + (long long)(96 + 4 * qd) + 0);
                }
                {
                    qa[14] = *reinterpret_cast<const unsigned int*>(q_head + (long long)(112 + 4 * qd) + 0);
                }
                {
                    qa[16] = *reinterpret_cast<const unsigned int*>(q_head + (long long)(128 + 4 * qd) + 0);
                }
                {
                    qa[18] = *reinterpret_cast<const unsigned int*>(q_head + (long long)(144 + 4 * qd) + 0);
                }
                {
                    qa[20] = *reinterpret_cast<const unsigned int*>(q_head + (long long)(160 + 4 * qd) + 0);
                }
                {
                    qa[22] = *reinterpret_cast<const unsigned int*>(q_head + (long long)(176 + 4 * qd) + 0);
                }
                {
                    qa[24] = *reinterpret_cast<const unsigned int*>(q_head + (long long)(192 + 4 * qd) + 0);
                }
                {
                    qa[26] = *reinterpret_cast<const unsigned int*>(q_head + (long long)(208 + 4 * qd) + 0);
                }
                {
                    qa[28] = *reinterpret_cast<const unsigned int*>(q_head + (long long)(224 + 4 * qd) + 0);
                }
                {
                    qa[30] = *reinterpret_cast<const unsigned int*>(q_head + (long long)(240 + 4 * qd) + 0);
                }
            }
            float o[128];
            float sacc[16];
            unsigned int pr[4];
            float mrun = -CUDART_INF_F;
            float lrun = 0.0f;
            unsigned int _phase_full = 0;
            #pragma unroll 1
            for (int i = 0; i < ntiles; i++) {
                mbarrier_wait(full_addr, _phase_full);
                unsigned int cv = sCV_addr + 0 * 16384;
                unsigned long long k_desc = (unsigned long long)((cv + 0 & 262143) >> 4 | 2097152) | 34359738368;
                unsigned long long v_desc = (unsigned long long)((cv + 8192 & 262143) >> 4 | 16777216) | 34359738368;
                asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\nwgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1;\n}\n"
                    : "=f"(sacc[0]), "=f"(sacc[1]), "=f"(sacc[2]), "=f"(sacc[3]), "=f"(sacc[4]), "=f"(sacc[5]), "=f"(sacc[6]), "=f"(sacc[7]), "=f"(sacc[8]), "=f"(sacc[9]), "=f"(sacc[10]), "=f"(sacc[11]), "=f"(sacc[12]), "=f"(sacc[13]), "=f"(sacc[14]), "=f"(sacc[15])
                    : "r"(qa[0]), "r"(qa[1]), "r"(qa[2]), "r"(qa[3]), "l"((uint64_t)(k_desc + 0))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1;\n}\n"
                    : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3]), "+f"(sacc[4]), "+f"(sacc[5]), "+f"(sacc[6]), "+f"(sacc[7]), "+f"(sacc[8]), "+f"(sacc[9]), "+f"(sacc[10]), "+f"(sacc[11]), "+f"(sacc[12]), "+f"(sacc[13]), "+f"(sacc[14]), "+f"(sacc[15])
                    : "r"(qa[4]), "r"(qa[5]), "r"(qa[6]), "r"(qa[7]), "l"((uint64_t)(k_desc + 64))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1;\n}\n"
                    : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3]), "+f"(sacc[4]), "+f"(sacc[5]), "+f"(sacc[6]), "+f"(sacc[7]), "+f"(sacc[8]), "+f"(sacc[9]), "+f"(sacc[10]), "+f"(sacc[11]), "+f"(sacc[12]), "+f"(sacc[13]), "+f"(sacc[14]), "+f"(sacc[15])
                    : "r"(qa[8]), "r"(qa[9]), "r"(qa[10]), "r"(qa[11]), "l"((uint64_t)(k_desc + 128))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1;\n}\n"
                    : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3]), "+f"(sacc[4]), "+f"(sacc[5]), "+f"(sacc[6]), "+f"(sacc[7]), "+f"(sacc[8]), "+f"(sacc[9]), "+f"(sacc[10]), "+f"(sacc[11]), "+f"(sacc[12]), "+f"(sacc[13]), "+f"(sacc[14]), "+f"(sacc[15])
                    : "r"(qa[12]), "r"(qa[13]), "r"(qa[14]), "r"(qa[15]), "l"((uint64_t)(k_desc + 192))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1;\n}\n"
                    : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3]), "+f"(sacc[4]), "+f"(sacc[5]), "+f"(sacc[6]), "+f"(sacc[7]), "+f"(sacc[8]), "+f"(sacc[9]), "+f"(sacc[10]), "+f"(sacc[11]), "+f"(sacc[12]), "+f"(sacc[13]), "+f"(sacc[14]), "+f"(sacc[15])
                    : "r"(qa[16]), "r"(qa[17]), "r"(qa[18]), "r"(qa[19]), "l"((uint64_t)(k_desc + 256))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1;\n}\n"
                    : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3]), "+f"(sacc[4]), "+f"(sacc[5]), "+f"(sacc[6]), "+f"(sacc[7]), "+f"(sacc[8]), "+f"(sacc[9]), "+f"(sacc[10]), "+f"(sacc[11]), "+f"(sacc[12]), "+f"(sacc[13]), "+f"(sacc[14]), "+f"(sacc[15])
                    : "r"(qa[20]), "r"(qa[21]), "r"(qa[22]), "r"(qa[23]), "l"((uint64_t)(k_desc + 320))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1;\n}\n"
                    : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3]), "+f"(sacc[4]), "+f"(sacc[5]), "+f"(sacc[6]), "+f"(sacc[7]), "+f"(sacc[8]), "+f"(sacc[9]), "+f"(sacc[10]), "+f"(sacc[11]), "+f"(sacc[12]), "+f"(sacc[13]), "+f"(sacc[14]), "+f"(sacc[15])
                    : "r"(qa[24]), "r"(qa[25]), "r"(qa[26]), "r"(qa[27]), "l"((uint64_t)(k_desc + 384))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1;\n}\n"
                    : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3]), "+f"(sacc[4]), "+f"(sacc[5]), "+f"(sacc[6]), "+f"(sacc[7]), "+f"(sacc[8]), "+f"(sacc[9]), "+f"(sacc[10]), "+f"(sacc[11]), "+f"(sacc[12]), "+f"(sacc[13]), "+f"(sacc[14]), "+f"(sacc[15])
                    : "r"(qa[28]), "r"(qa[29]), "r"(qa[30]), "r"(qa[31]), "l"((uint64_t)(k_desc + 448))
                    : "memory");
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                asm volatile("" : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3]), "+f"(sacc[4]), "+f"(sacc[5]), "+f"(sacc[6]), "+f"(sacc[7]), "+f"(sacc[8]), "+f"(sacc[9]), "+f"(sacc[10]), "+f"(sacc[11]), "+f"(sacc[12]), "+f"(sacc[13]), "+f"(sacc[14]), "+f"(sacc[15]) :: "memory");
                unsigned int vb0 = sVb[2 * (int)0] >> (unsigned int)(2 * qd);
                float tmax = -CUDART_INF_F;
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    #pragma unroll
                    for (int ee = 0; ee < 2; ee++) {
                        unsigned int vbits = vb0;
                        bool valid = (vbits >> (unsigned int)(8 * (j & 3) + ee) & 1) != 0;
                        float sv = ((valid) ? sacc[4 * j + ee] * sc1 : -CUDART_INF_F);
                        sacc[4 * j + ee] = sv;
                        tmax = fmaxf(tmax, sv);
                    }
                }
                float _shfl_xor_sync_0 = __shfl_xor_sync(0xFFFFFFFF, tmax, 1);
                tmax = fmaxf(tmax, _shfl_xor_sync_0);
                float _shfl_xor_sync_1 = __shfl_xor_sync(0xFFFFFFFF, tmax, 2);
                tmax = fmaxf(tmax, _shfl_xor_sync_1);
                float mnew = ((1) ? tmax : fmaxf(mrun, tmax));
                float muse = ((mnew == -CUDART_INF_F) ? 0.0f : mnew);
                float _exp2_2 = approx_exp2(mrun - muse);
                float alpha = ((1) ? 0.0f : _exp2_2);
                mrun = mnew;
                float mb = muse - 8.807355f;
                float ls = 0.0f;
                #pragma unroll
                for (int j_1 = 0; j_1 < 4; j_1++) {
                    #pragma unroll
                    for (int ee_1 = 0; ee_1 < 2; ee_1++) {
                        float pv = approx_exp2(sacc[4 * j_1 + ee_1] - mb);
                        sacc[4 * j_1 + ee_1] = pv;
                        ls += pv;
                    }
                }
                lrun = ((1) ? ls : lrun * alpha + ls);
                uint16_t _cvt_satfinite_e4m3x2_f32_3;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_3) : "f"(sacc[1]), "f"(sacc[0]));
                uint16_t _cvt_satfinite_e4m3x2_f32_4;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_4) : "f"(sacc[5]), "f"(sacc[4]));
                pr[0] = (unsigned int)_cvt_satfinite_e4m3x2_f32_3 | (unsigned int)_cvt_satfinite_e4m3x2_f32_4 << 16;
                pr[1] = 0;
                uint16_t _cvt_satfinite_e4m3x2_f32_5;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_5) : "f"(sacc[9]), "f"(sacc[8]));
                uint16_t _cvt_satfinite_e4m3x2_f32_6;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_6) : "f"(sacc[13]), "f"(sacc[12]));
                pr[2] = (unsigned int)_cvt_satfinite_e4m3x2_f32_5 | (unsigned int)_cvt_satfinite_e4m3x2_f32_6 << 16;
                pr[3] = 0;
                asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\nwgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1;\n}\n"
                    : "=f"(o[0]), "=f"(o[1]), "=f"(o[2]), "=f"(o[3]), "=f"(o[4]), "=f"(o[5]), "=f"(o[6]), "=f"(o[7]), "=f"(o[8]), "=f"(o[9]), "=f"(o[10]), "=f"(o[11]), "=f"(o[12]), "=f"(o[13]), "=f"(o[14]), "=f"(o[15]), "=f"(o[16]), "=f"(o[17]), "=f"(o[18]), "=f"(o[19]), "=f"(o[20]), "=f"(o[21]), "=f"(o[22]), "=f"(o[23]), "=f"(o[24]), "=f"(o[25]), "=f"(o[26]), "=f"(o[27]), "=f"(o[28]), "=f"(o[29]), "=f"(o[30]), "=f"(o[31]), "=f"(o[32]), "=f"(o[33]), "=f"(o[34]), "=f"(o[35]), "=f"(o[36]), "=f"(o[37]), "=f"(o[38]), "=f"(o[39]), "=f"(o[40]), "=f"(o[41]), "=f"(o[42]), "=f"(o[43]), "=f"(o[44]), "=f"(o[45]), "=f"(o[46]), "=f"(o[47]), "=f"(o[48]), "=f"(o[49]), "=f"(o[50]), "=f"(o[51]), "=f"(o[52]), "=f"(o[53]), "=f"(o[54]), "=f"(o[55]), "=f"(o[56]), "=f"(o[57]), "=f"(o[58]), "=f"(o[59]), "=f"(o[60]), "=f"(o[61]), "=f"(o[62]), "=f"(o[63]), "=f"(o[64]), "=f"(o[65]), "=f"(o[66]), "=f"(o[67]), "=f"(o[68]), "=f"(o[69]), "=f"(o[70]), "=f"(o[71]), "=f"(o[72]), "=f"(o[73]), "=f"(o[74]), "=f"(o[75]), "=f"(o[76]), "=f"(o[77]), "=f"(o[78]), "=f"(o[79]), "=f"(o[80]), "=f"(o[81]), "=f"(o[82]), "=f"(o[83]), "=f"(o[84]), "=f"(o[85]), "=f"(o[86]), "=f"(o[87]), "=f"(o[88]), "=f"(o[89]), "=f"(o[90]), "=f"(o[91]), "=f"(o[92]), "=f"(o[93]), "=f"(o[94]), "=f"(o[95]), "=f"(o[96]), "=f"(o[97]), "=f"(o[98]), "=f"(o[99]), "=f"(o[100]), "=f"(o[101]), "=f"(o[102]), "=f"(o[103]), "=f"(o[104]), "=f"(o[105]), "=f"(o[106]), "=f"(o[107]), "=f"(o[108]), "=f"(o[109]), "=f"(o[110]), "=f"(o[111]), "=f"(o[112]), "=f"(o[113]), "=f"(o[114]), "=f"(o[115]), "=f"(o[116]), "=f"(o[117]), "=f"(o[118]), "=f"(o[119]), "=f"(o[120]), "=f"(o[121]), "=f"(o[122]), "=f"(o[123]), "=f"(o[124]), "=f"(o[125]), "=f"(o[126]), "=f"(o[127])
                    : "r"(pr[0]), "r"(pr[1]), "r"(pr[2]), "r"(pr[3]), "l"((uint64_t)(v_desc))
                    : "memory");
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                asm volatile("" : "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3]), "+f"(o[4]), "+f"(o[5]), "+f"(o[6]), "+f"(o[7]), "+f"(o[8]), "+f"(o[9]), "+f"(o[10]), "+f"(o[11]), "+f"(o[12]), "+f"(o[13]), "+f"(o[14]), "+f"(o[15]), "+f"(o[16]), "+f"(o[17]), "+f"(o[18]), "+f"(o[19]), "+f"(o[20]), "+f"(o[21]), "+f"(o[22]), "+f"(o[23]), "+f"(o[24]), "+f"(o[25]), "+f"(o[26]), "+f"(o[27]), "+f"(o[28]), "+f"(o[29]), "+f"(o[30]), "+f"(o[31]) :: "memory");
                asm volatile("" : "+f"(o[32]), "+f"(o[33]), "+f"(o[34]), "+f"(o[35]), "+f"(o[36]), "+f"(o[37]), "+f"(o[38]), "+f"(o[39]), "+f"(o[40]), "+f"(o[41]), "+f"(o[42]), "+f"(o[43]), "+f"(o[44]), "+f"(o[45]), "+f"(o[46]), "+f"(o[47]), "+f"(o[48]), "+f"(o[49]), "+f"(o[50]), "+f"(o[51]), "+f"(o[52]), "+f"(o[53]), "+f"(o[54]), "+f"(o[55]), "+f"(o[56]), "+f"(o[57]), "+f"(o[58]), "+f"(o[59]), "+f"(o[60]), "+f"(o[61]), "+f"(o[62]), "+f"(o[63]) :: "memory");
                asm volatile("" : "+f"(o[64]), "+f"(o[65]), "+f"(o[66]), "+f"(o[67]), "+f"(o[68]), "+f"(o[69]), "+f"(o[70]), "+f"(o[71]), "+f"(o[72]), "+f"(o[73]), "+f"(o[74]), "+f"(o[75]), "+f"(o[76]), "+f"(o[77]), "+f"(o[78]), "+f"(o[79]), "+f"(o[80]), "+f"(o[81]), "+f"(o[82]), "+f"(o[83]), "+f"(o[84]), "+f"(o[85]), "+f"(o[86]), "+f"(o[87]), "+f"(o[88]), "+f"(o[89]), "+f"(o[90]), "+f"(o[91]), "+f"(o[92]), "+f"(o[93]), "+f"(o[94]), "+f"(o[95]) :: "memory");
                asm volatile("" : "+f"(o[96]), "+f"(o[97]), "+f"(o[98]), "+f"(o[99]), "+f"(o[100]), "+f"(o[101]), "+f"(o[102]), "+f"(o[103]), "+f"(o[104]), "+f"(o[105]), "+f"(o[106]), "+f"(o[107]), "+f"(o[108]), "+f"(o[109]), "+f"(o[110]), "+f"(o[111]), "+f"(o[112]), "+f"(o[113]), "+f"(o[114]), "+f"(o[115]), "+f"(o[116]), "+f"(o[117]), "+f"(o[118]), "+f"(o[119]), "+f"(o[120]), "+f"(o[121]), "+f"(o[122]), "+f"(o[123]), "+f"(o[124]), "+f"(o[125]), "+f"(o[126]), "+f"(o[127]) :: "memory");
                mbarrier_arrive(empty_addr);
                _phase_full ^= 1;
            }
            float _shfl_xor_sync_7 = __shfl_xor_sync(0xFFFFFFFF, lrun, 1);
            lrun += _shfl_xor_sync_7;
            float _shfl_xor_sync_8 = __shfl_xor_sync(0xFFFFFFFF, lrun, 2);
            lrun += _shfl_xor_sync_8;
            int head = 8 * wq + g;
            float ov[8];
            unsigned int ob[4];
            long long wsc = (long long)(head * splits + jsplit) * 256;
            #pragma unroll
            for (int blk = 0; blk < 8; blk++) {
                int I2o = blk >> 2;
                int eo = blk >> 1 & 1;
                int hh = blk & 1;
                #pragma unroll
                for (int kq = 0; kq < 8; kq++) {
                    ov[kq] = o[4 * (16 * I2o + 8 * hh + kq) + eo];
                }
                int d0 = 128 * I2o + 16 * (2 * qd + eo) + 8 * hh;
                if (head < nh) {
                    {
                        float4 _v4 = make_float4(ov[0 + 0], ov[0 + 1], ov[0 + 2], ov[0 + 3]);
                        *reinterpret_cast<float4*>(ws + wsc + (long long)d0) = _v4;
                    }
                }
                if (head < nh) {
                    {
                        float4 _v4 = make_float4(ov[4 + 0], ov[4 + 1], ov[4 + 2], ov[4 + 3]);
                        *reinterpret_cast<float4*>(ws + wsc + (long long)(d0 + 4)) = _v4;
                    }
                }
            }
            if (qd == 0 && head < nh) {
                long long stat_index = (long long)(8192 * splits + 2 * (head * splits + jsplit));
                ws[stat_index] = mrun;
                ws[stat_index + 1] = lrun;
            }
        }
    }
    // ---- Role: conv ----
    if (warp >= 4 && warp <= 7) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 72;");
        { // conv_main
            int ct = tid - 128;
            int cw = ct >> 5;
            int lane_1 = lane;
            long long pos_row = (long long)row * 2048 + (long long)lo;
            long long bt_row = (long long)b * (long long)tw;
            int pv_1[1];
            int pg[1];
            #pragma unroll
            for (int k = 0; k < 1; k++) {
                int e = ct + k * 128;
                pv_1[k] = -1;
                if (e < n) {
                    pv_1[k] = pos[pos_row + (long long)e];
                }
            }
            #pragma unroll
            for (int k_1 = 0; k_1 < 1; k_1++) {
                pg[k_1] = 0;
                if (pv_1[k_1] >= 0) {
                    pg[k_1] = bt[bt_row + (long long)(pv_1[k_1] >> 6)];
                }
            }
            #pragma unroll
            for (int k_2 = 0; k_2 < 1; k_2++) {
                int e_1 = ct + k_2 * 128;
                if (e_1 < ntiles * 32) {
                    sList[e_1] = ((pv_1[k_2] >= 0) ? pg[k_2] * 64 + (pv_1[k_2] & 63) : -1);
                    sOff[e_1] = ((pv_1[k_2] >= 0) ? (unsigned int)pg[k_2] * 1152 + (unsigned int)(pv_1[k_2] & 63) * 8 : 1);
                }
            }
            asm volatile("barrier.sync 1, 128;" ::: "memory");
            unsigned int tab_lane = sTab_addr + (unsigned int)((lane_1 & 0) * 8);
            int dchunk = ct & 7;
            int dkey = ct >> 3;
            uint8_t* kv_lane = kv + (dchunk * 16);
            unsigned int dst_lane = (unsigned int)(dkey * 144 + dchunk * 16);
            int schunk = ct & 3;
            int skey = ct >> 2;
            if (0 < ntiles) {
                unsigned int rs = sRaw_addr + (unsigned int)(0 % 2 * 12288);
                unsigned int off_0 = sOff[dkey];
                unsigned int sz_0 = 16 - ((off_0 & 1) << 4);
                uint8_t* src_0 = kv_lane + ((long long)off_0 * 16);
                unsigned int dst_0 = rs + dst_lane + 0;
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(dst_0), "l"(src_0), "r"(sz_0));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(dst_0 + 5120), "l"(src_0 + 9216), "r"(sz_0));
                unsigned int off_1 = sOff[dkey + 16];
                unsigned int sz_1 = 16 - ((off_1 & 1) << 4);
                uint8_t* src_1 = kv_lane + ((long long)off_1 * 16);
                unsigned int dst_1 = rs + dst_lane + 2304;
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(dst_1), "l"(src_1), "r"(sz_1));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(dst_1 + 5120), "l"(src_1 + 9216), "r"(sz_1));
                int sl2 = sList[skey];
                unsigned int sz2 = ((sl2 >= 0) ? 16 : 0);
                int _max_0 = ((sl2) > (0) ? (sl2) : (0));
                unsigned int slot2 = (unsigned int)_max_0;
                unsigned int tok = slot2 & 63;
                unsigned int pg16 = (slot2 >> 6) * 1152;
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(rs + (unsigned int)(9728 + skey * 80 + schunk * 16)), "l"(kv + ((long long)(pg16 + (tok & 60) + (unsigned int)(1088 + schunk)) * 16)), "r"(sz2));
                if (schunk == 0) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(rs + (unsigned int)(4608 + skey * 16)), "l"(kv + ((long long)(pg16 + tok + 512) * 16)), "r"(sz2));
                }
                unsigned int tbits = (((lane_1 & 3) == 0) ? (tok & 3) << (unsigned int)(2 * (lane_1 >> 2)) : 0);
                unsigned int packed;
                asm volatile("redux.sync.or.b32 %0, %1, 0xffffffff;" : "=r"(packed) : "r"(tbits));
                if (lane_1 == 0) {
                    asm volatile("st.shared.b16 [%0], %1;" :: "r"(sTok_addr + (unsigned int)(cw * 2)), "h"((uint16_t)(packed)) : "memory");
                    mbarrier_arrive(raw_full_addr);
                }
                asm volatile(
                    "{\n\t"
                    "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                    "}"
                    :: "r"(raw_full_addr) : "memory");
            }
            int entry_0 = ct;
            unsigned int sb_0 = (unsigned int)entry_0;
            unsigned int ex_0 = sb_0 >> 3 & 15;
            unsigned int mt_0 = sb_0 & 7;
            float mag_0 = (float)mt_0 * 0.001953125f;
            if (ex_0 != 0) {
                mag_0 = __uint_as_float(ex_0 + 120 << 23 | mt_0 << 20);
            }
            if ((sb_0 & 127) == 127) {
                mag_0 = __uint_as_float(2143289344);
            }
            float sf_0 = (((sb_0 & 128) != 0) ? -mag_0 : mag_0);
            float sixth_0 = __uint_as_float(1042983595);
            float ta_0;
            asm("mul.rn.f32 %0, %1, %2;" : "=f"(ta_0) : "f"(sf_0), "f"(sixth_0));
            float tb_0;
            asm("mul.rn.f32 %0, %1, %2;" : "=f"(tb_0) : "f"(mul_f32_rn_noftz(sf_0, 1.5f)), "f"(sixth_0));
            if (entry_0 < 256) {
                uint16_t _cvt_satfinite_e4m3x2_f32_1;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_1) : "f"(ta_0 * 0.5f), "f"(0.0f));
                uint16_t _cvt_satfinite_e4m3x2_f32_2;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_2) : "f"(tb_0), "f"(ta_0));
                unsigned int tab_lo_0 = (unsigned int)_cvt_satfinite_e4m3x2_f32_1 | (unsigned int)_cvt_satfinite_e4m3x2_f32_2 << 16;
                uint16_t _cvt_satfinite_e4m3x2_f32_3_1;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_3_1) : "f"(tb_0 * 2.0f), "f"(ta_0 * 2.0f));
                uint16_t _cvt_satfinite_e4m3x2_f32_4_1;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_4_1) : "f"(tb_0 * 4.0f), "f"(ta_0 * 4.0f));
                unsigned int tab_hi_0 = (unsigned int)_cvt_satfinite_e4m3x2_f32_3_1 | (unsigned int)_cvt_satfinite_e4m3x2_f32_4_1 << 16;
                #pragma unroll
                for (int rc_0 = 0; rc_0 < 1; rc_0++) {
                    int cpy_0 = rc_0 + lane_1 & 0;
                    asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(sTab_addr + (unsigned int)((entry_0 + cpy_0) * 8)), "r"(tab_lo_0), "r"(tab_hi_0) : "memory");
                }
            }
            int entry_1 = ct + 128;
            unsigned int sb_1 = (unsigned int)entry_1;
            unsigned int ex_1 = sb_1 >> 3 & 15;
            unsigned int mt_1 = sb_1 & 7;
            float mag_1 = (float)mt_1 * 0.001953125f;
            if (ex_1 != 0) {
                mag_1 = __uint_as_float(ex_1 + 120 << 23 | mt_1 << 20);
            }
            if ((sb_1 & 127) == 127) {
                mag_1 = __uint_as_float(2143289344);
            }
            float sf_1 = (((sb_1 & 128) != 0) ? -mag_1 : mag_1);
            float sixth_1 = __uint_as_float(1042983595);
            float ta_1;
            asm("mul.rn.f32 %0, %1, %2;" : "=f"(ta_1) : "f"(sf_1), "f"(sixth_1));
            float tb_1;
            asm("mul.rn.f32 %0, %1, %2;" : "=f"(tb_1) : "f"(mul_f32_rn_noftz(sf_1, 1.5f)), "f"(sixth_1));
            if (entry_1 < 256) {
                uint16_t _cvt_satfinite_e4m3x2_f32_5_1;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_5_1) : "f"(ta_1 * 0.5f), "f"(0.0f));
                uint16_t _cvt_satfinite_e4m3x2_f32_6_1;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_6_1) : "f"(tb_1), "f"(ta_1));
                unsigned int tab_lo_1 = (unsigned int)_cvt_satfinite_e4m3x2_f32_5_1 | (unsigned int)_cvt_satfinite_e4m3x2_f32_6_1 << 16;
                uint16_t _cvt_satfinite_e4m3x2_f32_7;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_7) : "f"(tb_1 * 2.0f), "f"(ta_1 * 2.0f));
                uint16_t _cvt_satfinite_e4m3x2_f32_8;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_8) : "f"(tb_1 * 4.0f), "f"(ta_1 * 4.0f));
                unsigned int tab_hi_1 = (unsigned int)_cvt_satfinite_e4m3x2_f32_7 | (unsigned int)_cvt_satfinite_e4m3x2_f32_8 << 16;
                #pragma unroll
                for (int rc_1 = 0; rc_1 < 1; rc_1++) {
                    int cpy_1 = rc_1 + lane_1 & 0;
                    asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(sTab_addr + (unsigned int)((entry_1 + cpy_1) * 8)), "r"(tab_lo_1), "r"(tab_hi_1) : "memory");
                }
            }
            asm volatile("barrier.sync 1, 128;" ::: "memory");
            unsigned int _phase_empty = 1;
            #pragma unroll 1
            for (int i_1 = 0; i_1 < ntiles; i_1++) {
                int _stage_raw_full = (int)((unsigned int)i_1 % 2);
                int _parity_raw_full = (int)((unsigned int)i_1 / 2 % 2);
                mbarrier_wait(raw_full_addr + (_stage_raw_full) * 8, _parity_raw_full);
                mbarrier_wait(empty_addr, _phase_empty);
                unsigned int rs_1 = sRaw_addr + (unsigned int)(i_1 % 2 * 12288);
                unsigned int cv_1 = sCV_addr + 0 * 16384;
                int c2 = cw;
                int key = lane_1;
                unsigned int rw[8];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&rw[0])), "=r"(*reinterpret_cast<uint32_t*>(&rw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rw[(0) + 3]))
                    : "r"(rs_1 + (unsigned int)(key * 144 + c2 * 32)));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&rw[4])), "=r"(*reinterpret_cast<uint32_t*>(&rw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rw[(4) + 3]))
                    : "r"(rs_1 + (unsigned int)(key * 144 + c2 * 32 + 16)));
                unsigned int scw[1];
                asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&scw[0])) : "r"(rs_1 + (unsigned int)(4608 + key * 16 + 4 * c2)));
                unsigned int ko[16];
                unsigned int sbyte_0 = scw[0] >> 0 & 255;
                unsigned int tt_0[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&tt_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&tt_0[(0) + 1]))
                    : "r"(tab_lane + sbyte_0 * 8));
                unsigned int tlo_0 = tt_0[0];
                unsigned int thi_0 = tt_0[1];
                unsigned int o0_0 = 0;
                unsigned int o1_0 = 0;
                unsigned int sel = rw[0] & 2004318071;
                unsigned int ws4 = rw[0] << 4;
                uint32_t _prmt_9;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_9) : "r"(tlo_0), "r"(thi_0), "r"(sel));
                uint32_t _prmt_10;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_10) : "r"(rw[0]), "r"(ws4));
                o0_0 = _prmt_9 ^ _prmt_10 & 2155905152u;
                uint32_t _prmt_11;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_11) : "r"(tlo_0), "r"(thi_0), "r"(sel >> 16));
                uint32_t _prmt_12;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_12) : "r"(rw[0]), "r"(ws4));
                o1_0 = _prmt_11 ^ _prmt_12 & 2155905152u;
                ko[0] = o0_0;
                ko[1] = o1_0;
                unsigned int o0_1 = 0;
                unsigned int o1_1 = 0;
                unsigned int sel_0 = rw[1] & 2004318071;
                unsigned int ws4_0 = rw[1] << 4;
                uint32_t _prmt_13;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_13) : "r"(tlo_0), "r"(thi_0), "r"(sel_0));
                uint32_t _prmt_14;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_14) : "r"(rw[1]), "r"(ws4_0));
                o0_1 = _prmt_13 ^ _prmt_14 & 2155905152u;
                uint32_t _prmt_15;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_15) : "r"(tlo_0), "r"(thi_0), "r"(sel_0 >> 16));
                uint32_t _prmt_16;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_16) : "r"(rw[1]), "r"(ws4_0));
                o1_1 = _prmt_15 ^ _prmt_16 & 2155905152u;
                ko[2] = o0_1;
                ko[3] = o1_1;
                unsigned int sbyte_1 = scw[0] >> 8 & 255;
                unsigned int tt_1[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&tt_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&tt_1[(0) + 1]))
                    : "r"(tab_lane + sbyte_1 * 8));
                unsigned int tlo_1 = tt_1[0];
                unsigned int thi_1 = tt_1[1];
                unsigned int o0_2 = 0;
                unsigned int o1_2 = 0;
                unsigned int sel_1 = rw[2] & 2004318071;
                unsigned int ws4_1 = rw[2] << 4;
                uint32_t _prmt_17;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_17) : "r"(tlo_1), "r"(thi_1), "r"(sel_1));
                uint32_t _prmt_18;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_18) : "r"(rw[2]), "r"(ws4_1));
                o0_2 = _prmt_17 ^ _prmt_18 & 2155905152u;
                uint32_t _prmt_19;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_19) : "r"(tlo_1), "r"(thi_1), "r"(sel_1 >> 16));
                uint32_t _prmt_20;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_20) : "r"(rw[2]), "r"(ws4_1));
                o1_2 = _prmt_19 ^ _prmt_20 & 2155905152u;
                ko[4] = o0_2;
                ko[5] = o1_2;
                unsigned int o0_3 = 0;
                unsigned int o1_3 = 0;
                unsigned int sel_2 = rw[3] & 2004318071;
                unsigned int ws4_2 = rw[3] << 4;
                uint32_t _prmt_21;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_21) : "r"(tlo_1), "r"(thi_1), "r"(sel_2));
                uint32_t _prmt_22;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_22) : "r"(rw[3]), "r"(ws4_2));
                o0_3 = _prmt_21 ^ _prmt_22 & 2155905152u;
                uint32_t _prmt_23;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_23) : "r"(tlo_1), "r"(thi_1), "r"(sel_2 >> 16));
                uint32_t _prmt_24;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_24) : "r"(rw[3]), "r"(ws4_2));
                o1_3 = _prmt_23 ^ _prmt_24 & 2155905152u;
                ko[6] = o0_3;
                ko[7] = o1_3;
                unsigned int sbyte_2 = scw[0] >> 16 & 255;
                unsigned int tt_2[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&tt_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&tt_2[(0) + 1]))
                    : "r"(tab_lane + sbyte_2 * 8));
                unsigned int tlo_2 = tt_2[0];
                unsigned int thi_2 = tt_2[1];
                unsigned int o0_4 = 0;
                unsigned int o1_4 = 0;
                unsigned int sel_3 = rw[4] & 2004318071;
                unsigned int ws4_3 = rw[4] << 4;
                uint32_t _prmt_25;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_25) : "r"(tlo_2), "r"(thi_2), "r"(sel_3));
                uint32_t _prmt_26;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_26) : "r"(rw[4]), "r"(ws4_3));
                o0_4 = _prmt_25 ^ _prmt_26 & 2155905152u;
                uint32_t _prmt_27;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_27) : "r"(tlo_2), "r"(thi_2), "r"(sel_3 >> 16));
                uint32_t _prmt_28;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_28) : "r"(rw[4]), "r"(ws4_3));
                o1_4 = _prmt_27 ^ _prmt_28 & 2155905152u;
                ko[8] = o0_4;
                ko[9] = o1_4;
                unsigned int o0_5 = 0;
                unsigned int o1_5 = 0;
                unsigned int sel_4 = rw[5] & 2004318071;
                unsigned int ws4_4 = rw[5] << 4;
                uint32_t _prmt_29;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_29) : "r"(tlo_2), "r"(thi_2), "r"(sel_4));
                uint32_t _prmt_30;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_30) : "r"(rw[5]), "r"(ws4_4));
                o0_5 = _prmt_29 ^ _prmt_30 & 2155905152u;
                uint32_t _prmt_31;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_31) : "r"(tlo_2), "r"(thi_2), "r"(sel_4 >> 16));
                uint32_t _prmt_32;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_32) : "r"(rw[5]), "r"(ws4_4));
                o1_5 = _prmt_31 ^ _prmt_32 & 2155905152u;
                ko[10] = o0_5;
                ko[11] = o1_5;
                unsigned int sbyte_3 = scw[0] >> 24 & 255;
                unsigned int tt_3[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&tt_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&tt_3[(0) + 1]))
                    : "r"(tab_lane + sbyte_3 * 8));
                unsigned int tlo_3 = tt_3[0];
                unsigned int thi_3 = tt_3[1];
                unsigned int o0_6 = 0;
                unsigned int o1_6 = 0;
                unsigned int sel_5 = rw[6] & 2004318071;
                unsigned int ws4_5 = rw[6] << 4;
                uint32_t _prmt_33;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_33) : "r"(tlo_3), "r"(thi_3), "r"(sel_5));
                uint32_t _prmt_34;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_34) : "r"(rw[6]), "r"(ws4_5));
                o0_6 = _prmt_33 ^ _prmt_34 & 2155905152u;
                uint32_t _prmt_35;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_35) : "r"(tlo_3), "r"(thi_3), "r"(sel_5 >> 16));
                uint32_t _prmt_36;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_36) : "r"(rw[6]), "r"(ws4_5));
                o1_6 = _prmt_35 ^ _prmt_36 & 2155905152u;
                ko[12] = o0_6;
                ko[13] = o1_6;
                unsigned int o0_7 = 0;
                unsigned int o1_7 = 0;
                unsigned int sel_6 = rw[7] & 2004318071;
                unsigned int ws4_6 = rw[7] << 4;
                uint32_t _prmt_37;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_37) : "r"(tlo_3), "r"(thi_3), "r"(sel_6));
                uint32_t _prmt_38;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_38) : "r"(rw[7]), "r"(ws4_6));
                o0_7 = _prmt_37 ^ _prmt_38 & 2155905152u;
                uint32_t _prmt_39;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_39) : "r"(tlo_3), "r"(thi_3), "r"(sel_6 >> 16));
                uint32_t _prmt_40;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_40) : "r"(rw[7]), "r"(ws4_6));
                o1_7 = _prmt_39 ^ _prmt_40 & 2155905152u;
                ko[14] = o0_7;
                ko[15] = o1_7;
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(cv_1 + (unsigned int)(4 * c2 * 512 + key * 16)), "r"(ko[0]), "r"(ko[1]), "r"(ko[2]), "r"(ko[3]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(cv_1 + (unsigned int)((4 * c2 + 1) * 512 + key * 16)), "r"(ko[4]), "r"(ko[5]), "r"(ko[6]), "r"(ko[7]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(cv_1 + (unsigned int)((4 * c2 + 2) * 512 + key * 16)), "r"(ko[8]), "r"(ko[9]), "r"(ko[10]), "r"(ko[11]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(cv_1 + (unsigned int)((4 * c2 + 3) * 512 + key * 16)), "r"(ko[12]), "r"(ko[13]), "r"(ko[14]), "r"(ko[15]) : "memory");
                int I2 = cw & 1;
                int C = cw >> 1;
                int r = lane_1 >> 2;
                int qq = lane_1 & 3;
                unsigned int xv[16];
                unsigned int vd_base = rs_1 + (unsigned int)(5120 + 64 * I2 + 8 * r + (16 * C + 2 * qq) * 144);
                unsigned int vs_base = rs_1 + (unsigned int)(9728 + (2 * I2 + (r >> 2)) * 16 + (r & 3) * 4 + (16 * C + 2 * qq) * 80);
                unsigned int tq = sTok[i_1 % 2 * 4 + C] >> (unsigned int)(4 * qq);
                unsigned int vw_0[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw_0[(0) + 1]))
                    : "r"(vd_base + 0));
                unsigned int vtok_0 = tq >> 0 & 3;
                unsigned int vsb_0[1];
                asm volatile("ld.shared.u8 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&vsb_0[0])) : "r"(vs_base + 0 + vtok_0));
                unsigned int vt2_0[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vt2_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&vt2_0[(0) + 1]))
                    : "r"(tab_lane + vsb_0[0] * 8));
                unsigned int vlo_0 = vt2_0[0];
                unsigned int vhi_0 = vt2_0[1];
                unsigned int p0_0 = 0;
                unsigned int p1_0 = 0;
                unsigned int sel_7 = vw_0[0] & 2004318071;
                unsigned int ws4_7 = vw_0[0] << 4;
                uint32_t _prmt_41;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_41) : "r"(vlo_0), "r"(vhi_0), "r"(sel_7));
                uint32_t _prmt_42;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_42) : "r"(vw_0[0]), "r"(ws4_7));
                p0_0 = _prmt_41 ^ _prmt_42 & 2155905152u;
                uint32_t _prmt_43;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_43) : "r"(vlo_0), "r"(vhi_0), "r"(sel_7 >> 16));
                uint32_t _prmt_44;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_44) : "r"(vw_0[0]), "r"(ws4_7));
                p1_0 = _prmt_43 ^ _prmt_44 & 2155905152u;
                xv[0] = p0_0;
                xv[1] = p1_0;
                unsigned int p0_1 = 0;
                unsigned int p1_1 = 0;
                unsigned int sel_8 = vw_0[1] & 2004318071;
                unsigned int ws4_8 = vw_0[1] << 4;
                uint32_t _prmt_45;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_45) : "r"(vlo_0), "r"(vhi_0), "r"(sel_8));
                uint32_t _prmt_46;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_46) : "r"(vw_0[1]), "r"(ws4_8));
                p0_1 = _prmt_45 ^ _prmt_46 & 2155905152u;
                uint32_t _prmt_47;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_47) : "r"(vlo_0), "r"(vhi_0), "r"(sel_8 >> 16));
                uint32_t _prmt_48;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_48) : "r"(vw_0[1]), "r"(ws4_8));
                p1_1 = _prmt_47 ^ _prmt_48 & 2155905152u;
                xv[2] = p0_1;
                xv[3] = p1_1;
                unsigned int vw_1[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw_1[(0) + 1]))
                    : "r"(vd_base + 144));
                unsigned int vtok_1 = tq >> 2 & 3;
                unsigned int vsb_1[1];
                asm volatile("ld.shared.u8 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&vsb_1[0])) : "r"(vs_base + 80 + vtok_1));
                unsigned int vt2_1[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vt2_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&vt2_1[(0) + 1]))
                    : "r"(tab_lane + vsb_1[0] * 8));
                unsigned int vlo_1 = vt2_1[0];
                unsigned int vhi_1 = vt2_1[1];
                unsigned int p0_2 = 0;
                unsigned int p1_2 = 0;
                unsigned int sel_9 = vw_1[0] & 2004318071;
                unsigned int ws4_9 = vw_1[0] << 4;
                uint32_t _prmt_49;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_49) : "r"(vlo_1), "r"(vhi_1), "r"(sel_9));
                uint32_t _prmt_50;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_50) : "r"(vw_1[0]), "r"(ws4_9));
                p0_2 = _prmt_49 ^ _prmt_50 & 2155905152u;
                uint32_t _prmt_51;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_51) : "r"(vlo_1), "r"(vhi_1), "r"(sel_9 >> 16));
                uint32_t _prmt_52;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_52) : "r"(vw_1[0]), "r"(ws4_9));
                p1_2 = _prmt_51 ^ _prmt_52 & 2155905152u;
                xv[4] = p0_2;
                xv[5] = p1_2;
                unsigned int p0_3 = 0;
                unsigned int p1_3 = 0;
                unsigned int sel_10 = vw_1[1] & 2004318071;
                unsigned int ws4_10 = vw_1[1] << 4;
                uint32_t _prmt_53;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_53) : "r"(vlo_1), "r"(vhi_1), "r"(sel_10));
                uint32_t _prmt_54;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_54) : "r"(vw_1[1]), "r"(ws4_10));
                p0_3 = _prmt_53 ^ _prmt_54 & 2155905152u;
                uint32_t _prmt_55;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_55) : "r"(vlo_1), "r"(vhi_1), "r"(sel_10 >> 16));
                uint32_t _prmt_56;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_56) : "r"(vw_1[1]), "r"(ws4_10));
                p1_3 = _prmt_55 ^ _prmt_56 & 2155905152u;
                xv[6] = p0_3;
                xv[7] = p1_3;
                unsigned int vw_2[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw_2[(0) + 1]))
                    : "r"(vd_base + 1152));
                unsigned int vtok_2 = tq >> 16 & 3;
                unsigned int vsb_2[1];
                asm volatile("ld.shared.u8 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&vsb_2[0])) : "r"(vs_base + 640 + vtok_2));
                unsigned int vt2_2[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vt2_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&vt2_2[(0) + 1]))
                    : "r"(tab_lane + vsb_2[0] * 8));
                unsigned int vlo_2 = vt2_2[0];
                unsigned int vhi_2 = vt2_2[1];
                unsigned int p0_4 = 0;
                unsigned int p1_4 = 0;
                unsigned int sel_11 = vw_2[0] & 2004318071;
                unsigned int ws4_11 = vw_2[0] << 4;
                uint32_t _prmt_57;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_57) : "r"(vlo_2), "r"(vhi_2), "r"(sel_11));
                uint32_t _prmt_58;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_58) : "r"(vw_2[0]), "r"(ws4_11));
                p0_4 = _prmt_57 ^ _prmt_58 & 2155905152u;
                uint32_t _prmt_59;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_59) : "r"(vlo_2), "r"(vhi_2), "r"(sel_11 >> 16));
                uint32_t _prmt_60;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_60) : "r"(vw_2[0]), "r"(ws4_11));
                p1_4 = _prmt_59 ^ _prmt_60 & 2155905152u;
                xv[8] = p0_4;
                xv[9] = p1_4;
                unsigned int p0_5 = 0;
                unsigned int p1_5 = 0;
                unsigned int sel_12 = vw_2[1] & 2004318071;
                unsigned int ws4_12 = vw_2[1] << 4;
                uint32_t _prmt_61;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_61) : "r"(vlo_2), "r"(vhi_2), "r"(sel_12));
                uint32_t _prmt_62;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_62) : "r"(vw_2[1]), "r"(ws4_12));
                p0_5 = _prmt_61 ^ _prmt_62 & 2155905152u;
                uint32_t _prmt_63;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_63) : "r"(vlo_2), "r"(vhi_2), "r"(sel_12 >> 16));
                uint32_t _prmt_64;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_64) : "r"(vw_2[1]), "r"(ws4_12));
                p1_5 = _prmt_63 ^ _prmt_64 & 2155905152u;
                xv[10] = p0_5;
                xv[11] = p1_5;
                unsigned int vw_3[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw_3[(0) + 1]))
                    : "r"(vd_base + 1296));
                unsigned int vtok_3 = tq >> 18 & 3;
                unsigned int vsb_3[1];
                asm volatile("ld.shared.u8 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&vsb_3[0])) : "r"(vs_base + 720 + vtok_3));
                unsigned int vt2_3[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vt2_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&vt2_3[(0) + 1]))
                    : "r"(tab_lane + vsb_3[0] * 8));
                unsigned int vlo_3 = vt2_3[0];
                unsigned int vhi_3 = vt2_3[1];
                unsigned int p0_6 = 0;
                unsigned int p1_6 = 0;
                unsigned int sel_13 = vw_3[0] & 2004318071;
                unsigned int ws4_13 = vw_3[0] << 4;
                uint32_t _prmt_65;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_65) : "r"(vlo_3), "r"(vhi_3), "r"(sel_13));
                uint32_t _prmt_66;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_66) : "r"(vw_3[0]), "r"(ws4_13));
                p0_6 = _prmt_65 ^ _prmt_66 & 2155905152u;
                uint32_t _prmt_67;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_67) : "r"(vlo_3), "r"(vhi_3), "r"(sel_13 >> 16));
                uint32_t _prmt_68;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_68) : "r"(vw_3[0]), "r"(ws4_13));
                p1_6 = _prmt_67 ^ _prmt_68 & 2155905152u;
                xv[12] = p0_6;
                xv[13] = p1_6;
                unsigned int p0_7 = 0;
                unsigned int p1_7 = 0;
                unsigned int sel_14 = vw_3[1] & 2004318071;
                unsigned int ws4_14 = vw_3[1] << 4;
                uint32_t _prmt_69;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_69) : "r"(vlo_3), "r"(vhi_3), "r"(sel_14));
                uint32_t _prmt_70;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_70) : "r"(vw_3[1]), "r"(ws4_14));
                p0_7 = _prmt_69 ^ _prmt_70 & 2155905152u;
                uint32_t _prmt_71;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_71) : "r"(vlo_3), "r"(vhi_3), "r"(sel_14 >> 16));
                uint32_t _prmt_72;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_72) : "r"(vw_3[1]), "r"(ws4_14));
                p1_7 = _prmt_71 ^ _prmt_72 & 2155905152u;
                xv[14] = p0_7;
                xv[15] = p1_7;
                unsigned int vt_addr = cv_1 + (unsigned int)(8192 + C * 4096 + (128 * I2 + 8 * (lane_1 >> 3) + (lane_1 & 7)) * 16);
                #pragma unroll
                for (int dq = 0; dq < 4; dq++) {
                    uint32_t x0;
                    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(x0) : "r"(xv[dq]), "r"(xv[4 + dq]));
                    uint32_t x1;
                    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(x1) : "r"(xv[dq]), "r"(xv[4 + dq]));
                    uint32_t y0;
                    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(y0) : "r"(xv[8 + dq]), "r"(xv[12 + dq]));
                    uint32_t y1;
                    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(y1) : "r"(xv[8 + dq]), "r"(xv[12 + dq]));
                    uint32_t _prmt_73;
                    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_73) : "r"(x0), "r"(y0));
                    uint32_t _prmt_74;
                    asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_74) : "r"(x0), "r"(y0));
                    uint32_t _prmt_75;
                    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_75) : "r"(x1), "r"(y1));
                    uint32_t _prmt_76;
                    asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_76) : "r"(x1), "r"(y1));
                    uint32_t _stmatrix_addr_77 = static_cast<uint32_t>(vt_addr + (unsigned int)(dq * 512));
                    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                        :: "r"(_stmatrix_addr_77), "r"(*reinterpret_cast<const uint32_t*>(&_prmt_73)), "r"(*reinterpret_cast<const uint32_t*>(&_prmt_74)), "r"(*reinterpret_cast<const uint32_t*>(&_prmt_75)), "r"(*reinterpret_cast<const uint32_t*>(&_prmt_76))
                        : "memory");
                }
                if (cw == 3) {
                    unsigned int valid_1 = __ballot_sync(0xFFFFFFFF, sList[lane_1] >= 0);
                    if (lane_1 == 0) {
                        sVb[2 * (int)0] = valid_1;
                    }
                }
                mbarrier_arrive(raw_empty_addr + ((int)((unsigned int)i_1 % 2)) * 8);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbarrier_arrive(full_addr);
                _phase_empty ^= 1;
            }
        }
    }

    // Kernel teardown ops
    ::cooperative_groups::this_grid().sync();
    int _count_leading_zeros_0 = __clz(nh - 1);
    int hbits = ((nh > 1) ? 32 - _count_leading_zeros_0 : 0);
    int hstride = 1 << hbits;
    int merge_head = jsplit & hstride - 1;
    int chunk = 4 * hstride;
    int start_col = (jsplit >> hbits) * chunk;
    int warp_1 = warp;
    int lane_2 = lane;
    bool do_head = merge_head < nh;
    bool do_col = 4 * lane_2 < chunk;
    if (do_head) {
        float ml[2];
        float mr = -CUDART_INF_F;
        float lr = 0.0f;
        if (lane_2 < 8) {
            long long stat_index_1 = (long long)(524288 + 2 * (merge_head * 64 + warp_1 * 8 + lane_2));
            {
                unsigned _v2_1_0;
                unsigned _v2_1_1;
                asm volatile("ld.global.cg.v2.b32 {%0, %1}, [%2];"
                    : "=r"(_v2_1_0), "=r"(_v2_1_1) : "l"((const void*)(ws + (stat_index_1))) : "memory");
                ml[0 + 0] = __uint_as_float(_v2_1_0);
                ml[0 + 1] = __uint_as_float(_v2_1_1);
            }
            mr = ml[0];
            lr = ml[1];
        }
        float mx = mr;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            mx = max_noftz(mx, __shfl_xor_sync(0xFFFFFFFF, mx, offset));
        float _exp2_2_1 = approx_exp2(mr - mx);
        float wgt = ((mr == -CUDART_INF_F) ? 0.0f : _exp2_2_1);
        float lsum = wgt * lr;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            lsum += __shfl_xor_sync(0xFFFFFFFF, lsum, offset);
        float acc[4] = {0};
        float work[32] = {0};
        if (do_col) {
            long long part_index_0 = (long long)((merge_head * 64 + warp_1 * 8) * 256 + start_col + 4 * lane_2);
            {
                unsigned _v4_3_0;
                unsigned _v4_3_1;
                unsigned _v4_3_2;
                unsigned _v4_3_3;
                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                    : "=r"(_v4_3_0), "=r"(_v4_3_1), "=r"(_v4_3_2), "=r"(_v4_3_3) : "l"((const void*)(ws + (part_index_0))) : "memory");
                work[0 + 0] = __uint_as_float(_v4_3_0);
                work[0 + 1] = __uint_as_float(_v4_3_1);
                work[0 + 2] = __uint_as_float(_v4_3_2);
                work[0 + 3] = __uint_as_float(_v4_3_3);
            }
            long long part_index_1 = (long long)((merge_head * 64 + warp_1 * 8 + 1) * 256 + start_col + 4 * lane_2);
            {
                unsigned _v4_4_0;
                unsigned _v4_4_1;
                unsigned _v4_4_2;
                unsigned _v4_4_3;
                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                    : "=r"(_v4_4_0), "=r"(_v4_4_1), "=r"(_v4_4_2), "=r"(_v4_4_3) : "l"((const void*)(ws + (part_index_1))) : "memory");
                work[4 + 0] = __uint_as_float(_v4_4_0);
                work[4 + 1] = __uint_as_float(_v4_4_1);
                work[4 + 2] = __uint_as_float(_v4_4_2);
                work[4 + 3] = __uint_as_float(_v4_4_3);
            }
            long long part_index_2 = (long long)((merge_head * 64 + warp_1 * 8 + 2) * 256 + start_col + 4 * lane_2);
            {
                unsigned _v4_5_0;
                unsigned _v4_5_1;
                unsigned _v4_5_2;
                unsigned _v4_5_3;
                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                    : "=r"(_v4_5_0), "=r"(_v4_5_1), "=r"(_v4_5_2), "=r"(_v4_5_3) : "l"((const void*)(ws + (part_index_2))) : "memory");
                work[8 + 0] = __uint_as_float(_v4_5_0);
                work[8 + 1] = __uint_as_float(_v4_5_1);
                work[8 + 2] = __uint_as_float(_v4_5_2);
                work[8 + 3] = __uint_as_float(_v4_5_3);
            }
            long long part_index_3 = (long long)((merge_head * 64 + warp_1 * 8 + 3) * 256 + start_col + 4 * lane_2);
            {
                unsigned _v4_6_0;
                unsigned _v4_6_1;
                unsigned _v4_6_2;
                unsigned _v4_6_3;
                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                    : "=r"(_v4_6_0), "=r"(_v4_6_1), "=r"(_v4_6_2), "=r"(_v4_6_3) : "l"((const void*)(ws + (part_index_3))) : "memory");
                work[12 + 0] = __uint_as_float(_v4_6_0);
                work[12 + 1] = __uint_as_float(_v4_6_1);
                work[12 + 2] = __uint_as_float(_v4_6_2);
                work[12 + 3] = __uint_as_float(_v4_6_3);
            }
            long long part_index_4 = (long long)((merge_head * 64 + warp_1 * 8 + 4) * 256 + start_col + 4 * lane_2);
            {
                unsigned _v4_7_0;
                unsigned _v4_7_1;
                unsigned _v4_7_2;
                unsigned _v4_7_3;
                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                    : "=r"(_v4_7_0), "=r"(_v4_7_1), "=r"(_v4_7_2), "=r"(_v4_7_3) : "l"((const void*)(ws + (part_index_4))) : "memory");
                work[16 + 0] = __uint_as_float(_v4_7_0);
                work[16 + 1] = __uint_as_float(_v4_7_1);
                work[16 + 2] = __uint_as_float(_v4_7_2);
                work[16 + 3] = __uint_as_float(_v4_7_3);
            }
            long long part_index_5 = (long long)((merge_head * 64 + warp_1 * 8 + 5) * 256 + start_col + 4 * lane_2);
            {
                unsigned _v4_8_0;
                unsigned _v4_8_1;
                unsigned _v4_8_2;
                unsigned _v4_8_3;
                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                    : "=r"(_v4_8_0), "=r"(_v4_8_1), "=r"(_v4_8_2), "=r"(_v4_8_3) : "l"((const void*)(ws + (part_index_5))) : "memory");
                work[20 + 0] = __uint_as_float(_v4_8_0);
                work[20 + 1] = __uint_as_float(_v4_8_1);
                work[20 + 2] = __uint_as_float(_v4_8_2);
                work[20 + 3] = __uint_as_float(_v4_8_3);
            }
            long long part_index_6 = (long long)((merge_head * 64 + warp_1 * 8 + 6) * 256 + start_col + 4 * lane_2);
            {
                unsigned _v4_9_0;
                unsigned _v4_9_1;
                unsigned _v4_9_2;
                unsigned _v4_9_3;
                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                    : "=r"(_v4_9_0), "=r"(_v4_9_1), "=r"(_v4_9_2), "=r"(_v4_9_3) : "l"((const void*)(ws + (part_index_6))) : "memory");
                work[24 + 0] = __uint_as_float(_v4_9_0);
                work[24 + 1] = __uint_as_float(_v4_9_1);
                work[24 + 2] = __uint_as_float(_v4_9_2);
                work[24 + 3] = __uint_as_float(_v4_9_3);
            }
            long long part_index_7 = (long long)((merge_head * 64 + warp_1 * 8 + 7) * 256 + start_col + 4 * lane_2);
            {
                unsigned _v4_10_0;
                unsigned _v4_10_1;
                unsigned _v4_10_2;
                unsigned _v4_10_3;
                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                    : "=r"(_v4_10_0), "=r"(_v4_10_1), "=r"(_v4_10_2), "=r"(_v4_10_3) : "l"((const void*)(ws + (part_index_7))) : "memory");
                work[28 + 0] = __uint_as_float(_v4_10_0);
                work[28 + 1] = __uint_as_float(_v4_10_1);
                work[28 + 2] = __uint_as_float(_v4_10_2);
                work[28 + 3] = __uint_as_float(_v4_10_3);
            }
        }
        float weight_0 = __shfl_sync(0xFFFFFFFF, wgt, 0);
        acc[0] = __fmaf_rn(weight_0, work[0], acc[0]);
        acc[1] = __fmaf_rn(weight_0, work[1], acc[1]);
        acc[2] = __fmaf_rn(weight_0, work[2], acc[2]);
        acc[3] = __fmaf_rn(weight_0, work[3], acc[3]);
        float weight_1 = __shfl_sync(0xFFFFFFFF, wgt, 1);
        acc[0] = __fmaf_rn(weight_1, work[4], acc[0]);
        acc[1] = __fmaf_rn(weight_1, work[5], acc[1]);
        acc[2] = __fmaf_rn(weight_1, work[6], acc[2]);
        acc[3] = __fmaf_rn(weight_1, work[7], acc[3]);
        float weight_2 = __shfl_sync(0xFFFFFFFF, wgt, 2);
        acc[0] = __fmaf_rn(weight_2, work[8], acc[0]);
        acc[1] = __fmaf_rn(weight_2, work[9], acc[1]);
        acc[2] = __fmaf_rn(weight_2, work[10], acc[2]);
        acc[3] = __fmaf_rn(weight_2, work[11], acc[3]);
        float weight_3 = __shfl_sync(0xFFFFFFFF, wgt, 3);
        acc[0] = __fmaf_rn(weight_3, work[12], acc[0]);
        acc[1] = __fmaf_rn(weight_3, work[13], acc[1]);
        acc[2] = __fmaf_rn(weight_3, work[14], acc[2]);
        acc[3] = __fmaf_rn(weight_3, work[15], acc[3]);
        float weight_4 = __shfl_sync(0xFFFFFFFF, wgt, 4);
        acc[0] = __fmaf_rn(weight_4, work[16], acc[0]);
        acc[1] = __fmaf_rn(weight_4, work[17], acc[1]);
        acc[2] = __fmaf_rn(weight_4, work[18], acc[2]);
        acc[3] = __fmaf_rn(weight_4, work[19], acc[3]);
        float weight_5 = __shfl_sync(0xFFFFFFFF, wgt, 5);
        acc[0] = __fmaf_rn(weight_5, work[20], acc[0]);
        acc[1] = __fmaf_rn(weight_5, work[21], acc[1]);
        acc[2] = __fmaf_rn(weight_5, work[22], acc[2]);
        acc[3] = __fmaf_rn(weight_5, work[23], acc[3]);
        float weight_6 = __shfl_sync(0xFFFFFFFF, wgt, 6);
        acc[0] = __fmaf_rn(weight_6, work[24], acc[0]);
        acc[1] = __fmaf_rn(weight_6, work[25], acc[1]);
        acc[2] = __fmaf_rn(weight_6, work[26], acc[2]);
        acc[3] = __fmaf_rn(weight_6, work[27], acc[3]);
        float weight_7 = __shfl_sync(0xFFFFFFFF, wgt, 7);
        acc[0] = __fmaf_rn(weight_7, work[28], acc[0]);
        acc[1] = __fmaf_rn(weight_7, work[29], acc[1]);
        acc[2] = __fmaf_rn(weight_7, work[30], acc[2]);
        acc[3] = __fmaf_rn(weight_7, work[31], acc[3]);
        if (do_col) {
            sRed[warp_1 * 128 + 4 * lane_2] = acc[0];
            sRed[warp_1 * 128 + 4 * lane_2 + 1] = acc[1];
            sRed[warp_1 * 128 + 4 * lane_2 + 2] = acc[2];
            sRed[warp_1 * 128 + 4 * lane_2 + 3] = acc[3];
        }
        if (lane_2 == 0) {
            sRed[1024 + 2 * warp_1] = mx;
            sRed[1024 + 2 * warp_1 + 1] = lsum;
        }
    }
    __syncthreads();
    if (do_head && do_col && warp_1 == 0) {
        float mx_1 = -CUDART_INF_F;
        mx_1 = fmaxf(mx_1, sRed[1024]);
        mx_1 = fmaxf(mx_1, sRed[1026]);
        mx_1 = fmaxf(mx_1, sRed[1028]);
        mx_1 = fmaxf(mx_1, sRed[1030]);
        mx_1 = fmaxf(mx_1, sRed[1032]);
        mx_1 = fmaxf(mx_1, sRed[1034]);
        mx_1 = fmaxf(mx_1, sRed[1036]);
        mx_1 = fmaxf(mx_1, sRed[1038]);
        float lt = 0.0f;
        float acc_1[4] = {0};
        float m_0 = sRed[1024];
        float _exp2_11 = approx_exp2(m_0 - mx_1);
        float alpha_0 = ((m_0 == -CUDART_INF_F) ? 0.0f : _exp2_11);
        lt = __fmaf_rn(alpha_0, sRed[1025], lt);
        acc_1[0] = __fmaf_rn(alpha_0, sRed[4 * lane_2], acc_1[0]);
        acc_1[1] = __fmaf_rn(alpha_0, sRed[4 * lane_2 + 1], acc_1[1]);
        acc_1[2] = __fmaf_rn(alpha_0, sRed[4 * lane_2 + 2], acc_1[2]);
        acc_1[3] = __fmaf_rn(alpha_0, sRed[4 * lane_2 + 3], acc_1[3]);
        float m_1 = sRed[1026];
        float _exp2_12 = approx_exp2(m_1 - mx_1);
        float alpha_1 = ((m_1 == -CUDART_INF_F) ? 0.0f : _exp2_12);
        lt = __fmaf_rn(alpha_1, sRed[1027], lt);
        acc_1[0] = __fmaf_rn(alpha_1, sRed[128 + 4 * lane_2], acc_1[0]);
        acc_1[1] = __fmaf_rn(alpha_1, sRed[128 + 4 * lane_2 + 1], acc_1[1]);
        acc_1[2] = __fmaf_rn(alpha_1, sRed[128 + 4 * lane_2 + 2], acc_1[2]);
        acc_1[3] = __fmaf_rn(alpha_1, sRed[128 + 4 * lane_2 + 3], acc_1[3]);
        float m_2 = sRed[1028];
        float _exp2_13 = approx_exp2(m_2 - mx_1);
        float alpha_2 = ((m_2 == -CUDART_INF_F) ? 0.0f : _exp2_13);
        lt = __fmaf_rn(alpha_2, sRed[1029], lt);
        acc_1[0] = __fmaf_rn(alpha_2, sRed[256 + 4 * lane_2], acc_1[0]);
        acc_1[1] = __fmaf_rn(alpha_2, sRed[256 + 4 * lane_2 + 1], acc_1[1]);
        acc_1[2] = __fmaf_rn(alpha_2, sRed[256 + 4 * lane_2 + 2], acc_1[2]);
        acc_1[3] = __fmaf_rn(alpha_2, sRed[256 + 4 * lane_2 + 3], acc_1[3]);
        float m_3 = sRed[1030];
        float _exp2_14 = approx_exp2(m_3 - mx_1);
        float alpha_3 = ((m_3 == -CUDART_INF_F) ? 0.0f : _exp2_14);
        lt = __fmaf_rn(alpha_3, sRed[1031], lt);
        acc_1[0] = __fmaf_rn(alpha_3, sRed[384 + 4 * lane_2], acc_1[0]);
        acc_1[1] = __fmaf_rn(alpha_3, sRed[384 + 4 * lane_2 + 1], acc_1[1]);
        acc_1[2] = __fmaf_rn(alpha_3, sRed[384 + 4 * lane_2 + 2], acc_1[2]);
        acc_1[3] = __fmaf_rn(alpha_3, sRed[384 + 4 * lane_2 + 3], acc_1[3]);
        float m_4 = sRed[1032];
        float _exp2_15 = approx_exp2(m_4 - mx_1);
        float alpha_4 = ((m_4 == -CUDART_INF_F) ? 0.0f : _exp2_15);
        lt = __fmaf_rn(alpha_4, sRed[1033], lt);
        acc_1[0] = __fmaf_rn(alpha_4, sRed[512 + 4 * lane_2], acc_1[0]);
        acc_1[1] = __fmaf_rn(alpha_4, sRed[512 + 4 * lane_2 + 1], acc_1[1]);
        acc_1[2] = __fmaf_rn(alpha_4, sRed[512 + 4 * lane_2 + 2], acc_1[2]);
        acc_1[3] = __fmaf_rn(alpha_4, sRed[512 + 4 * lane_2 + 3], acc_1[3]);
        float m_5 = sRed[1034];
        float _exp2_16 = approx_exp2(m_5 - mx_1);
        float alpha_5 = ((m_5 == -CUDART_INF_F) ? 0.0f : _exp2_16);
        lt = __fmaf_rn(alpha_5, sRed[1035], lt);
        acc_1[0] = __fmaf_rn(alpha_5, sRed[640 + 4 * lane_2], acc_1[0]);
        acc_1[1] = __fmaf_rn(alpha_5, sRed[640 + 4 * lane_2 + 1], acc_1[1]);
        acc_1[2] = __fmaf_rn(alpha_5, sRed[640 + 4 * lane_2 + 2], acc_1[2]);
        acc_1[3] = __fmaf_rn(alpha_5, sRed[640 + 4 * lane_2 + 3], acc_1[3]);
        float m_6 = sRed[1036];
        float _exp2_17 = approx_exp2(m_6 - mx_1);
        float alpha_6 = ((m_6 == -CUDART_INF_F) ? 0.0f : _exp2_17);
        lt = __fmaf_rn(alpha_6, sRed[1037], lt);
        acc_1[0] = __fmaf_rn(alpha_6, sRed[768 + 4 * lane_2], acc_1[0]);
        acc_1[1] = __fmaf_rn(alpha_6, sRed[768 + 4 * lane_2 + 1], acc_1[1]);
        acc_1[2] = __fmaf_rn(alpha_6, sRed[768 + 4 * lane_2 + 2], acc_1[2]);
        acc_1[3] = __fmaf_rn(alpha_6, sRed[768 + 4 * lane_2 + 3], acc_1[3]);
        float m_7 = sRed[1038];
        float _exp2_18 = approx_exp2(m_7 - mx_1);
        float alpha_7 = ((m_7 == -CUDART_INF_F) ? 0.0f : _exp2_18);
        lt = __fmaf_rn(alpha_7, sRed[1039], lt);
        acc_1[0] = __fmaf_rn(alpha_7, sRed[896 + 4 * lane_2], acc_1[0]);
        acc_1[1] = __fmaf_rn(alpha_7, sRed[896 + 4 * lane_2 + 1], acc_1[1]);
        acc_1[2] = __fmaf_rn(alpha_7, sRed[896 + 4 * lane_2 + 2], acc_1[2]);
        acc_1[3] = __fmaf_rn(alpha_7, sRed[896 + 4 * lane_2 + 3], acc_1[3]);
        float inv = ((lt > 0.0f) ? sc2 / lt : 0.0f);
        acc_1[0] = acc_1[0] * inv;
        acc_1[1] = acc_1[1] * inv;
        acc_1[2] = acc_1[2] * inv;
        acc_1[3] = acc_1[3] * inv;
        unsigned int packed_1[2];
        #pragma unroll
        for (int _lp = 0; _lp < 2; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_1[_lp*2 + 0], acc_1[_lp*2+1 + 0]));
            packed_1[_lp] = *(uint32_t*)&_bf2;
        }
        reinterpret_cast<int2*>(out + ((merge_head * 256 + start_col + 4 * lane_2) / 2))[0] = reinterpret_cast<int2*>(packed_1)[0];
    }

    // Cleanup
}

} // extern "C"

