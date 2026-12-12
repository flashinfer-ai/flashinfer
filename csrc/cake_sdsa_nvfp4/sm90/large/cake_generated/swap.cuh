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
#define SMEM_SCV_STAGE_BYTES 32768
#define SMEM_SCV_STRIDE 32768
#define SMEM_SRAW_OFF 33792
#define SMEM_SRAW_STAGE_BYTES 49152
#define SMEM_SRAW_STRIDE 49152
#define SMEM_STAB_OFF 82944
#define SMEM_STAB_STAGE_BYTES 8192
#define SMEM_STAB_STRIDE 8192
#define SMEM_SQ_OFF 91136
#define SMEM_SQ_STAGE_BYTES 2048
#define SMEM_SQ_STRIDE 2048
#define SMEM_SLIST_OFF 93184
#define SMEM_SLIST_STAGE_BYTES 8192
#define SMEM_SLIST_STRIDE 8192
#define SMEM_SOFF_OFF 101376
#define SMEM_SOFF_STAGE_BYTES 8192
#define SMEM_SOFF_STRIDE 8192
#define SMEM_SVAL_OFF 109568
#define SMEM_SVAL_STAGE_BYTES 256
#define SMEM_SVAL_STRIDE 256
#define SMEM_STOK_OFF 109824
#define SMEM_STOK_STAGE_BYTES 512
#define SMEM_STOK_STRIDE 512
#define SMEM_SBT_OFF 58368
#define SMEM_SBT_STAGE_BYTES 16384
#define SMEM_SBT_STRIDE 16384
#define SMEM_SSCORE_OFF 110336
#define SMEM_SSCORE_STAGE_BYTES 2048
#define SMEM_SSCORE_STRIDE 2048
#define SMEM_SPROB_OFF 112384
#define SMEM_SPROB_STAGE_BYTES 512
#define SMEM_SPROB_STRIDE 512
#define SMEM_SALPHA_OFF 112896
#define SMEM_SALPHA_STAGE_BYTES 32
#define SMEM_SALPHA_STRIDE 32
#define SMEM_TOTAL 113024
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



__device__ __forceinline__ float mul_f32_rn_noftz(float a, float b) {
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

extern "C" {

__global__ __launch_bounds__(256, LAUNCH_MIN_BLOCKS) void
kernel_kf_cake_swap(uint8_t* __restrict__ q, uint8_t* __restrict__ kv, int* __restrict__ pos, int* __restrict__ bt, unsigned int* __restrict__ out, float* __restrict__ ws, unsigned int* __restrict__ cnt, float sc1, float sc2, int rows, int tw, int S, int nh)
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
    uint8_t* sRaw = reinterpret_cast<uint8_t*>(smem_raw + 33792);
    const int sRaw_addr = smem + 33792;
    unsigned int* sTab = reinterpret_cast<unsigned int*>(smem_raw + 82944);
    const int sTab_addr = smem + 82944;
    uint8_t* sQ = reinterpret_cast<uint8_t*>(smem_raw + 91136);
    const int sQ_addr = smem + 91136;
    int* sList = reinterpret_cast<int*>(smem_raw + 93184);
    const int sList_addr = smem + 93184;
    unsigned int* sOff = reinterpret_cast<unsigned int*>(smem_raw + 101376);
    const int sOff_addr = smem + 101376;
    unsigned int* sVal = reinterpret_cast<unsigned int*>(smem_raw + 109568);
    const int sVal_addr = smem + 109568;
    unsigned int* sTok = reinterpret_cast<unsigned int*>(smem_raw + 109824);
    const int sTok_addr = smem + 109824;
    int* sBt = reinterpret_cast<int*>(smem_raw + 58368);
    const int sBt_addr = smem + 58368;
    float* sScore = reinterpret_cast<float*>(smem_raw + 110336);
    const int sScore_addr = smem + 110336;
    uint8_t* sProb = reinterpret_cast<uint8_t*>(smem_raw + 112384);
    const int sProb_addr = smem + 112384;
    float* sAlpha = reinterpret_cast<float*>(smem_raw + 112896);
    const int sAlpha_addr = smem + 112896;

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
            // raw_full: 2 barriers, init_count=128
            mbarrier_init(smem + 16, 128);
            mbarrier_init(smem + 24, 128);
            // raw_empty: 2 barriers, init_count=128
            mbarrier_init(smem + 32, 128);
            mbarrier_init(smem + 40, 128);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncthreads();

    // Kernel post-init ops
    int row = blockIdx.x / S;
    int jsplit = blockIdx.x - row * S;
    int b = row / rows;
    int per = (2048 + S - 1) / S + 3 & -4;
    int lo = ((2048) < (jsplit * per) ? (2048) : (jsplit * per));
    int hi = ((2048) < (lo + per) ? (2048) : (lo + per));
    int n = hi - lo;
    int ntiles = (n + 64 - 1) / 64;
    float sc1u = fmaxf(((sc1 < 0.0f) ? -sc1 : sc1), 1e-30f);
    float sc2s = ((sc1 < 0.0f) ? -sc2 : sc2);

    // ---- Role: cons ----
    if (warp <= 3) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 112;");
        { // cons_main
            long long q_row = (long long)row * (long long)nh * 256;
            int idx_0 = tid;
            int qh_0 = idx_0 >> 4;
            int d16_0 = idx_0 & 15;
            unsigned int bytes_q_0 = ((qh_0 < nh) ? 16 : 0);
            long long offset_q_0 = ((qh_0 < nh) ? q_row + (long long)(qh_0 * 256 + d16_0 * 16) : 0);
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                :: "r"(sQ_addr + (unsigned int)((d16_0 * 8 + qh_0) * 16)), "l"(q + offset_q_0), "r"(bytes_q_0));
            asm volatile("cp.async.commit_group;");
            asm volatile("cp.async.wait_group 0;");
            asm volatile("barrier.sync 2, 128;" ::: "memory");
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            unsigned long long q_desc = (unsigned long long)((sQ_addr & 262143) >> 4 | 524288) | 34359738368;
            unsigned long long p_desc = (unsigned long long)((sProb_addr & 262143) >> 4 | 524288) | 34359738368;
            int lane_1 = lane;
            int mma_row = 16 * warp + (lane_1 >> 2);
            int shell = 2 * (lane_1 & 3);
            int hsoft = tid / 16;
            int pbegin = (lane_1 & 15) * 4;
            int hmask = (hsoft >> 1 & 3) * 8;
            float mrun = -CUDART_INF_F;
            float lrun = 0.0f;
            float score[4];
            float accum[16] = {0};
            unsigned int _phase_full = 0;
            #pragma unroll 1
            for (int i = 0; i < ntiles; i++) {
                mbarrier_wait(full_addr, _phase_full);
                unsigned int cv = sCV_addr + 0 * 32768;
                unsigned long long k_desc = (unsigned long long)((cv + 0 & 262143) >> 4 | 4194304) | 34359738368;
                unsigned long long v_desc = (unsigned long long)((cv + 16384 & 262143) >> 4 | 16777216) | 34359738368;
                asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\nwgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n"
                    : "=f"(score[0]), "=f"(score[1]), "=f"(score[2]), "=f"(score[3])
                    : "l"((uint64_t)(k_desc + 0)), "l"((uint64_t)(q_desc + 0))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n"
                    : "+f"(score[0]), "+f"(score[1]), "+f"(score[2]), "+f"(score[3])
                    : "l"((uint64_t)(k_desc + 128)), "l"((uint64_t)(q_desc + 16))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n"
                    : "+f"(score[0]), "+f"(score[1]), "+f"(score[2]), "+f"(score[3])
                    : "l"((uint64_t)(k_desc + 256)), "l"((uint64_t)(q_desc + 32))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n"
                    : "+f"(score[0]), "+f"(score[1]), "+f"(score[2]), "+f"(score[3])
                    : "l"((uint64_t)(k_desc + 384)), "l"((uint64_t)(q_desc + 48))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n"
                    : "+f"(score[0]), "+f"(score[1]), "+f"(score[2]), "+f"(score[3])
                    : "l"((uint64_t)(k_desc + 512)), "l"((uint64_t)(q_desc + 64))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n"
                    : "+f"(score[0]), "+f"(score[1]), "+f"(score[2]), "+f"(score[3])
                    : "l"((uint64_t)(k_desc + 640)), "l"((uint64_t)(q_desc + 80))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n"
                    : "+f"(score[0]), "+f"(score[1]), "+f"(score[2]), "+f"(score[3])
                    : "l"((uint64_t)(k_desc + 768)), "l"((uint64_t)(q_desc + 96))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n"
                    : "+f"(score[0]), "+f"(score[1]), "+f"(score[2]), "+f"(score[3])
                    : "l"((uint64_t)(k_desc + 896)), "l"((uint64_t)(q_desc + 112))
                    : "memory");
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                asm volatile("" : "+f"(score[0]), "+f"(score[1]), "+f"(score[2]), "+f"(score[3]) :: "memory");
                int head_0 = shell;
                int swizzle_0 = (head_0 >> 1 & 3) * 8;
                sScore[head_0 * 64 + (mma_row ^ swizzle_0)] = score[0];
                sScore[head_0 * 64 + (mma_row + 8 ^ swizzle_0)] = score[2];
                int head_1 = shell + 1;
                int swizzle_1 = (head_1 >> 1 & 3) * 8;
                sScore[head_1 * 64 + (mma_row ^ swizzle_1)] = score[1];
                sScore[head_1 * 64 + (mma_row + 8 ^ swizzle_1)] = score[3];
                asm volatile("barrier.sync 2, 128;" ::: "memory");
                float vals[4];
                float tmax = -CUDART_INF_F;
                int pslot_0 = pbegin;
                int subslot_0 = pslot_0 & 15;
                int key_1 = (pslot_0 & -16) + (subslot_0 & 1) + 2 * (subslot_0 >> 2) + 4 * (subslot_0 & 2);
                unsigned int word_0 = sVal[2 * i + (key_1 >> 5)];
                bool valid_0 = (word_0 >> (unsigned int)(key_1 & 31) & 1) != 0;
                float sv_0 = ((valid_0) ? sScore[hsoft * 64 + (key_1 ^ hmask)] : -CUDART_INF_F);
                vals[0] = sv_0;
                tmax = fmaxf(tmax, sv_0);
                int pslot_1 = pbegin + 1;
                int subslot_1 = pslot_1 & 15;
                int key_2 = (pslot_1 & -16) + (subslot_1 & 1) + 2 * (subslot_1 >> 2) + 4 * (subslot_1 & 2);
                unsigned int word_1 = sVal[2 * i + (key_2 >> 5)];
                bool valid_1 = (word_1 >> (unsigned int)(key_2 & 31) & 1) != 0;
                float sv_1 = ((valid_1) ? sScore[hsoft * 64 + (key_2 ^ hmask)] : -CUDART_INF_F);
                vals[1] = sv_1;
                tmax = fmaxf(tmax, sv_1);
                int pslot_2 = pbegin + 2;
                int subslot_2 = pslot_2 & 15;
                int key_3 = (pslot_2 & -16) + (subslot_2 & 1) + 2 * (subslot_2 >> 2) + 4 * (subslot_2 & 2);
                unsigned int word_2 = sVal[2 * i + (key_3 >> 5)];
                bool valid_2 = (word_2 >> (unsigned int)(key_3 & 31) & 1) != 0;
                float sv_2 = ((valid_2) ? sScore[hsoft * 64 + (key_3 ^ hmask)] : -CUDART_INF_F);
                vals[2] = sv_2;
                tmax = fmaxf(tmax, sv_2);
                int pslot_3 = pbegin + 3;
                int subslot_3 = pslot_3 & 15;
                int key_4 = (pslot_3 & -16) + (subslot_3 & 1) + 2 * (subslot_3 >> 2) + 4 * (subslot_3 & 2);
                unsigned int word_3 = sVal[2 * i + (key_4 >> 5)];
                bool valid_3 = (word_3 >> (unsigned int)(key_4 & 31) & 1) != 0;
                float sv_3 = ((valid_3) ? sScore[hsoft * 64 + (key_4 ^ hmask)] : -CUDART_INF_F);
                vals[3] = sv_3;
                tmax = fmaxf(tmax, sv_3);
                float _shfl_xor_sync_0 = __shfl_xor_sync(0xFFFFFFFF, tmax, 1);
                tmax = fmaxf(tmax, _shfl_xor_sync_0);
                float _shfl_xor_sync_1 = __shfl_xor_sync(0xFFFFFFFF, tmax, 2);
                tmax = fmaxf(tmax, _shfl_xor_sync_1);
                float _shfl_xor_sync_2 = __shfl_xor_sync(0xFFFFFFFF, tmax, 4);
                tmax = fmaxf(tmax, _shfl_xor_sync_2);
                float _shfl_xor_sync_3 = __shfl_xor_sync(0xFFFFFFFF, tmax, 8);
                tmax = fmaxf(tmax, _shfl_xor_sync_3);
                float mnew = fmaxf(mrun, tmax * sc1u);
                float muse = ((mnew == -CUDART_INF_F) ? 0.0f : mnew);
                float alpha = approx_exp2(mrun - muse);
                mrun = mnew;
                float log_weight = 8.807355f - muse;
                float ls = 0.0f;
                float pv_0 = approx_exp2(__fmaf_rn(vals[0], sc1u, log_weight));
                vals[0] = pv_0;
                ls += pv_0;
                float pv_1 = approx_exp2(__fmaf_rn(vals[1], sc1u, log_weight));
                vals[1] = pv_1;
                ls += pv_1;
                float pv_2 = approx_exp2(__fmaf_rn(vals[2], sc1u, log_weight));
                vals[2] = pv_2;
                ls += pv_2;
                float pv_3 = approx_exp2(__fmaf_rn(vals[3], sc1u, log_weight));
                vals[3] = pv_3;
                ls += pv_3;
                float _shfl_xor_sync_4 = __shfl_xor_sync(0xFFFFFFFF, ls, 1);
                ls += _shfl_xor_sync_4;
                float _shfl_xor_sync_5 = __shfl_xor_sync(0xFFFFFFFF, ls, 2);
                ls += _shfl_xor_sync_5;
                float _shfl_xor_sync_6 = __shfl_xor_sync(0xFFFFFFFF, ls, 4);
                ls += _shfl_xor_sync_6;
                float _shfl_xor_sync_7 = __shfl_xor_sync(0xFFFFFFFF, ls, 8);
                ls += _shfl_xor_sync_7;
                lrun = lrun * alpha + ls;
                if ((lane_1 & 15) == 0) {
                    sAlpha[hsoft] = alpha;
                }
                int pslot_4 = pbegin;
                uint16_t _cvt_satfinite_e4m3x2_f32_8;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_8) : "f"(vals[1]), "f"(vals[0]));
                uint16_t _cvt_satfinite_e4m3x2_f32_9;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_9) : "f"(vals[3]), "f"(vals[2]));
                unsigned int packed_0 = (unsigned int)_cvt_satfinite_e4m3x2_f32_8 | (unsigned int)_cvt_satfinite_e4m3x2_f32_9 << 16;
                asm volatile("st.shared.b32 [%0], %1;" :: "r"(sProb_addr + (unsigned int)((pslot_4 >> 4) * 8 * 16 + 16 * hsoft + (pslot_4 & 15))), "r"(packed_0) : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile("barrier.sync 2, 128;" ::: "memory");
                float alpha_h_0 = sAlpha[shell];
                int ai_0 = 0;
                accum[ai_0] = accum[ai_0] * alpha_h_0;
                accum[ai_0 + 2] = accum[ai_0 + 2] * alpha_h_0;
                int ai_1 = 4;
                accum[ai_1] = accum[ai_1] * alpha_h_0;
                accum[ai_1 + 2] = accum[ai_1 + 2] * alpha_h_0;
                int ai_2 = 8;
                accum[ai_2] = accum[ai_2] * alpha_h_0;
                accum[ai_2 + 2] = accum[ai_2 + 2] * alpha_h_0;
                int ai_3 = 12;
                accum[ai_3] = accum[ai_3] * alpha_h_0;
                accum[ai_3 + 2] = accum[ai_3 + 2] * alpha_h_0;
                float alpha_h_1 = sAlpha[shell + 1];
                int ai_4 = 1;
                accum[ai_4] = accum[ai_4] * alpha_h_1;
                accum[ai_4 + 2] = accum[ai_4 + 2] * alpha_h_1;
                int ai_5 = 5;
                accum[ai_5] = accum[ai_5] * alpha_h_1;
                accum[ai_5 + 2] = accum[ai_5 + 2] * alpha_h_1;
                int ai_6 = 9;
                accum[ai_6] = accum[ai_6] * alpha_h_1;
                accum[ai_6 + 2] = accum[ai_6 + 2] * alpha_h_1;
                int ai_7 = 13;
                accum[ai_7] = accum[ai_7] * alpha_h_1;
                accum[ai_7 + 2] = accum[ai_7 + 2] * alpha_h_1;
                asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n"
                    : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                    : "l"((uint64_t)(v_desc + 0)), "l"((uint64_t)(p_desc + 0))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n"
                    : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                    : "l"((uint64_t)(v_desc + 512)), "l"((uint64_t)(p_desc + 16))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n"
                    : "+f"(accum[4]), "+f"(accum[5]), "+f"(accum[6]), "+f"(accum[7])
                    : "l"((uint64_t)(v_desc + 64)), "l"((uint64_t)(p_desc + 0))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n"
                    : "+f"(accum[4]), "+f"(accum[5]), "+f"(accum[6]), "+f"(accum[7])
                    : "l"((uint64_t)(v_desc + 576)), "l"((uint64_t)(p_desc + 16))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n"
                    : "+f"(accum[8]), "+f"(accum[9]), "+f"(accum[10]), "+f"(accum[11])
                    : "l"((uint64_t)(v_desc + 128)), "l"((uint64_t)(p_desc + 0))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n"
                    : "+f"(accum[8]), "+f"(accum[9]), "+f"(accum[10]), "+f"(accum[11])
                    : "l"((uint64_t)(v_desc + 640)), "l"((uint64_t)(p_desc + 16))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n"
                    : "+f"(accum[12]), "+f"(accum[13]), "+f"(accum[14]), "+f"(accum[15])
                    : "l"((uint64_t)(v_desc + 192)), "l"((uint64_t)(p_desc + 0))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n"
                    : "+f"(accum[12]), "+f"(accum[13]), "+f"(accum[14]), "+f"(accum[15])
                    : "l"((uint64_t)(v_desc + 704)), "l"((uint64_t)(p_desc + 16))
                    : "memory");
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                asm volatile("" : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3]), "+f"(accum[4]), "+f"(accum[5]), "+f"(accum[6]), "+f"(accum[7]), "+f"(accum[8]), "+f"(accum[9]), "+f"(accum[10]), "+f"(accum[11]), "+f"(accum[12]), "+f"(accum[13]), "+f"(accum[14]), "+f"(accum[15]) :: "memory");
                mbarrier_arrive(empty_addr);
                _phase_full ^= 1;
            }
            if ((lane_1 & 15) == 0) {
                sAlpha[hsoft] = ((lrun > 0.0f) ? sc2s / lrun : 0.0f);
            }
            asm volatile("barrier.sync 2, 128;" ::: "memory");
            int head_2 = shell;
            if (head_2 < nh) {
                float inv_0 = sAlpha[head_2];
                int physical_0 = mma_row;
                int dim0_0 = (physical_0 >> 7) * 128 + (physical_0 & 7) * 16 + (physical_0 >> 3 & 15);
                int ai_8 = 0;
                float vals_0[2];
                vals_0[0] = accum[ai_8] * inv_0;
                vals_0[1] = accum[ai_8 + 2] * inv_0;
                unsigned int ob_0[1];
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_0[_lp*2 + 0], vals_0[_lp*2+1 + 0]));
                    ob_0[_lp] = *(uint32_t*)&_bf2;
                }
                *(reinterpret_cast<unsigned int*>(out) + (((row * nh + head_2) * 256 + dim0_0) / 2)) = ob_0[0];
                int physical_1 = 64 + mma_row;
                int dim0_1 = (physical_1 >> 7) * 128 + (physical_1 & 7) * 16 + (physical_1 >> 3 & 15);
                int ai_9 = 4;
                float vals_1[2];
                vals_1[0] = accum[ai_9] * inv_0;
                vals_1[1] = accum[ai_9 + 2] * inv_0;
                unsigned int ob_1[1];
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_1[_lp*2 + 0], vals_1[_lp*2+1 + 0]));
                    ob_1[_lp] = *(uint32_t*)&_bf2;
                }
                *(reinterpret_cast<unsigned int*>(out) + (((row * nh + head_2) * 256 + dim0_1) / 2)) = ob_1[0];
                int physical_2 = 128 + mma_row;
                int dim0_2 = (physical_2 >> 7) * 128 + (physical_2 & 7) * 16 + (physical_2 >> 3 & 15);
                int ai_10 = 8;
                float vals_2[2];
                vals_2[0] = accum[ai_10] * inv_0;
                vals_2[1] = accum[ai_10 + 2] * inv_0;
                unsigned int ob_2[1];
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_2[_lp*2 + 0], vals_2[_lp*2+1 + 0]));
                    ob_2[_lp] = *(uint32_t*)&_bf2;
                }
                *(reinterpret_cast<unsigned int*>(out) + (((row * nh + head_2) * 256 + dim0_2) / 2)) = ob_2[0];
                int physical_3 = 192 + mma_row;
                int dim0_3 = (physical_3 >> 7) * 128 + (physical_3 & 7) * 16 + (physical_3 >> 3 & 15);
                int ai_11 = 12;
                float vals_3[2];
                vals_3[0] = accum[ai_11] * inv_0;
                vals_3[1] = accum[ai_11 + 2] * inv_0;
                unsigned int ob_3[1];
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_3[_lp*2 + 0], vals_3[_lp*2+1 + 0]));
                    ob_3[_lp] = *(uint32_t*)&_bf2;
                }
                *(reinterpret_cast<unsigned int*>(out) + (((row * nh + head_2) * 256 + dim0_3) / 2)) = ob_3[0];
            }
            int head_3 = shell + 1;
            if (head_3 < nh) {
                float inv_1 = sAlpha[head_3];
                int physical_4 = mma_row;
                int dim0_4 = (physical_4 >> 7) * 128 + (physical_4 & 7) * 16 + (physical_4 >> 3 & 15);
                int ai_12 = 1;
                float vals_4[2];
                vals_4[0] = accum[ai_12] * inv_1;
                vals_4[1] = accum[ai_12 + 2] * inv_1;
                unsigned int ob_4[1];
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_4[_lp*2 + 0], vals_4[_lp*2+1 + 0]));
                    ob_4[_lp] = *(uint32_t*)&_bf2;
                }
                *(reinterpret_cast<unsigned int*>(out) + (((row * nh + head_3) * 256 + dim0_4) / 2)) = ob_4[0];
                int physical_5 = 64 + mma_row;
                int dim0_5 = (physical_5 >> 7) * 128 + (physical_5 & 7) * 16 + (physical_5 >> 3 & 15);
                int ai_13 = 5;
                float vals_5[2];
                vals_5[0] = accum[ai_13] * inv_1;
                vals_5[1] = accum[ai_13 + 2] * inv_1;
                unsigned int ob_5[1];
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_5[_lp*2 + 0], vals_5[_lp*2+1 + 0]));
                    ob_5[_lp] = *(uint32_t*)&_bf2;
                }
                *(reinterpret_cast<unsigned int*>(out) + (((row * nh + head_3) * 256 + dim0_5) / 2)) = ob_5[0];
                int physical_6 = 128 + mma_row;
                int dim0_6 = (physical_6 >> 7) * 128 + (physical_6 & 7) * 16 + (physical_6 >> 3 & 15);
                int ai_14 = 9;
                float vals_6[2];
                vals_6[0] = accum[ai_14] * inv_1;
                vals_6[1] = accum[ai_14 + 2] * inv_1;
                unsigned int ob_6[1];
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_6[_lp*2 + 0], vals_6[_lp*2+1 + 0]));
                    ob_6[_lp] = *(uint32_t*)&_bf2;
                }
                *(reinterpret_cast<unsigned int*>(out) + (((row * nh + head_3) * 256 + dim0_6) / 2)) = ob_6[0];
                int physical_7 = 192 + mma_row;
                int dim0_7 = (physical_7 >> 7) * 128 + (physical_7 & 7) * 16 + (physical_7 >> 3 & 15);
                int ai_15 = 13;
                float vals_7[2];
                vals_7[0] = accum[ai_15] * inv_1;
                vals_7[1] = accum[ai_15 + 2] * inv_1;
                unsigned int ob_7[1];
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_7[_lp*2 + 0], vals_7[_lp*2+1 + 0]));
                    ob_7[_lp] = *(uint32_t*)&_bf2;
                }
                *(reinterpret_cast<unsigned int*>(out) + (((row * nh + head_3) * 256 + dim0_7) / 2)) = ob_7[0];
            }
        }
    }
    // ---- Role: conv ----
    if (warp >= 4 && warp <= 7) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 112;");
        { // conv_main
            int ct = tid - 128;
            int cw = ct >> 5;
            int lane_2 = lane;
            long long pos_row = (long long)row * 2048 + (long long)lo;
            for (int c = ct; c < n / 4; c += 128) {
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(sList_addr + (unsigned int)(c * 16)), "l"(pos + (pos_row + (long long)(c * 4))));
            }
            long long bt_row = (long long)b * (long long)tw;
            bool bt_smem = tw <= 4096;
            if (bt_smem) {
                if ((tw & 3) == 0 && (reinterpret_cast<uint64_t>(bt) & 15) == 0) {
                    for (int c_1 = ct; c_1 < tw / 4; c_1 += 128) {
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                            :: "r"(sBt_addr + (unsigned int)(c_1 * 16)), "l"(bt + (bt_row + (long long)(c_1 * 4))));
                    }
                } else {
                    for (int c_2 = ct; c_2 < tw; c_2 += 128) {
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 4;"
                            :: "r"(sBt_addr + (unsigned int)(c_2 * 4)), "l"(bt + (bt_row + (long long)c_2)));
                    }
                }
            }
            asm volatile("cp.async.commit_group;");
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
            float sf_0 = ((((sb_0 & 128) != 0) != (sc1 < 0.0f)) ? -mag_0 : mag_0);
            float sixth_0 = __uint_as_float(1042983595);
            float ta_0;
            asm("mul.rn.f32 %0, %1, %2;" : "=f"(ta_0) : "f"(sf_0), "f"(sixth_0));
            float tb_0;
            asm("mul.rn.f32 %0, %1, %2;" : "=f"(tb_0) : "f"(mul_f32_rn_noftz(sf_0, 1.5f)), "f"(sixth_0));
            if (entry_0 < 256) {
                uint16_t _cvt_satfinite_e4m3x2_f32_0;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_0) : "f"(ta_0 * 0.5f), "f"(0.0f));
                uint16_t _cvt_satfinite_e4m3x2_f32_1;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_1) : "f"(tb_0), "f"(ta_0));
                unsigned int tab_lo_0 = (unsigned int)_cvt_satfinite_e4m3x2_f32_0 | (unsigned int)_cvt_satfinite_e4m3x2_f32_1 << 16;
                uint16_t _cvt_satfinite_e4m3x2_f32_2;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_2) : "f"(tb_0 * 2.0f), "f"(ta_0 * 2.0f));
                uint16_t _cvt_satfinite_e4m3x2_f32_3;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_3) : "f"(tb_0 * 4.0f), "f"(ta_0 * 4.0f));
                unsigned int tab_hi_0 = (unsigned int)_cvt_satfinite_e4m3x2_f32_2 | (unsigned int)_cvt_satfinite_e4m3x2_f32_3 << 16;
                #pragma unroll
                for (int rc_0 = 0; rc_0 < 4; rc_0++) {
                    int cpy_0 = rc_0 + lane_2 & 3;
                    asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(sTab_addr + (unsigned int)((entry_0 * 4 + cpy_0) * 8)), "r"(tab_lo_0), "r"(tab_hi_0) : "memory");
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
            float sf_1 = ((((sb_1 & 128) != 0) != (sc1 < 0.0f)) ? -mag_1 : mag_1);
            float sixth_1 = __uint_as_float(1042983595);
            float ta_1;
            asm("mul.rn.f32 %0, %1, %2;" : "=f"(ta_1) : "f"(sf_1), "f"(sixth_1));
            float tb_1;
            asm("mul.rn.f32 %0, %1, %2;" : "=f"(tb_1) : "f"(mul_f32_rn_noftz(sf_1, 1.5f)), "f"(sixth_1));
            if (entry_1 < 256) {
                uint16_t _cvt_satfinite_e4m3x2_f32_4;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_4) : "f"(ta_1 * 0.5f), "f"(0.0f));
                uint16_t _cvt_satfinite_e4m3x2_f32_5;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_5) : "f"(tb_1), "f"(ta_1));
                unsigned int tab_lo_1 = (unsigned int)_cvt_satfinite_e4m3x2_f32_4 | (unsigned int)_cvt_satfinite_e4m3x2_f32_5 << 16;
                uint16_t _cvt_satfinite_e4m3x2_f32_6;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_6) : "f"(tb_1 * 2.0f), "f"(ta_1 * 2.0f));
                uint16_t _cvt_satfinite_e4m3x2_f32_7;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_7) : "f"(tb_1 * 4.0f), "f"(ta_1 * 4.0f));
                unsigned int tab_hi_1 = (unsigned int)_cvt_satfinite_e4m3x2_f32_6 | (unsigned int)_cvt_satfinite_e4m3x2_f32_7 << 16;
                #pragma unroll
                for (int rc_1 = 0; rc_1 < 4; rc_1++) {
                    int cpy_1 = rc_1 + lane_2 & 3;
                    asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(sTab_addr + (unsigned int)((entry_1 * 4 + cpy_1) * 8)), "r"(tab_lo_1), "r"(tab_hi_1) : "memory");
                }
            }
            asm volatile("cp.async.wait_group 0;");
            asm volatile("barrier.sync 1, 128;" ::: "memory");
            int dpage = 0;
            int pg[16];
            #pragma unroll
            for (int k = 0; k < 16; k++) {
                int e = ct + k * 128;
                int pv = -1;
                if (e < n) {
                    pv = sList[e];
                }
                pg[k] = dpage;
                if (pv >= 0) {
                    if (bt_smem) {
                        pg[k] = sBt[pv >> 6];
                    } else {
                        pg[k] = bt[bt_row + (long long)(pv >> 6)];
                    }
                }
            }
            #pragma unroll
            for (int k_1 = 0; k_1 < 16; k_1++) {
                int e_1 = ct + k_1 * 128;
                int pv_4 = -1;
                if (e_1 < n) {
                    pv_4 = sList[e_1];
                }
                unsigned int tok = ((pv_4 >= 0) ? (unsigned int)(pv_4 & 63) : 0);
                unsigned int miss = ((pv_4 >= 0) ? 0 : 2147483648u);
                if (e_1 < ntiles * 64) {
                    sOff[e_1] = (unsigned int)pg[k_1] * 144 + tok | miss;
                    sList[e_1] = (int)((unsigned int)pg[k_1] * 1152 + (tok & 60) | miss >> 31);
                }
                unsigned int tbk = (tok & 3) << (unsigned int)(2 * (lane_2 & 15));
                unsigned int tlo;
                asm volatile("redux.sync.or.b32 %0, %1, 0xffffffff;" : "=r"(tlo) : "r"(((lane_2 < 16) ? tbk : 0)));
                unsigned int thi;
                asm volatile("redux.sync.or.b32 %0, %1, 0xffffffff;" : "=r"(thi) : "r"(((lane_2 >= 16) ? tbk : 0)));
                unsigned int vbal = __ballot_sync(0xFFFFFFFF, pv_4 >= 0);
                int e0 = e_1 - lane_2;
                if (lane_2 == 0 && e0 < ntiles * 64) {
                    sTok[e0 >> 4] = tlo;
                    sTok[(e0 >> 4) + 1] = thi;
                    sVal[e0 >> 5] = vbal;
                }
            }
            asm volatile("barrier.sync 1, 128;" ::: "memory");
            unsigned int tab_lane = sTab_addr + (unsigned int)((lane_2 & 3) * 8);
            int dchunk = ct & 7;
            int dkey = ct >> 3;
            uint8_t* kv_lane = kv + (dchunk * 16);
            unsigned int dst_lane = (unsigned int)(dkey * 144 + dchunk * 16);
            int schunk = ct & 3;
            int skey = ct >> 2;
            uint8_t* kvv_lane = kv + (9216 + dchunk * 16);
            if (0 < ntiles) {
                unsigned int rs = sRaw_addr + (unsigned int)(0 % 2 * 24576);
                {
                    unsigned int off_0 = sOff[0 * 64 + dkey];
                    unsigned int sz_0 = 16 - (off_0 >> 27 & 16);
                    unsigned int dst_0 = rs + dst_lane + 0;
                    unsigned int offa_0 = off_0 & 2147483647;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(dst_0), "l"(kv_lane + ((long long)offa_0 * 128)), "r"(sz_0));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(dst_0 + 10240), "l"(kvv_lane + ((long long)offa_0 * 128)), "r"(sz_0));
                    unsigned int off_1 = sOff[0 * 64 + dkey + 16];
                    unsigned int sz_1 = 16 - (off_1 >> 27 & 16);
                    unsigned int dst_1 = rs + dst_lane + 2304;
                    unsigned int offa_1 = off_1 & 2147483647;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(dst_1), "l"(kv_lane + ((long long)offa_1 * 128)), "r"(sz_1));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(dst_1 + 10240), "l"(kvv_lane + ((long long)offa_1 * 128)), "r"(sz_1));
                    unsigned int off_2 = sOff[0 * 64 + dkey + 32];
                    unsigned int sz_2 = 16 - (off_2 >> 27 & 16);
                    unsigned int dst_2 = rs + dst_lane + 4608;
                    unsigned int offa_2 = off_2 & 2147483647;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(dst_2), "l"(kv_lane + ((long long)offa_2 * 128)), "r"(sz_2));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(dst_2 + 10240), "l"(kvv_lane + ((long long)offa_2 * 128)), "r"(sz_2));
                    unsigned int off_3 = sOff[0 * 64 + dkey + 48];
                    unsigned int sz_3 = 16 - (off_3 >> 27 & 16);
                    unsigned int dst_3 = rs + dst_lane + 6912;
                    unsigned int offa_3 = off_3 & 2147483647;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(dst_3), "l"(kv_lane + ((long long)offa_3 * 128)), "r"(sz_3));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(dst_3 + 10240), "l"(kvv_lane + ((long long)offa_3 * 128)), "r"(sz_3));
                }
                {
                    int key2_0 = skey;
                    int e2_0 = 0 * 64 + key2_0;
                    unsigned int qf_0 = (unsigned int)sList[e2_0];
                    unsigned int sz2_0 = 16 - ((qf_0 & 1) << 4);
                    unsigned int qb_0 = qf_0 & 4294967292u;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(rs + (unsigned int)(19456 + key2_0 * 80 + schunk * 16)), "l"(kv + ((long long)(qb_0 + (unsigned int)(1088 + schunk)) * 16)), "r"(sz2_0));
                    if (schunk == 0) {
                        unsigned int tq_0 = sTok[e2_0 >> 4] >> (unsigned int)(2 * (e2_0 & 15)) & 3;
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                            :: "r"(rs + (unsigned int)(9216 + key2_0 * 16)), "l"(kv + ((long long)(qb_0 + tq_0 + 512) * 16)), "r"(sz2_0));
                    }
                    int key2_1 = skey + 32;
                    int e2_1 = 0 * 64 + key2_1;
                    unsigned int qf_1 = (unsigned int)sList[e2_1];
                    unsigned int sz2_1 = 16 - ((qf_1 & 1) << 4);
                    unsigned int qb_1 = qf_1 & 4294967292u;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(rs + (unsigned int)(19456 + key2_1 * 80 + schunk * 16)), "l"(kv + ((long long)(qb_1 + (unsigned int)(1088 + schunk)) * 16)), "r"(sz2_1));
                    if (schunk == 0) {
                        unsigned int tq_1 = sTok[e2_1 >> 4] >> (unsigned int)(2 * (e2_1 & 15)) & 3;
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                            :: "r"(rs + (unsigned int)(9216 + key2_1 * 16)), "l"(kv + ((long long)(qb_1 + tq_1 + 512) * 16)), "r"(sz2_1));
                    }
                }
                asm volatile(
                    "{\n\t"
                    "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                    "}"
                    :: "r"(raw_full_addr) : "memory");
            }
            unsigned int _phase_empty = 1;
            #pragma unroll 1
            for (int i_1 = 0; i_1 < ntiles; i_1++) {
                if (i_1 + 2 - 1 < ntiles) {
                    int _stage_raw_empty = (int)((unsigned int)(i_1 + 2 - 1) % 2);
                    int _parity_raw_empty = (int)((unsigned int)(i_1 + 2 - 1) / 2 % 2) ^ 1;
                    mbarrier_wait(raw_empty_addr + (_stage_raw_empty) * 8, _parity_raw_empty);
                    unsigned int rs_1 = sRaw_addr + (unsigned int)((i_1 + 2 - 1) % 2 * 24576);
                    {
                        unsigned int off_4 = sOff[(i_1 + 2 - 1) * 64 + dkey];
                        unsigned int sz_4 = 16 - (off_4 >> 27 & 16);
                        unsigned int dst_4 = rs_1 + dst_lane + 0;
                        unsigned int offa_4 = off_4 & 2147483647;
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                            :: "r"(dst_4), "l"(kv_lane + ((long long)offa_4 * 128)), "r"(sz_4));
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                            :: "r"(dst_4 + 10240), "l"(kvv_lane + ((long long)offa_4 * 128)), "r"(sz_4));
                        unsigned int off_5 = sOff[(i_1 + 2 - 1) * 64 + dkey + 16];
                        unsigned int sz_5 = 16 - (off_5 >> 27 & 16);
                        unsigned int dst_5 = rs_1 + dst_lane + 2304;
                        unsigned int offa_5 = off_5 & 2147483647;
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                            :: "r"(dst_5), "l"(kv_lane + ((long long)offa_5 * 128)), "r"(sz_5));
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                            :: "r"(dst_5 + 10240), "l"(kvv_lane + ((long long)offa_5 * 128)), "r"(sz_5));
                        unsigned int off_6 = sOff[(i_1 + 2 - 1) * 64 + dkey + 32];
                        unsigned int sz_6 = 16 - (off_6 >> 27 & 16);
                        unsigned int dst_6 = rs_1 + dst_lane + 4608;
                        unsigned int offa_6 = off_6 & 2147483647;
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                            :: "r"(dst_6), "l"(kv_lane + ((long long)offa_6 * 128)), "r"(sz_6));
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                            :: "r"(dst_6 + 10240), "l"(kvv_lane + ((long long)offa_6 * 128)), "r"(sz_6));
                        unsigned int off_7 = sOff[(i_1 + 2 - 1) * 64 + dkey + 48];
                        unsigned int sz_7 = 16 - (off_7 >> 27 & 16);
                        unsigned int dst_7 = rs_1 + dst_lane + 6912;
                        unsigned int offa_7 = off_7 & 2147483647;
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                            :: "r"(dst_7), "l"(kv_lane + ((long long)offa_7 * 128)), "r"(sz_7));
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                            :: "r"(dst_7 + 10240), "l"(kvv_lane + ((long long)offa_7 * 128)), "r"(sz_7));
                    }
                    {
                        int key2_2 = skey;
                        int e2_2 = (i_1 + 2 - 1) * 64 + key2_2;
                        unsigned int qf_2 = (unsigned int)sList[e2_2];
                        unsigned int sz2_2 = 16 - ((qf_2 & 1) << 4);
                        unsigned int qb_2 = qf_2 & 4294967292u;
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                            :: "r"(rs_1 + (unsigned int)(19456 + key2_2 * 80 + schunk * 16)), "l"(kv + ((long long)(qb_2 + (unsigned int)(1088 + schunk)) * 16)), "r"(sz2_2));
                        if (schunk == 0) {
                            unsigned int tq_2 = sTok[e2_2 >> 4] >> (unsigned int)(2 * (e2_2 & 15)) & 3;
                            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                                :: "r"(rs_1 + (unsigned int)(9216 + key2_2 * 16)), "l"(kv + ((long long)(qb_2 + tq_2 + 512) * 16)), "r"(sz2_2));
                        }
                        int key2_3 = skey + 32;
                        int e2_3 = (i_1 + 2 - 1) * 64 + key2_3;
                        unsigned int qf_3 = (unsigned int)sList[e2_3];
                        unsigned int sz2_3 = 16 - ((qf_3 & 1) << 4);
                        unsigned int qb_3 = qf_3 & 4294967292u;
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                            :: "r"(rs_1 + (unsigned int)(19456 + key2_3 * 80 + schunk * 16)), "l"(kv + ((long long)(qb_3 + (unsigned int)(1088 + schunk)) * 16)), "r"(sz2_3));
                        if (schunk == 0) {
                            unsigned int tq_3 = sTok[e2_3 >> 4] >> (unsigned int)(2 * (e2_3 & 15)) & 3;
                            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                                :: "r"(rs_1 + (unsigned int)(9216 + key2_3 * 16)), "l"(kv + ((long long)(qb_3 + tq_3 + 512) * 16)), "r"(sz2_3));
                        }
                    }
                    asm volatile(
                        "{\n\t"
                        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                        "}"
                        :: "r"(raw_full_addr + ((int)((unsigned int)(i_1 + 2 - 1) % 2)) * 8) : "memory");
                }
                int _stage_raw_full = (int)((unsigned int)i_1 % 2);
                int _parity_raw_full = (int)((unsigned int)i_1 / 2 % 2);
                mbarrier_wait(raw_full_addr + (_stage_raw_full) * 8, _parity_raw_full);
                mbarrier_wait(empty_addr, _phase_empty);
                unsigned int rs_2 = sRaw_addr + (unsigned int)(i_1 % 2 * 24576);
                unsigned int cv_1 = sCV_addr + 0 * 32768;
                int hk = cw & 1;
                int c2 = cw >> 1;
                int key = 32 * hk + lane_2;
                unsigned int rw[8];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&rw[0])), "=r"(*reinterpret_cast<uint32_t*>(&rw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rw[(0) + 3]))
                    : "r"(rs_2 + (unsigned int)(key * 144 + c2 * 32)));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&rw[4])), "=r"(*reinterpret_cast<uint32_t*>(&rw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rw[(4) + 3]))
                    : "r"(rs_2 + (unsigned int)(key * 144 + c2 * 32 + 16)));
                unsigned int scw[1];
                asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&scw[0])) : "r"(rs_2 + (unsigned int)(9216 + key * 16 + 4 * c2)));
                unsigned int ko[16];
                unsigned int sbyte_0 = scw[0] >> 0 & 255;
                unsigned int tt_0[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&tt_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&tt_0[(0) + 1]))
                    : "r"(tab_lane + sbyte_0 * 32));
                unsigned int tlo_0 = tt_0[0];
                unsigned int thi_0 = tt_0[1];
                unsigned int o0_0 = 0;
                unsigned int o1_0 = 0;
                unsigned int sel = rw[0] & 2004318071;
                unsigned int ws4 = rw[0] << 4;
                uint32_t _prmt_8;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_8) : "r"(tlo_0), "r"(thi_0), "r"(sel));
                uint32_t _prmt_9;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_9) : "r"(rw[0]), "r"(ws4));
                o0_0 = _prmt_8 ^ _prmt_9 & 2155905152u;
                uint32_t _prmt_10;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_10) : "r"(tlo_0), "r"(thi_0), "r"(sel >> 16));
                uint32_t _prmt_11;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_11) : "r"(rw[0]), "r"(ws4));
                o1_0 = _prmt_10 ^ _prmt_11 & 2155905152u;
                ko[0] = o0_0;
                ko[1] = o1_0;
                unsigned int o0_1 = 0;
                unsigned int o1_1 = 0;
                unsigned int sel_0 = rw[1] & 2004318071;
                unsigned int ws4_0 = rw[1] << 4;
                uint32_t _prmt_12;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_12) : "r"(tlo_0), "r"(thi_0), "r"(sel_0));
                uint32_t _prmt_13;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_13) : "r"(rw[1]), "r"(ws4_0));
                o0_1 = _prmt_12 ^ _prmt_13 & 2155905152u;
                uint32_t _prmt_14;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_14) : "r"(tlo_0), "r"(thi_0), "r"(sel_0 >> 16));
                uint32_t _prmt_15;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_15) : "r"(rw[1]), "r"(ws4_0));
                o1_1 = _prmt_14 ^ _prmt_15 & 2155905152u;
                ko[2] = o0_1;
                ko[3] = o1_1;
                unsigned int sbyte_1 = scw[0] >> 8 & 255;
                unsigned int tt_1[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&tt_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&tt_1[(0) + 1]))
                    : "r"(tab_lane + sbyte_1 * 32));
                unsigned int tlo_1 = tt_1[0];
                unsigned int thi_1 = tt_1[1];
                unsigned int o0_2 = 0;
                unsigned int o1_2 = 0;
                unsigned int sel_1 = rw[2] & 2004318071;
                unsigned int ws4_1 = rw[2] << 4;
                uint32_t _prmt_16;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_16) : "r"(tlo_1), "r"(thi_1), "r"(sel_1));
                uint32_t _prmt_17;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_17) : "r"(rw[2]), "r"(ws4_1));
                o0_2 = _prmt_16 ^ _prmt_17 & 2155905152u;
                uint32_t _prmt_18;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_18) : "r"(tlo_1), "r"(thi_1), "r"(sel_1 >> 16));
                uint32_t _prmt_19;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_19) : "r"(rw[2]), "r"(ws4_1));
                o1_2 = _prmt_18 ^ _prmt_19 & 2155905152u;
                ko[4] = o0_2;
                ko[5] = o1_2;
                unsigned int o0_3 = 0;
                unsigned int o1_3 = 0;
                unsigned int sel_2 = rw[3] & 2004318071;
                unsigned int ws4_2 = rw[3] << 4;
                uint32_t _prmt_20;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_20) : "r"(tlo_1), "r"(thi_1), "r"(sel_2));
                uint32_t _prmt_21;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_21) : "r"(rw[3]), "r"(ws4_2));
                o0_3 = _prmt_20 ^ _prmt_21 & 2155905152u;
                uint32_t _prmt_22;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_22) : "r"(tlo_1), "r"(thi_1), "r"(sel_2 >> 16));
                uint32_t _prmt_23;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_23) : "r"(rw[3]), "r"(ws4_2));
                o1_3 = _prmt_22 ^ _prmt_23 & 2155905152u;
                ko[6] = o0_3;
                ko[7] = o1_3;
                unsigned int sbyte_2 = scw[0] >> 16 & 255;
                unsigned int tt_2[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&tt_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&tt_2[(0) + 1]))
                    : "r"(tab_lane + sbyte_2 * 32));
                unsigned int tlo_2 = tt_2[0];
                unsigned int thi_2 = tt_2[1];
                unsigned int o0_4 = 0;
                unsigned int o1_4 = 0;
                unsigned int sel_3 = rw[4] & 2004318071;
                unsigned int ws4_3 = rw[4] << 4;
                uint32_t _prmt_24;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_24) : "r"(tlo_2), "r"(thi_2), "r"(sel_3));
                uint32_t _prmt_25;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_25) : "r"(rw[4]), "r"(ws4_3));
                o0_4 = _prmt_24 ^ _prmt_25 & 2155905152u;
                uint32_t _prmt_26;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_26) : "r"(tlo_2), "r"(thi_2), "r"(sel_3 >> 16));
                uint32_t _prmt_27;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_27) : "r"(rw[4]), "r"(ws4_3));
                o1_4 = _prmt_26 ^ _prmt_27 & 2155905152u;
                ko[8] = o0_4;
                ko[9] = o1_4;
                unsigned int o0_5 = 0;
                unsigned int o1_5 = 0;
                unsigned int sel_4 = rw[5] & 2004318071;
                unsigned int ws4_4 = rw[5] << 4;
                uint32_t _prmt_28;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_28) : "r"(tlo_2), "r"(thi_2), "r"(sel_4));
                uint32_t _prmt_29;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_29) : "r"(rw[5]), "r"(ws4_4));
                o0_5 = _prmt_28 ^ _prmt_29 & 2155905152u;
                uint32_t _prmt_30;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_30) : "r"(tlo_2), "r"(thi_2), "r"(sel_4 >> 16));
                uint32_t _prmt_31;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_31) : "r"(rw[5]), "r"(ws4_4));
                o1_5 = _prmt_30 ^ _prmt_31 & 2155905152u;
                ko[10] = o0_5;
                ko[11] = o1_5;
                unsigned int sbyte_3 = scw[0] >> 24 & 255;
                unsigned int tt_3[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&tt_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&tt_3[(0) + 1]))
                    : "r"(tab_lane + sbyte_3 * 32));
                unsigned int tlo_3 = tt_3[0];
                unsigned int thi_3 = tt_3[1];
                unsigned int o0_6 = 0;
                unsigned int o1_6 = 0;
                unsigned int sel_5 = rw[6] & 2004318071;
                unsigned int ws4_5 = rw[6] << 4;
                uint32_t _prmt_32;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_32) : "r"(tlo_3), "r"(thi_3), "r"(sel_5));
                uint32_t _prmt_33;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_33) : "r"(rw[6]), "r"(ws4_5));
                o0_6 = _prmt_32 ^ _prmt_33 & 2155905152u;
                uint32_t _prmt_34;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_34) : "r"(tlo_3), "r"(thi_3), "r"(sel_5 >> 16));
                uint32_t _prmt_35;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_35) : "r"(rw[6]), "r"(ws4_5));
                o1_6 = _prmt_34 ^ _prmt_35 & 2155905152u;
                ko[12] = o0_6;
                ko[13] = o1_6;
                unsigned int o0_7 = 0;
                unsigned int o1_7 = 0;
                unsigned int sel_6 = rw[7] & 2004318071;
                unsigned int ws4_6 = rw[7] << 4;
                uint32_t _prmt_36;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_36) : "r"(tlo_3), "r"(thi_3), "r"(sel_6));
                uint32_t _prmt_37;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_37) : "r"(rw[7]), "r"(ws4_6));
                o0_7 = _prmt_36 ^ _prmt_37 & 2155905152u;
                uint32_t _prmt_38;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_38) : "r"(tlo_3), "r"(thi_3), "r"(sel_6 >> 16));
                uint32_t _prmt_39;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_39) : "r"(rw[7]), "r"(ws4_6));
                o1_7 = _prmt_38 ^ _prmt_39 & 2155905152u;
                ko[14] = o0_7;
                ko[15] = o1_7;
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(cv_1 + (unsigned int)(4 * c2 * 1024 + key * 16)), "r"(ko[0]), "r"(ko[1]), "r"(ko[2]), "r"(ko[3]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(cv_1 + (unsigned int)((4 * c2 + 1) * 1024 + key * 16)), "r"(ko[4]), "r"(ko[5]), "r"(ko[6]), "r"(ko[7]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(cv_1 + (unsigned int)((4 * c2 + 2) * 1024 + key * 16)), "r"(ko[8]), "r"(ko[9]), "r"(ko[10]), "r"(ko[11]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(cv_1 + (unsigned int)((4 * c2 + 3) * 1024 + key * 16)), "r"(ko[12]), "r"(ko[13]), "r"(ko[14]), "r"(ko[15]) : "memory");
                int I2 = cw & 1;
                int C = cw >> 1;
                int r = lane_2 >> 2;
                int qq = lane_2 & 3;
                unsigned int xv[16];
                unsigned int vd_base = rs_2 + (unsigned int)(10240 + 64 * I2 + 8 * r + (16 * C + 2 * qq) * 144);
                unsigned int vs_base = rs_2 + (unsigned int)(19456 + (2 * I2 + (r >> 2)) * 16 + (r & 3) * 4 + (16 * C + 2 * qq) * 80);
                unsigned int tq = sTok[i_1 * 4 + C] >> (unsigned int)(4 * qq);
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
                    : "r"(tab_lane + vsb_0[0] * 32));
                unsigned int vlo_0 = vt2_0[0];
                unsigned int vhi_0 = vt2_0[1];
                unsigned int p0_0 = 0;
                unsigned int p1_0 = 0;
                unsigned int sel_7 = vw_0[0] & 2004318071;
                unsigned int ws4_7 = vw_0[0] << 4;
                uint32_t _prmt_40;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_40) : "r"(vlo_0), "r"(vhi_0), "r"(sel_7));
                uint32_t _prmt_41;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_41) : "r"(vw_0[0]), "r"(ws4_7));
                p0_0 = _prmt_40 ^ _prmt_41 & 2155905152u;
                uint32_t _prmt_42;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_42) : "r"(vlo_0), "r"(vhi_0), "r"(sel_7 >> 16));
                uint32_t _prmt_43;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_43) : "r"(vw_0[0]), "r"(ws4_7));
                p1_0 = _prmt_42 ^ _prmt_43 & 2155905152u;
                xv[0] = p0_0;
                xv[1] = p1_0;
                unsigned int p0_1 = 0;
                unsigned int p1_1 = 0;
                unsigned int sel_8 = vw_0[1] & 2004318071;
                unsigned int ws4_8 = vw_0[1] << 4;
                uint32_t _prmt_44;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_44) : "r"(vlo_0), "r"(vhi_0), "r"(sel_8));
                uint32_t _prmt_45;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_45) : "r"(vw_0[1]), "r"(ws4_8));
                p0_1 = _prmt_44 ^ _prmt_45 & 2155905152u;
                uint32_t _prmt_46;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_46) : "r"(vlo_0), "r"(vhi_0), "r"(sel_8 >> 16));
                uint32_t _prmt_47;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_47) : "r"(vw_0[1]), "r"(ws4_8));
                p1_1 = _prmt_46 ^ _prmt_47 & 2155905152u;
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
                    : "r"(tab_lane + vsb_1[0] * 32));
                unsigned int vlo_1 = vt2_1[0];
                unsigned int vhi_1 = vt2_1[1];
                unsigned int p0_2 = 0;
                unsigned int p1_2 = 0;
                unsigned int sel_9 = vw_1[0] & 2004318071;
                unsigned int ws4_9 = vw_1[0] << 4;
                uint32_t _prmt_48;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_48) : "r"(vlo_1), "r"(vhi_1), "r"(sel_9));
                uint32_t _prmt_49;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_49) : "r"(vw_1[0]), "r"(ws4_9));
                p0_2 = _prmt_48 ^ _prmt_49 & 2155905152u;
                uint32_t _prmt_50;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_50) : "r"(vlo_1), "r"(vhi_1), "r"(sel_9 >> 16));
                uint32_t _prmt_51;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_51) : "r"(vw_1[0]), "r"(ws4_9));
                p1_2 = _prmt_50 ^ _prmt_51 & 2155905152u;
                xv[4] = p0_2;
                xv[5] = p1_2;
                unsigned int p0_3 = 0;
                unsigned int p1_3 = 0;
                unsigned int sel_10 = vw_1[1] & 2004318071;
                unsigned int ws4_10 = vw_1[1] << 4;
                uint32_t _prmt_52;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_52) : "r"(vlo_1), "r"(vhi_1), "r"(sel_10));
                uint32_t _prmt_53;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_53) : "r"(vw_1[1]), "r"(ws4_10));
                p0_3 = _prmt_52 ^ _prmt_53 & 2155905152u;
                uint32_t _prmt_54;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_54) : "r"(vlo_1), "r"(vhi_1), "r"(sel_10 >> 16));
                uint32_t _prmt_55;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_55) : "r"(vw_1[1]), "r"(ws4_10));
                p1_3 = _prmt_54 ^ _prmt_55 & 2155905152u;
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
                    : "r"(tab_lane + vsb_2[0] * 32));
                unsigned int vlo_2 = vt2_2[0];
                unsigned int vhi_2 = vt2_2[1];
                unsigned int p0_4 = 0;
                unsigned int p1_4 = 0;
                unsigned int sel_11 = vw_2[0] & 2004318071;
                unsigned int ws4_11 = vw_2[0] << 4;
                uint32_t _prmt_56;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_56) : "r"(vlo_2), "r"(vhi_2), "r"(sel_11));
                uint32_t _prmt_57;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_57) : "r"(vw_2[0]), "r"(ws4_11));
                p0_4 = _prmt_56 ^ _prmt_57 & 2155905152u;
                uint32_t _prmt_58;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_58) : "r"(vlo_2), "r"(vhi_2), "r"(sel_11 >> 16));
                uint32_t _prmt_59;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_59) : "r"(vw_2[0]), "r"(ws4_11));
                p1_4 = _prmt_58 ^ _prmt_59 & 2155905152u;
                xv[8] = p0_4;
                xv[9] = p1_4;
                unsigned int p0_5 = 0;
                unsigned int p1_5 = 0;
                unsigned int sel_12 = vw_2[1] & 2004318071;
                unsigned int ws4_12 = vw_2[1] << 4;
                uint32_t _prmt_60;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_60) : "r"(vlo_2), "r"(vhi_2), "r"(sel_12));
                uint32_t _prmt_61;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_61) : "r"(vw_2[1]), "r"(ws4_12));
                p0_5 = _prmt_60 ^ _prmt_61 & 2155905152u;
                uint32_t _prmt_62;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_62) : "r"(vlo_2), "r"(vhi_2), "r"(sel_12 >> 16));
                uint32_t _prmt_63;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_63) : "r"(vw_2[1]), "r"(ws4_12));
                p1_5 = _prmt_62 ^ _prmt_63 & 2155905152u;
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
                    : "r"(tab_lane + vsb_3[0] * 32));
                unsigned int vlo_3 = vt2_3[0];
                unsigned int vhi_3 = vt2_3[1];
                unsigned int p0_6 = 0;
                unsigned int p1_6 = 0;
                unsigned int sel_13 = vw_3[0] & 2004318071;
                unsigned int ws4_13 = vw_3[0] << 4;
                uint32_t _prmt_64;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_64) : "r"(vlo_3), "r"(vhi_3), "r"(sel_13));
                uint32_t _prmt_65;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_65) : "r"(vw_3[0]), "r"(ws4_13));
                p0_6 = _prmt_64 ^ _prmt_65 & 2155905152u;
                uint32_t _prmt_66;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_66) : "r"(vlo_3), "r"(vhi_3), "r"(sel_13 >> 16));
                uint32_t _prmt_67;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_67) : "r"(vw_3[0]), "r"(ws4_13));
                p1_6 = _prmt_66 ^ _prmt_67 & 2155905152u;
                xv[12] = p0_6;
                xv[13] = p1_6;
                unsigned int p0_7 = 0;
                unsigned int p1_7 = 0;
                unsigned int sel_14 = vw_3[1] & 2004318071;
                unsigned int ws4_14 = vw_3[1] << 4;
                uint32_t _prmt_68;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_68) : "r"(vlo_3), "r"(vhi_3), "r"(sel_14));
                uint32_t _prmt_69;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_69) : "r"(vw_3[1]), "r"(ws4_14));
                p0_7 = _prmt_68 ^ _prmt_69 & 2155905152u;
                uint32_t _prmt_70;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_70) : "r"(vlo_3), "r"(vhi_3), "r"(sel_14 >> 16));
                uint32_t _prmt_71;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_71) : "r"(vw_3[1]), "r"(ws4_14));
                p1_7 = _prmt_70 ^ _prmt_71 & 2155905152u;
                xv[14] = p0_7;
                xv[15] = p1_7;
                unsigned int vt_addr = cv_1 + (unsigned int)(16384 + C * 4096 + (128 * I2 + 8 * (lane_2 >> 3) + (lane_2 & 7)) * 16);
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
                    uint32_t _prmt_72;
                    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_72) : "r"(x0), "r"(y0));
                    uint32_t _prmt_73;
                    asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_73) : "r"(x0), "r"(y0));
                    uint32_t _prmt_74;
                    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_74) : "r"(x1), "r"(y1));
                    uint32_t _prmt_75;
                    asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_75) : "r"(x1), "r"(y1));
                    uint32_t _stmatrix_addr_76 = static_cast<uint32_t>(vt_addr + (unsigned int)(dq * 512));
                    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                        :: "r"(_stmatrix_addr_76), "r"(*reinterpret_cast<const uint32_t*>(&_prmt_72)), "r"(*reinterpret_cast<const uint32_t*>(&_prmt_73)), "r"(*reinterpret_cast<const uint32_t*>(&_prmt_74)), "r"(*reinterpret_cast<const uint32_t*>(&_prmt_75))
                        : "memory");
                }
                int hk_0 = cw + 4 & 1;
                int c2_0 = cw + 4 >> 1;
                int key_0 = 32 * hk_0 + lane_2;
                unsigned int rw_0[8];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&rw_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&rw_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rw_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rw_0[(0) + 3]))
                    : "r"(rs_2 + (unsigned int)(key_0 * 144 + c2_0 * 32)));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&rw_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&rw_0[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rw_0[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rw_0[(4) + 3]))
                    : "r"(rs_2 + (unsigned int)(key_0 * 144 + c2_0 * 32 + 16)));
                unsigned int scw_0[1];
                asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&scw_0[0])) : "r"(rs_2 + (unsigned int)(9216 + key_0 * 16 + 4 * c2_0)));
                unsigned int ko_0[16];
                unsigned int sbyte_4 = scw_0[0] >> 0 & 255;
                unsigned int tt_4[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&tt_4[0])), "=r"(*reinterpret_cast<uint32_t*>(&tt_4[(0) + 1]))
                    : "r"(tab_lane + sbyte_4 * 32));
                unsigned int tlo_4 = tt_4[0];
                unsigned int thi_4 = tt_4[1];
                unsigned int o0_8 = 0;
                unsigned int o1_8 = 0;
                unsigned int sel_15 = rw_0[0] & 2004318071;
                unsigned int ws4_15 = rw_0[0] << 4;
                uint32_t _prmt_77;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_77) : "r"(tlo_4), "r"(thi_4), "r"(sel_15));
                uint32_t _prmt_78;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_78) : "r"(rw_0[0]), "r"(ws4_15));
                o0_8 = _prmt_77 ^ _prmt_78 & 2155905152u;
                uint32_t _prmt_79;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_79) : "r"(tlo_4), "r"(thi_4), "r"(sel_15 >> 16));
                uint32_t _prmt_80;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_80) : "r"(rw_0[0]), "r"(ws4_15));
                o1_8 = _prmt_79 ^ _prmt_80 & 2155905152u;
                ko_0[0] = o0_8;
                ko_0[1] = o1_8;
                unsigned int o0_9 = 0;
                unsigned int o1_9 = 0;
                unsigned int sel_16 = rw_0[1] & 2004318071;
                unsigned int ws4_16 = rw_0[1] << 4;
                uint32_t _prmt_81;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_81) : "r"(tlo_4), "r"(thi_4), "r"(sel_16));
                uint32_t _prmt_82;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_82) : "r"(rw_0[1]), "r"(ws4_16));
                o0_9 = _prmt_81 ^ _prmt_82 & 2155905152u;
                uint32_t _prmt_83;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_83) : "r"(tlo_4), "r"(thi_4), "r"(sel_16 >> 16));
                uint32_t _prmt_84;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_84) : "r"(rw_0[1]), "r"(ws4_16));
                o1_9 = _prmt_83 ^ _prmt_84 & 2155905152u;
                ko_0[2] = o0_9;
                ko_0[3] = o1_9;
                unsigned int sbyte_5 = scw_0[0] >> 8 & 255;
                unsigned int tt_5[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&tt_5[0])), "=r"(*reinterpret_cast<uint32_t*>(&tt_5[(0) + 1]))
                    : "r"(tab_lane + sbyte_5 * 32));
                unsigned int tlo_5 = tt_5[0];
                unsigned int thi_5 = tt_5[1];
                unsigned int o0_10 = 0;
                unsigned int o1_10 = 0;
                unsigned int sel_17 = rw_0[2] & 2004318071;
                unsigned int ws4_17 = rw_0[2] << 4;
                uint32_t _prmt_85;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_85) : "r"(tlo_5), "r"(thi_5), "r"(sel_17));
                uint32_t _prmt_86;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_86) : "r"(rw_0[2]), "r"(ws4_17));
                o0_10 = _prmt_85 ^ _prmt_86 & 2155905152u;
                uint32_t _prmt_87;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_87) : "r"(tlo_5), "r"(thi_5), "r"(sel_17 >> 16));
                uint32_t _prmt_88;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_88) : "r"(rw_0[2]), "r"(ws4_17));
                o1_10 = _prmt_87 ^ _prmt_88 & 2155905152u;
                ko_0[4] = o0_10;
                ko_0[5] = o1_10;
                unsigned int o0_11 = 0;
                unsigned int o1_11 = 0;
                unsigned int sel_18 = rw_0[3] & 2004318071;
                unsigned int ws4_18 = rw_0[3] << 4;
                uint32_t _prmt_89;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_89) : "r"(tlo_5), "r"(thi_5), "r"(sel_18));
                uint32_t _prmt_90;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_90) : "r"(rw_0[3]), "r"(ws4_18));
                o0_11 = _prmt_89 ^ _prmt_90 & 2155905152u;
                uint32_t _prmt_91;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_91) : "r"(tlo_5), "r"(thi_5), "r"(sel_18 >> 16));
                uint32_t _prmt_92;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_92) : "r"(rw_0[3]), "r"(ws4_18));
                o1_11 = _prmt_91 ^ _prmt_92 & 2155905152u;
                ko_0[6] = o0_11;
                ko_0[7] = o1_11;
                unsigned int sbyte_6 = scw_0[0] >> 16 & 255;
                unsigned int tt_6[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&tt_6[0])), "=r"(*reinterpret_cast<uint32_t*>(&tt_6[(0) + 1]))
                    : "r"(tab_lane + sbyte_6 * 32));
                unsigned int tlo_6 = tt_6[0];
                unsigned int thi_6 = tt_6[1];
                unsigned int o0_12 = 0;
                unsigned int o1_12 = 0;
                unsigned int sel_19 = rw_0[4] & 2004318071;
                unsigned int ws4_19 = rw_0[4] << 4;
                uint32_t _prmt_93;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_93) : "r"(tlo_6), "r"(thi_6), "r"(sel_19));
                uint32_t _prmt_94;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_94) : "r"(rw_0[4]), "r"(ws4_19));
                o0_12 = _prmt_93 ^ _prmt_94 & 2155905152u;
                uint32_t _prmt_95;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_95) : "r"(tlo_6), "r"(thi_6), "r"(sel_19 >> 16));
                uint32_t _prmt_96;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_96) : "r"(rw_0[4]), "r"(ws4_19));
                o1_12 = _prmt_95 ^ _prmt_96 & 2155905152u;
                ko_0[8] = o0_12;
                ko_0[9] = o1_12;
                unsigned int o0_13 = 0;
                unsigned int o1_13 = 0;
                unsigned int sel_20 = rw_0[5] & 2004318071;
                unsigned int ws4_20 = rw_0[5] << 4;
                uint32_t _prmt_97;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_97) : "r"(tlo_6), "r"(thi_6), "r"(sel_20));
                uint32_t _prmt_98;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_98) : "r"(rw_0[5]), "r"(ws4_20));
                o0_13 = _prmt_97 ^ _prmt_98 & 2155905152u;
                uint32_t _prmt_99;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_99) : "r"(tlo_6), "r"(thi_6), "r"(sel_20 >> 16));
                uint32_t _prmt_100;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_100) : "r"(rw_0[5]), "r"(ws4_20));
                o1_13 = _prmt_99 ^ _prmt_100 & 2155905152u;
                ko_0[10] = o0_13;
                ko_0[11] = o1_13;
                unsigned int sbyte_7 = scw_0[0] >> 24 & 255;
                unsigned int tt_7[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&tt_7[0])), "=r"(*reinterpret_cast<uint32_t*>(&tt_7[(0) + 1]))
                    : "r"(tab_lane + sbyte_7 * 32));
                unsigned int tlo_7 = tt_7[0];
                unsigned int thi_7 = tt_7[1];
                unsigned int o0_14 = 0;
                unsigned int o1_14 = 0;
                unsigned int sel_21 = rw_0[6] & 2004318071;
                unsigned int ws4_21 = rw_0[6] << 4;
                uint32_t _prmt_101;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_101) : "r"(tlo_7), "r"(thi_7), "r"(sel_21));
                uint32_t _prmt_102;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_102) : "r"(rw_0[6]), "r"(ws4_21));
                o0_14 = _prmt_101 ^ _prmt_102 & 2155905152u;
                uint32_t _prmt_103;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_103) : "r"(tlo_7), "r"(thi_7), "r"(sel_21 >> 16));
                uint32_t _prmt_104;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_104) : "r"(rw_0[6]), "r"(ws4_21));
                o1_14 = _prmt_103 ^ _prmt_104 & 2155905152u;
                ko_0[12] = o0_14;
                ko_0[13] = o1_14;
                unsigned int o0_15 = 0;
                unsigned int o1_15 = 0;
                unsigned int sel_22 = rw_0[7] & 2004318071;
                unsigned int ws4_22 = rw_0[7] << 4;
                uint32_t _prmt_105;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_105) : "r"(tlo_7), "r"(thi_7), "r"(sel_22));
                uint32_t _prmt_106;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_106) : "r"(rw_0[7]), "r"(ws4_22));
                o0_15 = _prmt_105 ^ _prmt_106 & 2155905152u;
                uint32_t _prmt_107;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_107) : "r"(tlo_7), "r"(thi_7), "r"(sel_22 >> 16));
                uint32_t _prmt_108;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_108) : "r"(rw_0[7]), "r"(ws4_22));
                o1_15 = _prmt_107 ^ _prmt_108 & 2155905152u;
                ko_0[14] = o0_15;
                ko_0[15] = o1_15;
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(cv_1 + (unsigned int)(4 * c2_0 * 1024 + key_0 * 16)), "r"(ko_0[0]), "r"(ko_0[1]), "r"(ko_0[2]), "r"(ko_0[3]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(cv_1 + (unsigned int)((4 * c2_0 + 1) * 1024 + key_0 * 16)), "r"(ko_0[4]), "r"(ko_0[5]), "r"(ko_0[6]), "r"(ko_0[7]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(cv_1 + (unsigned int)((4 * c2_0 + 2) * 1024 + key_0 * 16)), "r"(ko_0[8]), "r"(ko_0[9]), "r"(ko_0[10]), "r"(ko_0[11]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(cv_1 + (unsigned int)((4 * c2_0 + 3) * 1024 + key_0 * 16)), "r"(ko_0[12]), "r"(ko_0[13]), "r"(ko_0[14]), "r"(ko_0[15]) : "memory");
                int I2_0 = cw + 4 & 1;
                int C_0 = cw + 4 >> 1;
                int r_0 = lane_2 >> 2;
                int qq_0 = lane_2 & 3;
                unsigned int xv_0[16];
                unsigned int vd_base_0 = rs_2 + (unsigned int)(10240 + 64 * I2_0 + 8 * r_0 + (16 * C_0 + 2 * qq_0) * 144);
                unsigned int vs_base_0 = rs_2 + (unsigned int)(19456 + (2 * I2_0 + (r_0 >> 2)) * 16 + (r_0 & 3) * 4 + (16 * C_0 + 2 * qq_0) * 80);
                unsigned int tq_4 = sTok[i_1 * 4 + C_0] >> (unsigned int)(4 * qq_0);
                unsigned int vw_4[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw_4[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw_4[(0) + 1]))
                    : "r"(vd_base_0 + 0));
                unsigned int vtok_4 = tq_4 >> 0 & 3;
                unsigned int vsb_4[1];
                asm volatile("ld.shared.u8 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&vsb_4[0])) : "r"(vs_base_0 + 0 + vtok_4));
                unsigned int vt2_4[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vt2_4[0])), "=r"(*reinterpret_cast<uint32_t*>(&vt2_4[(0) + 1]))
                    : "r"(tab_lane + vsb_4[0] * 32));
                unsigned int vlo_4 = vt2_4[0];
                unsigned int vhi_4 = vt2_4[1];
                unsigned int p0_8 = 0;
                unsigned int p1_8 = 0;
                unsigned int sel_23 = vw_4[0] & 2004318071;
                unsigned int ws4_23 = vw_4[0] << 4;
                uint32_t _prmt_109;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_109) : "r"(vlo_4), "r"(vhi_4), "r"(sel_23));
                uint32_t _prmt_110;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_110) : "r"(vw_4[0]), "r"(ws4_23));
                p0_8 = _prmt_109 ^ _prmt_110 & 2155905152u;
                uint32_t _prmt_111;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_111) : "r"(vlo_4), "r"(vhi_4), "r"(sel_23 >> 16));
                uint32_t _prmt_112;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_112) : "r"(vw_4[0]), "r"(ws4_23));
                p1_8 = _prmt_111 ^ _prmt_112 & 2155905152u;
                xv_0[0] = p0_8;
                xv_0[1] = p1_8;
                unsigned int p0_9 = 0;
                unsigned int p1_9 = 0;
                unsigned int sel_24 = vw_4[1] & 2004318071;
                unsigned int ws4_24 = vw_4[1] << 4;
                uint32_t _prmt_113;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_113) : "r"(vlo_4), "r"(vhi_4), "r"(sel_24));
                uint32_t _prmt_114;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_114) : "r"(vw_4[1]), "r"(ws4_24));
                p0_9 = _prmt_113 ^ _prmt_114 & 2155905152u;
                uint32_t _prmt_115;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_115) : "r"(vlo_4), "r"(vhi_4), "r"(sel_24 >> 16));
                uint32_t _prmt_116;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_116) : "r"(vw_4[1]), "r"(ws4_24));
                p1_9 = _prmt_115 ^ _prmt_116 & 2155905152u;
                xv_0[2] = p0_9;
                xv_0[3] = p1_9;
                unsigned int vw_5[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw_5[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw_5[(0) + 1]))
                    : "r"(vd_base_0 + 144));
                unsigned int vtok_5 = tq_4 >> 2 & 3;
                unsigned int vsb_5[1];
                asm volatile("ld.shared.u8 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&vsb_5[0])) : "r"(vs_base_0 + 80 + vtok_5));
                unsigned int vt2_5[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vt2_5[0])), "=r"(*reinterpret_cast<uint32_t*>(&vt2_5[(0) + 1]))
                    : "r"(tab_lane + vsb_5[0] * 32));
                unsigned int vlo_5 = vt2_5[0];
                unsigned int vhi_5 = vt2_5[1];
                unsigned int p0_10 = 0;
                unsigned int p1_10 = 0;
                unsigned int sel_25 = vw_5[0] & 2004318071;
                unsigned int ws4_25 = vw_5[0] << 4;
                uint32_t _prmt_117;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_117) : "r"(vlo_5), "r"(vhi_5), "r"(sel_25));
                uint32_t _prmt_118;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_118) : "r"(vw_5[0]), "r"(ws4_25));
                p0_10 = _prmt_117 ^ _prmt_118 & 2155905152u;
                uint32_t _prmt_119;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_119) : "r"(vlo_5), "r"(vhi_5), "r"(sel_25 >> 16));
                uint32_t _prmt_120;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_120) : "r"(vw_5[0]), "r"(ws4_25));
                p1_10 = _prmt_119 ^ _prmt_120 & 2155905152u;
                xv_0[4] = p0_10;
                xv_0[5] = p1_10;
                unsigned int p0_11 = 0;
                unsigned int p1_11 = 0;
                unsigned int sel_26 = vw_5[1] & 2004318071;
                unsigned int ws4_26 = vw_5[1] << 4;
                uint32_t _prmt_121;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_121) : "r"(vlo_5), "r"(vhi_5), "r"(sel_26));
                uint32_t _prmt_122;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_122) : "r"(vw_5[1]), "r"(ws4_26));
                p0_11 = _prmt_121 ^ _prmt_122 & 2155905152u;
                uint32_t _prmt_123;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_123) : "r"(vlo_5), "r"(vhi_5), "r"(sel_26 >> 16));
                uint32_t _prmt_124;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_124) : "r"(vw_5[1]), "r"(ws4_26));
                p1_11 = _prmt_123 ^ _prmt_124 & 2155905152u;
                xv_0[6] = p0_11;
                xv_0[7] = p1_11;
                unsigned int vw_6[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw_6[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw_6[(0) + 1]))
                    : "r"(vd_base_0 + 1152));
                unsigned int vtok_6 = tq_4 >> 16 & 3;
                unsigned int vsb_6[1];
                asm volatile("ld.shared.u8 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&vsb_6[0])) : "r"(vs_base_0 + 640 + vtok_6));
                unsigned int vt2_6[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vt2_6[0])), "=r"(*reinterpret_cast<uint32_t*>(&vt2_6[(0) + 1]))
                    : "r"(tab_lane + vsb_6[0] * 32));
                unsigned int vlo_6 = vt2_6[0];
                unsigned int vhi_6 = vt2_6[1];
                unsigned int p0_12 = 0;
                unsigned int p1_12 = 0;
                unsigned int sel_27 = vw_6[0] & 2004318071;
                unsigned int ws4_27 = vw_6[0] << 4;
                uint32_t _prmt_125;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_125) : "r"(vlo_6), "r"(vhi_6), "r"(sel_27));
                uint32_t _prmt_126;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_126) : "r"(vw_6[0]), "r"(ws4_27));
                p0_12 = _prmt_125 ^ _prmt_126 & 2155905152u;
                uint32_t _prmt_127;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_127) : "r"(vlo_6), "r"(vhi_6), "r"(sel_27 >> 16));
                uint32_t _prmt_128;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_128) : "r"(vw_6[0]), "r"(ws4_27));
                p1_12 = _prmt_127 ^ _prmt_128 & 2155905152u;
                xv_0[8] = p0_12;
                xv_0[9] = p1_12;
                unsigned int p0_13 = 0;
                unsigned int p1_13 = 0;
                unsigned int sel_28 = vw_6[1] & 2004318071;
                unsigned int ws4_28 = vw_6[1] << 4;
                uint32_t _prmt_129;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_129) : "r"(vlo_6), "r"(vhi_6), "r"(sel_28));
                uint32_t _prmt_130;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_130) : "r"(vw_6[1]), "r"(ws4_28));
                p0_13 = _prmt_129 ^ _prmt_130 & 2155905152u;
                uint32_t _prmt_131;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_131) : "r"(vlo_6), "r"(vhi_6), "r"(sel_28 >> 16));
                uint32_t _prmt_132;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_132) : "r"(vw_6[1]), "r"(ws4_28));
                p1_13 = _prmt_131 ^ _prmt_132 & 2155905152u;
                xv_0[10] = p0_13;
                xv_0[11] = p1_13;
                unsigned int vw_7[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw_7[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw_7[(0) + 1]))
                    : "r"(vd_base_0 + 1296));
                unsigned int vtok_7 = tq_4 >> 18 & 3;
                unsigned int vsb_7[1];
                asm volatile("ld.shared.u8 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&vsb_7[0])) : "r"(vs_base_0 + 720 + vtok_7));
                unsigned int vt2_7[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vt2_7[0])), "=r"(*reinterpret_cast<uint32_t*>(&vt2_7[(0) + 1]))
                    : "r"(tab_lane + vsb_7[0] * 32));
                unsigned int vlo_7 = vt2_7[0];
                unsigned int vhi_7 = vt2_7[1];
                unsigned int p0_14 = 0;
                unsigned int p1_14 = 0;
                unsigned int sel_29 = vw_7[0] & 2004318071;
                unsigned int ws4_29 = vw_7[0] << 4;
                uint32_t _prmt_133;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_133) : "r"(vlo_7), "r"(vhi_7), "r"(sel_29));
                uint32_t _prmt_134;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_134) : "r"(vw_7[0]), "r"(ws4_29));
                p0_14 = _prmt_133 ^ _prmt_134 & 2155905152u;
                uint32_t _prmt_135;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_135) : "r"(vlo_7), "r"(vhi_7), "r"(sel_29 >> 16));
                uint32_t _prmt_136;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_136) : "r"(vw_7[0]), "r"(ws4_29));
                p1_14 = _prmt_135 ^ _prmt_136 & 2155905152u;
                xv_0[12] = p0_14;
                xv_0[13] = p1_14;
                unsigned int p0_15 = 0;
                unsigned int p1_15 = 0;
                unsigned int sel_30 = vw_7[1] & 2004318071;
                unsigned int ws4_30 = vw_7[1] << 4;
                uint32_t _prmt_137;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_137) : "r"(vlo_7), "r"(vhi_7), "r"(sel_30));
                uint32_t _prmt_138;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_138) : "r"(vw_7[1]), "r"(ws4_30));
                p0_15 = _prmt_137 ^ _prmt_138 & 2155905152u;
                uint32_t _prmt_139;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_139) : "r"(vlo_7), "r"(vhi_7), "r"(sel_30 >> 16));
                uint32_t _prmt_140;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_140) : "r"(vw_7[1]), "r"(ws4_30));
                p1_15 = _prmt_139 ^ _prmt_140 & 2155905152u;
                xv_0[14] = p0_15;
                xv_0[15] = p1_15;
                unsigned int vt_addr_0 = cv_1 + (unsigned int)(16384 + C_0 * 4096 + (128 * I2_0 + 8 * (lane_2 >> 3) + (lane_2 & 7)) * 16);
                #pragma unroll
                for (int dq_1 = 0; dq_1 < 4; dq_1++) {
                    uint32_t x0_1;
                    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(x0_1) : "r"(xv_0[dq_1]), "r"(xv_0[4 + dq_1]));
                    uint32_t x1_1;
                    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(x1_1) : "r"(xv_0[dq_1]), "r"(xv_0[4 + dq_1]));
                    uint32_t y0_1;
                    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(y0_1) : "r"(xv_0[8 + dq_1]), "r"(xv_0[12 + dq_1]));
                    uint32_t y1_1;
                    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(y1_1) : "r"(xv_0[8 + dq_1]), "r"(xv_0[12 + dq_1]));
                    uint32_t _prmt_141;
                    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_141) : "r"(x0_1), "r"(y0_1));
                    uint32_t _prmt_142;
                    asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_142) : "r"(x0_1), "r"(y0_1));
                    uint32_t _prmt_143;
                    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_143) : "r"(x1_1), "r"(y1_1));
                    uint32_t _prmt_144;
                    asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_144) : "r"(x1_1), "r"(y1_1));
                    uint32_t _stmatrix_addr_145 = static_cast<uint32_t>(vt_addr_0 + (unsigned int)(dq_1 * 512));
                    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                        :: "r"(_stmatrix_addr_145), "r"(*reinterpret_cast<const uint32_t*>(&_prmt_141)), "r"(*reinterpret_cast<const uint32_t*>(&_prmt_142)), "r"(*reinterpret_cast<const uint32_t*>(&_prmt_143)), "r"(*reinterpret_cast<const uint32_t*>(&_prmt_144))
                        : "memory");
                }
                mbarrier_arrive(raw_empty_addr + ((int)((unsigned int)i_1 % 2)) * 8);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbarrier_arrive(full_addr);
                _phase_empty ^= 1;
            }
        }
    }

    // Cleanup
}

} // extern "C"

