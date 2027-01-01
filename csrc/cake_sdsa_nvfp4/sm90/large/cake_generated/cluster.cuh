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
#define NUM_CV_PIPE_STAGES 2
#define SMEM_SCV_OFF 1024
#define SMEM_SCV_STAGE_BYTES 65536
#define SMEM_SCV_STRIDE 65536
#define SMEM_SRAW_OFF 66560
#define SMEM_SRAW_STAGE_BYTES 98304
#define SMEM_SRAW_STRIDE 98304
#define SMEM_STAB_OFF 164864
#define SMEM_STAB_STAGE_BYTES 2048
#define SMEM_STAB_STRIDE 2048
#define SMEM_SQ_OFF 166912
#define SMEM_SQ_STAGE_BYTES 16384
#define SMEM_SQ_STRIDE 16384
#define SMEM_SLIST_OFF 183296
#define SMEM_SLIST_STAGE_BYTES 1024
#define SMEM_SLIST_STRIDE 1024
#define SMEM_SOFF_OFF 184320
#define SMEM_SOFF_STAGE_BYTES 1024
#define SMEM_SOFF_STRIDE 1024
#define SMEM_SVB_OFF 185344
#define SMEM_SVB_STAGE_BYTES 16
#define SMEM_SVB_STRIDE 16
#define SMEM_STOK_OFF 185360
#define SMEM_STOK_STAGE_BYTES 64
#define SMEM_STOK_STRIDE 64
#define SMEM_SBT_OFF 140288
#define SMEM_SBT_STAGE_BYTES 16384
#define SMEM_SBT_STRIDE 16384
#define SMEM_SRED_OFF 1024
#define SMEM_SRED_STAGE_BYTES 65536
#define SMEM_SRED_STRIDE 65536
#define SMEM_SMERGE_OFF 185424
#define SMEM_SMERGE_STAGE_BYTES 33024
#define SMEM_SMERGE_STRIDE 33024
#define SMEM_TOTAL 218496
#define THREADS 384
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

__device__ __forceinline__ void mbarrier_wait_cluster_hint(
        int mbar_addr, int phase, uint32_t suspend_time_hint) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT_CLUSTER_HINT:\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64"
        " P1, [%0], %1, %2;\n\t"
        "@P1 bra.uni DONE_CLUSTER_HINT;\n\t"
        "bra.uni LAB_WAIT_CLUSTER_HINT;\n\t"
        "DONE_CLUSTER_HINT:\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"(phase), "r"(suspend_time_hint) : "memory");
}


__device__ __forceinline__ void mbarrier_arrive(int mbar_addr) {
    asm volatile(
        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];"
        :: "r"(mbar_addr) : "memory");
}


__device__ __forceinline__ void mbarrier_arrive_expect_tx(int mbar_addr, uint32_t bytes) {
    asm volatile(
        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
        :: "r"(mbar_addr), "r"(bytes) : "memory");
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

__global__ __launch_bounds__(384, LAUNCH_MIN_BLOCKS) __cluster_dims__(8,1,1) void
kernel_kf_cake_cluster(uint8_t* __restrict__ q, uint8_t* __restrict__ kv, int* __restrict__ pos, int* __restrict__ bt, unsigned int* __restrict__ out, float* __restrict__ ws, unsigned int* __restrict__ cnt, float sc1, float sc2, int rows, int tw, int S, int nh)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int mbar_base = smem;
    #define full_addr (mbar_base + 0)
    #define empty_addr (mbar_base + 16)
    #define raw_full_addr (mbar_base + 32)
    #define raw_empty_addr (mbar_base + 64)
    #define merge_full_addr (mbar_base + 96)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;
    const unsigned int clusters_x = gridDim.x / 8;
    const unsigned int cluster_id = ((blockIdx.z * gridDim.y + blockIdx.y) * clusters_x) + blockIdx.x / 8;
    const unsigned int num_clusters = clusters_x * gridDim.y * gridDim.z;

    int cta_rank;
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));

    // Kernel setup ops
    uint8_t* sCV = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int sCV_addr = smem + 1024;
    uint8_t* sRaw = reinterpret_cast<uint8_t*>(smem_raw + 66560);
    const int sRaw_addr = smem + 66560;
    unsigned int* sTab = reinterpret_cast<unsigned int*>(smem_raw + 164864);
    const int sTab_addr = smem + 164864;
    uint8_t* sQ = reinterpret_cast<uint8_t*>(smem_raw + 166912);
    const int sQ_addr = smem + 166912;
    int* sList = reinterpret_cast<int*>(smem_raw + 183296);
    const int sList_addr = smem + 183296;
    unsigned int* sOff = reinterpret_cast<unsigned int*>(smem_raw + 184320);
    const int sOff_addr = smem + 184320;
    unsigned int* sVb = reinterpret_cast<unsigned int*>(smem_raw + 185344);
    const int sVb_addr = smem + 185344;
    unsigned int* sTok = reinterpret_cast<unsigned int*>(smem_raw + 185360);
    const int sTok_addr = smem + 185360;
    int* sBt = reinterpret_cast<int*>(smem_raw + 140288);
    const int sBt_addr = smem + 140288;
    float* sRed = reinterpret_cast<float*>(smem_raw + 1024);
    const int sRed_addr = smem + 1024;
    float* sMerge = reinterpret_cast<float*>(smem_raw + 185424);
    const int sMerge_addr = smem + 185424;

    // Mbarrier init (5 pipeline groups, 0 ordered-sequence groups, 13 barriers)
    // Mbarriers at smem_raw[0..104)

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // --- pipeline 'cv_pipe' ---
            // full: 2 barriers, init_count=256
            mbarrier_init(smem + 0, 256);
            mbarrier_init(smem + 8, 256);
            // empty: 2 barriers, init_count=128
            mbarrier_init(smem + 16, 128);
            mbarrier_init(smem + 24, 128);
            // raw_full: 4 barriers, init_count=256
            mbarrier_init(smem + 32, 256);
            mbarrier_init(smem + 40, 256);
            mbarrier_init(smem + 48, 256);
            mbarrier_init(smem + 56, 256);
            // raw_empty: 4 barriers, init_count=256
            mbarrier_init(smem + 64, 256);
            mbarrier_init(smem + 72, 256);
            mbarrier_init(smem + 80, 256);
            mbarrier_init(smem + 88, 256);
            // merge_full: 1 barriers, init_count=1
            mbarrier_init(smem + 96, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    // Kernel post-init ops
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    // Each CTA covers 256 consecutive positions. Vote once per 64-key
    // tile at the existing barrier. Empty CTAs still join the DSMEM merge.
    constexpr int split_count = 8, n = 2048 / split_count, tile_keys = 64;
    const bool live = warp == 1 && lane < n / tile_keys &&
                      pos[(long long)blockIdx.x * n + lane * tile_keys] >= 0;
    const int ntiles = make_warp_uniform(__syncthreads_count(live));
    int row = blockIdx.x / split_count;
    int jsplit = blockIdx.x - row * split_count;
    int b = row / rows;
    int lo = jsplit * n;
    int rper = (nh + 8 - 1) / 8;
    int r_lo = ((nh) < (jsplit * rper) ? (nh) : (jsplit * rper));
    int r_hi = ((nh) < (r_lo + rper) ? (nh) : (r_lo + rper));
    if (tid == 0) {
        unsigned int incoming = (unsigned int)(7 * (r_hi - r_lo) * 258 * 4);
        mbarrier_arrive_expect_tx(merge_full_addr, incoming);
    }

    // ---- Role: cons ----
    if (warp <= 3) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 240;");
        { // cons_main
            long long q_row = (long long)row * (long long)nh * 256;
            int wq = warp;
            int g = lane >> 2;
            int qd = lane & 3;
            unsigned int qa[32] = {0};
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                int idx = tid + k * 128;
                int m = idx >> 4;
                int c = idx & 15;
                int h = (m >> 4) * 8 + (m & 7);
                bool qv = (m & 15) < 8 && h < nh;
                unsigned int qsz = ((qv) ? 16 : 0);
                long long qoff = ((qv) ? q_row + (long long)(h * 256 + c * 16) : 0);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(sQ_addr + (unsigned int)(c * 1024 + m * 16)), "l"(q + qoff), "r"(qsz));
            }
            asm volatile("cp.async.commit_group;");
            asm volatile("cp.async.wait_group 0;");
            asm volatile("barrier.sync 2, 128;" ::: "memory");
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[0])) : "r"(sQ_addr + (unsigned int)((16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[2])) : "r"(sQ_addr + (unsigned int)(1024 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[4])) : "r"(sQ_addr + (unsigned int)(2048 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[6])) : "r"(sQ_addr + (unsigned int)(3072 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[8])) : "r"(sQ_addr + (unsigned int)(4096 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[10])) : "r"(sQ_addr + (unsigned int)(5120 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[12])) : "r"(sQ_addr + (unsigned int)(6144 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[14])) : "r"(sQ_addr + (unsigned int)(7168 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[16])) : "r"(sQ_addr + (unsigned int)(8192 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[18])) : "r"(sQ_addr + (unsigned int)(9216 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[20])) : "r"(sQ_addr + (unsigned int)(10240 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[22])) : "r"(sQ_addr + (unsigned int)(11264 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[24])) : "r"(sQ_addr + (unsigned int)(12288 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[26])) : "r"(sQ_addr + (unsigned int)(13312 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[28])) : "r"(sQ_addr + (unsigned int)(14336 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[30])) : "r"(sQ_addr + (unsigned int)(15360 + (16 * wq + g) * 16 + 4 * qd)));
            float o[128] = {0};
            float sacc[32];
            unsigned int pr[8];
            float mrun = -CUDART_INF_F;
            float lrun = 0.0f;
            unsigned int stage = 0;
            unsigned int _phase_full = 0;
            #pragma unroll 1
            for (int i = 0; i < ntiles; i++) {
                mbarrier_wait(full_addr + (stage) * 8, _phase_full);
                unsigned int cv = sCV_addr + stage * 32768;
                unsigned long long k_desc = (unsigned long long)((cv + 0 & 262143) >> 4 | 4194304) | 34359738368;
                unsigned long long v_desc = (unsigned long long)((cv + 16384 & 262143) >> 4 | 16777216) | 34359738368;
                asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
                    : "=f"(sacc[0]), "=f"(sacc[1]), "=f"(sacc[2]), "=f"(sacc[3]), "=f"(sacc[4]), "=f"(sacc[5]), "=f"(sacc[6]), "=f"(sacc[7]), "=f"(sacc[8]), "=f"(sacc[9]), "=f"(sacc[10]), "=f"(sacc[11]), "=f"(sacc[12]), "=f"(sacc[13]), "=f"(sacc[14]), "=f"(sacc[15]), "=f"(sacc[16]), "=f"(sacc[17]), "=f"(sacc[18]), "=f"(sacc[19]), "=f"(sacc[20]), "=f"(sacc[21]), "=f"(sacc[22]), "=f"(sacc[23]), "=f"(sacc[24]), "=f"(sacc[25]), "=f"(sacc[26]), "=f"(sacc[27]), "=f"(sacc[28]), "=f"(sacc[29]), "=f"(sacc[30]), "=f"(sacc[31])
                    : "r"(qa[0]), "r"(qa[1]), "r"(qa[2]), "r"(qa[3]), "l"((uint64_t)(k_desc + 0))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
                    : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3]), "+f"(sacc[4]), "+f"(sacc[5]), "+f"(sacc[6]), "+f"(sacc[7]), "+f"(sacc[8]), "+f"(sacc[9]), "+f"(sacc[10]), "+f"(sacc[11]), "+f"(sacc[12]), "+f"(sacc[13]), "+f"(sacc[14]), "+f"(sacc[15]), "+f"(sacc[16]), "+f"(sacc[17]), "+f"(sacc[18]), "+f"(sacc[19]), "+f"(sacc[20]), "+f"(sacc[21]), "+f"(sacc[22]), "+f"(sacc[23]), "+f"(sacc[24]), "+f"(sacc[25]), "+f"(sacc[26]), "+f"(sacc[27]), "+f"(sacc[28]), "+f"(sacc[29]), "+f"(sacc[30]), "+f"(sacc[31])
                    : "r"(qa[4]), "r"(qa[5]), "r"(qa[6]), "r"(qa[7]), "l"((uint64_t)(k_desc + 128))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
                    : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3]), "+f"(sacc[4]), "+f"(sacc[5]), "+f"(sacc[6]), "+f"(sacc[7]), "+f"(sacc[8]), "+f"(sacc[9]), "+f"(sacc[10]), "+f"(sacc[11]), "+f"(sacc[12]), "+f"(sacc[13]), "+f"(sacc[14]), "+f"(sacc[15]), "+f"(sacc[16]), "+f"(sacc[17]), "+f"(sacc[18]), "+f"(sacc[19]), "+f"(sacc[20]), "+f"(sacc[21]), "+f"(sacc[22]), "+f"(sacc[23]), "+f"(sacc[24]), "+f"(sacc[25]), "+f"(sacc[26]), "+f"(sacc[27]), "+f"(sacc[28]), "+f"(sacc[29]), "+f"(sacc[30]), "+f"(sacc[31])
                    : "r"(qa[8]), "r"(qa[9]), "r"(qa[10]), "r"(qa[11]), "l"((uint64_t)(k_desc + 256))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
                    : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3]), "+f"(sacc[4]), "+f"(sacc[5]), "+f"(sacc[6]), "+f"(sacc[7]), "+f"(sacc[8]), "+f"(sacc[9]), "+f"(sacc[10]), "+f"(sacc[11]), "+f"(sacc[12]), "+f"(sacc[13]), "+f"(sacc[14]), "+f"(sacc[15]), "+f"(sacc[16]), "+f"(sacc[17]), "+f"(sacc[18]), "+f"(sacc[19]), "+f"(sacc[20]), "+f"(sacc[21]), "+f"(sacc[22]), "+f"(sacc[23]), "+f"(sacc[24]), "+f"(sacc[25]), "+f"(sacc[26]), "+f"(sacc[27]), "+f"(sacc[28]), "+f"(sacc[29]), "+f"(sacc[30]), "+f"(sacc[31])
                    : "r"(qa[12]), "r"(qa[13]), "r"(qa[14]), "r"(qa[15]), "l"((uint64_t)(k_desc + 384))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
                    : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3]), "+f"(sacc[4]), "+f"(sacc[5]), "+f"(sacc[6]), "+f"(sacc[7]), "+f"(sacc[8]), "+f"(sacc[9]), "+f"(sacc[10]), "+f"(sacc[11]), "+f"(sacc[12]), "+f"(sacc[13]), "+f"(sacc[14]), "+f"(sacc[15]), "+f"(sacc[16]), "+f"(sacc[17]), "+f"(sacc[18]), "+f"(sacc[19]), "+f"(sacc[20]), "+f"(sacc[21]), "+f"(sacc[22]), "+f"(sacc[23]), "+f"(sacc[24]), "+f"(sacc[25]), "+f"(sacc[26]), "+f"(sacc[27]), "+f"(sacc[28]), "+f"(sacc[29]), "+f"(sacc[30]), "+f"(sacc[31])
                    : "r"(qa[16]), "r"(qa[17]), "r"(qa[18]), "r"(qa[19]), "l"((uint64_t)(k_desc + 512))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
                    : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3]), "+f"(sacc[4]), "+f"(sacc[5]), "+f"(sacc[6]), "+f"(sacc[7]), "+f"(sacc[8]), "+f"(sacc[9]), "+f"(sacc[10]), "+f"(sacc[11]), "+f"(sacc[12]), "+f"(sacc[13]), "+f"(sacc[14]), "+f"(sacc[15]), "+f"(sacc[16]), "+f"(sacc[17]), "+f"(sacc[18]), "+f"(sacc[19]), "+f"(sacc[20]), "+f"(sacc[21]), "+f"(sacc[22]), "+f"(sacc[23]), "+f"(sacc[24]), "+f"(sacc[25]), "+f"(sacc[26]), "+f"(sacc[27]), "+f"(sacc[28]), "+f"(sacc[29]), "+f"(sacc[30]), "+f"(sacc[31])
                    : "r"(qa[20]), "r"(qa[21]), "r"(qa[22]), "r"(qa[23]), "l"((uint64_t)(k_desc + 640))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
                    : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3]), "+f"(sacc[4]), "+f"(sacc[5]), "+f"(sacc[6]), "+f"(sacc[7]), "+f"(sacc[8]), "+f"(sacc[9]), "+f"(sacc[10]), "+f"(sacc[11]), "+f"(sacc[12]), "+f"(sacc[13]), "+f"(sacc[14]), "+f"(sacc[15]), "+f"(sacc[16]), "+f"(sacc[17]), "+f"(sacc[18]), "+f"(sacc[19]), "+f"(sacc[20]), "+f"(sacc[21]), "+f"(sacc[22]), "+f"(sacc[23]), "+f"(sacc[24]), "+f"(sacc[25]), "+f"(sacc[26]), "+f"(sacc[27]), "+f"(sacc[28]), "+f"(sacc[29]), "+f"(sacc[30]), "+f"(sacc[31])
                    : "r"(qa[24]), "r"(qa[25]), "r"(qa[26]), "r"(qa[27]), "l"((uint64_t)(k_desc + 768))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
                    : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3]), "+f"(sacc[4]), "+f"(sacc[5]), "+f"(sacc[6]), "+f"(sacc[7]), "+f"(sacc[8]), "+f"(sacc[9]), "+f"(sacc[10]), "+f"(sacc[11]), "+f"(sacc[12]), "+f"(sacc[13]), "+f"(sacc[14]), "+f"(sacc[15]), "+f"(sacc[16]), "+f"(sacc[17]), "+f"(sacc[18]), "+f"(sacc[19]), "+f"(sacc[20]), "+f"(sacc[21]), "+f"(sacc[22]), "+f"(sacc[23]), "+f"(sacc[24]), "+f"(sacc[25]), "+f"(sacc[26]), "+f"(sacc[27]), "+f"(sacc[28]), "+f"(sacc[29]), "+f"(sacc[30]), "+f"(sacc[31])
                    : "r"(qa[28]), "r"(qa[29]), "r"(qa[30]), "r"(qa[31]), "l"((uint64_t)(k_desc + 896))
                    : "memory");
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                asm volatile("" : "+f"(sacc[0]), "+f"(sacc[1]), "+f"(sacc[2]), "+f"(sacc[3]), "+f"(sacc[4]), "+f"(sacc[5]), "+f"(sacc[6]), "+f"(sacc[7]), "+f"(sacc[8]), "+f"(sacc[9]), "+f"(sacc[10]), "+f"(sacc[11]), "+f"(sacc[12]), "+f"(sacc[13]), "+f"(sacc[14]), "+f"(sacc[15]), "+f"(sacc[16]), "+f"(sacc[17]), "+f"(sacc[18]), "+f"(sacc[19]), "+f"(sacc[20]), "+f"(sacc[21]), "+f"(sacc[22]), "+f"(sacc[23]), "+f"(sacc[24]), "+f"(sacc[25]), "+f"(sacc[26]), "+f"(sacc[27]), "+f"(sacc[28]), "+f"(sacc[29]), "+f"(sacc[30]), "+f"(sacc[31]) :: "memory");
                unsigned int vb0 = sVb[2 * (int)stage] >> (unsigned int)(2 * qd);
                unsigned int vb1 = sVb[2 * (int)stage + 1] >> (unsigned int)(2 * qd);
                float tmax = -CUDART_INF_F;
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    #pragma unroll
                    for (int ee = 0; ee < 2; ee++) {
                        unsigned int vbits = ((j < 4) ? vb0 : vb1);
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
                float mnew = fmaxf(mrun, tmax);
                float muse = ((mnew == -CUDART_INF_F) ? 0.0f : mnew);
                float alpha = approx_exp2(mrun - muse);
                mrun = mnew;
                float mb = muse - 8.807355f;
                float ls = 0.0f;
                #pragma unroll
                for (int j_1 = 0; j_1 < 8; j_1++) {
                    #pragma unroll
                    for (int ee_1 = 0; ee_1 < 2; ee_1++) {
                        float pv = approx_exp2(sacc[4 * j_1 + ee_1] - mb);
                        sacc[4 * j_1 + ee_1] = pv;
                        ls += pv;
                    }
                }
                lrun = lrun * alpha + ls;
                #pragma unroll
                for (int kb = 0; kb < 2; kb++) {
                    uint16_t _cvt_satfinite_e4m3x2_f32_2;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_2) : "f"(sacc[16 * kb + 1]), "f"(sacc[16 * kb]));
                    uint16_t _cvt_satfinite_e4m3x2_f32_3;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_3) : "f"(sacc[16 * kb + 5]), "f"(sacc[16 * kb + 4]));
                    pr[4 * kb] = (unsigned int)_cvt_satfinite_e4m3x2_f32_2 | (unsigned int)_cvt_satfinite_e4m3x2_f32_3 << 16;
                    pr[4 * kb + 1] = 0;
                    uint16_t _cvt_satfinite_e4m3x2_f32_4;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_4) : "f"(sacc[16 * kb + 9]), "f"(sacc[16 * kb + 8]));
                    uint16_t _cvt_satfinite_e4m3x2_f32_5;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_5) : "f"(sacc[16 * kb + 13]), "f"(sacc[16 * kb + 12]));
                    pr[4 * kb + 2] = (unsigned int)_cvt_satfinite_e4m3x2_f32_4 | (unsigned int)_cvt_satfinite_e4m3x2_f32_5 << 16;
                    pr[4 * kb + 3] = 0;
                }
                if (alpha != 1.0f) {
                    #pragma unroll
                    for (int jj = 0; jj < 32; jj++) {
                        o[4 * jj] = o[4 * jj] * alpha;
                        o[4 * jj + 1] = o[4 * jj + 1] * alpha;
                    }
                }
                asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1;\n}\n"
                    : "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3]), "+f"(o[4]), "+f"(o[5]), "+f"(o[6]), "+f"(o[7]), "+f"(o[8]), "+f"(o[9]), "+f"(o[10]), "+f"(o[11]), "+f"(o[12]), "+f"(o[13]), "+f"(o[14]), "+f"(o[15]), "+f"(o[16]), "+f"(o[17]), "+f"(o[18]), "+f"(o[19]), "+f"(o[20]), "+f"(o[21]), "+f"(o[22]), "+f"(o[23]), "+f"(o[24]), "+f"(o[25]), "+f"(o[26]), "+f"(o[27]), "+f"(o[28]), "+f"(o[29]), "+f"(o[30]), "+f"(o[31]), "+f"(o[32]), "+f"(o[33]), "+f"(o[34]), "+f"(o[35]), "+f"(o[36]), "+f"(o[37]), "+f"(o[38]), "+f"(o[39]), "+f"(o[40]), "+f"(o[41]), "+f"(o[42]), "+f"(o[43]), "+f"(o[44]), "+f"(o[45]), "+f"(o[46]), "+f"(o[47]), "+f"(o[48]), "+f"(o[49]), "+f"(o[50]), "+f"(o[51]), "+f"(o[52]), "+f"(o[53]), "+f"(o[54]), "+f"(o[55]), "+f"(o[56]), "+f"(o[57]), "+f"(o[58]), "+f"(o[59]), "+f"(o[60]), "+f"(o[61]), "+f"(o[62]), "+f"(o[63]), "+f"(o[64]), "+f"(o[65]), "+f"(o[66]), "+f"(o[67]), "+f"(o[68]), "+f"(o[69]), "+f"(o[70]), "+f"(o[71]), "+f"(o[72]), "+f"(o[73]), "+f"(o[74]), "+f"(o[75]), "+f"(o[76]), "+f"(o[77]), "+f"(o[78]), "+f"(o[79]), "+f"(o[80]), "+f"(o[81]), "+f"(o[82]), "+f"(o[83]), "+f"(o[84]), "+f"(o[85]), "+f"(o[86]), "+f"(o[87]), "+f"(o[88]), "+f"(o[89]), "+f"(o[90]), "+f"(o[91]), "+f"(o[92]), "+f"(o[93]), "+f"(o[94]), "+f"(o[95]), "+f"(o[96]), "+f"(o[97]), "+f"(o[98]), "+f"(o[99]), "+f"(o[100]), "+f"(o[101]), "+f"(o[102]), "+f"(o[103]), "+f"(o[104]), "+f"(o[105]), "+f"(o[106]), "+f"(o[107]), "+f"(o[108]), "+f"(o[109]), "+f"(o[110]), "+f"(o[111]), "+f"(o[112]), "+f"(o[113]), "+f"(o[114]), "+f"(o[115]), "+f"(o[116]), "+f"(o[117]), "+f"(o[118]), "+f"(o[119]), "+f"(o[120]), "+f"(o[121]), "+f"(o[122]), "+f"(o[123]), "+f"(o[124]), "+f"(o[125]), "+f"(o[126]), "+f"(o[127])
                    : "r"(pr[0]), "r"(pr[1]), "r"(pr[2]), "r"(pr[3]), "l"((uint64_t)(v_desc + 0))
                    : "memory");
                asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1;\n}\n"
                    : "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3]), "+f"(o[4]), "+f"(o[5]), "+f"(o[6]), "+f"(o[7]), "+f"(o[8]), "+f"(o[9]), "+f"(o[10]), "+f"(o[11]), "+f"(o[12]), "+f"(o[13]), "+f"(o[14]), "+f"(o[15]), "+f"(o[16]), "+f"(o[17]), "+f"(o[18]), "+f"(o[19]), "+f"(o[20]), "+f"(o[21]), "+f"(o[22]), "+f"(o[23]), "+f"(o[24]), "+f"(o[25]), "+f"(o[26]), "+f"(o[27]), "+f"(o[28]), "+f"(o[29]), "+f"(o[30]), "+f"(o[31]), "+f"(o[32]), "+f"(o[33]), "+f"(o[34]), "+f"(o[35]), "+f"(o[36]), "+f"(o[37]), "+f"(o[38]), "+f"(o[39]), "+f"(o[40]), "+f"(o[41]), "+f"(o[42]), "+f"(o[43]), "+f"(o[44]), "+f"(o[45]), "+f"(o[46]), "+f"(o[47]), "+f"(o[48]), "+f"(o[49]), "+f"(o[50]), "+f"(o[51]), "+f"(o[52]), "+f"(o[53]), "+f"(o[54]), "+f"(o[55]), "+f"(o[56]), "+f"(o[57]), "+f"(o[58]), "+f"(o[59]), "+f"(o[60]), "+f"(o[61]), "+f"(o[62]), "+f"(o[63]), "+f"(o[64]), "+f"(o[65]), "+f"(o[66]), "+f"(o[67]), "+f"(o[68]), "+f"(o[69]), "+f"(o[70]), "+f"(o[71]), "+f"(o[72]), "+f"(o[73]), "+f"(o[74]), "+f"(o[75]), "+f"(o[76]), "+f"(o[77]), "+f"(o[78]), "+f"(o[79]), "+f"(o[80]), "+f"(o[81]), "+f"(o[82]), "+f"(o[83]), "+f"(o[84]), "+f"(o[85]), "+f"(o[86]), "+f"(o[87]), "+f"(o[88]), "+f"(o[89]), "+f"(o[90]), "+f"(o[91]), "+f"(o[92]), "+f"(o[93]), "+f"(o[94]), "+f"(o[95]), "+f"(o[96]), "+f"(o[97]), "+f"(o[98]), "+f"(o[99]), "+f"(o[100]), "+f"(o[101]), "+f"(o[102]), "+f"(o[103]), "+f"(o[104]), "+f"(o[105]), "+f"(o[106]), "+f"(o[107]), "+f"(o[108]), "+f"(o[109]), "+f"(o[110]), "+f"(o[111]), "+f"(o[112]), "+f"(o[113]), "+f"(o[114]), "+f"(o[115]), "+f"(o[116]), "+f"(o[117]), "+f"(o[118]), "+f"(o[119]), "+f"(o[120]), "+f"(o[121]), "+f"(o[122]), "+f"(o[123]), "+f"(o[124]), "+f"(o[125]), "+f"(o[126]), "+f"(o[127])
                    : "r"(pr[4]), "r"(pr[5]), "r"(pr[6]), "r"(pr[7]), "l"((uint64_t)(v_desc + 512))
                    : "memory");
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                asm volatile("" : "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3]), "+f"(o[4]), "+f"(o[5]), "+f"(o[6]), "+f"(o[7]), "+f"(o[8]), "+f"(o[9]), "+f"(o[10]), "+f"(o[11]), "+f"(o[12]), "+f"(o[13]), "+f"(o[14]), "+f"(o[15]), "+f"(o[16]), "+f"(o[17]), "+f"(o[18]), "+f"(o[19]), "+f"(o[20]), "+f"(o[21]), "+f"(o[22]), "+f"(o[23]), "+f"(o[24]), "+f"(o[25]), "+f"(o[26]), "+f"(o[27]), "+f"(o[28]), "+f"(o[29]), "+f"(o[30]), "+f"(o[31]) :: "memory");
                asm volatile("" : "+f"(o[32]), "+f"(o[33]), "+f"(o[34]), "+f"(o[35]), "+f"(o[36]), "+f"(o[37]), "+f"(o[38]), "+f"(o[39]), "+f"(o[40]), "+f"(o[41]), "+f"(o[42]), "+f"(o[43]), "+f"(o[44]), "+f"(o[45]), "+f"(o[46]), "+f"(o[47]), "+f"(o[48]), "+f"(o[49]), "+f"(o[50]), "+f"(o[51]), "+f"(o[52]), "+f"(o[53]), "+f"(o[54]), "+f"(o[55]), "+f"(o[56]), "+f"(o[57]), "+f"(o[58]), "+f"(o[59]), "+f"(o[60]), "+f"(o[61]), "+f"(o[62]), "+f"(o[63]) :: "memory");
                asm volatile("" : "+f"(o[64]), "+f"(o[65]), "+f"(o[66]), "+f"(o[67]), "+f"(o[68]), "+f"(o[69]), "+f"(o[70]), "+f"(o[71]), "+f"(o[72]), "+f"(o[73]), "+f"(o[74]), "+f"(o[75]), "+f"(o[76]), "+f"(o[77]), "+f"(o[78]), "+f"(o[79]), "+f"(o[80]), "+f"(o[81]), "+f"(o[82]), "+f"(o[83]), "+f"(o[84]), "+f"(o[85]), "+f"(o[86]), "+f"(o[87]), "+f"(o[88]), "+f"(o[89]), "+f"(o[90]), "+f"(o[91]), "+f"(o[92]), "+f"(o[93]), "+f"(o[94]), "+f"(o[95]) :: "memory");
                asm volatile("" : "+f"(o[96]), "+f"(o[97]), "+f"(o[98]), "+f"(o[99]), "+f"(o[100]), "+f"(o[101]), "+f"(o[102]), "+f"(o[103]), "+f"(o[104]), "+f"(o[105]), "+f"(o[106]), "+f"(o[107]), "+f"(o[108]), "+f"(o[109]), "+f"(o[110]), "+f"(o[111]), "+f"(o[112]), "+f"(o[113]), "+f"(o[114]), "+f"(o[115]), "+f"(o[116]), "+f"(o[117]), "+f"(o[118]), "+f"(o[119]), "+f"(o[120]), "+f"(o[121]), "+f"(o[122]), "+f"(o[123]), "+f"(o[124]), "+f"(o[125]), "+f"(o[126]), "+f"(o[127]) :: "memory");
                mbarrier_arrive(empty_addr + (stage) * 8);
                stage += 1;
                if (stage == 2) { stage = 0; _phase_full ^= 1; }
            }
            float _shfl_xor_sync_6 = __shfl_xor_sync(0xFFFFFFFF, lrun, 1);
            lrun += _shfl_xor_sync_6;
            float _shfl_xor_sync_7 = __shfl_xor_sync(0xFFFFFFFF, lrun, 2);
            lrun += _shfl_xor_sync_7;
            int head = 8 * wq + g;
            float ov[8];
            unsigned int ob[4];
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
            if (head < nh) {
                int recipient = head / rper;
                int mhead = jsplit * 4 + head - recipient * rper;
                unsigned int part_addr = sMerge_addr + (unsigned int)(4 * mhead * 256);
                unsigned int stat_addr = sMerge_addr + (unsigned int)(4 * (8192 + 2 * mhead));
                if (recipient != jsplit) {
                    uint32_t _cluster_mapa_8;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_cluster_mapa_8) : "r"(part_addr), "r"(recipient));
                    part_addr = _cluster_mapa_8;
                    uint32_t _cluster_mapa_9;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_cluster_mapa_9) : "r"(stat_addr), "r"(recipient));
                    stat_addr = _cluster_mapa_9;
                }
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
                    unsigned int dest = part_addr + (unsigned int)(4 * d0);
                    if (recipient == jsplit) {
                        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(dest), "f"(ov[0]), "f"(ov[1]), "f"(ov[2]), "f"(ov[3]) : "memory");
                        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(dest + 16), "f"(ov[4]), "f"(ov[5]), "f"(ov[6]), "f"(ov[7]) : "memory");
                    } else {
                        uint32_t _mbar_peer_10;
                        asm(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mbar_peer_10) : "r"(merge_full_addr), "r"(recipient));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(dest), "r"(__float_as_uint(ov[0])), "r"(__float_as_uint(ov[1])), "r"(__float_as_uint(ov[2])), "r"(__float_as_uint(ov[3])), "r"(_mbar_peer_10) : "memory");
                        uint32_t _mbar_peer_11;
                        asm(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mbar_peer_11) : "r"(merge_full_addr), "r"(recipient));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(dest + 16), "r"(__float_as_uint(ov[4])), "r"(__float_as_uint(ov[5])), "r"(__float_as_uint(ov[6])), "r"(__float_as_uint(ov[7])), "r"(_mbar_peer_11) : "memory");
                    }
                }
                if (qd == 0) {
                    if (recipient == jsplit) {
                        asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(stat_addr), "f"(mrun), "f"(lrun) : "memory");
                    } else {
                        uint32_t _mbar_peer_12;
                        asm(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mbar_peer_12) : "r"(merge_full_addr), "r"(recipient));
                        asm volatile(
                            "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                            :: "r"(stat_addr), "f"(mrun), "r"(_mbar_peer_12) : "memory");
                        uint32_t _mbar_peer_13;
                        asm(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mbar_peer_13) : "r"(merge_full_addr), "r"(recipient));
                        asm volatile(
                            "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                            :: "r"(stat_addr + 4), "f"(lrun), "r"(_mbar_peer_13) : "memory");
                    }
                }
            }
        }
    }
    // ---- Role: conv ----
    if (warp >= 4 && warp <= 11) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 128;");
        { // conv_main
            int ct = tid - 128;
            int cw = ct >> 5;
            int lane_1 = lane;
            long long pos_row = (long long)row * 2048 + (long long)lo;
            long long bt_row = (long long)b * (long long)tw;
            int pv_1[1];
            int pg[1];
            #pragma unroll
            for (int k_1 = 0; k_1 < 1; k_1++) {
                int e = ct + k_1 * 256;
                pv_1[k_1] = -1;
                if (e < n) {
                    pv_1[k_1] = pos[pos_row + (long long)e];
                }
            }
            #pragma unroll
            for (int k_2 = 0; k_2 < 1; k_2++) {
                pg[k_2] = 0;
                if (pv_1[k_2] >= 0) {
                    pg[k_2] = bt[bt_row + (long long)(pv_1[k_2] >> 6)];
                }
            }
            #pragma unroll
            for (int k_3 = 0; k_3 < 1; k_3++) {
                int e_1 = ct + k_3 * 256;
                if (e_1 < ntiles * 64) {
                    sList[e_1] = ((pv_1[k_3] >= 0) ? pg[k_3] * 64 + (pv_1[k_3] & 63) : -1);
                    sOff[e_1] = ((pv_1[k_3] >= 0) ? (unsigned int)pg[k_3] * 1152 + (unsigned int)(pv_1[k_3] & 63) * 8 : 1);
                }
                unsigned int token = ((pv_1[k_3] >= 0) ? (unsigned int)(pv_1[k_3] & 3) : 0);
                unsigned int bits = token << (unsigned int)(2 * (lane_1 & 15));
                unsigned int low;
                asm volatile("redux.sync.or.b32 %0, %1, 0xffffffff;" : "=r"(low) : "r"(((lane_1 < 16) ? bits : 0)));
                unsigned int high;
                asm volatile("redux.sync.or.b32 %0, %1, 0xffffffff;" : "=r"(high) : "r"(((lane_1 >= 16) ? bits : 0)));
                if (lane_1 == 0 && e_1 < ntiles * 64) {
                    sTok[e_1 >> 4] = low;
                    sTok[(e_1 >> 4) + 1] = high;
                }
            }
            asm volatile("barrier.sync 1, 256;" ::: "memory");
            unsigned int tab_lane = sTab_addr + (unsigned int)((lane_1 & 0) * 8);
            int dchunk = ct & 7;
            int dkey = ct >> 3;
            uint8_t* kv_lane = kv + (dchunk * 16);
            unsigned int dst_lane = (unsigned int)(dkey * 144 + dchunk * 16);
            int schunk = ct & 3;
            int skey = ct >> 2;
            if (0 < ntiles) {
                unsigned int rs = sRaw_addr + (unsigned int)(0 % 4 * 24576);
                {
                    unsigned int off_0 = sOff[0 * 64 + dkey];
                    unsigned int sz_0 = 16 - ((off_0 & 1) << 4);
                    uint8_t* src_0 = kv_lane + ((long long)off_0 * 16);
                    unsigned int dst_0 = rs + dst_lane + 0;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(dst_0), "l"(src_0), "r"(sz_0));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(dst_0 + 10240), "l"(src_0 + 9216), "r"(sz_0));
                    unsigned int off_1 = sOff[0 * 64 + dkey + 32];
                    unsigned int sz_1 = 16 - ((off_1 & 1) << 4);
                    uint8_t* src_1 = kv_lane + ((long long)off_1 * 16);
                    unsigned int dst_1 = rs + dst_lane + 4608;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(dst_1), "l"(src_1), "r"(sz_1));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(dst_1 + 10240), "l"(src_1 + 9216), "r"(sz_1));
                }
                {
                    int sl2 = sList[0 * 64 + skey];
                    unsigned int sz2 = ((sl2 >= 0) ? 16 : 0);
                    unsigned int slot2 = ((sl2 >= 0) ? (unsigned int)sl2 : 0);
                    unsigned int tok = slot2 & 63;
                    unsigned int pg16 = (slot2 >> 6) * 1152;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(rs + (unsigned int)(19456 + skey * 80 + schunk * 16)), "l"(kv + ((long long)(pg16 + (tok >> 2) * 4 + (unsigned int)(1088 + schunk)) * 16)), "r"(sz2));
                    if (schunk == 0) {
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                            :: "r"(rs + (unsigned int)(9216 + skey * 16)), "l"(kv + ((long long)(pg16 + tok + 512) * 16)), "r"(sz2));
                    }
                }
                asm volatile(
                    "{\n\t"
                    "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                    "}"
                    :: "r"(raw_full_addr) : "memory");
            }
            if (1 < ntiles) {
                unsigned int rs_1 = sRaw_addr + (unsigned int)(1 % 4 * 24576);
                {
                    unsigned int off_2 = sOff[1 * 64 + dkey];
                    unsigned int sz_2 = 16 - ((off_2 & 1) << 4);
                    uint8_t* src_2 = kv_lane + ((long long)off_2 * 16);
                    unsigned int dst_2 = rs_1 + dst_lane + 0;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(dst_2), "l"(src_2), "r"(sz_2));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(dst_2 + 10240), "l"(src_2 + 9216), "r"(sz_2));
                    unsigned int off_3 = sOff[1 * 64 + dkey + 32];
                    unsigned int sz_3 = 16 - ((off_3 & 1) << 4);
                    uint8_t* src_3 = kv_lane + ((long long)off_3 * 16);
                    unsigned int dst_3 = rs_1 + dst_lane + 4608;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(dst_3), "l"(src_3), "r"(sz_3));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(dst_3 + 10240), "l"(src_3 + 9216), "r"(sz_3));
                }
                {
                    int sl2_1 = sList[1 * 64 + skey];
                    unsigned int sz2_1 = ((sl2_1 >= 0) ? 16 : 0);
                    unsigned int slot2_1 = ((sl2_1 >= 0) ? (unsigned int)sl2_1 : 0);
                    unsigned int tok_1 = slot2_1 & 63;
                    unsigned int pg16_1 = (slot2_1 >> 6) * 1152;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(rs_1 + (unsigned int)(19456 + skey * 80 + schunk * 16)), "l"(kv + ((long long)(pg16_1 + (tok_1 >> 2) * 4 + (unsigned int)(1088 + schunk)) * 16)), "r"(sz2_1));
                    if (schunk == 0) {
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                            :: "r"(rs_1 + (unsigned int)(9216 + skey * 16)), "l"(kv + ((long long)(pg16_1 + tok_1 + 512) * 16)), "r"(sz2_1));
                    }
                }
                asm volatile(
                    "{\n\t"
                    "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                    "}"
                    :: "r"(raw_full_addr + 8) : "memory");
            }
            if (2 < ntiles) {
                unsigned int rs_2 = sRaw_addr + (unsigned int)(2 % 4 * 24576);
                {
                    unsigned int off_4 = sOff[2 * 64 + dkey];
                    unsigned int sz_4 = 16 - ((off_4 & 1) << 4);
                    uint8_t* src_4 = kv_lane + ((long long)off_4 * 16);
                    unsigned int dst_4 = rs_2 + dst_lane + 0;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(dst_4), "l"(src_4), "r"(sz_4));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(dst_4 + 10240), "l"(src_4 + 9216), "r"(sz_4));
                    unsigned int off_5 = sOff[2 * 64 + dkey + 32];
                    unsigned int sz_5 = 16 - ((off_5 & 1) << 4);
                    uint8_t* src_5 = kv_lane + ((long long)off_5 * 16);
                    unsigned int dst_5 = rs_2 + dst_lane + 4608;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(dst_5), "l"(src_5), "r"(sz_5));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(dst_5 + 10240), "l"(src_5 + 9216), "r"(sz_5));
                }
                {
                    int sl2_2 = sList[2 * 64 + skey];
                    unsigned int sz2_2 = ((sl2_2 >= 0) ? 16 : 0);
                    unsigned int slot2_2 = ((sl2_2 >= 0) ? (unsigned int)sl2_2 : 0);
                    unsigned int tok_2 = slot2_2 & 63;
                    unsigned int pg16_2 = (slot2_2 >> 6) * 1152;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(rs_2 + (unsigned int)(19456 + skey * 80 + schunk * 16)), "l"(kv + ((long long)(pg16_2 + (tok_2 >> 2) * 4 + (unsigned int)(1088 + schunk)) * 16)), "r"(sz2_2));
                    if (schunk == 0) {
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                            :: "r"(rs_2 + (unsigned int)(9216 + skey * 16)), "l"(kv + ((long long)(pg16_2 + tok_2 + 512) * 16)), "r"(sz2_2));
                    }
                }
                asm volatile(
                    "{\n\t"
                    "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                    "}"
                    :: "r"(raw_full_addr + 16) : "memory");
            }
            if (3 < ntiles) {
                unsigned int rs_3 = sRaw_addr + (unsigned int)(3 % 4 * 24576);
                {
                    unsigned int off_6 = sOff[3 * 64 + dkey];
                    unsigned int sz_6 = 16 - ((off_6 & 1) << 4);
                    uint8_t* src_6 = kv_lane + ((long long)off_6 * 16);
                    unsigned int dst_6 = rs_3 + dst_lane + 0;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(dst_6), "l"(src_6), "r"(sz_6));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(dst_6 + 10240), "l"(src_6 + 9216), "r"(sz_6));
                    unsigned int off_7 = sOff[3 * 64 + dkey + 32];
                    unsigned int sz_7 = 16 - ((off_7 & 1) << 4);
                    uint8_t* src_7 = kv_lane + ((long long)off_7 * 16);
                    unsigned int dst_7 = rs_3 + dst_lane + 4608;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(dst_7), "l"(src_7), "r"(sz_7));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(dst_7 + 10240), "l"(src_7 + 9216), "r"(sz_7));
                }
                {
                    int sl2_3 = sList[3 * 64 + skey];
                    unsigned int sz2_3 = ((sl2_3 >= 0) ? 16 : 0);
                    unsigned int slot2_3 = ((sl2_3 >= 0) ? (unsigned int)sl2_3 : 0);
                    unsigned int tok_3 = slot2_3 & 63;
                    unsigned int pg16_3 = (slot2_3 >> 6) * 1152;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                        :: "r"(rs_3 + (unsigned int)(19456 + skey * 80 + schunk * 16)), "l"(kv + ((long long)(pg16_3 + (tok_3 >> 2) * 4 + (unsigned int)(1088 + schunk)) * 16)), "r"(sz2_3));
                    if (schunk == 0) {
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                            :: "r"(rs_3 + (unsigned int)(9216 + skey * 16)), "l"(kv + ((long long)(pg16_3 + tok_3 + 512) * 16)), "r"(sz2_3));
                    }
                }
                asm volatile(
                    "{\n\t"
                    "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                    "}"
                    :: "r"(raw_full_addr + 24) : "memory");
            }
            unsigned int sb = (unsigned int)ct;
            unsigned int ex = sb >> 3 & 15;
            unsigned int mt = sb & 7;
            float mag = (float)mt * 0.001953125f;
            if (ex != 0) {
                mag = __uint_as_float(ex + 120 << 23 | mt << 20);
            }
            if ((sb & 127) == 127) {
                mag = __uint_as_float(2143289344);
            }
            float sf = (((sb & 128) != 0) ? -mag : mag);
            float sixth = __uint_as_float(1042983595);
            float ta;
            asm("mul.rn.f32 %0, %1, %2;" : "=f"(ta) : "f"(sf), "f"(sixth));
            float tb;
            asm("mul.rn.f32 %0, %1, %2;" : "=f"(tb) : "f"(mul_f32_rn_noftz(sf, 1.5f)), "f"(sixth));
            if (ct < 256) {
                uint16_t _cvt_satfinite_e4m3x2_f32_0;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_0) : "f"(ta * 0.5f), "f"(0.0f));
                uint16_t _cvt_satfinite_e4m3x2_f32_1;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_1) : "f"(tb), "f"(ta));
                unsigned int tab_lo = (unsigned int)_cvt_satfinite_e4m3x2_f32_0 | (unsigned int)_cvt_satfinite_e4m3x2_f32_1 << 16;
                uint16_t _cvt_satfinite_e4m3x2_f32_2_1;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_2_1) : "f"(tb * 2.0f), "f"(ta * 2.0f));
                uint16_t _cvt_satfinite_e4m3x2_f32_3_1;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_3_1) : "f"(tb * 4.0f), "f"(ta * 4.0f));
                unsigned int tab_hi = (unsigned int)_cvt_satfinite_e4m3x2_f32_2_1 | (unsigned int)_cvt_satfinite_e4m3x2_f32_3_1 << 16;
                #pragma unroll
                for (int rc = 0; rc < 1; rc++) {
                    int cpy = rc + lane_1 & 0;
                    asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(sTab_addr + (unsigned int)((ct + cpy) * 8)), "r"(tab_lo), "r"(tab_hi) : "memory");
                }
            }
            asm volatile("barrier.sync 1, 256;" ::: "memory");
            unsigned int stage_1 = 0;
            unsigned int _phase_empty = 1;
            #pragma unroll 1
            for (int i_1 = 0; i_1 < ntiles; i_1++) {
                int _stage_raw_full = (int)((unsigned int)i_1 % 4);
                int _parity_raw_full = (int)((unsigned int)i_1 / 4 % 2);
                mbarrier_wait(raw_full_addr + (_stage_raw_full) * 8, _parity_raw_full);
                mbarrier_wait(empty_addr + (stage_1) * 8, _phase_empty);
                unsigned int rs_4 = sRaw_addr + (unsigned int)(i_1 % 4 * 24576);
                unsigned int cv_1 = sCV_addr + stage_1 * 32768;
                int hk = cw & 1;
                int c2 = cw >> 1;
                int key = 32 * hk + lane_1;
                unsigned int rw[8];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&rw[0])), "=r"(*reinterpret_cast<uint32_t*>(&rw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rw[(0) + 3]))
                    : "r"(rs_4 + (unsigned int)(key * 144 + c2 * 32)));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&rw[4])), "=r"(*reinterpret_cast<uint32_t*>(&rw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rw[(4) + 3]))
                    : "r"(rs_4 + (unsigned int)(key * 144 + c2 * 32 + 16)));
                unsigned int scw[1];
                asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&scw[0])) : "r"(rs_4 + (unsigned int)(9216 + key * 16 + 4 * c2)));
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
                uint32_t _prmt_4;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_4) : "r"(tlo_0), "r"(thi_0), "r"(sel));
                uint32_t _prmt_5;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_5) : "r"(rw[0]), "r"(ws4));
                o0_0 = _prmt_4 ^ _prmt_5 & 2155905152u;
                uint32_t _prmt_6;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_6) : "r"(tlo_0), "r"(thi_0), "r"(sel >> 16));
                uint32_t _prmt_7;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_7) : "r"(rw[0]), "r"(ws4));
                o1_0 = _prmt_6 ^ _prmt_7 & 2155905152u;
                ko[0] = o0_0;
                ko[1] = o1_0;
                unsigned int o0_1 = 0;
                unsigned int o1_1 = 0;
                unsigned int sel_0 = rw[1] & 2004318071;
                unsigned int ws4_0 = rw[1] << 4;
                uint32_t _prmt_8;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_8) : "r"(tlo_0), "r"(thi_0), "r"(sel_0));
                uint32_t _prmt_9;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_9) : "r"(rw[1]), "r"(ws4_0));
                o0_1 = _prmt_8 ^ _prmt_9 & 2155905152u;
                uint32_t _prmt_10;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_10) : "r"(tlo_0), "r"(thi_0), "r"(sel_0 >> 16));
                uint32_t _prmt_11;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_11) : "r"(rw[1]), "r"(ws4_0));
                o1_1 = _prmt_10 ^ _prmt_11 & 2155905152u;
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
                uint32_t _prmt_12;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_12) : "r"(tlo_1), "r"(thi_1), "r"(sel_1));
                uint32_t _prmt_13;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_13) : "r"(rw[2]), "r"(ws4_1));
                o0_2 = _prmt_12 ^ _prmt_13 & 2155905152u;
                uint32_t _prmt_14;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_14) : "r"(tlo_1), "r"(thi_1), "r"(sel_1 >> 16));
                uint32_t _prmt_15;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_15) : "r"(rw[2]), "r"(ws4_1));
                o1_2 = _prmt_14 ^ _prmt_15 & 2155905152u;
                ko[4] = o0_2;
                ko[5] = o1_2;
                unsigned int o0_3 = 0;
                unsigned int o1_3 = 0;
                unsigned int sel_2 = rw[3] & 2004318071;
                unsigned int ws4_2 = rw[3] << 4;
                uint32_t _prmt_16;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_16) : "r"(tlo_1), "r"(thi_1), "r"(sel_2));
                uint32_t _prmt_17;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_17) : "r"(rw[3]), "r"(ws4_2));
                o0_3 = _prmt_16 ^ _prmt_17 & 2155905152u;
                uint32_t _prmt_18;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_18) : "r"(tlo_1), "r"(thi_1), "r"(sel_2 >> 16));
                uint32_t _prmt_19;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_19) : "r"(rw[3]), "r"(ws4_2));
                o1_3 = _prmt_18 ^ _prmt_19 & 2155905152u;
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
                uint32_t _prmt_20;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_20) : "r"(tlo_2), "r"(thi_2), "r"(sel_3));
                uint32_t _prmt_21;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_21) : "r"(rw[4]), "r"(ws4_3));
                o0_4 = _prmt_20 ^ _prmt_21 & 2155905152u;
                uint32_t _prmt_22;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_22) : "r"(tlo_2), "r"(thi_2), "r"(sel_3 >> 16));
                uint32_t _prmt_23;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_23) : "r"(rw[4]), "r"(ws4_3));
                o1_4 = _prmt_22 ^ _prmt_23 & 2155905152u;
                ko[8] = o0_4;
                ko[9] = o1_4;
                unsigned int o0_5 = 0;
                unsigned int o1_5 = 0;
                unsigned int sel_4 = rw[5] & 2004318071;
                unsigned int ws4_4 = rw[5] << 4;
                uint32_t _prmt_24;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_24) : "r"(tlo_2), "r"(thi_2), "r"(sel_4));
                uint32_t _prmt_25;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_25) : "r"(rw[5]), "r"(ws4_4));
                o0_5 = _prmt_24 ^ _prmt_25 & 2155905152u;
                uint32_t _prmt_26;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_26) : "r"(tlo_2), "r"(thi_2), "r"(sel_4 >> 16));
                uint32_t _prmt_27;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_27) : "r"(rw[5]), "r"(ws4_4));
                o1_5 = _prmt_26 ^ _prmt_27 & 2155905152u;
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
                uint32_t _prmt_28;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_28) : "r"(tlo_3), "r"(thi_3), "r"(sel_5));
                uint32_t _prmt_29;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_29) : "r"(rw[6]), "r"(ws4_5));
                o0_6 = _prmt_28 ^ _prmt_29 & 2155905152u;
                uint32_t _prmt_30;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_30) : "r"(tlo_3), "r"(thi_3), "r"(sel_5 >> 16));
                uint32_t _prmt_31;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_31) : "r"(rw[6]), "r"(ws4_5));
                o1_6 = _prmt_30 ^ _prmt_31 & 2155905152u;
                ko[12] = o0_6;
                ko[13] = o1_6;
                unsigned int o0_7 = 0;
                unsigned int o1_7 = 0;
                unsigned int sel_6 = rw[7] & 2004318071;
                unsigned int ws4_6 = rw[7] << 4;
                uint32_t _prmt_32;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_32) : "r"(tlo_3), "r"(thi_3), "r"(sel_6));
                uint32_t _prmt_33;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_33) : "r"(rw[7]), "r"(ws4_6));
                o0_7 = _prmt_32 ^ _prmt_33 & 2155905152u;
                uint32_t _prmt_34;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_34) : "r"(tlo_3), "r"(thi_3), "r"(sel_6 >> 16));
                uint32_t _prmt_35;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_35) : "r"(rw[7]), "r"(ws4_6));
                o1_7 = _prmt_34 ^ _prmt_35 & 2155905152u;
                ko[14] = o0_7;
                ko[15] = o1_7;
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(cv_1 + (unsigned int)(4 * c2 * 1024 + key * 16)), "r"(ko[0]), "r"(ko[1]), "r"(ko[2]), "r"(ko[3]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(cv_1 + (unsigned int)((4 * c2 + 1) * 1024 + key * 16)), "r"(ko[4]), "r"(ko[5]), "r"(ko[6]), "r"(ko[7]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(cv_1 + (unsigned int)((4 * c2 + 2) * 1024 + key * 16)), "r"(ko[8]), "r"(ko[9]), "r"(ko[10]), "r"(ko[11]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(cv_1 + (unsigned int)((4 * c2 + 3) * 1024 + key * 16)), "r"(ko[12]), "r"(ko[13]), "r"(ko[14]), "r"(ko[15]) : "memory");
                int I2 = cw & 1;
                int C = cw >> 1;
                int r = lane_1 >> 2;
                int qq = lane_1 & 3;
                unsigned int xv[16];
                unsigned int vd_base = rs_4 + (unsigned int)(10240 + 64 * I2 + 8 * r + (16 * C + 2 * qq) * 144);
                unsigned int vs_base = rs_4 + (unsigned int)(19456 + (2 * I2 + (r >> 2)) * 16 + (r & 3) * 4 + (16 * C + 2 * qq) * 80);
                unsigned int tq = sTok[i_1 % 4 * 4 + C] >> (unsigned int)(4 * qq);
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
                uint32_t _prmt_36;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_36) : "r"(vlo_0), "r"(vhi_0), "r"(sel_7));
                uint32_t _prmt_37;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_37) : "r"(vw_0[0]), "r"(ws4_7));
                p0_0 = _prmt_36 ^ _prmt_37 & 2155905152u;
                uint32_t _prmt_38;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_38) : "r"(vlo_0), "r"(vhi_0), "r"(sel_7 >> 16));
                uint32_t _prmt_39;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_39) : "r"(vw_0[0]), "r"(ws4_7));
                p1_0 = _prmt_38 ^ _prmt_39 & 2155905152u;
                xv[0] = p0_0;
                xv[1] = p1_0;
                unsigned int p0_1 = 0;
                unsigned int p1_1 = 0;
                unsigned int sel_8 = vw_0[1] & 2004318071;
                unsigned int ws4_8 = vw_0[1] << 4;
                uint32_t _prmt_40;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_40) : "r"(vlo_0), "r"(vhi_0), "r"(sel_8));
                uint32_t _prmt_41;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_41) : "r"(vw_0[1]), "r"(ws4_8));
                p0_1 = _prmt_40 ^ _prmt_41 & 2155905152u;
                uint32_t _prmt_42;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_42) : "r"(vlo_0), "r"(vhi_0), "r"(sel_8 >> 16));
                uint32_t _prmt_43;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_43) : "r"(vw_0[1]), "r"(ws4_8));
                p1_1 = _prmt_42 ^ _prmt_43 & 2155905152u;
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
                uint32_t _prmt_44;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_44) : "r"(vlo_1), "r"(vhi_1), "r"(sel_9));
                uint32_t _prmt_45;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_45) : "r"(vw_1[0]), "r"(ws4_9));
                p0_2 = _prmt_44 ^ _prmt_45 & 2155905152u;
                uint32_t _prmt_46;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_46) : "r"(vlo_1), "r"(vhi_1), "r"(sel_9 >> 16));
                uint32_t _prmt_47;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_47) : "r"(vw_1[0]), "r"(ws4_9));
                p1_2 = _prmt_46 ^ _prmt_47 & 2155905152u;
                xv[4] = p0_2;
                xv[5] = p1_2;
                unsigned int p0_3 = 0;
                unsigned int p1_3 = 0;
                unsigned int sel_10 = vw_1[1] & 2004318071;
                unsigned int ws4_10 = vw_1[1] << 4;
                uint32_t _prmt_48;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_48) : "r"(vlo_1), "r"(vhi_1), "r"(sel_10));
                uint32_t _prmt_49;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_49) : "r"(vw_1[1]), "r"(ws4_10));
                p0_3 = _prmt_48 ^ _prmt_49 & 2155905152u;
                uint32_t _prmt_50;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_50) : "r"(vlo_1), "r"(vhi_1), "r"(sel_10 >> 16));
                uint32_t _prmt_51;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_51) : "r"(vw_1[1]), "r"(ws4_10));
                p1_3 = _prmt_50 ^ _prmt_51 & 2155905152u;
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
                uint32_t _prmt_52;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_52) : "r"(vlo_2), "r"(vhi_2), "r"(sel_11));
                uint32_t _prmt_53;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_53) : "r"(vw_2[0]), "r"(ws4_11));
                p0_4 = _prmt_52 ^ _prmt_53 & 2155905152u;
                uint32_t _prmt_54;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_54) : "r"(vlo_2), "r"(vhi_2), "r"(sel_11 >> 16));
                uint32_t _prmt_55;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_55) : "r"(vw_2[0]), "r"(ws4_11));
                p1_4 = _prmt_54 ^ _prmt_55 & 2155905152u;
                xv[8] = p0_4;
                xv[9] = p1_4;
                unsigned int p0_5 = 0;
                unsigned int p1_5 = 0;
                unsigned int sel_12 = vw_2[1] & 2004318071;
                unsigned int ws4_12 = vw_2[1] << 4;
                uint32_t _prmt_56;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_56) : "r"(vlo_2), "r"(vhi_2), "r"(sel_12));
                uint32_t _prmt_57;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_57) : "r"(vw_2[1]), "r"(ws4_12));
                p0_5 = _prmt_56 ^ _prmt_57 & 2155905152u;
                uint32_t _prmt_58;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_58) : "r"(vlo_2), "r"(vhi_2), "r"(sel_12 >> 16));
                uint32_t _prmt_59;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_59) : "r"(vw_2[1]), "r"(ws4_12));
                p1_5 = _prmt_58 ^ _prmt_59 & 2155905152u;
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
                uint32_t _prmt_60;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_60) : "r"(vlo_3), "r"(vhi_3), "r"(sel_13));
                uint32_t _prmt_61;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_61) : "r"(vw_3[0]), "r"(ws4_13));
                p0_6 = _prmt_60 ^ _prmt_61 & 2155905152u;
                uint32_t _prmt_62;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_62) : "r"(vlo_3), "r"(vhi_3), "r"(sel_13 >> 16));
                uint32_t _prmt_63;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_63) : "r"(vw_3[0]), "r"(ws4_13));
                p1_6 = _prmt_62 ^ _prmt_63 & 2155905152u;
                xv[12] = p0_6;
                xv[13] = p1_6;
                unsigned int p0_7 = 0;
                unsigned int p1_7 = 0;
                unsigned int sel_14 = vw_3[1] & 2004318071;
                unsigned int ws4_14 = vw_3[1] << 4;
                uint32_t _prmt_64;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_64) : "r"(vlo_3), "r"(vhi_3), "r"(sel_14));
                uint32_t _prmt_65;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_65) : "r"(vw_3[1]), "r"(ws4_14));
                p0_7 = _prmt_64 ^ _prmt_65 & 2155905152u;
                uint32_t _prmt_66;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_66) : "r"(vlo_3), "r"(vhi_3), "r"(sel_14 >> 16));
                uint32_t _prmt_67;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_67) : "r"(vw_3[1]), "r"(ws4_14));
                p1_7 = _prmt_66 ^ _prmt_67 & 2155905152u;
                xv[14] = p0_7;
                xv[15] = p1_7;
                unsigned int vt_addr = cv_1 + (unsigned int)(16384 + C * 4096 + (128 * I2 + 8 * (lane_1 >> 3) + (lane_1 & 7)) * 16);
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
                    uint32_t _prmt_68;
                    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_68) : "r"(x0), "r"(y0));
                    uint32_t _prmt_69;
                    asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_69) : "r"(x0), "r"(y0));
                    uint32_t _prmt_70;
                    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_70) : "r"(x1), "r"(y1));
                    uint32_t _prmt_71;
                    asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_71) : "r"(x1), "r"(y1));
                    uint32_t _stmatrix_addr_72 = static_cast<uint32_t>(vt_addr + (unsigned int)(dq * 512));
                    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                        :: "r"(_stmatrix_addr_72), "r"(*reinterpret_cast<const uint32_t*>(&_prmt_68)), "r"(*reinterpret_cast<const uint32_t*>(&_prmt_69)), "r"(*reinterpret_cast<const uint32_t*>(&_prmt_70)), "r"(*reinterpret_cast<const uint32_t*>(&_prmt_71))
                        : "memory");
                }
                if (cw == 7) {
                    int e0 = i_1 * 64 + lane_1;
                    bool m0 = 0;
                    bool m1 = 0;
                    if (e0 < n) {
                        m0 = sList[e0] >= 0;
                    }
                    if (e0 + 32 < n) {
                        m1 = sList[e0 + 32] >= 0;
                    }
                    unsigned int blo = __ballot_sync(0xFFFFFFFF, m0);
                    unsigned int bhi = __ballot_sync(0xFFFFFFFF, m1);
                    if (lane_1 == 0) {
                        sVb[2 * (int)stage_1] = blo;
                        sVb[2 * (int)stage_1 + 1] = bhi;
                    }
                }
                mbarrier_arrive(raw_empty_addr + ((int)((unsigned int)i_1 % 4)) * 8);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbarrier_arrive(full_addr + (stage_1) * 8);
                stage_1 += 1;
                if (stage_1 == 2) { stage_1 = 0; _phase_empty ^= 1; }
            }
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        }
    }

    // Kernel teardown ops
    __syncthreads();
    mbarrier_wait_cluster_hint(merge_full_addr, 0, 10000000);
    int mlane = lane;
    unsigned int ob2[4];
    for (int t = warp; t < r_hi - r_lo; t += 12) {
        int mh = r_lo + t;
        float peer_stats[2];
        float mr = -CUDART_INF_F;
        float lr = 0.0f;
        if (mlane < 8) {
            unsigned int stats_addr = sMerge_addr + (unsigned int)(4 * (8192 + 2 * (mlane * 4 + t)));
            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                : "=r"(*reinterpret_cast<uint32_t*>(&peer_stats[0])), "=r"(*reinterpret_cast<uint32_t*>(&peer_stats[(0) + 1]))
                : "r"(stats_addr));
            mr = peer_stats[0];
            lr = peer_stats[1];
        }
        float mx = mr;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            mx = max_noftz(mx, __shfl_xor_sync(0xFFFFFFFF, mx, offset));
        float _exp2_0 = approx_exp2(mr - mx);
        float wgt = ((mr == -CUDART_INF_F) ? 0.0f : _exp2_0);
        float lsum = wgt * lr;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            lsum += __shfl_xor_sync(0xFFFFFFFF, lsum, offset);
        float acc[8] = {0};
        float xr[8];
        unsigned int peer_addr_0 = sMerge_addr + (unsigned int)(4 * (t * 256 + mlane * 8));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&xr[0])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(0) + 3]))
            : "r"(peer_addr_0));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&xr[4])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(4) + 3]))
            : "r"(peer_addr_0 + 16));
        float wsp_0 = __shfl_sync(0xFFFFFFFF, wgt, 0);
        #pragma unroll
        for (int d_0 = 0; d_0 < 8; d_0++) {
            acc[d_0] = __fmaf_rn(wsp_0, xr[d_0], acc[d_0]);
        }
        unsigned int peer_addr_1 = sMerge_addr + (unsigned int)(4 * ((4 + t) * 256 + mlane * 8));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&xr[0])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(0) + 3]))
            : "r"(peer_addr_1));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&xr[4])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(4) + 3]))
            : "r"(peer_addr_1 + 16));
        float wsp_1 = __shfl_sync(0xFFFFFFFF, wgt, 1);
        #pragma unroll
        for (int d_1 = 0; d_1 < 8; d_1++) {
            acc[d_1] = __fmaf_rn(wsp_1, xr[d_1], acc[d_1]);
        }
        unsigned int peer_addr_2 = sMerge_addr + (unsigned int)(4 * ((8 + t) * 256 + mlane * 8));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&xr[0])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(0) + 3]))
            : "r"(peer_addr_2));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&xr[4])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(4) + 3]))
            : "r"(peer_addr_2 + 16));
        float wsp_2 = __shfl_sync(0xFFFFFFFF, wgt, 2);
        #pragma unroll
        for (int d_2 = 0; d_2 < 8; d_2++) {
            acc[d_2] = __fmaf_rn(wsp_2, xr[d_2], acc[d_2]);
        }
        unsigned int peer_addr_3 = sMerge_addr + (unsigned int)(4 * ((12 + t) * 256 + mlane * 8));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&xr[0])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(0) + 3]))
            : "r"(peer_addr_3));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&xr[4])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(4) + 3]))
            : "r"(peer_addr_3 + 16));
        float wsp_3 = __shfl_sync(0xFFFFFFFF, wgt, 3);
        #pragma unroll
        for (int d_3 = 0; d_3 < 8; d_3++) {
            acc[d_3] = __fmaf_rn(wsp_3, xr[d_3], acc[d_3]);
        }
        unsigned int peer_addr_4 = sMerge_addr + (unsigned int)(4 * ((16 + t) * 256 + mlane * 8));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&xr[0])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(0) + 3]))
            : "r"(peer_addr_4));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&xr[4])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(4) + 3]))
            : "r"(peer_addr_4 + 16));
        float wsp_4 = __shfl_sync(0xFFFFFFFF, wgt, 4);
        #pragma unroll
        for (int d_4 = 0; d_4 < 8; d_4++) {
            acc[d_4] = __fmaf_rn(wsp_4, xr[d_4], acc[d_4]);
        }
        unsigned int peer_addr_5 = sMerge_addr + (unsigned int)(4 * ((20 + t) * 256 + mlane * 8));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&xr[0])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(0) + 3]))
            : "r"(peer_addr_5));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&xr[4])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(4) + 3]))
            : "r"(peer_addr_5 + 16));
        float wsp_5 = __shfl_sync(0xFFFFFFFF, wgt, 5);
        #pragma unroll
        for (int d_5 = 0; d_5 < 8; d_5++) {
            acc[d_5] = __fmaf_rn(wsp_5, xr[d_5], acc[d_5]);
        }
        unsigned int peer_addr_6 = sMerge_addr + (unsigned int)(4 * ((24 + t) * 256 + mlane * 8));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&xr[0])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(0) + 3]))
            : "r"(peer_addr_6));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&xr[4])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(4) + 3]))
            : "r"(peer_addr_6 + 16));
        float wsp_6 = __shfl_sync(0xFFFFFFFF, wgt, 6);
        #pragma unroll
        for (int d_6 = 0; d_6 < 8; d_6++) {
            acc[d_6] = __fmaf_rn(wsp_6, xr[d_6], acc[d_6]);
        }
        unsigned int peer_addr_7 = sMerge_addr + (unsigned int)(4 * ((28 + t) * 256 + mlane * 8));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&xr[0])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(0) + 3]))
            : "r"(peer_addr_7));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&xr[4])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&xr[(4) + 3]))
            : "r"(peer_addr_7 + 16));
        float wsp_7 = __shfl_sync(0xFFFFFFFF, wgt, 7);
        #pragma unroll
        for (int d_7 = 0; d_7 < 8; d_7++) {
            acc[d_7] = __fmaf_rn(wsp_7, xr[d_7], acc[d_7]);
        }
        float inv = ((lsum > 0.0f) ? sc2 / lsum : 0.0f);
        #pragma unroll
        for (int d = 0; d < 8; d++) {
            acc[d] = acc[d] * inv;
        }
        #pragma unroll
        for (int _lp = 0; _lp < 4; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc[_lp*2 + 0], acc[_lp*2+1 + 0]));
            ob2[_lp] = *(uint32_t*)&_bf2;
        }
        reinterpret_cast<int4*>(out + (((row * nh + mh) * 256 + mlane * 8) / 2))[0] = reinterpret_cast<int4*>(ob2)[0];
    }
}

} // extern "C"

