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
#define SMEM_STAB_STAGE_BYTES 8192
#define SMEM_STAB_STRIDE 8192
#define SMEM_SQ_OFF 173056
#define SMEM_SQ_STAGE_BYTES 16384
#define SMEM_SQ_STRIDE 16384
#define SMEM_SLIST_OFF 189440
#define SMEM_SLIST_STAGE_BYTES 16384
#define SMEM_SLIST_STRIDE 16384
#define SMEM_SOFF_OFF 205824
#define SMEM_SOFF_STAGE_BYTES 16384
#define SMEM_SOFF_STRIDE 16384
#define SMEM_SMASK_OFF 222208
#define SMEM_SMASK_STAGE_BYTES 4096
#define SMEM_SMASK_STRIDE 4096
#define SMEM_SVAL_OFF 226304
#define SMEM_SVAL_STAGE_BYTES 1024
#define SMEM_SVAL_STRIDE 1024
#define SMEM_SCNT_OFF 228352
#define SMEM_SCNT_STAGE_BYTES 96
#define SMEM_SCNT_STRIDE 96
#define SMEM_SBM_OFF 66560
#define SMEM_SBM_STAGE_BYTES 32768
#define SMEM_SBM_STRIDE 32768
#define SMEM_STOK_OFF 227328
#define SMEM_STOK_STAGE_BYTES 1024
#define SMEM_STOK_STRIDE 1024
#define SMEM_SBT_OFF 140288
#define SMEM_SBT_STAGE_BYTES 16384
#define SMEM_SBT_STRIDE 16384
#define SMEM_SRED_OFF 1024
#define SMEM_SRED_STAGE_BYTES 65536
#define SMEM_SRED_STRIDE 65536
#define SMEM_TOTAL 228480
static_assert(SMEM_SCNT_OFF + SMEM_SCNT_STAGE_BYTES <= SMEM_TOTAL);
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

constexpr int kPairSms = 132;
constexpr int kCompactOddRows = 7;
constexpr int kCompactOddMinBatch = 64;
// A request CTA needs most of a wave. Splitting seven rows into 4+3
// has a longer critical path and needs a fuller wave than 8-head shards.
constexpr int kFullMinBatch = 5 * kPairSms / 6;
constexpr int kPartialQuadMinBatch = 120;
constexpr int kFullMaxBatch = 128;
constexpr int kTailMargin = 32;
constexpr int kSecondWave = 3 * kPairSms + kTailMargin;
constexpr int kFourthWave = 7 * kPairSms + kTailMargin;

// Keep the original per-row schedule for a mostly padded replay. If two
// full waves of pairs leave at most one wave of single rows, a third
// partial wave of pairs delays the tail without saving a wave.
__device__ __forceinline__ int compact_paired_requests(const int* pos, int total) {
    constexpr int probe = (kCompactOddMinBatch - 1) * kCompactOddRows;
    if (probe >= total || pos[probe * 2048] < 0) return 0;
    constexpr int two_waves = 2 * kPairSms / (kCompactOddRows / 2);
    const int batch = total / kCompactOddRows;
    return total <= 5 * kPairSms ? min(batch, two_waves) : batch;
}

// Prefer full waves of pairs. A partial wave is useful if it also absorbs
// the remaining single rows. Every CTA probes the same immutable positions.
__device__ __forceinline__ int paired_requests(const int* pos, int total, int rows) {
    constexpr int max_waves = 4;  // at most 1024 rows
    const int per_request = rows / 2;
    const int available = total / rows * per_request;
    int pairs = 0;
    #pragma unroll
    for (int w = 0; w < max_waves; ++w) {
        const int probe = (2 * w + 1) * kPairSms + (w ? kTailMargin : 0);
        const int capacity = (w + 1) * kPairSms;
        const int count = min(available, capacity);
        if (probe < total && (count == capacity || total - count <= capacity) &&
            pos[probe * 2048] >= 0) {
            pairs = count;
        }
    }
    return pairs / per_request;
}

template <bool Quad, bool Sparse = false, bool GroupHits = false>
__device__ __forceinline__ void sdsa_pair_body(uint8_t* __restrict__ q, uint8_t* __restrict__ kv, int* __restrict__ pos, int* __restrict__ bt, unsigned int* __restrict__ out, float* __restrict__ ws, unsigned int* __restrict__ cnt, float sc1, float sc2, int rows, int tw, int S, int nh)
{
    int first_row = 2 * int(blockIdx.x);
    if (tw > 4096 || rows == kCompactOddRows) {
        // One CTA per pair in a prefix of whole requests. Next come the odd
        // rows of that prefix, then the remaining requests, one CTA per row.
        // Odd verification widths can fill the pair waves and absorb
        // the singleton tails when the graph is nearly full.
        const bool full_odd = !Quad && tw > 4096 && (nh == 16 || nh == 32) &&
            (rows == 5 || rows == 7) && gridDim.x <= kFullMaxBatch * rows &&
            gridDim.x >= kFullMinBatch * rows &&
            pos[(kFullMinBatch - 1) * rows * 2048] >= 0;
        const int prefix = full_odd ? gridDim.x / rows
            : tw > 4096 ? paired_requests(pos, gridDim.x, rows)
                        : compact_paired_requests(pos, gridDim.x);
        const int pairs = prefix * (rows / 2);
        const int id = blockIdx.x;
        if (id >= gridDim.x - pairs) return;
        if (Quad && 2 * pairs == gridDim.x) {
            // Only a fully paired grid can switch to four-row groups. Probe
            // the same immutable rows on every CTA, including graph replays.
            constexpr int top_k = 2048, probe = top_k / 2 - 1;
            const int last = gridDim.x <= 4 * kPairSms ? kSecondWave : kFourthWave;
            const bool use_quad = (pos[probe] | pos[(last / 2) * top_k + probe] |
                                   pos[last * top_k + probe]) >= 0;
            if (use_quad) {
                if (id < gridDim.x / 4)
                    cake_group::device::sdsa_group_body<true>(
                        q, kv, pos, bt, out, ws, cnt, sc1, sc2, rows, tw, 1, nh, 4);
                return;
            }
        }
        if (id >= pairs) {
            const int single = id - pairs;
            const int row = (rows % 2 && single < prefix) ? single * rows + rows - 1 : id + pairs;
            if (Sparse && pos[row * 2048] < 0) {
                for (int j = threadIdx.x; j < nh * 32; j += blockDim.x)
                    reinterpret_cast<uint4*>(out)[row * nh * 32 + j] = make_uint4(0, 0, 0, 0);
                return;
            }
            cake_plain::device::sdsa_plain_body(q, kv, pos, bt, out, ws, cnt, sc1, sc2, rows, tw, S, nh, row);
            return;
        }
        first_row += (rows % 2) * (id / (rows / 2));
    }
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

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Kernel setup ops
    uint8_t* sCV = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int sCV_addr = smem + 1024;
    uint8_t* sRaw = reinterpret_cast<uint8_t*>(smem_raw + 66560);
    const int sRaw_addr = smem + 66560;
    unsigned int* sTab = reinterpret_cast<unsigned int*>(smem_raw + 164864);
    const int sTab_addr = smem + 164864;
    uint8_t* sQ = reinterpret_cast<uint8_t*>(smem_raw + 173056);
    const int sQ_addr = smem + 173056;
    int* sList = reinterpret_cast<int*>(smem_raw + 189440);
    const int sList_addr = smem + 189440;
    unsigned int* sOff = reinterpret_cast<unsigned int*>(smem_raw + 205824);
    const int sOff_addr = smem + 205824;
    uint8_t* sMask = reinterpret_cast<uint8_t*>(smem_raw + 222208);
    const int sMask_addr = smem + 222208;
    unsigned int* sVal = reinterpret_cast<unsigned int*>(smem_raw + 226304);
    const int sVal_addr = smem + 226304;
    unsigned int* sCnt = reinterpret_cast<unsigned int*>(smem_raw + 228352);
    const int sCnt_addr = smem + 228352;
    unsigned int* sBm = reinterpret_cast<unsigned int*>(smem_raw + 66560);
    const int sBm_addr = smem + 66560;
    unsigned int* sTok = reinterpret_cast<unsigned int*>(smem_raw + 227328);
    const int sTok_addr = smem + 227328;
    int* sBt = reinterpret_cast<int*>(smem_raw + 140288);
    const int sBt_addr = smem + 140288;
    float* sRed = reinterpret_cast<float*>(smem_raw + 1024);
    const int sRed_addr = smem + 1024;

    // Mbarrier init (4 pipeline groups, 0 ordered-sequence groups, 12 barriers)
    // Mbarriers at smem_raw[0..96)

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
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncthreads();

    // Kernel post-init ops
    int grp = blockIdx.x / S;
    int jsplit = blockIdx.x - grp * S;
    int rowA = first_row;
    int b = rowA / rows;
    int n = 0;
    int ntiles = 0;
    float sc1u = fmaxf(((sc1 < 0.0f) ? -sc1 : sc1), 1e-30f);
    float sc2s = ((sc1 < 0.0f) ? -sc2 : sc2);
    unsigned int lgS = (unsigned int)__popc((unsigned int)(S - 1));
    // The prologue can borrow 72 KiB from the raw stages before the page table.
    constexpr unsigned slots = 8192;
    const bool wide = tw > 4096;
    int bmw = wide ? slots : 4096 >> lgS;
    auto bucket = [](unsigned key) { return key & (slots - 1); };
    // Fibonacci hashing breaks ties between positions with the same low bits.
    auto secondary = [](unsigned key) { return slots + ((key * 2654435769u) >> 19); };

    // ---- Role: cons ----
    if (warp <= 3) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 240;");
        { // cons_main
            long long q_row = (long long)rowA * (long long)nh * 256;
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                int idx = tid + k * 128;
                int m = idx >> 4;
                int c = idx & 15;
                bool qv = (m & 31) < nh;
                long long qoff = ((qv) ? q_row + (long long)(((m >> 5) * nh + (m & 31)) * 256 + c * 16) : 0);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(sQ_addr + (unsigned int)(c * 1024 + m * 16)), "l"(q + qoff), "r"(((qv) ? 16 : 0)));
            }
            asm volatile("cp.async.commit_group;");
            asm volatile("cp.async.wait_group 0;");
            asm volatile("barrier.sync 3, 384;" ::: "memory");
            n = (int)sCnt[0];
            ntiles = (n + 64 - 1) / 64;
            int wq = warp;
            int g = lane >> 2;
            int qd = lane & 3;
            unsigned int qa[32] = {0};
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[0])) : "r"(sQ_addr + (unsigned int)((16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[1])) : "r"(sQ_addr + (unsigned int)((16 * wq + 8 + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[2])) : "r"(sQ_addr + (unsigned int)(1024 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[3])) : "r"(sQ_addr + (unsigned int)(1024 + (16 * wq + 8 + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[4])) : "r"(sQ_addr + (unsigned int)(2048 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[5])) : "r"(sQ_addr + (unsigned int)(2048 + (16 * wq + 8 + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[6])) : "r"(sQ_addr + (unsigned int)(3072 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[7])) : "r"(sQ_addr + (unsigned int)(3072 + (16 * wq + 8 + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[8])) : "r"(sQ_addr + (unsigned int)(4096 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[9])) : "r"(sQ_addr + (unsigned int)(4096 + (16 * wq + 8 + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[10])) : "r"(sQ_addr + (unsigned int)(5120 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[11])) : "r"(sQ_addr + (unsigned int)(5120 + (16 * wq + 8 + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[12])) : "r"(sQ_addr + (unsigned int)(6144 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[13])) : "r"(sQ_addr + (unsigned int)(6144 + (16 * wq + 8 + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[14])) : "r"(sQ_addr + (unsigned int)(7168 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[15])) : "r"(sQ_addr + (unsigned int)(7168 + (16 * wq + 8 + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[16])) : "r"(sQ_addr + (unsigned int)(8192 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[17])) : "r"(sQ_addr + (unsigned int)(8192 + (16 * wq + 8 + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[18])) : "r"(sQ_addr + (unsigned int)(9216 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[19])) : "r"(sQ_addr + (unsigned int)(9216 + (16 * wq + 8 + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[20])) : "r"(sQ_addr + (unsigned int)(10240 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[21])) : "r"(sQ_addr + (unsigned int)(10240 + (16 * wq + 8 + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[22])) : "r"(sQ_addr + (unsigned int)(11264 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[23])) : "r"(sQ_addr + (unsigned int)(11264 + (16 * wq + 8 + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[24])) : "r"(sQ_addr + (unsigned int)(12288 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[25])) : "r"(sQ_addr + (unsigned int)(12288 + (16 * wq + 8 + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[26])) : "r"(sQ_addr + (unsigned int)(13312 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[27])) : "r"(sQ_addr + (unsigned int)(13312 + (16 * wq + 8 + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[28])) : "r"(sQ_addr + (unsigned int)(14336 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[29])) : "r"(sQ_addr + (unsigned int)(14336 + (16 * wq + 8 + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[30])) : "r"(sQ_addr + (unsigned int)(15360 + (16 * wq + g) * 16 + 4 * qd)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&qa[31])) : "r"(sQ_addr + (unsigned int)(15360 + (16 * wq + 8 + g) * 16 + 4 * qd)));
            float o[128] = {0};
            float sacc[32];
            unsigned int pr[8];
            float red[8];
            float mrun0 = -CUDART_INF_F;
            float mrun1 = -CUDART_INF_F;
            float lrun0 = 0.0f;
            float lrun1 = 0.0f;
            int rho = wq >> 1;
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
                unsigned int vw0 = sVal[4 * i + 2 * rho];
                unsigned int vw1 = sVal[4 * i + 2 * rho + 1];
                pr[0] = 0;
                pr[1] = 0;
                pr[2] = 0;
                pr[3] = 0;
                pr[4] = 0;
                pr[5] = 0;
                pr[6] = 0;
                pr[7] = 0;
                float alpha0 = 1.0f, alpha1 = 1.0f;
                auto update_sum = [&]() {
                    red[0] = sacc[0] + sacc[1] + (sacc[4] + sacc[5]);
                    red[4] = sacc[2] + sacc[3] + (sacc[6] + sacc[7]);
                    red[1] = sacc[8] + sacc[9] + (sacc[12] + sacc[13]);
                    red[5] = sacc[10] + sacc[11] + (sacc[14] + sacc[15]);
                    red[2] = sacc[16] + sacc[17] + (sacc[20] + sacc[21]);
                    red[6] = sacc[18] + sacc[19] + (sacc[22] + sacc[23]);
                    red[3] = sacc[24] + sacc[25] + (sacc[28] + sacc[29]);
                    red[7] = sacc[26] + sacc[27] + (sacc[30] + sacc[31]);
                    float ls0 = red[0] + red[1] + (red[2] + red[3]);
                    float ls1 = red[4] + red[5] + (red[6] + red[7]);
                    lrun0 = lrun0 * alpha0 + ls0;
                    lrun1 = lrun1 * alpha1 + ls1;
                };
                if ((vw0 | vw1) != 0) {
                    if ((vw0 & vw1) != 4294967295u) {
                        unsigned int vb0 = vw0 >> (unsigned int)(2 * qd);
                        unsigned int vb1 = vw1 >> (unsigned int)(2 * qd);
                        bool valid_0 = (((1) ? vb0 : vb1) >> 0 & 1) != 0;
                        sacc[0] = ((valid_0) ? sacc[0] : -CUDART_INF_F);
                        sacc[2] = ((valid_0) ? sacc[2] : -CUDART_INF_F);
                        bool valid_1 = (((1) ? vb0 : vb1) >> 1 & 1) != 0;
                        sacc[1] = ((valid_1) ? sacc[1] : -CUDART_INF_F);
                        sacc[3] = ((valid_1) ? sacc[3] : -CUDART_INF_F);
                        bool valid_2 = (((1) ? vb0 : vb1) >> 8 & 1) != 0;
                        sacc[4] = ((valid_2) ? sacc[4] : -CUDART_INF_F);
                        sacc[6] = ((valid_2) ? sacc[6] : -CUDART_INF_F);
                        bool valid_3 = (((1) ? vb0 : vb1) >> 9 & 1) != 0;
                        sacc[5] = ((valid_3) ? sacc[5] : -CUDART_INF_F);
                        sacc[7] = ((valid_3) ? sacc[7] : -CUDART_INF_F);
                        bool valid_4 = (((1) ? vb0 : vb1) >> 16 & 1) != 0;
                        sacc[8] = ((valid_4) ? sacc[8] : -CUDART_INF_F);
                        sacc[10] = ((valid_4) ? sacc[10] : -CUDART_INF_F);
                        bool valid_5 = (((1) ? vb0 : vb1) >> 17 & 1) != 0;
                        sacc[9] = ((valid_5) ? sacc[9] : -CUDART_INF_F);
                        sacc[11] = ((valid_5) ? sacc[11] : -CUDART_INF_F);
                        bool valid_6 = (((1) ? vb0 : vb1) >> 24 & 1) != 0;
                        sacc[12] = ((valid_6) ? sacc[12] : -CUDART_INF_F);
                        sacc[14] = ((valid_6) ? sacc[14] : -CUDART_INF_F);
                        bool valid_7 = (((1) ? vb0 : vb1) >> 25 & 1) != 0;
                        sacc[13] = ((valid_7) ? sacc[13] : -CUDART_INF_F);
                        sacc[15] = ((valid_7) ? sacc[15] : -CUDART_INF_F);
                        bool valid_8 = (((0) ? vb0 : vb1) >> 0 & 1) != 0;
                        sacc[16] = ((valid_8) ? sacc[16] : -CUDART_INF_F);
                        sacc[18] = ((valid_8) ? sacc[18] : -CUDART_INF_F);
                        bool valid_9 = (((0) ? vb0 : vb1) >> 1 & 1) != 0;
                        sacc[17] = ((valid_9) ? sacc[17] : -CUDART_INF_F);
                        sacc[19] = ((valid_9) ? sacc[19] : -CUDART_INF_F);
                        bool valid_10 = (((0) ? vb0 : vb1) >> 8 & 1) != 0;
                        sacc[20] = ((valid_10) ? sacc[20] : -CUDART_INF_F);
                        sacc[22] = ((valid_10) ? sacc[22] : -CUDART_INF_F);
                        bool valid_11 = (((0) ? vb0 : vb1) >> 9 & 1) != 0;
                        sacc[21] = ((valid_11) ? sacc[21] : -CUDART_INF_F);
                        sacc[23] = ((valid_11) ? sacc[23] : -CUDART_INF_F);
                        bool valid_12 = (((0) ? vb0 : vb1) >> 16 & 1) != 0;
                        sacc[24] = ((valid_12) ? sacc[24] : -CUDART_INF_F);
                        sacc[26] = ((valid_12) ? sacc[26] : -CUDART_INF_F);
                        bool valid_13 = (((0) ? vb0 : vb1) >> 17 & 1) != 0;
                        sacc[25] = ((valid_13) ? sacc[25] : -CUDART_INF_F);
                        sacc[27] = ((valid_13) ? sacc[27] : -CUDART_INF_F);
                        bool valid_14 = (((0) ? vb0 : vb1) >> 24 & 1) != 0;
                        sacc[28] = ((valid_14) ? sacc[28] : -CUDART_INF_F);
                        sacc[30] = ((valid_14) ? sacc[30] : -CUDART_INF_F);
                        bool valid_15 = (((0) ? vb0 : vb1) >> 25 & 1) != 0;
                        sacc[29] = ((valid_15) ? sacc[29] : -CUDART_INF_F);
                        sacc[31] = ((valid_15) ? sacc[31] : -CUDART_INF_F);
                    }
                    red[0] = fmaxf(fmaxf(sacc[0], sacc[1]), fmaxf(sacc[4], sacc[5]));
                    red[4] = fmaxf(fmaxf(sacc[2], sacc[3]), fmaxf(sacc[6], sacc[7]));
                    red[1] = fmaxf(fmaxf(sacc[8], sacc[9]), fmaxf(sacc[12], sacc[13]));
                    red[5] = fmaxf(fmaxf(sacc[10], sacc[11]), fmaxf(sacc[14], sacc[15]));
                    red[2] = fmaxf(fmaxf(sacc[16], sacc[17]), fmaxf(sacc[20], sacc[21]));
                    red[6] = fmaxf(fmaxf(sacc[18], sacc[19]), fmaxf(sacc[22], sacc[23]));
                    red[3] = fmaxf(fmaxf(sacc[24], sacc[25]), fmaxf(sacc[28], sacc[29]));
                    red[7] = fmaxf(fmaxf(sacc[26], sacc[27]), fmaxf(sacc[30], sacc[31]));
                    float tmax0 = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
                    float tmax1 = fmaxf(fmaxf(red[4], red[5]), fmaxf(red[6], red[7]));
                    float _shfl_xor_sync_0 = __shfl_xor_sync(0xFFFFFFFF, tmax0, 1);
                    tmax0 = fmaxf(tmax0, _shfl_xor_sync_0);
                    float _shfl_xor_sync_1 = __shfl_xor_sync(0xFFFFFFFF, tmax1, 1);
                    tmax1 = fmaxf(tmax1, _shfl_xor_sync_1);
                    float _shfl_xor_sync_2 = __shfl_xor_sync(0xFFFFFFFF, tmax0, 2);
                    tmax0 = fmaxf(tmax0, _shfl_xor_sync_2);
                    float _shfl_xor_sync_3 = __shfl_xor_sync(0xFFFFFFFF, tmax1, 2);
                    tmax1 = fmaxf(tmax1, _shfl_xor_sync_3);
                    float mnew0 = fmaxf(mrun0, tmax0 * sc1u);
                    float mnew1 = fmaxf(mrun1, tmax1 * sc1u);
                    float muse0 = ((mnew0 == -CUDART_INF_F) ? 0.0f : mnew0);
                    float muse1 = ((mnew1 == -CUDART_INF_F) ? 0.0f : mnew1);
                    alpha0 = approx_exp2(mrun0 - muse0);
                    alpha1 = approx_exp2(mrun1 - muse1);
                    mrun0 = mnew0;
                    mrun1 = mnew1;
                    float nmb0 = 8.807355f - muse0;
                    float nmb1 = 8.807355f - muse1;
                    float _exp2_4 = approx_exp2(__fmaf_rn(sacc[0], sc1u, nmb0));
                    sacc[0] = _exp2_4;
                    float _exp2_5 = approx_exp2(__fmaf_rn(sacc[2], sc1u, nmb1));
                    sacc[2] = _exp2_5;
                    float _exp2_6 = approx_exp2(__fmaf_rn(sacc[1], sc1u, nmb0));
                    sacc[1] = _exp2_6;
                    float _exp2_7 = approx_exp2(__fmaf_rn(sacc[3], sc1u, nmb1));
                    sacc[3] = _exp2_7;
                    float _exp2_8 = approx_exp2(__fmaf_rn(sacc[4], sc1u, nmb0));
                    sacc[4] = _exp2_8;
                    float _exp2_9 = approx_exp2(__fmaf_rn(sacc[6], sc1u, nmb1));
                    sacc[6] = _exp2_9;
                    float _exp2_10 = approx_exp2(__fmaf_rn(sacc[5], sc1u, nmb0));
                    sacc[5] = _exp2_10;
                    float _exp2_11 = approx_exp2(__fmaf_rn(sacc[7], sc1u, nmb1));
                    sacc[7] = _exp2_11;
                    float _exp2_12 = approx_exp2(__fmaf_rn(sacc[8], sc1u, nmb0));
                    sacc[8] = _exp2_12;
                    float _exp2_13 = approx_exp2(__fmaf_rn(sacc[10], sc1u, nmb1));
                    sacc[10] = _exp2_13;
                    float _exp2_14 = approx_exp2(__fmaf_rn(sacc[9], sc1u, nmb0));
                    sacc[9] = _exp2_14;
                    float _exp2_15 = approx_exp2(__fmaf_rn(sacc[11], sc1u, nmb1));
                    sacc[11] = _exp2_15;
                    float _exp2_16 = approx_exp2(__fmaf_rn(sacc[12], sc1u, nmb0));
                    sacc[12] = _exp2_16;
                    float _exp2_17 = approx_exp2(__fmaf_rn(sacc[14], sc1u, nmb1));
                    sacc[14] = _exp2_17;
                    float _exp2_18 = approx_exp2(__fmaf_rn(sacc[13], sc1u, nmb0));
                    sacc[13] = _exp2_18;
                    float _exp2_19 = approx_exp2(__fmaf_rn(sacc[15], sc1u, nmb1));
                    sacc[15] = _exp2_19;
                    float _exp2_20 = approx_exp2(__fmaf_rn(sacc[16], sc1u, nmb0));
                    sacc[16] = _exp2_20;
                    float _exp2_21 = approx_exp2(__fmaf_rn(sacc[18], sc1u, nmb1));
                    sacc[18] = _exp2_21;
                    float _exp2_22 = approx_exp2(__fmaf_rn(sacc[17], sc1u, nmb0));
                    sacc[17] = _exp2_22;
                    float _exp2_23 = approx_exp2(__fmaf_rn(sacc[19], sc1u, nmb1));
                    sacc[19] = _exp2_23;
                    float _exp2_24 = approx_exp2(__fmaf_rn(sacc[20], sc1u, nmb0));
                    sacc[20] = _exp2_24;
                    float _exp2_25 = approx_exp2(__fmaf_rn(sacc[22], sc1u, nmb1));
                    sacc[22] = _exp2_25;
                    float _exp2_26 = approx_exp2(__fmaf_rn(sacc[21], sc1u, nmb0));
                    sacc[21] = _exp2_26;
                    float _exp2_27 = approx_exp2(__fmaf_rn(sacc[23], sc1u, nmb1));
                    sacc[23] = _exp2_27;
                    float _exp2_28 = approx_exp2(__fmaf_rn(sacc[24], sc1u, nmb0));
                    sacc[24] = _exp2_28;
                    float _exp2_29 = approx_exp2(__fmaf_rn(sacc[26], sc1u, nmb1));
                    sacc[26] = _exp2_29;
                    float _exp2_30 = approx_exp2(__fmaf_rn(sacc[25], sc1u, nmb0));
                    sacc[25] = _exp2_30;
                    float _exp2_31 = approx_exp2(__fmaf_rn(sacc[27], sc1u, nmb1));
                    sacc[27] = _exp2_31;
                    float _exp2_32 = approx_exp2(__fmaf_rn(sacc[28], sc1u, nmb0));
                    sacc[28] = _exp2_32;
                    float _exp2_33 = approx_exp2(__fmaf_rn(sacc[30], sc1u, nmb1));
                    sacc[30] = _exp2_33;
                    float _exp2_34 = approx_exp2(__fmaf_rn(sacc[29], sc1u, nmb0));
                    sacc[29] = _exp2_34;
                    float _exp2_35 = approx_exp2(__fmaf_rn(sacc[31], sc1u, nmb1));
                    sacc[31] = _exp2_35;
                    if constexpr (!GroupHits) update_sum();
                    uint16_t _cvt_satfinite_e4m3x2_f32_36;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_36) : "f"(sacc[1]), "f"(sacc[0]));
                    uint16_t _cvt_satfinite_e4m3x2_f32_37;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_37) : "f"(sacc[5]), "f"(sacc[4]));
                    pr[0] = (unsigned int)_cvt_satfinite_e4m3x2_f32_36 | (unsigned int)_cvt_satfinite_e4m3x2_f32_37 << 16;
                    uint16_t _cvt_satfinite_e4m3x2_f32_38;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_38) : "f"(sacc[3]), "f"(sacc[2]));
                    uint16_t _cvt_satfinite_e4m3x2_f32_39;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_39) : "f"(sacc[7]), "f"(sacc[6]));
                    pr[1] = (unsigned int)_cvt_satfinite_e4m3x2_f32_38 | (unsigned int)_cvt_satfinite_e4m3x2_f32_39 << 16;
                    uint16_t _cvt_satfinite_e4m3x2_f32_40;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_40) : "f"(sacc[9]), "f"(sacc[8]));
                    uint16_t _cvt_satfinite_e4m3x2_f32_41;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_41) : "f"(sacc[13]), "f"(sacc[12]));
                    pr[2] = (unsigned int)_cvt_satfinite_e4m3x2_f32_40 | (unsigned int)_cvt_satfinite_e4m3x2_f32_41 << 16;
                    uint16_t _cvt_satfinite_e4m3x2_f32_42;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_42) : "f"(sacc[11]), "f"(sacc[10]));
                    uint16_t _cvt_satfinite_e4m3x2_f32_43;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_43) : "f"(sacc[15]), "f"(sacc[14]));
                    pr[3] = (unsigned int)_cvt_satfinite_e4m3x2_f32_42 | (unsigned int)_cvt_satfinite_e4m3x2_f32_43 << 16;
                    uint16_t _cvt_satfinite_e4m3x2_f32_44;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_44) : "f"(sacc[17]), "f"(sacc[16]));
                    uint16_t _cvt_satfinite_e4m3x2_f32_45;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_45) : "f"(sacc[21]), "f"(sacc[20]));
                    pr[4] = (unsigned int)_cvt_satfinite_e4m3x2_f32_44 | (unsigned int)_cvt_satfinite_e4m3x2_f32_45 << 16;
                    uint16_t _cvt_satfinite_e4m3x2_f32_46;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_46) : "f"(sacc[19]), "f"(sacc[18]));
                    uint16_t _cvt_satfinite_e4m3x2_f32_47;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_47) : "f"(sacc[23]), "f"(sacc[22]));
                    pr[5] = (unsigned int)_cvt_satfinite_e4m3x2_f32_46 | (unsigned int)_cvt_satfinite_e4m3x2_f32_47 << 16;
                    uint16_t _cvt_satfinite_e4m3x2_f32_48;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_48) : "f"(sacc[25]), "f"(sacc[24]));
                    uint16_t _cvt_satfinite_e4m3x2_f32_49;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_49) : "f"(sacc[29]), "f"(sacc[28]));
                    pr[6] = (unsigned int)_cvt_satfinite_e4m3x2_f32_48 | (unsigned int)_cvt_satfinite_e4m3x2_f32_49 << 16;
                    uint16_t _cvt_satfinite_e4m3x2_f32_50;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_50) : "f"(sacc[27]), "f"(sacc[26]));
                    uint16_t _cvt_satfinite_e4m3x2_f32_51;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_51) : "f"(sacc[31]), "f"(sacc[30]));
                    pr[7] = (unsigned int)_cvt_satfinite_e4m3x2_f32_50 | (unsigned int)_cvt_satfinite_e4m3x2_f32_51 << 16;
                    if (alpha0 != 1.0f) {
                        #pragma unroll
                        for (int jj = 0; jj < 32; jj++) {
                            o[4 * jj] = o[4 * jj] * alpha0;
                            o[4 * jj + 1] = o[4 * jj + 1] * alpha0;
                        }
                    }
                    if (alpha1 != 1.0f) {
                        #pragma unroll
                        for (int jj_1 = 0; jj_1 < 32; jj_1++) {
                            o[4 * jj_1 + 2] = o[4 * jj_1 + 2] * alpha1;
                            o[4 * jj_1 + 3] = o[4 * jj_1 + 3] * alpha1;
                        }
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
                // PV uses the packed probabilities. Reduce the unrounded
                // scores while PV is in flight, without touching its accumulators.
                if (GroupHits && (vw0 | vw1) != 0) update_sum();
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                asm volatile("" : "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3]), "+f"(o[4]), "+f"(o[5]), "+f"(o[6]), "+f"(o[7]), "+f"(o[8]), "+f"(o[9]), "+f"(o[10]), "+f"(o[11]), "+f"(o[12]), "+f"(o[13]), "+f"(o[14]), "+f"(o[15]), "+f"(o[16]), "+f"(o[17]), "+f"(o[18]), "+f"(o[19]), "+f"(o[20]), "+f"(o[21]), "+f"(o[22]), "+f"(o[23]), "+f"(o[24]), "+f"(o[25]), "+f"(o[26]), "+f"(o[27]), "+f"(o[28]), "+f"(o[29]), "+f"(o[30]), "+f"(o[31]) :: "memory");
                asm volatile("" : "+f"(o[32]), "+f"(o[33]), "+f"(o[34]), "+f"(o[35]), "+f"(o[36]), "+f"(o[37]), "+f"(o[38]), "+f"(o[39]), "+f"(o[40]), "+f"(o[41]), "+f"(o[42]), "+f"(o[43]), "+f"(o[44]), "+f"(o[45]), "+f"(o[46]), "+f"(o[47]), "+f"(o[48]), "+f"(o[49]), "+f"(o[50]), "+f"(o[51]), "+f"(o[52]), "+f"(o[53]), "+f"(o[54]), "+f"(o[55]), "+f"(o[56]), "+f"(o[57]), "+f"(o[58]), "+f"(o[59]), "+f"(o[60]), "+f"(o[61]), "+f"(o[62]), "+f"(o[63]) :: "memory");
                asm volatile("" : "+f"(o[64]), "+f"(o[65]), "+f"(o[66]), "+f"(o[67]), "+f"(o[68]), "+f"(o[69]), "+f"(o[70]), "+f"(o[71]), "+f"(o[72]), "+f"(o[73]), "+f"(o[74]), "+f"(o[75]), "+f"(o[76]), "+f"(o[77]), "+f"(o[78]), "+f"(o[79]), "+f"(o[80]), "+f"(o[81]), "+f"(o[82]), "+f"(o[83]), "+f"(o[84]), "+f"(o[85]), "+f"(o[86]), "+f"(o[87]), "+f"(o[88]), "+f"(o[89]), "+f"(o[90]), "+f"(o[91]), "+f"(o[92]), "+f"(o[93]), "+f"(o[94]), "+f"(o[95]) :: "memory");
                asm volatile("" : "+f"(o[96]), "+f"(o[97]), "+f"(o[98]), "+f"(o[99]), "+f"(o[100]), "+f"(o[101]), "+f"(o[102]), "+f"(o[103]), "+f"(o[104]), "+f"(o[105]), "+f"(o[106]), "+f"(o[107]), "+f"(o[108]), "+f"(o[109]), "+f"(o[110]), "+f"(o[111]), "+f"(o[112]), "+f"(o[113]), "+f"(o[114]), "+f"(o[115]), "+f"(o[116]), "+f"(o[117]), "+f"(o[118]), "+f"(o[119]), "+f"(o[120]), "+f"(o[121]), "+f"(o[122]), "+f"(o[123]), "+f"(o[124]), "+f"(o[125]), "+f"(o[126]), "+f"(o[127]) :: "memory");
                mbarrier_arrive(empty_addr + (stage) * 8);
                stage += 1;
                if (stage == 2) { stage = 0; _phase_full ^= 1; }
            }
            float _shfl_xor_sync_52 = __shfl_xor_sync(0xFFFFFFFF, lrun0, 1);
            lrun0 += _shfl_xor_sync_52;
            float _shfl_xor_sync_53 = __shfl_xor_sync(0xFFFFFFFF, lrun0, 2);
            lrun0 += _shfl_xor_sync_53;
            float _shfl_xor_sync_54 = __shfl_xor_sync(0xFFFFFFFF, lrun1, 1);
            lrun1 += _shfl_xor_sync_54;
            float _shfl_xor_sync_55 = __shfl_xor_sync(0xFFFFFFFF, lrun1, 2);
            lrun1 += _shfl_xor_sync_55;
            int vec0 = 16 * wq + g;
            float ov[8];
            unsigned int ob[4];
            int vec_0 = vec0;
            float lrun_r_0 = lrun0;
            float inv_0 = ((lrun_r_0 > 0.0f) ? sc2s / lrun_r_0 : 0.0f);
            int out_row_0 = ((rowA + (vec_0 >> 5)) * nh + (vec_0 & 31)) * 128;
            #pragma unroll
            for (int blk_0 = 0; blk_0 < 8; blk_0++) {
                int I2o_0 = blk_0 >> 2;
                int eo_0 = blk_0 >> 1 & 1;
                int hh_0 = blk_0 & 1;
                #pragma unroll
                for (int kq_0 = 0; kq_0 < 8; kq_0++) {
                    ov[kq_0] = o[4 * (16 * I2o_0 + 8 * hh_0 + kq_0) + eo_0] * inv_0;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ov[_lp*2 + 0], ov[_lp*2+1 + 0]));
                    ob[_lp] = *(uint32_t*)&_bf2;
                }
                int d0_0 = 128 * I2o_0 + 16 * (2 * qd + eo_0) + 8 * hh_0;
                if ((vec_0 & 31) < nh) {
                    reinterpret_cast<int4*>(out + (out_row_0 + d0_0 / 2))[0] = reinterpret_cast<int4*>(ob)[0];
                }
            }
            int vec_1 = vec0 + 8;
            float lrun_r_1 = lrun1;
            float inv_1 = ((lrun_r_1 > 0.0f) ? sc2s / lrun_r_1 : 0.0f);
            int out_row_1 = ((rowA + (vec_1 >> 5)) * nh + (vec_1 & 31)) * 128;
            #pragma unroll
            for (int blk_1 = 0; blk_1 < 8; blk_1++) {
                int I2o_1 = blk_1 >> 2;
                int eo_1 = blk_1 >> 1 & 1;
                int hh_1 = blk_1 & 1;
                #pragma unroll
                for (int kq_1 = 0; kq_1 < 8; kq_1++) {
                    ov[kq_1] = o[4 * (16 * I2o_1 + 8 * hh_1 + kq_1) + 2 + eo_1] * inv_1;
                }
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(ov[_lp*2 + 0], ov[_lp*2+1 + 0]));
                    ob[_lp] = *(uint32_t*)&_bf2;
                }
                int d0_1 = 128 * I2o_1 + 16 * (2 * qd + eo_1) + 8 * hh_1;
                if ((vec_1 & 31) < nh) {
                    reinterpret_cast<int4*>(out + (out_row_1 + d0_1 / 2))[0] = reinterpret_cast<int4*>(ob)[0];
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
            int pa[8];
            int pb[8];
            long long pos_row = (long long)rowA * 2048 + (long long)(8 * ct);
            {
                const int4* _ivptr_0 = reinterpret_cast<const int4*>(pos + pos_row);
                int4 _ivld_0;
                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                    : "=r"(_ivld_0.x), "=r"(_ivld_0.y), "=r"(_ivld_0.z), "=r"(_ivld_0.w) : "l"((const void*)(_ivptr_0)) : "memory");
                pa[0 + 0] = _ivld_0.x;
                pa[0 + 1] = _ivld_0.y;
                pa[0 + 2] = _ivld_0.z;
                pa[0 + 3] = _ivld_0.w;
            }
            {
                const int4* _ivptr_1 = reinterpret_cast<const int4*>(pos + pos_row + 4);
                int4 _ivld_1;
                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                    : "=r"(_ivld_1.x), "=r"(_ivld_1.y), "=r"(_ivld_1.z), "=r"(_ivld_1.w) : "l"((const void*)(_ivptr_1)) : "memory");
                pa[4 + 0] = _ivld_1.x;
                pa[4 + 1] = _ivld_1.y;
                pa[4 + 2] = _ivld_1.z;
                pa[4 + 3] = _ivld_1.w;
            }
            {
                const int4* _ivptr_2 = reinterpret_cast<const int4*>(pos + pos_row + 2048);
                int4 _ivld_2;
                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                    : "=r"(_ivld_2.x), "=r"(_ivld_2.y), "=r"(_ivld_2.z), "=r"(_ivld_2.w) : "l"((const void*)(_ivptr_2)) : "memory");
                pb[0 + 0] = _ivld_2.x;
                pb[0 + 1] = _ivld_2.y;
                pb[0 + 2] = _ivld_2.z;
                pb[0 + 3] = _ivld_2.w;
            }
            {
                const int4* _ivptr_3 = reinterpret_cast<const int4*>(pos + pos_row + 2048 + 4);
                int4 _ivld_3;
                asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                    : "=r"(_ivld_3.x), "=r"(_ivld_3.y), "=r"(_ivld_3.z), "=r"(_ivld_3.w) : "l"((const void*)(_ivptr_3)) : "memory");
                pb[4 + 0] = _ivld_3.x;
                pb[4 + 1] = _ivld_3.y;
                pb[4 + 2] = _ivld_3.z;
                pb[4 + 3] = _ivld_3.w;
            }
            for (int c_1 = ct; c_1 < 2 * bmw / 4; c_1 += 256) {
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(sBm_addr + (unsigned int)(c_1 * 16)), "r"(0), "r"(0), "r"(0), "r"(0) : "memory");
            }
            long long bt_row = (long long)b * (long long)tw;
            bool bt_smem = tw <= 4096;
            // Start scattered page lookups before constructing the dictionary.
            // Match on logical keys (20 bits), but compact physical slots.
            const bool physical = GroupHits && wide;
            int slot_a[8], slot_b[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                slot_a[i] = pa[i];
                slot_b[i] = pb[i];
                if (physical && pa[i] >= 0)
                    slot_a[i] = bt[bt_row + (pa[i] >> 6)] * 64 + (pa[i] & 63);
                if (physical && pb[i] >= 0)
                    slot_b[i] = bt[bt_row + (pb[i] >> 6)] * 64 + (pb[i] & 63);
            }
            if (bt_smem) {
                if ((tw & 3) == 0 && (reinterpret_cast<uint64_t>(bt) & 15) == 0) {
                    for (int c_2 = ct; c_2 < tw / 4; c_2 += 256) {
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                            :: "r"(sBt_addr + (unsigned int)(c_2 * 16)), "l"(bt + (bt_row + (long long)(c_2 * 4))));
                    }
                } else {
                    for (int c_3 = ct; c_3 < tw; c_3 += 256) {
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 4;"
                            :: "r"(sBt_addr + (unsigned int)(c_3 * 4)), "l"(bt + (bt_row + (long long)c_3)));
                    }
                }
            }
            asm volatile("cp.async.commit_group;");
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
            float sf = ((((sb & 128) != 0) != (sc1 < 0.0f)) ? -mag : mag);
            float sixth = __uint_as_float(1042983595);
            float ta;
            asm("mul.rn.f32 %0, %1, %2;" : "=f"(ta) : "f"(sf), "f"(sixth));
            float tb;
            asm("mul.rn.f32 %0, %1, %2;" : "=f"(tb) : "f"(mul_f32_rn_noftz(sf, 1.5f)), "f"(sixth));
            if (ct < 256) {
                uint16_t _cvt_satfinite_e4m3x2_f32_4;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_4) : "f"(ta * 0.5f), "f"(0.0f));
                uint16_t _cvt_satfinite_e4m3x2_f32_5;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_5) : "f"(tb), "f"(ta));
                unsigned int tab_lo = (unsigned int)_cvt_satfinite_e4m3x2_f32_4 | (unsigned int)_cvt_satfinite_e4m3x2_f32_5 << 16;
                uint16_t _cvt_satfinite_e4m3x2_f32_6;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_6) : "f"(tb * 2.0f), "f"(ta * 2.0f));
                uint16_t _cvt_satfinite_e4m3x2_f32_7;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_7) : "f"(tb * 4.0f), "f"(ta * 4.0f));
                unsigned int tab_hi = (unsigned int)_cvt_satfinite_e4m3x2_f32_6 | (unsigned int)_cvt_satfinite_e4m3x2_f32_7 << 16;
                #pragma unroll
                for (int rc = 0; rc < 4; rc++) {
                    int cpy = rc + lane_1 & 3;
                    asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(sTab_addr + (unsigned int)((ct * 4 + cpy) * 8)), "r"(tab_lo), "r"(tab_hi) : "memory");
                }
            }
            asm volatile("cp.async.wait_group 0;");
            asm volatile("barrier.sync 1, 256;" ::: "memory");
            if (wide) {
                if constexpr (!GroupHits) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i)
                        reinterpret_cast<int4*>(sList)[ct * 2 + i] =
                            make_int4(pa[4 * i], pa[4 * i + 1], pa[4 * i + 2], pa[4 * i + 3]);
                }
                reinterpret_cast<uint2*>(sMask)[ct] = make_uint2(0x01010101u, 0x01010101u);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (pa[k] >= 0) {
                        const unsigned index = 8 * ct + k;
                        // Nonzero tag above the 11-bit index. The host caps keys at 2^20 - 1.
                        const unsigned entry = ((unsigned(pa[k]) + 1) << 11) | index;
                        atomicMax(sBm + bucket(pa[k]), entry);
                        atomicMax(sBm + secondary(pa[k]), entry);
                    }
                }
            } else {
                #pragma unroll
                for (int k_1 = 0; k_1 < 8; k_1++) {
                    if (pa[k_1] >= 0) {
                        if ((pa[k_1] & S - 1) == jsplit) {
                            unsigned int ca = (unsigned int)pa[k_1] >> lgS;
                            atomicOr(&sBm[(int)(ca >> 5)], 1 << (ca & 31));
                        }
                    }
                    if (pb[k_1] >= 0) {
                        if ((pb[k_1] & S - 1) == jsplit) {
                            unsigned int cb = (unsigned int)pb[k_1] >> lgS;
                            atomicOr(&sBm[bmw + (int)(cb >> 5)], 1 << (cb & 31));
                        }
                    }
                }
            }
            asm volatile("barrier.sync 1, 256;" ::: "memory");
            unsigned int ma[8];
            unsigned int mb[8];
            unsigned int cnt2 = 0;
            if (wide) {
                // A hit marks A's key for both rows. Misses (including
                // collisions) stay private to B.
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    ma[k] = 0;
                    mb[k] = 0;
                    cnt2 += pa[k] >= 0;
                    if (pb[k] >= 0) {
                        unsigned tag = unsigned(pb[k]) + 1;
                        unsigned first = sBm[bucket(pb[k])];
                        unsigned second = sBm[secondary(pb[k])];
                        unsigned hit = (first >> 11) == tag ? first : second;
                        if ((hit >> 11) == tag) sMask[hit & 2047] = 3;
                        else {
                            mb[k] = 2;
                            cnt2 += 65536;
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int k_2 = 0; k_2 < 8; k_2++) {
                    ma[k_2] = 0;
                    if (pa[k_2] >= 0) {
                        if ((pa[k_2] & S - 1) == jsplit) {
                            unsigned int ca2 = (unsigned int)pa[k_2] >> lgS;
                            ma[k_2] = 1 | (sBm[bmw + (int)(ca2 >> 5)] >> (ca2 & 31) & 1) << 1;
                            cnt2 += 1;
                        }
                    }
                    mb[k_2] = 0;
                    if (pb[k_2] >= 0) {
                        if ((pb[k_2] & S - 1) == jsplit) {
                            unsigned int cb2 = (unsigned int)pb[k_2] >> lgS;
                            if ((sBm[(int)(cb2 >> 5)] >> (cb2 & 31) & 1) == 0) {
                                mb[k_2] = 2;
                                cnt2 += 65536;
                            }
                        }
                    }
                }
            }
            if (GroupHits && wide) {
                // Save A's length before reusing the low half of the scan
                // for shared keys. The high half still counts B-only keys.
                const unsigned valid = __reduce_add_sync(0xffffffffu, cnt2 & 65535u);
                if (lane == 0) sCnt[16 + cw] = valid;
                asm volatile("barrier.sync 1, 256;" ::: "memory");
                unsigned hits = 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    ma[j] = pa[j] >= 0 ? sMask[8 * ct + j] : 0;
                    hits += ma[j] == 3;
                }
                cnt2 = (cnt2 & 0xffff0000u) | hits;
            }
            unsigned int inc = cnt2;
            unsigned int up_0 = __shfl_up_sync(0xFFFFFFFF, inc, 1, 32);
            if (lane_1 >= 1) {
                inc = inc + up_0;
            }
            unsigned int up_1 = __shfl_up_sync(0xFFFFFFFF, inc, 2, 32);
            if (lane_1 >= 2) {
                inc = inc + up_1;
            }
            unsigned int up_2 = __shfl_up_sync(0xFFFFFFFF, inc, 4, 32);
            if (lane_1 >= 4) {
                inc = inc + up_2;
            }
            unsigned int up_3 = __shfl_up_sync(0xFFFFFFFF, inc, 8, 32);
            if (lane_1 >= 8) {
                inc = inc + up_3;
            }
            unsigned int up_4 = __shfl_up_sync(0xFFFFFFFF, inc, 16, 32);
            if (lane_1 >= 16) {
                inc = inc + up_4;
            }
            if (lane_1 == 31) {
                sCnt[8 + cw] = inc;
            }
            asm volatile("barrier.sync 1, 256;" ::: "memory");
            unsigned int wbase = 0;
            unsigned int tot = 0;
            #pragma unroll
            for (int w8 = 0; w8 < 8; w8++) {
                unsigned int ws_ = sCnt[8 + w8];
                tot = tot + ws_;
                if (w8 < cw) {
                    wbase = wbase + ws_;
                }
            }
            unsigned int exs = wbase + inc - cnt2;
            unsigned int totA = tot & 65535;
            int oa = (int)(exs & 65535);
            int private_a = oa;
            if (GroupHits && wide) {
                // Order the union as shared, A-only, B-only. Whole private
                // tiles then skip the other row's softmax. Valid keys are a
                // prefix, so exactly 8*ct - oa earlier A keys are private
                // whenever this thread has a valid key.
                private_a = totA + 8 * ct - oa;
                totA = 0;
                #pragma unroll
                for (int w = 0; w < 8; ++w) totA += sCnt[16 + w];
            }
            int ob_1 = (int)(totA + (exs >> 16));
            #pragma unroll
            for (int k_3 = 0; k_3 < 8; k_3++) {
                if (ma[k_3] != 0) {
                    const int offset = GroupHits && wide && ma[k_3] == 3 ? oa++ : private_a++;
                    sList[offset] = slot_a[k_3];
                    sMask[offset] = (uint8_t)ma[k_3];
                }
            }
            #pragma unroll
            for (int k_4 = 0; k_4 < 8; k_4++) {
                if (mb[k_4] != 0) {
                    sList[ob_1] = slot_b[k_4];
                    sMask[ob_1] = 2;
                    ob_1 = ob_1 + 1;
                }
            }
            if (ct == 0) {
                sCnt[0] = totA + (tot >> 16);
            }
            asm volatile("barrier.sync 3, 384;" ::: "memory");
            n = (int)sCnt[0];
            ntiles = (n + 64 - 1) / 64;
            int dpage = 0;
            unsigned int dtoken = 0;
            if (n % 64 != 0) {
                // A masked value still enters the value MMA. Reuse a selected
                // token, since other slots in the same page can contain NaNs.
                int p0 = sList[0];
                dtoken = p0 & 63;
                if (physical) {
                    dpage = p0 >> 6;
                } else if (bt_smem) {
                    dpage = sBt[p0 >> 6];
                } else {
                    dpage = bt[bt_row + (long long)(p0 >> 6)];
                }
            }
            // All conversion warps must read sList[0] before any warp rewrites it.
            asm volatile("barrier.sync 1, 256;" ::: "memory");
            auto prepare_slots = [&](int k0, int count) {
                int pg[8];
                #pragma unroll
                for (int k_5 = 0; k_5 < count; k_5++) {
                    int e = ct + (k0 + k_5) * 256;
                    int pv = -1;
                    if (e < n) {
                        pv = sList[e];
                    }
                    pg[k_5] = dpage;
                    if (pv >= 0) {
                        if (physical) {
                            pg[k_5] = pv >> 6;
                        } else if (bt_smem) {
                            pg[k_5] = sBt[pv >> 6];
                        } else {
                            pg[k_5] = bt[bt_row + (long long)(pv >> 6)];
                        }
                    }
                }
                #pragma unroll
                for (int k_6 = 0; k_6 < count; k_6++) {
                    int e_1 = ct + (k0 + k_6) * 256;
                    int pv_1 = -1;
                    unsigned int km = 0;
                    if (e_1 < n) {
                        pv_1 = sList[e_1];
                        km = (unsigned int)sMask[e_1];
                    }
                    unsigned int tok = ((pv_1 >= 0) ? (unsigned int)(pv_1 & 63) : dtoken);
                    if (e_1 < ntiles * 64) {
                        sOff[e_1] = (unsigned int)pg[k_6] * 144 + tok;
                        sList[e_1] = (int)((unsigned int)pg[k_6] * 1152 + (tok & 60));
                    }
                    unsigned int tbk = (tok & 3) << (unsigned int)(2 * (lane_1 & 15));
                    unsigned int tlo;
                    asm volatile("redux.sync.or.b32 %0, %1, 0xffffffff;" : "=r"(tlo) : "r"(((lane_1 < 16) ? tbk : 0)));
                    unsigned int thi;
                    asm volatile("redux.sync.or.b32 %0, %1, 0xffffffff;" : "=r"(thi) : "r"(((lane_1 >= 16) ? tbk : 0)));
                    unsigned int va = __ballot_sync(0xFFFFFFFF, (km & 1) != 0);
                    unsigned int vb = __ballot_sync(0xFFFFFFFF, (km & 2) != 0);
                    int e0 = e_1 - lane_1;
                    if (lane_1 == 0 && e0 < ntiles * 64) {
                        sTok[e0 >> 4] = tlo;
                        sTok[(e0 >> 4) + 1] = thi;
                        sVal[(e0 >> 6) * 4 + (e0 >> 5 & 1)] = va;
                        sVal[(e0 >> 6) * 4 + 2 + (e0 >> 5 & 1)] = vb;
                    }
                }
            };
            // One pass of 256 threads covers the two initial 64-key loads.
            if constexpr (GroupHits) {
                if (n > 0) prepare_slots(0, 1);
            } else {
                #pragma unroll 1
                for (int k0 = 0; k0 * 256 < n; k0 += 8) prepare_slots(k0, 8);
            }
            asm volatile("barrier.sync 1, 256;" ::: "memory");
            unsigned int tab_lane = sTab_addr + (unsigned int)((lane_1 & 3) * 8);
            int dchunk = ct & 7;
            int dkey = ct >> 3;
            uint8_t* kv_lane = kv + (dchunk * 16);
            unsigned int dst_lane = (unsigned int)(dkey * 144 + dchunk * 16);
            int schunk = ct & 3;
            int skey = ct >> 2;
            uint8_t* kvv_lane = kv + (9216 + dchunk * 16);
            if (0 < ntiles) {
                unsigned int rs = sRaw_addr + (unsigned int)(0 % 4 * 24576);
                {
                    unsigned int off_0 = sOff[0 * 64 + dkey];
                    unsigned int dst_0 = rs + dst_lane + 0;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dst_0), "l"(kv_lane + ((long long)off_0 * 128)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dst_0 + 10240), "l"(kvv_lane + ((long long)off_0 * 128)));
                    unsigned int off_1 = sOff[0 * 64 + dkey + 32];
                    unsigned int dst_1 = rs + dst_lane + 4608;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dst_1), "l"(kv_lane + ((long long)off_1 * 128)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dst_1 + 10240), "l"(kvv_lane + ((long long)off_1 * 128)));
                }
                {
                    int e2 = 0 * 64 + skey;
                    unsigned int qb = (unsigned int)sList[e2];
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(rs + (unsigned int)(19456 + skey * 80 + schunk * 16)), "l"(kv + ((long long)(qb + (unsigned int)(1088 + schunk)) * 16)));
                    if (schunk == 0) {
                        unsigned int tq = sTok[e2 >> 4] >> (unsigned int)(2 * (e2 & 15)) & 3;
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                            :: "r"(rs + (unsigned int)(9216 + skey * 16)), "l"(kv + ((long long)(qb + tq + 512) * 16)));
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
                    unsigned int dst_2 = rs_1 + dst_lane + 0;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dst_2), "l"(kv_lane + ((long long)off_2 * 128)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dst_2 + 10240), "l"(kvv_lane + ((long long)off_2 * 128)));
                    unsigned int off_3 = sOff[1 * 64 + dkey + 32];
                    unsigned int dst_3 = rs_1 + dst_lane + 4608;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dst_3), "l"(kv_lane + ((long long)off_3 * 128)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dst_3 + 10240), "l"(kvv_lane + ((long long)off_3 * 128)));
                }
                {
                    int e2_1 = 1 * 64 + skey;
                    unsigned int qb_1 = (unsigned int)sList[e2_1];
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(rs_1 + (unsigned int)(19456 + skey * 80 + schunk * 16)), "l"(kv + ((long long)(qb_1 + (unsigned int)(1088 + schunk)) * 16)));
                    if (schunk == 0) {
                        unsigned int tq_1 = sTok[e2_1 >> 4] >> (unsigned int)(2 * (e2_1 & 15)) & 3;
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                            :: "r"(rs_1 + (unsigned int)(9216 + skey * 16)), "l"(kv + ((long long)(qb_1 + tq_1 + 512) * 16)));
                    }
                }
                asm volatile(
                    "{\n\t"
                    "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                    "}"
                    :: "r"(raw_full_addr + 8) : "memory");
            }
            if constexpr (GroupHits) {
                // Prepare the other masks and addresses while the two loads
                // are in flight. Five passes per iteration cover up to 15 more.
                constexpr int passes = 5;
                #pragma unroll 1
                for (int k0 = 1; k0 * 256 < n; k0 += passes) prepare_slots(k0, passes);
                asm volatile("barrier.sync 1, 256;" ::: "memory");
            }
            unsigned int stage_1 = 0;
            unsigned int _phase_empty = 1;
            #pragma unroll 1
            for (int i_1 = 0; i_1 < ntiles; i_1++) {
                if (i_1 + 4 - 2 < ntiles) {
                    int _stage_raw_empty = (int)((unsigned int)(i_1 + 4 - 2) % 4);
                    int _parity_raw_empty = (int)((unsigned int)(i_1 + 4 - 2) / 4 % 2) ^ 1;
                    mbarrier_wait(raw_empty_addr + (_stage_raw_empty) * 8, _parity_raw_empty);
                    unsigned int rs_2 = sRaw_addr + (unsigned int)((i_1 + 4 - 2) % 4 * 24576);
                    {
                        unsigned int off_4 = sOff[(i_1 + 4 - 2) * 64 + dkey];
                        unsigned int dst_4 = rs_2 + dst_lane + 0;
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_4), "l"(kv_lane + ((long long)off_4 * 128)));
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_4 + 10240), "l"(kvv_lane + ((long long)off_4 * 128)));
                        unsigned int off_5 = sOff[(i_1 + 4 - 2) * 64 + dkey + 32];
                        unsigned int dst_5 = rs_2 + dst_lane + 4608;
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_5), "l"(kv_lane + ((long long)off_5 * 128)));
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_5 + 10240), "l"(kvv_lane + ((long long)off_5 * 128)));
                    }
                    {
                        int e2_2 = (i_1 + 4 - 2) * 64 + skey;
                        unsigned int qb_2 = (unsigned int)sList[e2_2];
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                            :: "r"(rs_2 + (unsigned int)(19456 + skey * 80 + schunk * 16)), "l"(kv + ((long long)(qb_2 + (unsigned int)(1088 + schunk)) * 16)));
                        if (schunk == 0) {
                            unsigned int tq_2 = sTok[e2_2 >> 4] >> (unsigned int)(2 * (e2_2 & 15)) & 3;
                            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                                :: "r"(rs_2 + (unsigned int)(9216 + skey * 16)), "l"(kv + ((long long)(qb_2 + tq_2 + 512) * 16)));
                        }
                    }
                    asm volatile(
                        "{\n\t"
                        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                        "}"
                        :: "r"(raw_full_addr + ((int)((unsigned int)(i_1 + 4 - 2) % 4)) * 8) : "memory");
                }
                int _stage_raw_full = (int)((unsigned int)i_1 % 4);
                int _parity_raw_full = (int)((unsigned int)i_1 / 4 % 2);
                mbarrier_wait(raw_full_addr + (_stage_raw_full) * 8, _parity_raw_full);
                mbarrier_wait(empty_addr + (stage_1) * 8, _phase_empty);
                unsigned int rs_3 = sRaw_addr + (unsigned int)(i_1 % 4 * 24576);
                unsigned int cv_1 = sCV_addr + stage_1 * 32768;
                int hk = cw & 1;
                int c2 = cw >> 1;
                int key = 32 * hk + lane_1;
                unsigned int rw[8];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&rw[0])), "=r"(*reinterpret_cast<uint32_t*>(&rw[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rw[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rw[(0) + 3]))
                    : "r"(rs_3 + (unsigned int)(key * 144 + c2 * 32)));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&rw[4])), "=r"(*reinterpret_cast<uint32_t*>(&rw[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&rw[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&rw[(4) + 3]))
                    : "r"(rs_3 + (unsigned int)(key * 144 + c2 * 32 + 16)));
                unsigned int scw[1];
                asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&scw[0])) : "r"(rs_3 + (unsigned int)(9216 + key * 16 + 4 * c2)));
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
                int r = lane_1 >> 2;
                int qq = lane_1 & 3;
                unsigned int xv[16];
                unsigned int vd_base = rs_3 + (unsigned int)(10240 + 64 * I2 + 8 * r + (16 * C + 2 * qq) * 144);
                unsigned int vs_base = rs_3 + (unsigned int)(19456 + (2 * I2 + (r >> 2)) * 16 + (r & 3) * 4 + (16 * C + 2 * qq) * 80);
                unsigned int tq_3 = sTok[i_1 * 4 + C] >> (unsigned int)(4 * qq);
                unsigned int vw_0[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&vw_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&vw_0[(0) + 1]))
                    : "r"(vd_base + 0));
                unsigned int vtok_0 = tq_3 >> 0 & 3;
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
                unsigned int vtok_1 = tq_3 >> 2 & 3;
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
                unsigned int vtok_2 = tq_3 >> 16 & 3;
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
                unsigned int vtok_3 = tq_3 >> 18 & 3;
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
                mbarrier_arrive(raw_empty_addr + ((int)((unsigned int)i_1 % 4)) * 8);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbarrier_arrive(full_addr + (stage_1) * 8);
                stage_1 += 1;
                if (stage_1 == 2) { stage_1 = 0; _phase_empty ^= 1; }
            }
        }
    }

    // Cleanup
}

extern "C" {
__global__ __launch_bounds__(384, LAUNCH_MIN_BLOCKS) void
kernel_kf_cake_pair(uint8_t* __restrict__ q, uint8_t* __restrict__ kv, int* __restrict__ pos, int* __restrict__ bt, unsigned int* __restrict__ out, float* __restrict__ ws, unsigned int* __restrict__ cnt, float sc1, float sc2, int rows, int tw, int S, int nh)
{
    sdsa_pair_body<false, false, true>(q, kv, pos, bt, out, ws, cnt, sc1, sc2, rows, tw, S, nh);
}
__global__ __launch_bounds__(384, LAUNCH_MIN_BLOCKS) void
kernel_kf_cake_quad(uint8_t* __restrict__ q, uint8_t* __restrict__ kv, int* __restrict__ pos, int* __restrict__ bt, unsigned int* __restrict__ out, float* __restrict__ ws, unsigned int* __restrict__ cnt, float sc1, float sc2, int rows, int tw, int S, int nh)
{
    sdsa_pair_body<true>(q, kv, pos, bt, out, ws, cnt, sc1, sc2, rows, tw, S, nh);
}

__global__ __launch_bounds__(384, LAUNCH_MIN_BLOCKS) void
kernel_kf_cake_quad_tail(uint8_t* __restrict__ q, uint8_t* __restrict__ kv, int* __restrict__ pos, int* __restrict__ bt, unsigned int* __restrict__ out, float* __restrict__ ws, unsigned int* __restrict__ cnt, float sc1, float sc2, int rows, int tw, int S, int nh)
{
    // Seven rows on a 16-head shard occupy two CTAs: four rows and three.
    if (pos[(kPartialQuadMinBatch - 1) * rows * 2048] < 0) {
        sdsa_pair_body<false>(q, kv, pos, bt, out, ws, cnt, sc1, sc2, rows, tw, S, nh);
        return;
    }
    if (blockIdx.x < 2 * (gridDim.x / rows))
        cake_group::device::sdsa_group_body<true, false, true>(
            q, kv, pos, bt, out, ws, cnt, sc1, sc2, rows, tw, 1, nh, 4);
}

__global__ __launch_bounds__(384, LAUNCH_MIN_BLOCKS) void
kernel_kf_cake_full_request(uint8_t* __restrict__ q, uint8_t* __restrict__ kv, int* __restrict__ pos, int* __restrict__ bt, unsigned int* __restrict__ out, float* __restrict__ ws, unsigned int* __restrict__ cnt, float sc1, float sc2, int rows, int tw, int S, int nh)
{
    // The host keeps a full row grid so a padded replay can still use
    // the mixed pair schedule. Every CTA makes the same decision.
    constexpr int min_live = 2 * kPairSms / 3;
    if (pos[(min_live - 1) * rows * 2048] < 0) {
        sdsa_pair_body<false, true>(q, kv, pos, bt, out, ws, cnt, sc1, sc2, rows, tw, S, nh);
        return;
    }
    if (blockIdx.x < gridDim.x / rows)
        cake_group::device::sdsa_group_body<true, true>(
            q, kv, pos, bt, out, ws, cnt, sc1, sc2, rows, tw, 1, nh, 8);
}
} // extern "C"
