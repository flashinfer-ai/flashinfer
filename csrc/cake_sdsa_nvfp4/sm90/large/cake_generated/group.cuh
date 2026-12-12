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
#define SMEM_SRAW_STAGE_BYTES 122880
#define SMEM_SRAW_STRIDE 122880
#define SMEM_STAB_OFF 189440
#define SMEM_STAB_STAGE_BYTES 2048
#define SMEM_STAB_STRIDE 2048
#define SMEM_SQ_OFF 132096
#define SMEM_SQ_STAGE_BYTES 16384
#define SMEM_SQ_STRIDE 16384
#define SMEM_SSLOT_OFF 191488
#define SMEM_SSLOT_STAGE_BYTES 32768
#define SMEM_SSLOT_STRIDE 32768
#define SMEM_STOK_OFF 224256
#define SMEM_STOK_STAGE_BYTES 2048
#define SMEM_STOK_STRIDE 2048
#define SMEM_SVAL_OFF 226304
#define SMEM_SVAL_STAGE_BYTES 4096
#define SMEM_SVAL_STRIDE 4096
#define SMEM_SCNT_OFF 230400
#define SMEM_SCNT_STAGE_BYTES 128
#define SMEM_SCNT_STRIDE 128
#define SMEM_SBM_OFF 1024
#define SMEM_SBM_STAGE_BYTES 65536
#define SMEM_SBM_STRIDE 65536
#define SMEM_SBT_OFF 66560
#define SMEM_SBT_STAGE_BYTES 16384
#define SMEM_SBT_STRIDE 16384
#define SMEM_SMASK_OFF 82944
#define SMEM_SMASK_STAGE_BYTES 8192
#define SMEM_SMASK_STRIDE 8192
#define SMEM_SCAND_OFF 99328
#define SMEM_SCAND_STAGE_BYTES 32768
#define SMEM_SCAND_STRIDE 32768
#define SMEM_SRED_OFF 1024
#define SMEM_SRED_STAGE_BYTES 65536
#define SMEM_SRED_STRIDE 65536
#define SMEM_TOTAL 230528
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

constexpr int kRequestPages = 128;
static_assert(kRequestPages * 64 == 256 * 32);

// A converter lane owns half a page. The eight row bits encode the exact
// union in 8192 bytes. A prefix sum emits keys in logical order, keeping
// the K/V gathers local even when the page table is shuffled.
__device__ __forceinline__ int request_slots(
    const int* positions, const int* table, int width, int rows, int ct,
    unsigned* bitmap, unsigned* slots, uint8_t* masks, unsigned* totals) {
    const int lane = ct & 31;
    const int warp = ct >> 5;
    const unsigned page = ct / 2 < width ? table[ct / 2] : 0;
    #pragma unroll
    for (int j = 0; j < 2; ++j)
        reinterpret_cast<uint4*>(bitmap)[ct + j * 256] = make_uint4(0, 0, 0, 0);
    asm volatile("barrier.sync 1, 256;" ::: "memory");
    #pragma unroll 2
    for (int r = 0; r < rows; ++r) {
        const int4* row = reinterpret_cast<const int4*>(positions + r * 2048);
        const int4 a = row[ct], b = row[ct + 256];
        const int keys[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int key = keys[j];
            if (key >= 0) atomicOr(bitmap + (key >> 2), 1u << (8 * (key & 3) + r));
        }
    }
    asm volatile("barrier.sync 1, 256;" ::: "memory");
    unsigned words[8];
    int count = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        words[j] = bitmap[ct * 8 + j];
        count += __popc(__vsetne4(words[j], 0));
    }
    int sum = count;
    #pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
        const int prev = __shfl_up_sync(0xffffffff, sum, offset);
        if (lane >= offset) sum += prev;
    }
    if (lane == 31) totals[warp] = sum;
    asm volatile("barrier.sync 1, 256;" ::: "memory");
    int next = sum - count;
    int total = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp) next += totals[w];
        total += totals[w];
    }
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        const unsigned mask = (words[j / 4] >> (8 * (j % 4))) & 255;
        if (mask) {
            slots[next] = page * 64 + (ct & 1) * 32 + j;
            masks[next++] = mask;
        }
    }
    return total;
}


// Two 16-bit fields per word: an 8-bit row mask, the four high position
// bits, and their complement. Each field has an unambiguous owner unless
// two tags collide, in which case we keep a separate slot for each row.
__device__ __forceinline__ int full_request_slots(
    const int* positions, int rows, int ct, unsigned* bitmap, unsigned* slots, unsigned* totals) {
    const unsigned lane = ct & 31;
    const unsigned warp = ct >> 5;
    auto bucket = [](unsigned key) { return (key ^ ((key >> 16) * 40503u)) & 32767u; };
    auto shift = [](unsigned key) { return (key >> 11) & 16u; };
    auto code = [](unsigned key) {
        unsigned tag = key >> 16;
        return (tag << 8) | ((tag ^ 15u) << 12);
    };
    int selected[8][8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int4 keys = r < rows ? reinterpret_cast<const int4*>(positions)[r * 512 + ct + k * 256]
                                      : make_int4(-1, -1, -1, -1);
            selected[r][4 * k] = keys.x;
            selected[r][4 * k + 1] = keys.y;
            selected[r][4 * k + 2] = keys.z;
            selected[r][4 * k + 3] = keys.w;
        }
    }
    #pragma unroll
    for (int i = ct; i < 8192; i += 256)
        reinterpret_cast<uint4*>(bitmap)[i] = make_uint4(0, 0, 0, 0);
    asm volatile("barrier.sync 1, 256;" ::: "memory");
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int key = selected[r][j];
            if (key >= 0)
                atomicOr(bitmap + bucket(key), (code(key) | (1u << r)) << shift(key));
        }
    }
    asm volatile("barrier.sync 1, 256;" ::: "memory");
    int count = 0;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int key = selected[r][j];
            const unsigned field = (bitmap[bucket(key)] >> shift(key)) & 65535u;
            const unsigned mask = (field & ~255u) == code(key) ? field & 255u : 1u << r;
            const bool keep = key >= 0 && !(mask & ((1u << r) - 1));
            count += keep;
            selected[r][j] = keep ? (unsigned(key) << 8) | mask : 0;
        }
    }
    int sum = count;
    #pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        const int prev = __shfl_up_sync(0xffffffff, sum, d);
        if (lane >= d) sum += prev;
    }
    if (lane == 31) totals[warp] = sum;
    // The first 8 KiB of the slot array overlap the tail of sQ.
    asm volatile("barrier.sync 4, 384;" ::: "memory");
    int total = 0, next = sum - count;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp) next += totals[w];
        total += totals[w];
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (selected[r][j]) slots[next++] = selected[r][j];
        }
    }
    return total;
}

// Wide tables use tagged membership instead of a direct bitmap. Request
// groups have eight mask planes. A partial quad can end with three rows.
template <bool Wide, bool Request = false, bool Partial = false>
__device__ __forceinline__ void sdsa_group_body(uint8_t* __restrict__ q, uint8_t* __restrict__ kv, int* __restrict__ pos, int* __restrict__ bt, unsigned int* __restrict__ out, float* __restrict__ ws, unsigned int* __restrict__ cnt, float sc1, float sc2, int rows, int tw, int S, int nh, int G)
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
    #define raw_empty_addr (mbar_base + 72)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // A full request needs space for 8 * 2048 slots even if no keys
    // overlap. The three-stage raw ring leaves bytes [140288,205824)
    // for these slots. Start with two gathers to leave one stage free.
    static_assert(!Partial || (Wide && !Request));
    constexpr bool Full = Request && Wide;
    constexpr int stages = Full ? 3 : (Request ? 4 : 5);
    constexpr int ahead = Full ? 2 : 3;
    constexpr int mask_stride = Request ? 16 : 8;
    constexpr int slot_offset = Full ? 140288 : (Request ? 166912 : 191488);
    constexpr int table_offset = Full ? 205824 : (Request ? 164864 : 189440);
    static_assert(ahead < stages);
    static_assert(!Full || 66560 + stages * 24576 == slot_offset);
    static_assert(!Full || slot_offset + 8 * 2048 * sizeof(unsigned) == table_offset);
    // Kernel setup ops
    uint8_t* sCV = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int sCV_addr = smem + 1024;
    uint8_t* sRaw = reinterpret_cast<uint8_t*>(smem_raw + 66560);
    const int sRaw_addr = smem + 66560;
    unsigned int* sTab = reinterpret_cast<unsigned int*>(smem_raw + table_offset);
    const int sTab_addr = smem + table_offset;
    uint8_t* sQ = reinterpret_cast<uint8_t*>(smem_raw + 132096);
    const int sQ_addr = smem + 132096;
    unsigned int* sSlot = reinterpret_cast<unsigned int*>(smem_raw + slot_offset);
    const int sSlot_addr = smem + slot_offset;
    unsigned int* sTok = reinterpret_cast<unsigned int*>(smem_raw + (Request ? 207872 : 224256));
    const int sTok_addr = smem + (Request ? 207872 : 224256);
    unsigned int* sVal = reinterpret_cast<unsigned int*>(smem_raw + (Request ? 211968 : 226304));
    const int sVal_addr = smem + (Request ? 211968 : 226304);
    unsigned int* sCnt = reinterpret_cast<unsigned int*>(smem_raw + 230400);
    const int sCnt_addr = smem + 230400;
    unsigned int* sBm = reinterpret_cast<unsigned int*>(smem_raw + 1024);
    const int sBm_addr = smem + 1024;
    int* sBt = reinterpret_cast<int*>(smem_raw + 66560);
    const int sBt_addr = smem + 66560;
    uint8_t* sMask = reinterpret_cast<uint8_t*>(smem_raw + 82944);
    const int sMask_addr = smem + 82944;
    unsigned int* sCand = reinterpret_cast<unsigned int*>(smem_raw + 99328);
    const int sCand_addr = smem + 99328;
    float* sRed = reinterpret_cast<float*>(smem_raw + 1024);
    const int sRed_addr = smem + 1024;

    // Mbarrier init (4 pipeline groups, 0 ordered-sequence groups, 14 barriers)
    // Mbarriers at smem_raw[0..112)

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
            // raw_full: 5 barriers, init_count=256
            mbarrier_init(smem + 32, 256);
            mbarrier_init(smem + 40, 256);
            mbarrier_init(smem + 48, 256);
            mbarrier_init(smem + 56, 256);
            mbarrier_init(smem + 64, 256);
            // raw_empty: 5 barriers, init_count=256
            mbarrier_init(smem + 72, 256);
            mbarrier_init(smem + 80, 256);
            mbarrier_init(smem + 88, 256);
            mbarrier_init(smem + 96, 256);
            mbarrier_init(smem + 104, 256);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncthreads();

    // Kernel post-init ops
    int grp = blockIdx.x / S;
    int jsplit = blockIdx.x - grp * S;
    // Keep both groups of a request in the same 128-CTA band for cache
    // reuse, but issue four-row groups before the shorter three-row tails.
    if constexpr (Partial) {
        constexpr int band = 64;
        const int batch = gridDim.x / rows;
        const int first = blockIdx.x / (2 * band) * band;
        const int count = min(band, batch - first);
        const int within = blockIdx.x - 2 * first;
        const int tail = within >= count;
        grp = (first + within - tail * count) * 2 + tail;
    }

    const int groups = (rows + G - 1) / G;
    int b = (Request || Partial) ? grp / groups : G * grp / rows;
    const int start = (grp % groups) * G;
    int rowA = (Request || Partial) ? b * rows + start : G * grp;
    if (Request || Partial) G = min(G, rows - start);
    int ntiles = 0;
    unsigned int lgG = (unsigned int)__popc((unsigned int)(G - 1));
    unsigned int lgS = (unsigned int)__popc((unsigned int)(S - 1));
    int lgHS = (Full || nh <= 8) ? 3 : (nh <= 16 ? 4 : 5);
    bool compact = !Request && (G << lgHS) <= 32;
    float sc1u = fmaxf(((sc1 < 0.0f) ? -sc1 : sc1), 1e-30f);
    float sc2s = ((sc1 < 0.0f) ? -sc2 : sc2);

    // ---- Role: cons ----
    if (warp <= 3) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 240;");
        { // cons_main
            long long q_row = (long long)rowA * (long long)nh * 256;
            int hsm = (1 << lgHS) - 1;
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                int idx = tid + k * 128;
                int m = idx >> 4;
                int c = idx & 15;
                int qvv = ((compact) ? (m >> 4) * 8 + (m & 7) : m);
                int qrho = qvv >> lgHS;
                int qh = qvv & hsm;
                bool qv = qrho < G && qh < nh && (compact == 0 || (m & 8) == 0);
                long long qoff = ((qv) ? q_row + (long long)((qrho * nh + qh) * 256 + c * 16) : 0);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;"
                    :: "r"(sQ_addr + (unsigned int)(c * 1024 + m * 16)), "l"(q + qoff), "r"(((qv) ? 16 : 0)));
            }
            asm volatile("cp.async.commit_group;");
            asm volatile("cp.async.wait_group 0;");
            asm volatile("barrier.sync 2, 128;" ::: "memory");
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
            if constexpr (Full) asm volatile("barrier.sync 4, 384;" ::: "memory");
            asm volatile("barrier.sync 3, 384;" ::: "memory");
            ntiles = (int)sCnt[0];
            float o[128] = {0};
            float sacc[32];
            unsigned int pr[8];
            float red[8];
            float mrun0 = -CUDART_INF_F;
            float mrun1 = -CUDART_INF_F;
            float lrun0 = 0.0f;
            float lrun1 = 0.0f;
            int vb = ((compact) ? 8 * wq : 16 * wq);
            int rho = vb >> lgHS;
            bool use0 = (vb & hsm) < nh && rho < G;
            bool use1 = compact == 0 && (vb + 8 & hsm) < nh && rho < G;
            bool only0 = compact || (vb + 8 & hsm) >= nh;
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
                unsigned int vw0 = sVal[mask_stride * i + 2 * rho];
                unsigned int vw1 = sVal[mask_stride * i + 2 * rho + 1];
                if constexpr (Request) {
                    // An eight-head shard packs different rows into the
                    // two halves of a warp's 16-row tensor fragment.
                    if (lgHS == 3) {
                        const unsigned next0 = sVal[mask_stride * i + 2 * rho + 2];
                        const unsigned next1 = sVal[mask_stride * i + 2 * rho + 3];
                        #pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            const int shift = (p % 4) * 8 + 2 * qd;
                            const unsigned a = (p < 4 ? vw0 : vw1) >> shift;
                            const unsigned b = (p < 4 ? next0 : next1) >> shift;
                            if (!(a & 1)) sacc[4*p] = -CUDART_INF_F;
                            if (!(a & 2)) sacc[4*p+1] = -CUDART_INF_F;
                            if (!(b & 1)) sacc[4*p+2] = -CUDART_INF_F;
                            if (!(b & 2)) sacc[4*p+3] = -CUDART_INF_F;
                        }
                        // Both halves are already masked.
                        vw0 = vw1 = (vw0 | vw1 | next0 | next1) ? ~0u : 0u;
                    }
                }
                pr[0] = 0;
                pr[1] = 0;
                pr[2] = 0;
                pr[3] = 0;
                pr[4] = 0;
                pr[5] = 0;
                pr[6] = 0;
                pr[7] = 0;
                if ((vw0 | vw1) != 0 && use1) {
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
                    float alpha0 = approx_exp2(mrun0 - muse0);
                    float alpha1 = approx_exp2(mrun1 - muse1);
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
                if ((vw0 | vw1) != 0 && use0 && only0) {
                    if ((vw0 & vw1) != 4294967295u) {
                        unsigned int vc0 = vw0 >> (unsigned int)(2 * qd);
                        unsigned int vc1 = vw1 >> (unsigned int)(2 * qd);
                        bool valid1_0 = (((1) ? vc0 : vc1) >> 0 & 1) != 0;
                        sacc[0] = ((valid1_0) ? sacc[0] : -CUDART_INF_F);
                        bool valid1_1 = (((1) ? vc0 : vc1) >> 1 & 1) != 0;
                        sacc[1] = ((valid1_1) ? sacc[1] : -CUDART_INF_F);
                        bool valid1_2 = (((1) ? vc0 : vc1) >> 8 & 1) != 0;
                        sacc[4] = ((valid1_2) ? sacc[4] : -CUDART_INF_F);
                        bool valid1_3 = (((1) ? vc0 : vc1) >> 9 & 1) != 0;
                        sacc[5] = ((valid1_3) ? sacc[5] : -CUDART_INF_F);
                        bool valid1_4 = (((1) ? vc0 : vc1) >> 16 & 1) != 0;
                        sacc[8] = ((valid1_4) ? sacc[8] : -CUDART_INF_F);
                        bool valid1_5 = (((1) ? vc0 : vc1) >> 17 & 1) != 0;
                        sacc[9] = ((valid1_5) ? sacc[9] : -CUDART_INF_F);
                        bool valid1_6 = (((1) ? vc0 : vc1) >> 24 & 1) != 0;
                        sacc[12] = ((valid1_6) ? sacc[12] : -CUDART_INF_F);
                        bool valid1_7 = (((1) ? vc0 : vc1) >> 25 & 1) != 0;
                        sacc[13] = ((valid1_7) ? sacc[13] : -CUDART_INF_F);
                        bool valid1_8 = (((0) ? vc0 : vc1) >> 0 & 1) != 0;
                        sacc[16] = ((valid1_8) ? sacc[16] : -CUDART_INF_F);
                        bool valid1_9 = (((0) ? vc0 : vc1) >> 1 & 1) != 0;
                        sacc[17] = ((valid1_9) ? sacc[17] : -CUDART_INF_F);
                        bool valid1_10 = (((0) ? vc0 : vc1) >> 8 & 1) != 0;
                        sacc[20] = ((valid1_10) ? sacc[20] : -CUDART_INF_F);
                        bool valid1_11 = (((0) ? vc0 : vc1) >> 9 & 1) != 0;
                        sacc[21] = ((valid1_11) ? sacc[21] : -CUDART_INF_F);
                        bool valid1_12 = (((0) ? vc0 : vc1) >> 16 & 1) != 0;
                        sacc[24] = ((valid1_12) ? sacc[24] : -CUDART_INF_F);
                        bool valid1_13 = (((0) ? vc0 : vc1) >> 17 & 1) != 0;
                        sacc[25] = ((valid1_13) ? sacc[25] : -CUDART_INF_F);
                        bool valid1_14 = (((0) ? vc0 : vc1) >> 24 & 1) != 0;
                        sacc[28] = ((valid1_14) ? sacc[28] : -CUDART_INF_F);
                        bool valid1_15 = (((0) ? vc0 : vc1) >> 25 & 1) != 0;
                        sacc[29] = ((valid1_15) ? sacc[29] : -CUDART_INF_F);
                    }
                    red[0] = fmaxf(fmaxf(sacc[0], sacc[1]), fmaxf(sacc[4], sacc[5]));
                    red[1] = fmaxf(fmaxf(sacc[8], sacc[9]), fmaxf(sacc[12], sacc[13]));
                    red[2] = fmaxf(fmaxf(sacc[16], sacc[17]), fmaxf(sacc[20], sacc[21]));
                    red[3] = fmaxf(fmaxf(sacc[24], sacc[25]), fmaxf(sacc[28], sacc[29]));
                    float smax0 = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
                    float _shfl_xor_sync_52 = __shfl_xor_sync(0xFFFFFFFF, smax0, 1);
                    smax0 = fmaxf(smax0, _shfl_xor_sync_52);
                    float _shfl_xor_sync_53 = __shfl_xor_sync(0xFFFFFFFF, smax0, 2);
                    smax0 = fmaxf(smax0, _shfl_xor_sync_53);
                    float snew0 = fmaxf(mrun0, smax0 * sc1u);
                    float suse0 = ((snew0 == -CUDART_INF_F) ? 0.0f : snew0);
                    float salpha0 = approx_exp2(mrun0 - suse0);
                    mrun0 = snew0;
                    float snmb0 = 8.807355f - suse0;
                    float _exp2_54 = approx_exp2(__fmaf_rn(sacc[0], sc1u, snmb0));
                    sacc[0] = _exp2_54;
                    float _exp2_55 = approx_exp2(__fmaf_rn(sacc[1], sc1u, snmb0));
                    sacc[1] = _exp2_55;
                    float _exp2_56 = approx_exp2(__fmaf_rn(sacc[4], sc1u, snmb0));
                    sacc[4] = _exp2_56;
                    float _exp2_57 = approx_exp2(__fmaf_rn(sacc[5], sc1u, snmb0));
                    sacc[5] = _exp2_57;
                    float _exp2_58 = approx_exp2(__fmaf_rn(sacc[8], sc1u, snmb0));
                    sacc[8] = _exp2_58;
                    float _exp2_59 = approx_exp2(__fmaf_rn(sacc[9], sc1u, snmb0));
                    sacc[9] = _exp2_59;
                    float _exp2_60 = approx_exp2(__fmaf_rn(sacc[12], sc1u, snmb0));
                    sacc[12] = _exp2_60;
                    float _exp2_61 = approx_exp2(__fmaf_rn(sacc[13], sc1u, snmb0));
                    sacc[13] = _exp2_61;
                    float _exp2_62 = approx_exp2(__fmaf_rn(sacc[16], sc1u, snmb0));
                    sacc[16] = _exp2_62;
                    float _exp2_63 = approx_exp2(__fmaf_rn(sacc[17], sc1u, snmb0));
                    sacc[17] = _exp2_63;
                    float _exp2_64 = approx_exp2(__fmaf_rn(sacc[20], sc1u, snmb0));
                    sacc[20] = _exp2_64;
                    float _exp2_65 = approx_exp2(__fmaf_rn(sacc[21], sc1u, snmb0));
                    sacc[21] = _exp2_65;
                    float _exp2_66 = approx_exp2(__fmaf_rn(sacc[24], sc1u, snmb0));
                    sacc[24] = _exp2_66;
                    float _exp2_67 = approx_exp2(__fmaf_rn(sacc[25], sc1u, snmb0));
                    sacc[25] = _exp2_67;
                    float _exp2_68 = approx_exp2(__fmaf_rn(sacc[28], sc1u, snmb0));
                    sacc[28] = _exp2_68;
                    float _exp2_69 = approx_exp2(__fmaf_rn(sacc[29], sc1u, snmb0));
                    sacc[29] = _exp2_69;
                    red[0] = sacc[0] + sacc[1] + (sacc[4] + sacc[5]);
                    red[1] = sacc[8] + sacc[9] + (sacc[12] + sacc[13]);
                    red[2] = sacc[16] + sacc[17] + (sacc[20] + sacc[21]);
                    red[3] = sacc[24] + sacc[25] + (sacc[28] + sacc[29]);
                    float sls0 = red[0] + red[1] + (red[2] + red[3]);
                    lrun0 = lrun0 * salpha0 + sls0;
                    uint16_t _cvt_satfinite_e4m3x2_f32_70;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_70) : "f"(sacc[1]), "f"(sacc[0]));
                    uint16_t _cvt_satfinite_e4m3x2_f32_71;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_71) : "f"(sacc[5]), "f"(sacc[4]));
                    pr[0] = (unsigned int)_cvt_satfinite_e4m3x2_f32_70 | (unsigned int)_cvt_satfinite_e4m3x2_f32_71 << 16;
                    uint16_t _cvt_satfinite_e4m3x2_f32_72;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_72) : "f"(sacc[9]), "f"(sacc[8]));
                    uint16_t _cvt_satfinite_e4m3x2_f32_73;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_73) : "f"(sacc[13]), "f"(sacc[12]));
                    pr[2] = (unsigned int)_cvt_satfinite_e4m3x2_f32_72 | (unsigned int)_cvt_satfinite_e4m3x2_f32_73 << 16;
                    uint16_t _cvt_satfinite_e4m3x2_f32_74;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_74) : "f"(sacc[17]), "f"(sacc[16]));
                    uint16_t _cvt_satfinite_e4m3x2_f32_75;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_75) : "f"(sacc[21]), "f"(sacc[20]));
                    pr[4] = (unsigned int)_cvt_satfinite_e4m3x2_f32_74 | (unsigned int)_cvt_satfinite_e4m3x2_f32_75 << 16;
                    uint16_t _cvt_satfinite_e4m3x2_f32_76;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_76) : "f"(sacc[25]), "f"(sacc[24]));
                    uint16_t _cvt_satfinite_e4m3x2_f32_77;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_77) : "f"(sacc[29]), "f"(sacc[28]));
                    pr[6] = (unsigned int)_cvt_satfinite_e4m3x2_f32_76 | (unsigned int)_cvt_satfinite_e4m3x2_f32_77 << 16;
                    if (salpha0 != 1.0f) {
                        #pragma unroll
                        for (int jj_2 = 0; jj_2 < 32; jj_2++) {
                            o[4 * jj_2] = o[4 * jj_2] * salpha0;
                            o[4 * jj_2 + 1] = o[4 * jj_2 + 1] * salpha0;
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
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                asm volatile("" : "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3]), "+f"(o[4]), "+f"(o[5]), "+f"(o[6]), "+f"(o[7]), "+f"(o[8]), "+f"(o[9]), "+f"(o[10]), "+f"(o[11]), "+f"(o[12]), "+f"(o[13]), "+f"(o[14]), "+f"(o[15]), "+f"(o[16]), "+f"(o[17]), "+f"(o[18]), "+f"(o[19]), "+f"(o[20]), "+f"(o[21]), "+f"(o[22]), "+f"(o[23]), "+f"(o[24]), "+f"(o[25]), "+f"(o[26]), "+f"(o[27]), "+f"(o[28]), "+f"(o[29]), "+f"(o[30]), "+f"(o[31]) :: "memory");
                asm volatile("" : "+f"(o[32]), "+f"(o[33]), "+f"(o[34]), "+f"(o[35]), "+f"(o[36]), "+f"(o[37]), "+f"(o[38]), "+f"(o[39]), "+f"(o[40]), "+f"(o[41]), "+f"(o[42]), "+f"(o[43]), "+f"(o[44]), "+f"(o[45]), "+f"(o[46]), "+f"(o[47]), "+f"(o[48]), "+f"(o[49]), "+f"(o[50]), "+f"(o[51]), "+f"(o[52]), "+f"(o[53]), "+f"(o[54]), "+f"(o[55]), "+f"(o[56]), "+f"(o[57]), "+f"(o[58]), "+f"(o[59]), "+f"(o[60]), "+f"(o[61]), "+f"(o[62]), "+f"(o[63]) :: "memory");
                asm volatile("" : "+f"(o[64]), "+f"(o[65]), "+f"(o[66]), "+f"(o[67]), "+f"(o[68]), "+f"(o[69]), "+f"(o[70]), "+f"(o[71]), "+f"(o[72]), "+f"(o[73]), "+f"(o[74]), "+f"(o[75]), "+f"(o[76]), "+f"(o[77]), "+f"(o[78]), "+f"(o[79]), "+f"(o[80]), "+f"(o[81]), "+f"(o[82]), "+f"(o[83]), "+f"(o[84]), "+f"(o[85]), "+f"(o[86]), "+f"(o[87]), "+f"(o[88]), "+f"(o[89]), "+f"(o[90]), "+f"(o[91]), "+f"(o[92]), "+f"(o[93]), "+f"(o[94]), "+f"(o[95]) :: "memory");
                asm volatile("" : "+f"(o[96]), "+f"(o[97]), "+f"(o[98]), "+f"(o[99]), "+f"(o[100]), "+f"(o[101]), "+f"(o[102]), "+f"(o[103]), "+f"(o[104]), "+f"(o[105]), "+f"(o[106]), "+f"(o[107]), "+f"(o[108]), "+f"(o[109]), "+f"(o[110]), "+f"(o[111]), "+f"(o[112]), "+f"(o[113]), "+f"(o[114]), "+f"(o[115]), "+f"(o[116]), "+f"(o[117]), "+f"(o[118]), "+f"(o[119]), "+f"(o[120]), "+f"(o[121]), "+f"(o[122]), "+f"(o[123]), "+f"(o[124]), "+f"(o[125]), "+f"(o[126]), "+f"(o[127]) :: "memory");
                mbarrier_arrive(empty_addr + (stage) * 8);
                stage += 1;
                if (stage == 2) { stage = 0; _phase_full ^= 1; }
            }
            float _shfl_xor_sync_78 = __shfl_xor_sync(0xFFFFFFFF, lrun0, 1);
            lrun0 += _shfl_xor_sync_78;
            float _shfl_xor_sync_79 = __shfl_xor_sync(0xFFFFFFFF, lrun0, 2);
            lrun0 += _shfl_xor_sync_79;
            float _shfl_xor_sync_80 = __shfl_xor_sync(0xFFFFFFFF, lrun1, 1);
            lrun1 += _shfl_xor_sync_80;
            float _shfl_xor_sync_81 = __shfl_xor_sync(0xFFFFFFFF, lrun1, 2);
            lrun1 += _shfl_xor_sync_81;
            float ov[8];
            unsigned int ob[4];
            int vq_0 = vb + g;
            int rv_0 = vq_0 >> lgHS;
            int h_0 = vq_0 & hsm;
            bool vok_0 = rv_0 < G && h_0 < nh && (1 || compact == 0);
            int vix_0 = rv_0 * nh + h_0;
            float lrun_r_0 = lrun0;
            float inv_0 = ((lrun_r_0 > 0.0f) ? sc2s / lrun_r_0 : 0.0f);
            int out_row_0 = (rowA * nh + vix_0) * 128;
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
                if (vok_0) {
                    reinterpret_cast<int4*>(out + (out_row_0 + d0_0 / 2))[0] = reinterpret_cast<int4*>(ob)[0];
                }
            }
            int vq_1 = vb + 8 + g;
            int rv_1 = vq_1 >> lgHS;
            int h_1 = vq_1 & hsm;
            bool vok_1 = rv_1 < G && h_1 < nh && (0 || compact == 0);
            int vix_1 = rv_1 * nh + h_1;
            float lrun_r_1 = lrun1;
            float inv_1 = ((lrun_r_1 > 0.0f) ? sc2s / lrun_r_1 : 0.0f);
            int out_row_1 = (rowA * nh + vix_1) * 128;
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
                if (vok_1) {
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
            long long bt_row = (long long)b * tw;
            bool bt_smem = !Wide && !Request && tw <= 4096;
            int nloc;
            auto init_table = [&]() {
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
                    uint16_t _cvt_satfinite_e4m3x2_f32_8;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_8) : "f"(ta * 0.5f), "f"(0.0f));
                    uint16_t _cvt_satfinite_e4m3x2_f32_9;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_9) : "f"(tb), "f"(ta));
                    unsigned int tab_lo = (unsigned int)_cvt_satfinite_e4m3x2_f32_8 | (unsigned int)_cvt_satfinite_e4m3x2_f32_9 << 16;
                    uint16_t _cvt_satfinite_e4m3x2_f32_10;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_10) : "f"(tb * 2.0f), "f"(ta * 2.0f));
                    uint16_t _cvt_satfinite_e4m3x2_f32_11;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_11) : "f"(tb * 4.0f), "f"(ta * 4.0f));
                    unsigned int tab_hi = (unsigned int)_cvt_satfinite_e4m3x2_f32_10 | (unsigned int)_cvt_satfinite_e4m3x2_f32_11 << 16;
                    #pragma unroll
                    for (int rc = 0; rc < 1; rc++) {
                        int cpy = rc + lane_1 & 0;
                        asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(sTab_addr + (unsigned int)((ct + cpy) * 8)), "r"(tab_lo), "r"(tab_hi) : "memory");
                    }
                }
            };
            if constexpr (Full) {
                init_table();
                nloc = full_request_slots(pos + (long long)rowA * 2048, G, ct, sBm, sSlot, sCnt + 8);
                ntiles = (nloc + 63) / 64;
            } else if constexpr (Request) {
                init_table();
                nloc = request_slots(pos + (long long)rowA * 2048, bt + bt_row, tw, G,
                                     ct, sBm, sSlot, sMask, sCnt + 8);
                ntiles = (nloc + 63) / 64;
            } else {
                int pr8[32];
                long long pos_row = (long long)rowA * 2048 + (long long)(8 * ct);
                if (G > 0) {
                    {
                        const int4* _ivptr_0 = reinterpret_cast<const int4*>(pos + pos_row);
                        int4 _ivld_0;
                        asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                            : "=r"(_ivld_0.x), "=r"(_ivld_0.y), "=r"(_ivld_0.z), "=r"(_ivld_0.w) : "l"((const void*)(_ivptr_0)) : "memory");
                        pr8[0 + 0] = _ivld_0.x;
                        pr8[0 + 1] = _ivld_0.y;
                        pr8[0 + 2] = _ivld_0.z;
                        pr8[0 + 3] = _ivld_0.w;
                    }
                    {
                        const int4* _ivptr_1 = reinterpret_cast<const int4*>(pos + pos_row + 4);
                        int4 _ivld_1;
                        asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                            : "=r"(_ivld_1.x), "=r"(_ivld_1.y), "=r"(_ivld_1.z), "=r"(_ivld_1.w) : "l"((const void*)(_ivptr_1)) : "memory");
                        pr8[4 + 0] = _ivld_1.x;
                        pr8[4 + 1] = _ivld_1.y;
                        pr8[4 + 2] = _ivld_1.z;
                        pr8[4 + 3] = _ivld_1.w;
                    }
                }
                if (G > 1) {
                    {
                        const int4* _ivptr_2 = reinterpret_cast<const int4*>(pos + pos_row + 2048);
                        int4 _ivld_2;
                        asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                            : "=r"(_ivld_2.x), "=r"(_ivld_2.y), "=r"(_ivld_2.z), "=r"(_ivld_2.w) : "l"((const void*)(_ivptr_2)) : "memory");
                        pr8[8 + 0] = _ivld_2.x;
                        pr8[8 + 1] = _ivld_2.y;
                        pr8[8 + 2] = _ivld_2.z;
                        pr8[8 + 3] = _ivld_2.w;
                    }
                    {
                        const int4* _ivptr_3 = reinterpret_cast<const int4*>(pos + pos_row + 2048 + 4);
                        int4 _ivld_3;
                        asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                            : "=r"(_ivld_3.x), "=r"(_ivld_3.y), "=r"(_ivld_3.z), "=r"(_ivld_3.w) : "l"((const void*)(_ivptr_3)) : "memory");
                        pr8[12 + 0] = _ivld_3.x;
                        pr8[12 + 1] = _ivld_3.y;
                        pr8[12 + 2] = _ivld_3.z;
                        pr8[12 + 3] = _ivld_3.w;
                    }
                }
                if (G > 2) {
                    {
                        const int4* _ivptr_4 = reinterpret_cast<const int4*>(pos + pos_row + 4096);
                        int4 _ivld_4;
                        asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                            : "=r"(_ivld_4.x), "=r"(_ivld_4.y), "=r"(_ivld_4.z), "=r"(_ivld_4.w) : "l"((const void*)(_ivptr_4)) : "memory");
                        pr8[16 + 0] = _ivld_4.x;
                        pr8[16 + 1] = _ivld_4.y;
                        pr8[16 + 2] = _ivld_4.z;
                        pr8[16 + 3] = _ivld_4.w;
                    }
                    {
                        const int4* _ivptr_5 = reinterpret_cast<const int4*>(pos + pos_row + 4096 + 4);
                        int4 _ivld_5;
                        asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                            : "=r"(_ivld_5.x), "=r"(_ivld_5.y), "=r"(_ivld_5.z), "=r"(_ivld_5.w) : "l"((const void*)(_ivptr_5)) : "memory");
                        pr8[20 + 0] = _ivld_5.x;
                        pr8[20 + 1] = _ivld_5.y;
                        pr8[20 + 2] = _ivld_5.z;
                        pr8[20 + 3] = _ivld_5.w;
                    }
                }
                if (G > 3) {
                    {
                        const int4* _ivptr_6 = reinterpret_cast<const int4*>(pos + pos_row + 6144);
                        int4 _ivld_6;
                        asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                            : "=r"(_ivld_6.x), "=r"(_ivld_6.y), "=r"(_ivld_6.z), "=r"(_ivld_6.w) : "l"((const void*)(_ivptr_6)) : "memory");
                        pr8[24 + 0] = _ivld_6.x;
                        pr8[24 + 1] = _ivld_6.y;
                        pr8[24 + 2] = _ivld_6.z;
                        pr8[24 + 3] = _ivld_6.w;
                    }
                    {
                        const int4* _ivptr_7 = reinterpret_cast<const int4*>(pos + pos_row + 6144 + 4);
                        int4 _ivld_7;
                        asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                            : "=r"(_ivld_7.x), "=r"(_ivld_7.y), "=r"(_ivld_7.z), "=r"(_ivld_7.w) : "l"((const void*)(_ivptr_7)) : "memory");
                        pr8[28 + 0] = _ivld_7.x;
                        pr8[28 + 1] = _ivld_7.y;
                        pr8[28 + 2] = _ivld_7.z;
                        pr8[28 + 3] = _ivld_7.w;
                    }
                }
                // Until the first raw gather we can borrow [1024, 132096) below sQ.
                int bm_chunks = Wide ? 8192 : ((2 * tw * G + S - 1 >> (int)lgS) + 3) / 4;
                for (int c_1 = ct; c_1 < bm_chunks; c_1 += 256) {
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(sBm_addr + (unsigned int)(c_1 * 16)), "r"(0), "r"(0), "r"(0), "r"(0) : "memory");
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
                init_table();
                asm volatile("cp.async.wait_group 0;");
                asm volatile("barrier.sync 1, 256;" ::: "memory");
                unsigned int lgPW = 5 - lgG;
                unsigned int pwm = (1 << lgPW) - 1;
                unsigned int gmask = (1 << (unsigned int)G) - 1;
                int selm = 2147483648 | S - 1;
                int ncand = 0;
                unsigned int own01 = 0, own23 = 0;
                unsigned int masks[4] = {};
                if constexpr (Wide) {
                    // Two 16-bit buckets per word. Within a tag the hash is a
                    // permutation of the low 16 bits. ORing unlike tags sets
                    // both a tag bit and its complement: do not share that key.
                    auto bucket = [](unsigned key) { return (key ^ ((key >> 16) * 40503u)) & 32767u; };
                    auto shift = [](unsigned key) { return (key >> 11) & 16u; };
                    auto code = [](unsigned key) {
                        const unsigned tag = key >> 16;
                        return (tag << 4) | ((tag ^ 15u) << 8);
                    };
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (Partial && r >= G) continue;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int key = pr8[8 * r + j];
                            if (key >= 0)
                                atomicOr(sBm + bucket(key), (code(key) | (1u << r)) << shift(key));
                        }
                    }
                    asm volatile("barrier.sync 1, 256;" ::: "memory");
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (Partial && r >= G) continue;
                        unsigned owned = 0;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int key = pr8[8 * r + j];
                            const unsigned val = (sBm[bucket(key)] >> shift(key)) & 65535u;
                            const unsigned mask = (val & ~15u) == code(key) ? val & 15u : 1u << r;
                            const bool keep = key >= 0 && !(mask & ((1u << r) - 1));
                            masks[r] |= (keep ? mask : 0u) << (4 * j);
                            owned |= unsigned(keep) << j;
                        }
                        if (r < 2) own01 += __popc(owned) << (16 * (r & 1));
                        else own23 += __popc(owned) << (16 * (r & 1));
                    }
                } else {
                    if (G > 0) {
                        #pragma unroll
                        for (int k_0 = 0; k_0 < 8; k_0++) {
                            int pv_0 = pr8[k_0];
                            if ((pv_0 & selm) == jsplit) {
                                unsigned int pl_0 = (unsigned int)pv_0 >> lgS;
                                atomicOr(&sBm[(int)(pl_0 >> lgPW)], 1 << ((pl_0 & pwm) << lgG));
                                sCand[ncand * 256 + ct] = pl_0 << 8 | 0;
                                ncand = ncand + 1;
                            }
                        }
                    }
                    if (G > 1) {
                        #pragma unroll
                        for (int k_1 = 0; k_1 < 8; k_1++) {
                            int pv_1 = pr8[8 + k_1];
                            if ((pv_1 & selm) == jsplit) {
                                unsigned int pl_1 = (unsigned int)pv_1 >> lgS;
                                atomicOr(&sBm[(int)(pl_1 >> lgPW)], 2 << ((pl_1 & pwm) << lgG));
                                sCand[ncand * 256 + ct] = pl_1 << 8 | 1;
                                ncand = ncand + 1;
                            }
                        }
                    }
                    if (G > 2) {
                        #pragma unroll
                        for (int k_2 = 0; k_2 < 8; k_2++) {
                            int pv_2 = pr8[16 + k_2];
                            if ((pv_2 & selm) == jsplit) {
                                unsigned int pl_2 = (unsigned int)pv_2 >> lgS;
                                atomicOr(&sBm[(int)(pl_2 >> lgPW)], 4 << ((pl_2 & pwm) << lgG));
                                sCand[ncand * 256 + ct] = pl_2 << 8 | 2;
                                ncand = ncand + 1;
                            }
                        }
                    }
                    if (G > 3) {
                        #pragma unroll
                        for (int k_3 = 0; k_3 < 8; k_3++) {
                            int pv_3 = pr8[24 + k_3];
                            if ((pv_3 & selm) == jsplit) {
                                unsigned int pl_3 = (unsigned int)pv_3 >> lgS;
                                atomicOr(&sBm[(int)(pl_3 >> lgPW)], 8 << ((pl_3 & pwm) << lgG));
                                sCand[ncand * 256 + ct] = pl_3 << 8 | 3;
                                ncand = ncand + 1;
                            }
                        }
                    }
                    asm volatile("barrier.sync 1, 256;" ::: "memory");
                    #pragma unroll 1
                    for (int c_4 = 0; c_4 < ncand; c_4++) {
                        unsigned int cd = sCand[c_4 * 256 + ct];
                        unsigned int pc = cd >> 8;
                        unsigned int rc_1 = cd & 7;
                        unsigned int mk = sBm[(int)(pc >> lgPW)] >> ((pc & pwm) << lgG) & gmask;
                        unsigned int ob_1 = (((mk & (1 << rc_1) - 1) == 0) ? 16 : 0);
                        unsigned int one = ob_1 >> 4 << ((rc_1 & 1) << 4);
                        if (rc_1 < 2) {
                            own01 += one;
                        } else {
                            own23 += one;
                        }
                        sCand[c_4 * 256 + ct] = pc << 8 | rc_1 << 5 | ob_1 | mk;
                    }
                }
                unsigned int inc01 = own01;
                unsigned int inc23 = own23;
                unsigned int up01_0 = __shfl_up_sync(0xFFFFFFFF, inc01, 1, 32);
                unsigned int up23_0 = __shfl_up_sync(0xFFFFFFFF, inc23, 1, 32);
                if (lane_1 >= 1) {
                    inc01 = inc01 + up01_0;
                    inc23 = inc23 + up23_0;
                }
                unsigned int up01_1 = __shfl_up_sync(0xFFFFFFFF, inc01, 2, 32);
                unsigned int up23_1 = __shfl_up_sync(0xFFFFFFFF, inc23, 2, 32);
                if (lane_1 >= 2) {
                    inc01 = inc01 + up01_1;
                    inc23 = inc23 + up23_1;
                }
                unsigned int up01_2 = __shfl_up_sync(0xFFFFFFFF, inc01, 4, 32);
                unsigned int up23_2 = __shfl_up_sync(0xFFFFFFFF, inc23, 4, 32);
                if (lane_1 >= 4) {
                    inc01 = inc01 + up01_2;
                    inc23 = inc23 + up23_2;
                }
                unsigned int up01_3 = __shfl_up_sync(0xFFFFFFFF, inc01, 8, 32);
                unsigned int up23_3 = __shfl_up_sync(0xFFFFFFFF, inc23, 8, 32);
                if (lane_1 >= 8) {
                    inc01 = inc01 + up01_3;
                    inc23 = inc23 + up23_3;
                }
                unsigned int up01_4 = __shfl_up_sync(0xFFFFFFFF, inc01, 16, 32);
                unsigned int up23_4 = __shfl_up_sync(0xFFFFFFFF, inc23, 16, 32);
                if (lane_1 >= 16) {
                    inc01 = inc01 + up01_4;
                    inc23 = inc23 + up23_4;
                }
                if (lane_1 == 31) {
                    sCnt[8 + cw] = inc01;
                    sCnt[16 + cw] = inc23;
                }
                asm volatile("barrier.sync 1, 256;" ::: "memory");
                unsigned int base01 = 0;
                unsigned int base23 = 0;
                unsigned int tot01 = 0;
                unsigned int tot23 = 0;
                #pragma unroll
                for (int w8 = 0; w8 < 8; w8++) {
                    unsigned int wa = sCnt[8 + w8];
                    unsigned int wb = sCnt[16 + w8];
                    tot01 = tot01 + wa;
                    tot23 = tot23 + wb;
                    if (w8 < cw) {
                        base01 = base01 + wa;
                        base23 = base23 + wb;
                    }
                }
                unsigned int rb2 = (tot01 & 65535) + (tot01 >> 16);
                unsigned int rb3 = rb2 + (tot23 & 65535);
                nloc = (int)(rb3 + (tot23 >> 16));
                ntiles = (nloc + 64 - 1) / 64;
                unsigned int cur01 = base01 + inc01 - own01 + ((tot01 & 65535) << 16);
                unsigned int cur23 = base23 + inc23 - own23 + rb2 + (rb3 << 16);
                if constexpr (Wide) {
                    // Retain logical positions and masks until all page lookups can issue together.
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        if (Partial && r >= G) continue;
                        unsigned next = ((r < 2 ? cur01 : cur23) >> (16 * (r & 1))) & 65535;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const unsigned mask = (masks[r] >> (4 * j)) & 15;
                            if (mask) sSlot[next++] = (unsigned(pr8[8 * r + j]) << 4) | mask;
                        }
                    }
                } else {
                    #pragma unroll 1
                    for (int c_5 = 0; c_5 < ncand; c_5++) {
                        unsigned int cd2 = sCand[c_5 * 256 + ct];
                        if ((cd2 & 16) != 0) {
                            unsigned int r2 = cd2 >> 5 & 3;
                            unsigned int sh2 = (r2 & 1) << 4;
                            int idx_1 = (int)(((r2 < 2) ? cur01 : cur23) >> sh2 & 65535);
                            if (r2 < 2) {
                                cur01 += 1 << sh2;
                            } else {
                                cur23 += 1 << sh2;
                            }
                            int p3 = (int)(cd2 >> 8 << lgS | (unsigned int)jsplit);
                            int pg3 = 0;
                            if (bt_smem) {
                                pg3 = sBt[p3 >> 6];
                            } else {
                                pg3 = bt[bt_row + (long long)(p3 >> 6)];
                            }
                            sSlot[idx_1] = (unsigned int)pg3 * 64 + (unsigned int)(p3 & 63);
                            sMask[idx_1] = (uint8_t)(cd2 & 15);
                        }
                    }
                }
            }
            if (ct == 0) {
                sCnt[0] = (unsigned int)ntiles;
            }
            asm volatile("barrier.sync 1, 256;" ::: "memory");
            unsigned int slot0 = 0;
            if (nloc > 0) {
                slot0 = sSlot[0];
            }
            auto store_mask = [&](int eb, unsigned sl, unsigned km) {
                unsigned int tbk = (sl & 3) << (unsigned int)(2 * (lane_1 & 15));
                unsigned int tlo;
                asm volatile("redux.sync.or.b32 %0, %1, 0xffffffff;" : "=r"(tlo) : "r"(((lane_1 < 16) ? tbk : 0)));
                unsigned int thi;
                asm volatile("redux.sync.or.b32 %0, %1, 0xffffffff;" : "=r"(thi) : "r"(((lane_1 >= 16) ? tbk : 0)));
                if (lane_1 == 0) {
                    sTok[eb >> 4] = tlo;
                    sTok[(eb >> 4) + 1] = thi;
                }
                #pragma unroll
                for (int row = 0; row < mask_stride / 2; ++row) {
                    const unsigned valid = __ballot_sync(0xffffffff, km & (1u << row));
                    if (lane_1 == 0)
                        sVal[(eb >> 6) * mask_stride + row * 2 + ((eb >> 5) & 1)] = valid;
                }
            };
            if constexpr (Wide) {
                // All warps must finish reading the padding key before sSlot is overwritten.
                constexpr unsigned bits = Full ? 8 : 4;
                constexpr unsigned mask = (1u << bits) - 1;
                slot0 &= ~mask;
                asm volatile("barrier.sync 1, 256;" ::: "memory");
                constexpr int degree = Full ? 4 : 8;
                for (int base = 0; base < ntiles * 64; base += degree * 256) {
                    unsigned entry[degree], page[degree];
                    #pragma unroll
                    for (int j = 0; j < degree; ++j) {
                        const int i = base + j * 256 + ct;
                        entry[j] = i < nloc ? sSlot[i] : slot0;
                    }
                    #pragma unroll
                    for (int j = 0; j < degree; ++j)
                        page[j] = bt[bt_row + (entry[j] >> (bits + 6))];
                    #pragma unroll
                    for (int j = 0; j < degree; ++j) {
                        const int i = base + j * 256 + ct;
                        if (i - lane_1 >= ntiles * 64) continue;
                        const unsigned slot = page[j] * 64 + ((entry[j] >> bits) & 63);
                        sSlot[i] = slot;
                        store_mask(i - lane_1, slot, entry[j] & mask);
                    }
                }
            } else {
                for (int eb = cw * 32; eb < ntiles * 64; eb += 256) {
                    int e = eb + lane_1;
                    unsigned int sl = slot0;
                    unsigned int km = 0;
                    if (e < nloc) {
                        sl = sSlot[e];
                        km = (unsigned int)sMask[e];
                    } else {
                        sSlot[e] = slot0;
                    }
                    store_mask(eb, sl, km);
                }
            }
            asm volatile("barrier.sync 3, 384;" ::: "memory");
            unsigned int tab_lane = sTab_addr + (unsigned int)((lane_1 & 0) * 8);
            int dchunk = ct & 7;
            int dkey = ct >> 3;
            uint8_t* kv_lane = kv + (dchunk * 16);
            uint8_t* kvv_lane = kv + (9216 + dchunk * 16);
            unsigned int dst_lane = (unsigned int)(dkey * 144 + dchunk * 16);
            int schunk = ct & 3;
            int skey = ct >> 2;
            if (0 < ntiles) {
                unsigned int rs = sRaw_addr + (unsigned int)(0 % stages * 24576);
                unsigned int sk_0 = sSlot[0 * 64 + dkey];
                unsigned int off_0 = (sk_0 >> 6) * 144 + (sk_0 & 63);
                unsigned int dst_0 = rs + dst_lane + 0;
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_0), "l"(kv_lane + ((long long)off_0 * 128)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_0 + 10240), "l"(kvv_lane + ((long long)off_0 * 128)));
                unsigned int sk_1 = sSlot[0 * 64 + dkey + 32];
                unsigned int off_1 = (sk_1 >> 6) * 144 + (sk_1 & 63);
                unsigned int dst_1 = rs + dst_lane + 4608;
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_1), "l"(kv_lane + ((long long)off_1 * 128)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_1 + 10240), "l"(kvv_lane + ((long long)off_1 * 128)));
                unsigned int s2 = sSlot[0 * 64 + skey];
                unsigned int qb = (s2 >> 6) * 1152 + (s2 & 60);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(rs + (unsigned int)(19456 + skey * 80 + schunk * 16)), "l"(kv + ((long long)(qb + (unsigned int)(1088 + schunk)) * 16)));
                if (schunk == 0) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(rs + (unsigned int)(9216 + skey * 16)), "l"(kv + ((long long)(qb + (s2 & 3) + 512) * 16)));
                }
                asm volatile(
                    "{\n\t"
                    "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                    "}"
                    :: "r"(raw_full_addr) : "memory");
            }
            if (1 < ntiles) {
                unsigned int rs_1 = sRaw_addr + (unsigned int)(1 % stages * 24576);
                unsigned int sk_2 = sSlot[1 * 64 + dkey];
                unsigned int off_2 = (sk_2 >> 6) * 144 + (sk_2 & 63);
                unsigned int dst_2 = rs_1 + dst_lane + 0;
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_2), "l"(kv_lane + ((long long)off_2 * 128)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_2 + 10240), "l"(kvv_lane + ((long long)off_2 * 128)));
                unsigned int sk_3 = sSlot[1 * 64 + dkey + 32];
                unsigned int off_3 = (sk_3 >> 6) * 144 + (sk_3 & 63);
                unsigned int dst_3 = rs_1 + dst_lane + 4608;
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_3), "l"(kv_lane + ((long long)off_3 * 128)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_3 + 10240), "l"(kvv_lane + ((long long)off_3 * 128)));
                unsigned int s2_1 = sSlot[1 * 64 + skey];
                unsigned int qb_1 = (s2_1 >> 6) * 1152 + (s2_1 & 60);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(rs_1 + (unsigned int)(19456 + skey * 80 + schunk * 16)), "l"(kv + ((long long)(qb_1 + (unsigned int)(1088 + schunk)) * 16)));
                if (schunk == 0) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(rs_1 + (unsigned int)(9216 + skey * 16)), "l"(kv + ((long long)(qb_1 + (s2_1 & 3) + 512) * 16)));
                }
                asm volatile(
                    "{\n\t"
                    "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                    "}"
                    :: "r"(raw_full_addr + 8) : "memory");
            }
            if (2 < ahead && 2 < ntiles) {
                unsigned int rs_2 = sRaw_addr + (unsigned int)(2 % stages * 24576);
                unsigned int sk_4 = sSlot[2 * 64 + dkey];
                unsigned int off_4 = (sk_4 >> 6) * 144 + (sk_4 & 63);
                unsigned int dst_4 = rs_2 + dst_lane + 0;
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_4), "l"(kv_lane + ((long long)off_4 * 128)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_4 + 10240), "l"(kvv_lane + ((long long)off_4 * 128)));
                unsigned int sk_5 = sSlot[2 * 64 + dkey + 32];
                unsigned int off_5 = (sk_5 >> 6) * 144 + (sk_5 & 63);
                unsigned int dst_5 = rs_2 + dst_lane + 4608;
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_5), "l"(kv_lane + ((long long)off_5 * 128)));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_5 + 10240), "l"(kvv_lane + ((long long)off_5 * 128)));
                unsigned int s2_2 = sSlot[2 * 64 + skey];
                unsigned int qb_2 = (s2_2 >> 6) * 1152 + (s2_2 & 60);
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(rs_2 + (unsigned int)(19456 + skey * 80 + schunk * 16)), "l"(kv + ((long long)(qb_2 + (unsigned int)(1088 + schunk)) * 16)));
                if (schunk == 0) {
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(rs_2 + (unsigned int)(9216 + skey * 16)), "l"(kv + ((long long)(qb_2 + (s2_2 & 3) + 512) * 16)));
                }
                asm volatile(
                    "{\n\t"
                    "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                    "}"
                    :: "r"(raw_full_addr + 16) : "memory");
            }
            unsigned int stage_1 = 0;
            unsigned int _phase_empty = 1;
            #pragma unroll 1
            for (int i_1 = 0; i_1 < ntiles; i_1++) {
                if (i_1 + ahead < ntiles) {
                    int _stage_raw_empty = (int)((unsigned int)(i_1 + ahead) % stages);
                    int _parity_raw_empty = (int)((unsigned int)(i_1 + ahead) / stages % 2) ^ 1;
                    mbarrier_wait(raw_empty_addr + (_stage_raw_empty) * 8, _parity_raw_empty);
                    unsigned int rs_3 = sRaw_addr + (unsigned int)((i_1 + ahead) % stages * 24576);
                    unsigned int sk_6 = sSlot[(i_1 + ahead) * 64 + dkey];
                    unsigned int off_6 = (sk_6 >> 6) * 144 + (sk_6 & 63);
                    unsigned int dst_6 = rs_3 + dst_lane + 0;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dst_6), "l"(kv_lane + ((long long)off_6 * 128)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dst_6 + 10240), "l"(kvv_lane + ((long long)off_6 * 128)));
                    unsigned int sk_7 = sSlot[(i_1 + ahead) * 64 + dkey + 32];
                    unsigned int off_7 = (sk_7 >> 6) * 144 + (sk_7 & 63);
                    unsigned int dst_7 = rs_3 + dst_lane + 4608;
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dst_7), "l"(kv_lane + ((long long)off_7 * 128)));
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(dst_7 + 10240), "l"(kvv_lane + ((long long)off_7 * 128)));
                    unsigned int s2_3 = sSlot[(i_1 + ahead) * 64 + skey];
                    unsigned int qb_3 = (s2_3 >> 6) * 1152 + (s2_3 & 60);
                    asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                        :: "r"(rs_3 + (unsigned int)(19456 + skey * 80 + schunk * 16)), "l"(kv + ((long long)(qb_3 + (unsigned int)(1088 + schunk)) * 16)));
                    if (schunk == 0) {
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                            :: "r"(rs_3 + (unsigned int)(9216 + skey * 16)), "l"(kv + ((long long)(qb_3 + (s2_3 & 3) + 512) * 16)));
                    }
                    asm volatile(
                        "{\n\t"
                        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                        "}"
                        :: "r"(raw_full_addr + ((int)((unsigned int)(i_1 + ahead) % stages)) * 8) : "memory");
                }
                int _stage_raw_full = (int)((unsigned int)i_1 % stages);
                int _parity_raw_full = (int)((unsigned int)i_1 / stages % 2);
                mbarrier_wait(raw_full_addr + (_stage_raw_full) * 8, _parity_raw_full);
                mbarrier_wait(empty_addr + (stage_1) * 8, _phase_empty);
                unsigned int rs_4 = sRaw_addr + (unsigned int)(i_1 % stages * 24576);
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
                unsigned int tlo2_0 = tt_0[0];
                unsigned int thi2_0 = tt_0[1];
                unsigned int o0_0 = 0;
                unsigned int o1_0 = 0;
                unsigned int sel = rw[0] & 2004318071;
                unsigned int ws4 = rw[0] << 4;
                uint32_t _prmt_12;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_12) : "r"(tlo2_0), "r"(thi2_0), "r"(sel));
                uint32_t _prmt_13;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_13) : "r"(rw[0]), "r"(ws4));
                o0_0 = _prmt_12 ^ _prmt_13 & 2155905152u;
                uint32_t _prmt_14;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_14) : "r"(tlo2_0), "r"(thi2_0), "r"(sel >> 16));
                uint32_t _prmt_15;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_15) : "r"(rw[0]), "r"(ws4));
                o1_0 = _prmt_14 ^ _prmt_15 & 2155905152u;
                ko[0] = o0_0;
                ko[1] = o1_0;
                unsigned int o0_1 = 0;
                unsigned int o1_1 = 0;
                unsigned int sel_0 = rw[1] & 2004318071;
                unsigned int ws4_0 = rw[1] << 4;
                uint32_t _prmt_16;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_16) : "r"(tlo2_0), "r"(thi2_0), "r"(sel_0));
                uint32_t _prmt_17;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_17) : "r"(rw[1]), "r"(ws4_0));
                o0_1 = _prmt_16 ^ _prmt_17 & 2155905152u;
                uint32_t _prmt_18;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_18) : "r"(tlo2_0), "r"(thi2_0), "r"(sel_0 >> 16));
                uint32_t _prmt_19;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_19) : "r"(rw[1]), "r"(ws4_0));
                o1_1 = _prmt_18 ^ _prmt_19 & 2155905152u;
                ko[2] = o0_1;
                ko[3] = o1_1;
                unsigned int sbyte_1 = scw[0] >> 8 & 255;
                unsigned int tt_1[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&tt_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&tt_1[(0) + 1]))
                    : "r"(tab_lane + sbyte_1 * 8));
                unsigned int tlo2_1 = tt_1[0];
                unsigned int thi2_1 = tt_1[1];
                unsigned int o0_2 = 0;
                unsigned int o1_2 = 0;
                unsigned int sel_1 = rw[2] & 2004318071;
                unsigned int ws4_1 = rw[2] << 4;
                uint32_t _prmt_20;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_20) : "r"(tlo2_1), "r"(thi2_1), "r"(sel_1));
                uint32_t _prmt_21;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_21) : "r"(rw[2]), "r"(ws4_1));
                o0_2 = _prmt_20 ^ _prmt_21 & 2155905152u;
                uint32_t _prmt_22;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_22) : "r"(tlo2_1), "r"(thi2_1), "r"(sel_1 >> 16));
                uint32_t _prmt_23;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_23) : "r"(rw[2]), "r"(ws4_1));
                o1_2 = _prmt_22 ^ _prmt_23 & 2155905152u;
                ko[4] = o0_2;
                ko[5] = o1_2;
                unsigned int o0_3 = 0;
                unsigned int o1_3 = 0;
                unsigned int sel_2 = rw[3] & 2004318071;
                unsigned int ws4_2 = rw[3] << 4;
                uint32_t _prmt_24;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_24) : "r"(tlo2_1), "r"(thi2_1), "r"(sel_2));
                uint32_t _prmt_25;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_25) : "r"(rw[3]), "r"(ws4_2));
                o0_3 = _prmt_24 ^ _prmt_25 & 2155905152u;
                uint32_t _prmt_26;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_26) : "r"(tlo2_1), "r"(thi2_1), "r"(sel_2 >> 16));
                uint32_t _prmt_27;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_27) : "r"(rw[3]), "r"(ws4_2));
                o1_3 = _prmt_26 ^ _prmt_27 & 2155905152u;
                ko[6] = o0_3;
                ko[7] = o1_3;
                unsigned int sbyte_2 = scw[0] >> 16 & 255;
                unsigned int tt_2[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&tt_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&tt_2[(0) + 1]))
                    : "r"(tab_lane + sbyte_2 * 8));
                unsigned int tlo2_2 = tt_2[0];
                unsigned int thi2_2 = tt_2[1];
                unsigned int o0_4 = 0;
                unsigned int o1_4 = 0;
                unsigned int sel_3 = rw[4] & 2004318071;
                unsigned int ws4_3 = rw[4] << 4;
                uint32_t _prmt_28;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_28) : "r"(tlo2_2), "r"(thi2_2), "r"(sel_3));
                uint32_t _prmt_29;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_29) : "r"(rw[4]), "r"(ws4_3));
                o0_4 = _prmt_28 ^ _prmt_29 & 2155905152u;
                uint32_t _prmt_30;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_30) : "r"(tlo2_2), "r"(thi2_2), "r"(sel_3 >> 16));
                uint32_t _prmt_31;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_31) : "r"(rw[4]), "r"(ws4_3));
                o1_4 = _prmt_30 ^ _prmt_31 & 2155905152u;
                ko[8] = o0_4;
                ko[9] = o1_4;
                unsigned int o0_5 = 0;
                unsigned int o1_5 = 0;
                unsigned int sel_4 = rw[5] & 2004318071;
                unsigned int ws4_4 = rw[5] << 4;
                uint32_t _prmt_32;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_32) : "r"(tlo2_2), "r"(thi2_2), "r"(sel_4));
                uint32_t _prmt_33;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_33) : "r"(rw[5]), "r"(ws4_4));
                o0_5 = _prmt_32 ^ _prmt_33 & 2155905152u;
                uint32_t _prmt_34;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_34) : "r"(tlo2_2), "r"(thi2_2), "r"(sel_4 >> 16));
                uint32_t _prmt_35;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_35) : "r"(rw[5]), "r"(ws4_4));
                o1_5 = _prmt_34 ^ _prmt_35 & 2155905152u;
                ko[10] = o0_5;
                ko[11] = o1_5;
                unsigned int sbyte_3 = scw[0] >> 24 & 255;
                unsigned int tt_3[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&tt_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&tt_3[(0) + 1]))
                    : "r"(tab_lane + sbyte_3 * 8));
                unsigned int tlo2_3 = tt_3[0];
                unsigned int thi2_3 = tt_3[1];
                unsigned int o0_6 = 0;
                unsigned int o1_6 = 0;
                unsigned int sel_5 = rw[6] & 2004318071;
                unsigned int ws4_5 = rw[6] << 4;
                uint32_t _prmt_36;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_36) : "r"(tlo2_3), "r"(thi2_3), "r"(sel_5));
                uint32_t _prmt_37;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_37) : "r"(rw[6]), "r"(ws4_5));
                o0_6 = _prmt_36 ^ _prmt_37 & 2155905152u;
                uint32_t _prmt_38;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_38) : "r"(tlo2_3), "r"(thi2_3), "r"(sel_5 >> 16));
                uint32_t _prmt_39;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_39) : "r"(rw[6]), "r"(ws4_5));
                o1_6 = _prmt_38 ^ _prmt_39 & 2155905152u;
                ko[12] = o0_6;
                ko[13] = o1_6;
                unsigned int o0_7 = 0;
                unsigned int o1_7 = 0;
                unsigned int sel_6 = rw[7] & 2004318071;
                unsigned int ws4_6 = rw[7] << 4;
                uint32_t _prmt_40;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_40) : "r"(tlo2_3), "r"(thi2_3), "r"(sel_6));
                uint32_t _prmt_41;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_41) : "r"(rw[7]), "r"(ws4_6));
                o0_7 = _prmt_40 ^ _prmt_41 & 2155905152u;
                uint32_t _prmt_42;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_42) : "r"(tlo2_3), "r"(thi2_3), "r"(sel_6 >> 16));
                uint32_t _prmt_43;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_43) : "r"(rw[7]), "r"(ws4_6));
                o1_7 = _prmt_42 ^ _prmt_43 & 2155905152u;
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
                    : "r"(tab_lane + vsb_0[0] * 8));
                unsigned int vlo_0 = vt2_0[0];
                unsigned int vhi_0 = vt2_0[1];
                unsigned int p0_0 = 0;
                unsigned int p1_0 = 0;
                unsigned int sel_7 = vw_0[0] & 2004318071;
                unsigned int ws4_7 = vw_0[0] << 4;
                uint32_t _prmt_44;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_44) : "r"(vlo_0), "r"(vhi_0), "r"(sel_7));
                uint32_t _prmt_45;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_45) : "r"(vw_0[0]), "r"(ws4_7));
                p0_0 = _prmt_44 ^ _prmt_45 & 2155905152u;
                uint32_t _prmt_46;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_46) : "r"(vlo_0), "r"(vhi_0), "r"(sel_7 >> 16));
                uint32_t _prmt_47;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_47) : "r"(vw_0[0]), "r"(ws4_7));
                p1_0 = _prmt_46 ^ _prmt_47 & 2155905152u;
                xv[0] = p0_0;
                xv[1] = p1_0;
                unsigned int p0_1 = 0;
                unsigned int p1_1 = 0;
                unsigned int sel_8 = vw_0[1] & 2004318071;
                unsigned int ws4_8 = vw_0[1] << 4;
                uint32_t _prmt_48;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_48) : "r"(vlo_0), "r"(vhi_0), "r"(sel_8));
                uint32_t _prmt_49;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_49) : "r"(vw_0[1]), "r"(ws4_8));
                p0_1 = _prmt_48 ^ _prmt_49 & 2155905152u;
                uint32_t _prmt_50;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_50) : "r"(vlo_0), "r"(vhi_0), "r"(sel_8 >> 16));
                uint32_t _prmt_51;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_51) : "r"(vw_0[1]), "r"(ws4_8));
                p1_1 = _prmt_50 ^ _prmt_51 & 2155905152u;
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
                uint32_t _prmt_52;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_52) : "r"(vlo_1), "r"(vhi_1), "r"(sel_9));
                uint32_t _prmt_53;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_53) : "r"(vw_1[0]), "r"(ws4_9));
                p0_2 = _prmt_52 ^ _prmt_53 & 2155905152u;
                uint32_t _prmt_54;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_54) : "r"(vlo_1), "r"(vhi_1), "r"(sel_9 >> 16));
                uint32_t _prmt_55;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_55) : "r"(vw_1[0]), "r"(ws4_9));
                p1_2 = _prmt_54 ^ _prmt_55 & 2155905152u;
                xv[4] = p0_2;
                xv[5] = p1_2;
                unsigned int p0_3 = 0;
                unsigned int p1_3 = 0;
                unsigned int sel_10 = vw_1[1] & 2004318071;
                unsigned int ws4_10 = vw_1[1] << 4;
                uint32_t _prmt_56;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_56) : "r"(vlo_1), "r"(vhi_1), "r"(sel_10));
                uint32_t _prmt_57;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_57) : "r"(vw_1[1]), "r"(ws4_10));
                p0_3 = _prmt_56 ^ _prmt_57 & 2155905152u;
                uint32_t _prmt_58;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_58) : "r"(vlo_1), "r"(vhi_1), "r"(sel_10 >> 16));
                uint32_t _prmt_59;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_59) : "r"(vw_1[1]), "r"(ws4_10));
                p1_3 = _prmt_58 ^ _prmt_59 & 2155905152u;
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
                uint32_t _prmt_60;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_60) : "r"(vlo_2), "r"(vhi_2), "r"(sel_11));
                uint32_t _prmt_61;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_61) : "r"(vw_2[0]), "r"(ws4_11));
                p0_4 = _prmt_60 ^ _prmt_61 & 2155905152u;
                uint32_t _prmt_62;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_62) : "r"(vlo_2), "r"(vhi_2), "r"(sel_11 >> 16));
                uint32_t _prmt_63;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_63) : "r"(vw_2[0]), "r"(ws4_11));
                p1_4 = _prmt_62 ^ _prmt_63 & 2155905152u;
                xv[8] = p0_4;
                xv[9] = p1_4;
                unsigned int p0_5 = 0;
                unsigned int p1_5 = 0;
                unsigned int sel_12 = vw_2[1] & 2004318071;
                unsigned int ws4_12 = vw_2[1] << 4;
                uint32_t _prmt_64;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_64) : "r"(vlo_2), "r"(vhi_2), "r"(sel_12));
                uint32_t _prmt_65;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_65) : "r"(vw_2[1]), "r"(ws4_12));
                p0_5 = _prmt_64 ^ _prmt_65 & 2155905152u;
                uint32_t _prmt_66;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_66) : "r"(vlo_2), "r"(vhi_2), "r"(sel_12 >> 16));
                uint32_t _prmt_67;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_67) : "r"(vw_2[1]), "r"(ws4_12));
                p1_5 = _prmt_66 ^ _prmt_67 & 2155905152u;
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
                uint32_t _prmt_68;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_68) : "r"(vlo_3), "r"(vhi_3), "r"(sel_13));
                uint32_t _prmt_69;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_69) : "r"(vw_3[0]), "r"(ws4_13));
                p0_6 = _prmt_68 ^ _prmt_69 & 2155905152u;
                uint32_t _prmt_70;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_70) : "r"(vlo_3), "r"(vhi_3), "r"(sel_13 >> 16));
                uint32_t _prmt_71;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_71) : "r"(vw_3[0]), "r"(ws4_13));
                p1_6 = _prmt_70 ^ _prmt_71 & 2155905152u;
                xv[12] = p0_6;
                xv[13] = p1_6;
                unsigned int p0_7 = 0;
                unsigned int p1_7 = 0;
                unsigned int sel_14 = vw_3[1] & 2004318071;
                unsigned int ws4_14 = vw_3[1] << 4;
                uint32_t _prmt_72;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_72) : "r"(vlo_3), "r"(vhi_3), "r"(sel_14));
                uint32_t _prmt_73;
                asm("prmt.b32 %0, %1, %2, 0x1504;" : "=r"(_prmt_73) : "r"(vw_3[1]), "r"(ws4_14));
                p0_7 = _prmt_72 ^ _prmt_73 & 2155905152u;
                uint32_t _prmt_74;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(_prmt_74) : "r"(vlo_3), "r"(vhi_3), "r"(sel_14 >> 16));
                uint32_t _prmt_75;
                asm("prmt.b32 %0, %1, %2, 0x3726;" : "=r"(_prmt_75) : "r"(vw_3[1]), "r"(ws4_14));
                p1_7 = _prmt_74 ^ _prmt_75 & 2155905152u;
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
                    uint32_t _prmt_76;
                    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_76) : "r"(x0), "r"(y0));
                    uint32_t _prmt_77;
                    asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_77) : "r"(x0), "r"(y0));
                    uint32_t _prmt_78;
                    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_78) : "r"(x1), "r"(y1));
                    uint32_t _prmt_79;
                    asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_79) : "r"(x1), "r"(y1));
                    uint32_t _stmatrix_addr_80 = static_cast<uint32_t>(vt_addr + (unsigned int)(dq * 512));
                    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                        :: "r"(_stmatrix_addr_80), "r"(*reinterpret_cast<const uint32_t*>(&_prmt_76)), "r"(*reinterpret_cast<const uint32_t*>(&_prmt_77)), "r"(*reinterpret_cast<const uint32_t*>(&_prmt_78)), "r"(*reinterpret_cast<const uint32_t*>(&_prmt_79))
                        : "memory");
                }
                mbarrier_arrive(raw_empty_addr + ((int)((unsigned int)i_1 % stages)) * 8);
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
kernel_kf_cake_group(uint8_t* __restrict__ q, uint8_t* __restrict__ kv, int* __restrict__ pos, int* __restrict__ bt, unsigned int* __restrict__ out, float* __restrict__ ws, unsigned int* __restrict__ cnt, float sc1, float sc2, int rows, int tw, int S, int nh, int G)
{
    sdsa_group_body<false>(q, kv, pos, bt, out, ws, cnt, sc1, sc2, rows, tw, S, nh, G);
}
__global__ __launch_bounds__(384, LAUNCH_MIN_BLOCKS) void
kernel_kf_cake_request(uint8_t* __restrict__ q, uint8_t* __restrict__ kv, int* __restrict__ pos, int* __restrict__ bt, unsigned int* __restrict__ out, float* __restrict__ ws, unsigned int* __restrict__ cnt, float sc1, float sc2, int rows, int tw, int S, int nh, int G)
{
    sdsa_group_body<false, true>(q, kv, pos, bt, out, ws, cnt, sc1, sc2, rows, tw, S, nh, G);
}
} // extern "C"
