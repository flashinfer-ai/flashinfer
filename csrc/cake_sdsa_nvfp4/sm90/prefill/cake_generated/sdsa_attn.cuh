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
#define NUM_K_PIPE_STAGES 5
#define NUM_VS_PIPE_STAGES 5
#define NUM_VT_PIPE_STAGES 4
#define SMEM_KBUF_OFF 1024
#define SMEM_KBUF_STAGE_BYTES 16384
#define SMEM_KBUF_STRIDE 16384
#define SMEM_VTBUF_OFF 82944
#define SMEM_VTBUF_STAGE_BYTES 16384
#define SMEM_VTBUF_STRIDE 16384
#define SMEM_VSBUF_OFF 148480
#define SMEM_VSBUF_STAGE_BYTES 16384
#define SMEM_VSBUF_STRIDE 16384
#define SMEM_TOTAL 230400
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


extern "C" {

__global__ __launch_bounds__(384, LAUNCH_MIN_BLOCKS) void
kernel_kf_cake_sdsa_attn(unsigned int* __restrict__ query, uint8_t* __restrict__ kvws, unsigned int* __restrict__ ul, uint8_t* __restrict__ mb, int* __restrict__ nt_g, unsigned int* __restrict__ out, int rows, int nquads, int Lp, float score_scale, float out_scale)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int mbar_base = smem;
    #define kfull_addr (mbar_base + 0)
    #define kempty_addr (mbar_base + 40)
    #define vload_addr (mbar_base + 80)
    #define vfree_addr (mbar_base + 120)
    #define vtfull_addr (mbar_base + 160)
    #define vtempty_addr (mbar_base + 192)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Kernel setup ops
    uint8_t* kbuf = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int kbuf_addr = smem + 1024;
    uint8_t* vtbuf = reinterpret_cast<uint8_t*>(smem_raw + 82944);
    const int vtbuf_addr = smem + 82944;
    uint8_t* vsbuf = reinterpret_cast<uint8_t*>(smem_raw + 148480);
    const int vsbuf_addr = smem + 148480;

    // Mbarrier init (6 pipeline groups, 0 ordered-sequence groups, 28 barriers)
    // Mbarriers at smem_raw[0..224)

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // --- pipeline 'k_pipe' ---
            // kfull: 5 barriers, init_count=64
            mbarrier_init(smem + 0, 64);
            mbarrier_init(smem + 8, 64);
            mbarrier_init(smem + 16, 64);
            mbarrier_init(smem + 24, 64);
            mbarrier_init(smem + 32, 64);
            // kempty: 5 barriers, init_count=256
            mbarrier_init(smem + 40, 256);
            mbarrier_init(smem + 48, 256);
            mbarrier_init(smem + 56, 256);
            mbarrier_init(smem + 64, 256);
            mbarrier_init(smem + 72, 256);
            // --- pipeline 'vs_pipe' ---
            // vload: 5 barriers, init_count=64
            mbarrier_init(smem + 80, 64);
            mbarrier_init(smem + 88, 64);
            mbarrier_init(smem + 96, 64);
            mbarrier_init(smem + 104, 64);
            mbarrier_init(smem + 112, 64);
            // vfree: 5 barriers, init_count=64
            mbarrier_init(smem + 120, 64);
            mbarrier_init(smem + 128, 64);
            mbarrier_init(smem + 136, 64);
            mbarrier_init(smem + 144, 64);
            mbarrier_init(smem + 152, 64);
            // --- pipeline 'vt_pipe' ---
            // vtfull: 4 barriers, init_count=64
            mbarrier_init(smem + 160, 64);
            mbarrier_init(smem + 168, 64);
            mbarrier_init(smem + 176, 64);
            mbarrier_init(smem + 184, 64);
            // vtempty: 4 barriers, init_count=256
            mbarrier_init(smem + 192, 256);
            mbarrier_init(smem + 200, 256);
            mbarrier_init(smem + 208, 256);
            mbarrier_init(smem + 216, 256);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncthreads();

    // Kernel post-init ops
    if (warp >= 0 && warp <= 3) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 56;");
    }

    // ---- Role: gather ----
    if (warp <= 1) {
        { // gather_main
            asm volatile("griddepcontrol.wait;" ::: "memory");
            int warp_id_in_role = warp - 0;
            int g = warp_id_in_role;
            int c = lane & 15;
            int kq = lane >> 4;
            int gt = g * 32 + lane;
            unsigned int koff[4];
            unsigned int voff[4];
            #pragma unroll
            for (int jj = 0; jj < 4; jj++) {
                int key = g * 32 + 2 * jj + kq;
                koff[jj] = (unsigned int)((c >> 3) * 8192 + key * 128 + ((c & 7 ^ key & 7) << 4));
                voff[jj] = (unsigned int)(key * 256 + ((c ^ (key >> 2 & 1 | key >> 3 & 6)) << 4));
            }
            unsigned int kc = 0;
            unsigned int vc = 0;
            int total = 0;
            #pragma unroll 1
            for (int q = bid; q < nquads; q += num_bids) {
                total = total + nt_g[q];
            }
            int qh = bid;
            int th = 0;
            int nth = 0;
            int nnx = 0;
            if (qh < nquads) {
                nth = nt_g[qh];
            }
            if (qh + num_bids < nquads) {
                nnx = nt_g[qh + num_bids];
            }
            unsigned int ent[4];
            while (th >= nth && qh < nquads) {
                qh = qh + num_bids;
                th = 0;
                nth = nnx;
                nnx = 0;
                if (qh + num_bids < nquads) {
                    nnx = nt_g[qh + num_bids];
                }
            }
            ent[0] = 0;
            if (qh < nquads) {
                ent[0] = ul[(long long)qh * 8320 + (long long)(th * 64 + gt)];
            }
            th = th + 1;
            while (th >= nth && qh < nquads) {
                qh = qh + num_bids;
                th = 0;
                nth = nnx;
                nnx = 0;
                if (qh + num_bids < nquads) {
                    nnx = nt_g[qh + num_bids];
                }
            }
            ent[1] = 0;
            if (qh < nquads) {
                ent[1] = ul[(long long)qh * 8320 + (long long)(th * 64 + gt)];
            }
            th = th + 1;
            while (th >= nth && qh < nquads) {
                qh = qh + num_bids;
                th = 0;
                nth = nnx;
                nnx = 0;
                if (qh + num_bids < nquads) {
                    nnx = nt_g[qh + num_bids];
                }
            }
            ent[2] = 0;
            if (qh < nquads) {
                ent[2] = ul[(long long)qh * 8320 + (long long)(th * 64 + gt)];
            }
            th = th + 1;
            while (th >= nth && qh < nquads) {
                qh = qh + num_bids;
                th = 0;
                nth = nnx;
                nnx = 0;
                if (qh + num_bids < nquads) {
                    nnx = nt_g[qh + num_bids];
                }
            }
            ent[3] = 0;
            if (qh < nquads) {
                ent[3] = ul[(long long)qh * 8320 + (long long)(th * 64 + gt)];
            }
            th = th + 1;
            while (th >= nth && qh < nquads) {
                qh = qh + num_bids;
                th = 0;
                nth = nnx;
                nnx = 0;
                if (qh + num_bids < nquads) {
                    nnx = nt_g[qh + num_bids];
                }
            }
            unsigned int _phase_kempty = 1;
            unsigned int _phase_vfree = 1;
            #pragma unroll 1
            for (int step = 0; step < total; step += 4) {
                if (step < total) {
                    mbarrier_wait(kempty_addr + (kc) * 8, _phase_kempty);
                    mbarrier_wait(vfree_addr + (vc) * 8, _phase_vfree);
                    unsigned int kt_0 = kbuf_addr + kc * 16384;
                    unsigned int vt_0 = vsbuf_addr + vc * 16384;
                    #pragma unroll
                    for (int j_0 = 0; j_0 < 16; j_0++) {
                        unsigned int e_0 = __shfl_sync(0xFFFFFFFF, ent[0], 2 * j_0 + kq);
                        uint8_t* src_0 = kvws + ((long long)e_0 * 512 + (long long)(c * 16));
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                            :: "r"(kt_0 + koff[j_0 & 3] + (unsigned int)((j_0 >> 2) * 1024)), "l"(src_0));
                        unsigned int vo_0 = voff[j_0 & 3];
                        if (j_0 >= 8) {
                            vo_0 = vo_0 ^ 32;
                        }
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                            :: "r"(vt_0 + vo_0 + (unsigned int)((j_0 >> 2) * 2048)), "l"(src_0 + 256));
                    }
                    asm volatile(
                        "{\n\t"
                        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                        "}"
                        :: "r"(kfull_addr + (kc) * 8) : "memory");
                    asm volatile(
                        "{\n\t"
                        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                        "}"
                        :: "r"(vload_addr + (vc) * 8) : "memory");
                    kc += 1;
                    if (kc == 5) { kc = 0; _phase_kempty ^= 1; }
                    vc += 1;
                    if (vc == 5) { vc = 0; _phase_vfree ^= 1; }
                    ent[0] = 0;
                    if (qh < nquads) {
                        ent[0] = ul[(long long)qh * 8320 + (long long)(th * 64 + gt)];
                    }
                    th = th + 1;
                    while (th >= nth && qh < nquads) {
                        qh = qh + num_bids;
                        th = 0;
                        nth = nnx;
                        nnx = 0;
                        if (qh + num_bids < nquads) {
                            nnx = nt_g[qh + num_bids];
                        }
                    }
                }
                if (step + 1 < total) {
                    mbarrier_wait(kempty_addr + (kc) * 8, _phase_kempty);
                    mbarrier_wait(vfree_addr + (vc) * 8, _phase_vfree);
                    unsigned int kt_1 = kbuf_addr + kc * 16384;
                    unsigned int vt_1 = vsbuf_addr + vc * 16384;
                    #pragma unroll
                    for (int j_1 = 0; j_1 < 16; j_1++) {
                        unsigned int e_1 = __shfl_sync(0xFFFFFFFF, ent[1], 2 * j_1 + kq);
                        uint8_t* src_1 = kvws + ((long long)e_1 * 512 + (long long)(c * 16));
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                            :: "r"(kt_1 + koff[j_1 & 3] + (unsigned int)((j_1 >> 2) * 1024)), "l"(src_1));
                        unsigned int vo_1 = voff[j_1 & 3];
                        if (j_1 >= 8) {
                            vo_1 = vo_1 ^ 32;
                        }
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                            :: "r"(vt_1 + vo_1 + (unsigned int)((j_1 >> 2) * 2048)), "l"(src_1 + 256));
                    }
                    asm volatile(
                        "{\n\t"
                        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                        "}"
                        :: "r"(kfull_addr + (kc) * 8) : "memory");
                    asm volatile(
                        "{\n\t"
                        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                        "}"
                        :: "r"(vload_addr + (vc) * 8) : "memory");
                    kc += 1;
                    if (kc == 5) { kc = 0; _phase_kempty ^= 1; }
                    vc += 1;
                    if (vc == 5) { vc = 0; _phase_vfree ^= 1; }
                    ent[1] = 0;
                    if (qh < nquads) {
                        ent[1] = ul[(long long)qh * 8320 + (long long)(th * 64 + gt)];
                    }
                    th = th + 1;
                    while (th >= nth && qh < nquads) {
                        qh = qh + num_bids;
                        th = 0;
                        nth = nnx;
                        nnx = 0;
                        if (qh + num_bids < nquads) {
                            nnx = nt_g[qh + num_bids];
                        }
                    }
                }
                if (step + 2 < total) {
                    mbarrier_wait(kempty_addr + (kc) * 8, _phase_kempty);
                    mbarrier_wait(vfree_addr + (vc) * 8, _phase_vfree);
                    unsigned int kt_2 = kbuf_addr + kc * 16384;
                    unsigned int vt_2 = vsbuf_addr + vc * 16384;
                    #pragma unroll
                    for (int j_2 = 0; j_2 < 16; j_2++) {
                        unsigned int e_2 = __shfl_sync(0xFFFFFFFF, ent[2], 2 * j_2 + kq);
                        uint8_t* src_2 = kvws + ((long long)e_2 * 512 + (long long)(c * 16));
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                            :: "r"(kt_2 + koff[j_2 & 3] + (unsigned int)((j_2 >> 2) * 1024)), "l"(src_2));
                        unsigned int vo_2 = voff[j_2 & 3];
                        if (j_2 >= 8) {
                            vo_2 = vo_2 ^ 32;
                        }
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                            :: "r"(vt_2 + vo_2 + (unsigned int)((j_2 >> 2) * 2048)), "l"(src_2 + 256));
                    }
                    asm volatile(
                        "{\n\t"
                        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                        "}"
                        :: "r"(kfull_addr + (kc) * 8) : "memory");
                    asm volatile(
                        "{\n\t"
                        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                        "}"
                        :: "r"(vload_addr + (vc) * 8) : "memory");
                    kc += 1;
                    if (kc == 5) { kc = 0; _phase_kempty ^= 1; }
                    vc += 1;
                    if (vc == 5) { vc = 0; _phase_vfree ^= 1; }
                    ent[2] = 0;
                    if (qh < nquads) {
                        ent[2] = ul[(long long)qh * 8320 + (long long)(th * 64 + gt)];
                    }
                    th = th + 1;
                    while (th >= nth && qh < nquads) {
                        qh = qh + num_bids;
                        th = 0;
                        nth = nnx;
                        nnx = 0;
                        if (qh + num_bids < nquads) {
                            nnx = nt_g[qh + num_bids];
                        }
                    }
                }
                if (step + 3 < total) {
                    mbarrier_wait(kempty_addr + (kc) * 8, _phase_kempty);
                    mbarrier_wait(vfree_addr + (vc) * 8, _phase_vfree);
                    unsigned int kt_3 = kbuf_addr + kc * 16384;
                    unsigned int vt_3 = vsbuf_addr + vc * 16384;
                    #pragma unroll
                    for (int j_3 = 0; j_3 < 16; j_3++) {
                        unsigned int e_3 = __shfl_sync(0xFFFFFFFF, ent[3], 2 * j_3 + kq);
                        uint8_t* src_3 = kvws + ((long long)e_3 * 512 + (long long)(c * 16));
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                            :: "r"(kt_3 + koff[j_3 & 3] + (unsigned int)((j_3 >> 2) * 1024)), "l"(src_3));
                        unsigned int vo_3 = voff[j_3 & 3];
                        if (j_3 >= 8) {
                            vo_3 = vo_3 ^ 32;
                        }
                        asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                            :: "r"(vt_3 + vo_3 + (unsigned int)((j_3 >> 2) * 2048)), "l"(src_3 + 256));
                    }
                    asm volatile(
                        "{\n\t"
                        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                        "}"
                        :: "r"(kfull_addr + (kc) * 8) : "memory");
                    asm volatile(
                        "{\n\t"
                        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                        "}"
                        :: "r"(vload_addr + (vc) * 8) : "memory");
                    kc += 1;
                    if (kc == 5) { kc = 0; _phase_kempty ^= 1; }
                    vc += 1;
                    if (vc == 5) { vc = 0; _phase_vfree ^= 1; }
                    ent[3] = 0;
                    if (qh < nquads) {
                        ent[3] = ul[(long long)qh * 8320 + (long long)(th * 64 + gt)];
                    }
                    th = th + 1;
                    while (th >= nth && qh < nquads) {
                        qh = qh + num_bids;
                        th = 0;
                        nth = nnx;
                        nnx = 0;
                        if (qh + num_bids < nquads) {
                            nnx = nt_g[qh + num_bids];
                        }
                    }
                }
            }
        }
    }
    // ---- Role: transpose ----
    if (warp >= 2 && warp <= 3) {
        { // transpose_main
            asm volatile("griddepcontrol.wait;" ::: "memory");
            int ttid = tid - 64;
            int kb = ttid & 7;
            int tg = kb >> 1;
            int tu = kb & 1;
            int par = ttid >> 3 & 1;
            int dbase = ttid >> 3 & 7;
            int kbase = 16 * tg + 4 * tu;
            unsigned int sel_a = 21520;
            unsigned int sel_b = 30258;
            if (par != 0) {
                sel_a = 30258;
                sel_b = 21520;
            }
            unsigned int ld_off0 = (unsigned int)(kbase * 256 + ((dbase ^ (kbase >> 2 & 1 | kbase >> 3 & 6)) << 4));
            unsigned int ld_off1 = (unsigned int)(kbase * 256 + ((dbase + 8 ^ (kbase >> 2 & 1 | kbase >> 3 & 6)) << 4));
            unsigned int st_sw[4];
            #pragma unroll
            for (int qq = 0; qq < 4; qq++) {
                st_sw[qq] = (unsigned int)(((tg ^ qq) << 4) + (tu << 3));
            }
            unsigned int pshift = (unsigned int)(par * 64);
            int total_1 = 0;
            #pragma unroll 1
            for (int q_1 = bid; q_1 < nquads; q_1 += num_bids) {
                total_1 = total_1 + nt_g[q_1];
            }
            unsigned int vc_1 = 0;
            unsigned int tc = 0;
            unsigned int w[16];
            unsigned int _phase_vload = 0;
            unsigned int _phase_vtempty = 1;
            #pragma unroll 1
            for (int step_1 = 0; step_1 < total_1; step_1++) {
                mbarrier_wait(vload_addr + (vc_1) * 8, _phase_vload);
                mbarrier_wait(vtempty_addr + (tc) * 8, _phase_vtempty);
                unsigned int src = vsbuf_addr + vc_1 * 16384;
                unsigned int vt = vtbuf_addr + tc * 16384;
                int db_0 = dbase;
                unsigned int ld_off_0 = ld_off0;
                int hh_0 = 0 ^ par;
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[0])), "=r"(*reinterpret_cast<uint32_t*>(&w[(0) + 1]))
                    : "r"(src + ld_off_0 + (unsigned int)(8 * hh_0)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[2])), "=r"(*reinterpret_cast<uint32_t*>(&w[(2) + 1]))
                    : "r"(src + ld_off_0 + (unsigned int)(256 + 8 * hh_0)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[4])), "=r"(*reinterpret_cast<uint32_t*>(&w[(4) + 1]))
                    : "r"(src + ld_off_0 + (unsigned int)(2048 + 8 * hh_0)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[6])), "=r"(*reinterpret_cast<uint32_t*>(&w[(6) + 1]))
                    : "r"(src + ld_off_0 + (unsigned int)(2304 + 8 * hh_0)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[8])), "=r"(*reinterpret_cast<uint32_t*>(&w[(8) + 1]))
                    : "r"(src + ld_off_0 + (unsigned int)(512 + 8 * hh_0)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[10])), "=r"(*reinterpret_cast<uint32_t*>(&w[(10) + 1]))
                    : "r"(src + ld_off_0 + (unsigned int)(768 + 8 * hh_0)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[12])), "=r"(*reinterpret_cast<uint32_t*>(&w[(12) + 1]))
                    : "r"(src + ld_off_0 + (unsigned int)(2560 + 8 * hh_0)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[14])), "=r"(*reinterpret_cast<uint32_t*>(&w[(14) + 1]))
                    : "r"(src + ld_off_0 + (unsigned int)(2816 + 8 * hh_0)));
                unsigned int rowb_0 = vt + (unsigned int)((16 * db_0 + 8 * hh_0) * 64);
                unsigned int base_even_0 = rowb_0 + pshift;
                unsigned int base_odd_0 = rowb_0 - pshift;
                uint32_t t0_0;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t0_0) : "r"(w[0]), "r"(w[2]));
                uint32_t t1_0;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t1_0) : "r"(w[0]), "r"(w[2]));
                uint32_t t2_0;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t2_0) : "r"(w[4]), "r"(w[6]));
                uint32_t t3_0;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t3_0) : "r"(w[4]), "r"(w[6]));
                uint32_t u0_0;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(u0_0) : "r"(w[8]), "r"(w[10]));
                uint32_t u1_0;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(u1_0) : "r"(w[8]), "r"(w[10]));
                uint32_t u2_0;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(u2_0) : "r"(w[12]), "r"(w[14]));
                uint32_t u3_0;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(u3_0) : "r"(w[12]), "r"(w[14]));
                uint32_t lo0_0;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo0_0) : "r"(t0_0), "r"(t2_0), "r"(sel_a));
                uint32_t lo1_0;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo1_0) : "r"(t0_0), "r"(t2_0), "r"(sel_b));
                uint32_t lo2_0;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo2_0) : "r"(t1_0), "r"(t3_0), "r"(sel_a));
                uint32_t lo3_0;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo3_0) : "r"(t1_0), "r"(t3_0), "r"(sel_b));
                uint32_t hi0_0;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi0_0) : "r"(u0_0), "r"(u2_0), "r"(sel_a));
                uint32_t hi1_0;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi1_0) : "r"(u0_0), "r"(u2_0), "r"(sel_b));
                uint32_t hi2_0;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi2_0) : "r"(u1_0), "r"(u3_0), "r"(sel_a));
                uint32_t hi3_0;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi3_0) : "r"(u1_0), "r"(u3_0), "r"(sel_b));
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_even_0 + st_sw[0]), "r"(lo0_0), "r"(hi0_0) : "memory");
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_odd_0 + st_sw[0] + 64), "r"(lo1_0), "r"(hi1_0) : "memory");
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_even_0 + st_sw[1] + 128), "r"(lo2_0), "r"(hi2_0) : "memory");
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_odd_0 + st_sw[1] + 192), "r"(lo3_0), "r"(hi3_0) : "memory");
                uint32_t t0_1;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t0_1) : "r"(w[1]), "r"(w[3]));
                uint32_t t1_1;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t1_1) : "r"(w[1]), "r"(w[3]));
                uint32_t t2_1;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t2_1) : "r"(w[5]), "r"(w[7]));
                uint32_t t3_1;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t3_1) : "r"(w[5]), "r"(w[7]));
                uint32_t u0_1;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(u0_1) : "r"(w[9]), "r"(w[11]));
                uint32_t u1_1;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(u1_1) : "r"(w[9]), "r"(w[11]));
                uint32_t u2_1;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(u2_1) : "r"(w[13]), "r"(w[15]));
                uint32_t u3_1;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(u3_1) : "r"(w[13]), "r"(w[15]));
                uint32_t lo0_1;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo0_1) : "r"(t0_1), "r"(t2_1), "r"(sel_a));
                uint32_t lo1_1;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo1_1) : "r"(t0_1), "r"(t2_1), "r"(sel_b));
                uint32_t lo2_1;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo2_1) : "r"(t1_1), "r"(t3_1), "r"(sel_a));
                uint32_t lo3_1;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo3_1) : "r"(t1_1), "r"(t3_1), "r"(sel_b));
                uint32_t hi0_1;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi0_1) : "r"(u0_1), "r"(u2_1), "r"(sel_a));
                uint32_t hi1_1;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi1_1) : "r"(u0_1), "r"(u2_1), "r"(sel_b));
                uint32_t hi2_1;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi2_1) : "r"(u1_1), "r"(u3_1), "r"(sel_a));
                uint32_t hi3_1;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi3_1) : "r"(u1_1), "r"(u3_1), "r"(sel_b));
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_even_0 + st_sw[2] + 256), "r"(lo0_1), "r"(hi0_1) : "memory");
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_odd_0 + st_sw[2] + 320), "r"(lo1_1), "r"(hi1_1) : "memory");
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_even_0 + st_sw[3] + 384), "r"(lo2_1), "r"(hi2_1) : "memory");
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_odd_0 + st_sw[3] + 448), "r"(lo3_1), "r"(hi3_1) : "memory");
                int hh_1 = 1 ^ par;
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[0])), "=r"(*reinterpret_cast<uint32_t*>(&w[(0) + 1]))
                    : "r"(src + ld_off_0 + (unsigned int)(8 * hh_1)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[2])), "=r"(*reinterpret_cast<uint32_t*>(&w[(2) + 1]))
                    : "r"(src + ld_off_0 + (unsigned int)(256 + 8 * hh_1)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[4])), "=r"(*reinterpret_cast<uint32_t*>(&w[(4) + 1]))
                    : "r"(src + ld_off_0 + (unsigned int)(2048 + 8 * hh_1)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[6])), "=r"(*reinterpret_cast<uint32_t*>(&w[(6) + 1]))
                    : "r"(src + ld_off_0 + (unsigned int)(2304 + 8 * hh_1)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[8])), "=r"(*reinterpret_cast<uint32_t*>(&w[(8) + 1]))
                    : "r"(src + ld_off_0 + (unsigned int)(512 + 8 * hh_1)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[10])), "=r"(*reinterpret_cast<uint32_t*>(&w[(10) + 1]))
                    : "r"(src + ld_off_0 + (unsigned int)(768 + 8 * hh_1)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[12])), "=r"(*reinterpret_cast<uint32_t*>(&w[(12) + 1]))
                    : "r"(src + ld_off_0 + (unsigned int)(2560 + 8 * hh_1)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[14])), "=r"(*reinterpret_cast<uint32_t*>(&w[(14) + 1]))
                    : "r"(src + ld_off_0 + (unsigned int)(2816 + 8 * hh_1)));
                unsigned int rowb_1 = vt + (unsigned int)((16 * db_0 + 8 * hh_1) * 64);
                unsigned int base_even_1 = rowb_1 + pshift;
                unsigned int base_odd_1 = rowb_1 - pshift;
                uint32_t t0_2;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t0_2) : "r"(w[0]), "r"(w[2]));
                uint32_t t1_2;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t1_2) : "r"(w[0]), "r"(w[2]));
                uint32_t t2_2;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t2_2) : "r"(w[4]), "r"(w[6]));
                uint32_t t3_2;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t3_2) : "r"(w[4]), "r"(w[6]));
                uint32_t u0_2;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(u0_2) : "r"(w[8]), "r"(w[10]));
                uint32_t u1_2;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(u1_2) : "r"(w[8]), "r"(w[10]));
                uint32_t u2_2;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(u2_2) : "r"(w[12]), "r"(w[14]));
                uint32_t u3_2;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(u3_2) : "r"(w[12]), "r"(w[14]));
                uint32_t lo0_2;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo0_2) : "r"(t0_2), "r"(t2_2), "r"(sel_a));
                uint32_t lo1_2;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo1_2) : "r"(t0_2), "r"(t2_2), "r"(sel_b));
                uint32_t lo2_2;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo2_2) : "r"(t1_2), "r"(t3_2), "r"(sel_a));
                uint32_t lo3_2;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo3_2) : "r"(t1_2), "r"(t3_2), "r"(sel_b));
                uint32_t hi0_2;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi0_2) : "r"(u0_2), "r"(u2_2), "r"(sel_a));
                uint32_t hi1_2;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi1_2) : "r"(u0_2), "r"(u2_2), "r"(sel_b));
                uint32_t hi2_2;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi2_2) : "r"(u1_2), "r"(u3_2), "r"(sel_a));
                uint32_t hi3_2;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi3_2) : "r"(u1_2), "r"(u3_2), "r"(sel_b));
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_even_1 + st_sw[0]), "r"(lo0_2), "r"(hi0_2) : "memory");
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_odd_1 + st_sw[0] + 64), "r"(lo1_2), "r"(hi1_2) : "memory");
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_even_1 + st_sw[1] + 128), "r"(lo2_2), "r"(hi2_2) : "memory");
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_odd_1 + st_sw[1] + 192), "r"(lo3_2), "r"(hi3_2) : "memory");
                uint32_t t0_3;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t0_3) : "r"(w[1]), "r"(w[3]));
                uint32_t t1_3;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t1_3) : "r"(w[1]), "r"(w[3]));
                uint32_t t2_3;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t2_3) : "r"(w[5]), "r"(w[7]));
                uint32_t t3_3;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t3_3) : "r"(w[5]), "r"(w[7]));
                uint32_t u0_3;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(u0_3) : "r"(w[9]), "r"(w[11]));
                uint32_t u1_3;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(u1_3) : "r"(w[9]), "r"(w[11]));
                uint32_t u2_3;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(u2_3) : "r"(w[13]), "r"(w[15]));
                uint32_t u3_3;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(u3_3) : "r"(w[13]), "r"(w[15]));
                uint32_t lo0_3;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo0_3) : "r"(t0_3), "r"(t2_3), "r"(sel_a));
                uint32_t lo1_3;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo1_3) : "r"(t0_3), "r"(t2_3), "r"(sel_b));
                uint32_t lo2_3;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo2_3) : "r"(t1_3), "r"(t3_3), "r"(sel_a));
                uint32_t lo3_3;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo3_3) : "r"(t1_3), "r"(t3_3), "r"(sel_b));
                uint32_t hi0_3;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi0_3) : "r"(u0_3), "r"(u2_3), "r"(sel_a));
                uint32_t hi1_3;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi1_3) : "r"(u0_3), "r"(u2_3), "r"(sel_b));
                uint32_t hi2_3;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi2_3) : "r"(u1_3), "r"(u3_3), "r"(sel_a));
                uint32_t hi3_3;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi3_3) : "r"(u1_3), "r"(u3_3), "r"(sel_b));
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_even_1 + st_sw[2] + 256), "r"(lo0_3), "r"(hi0_3) : "memory");
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_odd_1 + st_sw[2] + 320), "r"(lo1_3), "r"(hi1_3) : "memory");
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_even_1 + st_sw[3] + 384), "r"(lo2_3), "r"(hi2_3) : "memory");
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_odd_1 + st_sw[3] + 448), "r"(lo3_3), "r"(hi3_3) : "memory");
                int db_1 = dbase + 8;
                unsigned int ld_off_1 = ld_off1;
                int hh_2 = 0 ^ par;
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[0])), "=r"(*reinterpret_cast<uint32_t*>(&w[(0) + 1]))
                    : "r"(src + ld_off_1 + (unsigned int)(8 * hh_2)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[2])), "=r"(*reinterpret_cast<uint32_t*>(&w[(2) + 1]))
                    : "r"(src + ld_off_1 + (unsigned int)(256 + 8 * hh_2)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[4])), "=r"(*reinterpret_cast<uint32_t*>(&w[(4) + 1]))
                    : "r"(src + ld_off_1 + (unsigned int)(2048 + 8 * hh_2)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[6])), "=r"(*reinterpret_cast<uint32_t*>(&w[(6) + 1]))
                    : "r"(src + ld_off_1 + (unsigned int)(2304 + 8 * hh_2)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[8])), "=r"(*reinterpret_cast<uint32_t*>(&w[(8) + 1]))
                    : "r"(src + ld_off_1 + (unsigned int)(512 + 8 * hh_2)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[10])), "=r"(*reinterpret_cast<uint32_t*>(&w[(10) + 1]))
                    : "r"(src + ld_off_1 + (unsigned int)(768 + 8 * hh_2)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[12])), "=r"(*reinterpret_cast<uint32_t*>(&w[(12) + 1]))
                    : "r"(src + ld_off_1 + (unsigned int)(2560 + 8 * hh_2)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[14])), "=r"(*reinterpret_cast<uint32_t*>(&w[(14) + 1]))
                    : "r"(src + ld_off_1 + (unsigned int)(2816 + 8 * hh_2)));
                unsigned int rowb_2 = vt + (unsigned int)((16 * db_1 + 8 * hh_2) * 64);
                unsigned int base_even_2 = rowb_2 + pshift;
                unsigned int base_odd_2 = rowb_2 - pshift;
                uint32_t t0_4;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t0_4) : "r"(w[0]), "r"(w[2]));
                uint32_t t1_4;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t1_4) : "r"(w[0]), "r"(w[2]));
                uint32_t t2_4;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t2_4) : "r"(w[4]), "r"(w[6]));
                uint32_t t3_4;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t3_4) : "r"(w[4]), "r"(w[6]));
                uint32_t u0_4;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(u0_4) : "r"(w[8]), "r"(w[10]));
                uint32_t u1_4;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(u1_4) : "r"(w[8]), "r"(w[10]));
                uint32_t u2_4;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(u2_4) : "r"(w[12]), "r"(w[14]));
                uint32_t u3_4;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(u3_4) : "r"(w[12]), "r"(w[14]));
                uint32_t lo0_4;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo0_4) : "r"(t0_4), "r"(t2_4), "r"(sel_a));
                uint32_t lo1_4;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo1_4) : "r"(t0_4), "r"(t2_4), "r"(sel_b));
                uint32_t lo2_4;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo2_4) : "r"(t1_4), "r"(t3_4), "r"(sel_a));
                uint32_t lo3_4;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo3_4) : "r"(t1_4), "r"(t3_4), "r"(sel_b));
                uint32_t hi0_4;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi0_4) : "r"(u0_4), "r"(u2_4), "r"(sel_a));
                uint32_t hi1_4;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi1_4) : "r"(u0_4), "r"(u2_4), "r"(sel_b));
                uint32_t hi2_4;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi2_4) : "r"(u1_4), "r"(u3_4), "r"(sel_a));
                uint32_t hi3_4;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi3_4) : "r"(u1_4), "r"(u3_4), "r"(sel_b));
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_even_2 + st_sw[0]), "r"(lo0_4), "r"(hi0_4) : "memory");
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_odd_2 + st_sw[0] + 64), "r"(lo1_4), "r"(hi1_4) : "memory");
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_even_2 + st_sw[1] + 128), "r"(lo2_4), "r"(hi2_4) : "memory");
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_odd_2 + st_sw[1] + 192), "r"(lo3_4), "r"(hi3_4) : "memory");
                uint32_t t0_5;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t0_5) : "r"(w[1]), "r"(w[3]));
                uint32_t t1_5;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t1_5) : "r"(w[1]), "r"(w[3]));
                uint32_t t2_5;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t2_5) : "r"(w[5]), "r"(w[7]));
                uint32_t t3_5;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t3_5) : "r"(w[5]), "r"(w[7]));
                uint32_t u0_5;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(u0_5) : "r"(w[9]), "r"(w[11]));
                uint32_t u1_5;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(u1_5) : "r"(w[9]), "r"(w[11]));
                uint32_t u2_5;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(u2_5) : "r"(w[13]), "r"(w[15]));
                uint32_t u3_5;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(u3_5) : "r"(w[13]), "r"(w[15]));
                uint32_t lo0_5;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo0_5) : "r"(t0_5), "r"(t2_5), "r"(sel_a));
                uint32_t lo1_5;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo1_5) : "r"(t0_5), "r"(t2_5), "r"(sel_b));
                uint32_t lo2_5;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo2_5) : "r"(t1_5), "r"(t3_5), "r"(sel_a));
                uint32_t lo3_5;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo3_5) : "r"(t1_5), "r"(t3_5), "r"(sel_b));
                uint32_t hi0_5;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi0_5) : "r"(u0_5), "r"(u2_5), "r"(sel_a));
                uint32_t hi1_5;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi1_5) : "r"(u0_5), "r"(u2_5), "r"(sel_b));
                uint32_t hi2_5;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi2_5) : "r"(u1_5), "r"(u3_5), "r"(sel_a));
                uint32_t hi3_5;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi3_5) : "r"(u1_5), "r"(u3_5), "r"(sel_b));
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_even_2 + st_sw[2] + 256), "r"(lo0_5), "r"(hi0_5) : "memory");
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_odd_2 + st_sw[2] + 320), "r"(lo1_5), "r"(hi1_5) : "memory");
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_even_2 + st_sw[3] + 384), "r"(lo2_5), "r"(hi2_5) : "memory");
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_odd_2 + st_sw[3] + 448), "r"(lo3_5), "r"(hi3_5) : "memory");
                int hh_3 = 1 ^ par;
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[0])), "=r"(*reinterpret_cast<uint32_t*>(&w[(0) + 1]))
                    : "r"(src + ld_off_1 + (unsigned int)(8 * hh_3)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[2])), "=r"(*reinterpret_cast<uint32_t*>(&w[(2) + 1]))
                    : "r"(src + ld_off_1 + (unsigned int)(256 + 8 * hh_3)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[4])), "=r"(*reinterpret_cast<uint32_t*>(&w[(4) + 1]))
                    : "r"(src + ld_off_1 + (unsigned int)(2048 + 8 * hh_3)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[6])), "=r"(*reinterpret_cast<uint32_t*>(&w[(6) + 1]))
                    : "r"(src + ld_off_1 + (unsigned int)(2304 + 8 * hh_3)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[8])), "=r"(*reinterpret_cast<uint32_t*>(&w[(8) + 1]))
                    : "r"(src + ld_off_1 + (unsigned int)(512 + 8 * hh_3)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[10])), "=r"(*reinterpret_cast<uint32_t*>(&w[(10) + 1]))
                    : "r"(src + ld_off_1 + (unsigned int)(768 + 8 * hh_3)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[12])), "=r"(*reinterpret_cast<uint32_t*>(&w[(12) + 1]))
                    : "r"(src + ld_off_1 + (unsigned int)(2560 + 8 * hh_3)));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&w[14])), "=r"(*reinterpret_cast<uint32_t*>(&w[(14) + 1]))
                    : "r"(src + ld_off_1 + (unsigned int)(2816 + 8 * hh_3)));
                unsigned int rowb_3 = vt + (unsigned int)((16 * db_1 + 8 * hh_3) * 64);
                unsigned int base_even_3 = rowb_3 + pshift;
                unsigned int base_odd_3 = rowb_3 - pshift;
                uint32_t t0_6;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t0_6) : "r"(w[0]), "r"(w[2]));
                uint32_t t1_6;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t1_6) : "r"(w[0]), "r"(w[2]));
                uint32_t t2_6;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t2_6) : "r"(w[4]), "r"(w[6]));
                uint32_t t3_6;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t3_6) : "r"(w[4]), "r"(w[6]));
                uint32_t u0_6;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(u0_6) : "r"(w[8]), "r"(w[10]));
                uint32_t u1_6;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(u1_6) : "r"(w[8]), "r"(w[10]));
                uint32_t u2_6;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(u2_6) : "r"(w[12]), "r"(w[14]));
                uint32_t u3_6;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(u3_6) : "r"(w[12]), "r"(w[14]));
                uint32_t lo0_6;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo0_6) : "r"(t0_6), "r"(t2_6), "r"(sel_a));
                uint32_t lo1_6;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo1_6) : "r"(t0_6), "r"(t2_6), "r"(sel_b));
                uint32_t lo2_6;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo2_6) : "r"(t1_6), "r"(t3_6), "r"(sel_a));
                uint32_t lo3_6;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo3_6) : "r"(t1_6), "r"(t3_6), "r"(sel_b));
                uint32_t hi0_6;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi0_6) : "r"(u0_6), "r"(u2_6), "r"(sel_a));
                uint32_t hi1_6;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi1_6) : "r"(u0_6), "r"(u2_6), "r"(sel_b));
                uint32_t hi2_6;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi2_6) : "r"(u1_6), "r"(u3_6), "r"(sel_a));
                uint32_t hi3_6;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi3_6) : "r"(u1_6), "r"(u3_6), "r"(sel_b));
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_even_3 + st_sw[0]), "r"(lo0_6), "r"(hi0_6) : "memory");
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_odd_3 + st_sw[0] + 64), "r"(lo1_6), "r"(hi1_6) : "memory");
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_even_3 + st_sw[1] + 128), "r"(lo2_6), "r"(hi2_6) : "memory");
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_odd_3 + st_sw[1] + 192), "r"(lo3_6), "r"(hi3_6) : "memory");
                uint32_t t0_7;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t0_7) : "r"(w[1]), "r"(w[3]));
                uint32_t t1_7;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t1_7) : "r"(w[1]), "r"(w[3]));
                uint32_t t2_7;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(t2_7) : "r"(w[5]), "r"(w[7]));
                uint32_t t3_7;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(t3_7) : "r"(w[5]), "r"(w[7]));
                uint32_t u0_7;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(u0_7) : "r"(w[9]), "r"(w[11]));
                uint32_t u1_7;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(u1_7) : "r"(w[9]), "r"(w[11]));
                uint32_t u2_7;
                asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(u2_7) : "r"(w[13]), "r"(w[15]));
                uint32_t u3_7;
                asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(u3_7) : "r"(w[13]), "r"(w[15]));
                uint32_t lo0_7;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo0_7) : "r"(t0_7), "r"(t2_7), "r"(sel_a));
                uint32_t lo1_7;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo1_7) : "r"(t0_7), "r"(t2_7), "r"(sel_b));
                uint32_t lo2_7;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo2_7) : "r"(t1_7), "r"(t3_7), "r"(sel_a));
                uint32_t lo3_7;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo3_7) : "r"(t1_7), "r"(t3_7), "r"(sel_b));
                uint32_t hi0_7;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi0_7) : "r"(u0_7), "r"(u2_7), "r"(sel_a));
                uint32_t hi1_7;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi1_7) : "r"(u0_7), "r"(u2_7), "r"(sel_b));
                uint32_t hi2_7;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi2_7) : "r"(u1_7), "r"(u3_7), "r"(sel_a));
                uint32_t hi3_7;
                asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi3_7) : "r"(u1_7), "r"(u3_7), "r"(sel_b));
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_even_3 + st_sw[2] + 256), "r"(lo0_7), "r"(hi0_7) : "memory");
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_odd_3 + st_sw[2] + 320), "r"(lo1_7), "r"(hi1_7) : "memory");
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_even_3 + st_sw[3] + 384), "r"(lo2_7), "r"(hi2_7) : "memory");
                asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(base_odd_3 + st_sw[3] + 448), "r"(lo3_7), "r"(hi3_7) : "memory");
                mbarrier_arrive(vfree_addr + (vc_1) * 8);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbarrier_arrive(vtfull_addr + (tc) * 8);
                vc_1 += 1;
                if (vc_1 == 5) { vc_1 = 0; _phase_vload ^= 1; }
                tc += 1;
                if (tc == 4) { tc = 0; _phase_vtempty ^= 1; }
            }
        }
    }
    // ---- Role: consumer ----
    if (warp >= 4 && warp <= 11) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 224;");
        { // consumer_main
            asm volatile("griddepcontrol.wait;" ::: "memory");
            int qpr = (rows + 4 - 1) / 4;
            int instance_id = (warp - 4) / 4;
            int cl = instance_id;
            int warp_in_wg = warp % 4;
            int w_1 = warp_in_wg;
            int half = w_1 >> 1;
            int r0 = 16 * w_1 + (lane >> 2);
            int head0 = r0 & 31;
            int tq = lane & 3;
            unsigned int qa[32];
            float s[32];
            float o[128];
            unsigned int pa[8];
            unsigned long long k_hi_word = 1073741888;
            unsigned long long v_hi_word = 2147483680;
            unsigned long long k_hi = k_hi_word << 32;
            unsigned long long v_hi = v_hi_word << 32;
            unsigned int kc_1 = 0;
            unsigned int tc_1 = 0;
            if (cl == 1) {
                asm volatile("barrier.arrive 1, 256;" ::: "memory");
            }
            unsigned int _phase_kfull = 0;
            unsigned int _phase_vtfull = 0;
            #pragma unroll 1
            for (int q_2 = bid; q_2 < nquads; q_2 += num_bids) {
                int b = q_2 / qpr;
                int lrow = 4 * (q_2 - b * qpr) + 2 * cl + half;
                bool rowvalid = lrow < rows;
                int grow = b * rows + lrow;
                int qbase = (grow * 32 + head0) * 64 + tq;
                #pragma unroll
                for (int ks = 0; ks < 8; ks++) {
                    if (rowvalid) {
                        qa[4 * ks + 0] = query[qbase + 8 * ks];
                        qa[4 * ks + 1] = query[qbase + 8 * 64 + 8 * ks];
                        qa[4 * ks + 2] = query[qbase + 8 * ks + 4];
                        qa[4 * ks + 3] = query[qbase + 8 * 64 + 8 * ks + 4];
                    } else {
                        qa[4 * ks + 0] = 0;
                        qa[4 * ks + 1] = 0;
                        qa[4 * ks + 2] = 0;
                        qa[4 * ks + 3] = 0;
                    }
                }
                #pragma unroll
                for (int i = 0; i < 128; i++) {
                    o[i] = 0.0f;
                }
                int ntq = nt_g[q_2];
                uint8_t* mbq = mb + ((long long)q_2 * 8320 + (long long)lane);
                unsigned int rowbit = (unsigned int)(2 * cl + half);
                unsigned int pairbits = (unsigned int)(3 << 2 * cl);
                unsigned int e_lo = 0;
                unsigned int e_hi = 0;
                if (ntq > 0) {
                    e_lo = (unsigned int)mbq[0];
                    e_hi = (unsigned int)mbq[32];
                }
                float m0 = -CUDART_INF_F;
                float m1 = -CUDART_INF_F;
                float l0 = 0.0f;
                float l1 = 0.0f;
                #pragma unroll 1
                for (int t = 0; t < ntq; t++) {
                    unsigned int cur_lo = e_lo;
                    unsigned int cur_hi = e_hi;
                    if (t + 1 < ntq) {
                        e_lo = (unsigned int)mbq[(t + 1) * 64];
                        e_hi = (unsigned int)mbq[(t + 1) * 64 + 32];
                    }
                    unsigned int pair_any = __ballot_sync(0xFFFFFFFF, ((cur_lo | cur_hi) & pairbits) != 0);
                    mbarrier_wait(kfull_addr + (kc_1) * 8, _phase_kfull);
                    if (pair_any == 0) {
                        if (cl == 0) {
                            asm volatile("barrier.sync 1, 256;" ::: "memory");
                        } else {
                            asm volatile("barrier.sync 2, 256;" ::: "memory");
                        }
                        if (cl == 0) {
                            asm volatile("barrier.arrive 2, 256;" ::: "memory");
                        } else {
                            asm volatile("barrier.arrive 1, 256;" ::: "memory");
                        }
                        mbarrier_arrive(kempty_addr + (kc_1) * 8);
                        mbarrier_wait(vtfull_addr + (tc_1) * 8, _phase_vtfull);
                        mbarrier_arrive(vtempty_addr + (tc_1) * 8);
                    } else {
                        unsigned int mlo_all = __ballot_sync(0xFFFFFFFF, (cur_lo >> rowbit & 1) != 0);
                        unsigned int mhi_all = __ballot_sync(0xFFFFFFFF, (cur_hi >> rowbit & 1) != 0);
                        unsigned int k_lo = (kbuf_addr >> 4 | 65536) + kc_1 * 1024;
                        if (cl == 0) {
                            asm volatile("barrier.sync 1, 256;" ::: "memory");
                        } else {
                            asm volatile("barrier.sync 2, 256;" ::: "memory");
                        }
                        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
                        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
                            : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3]), "+f"(s[4]), "+f"(s[5]), "+f"(s[6]), "+f"(s[7]), "+f"(s[8]), "+f"(s[9]), "+f"(s[10]), "+f"(s[11]), "+f"(s[12]), "+f"(s[13]), "+f"(s[14]), "+f"(s[15]), "+f"(s[16]), "+f"(s[17]), "+f"(s[18]), "+f"(s[19]), "+f"(s[20]), "+f"(s[21]), "+f"(s[22]), "+f"(s[23]), "+f"(s[24]), "+f"(s[25]), "+f"(s[26]), "+f"(s[27]), "+f"(s[28]), "+f"(s[29]), "+f"(s[30]), "+f"(s[31])
                            : "r"(qa[0]), "r"(qa[1]), "r"(qa[2]), "r"(qa[3]), "l"(k_hi | (unsigned long long)k_lo), "r"(0));
                        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
                            : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3]), "+f"(s[4]), "+f"(s[5]), "+f"(s[6]), "+f"(s[7]), "+f"(s[8]), "+f"(s[9]), "+f"(s[10]), "+f"(s[11]), "+f"(s[12]), "+f"(s[13]), "+f"(s[14]), "+f"(s[15]), "+f"(s[16]), "+f"(s[17]), "+f"(s[18]), "+f"(s[19]), "+f"(s[20]), "+f"(s[21]), "+f"(s[22]), "+f"(s[23]), "+f"(s[24]), "+f"(s[25]), "+f"(s[26]), "+f"(s[27]), "+f"(s[28]), "+f"(s[29]), "+f"(s[30]), "+f"(s[31])
                            : "r"(qa[4]), "r"(qa[5]), "r"(qa[6]), "r"(qa[7]), "l"(k_hi | (unsigned long long)(k_lo + 2)), "r"(1));
                        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
                            : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3]), "+f"(s[4]), "+f"(s[5]), "+f"(s[6]), "+f"(s[7]), "+f"(s[8]), "+f"(s[9]), "+f"(s[10]), "+f"(s[11]), "+f"(s[12]), "+f"(s[13]), "+f"(s[14]), "+f"(s[15]), "+f"(s[16]), "+f"(s[17]), "+f"(s[18]), "+f"(s[19]), "+f"(s[20]), "+f"(s[21]), "+f"(s[22]), "+f"(s[23]), "+f"(s[24]), "+f"(s[25]), "+f"(s[26]), "+f"(s[27]), "+f"(s[28]), "+f"(s[29]), "+f"(s[30]), "+f"(s[31])
                            : "r"(qa[8]), "r"(qa[9]), "r"(qa[10]), "r"(qa[11]), "l"(k_hi | (unsigned long long)(k_lo + 4)), "r"(1));
                        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
                            : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3]), "+f"(s[4]), "+f"(s[5]), "+f"(s[6]), "+f"(s[7]), "+f"(s[8]), "+f"(s[9]), "+f"(s[10]), "+f"(s[11]), "+f"(s[12]), "+f"(s[13]), "+f"(s[14]), "+f"(s[15]), "+f"(s[16]), "+f"(s[17]), "+f"(s[18]), "+f"(s[19]), "+f"(s[20]), "+f"(s[21]), "+f"(s[22]), "+f"(s[23]), "+f"(s[24]), "+f"(s[25]), "+f"(s[26]), "+f"(s[27]), "+f"(s[28]), "+f"(s[29]), "+f"(s[30]), "+f"(s[31])
                            : "r"(qa[12]), "r"(qa[13]), "r"(qa[14]), "r"(qa[15]), "l"(k_hi | (unsigned long long)(k_lo + 6)), "r"(1));
                        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
                            : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3]), "+f"(s[4]), "+f"(s[5]), "+f"(s[6]), "+f"(s[7]), "+f"(s[8]), "+f"(s[9]), "+f"(s[10]), "+f"(s[11]), "+f"(s[12]), "+f"(s[13]), "+f"(s[14]), "+f"(s[15]), "+f"(s[16]), "+f"(s[17]), "+f"(s[18]), "+f"(s[19]), "+f"(s[20]), "+f"(s[21]), "+f"(s[22]), "+f"(s[23]), "+f"(s[24]), "+f"(s[25]), "+f"(s[26]), "+f"(s[27]), "+f"(s[28]), "+f"(s[29]), "+f"(s[30]), "+f"(s[31])
                            : "r"(qa[16]), "r"(qa[17]), "r"(qa[18]), "r"(qa[19]), "l"(k_hi | (unsigned long long)(k_lo + 512)), "r"(1));
                        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
                            : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3]), "+f"(s[4]), "+f"(s[5]), "+f"(s[6]), "+f"(s[7]), "+f"(s[8]), "+f"(s[9]), "+f"(s[10]), "+f"(s[11]), "+f"(s[12]), "+f"(s[13]), "+f"(s[14]), "+f"(s[15]), "+f"(s[16]), "+f"(s[17]), "+f"(s[18]), "+f"(s[19]), "+f"(s[20]), "+f"(s[21]), "+f"(s[22]), "+f"(s[23]), "+f"(s[24]), "+f"(s[25]), "+f"(s[26]), "+f"(s[27]), "+f"(s[28]), "+f"(s[29]), "+f"(s[30]), "+f"(s[31])
                            : "r"(qa[20]), "r"(qa[21]), "r"(qa[22]), "r"(qa[23]), "l"(k_hi | (unsigned long long)(k_lo + 514)), "r"(1));
                        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
                            : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3]), "+f"(s[4]), "+f"(s[5]), "+f"(s[6]), "+f"(s[7]), "+f"(s[8]), "+f"(s[9]), "+f"(s[10]), "+f"(s[11]), "+f"(s[12]), "+f"(s[13]), "+f"(s[14]), "+f"(s[15]), "+f"(s[16]), "+f"(s[17]), "+f"(s[18]), "+f"(s[19]), "+f"(s[20]), "+f"(s[21]), "+f"(s[22]), "+f"(s[23]), "+f"(s[24]), "+f"(s[25]), "+f"(s[26]), "+f"(s[27]), "+f"(s[28]), "+f"(s[29]), "+f"(s[30]), "+f"(s[31])
                            : "r"(qa[24]), "r"(qa[25]), "r"(qa[26]), "r"(qa[27]), "l"(k_hi | (unsigned long long)(k_lo + 516)), "r"(1));
                        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
                            : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3]), "+f"(s[4]), "+f"(s[5]), "+f"(s[6]), "+f"(s[7]), "+f"(s[8]), "+f"(s[9]), "+f"(s[10]), "+f"(s[11]), "+f"(s[12]), "+f"(s[13]), "+f"(s[14]), "+f"(s[15]), "+f"(s[16]), "+f"(s[17]), "+f"(s[18]), "+f"(s[19]), "+f"(s[20]), "+f"(s[21]), "+f"(s[22]), "+f"(s[23]), "+f"(s[24]), "+f"(s[25]), "+f"(s[26]), "+f"(s[27]), "+f"(s[28]), "+f"(s[29]), "+f"(s[30]), "+f"(s[31])
                            : "r"(qa[28]), "r"(qa[29]), "r"(qa[30]), "r"(qa[31]), "l"(k_hi | (unsigned long long)(k_lo + 518)), "r"(1));
                        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
                        if (cl == 0) {
                            asm volatile("barrier.arrive 2, 256;" ::: "memory");
                        } else {
                            asm volatile("barrier.arrive 1, 256;" ::: "memory");
                        }
                        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                        asm volatile("" : "+f"(s[0]) :: "memory");
                        asm volatile("" : "+f"(s[1]) :: "memory");
                        asm volatile("" : "+f"(s[2]) :: "memory");
                        asm volatile("" : "+f"(s[3]) :: "memory");
                        asm volatile("" : "+f"(s[4]) :: "memory");
                        asm volatile("" : "+f"(s[5]) :: "memory");
                        asm volatile("" : "+f"(s[6]) :: "memory");
                        asm volatile("" : "+f"(s[7]) :: "memory");
                        asm volatile("" : "+f"(s[8]) :: "memory");
                        asm volatile("" : "+f"(s[9]) :: "memory");
                        asm volatile("" : "+f"(s[10]) :: "memory");
                        asm volatile("" : "+f"(s[11]) :: "memory");
                        asm volatile("" : "+f"(s[12]) :: "memory");
                        asm volatile("" : "+f"(s[13]) :: "memory");
                        asm volatile("" : "+f"(s[14]) :: "memory");
                        asm volatile("" : "+f"(s[15]) :: "memory");
                        asm volatile("" : "+f"(s[16]) :: "memory");
                        asm volatile("" : "+f"(s[17]) :: "memory");
                        asm volatile("" : "+f"(s[18]) :: "memory");
                        asm volatile("" : "+f"(s[19]) :: "memory");
                        asm volatile("" : "+f"(s[20]) :: "memory");
                        asm volatile("" : "+f"(s[21]) :: "memory");
                        asm volatile("" : "+f"(s[22]) :: "memory");
                        asm volatile("" : "+f"(s[23]) :: "memory");
                        asm volatile("" : "+f"(s[24]) :: "memory");
                        asm volatile("" : "+f"(s[25]) :: "memory");
                        asm volatile("" : "+f"(s[26]) :: "memory");
                        asm volatile("" : "+f"(s[27]) :: "memory");
                        asm volatile("" : "+f"(s[28]) :: "memory");
                        asm volatile("" : "+f"(s[29]) :: "memory");
                        asm volatile("" : "+f"(s[30]) :: "memory");
                        asm volatile("" : "+f"(s[31]) :: "memory");
                        mbarrier_arrive(kempty_addr + (kc_1) * 8);
                        if ((mlo_all & mhi_all) != 4294967295u) {
                            unsigned int mlo = mlo_all >> (unsigned int)(2 * tq);
                            unsigned int mhi = mhi_all >> (unsigned int)(2 * tq);
                            unsigned int mw_0 = mlo;
                            if ((mw_0 & 1) == 0) {
                                s[0] = -CUDART_INF_F;
                                s[2] = -CUDART_INF_F;
                            }
                            unsigned int mw_1 = mlo;
                            if ((mw_1 >> 1 & 1) == 0) {
                                s[1] = -CUDART_INF_F;
                                s[3] = -CUDART_INF_F;
                            }
                            unsigned int mw_2 = mlo;
                            if ((mw_2 >> 8 & 1) == 0) {
                                s[4] = -CUDART_INF_F;
                                s[6] = -CUDART_INF_F;
                            }
                            unsigned int mw_3 = mlo;
                            if ((mw_3 >> 9 & 1) == 0) {
                                s[5] = -CUDART_INF_F;
                                s[7] = -CUDART_INF_F;
                            }
                            unsigned int mw_4 = mlo;
                            if ((mw_4 >> 16 & 1) == 0) {
                                s[8] = -CUDART_INF_F;
                                s[10] = -CUDART_INF_F;
                            }
                            unsigned int mw_5 = mlo;
                            if ((mw_5 >> 17 & 1) == 0) {
                                s[9] = -CUDART_INF_F;
                                s[11] = -CUDART_INF_F;
                            }
                            unsigned int mw_6 = mlo;
                            if ((mw_6 >> 24 & 1) == 0) {
                                s[12] = -CUDART_INF_F;
                                s[14] = -CUDART_INF_F;
                            }
                            unsigned int mw_7 = mlo;
                            if ((mw_7 >> 25 & 1) == 0) {
                                s[13] = -CUDART_INF_F;
                                s[15] = -CUDART_INF_F;
                            }
                            unsigned int mw_8 = mhi;
                            if ((mw_8 & 1) == 0) {
                                s[16] = -CUDART_INF_F;
                                s[18] = -CUDART_INF_F;
                            }
                            unsigned int mw_9 = mhi;
                            if ((mw_9 >> 1 & 1) == 0) {
                                s[17] = -CUDART_INF_F;
                                s[19] = -CUDART_INF_F;
                            }
                            unsigned int mw_10 = mhi;
                            if ((mw_10 >> 8 & 1) == 0) {
                                s[20] = -CUDART_INF_F;
                                s[22] = -CUDART_INF_F;
                            }
                            unsigned int mw_11 = mhi;
                            if ((mw_11 >> 9 & 1) == 0) {
                                s[21] = -CUDART_INF_F;
                                s[23] = -CUDART_INF_F;
                            }
                            unsigned int mw_12 = mhi;
                            if ((mw_12 >> 16 & 1) == 0) {
                                s[24] = -CUDART_INF_F;
                                s[26] = -CUDART_INF_F;
                            }
                            unsigned int mw_13 = mhi;
                            if ((mw_13 >> 17 & 1) == 0) {
                                s[25] = -CUDART_INF_F;
                                s[27] = -CUDART_INF_F;
                            }
                            unsigned int mw_14 = mhi;
                            if ((mw_14 >> 24 & 1) == 0) {
                                s[28] = -CUDART_INF_F;
                                s[30] = -CUDART_INF_F;
                            }
                            unsigned int mw_15 = mhi;
                            if ((mw_15 >> 25 & 1) == 0) {
                                s[29] = -CUDART_INF_F;
                                s[31] = -CUDART_INF_F;
                            }
                        }
                        float mx0 = s[0];
                        float mx1 = s[2];
                        #pragma unroll
                        for (int jj_1 = 0; jj_1 < 8; jj_1++) {
                            mx0 = fmaxf(mx0, fmaxf(s[4 * jj_1], s[4 * jj_1 + 1]));
                            mx1 = fmaxf(mx1, fmaxf(s[4 * jj_1 + 2], s[4 * jj_1 + 3]));
                        }
                        float _shfl_xor_sync_0 = __shfl_xor_sync(0xFFFFFFFF, mx0, 1);
                        mx0 = fmaxf(mx0, _shfl_xor_sync_0);
                        float _shfl_xor_sync_1 = __shfl_xor_sync(0xFFFFFFFF, mx0, 2);
                        mx0 = fmaxf(mx0, _shfl_xor_sync_1);
                        float _shfl_xor_sync_2 = __shfl_xor_sync(0xFFFFFFFF, mx1, 1);
                        mx1 = fmaxf(mx1, _shfl_xor_sync_2);
                        float _shfl_xor_sync_3 = __shfl_xor_sync(0xFFFFFFFF, mx1, 2);
                        mx1 = fmaxf(mx1, _shfl_xor_sync_3);
                        float mn0 = fmaxf(m0, mx0 * score_scale);
                        float mn1 = fmaxf(m1, mx1 * score_scale);
                        float mu0 = mn0;
                        float mu1 = mn1;
                        if (mn0 == -CUDART_INF_F) {
                            mu0 = 0.0f;
                        }
                        if (mn1 == -CUDART_INF_F) {
                            mu1 = 0.0f;
                        }
                        float alpha0 = approx_exp2(m0 - mu0);
                        float alpha1 = approx_exp2(m1 - mu1);
                        m0 = mn0;
                        m1 = mn1;
                        float c0 = 8.807355f - mu0;
                        float c1 = 8.807355f - mu1;
                        float sum0 = 0.0f;
                        float sum1 = 0.0f;
                        #pragma unroll
                        for (int jj_2 = 0; jj_2 < 8; jj_2++) {
                            float _exp2_4 = approx_exp2(__fmaf_rn(s[4 * jj_2], score_scale, c0));
                            s[4 * jj_2] = _exp2_4;
                            float _exp2_5 = approx_exp2(__fmaf_rn(s[4 * jj_2 + 1], score_scale, c0));
                            s[4 * jj_2 + 1] = _exp2_5;
                            float _exp2_6 = approx_exp2(__fmaf_rn(s[4 * jj_2 + 2], score_scale, c1));
                            s[4 * jj_2 + 2] = _exp2_6;
                            float _exp2_7 = approx_exp2(__fmaf_rn(s[4 * jj_2 + 3], score_scale, c1));
                            s[4 * jj_2 + 3] = _exp2_7;
                            sum0 = sum0 + s[4 * jj_2] + s[4 * jj_2 + 1];
                            sum1 = sum1 + s[4 * jj_2 + 2] + s[4 * jj_2 + 3];
                        }
                        l0 = l0 * alpha0 + sum0;
                        l1 = l1 * alpha1 + sum1;
                        uint16_t _cvt_satfinite_e4m3x2_f32_8;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_8) : "f"(s[1]), "f"(s[0]));
                        uint16_t _cvt_satfinite_e4m3x2_f32_9;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_9) : "f"(s[5]), "f"(s[4]));
                        pa[0] = (unsigned int)_cvt_satfinite_e4m3x2_f32_8 | (unsigned int)_cvt_satfinite_e4m3x2_f32_9 << 16;
                        uint16_t _cvt_satfinite_e4m3x2_f32_10;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_10) : "f"(s[3]), "f"(s[2]));
                        uint16_t _cvt_satfinite_e4m3x2_f32_11;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_11) : "f"(s[7]), "f"(s[6]));
                        pa[1] = (unsigned int)_cvt_satfinite_e4m3x2_f32_10 | (unsigned int)_cvt_satfinite_e4m3x2_f32_11 << 16;
                        uint16_t _cvt_satfinite_e4m3x2_f32_12;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_12) : "f"(s[9]), "f"(s[8]));
                        uint16_t _cvt_satfinite_e4m3x2_f32_13;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_13) : "f"(s[13]), "f"(s[12]));
                        pa[2] = (unsigned int)_cvt_satfinite_e4m3x2_f32_12 | (unsigned int)_cvt_satfinite_e4m3x2_f32_13 << 16;
                        uint16_t _cvt_satfinite_e4m3x2_f32_14;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_14) : "f"(s[11]), "f"(s[10]));
                        uint16_t _cvt_satfinite_e4m3x2_f32_15;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_15) : "f"(s[15]), "f"(s[14]));
                        pa[3] = (unsigned int)_cvt_satfinite_e4m3x2_f32_14 | (unsigned int)_cvt_satfinite_e4m3x2_f32_15 << 16;
                        uint16_t _cvt_satfinite_e4m3x2_f32_16;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_16) : "f"(s[17]), "f"(s[16]));
                        uint16_t _cvt_satfinite_e4m3x2_f32_17;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_17) : "f"(s[21]), "f"(s[20]));
                        pa[4] = (unsigned int)_cvt_satfinite_e4m3x2_f32_16 | (unsigned int)_cvt_satfinite_e4m3x2_f32_17 << 16;
                        uint16_t _cvt_satfinite_e4m3x2_f32_18;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_18) : "f"(s[19]), "f"(s[18]));
                        uint16_t _cvt_satfinite_e4m3x2_f32_19;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_19) : "f"(s[23]), "f"(s[22]));
                        pa[5] = (unsigned int)_cvt_satfinite_e4m3x2_f32_18 | (unsigned int)_cvt_satfinite_e4m3x2_f32_19 << 16;
                        uint16_t _cvt_satfinite_e4m3x2_f32_20;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_20) : "f"(s[25]), "f"(s[24]));
                        uint16_t _cvt_satfinite_e4m3x2_f32_21;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_21) : "f"(s[29]), "f"(s[28]));
                        pa[6] = (unsigned int)_cvt_satfinite_e4m3x2_f32_20 | (unsigned int)_cvt_satfinite_e4m3x2_f32_21 << 16;
                        uint16_t _cvt_satfinite_e4m3x2_f32_22;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_22) : "f"(s[27]), "f"(s[26]));
                        uint16_t _cvt_satfinite_e4m3x2_f32_23;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_23) : "f"(s[31]), "f"(s[30]));
                        pa[7] = (unsigned int)_cvt_satfinite_e4m3x2_f32_22 | (unsigned int)_cvt_satfinite_e4m3x2_f32_23 << 16;
                        int _warp_vote_24 = __any_sync(0xFFFFFFFF, alpha0 != 1.0f);
                        if (_warp_vote_24 != 0) {
                            #pragma unroll
                            for (int jj_3 = 0; jj_3 < 32; jj_3++) {
                                o[4 * jj_3] = o[4 * jj_3] * alpha0;
                                o[4 * jj_3 + 1] = o[4 * jj_3 + 1] * alpha0;
                            }
                        }
                        int _warp_vote_25 = __any_sync(0xFFFFFFFF, alpha1 != 1.0f);
                        if (_warp_vote_25 != 0) {
                            #pragma unroll
                            for (int jj_4 = 0; jj_4 < 32; jj_4++) {
                                o[4 * jj_4 + 2] = o[4 * jj_4 + 2] * alpha1;
                                o[4 * jj_4 + 3] = o[4 * jj_4 + 3] * alpha1;
                            }
                        }
                        mbarrier_wait(vtfull_addr + (tc_1) * 8, _phase_vtfull);
                        unsigned int v_lo = (vtbuf_addr >> 4 | 65536) + tc_1 * 1024;
                        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
                        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\nwgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1;\n}\n"
                            : "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3]), "+f"(o[4]), "+f"(o[5]), "+f"(o[6]), "+f"(o[7]), "+f"(o[8]), "+f"(o[9]), "+f"(o[10]), "+f"(o[11]), "+f"(o[12]), "+f"(o[13]), "+f"(o[14]), "+f"(o[15]), "+f"(o[16]), "+f"(o[17]), "+f"(o[18]), "+f"(o[19]), "+f"(o[20]), "+f"(o[21]), "+f"(o[22]), "+f"(o[23]), "+f"(o[24]), "+f"(o[25]), "+f"(o[26]), "+f"(o[27]), "+f"(o[28]), "+f"(o[29]), "+f"(o[30]), "+f"(o[31]), "+f"(o[32]), "+f"(o[33]), "+f"(o[34]), "+f"(o[35]), "+f"(o[36]), "+f"(o[37]), "+f"(o[38]), "+f"(o[39]), "+f"(o[40]), "+f"(o[41]), "+f"(o[42]), "+f"(o[43]), "+f"(o[44]), "+f"(o[45]), "+f"(o[46]), "+f"(o[47]), "+f"(o[48]), "+f"(o[49]), "+f"(o[50]), "+f"(o[51]), "+f"(o[52]), "+f"(o[53]), "+f"(o[54]), "+f"(o[55]), "+f"(o[56]), "+f"(o[57]), "+f"(o[58]), "+f"(o[59]), "+f"(o[60]), "+f"(o[61]), "+f"(o[62]), "+f"(o[63]), "+f"(o[64]), "+f"(o[65]), "+f"(o[66]), "+f"(o[67]), "+f"(o[68]), "+f"(o[69]), "+f"(o[70]), "+f"(o[71]), "+f"(o[72]), "+f"(o[73]), "+f"(o[74]), "+f"(o[75]), "+f"(o[76]), "+f"(o[77]), "+f"(o[78]), "+f"(o[79]), "+f"(o[80]), "+f"(o[81]), "+f"(o[82]), "+f"(o[83]), "+f"(o[84]), "+f"(o[85]), "+f"(o[86]), "+f"(o[87]), "+f"(o[88]), "+f"(o[89]), "+f"(o[90]), "+f"(o[91]), "+f"(o[92]), "+f"(o[93]), "+f"(o[94]), "+f"(o[95]), "+f"(o[96]), "+f"(o[97]), "+f"(o[98]), "+f"(o[99]), "+f"(o[100]), "+f"(o[101]), "+f"(o[102]), "+f"(o[103]), "+f"(o[104]), "+f"(o[105]), "+f"(o[106]), "+f"(o[107]), "+f"(o[108]), "+f"(o[109]), "+f"(o[110]), "+f"(o[111]), "+f"(o[112]), "+f"(o[113]), "+f"(o[114]), "+f"(o[115]), "+f"(o[116]), "+f"(o[117]), "+f"(o[118]), "+f"(o[119]), "+f"(o[120]), "+f"(o[121]), "+f"(o[122]), "+f"(o[123]), "+f"(o[124]), "+f"(o[125]), "+f"(o[126]), "+f"(o[127])
                            : "r"(pa[0]), "r"(pa[1]), "r"(pa[2]), "r"(pa[3]), "l"(v_hi | (unsigned long long)v_lo), "r"(1));
                        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\nwgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1;\n}\n"
                            : "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3]), "+f"(o[4]), "+f"(o[5]), "+f"(o[6]), "+f"(o[7]), "+f"(o[8]), "+f"(o[9]), "+f"(o[10]), "+f"(o[11]), "+f"(o[12]), "+f"(o[13]), "+f"(o[14]), "+f"(o[15]), "+f"(o[16]), "+f"(o[17]), "+f"(o[18]), "+f"(o[19]), "+f"(o[20]), "+f"(o[21]), "+f"(o[22]), "+f"(o[23]), "+f"(o[24]), "+f"(o[25]), "+f"(o[26]), "+f"(o[27]), "+f"(o[28]), "+f"(o[29]), "+f"(o[30]), "+f"(o[31]), "+f"(o[32]), "+f"(o[33]), "+f"(o[34]), "+f"(o[35]), "+f"(o[36]), "+f"(o[37]), "+f"(o[38]), "+f"(o[39]), "+f"(o[40]), "+f"(o[41]), "+f"(o[42]), "+f"(o[43]), "+f"(o[44]), "+f"(o[45]), "+f"(o[46]), "+f"(o[47]), "+f"(o[48]), "+f"(o[49]), "+f"(o[50]), "+f"(o[51]), "+f"(o[52]), "+f"(o[53]), "+f"(o[54]), "+f"(o[55]), "+f"(o[56]), "+f"(o[57]), "+f"(o[58]), "+f"(o[59]), "+f"(o[60]), "+f"(o[61]), "+f"(o[62]), "+f"(o[63]), "+f"(o[64]), "+f"(o[65]), "+f"(o[66]), "+f"(o[67]), "+f"(o[68]), "+f"(o[69]), "+f"(o[70]), "+f"(o[71]), "+f"(o[72]), "+f"(o[73]), "+f"(o[74]), "+f"(o[75]), "+f"(o[76]), "+f"(o[77]), "+f"(o[78]), "+f"(o[79]), "+f"(o[80]), "+f"(o[81]), "+f"(o[82]), "+f"(o[83]), "+f"(o[84]), "+f"(o[85]), "+f"(o[86]), "+f"(o[87]), "+f"(o[88]), "+f"(o[89]), "+f"(o[90]), "+f"(o[91]), "+f"(o[92]), "+f"(o[93]), "+f"(o[94]), "+f"(o[95]), "+f"(o[96]), "+f"(o[97]), "+f"(o[98]), "+f"(o[99]), "+f"(o[100]), "+f"(o[101]), "+f"(o[102]), "+f"(o[103]), "+f"(o[104]), "+f"(o[105]), "+f"(o[106]), "+f"(o[107]), "+f"(o[108]), "+f"(o[109]), "+f"(o[110]), "+f"(o[111]), "+f"(o[112]), "+f"(o[113]), "+f"(o[114]), "+f"(o[115]), "+f"(o[116]), "+f"(o[117]), "+f"(o[118]), "+f"(o[119]), "+f"(o[120]), "+f"(o[121]), "+f"(o[122]), "+f"(o[123]), "+f"(o[124]), "+f"(o[125]), "+f"(o[126]), "+f"(o[127])
                            : "r"(pa[4]), "r"(pa[5]), "r"(pa[6]), "r"(pa[7]), "l"(v_hi | (unsigned long long)(v_lo + 2)), "r"(1));
                        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
                        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                        asm volatile("" : "+f"(o[0]) :: "memory");
                        asm volatile("" : "+f"(o[1]) :: "memory");
                        asm volatile("" : "+f"(o[2]) :: "memory");
                        asm volatile("" : "+f"(o[3]) :: "memory");
                        asm volatile("" : "+f"(o[4]) :: "memory");
                        asm volatile("" : "+f"(o[5]) :: "memory");
                        asm volatile("" : "+f"(o[6]) :: "memory");
                        asm volatile("" : "+f"(o[7]) :: "memory");
                        asm volatile("" : "+f"(o[8]) :: "memory");
                        asm volatile("" : "+f"(o[9]) :: "memory");
                        asm volatile("" : "+f"(o[10]) :: "memory");
                        asm volatile("" : "+f"(o[11]) :: "memory");
                        asm volatile("" : "+f"(o[12]) :: "memory");
                        asm volatile("" : "+f"(o[13]) :: "memory");
                        asm volatile("" : "+f"(o[14]) :: "memory");
                        asm volatile("" : "+f"(o[15]) :: "memory");
                        asm volatile("" : "+f"(o[16]) :: "memory");
                        asm volatile("" : "+f"(o[17]) :: "memory");
                        asm volatile("" : "+f"(o[18]) :: "memory");
                        asm volatile("" : "+f"(o[19]) :: "memory");
                        asm volatile("" : "+f"(o[20]) :: "memory");
                        asm volatile("" : "+f"(o[21]) :: "memory");
                        asm volatile("" : "+f"(o[22]) :: "memory");
                        asm volatile("" : "+f"(o[23]) :: "memory");
                        asm volatile("" : "+f"(o[24]) :: "memory");
                        asm volatile("" : "+f"(o[25]) :: "memory");
                        asm volatile("" : "+f"(o[26]) :: "memory");
                        asm volatile("" : "+f"(o[27]) :: "memory");
                        asm volatile("" : "+f"(o[28]) :: "memory");
                        asm volatile("" : "+f"(o[29]) :: "memory");
                        asm volatile("" : "+f"(o[30]) :: "memory");
                        asm volatile("" : "+f"(o[31]) :: "memory");
                        asm volatile("" : "+f"(o[32]) :: "memory");
                        asm volatile("" : "+f"(o[33]) :: "memory");
                        asm volatile("" : "+f"(o[34]) :: "memory");
                        asm volatile("" : "+f"(o[35]) :: "memory");
                        asm volatile("" : "+f"(o[36]) :: "memory");
                        asm volatile("" : "+f"(o[37]) :: "memory");
                        asm volatile("" : "+f"(o[38]) :: "memory");
                        asm volatile("" : "+f"(o[39]) :: "memory");
                        asm volatile("" : "+f"(o[40]) :: "memory");
                        asm volatile("" : "+f"(o[41]) :: "memory");
                        asm volatile("" : "+f"(o[42]) :: "memory");
                        asm volatile("" : "+f"(o[43]) :: "memory");
                        asm volatile("" : "+f"(o[44]) :: "memory");
                        asm volatile("" : "+f"(o[45]) :: "memory");
                        asm volatile("" : "+f"(o[46]) :: "memory");
                        asm volatile("" : "+f"(o[47]) :: "memory");
                        asm volatile("" : "+f"(o[48]) :: "memory");
                        asm volatile("" : "+f"(o[49]) :: "memory");
                        asm volatile("" : "+f"(o[50]) :: "memory");
                        asm volatile("" : "+f"(o[51]) :: "memory");
                        asm volatile("" : "+f"(o[52]) :: "memory");
                        asm volatile("" : "+f"(o[53]) :: "memory");
                        asm volatile("" : "+f"(o[54]) :: "memory");
                        asm volatile("" : "+f"(o[55]) :: "memory");
                        asm volatile("" : "+f"(o[56]) :: "memory");
                        asm volatile("" : "+f"(o[57]) :: "memory");
                        asm volatile("" : "+f"(o[58]) :: "memory");
                        asm volatile("" : "+f"(o[59]) :: "memory");
                        asm volatile("" : "+f"(o[60]) :: "memory");
                        asm volatile("" : "+f"(o[61]) :: "memory");
                        asm volatile("" : "+f"(o[62]) :: "memory");
                        asm volatile("" : "+f"(o[63]) :: "memory");
                        asm volatile("" : "+f"(o[64]) :: "memory");
                        asm volatile("" : "+f"(o[65]) :: "memory");
                        asm volatile("" : "+f"(o[66]) :: "memory");
                        asm volatile("" : "+f"(o[67]) :: "memory");
                        asm volatile("" : "+f"(o[68]) :: "memory");
                        asm volatile("" : "+f"(o[69]) :: "memory");
                        asm volatile("" : "+f"(o[70]) :: "memory");
                        asm volatile("" : "+f"(o[71]) :: "memory");
                        asm volatile("" : "+f"(o[72]) :: "memory");
                        asm volatile("" : "+f"(o[73]) :: "memory");
                        asm volatile("" : "+f"(o[74]) :: "memory");
                        asm volatile("" : "+f"(o[75]) :: "memory");
                        asm volatile("" : "+f"(o[76]) :: "memory");
                        asm volatile("" : "+f"(o[77]) :: "memory");
                        asm volatile("" : "+f"(o[78]) :: "memory");
                        asm volatile("" : "+f"(o[79]) :: "memory");
                        asm volatile("" : "+f"(o[80]) :: "memory");
                        asm volatile("" : "+f"(o[81]) :: "memory");
                        asm volatile("" : "+f"(o[82]) :: "memory");
                        asm volatile("" : "+f"(o[83]) :: "memory");
                        asm volatile("" : "+f"(o[84]) :: "memory");
                        asm volatile("" : "+f"(o[85]) :: "memory");
                        asm volatile("" : "+f"(o[86]) :: "memory");
                        asm volatile("" : "+f"(o[87]) :: "memory");
                        asm volatile("" : "+f"(o[88]) :: "memory");
                        asm volatile("" : "+f"(o[89]) :: "memory");
                        asm volatile("" : "+f"(o[90]) :: "memory");
                        asm volatile("" : "+f"(o[91]) :: "memory");
                        asm volatile("" : "+f"(o[92]) :: "memory");
                        asm volatile("" : "+f"(o[93]) :: "memory");
                        asm volatile("" : "+f"(o[94]) :: "memory");
                        asm volatile("" : "+f"(o[95]) :: "memory");
                        asm volatile("" : "+f"(o[96]) :: "memory");
                        asm volatile("" : "+f"(o[97]) :: "memory");
                        asm volatile("" : "+f"(o[98]) :: "memory");
                        asm volatile("" : "+f"(o[99]) :: "memory");
                        asm volatile("" : "+f"(o[100]) :: "memory");
                        asm volatile("" : "+f"(o[101]) :: "memory");
                        asm volatile("" : "+f"(o[102]) :: "memory");
                        asm volatile("" : "+f"(o[103]) :: "memory");
                        asm volatile("" : "+f"(o[104]) :: "memory");
                        asm volatile("" : "+f"(o[105]) :: "memory");
                        asm volatile("" : "+f"(o[106]) :: "memory");
                        asm volatile("" : "+f"(o[107]) :: "memory");
                        asm volatile("" : "+f"(o[108]) :: "memory");
                        asm volatile("" : "+f"(o[109]) :: "memory");
                        asm volatile("" : "+f"(o[110]) :: "memory");
                        asm volatile("" : "+f"(o[111]) :: "memory");
                        asm volatile("" : "+f"(o[112]) :: "memory");
                        asm volatile("" : "+f"(o[113]) :: "memory");
                        asm volatile("" : "+f"(o[114]) :: "memory");
                        asm volatile("" : "+f"(o[115]) :: "memory");
                        asm volatile("" : "+f"(o[116]) :: "memory");
                        asm volatile("" : "+f"(o[117]) :: "memory");
                        asm volatile("" : "+f"(o[118]) :: "memory");
                        asm volatile("" : "+f"(o[119]) :: "memory");
                        asm volatile("" : "+f"(o[120]) :: "memory");
                        asm volatile("" : "+f"(o[121]) :: "memory");
                        asm volatile("" : "+f"(o[122]) :: "memory");
                        asm volatile("" : "+f"(o[123]) :: "memory");
                        asm volatile("" : "+f"(o[124]) :: "memory");
                        asm volatile("" : "+f"(o[125]) :: "memory");
                        asm volatile("" : "+f"(o[126]) :: "memory");
                        asm volatile("" : "+f"(o[127]) :: "memory");
                        mbarrier_arrive(vtempty_addr + (tc_1) * 8);
                    }
                    kc_1 += 1;
                    if (kc_1 == 5) { kc_1 = 0; _phase_kfull ^= 1; }
                    tc_1 += 1;
                    if (tc_1 == 4) { tc_1 = 0; _phase_vtfull ^= 1; }
                }
                float _shfl_xor_sync_26 = __shfl_xor_sync(0xFFFFFFFF, l0, 1);
                l0 = l0 + _shfl_xor_sync_26;
                float _shfl_xor_sync_27 = __shfl_xor_sync(0xFFFFFFFF, l0, 2);
                l0 = l0 + _shfl_xor_sync_27;
                float _shfl_xor_sync_28 = __shfl_xor_sync(0xFFFFFFFF, l1, 1);
                l1 = l1 + _shfl_xor_sync_28;
                float _shfl_xor_sync_29 = __shfl_xor_sync(0xFFFFFFFF, l1, 2);
                l1 = l1 + _shfl_xor_sync_29;
                float inv0 = 0.0f;
                float inv1 = 0.0f;
                if (l0 > 0.0f) {
                    inv0 = out_scale / l0;
                }
                if (l1 > 0.0f) {
                    inv1 = out_scale / l1;
                }
                if (rowvalid) {
                    unsigned int ob[64];
                    #pragma unroll
                    for (int jj_5 = 0; jj_5 < 32; jj_5++) {
                        o[4 * jj_5] = o[4 * jj_5] * inv0;
                        o[4 * jj_5 + 1] = o[4 * jj_5 + 1] * inv0;
                        o[4 * jj_5 + 2] = o[4 * jj_5 + 2] * inv1;
                        o[4 * jj_5 + 3] = o[4 * jj_5 + 3] * inv1;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 64; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o[_lp*2 + 0], o[_lp*2+1 + 0]));
                        ob[_lp] = *(uint32_t*)&_bf2;
                    }
                    int obase = (grow * 32 + head0) * 128 + tq;
                    #pragma unroll
                    for (int jj_6 = 0; jj_6 < 32; jj_6++) {
                        out[obase + 4 * jj_6] = ob[2 * jj_6];
                        out[obase + 1024 + 4 * jj_6] = ob[2 * jj_6 + 1];
                    }
                }
            }
            if (cl == 0) {
                asm volatile("barrier.sync 1, 256;" ::: "memory");
            }
        }
    }

    // Cleanup
}

} // extern "C"

