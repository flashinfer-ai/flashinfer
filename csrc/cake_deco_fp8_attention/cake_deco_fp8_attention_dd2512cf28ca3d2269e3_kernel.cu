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
#if defined(__CUDACC_RTC__) || defined(_MSC_VER)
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

#define LAUNCH_MIN_BLOCKS 3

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


__device__ __forceinline__ float approx_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}






__device__ __forceinline__ uint32_t make_warp_uniform(uint32_t val) {
    uint32_t result;
    asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1f, 0xFFFFFFFF;"
        : "=r"(result) : "r"(val));
    return result;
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

__global__ __launch_bounds__(128, LAUNCH_MIN_BLOCKS) void
kernel_cake_deco_fp8_attention_dd2512cf28ca3d2269e3(const __grid_constant__ CUtensorMap Q8, unsigned int* __restrict__ QC8, const __grid_constant__ CUtensorMap K8, const __grid_constant__ CUtensorMap KC8, const __grid_constant__ CUtensorMap VT8, __nv_bfloat16* __restrict__ O, float* __restrict__ q_scale, float* __restrict__ k_scale, float* __restrict__ v_scale, float* __restrict__ v_mean_aux, int* __restrict__ cu_seqlens_q, int* __restrict__ cu_seqlens_kv, int seqlen_q, int seqlen_kv, int num_q_heads, int num_kv_heads, int num_q_blocks, int num_kv_blocks, int is_causal, int is_varlen, int o_stride_b, int o_stride_s, int o_stride_h, float softmax_scale_log2)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int mbar_base = smem;
    #define q_ready_addr (mbar_base + 0)
    #define kv_full_addr (mbar_base + 8)
    #define kc_full_addr (mbar_base + 32)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    uint8_t* q_smem = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int q_smem_addr = smem + 1024;
    uint8_t* k_smem = reinterpret_cast<uint8_t*>(smem_raw + 9216);
    const int kv_smem_addr = smem + 9216;
    uint8_t* kc_smem = reinterpret_cast<uint8_t*>(smem_raw + 58368);
    const int kc_smem_addr = smem + 58368;

    // Mbarrier init (5 barriers at smem_raw[0..40))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // q_ready: 1 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            // kv_full: 3 barriers, init_count=1
            mbarrier_init(smem + 8, 1);
            mbarrier_init(smem + 16, 1);
            mbarrier_init(smem + 24, 1);
            // kc_full: 1 barriers, init_count=1
            mbarrier_init(smem + 32, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncthreads();

    // Kernel post-init ops
    asm volatile("griddepcontrol.wait;" ::: "memory");

    // === Task calls (declaration order) ===
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    int nq_max = ((seqlen_q > 0) ? (seqlen_q + 63) / 64 : 1);
    int qi = bid % nq_max;
    int bh_q = bid / nq_max;
    int batch = bh_q / num_q_heads;
    int h_q = bh_q % num_q_heads;
    int group = num_q_heads / num_kv_heads;
    int h_kv = h_q / group;
    int bh_kv = batch * num_kv_heads + h_kv;
    int q_start = ((is_varlen != 0) ? cu_seqlens_q[batch] : 0);
    int s_q = ((is_varlen != 0) ? cu_seqlens_q[batch + 1] - q_start : seqlen_q);
    int s_kv = ((is_varlen != 0) ? cu_seqlens_kv[batch + 1] - cu_seqlens_kv[batch] : seqlen_kv);
    int q_row_start = qi * 64;
    unsigned int _phase_kv_full = 0;
    unsigned int _phase_kc_full_0 = 0;
    if (q_row_start < s_q) {
        int s_q_pad = num_q_blocks * 128;
        int qbase = bh_q * num_q_blocks;
        int kbase = bh_kv * num_kv_blocks;
        int causal_off = s_kv - s_q;
        int q_tile_end = ((q_row_start + 64 < s_q) ? q_row_start + 64 : s_q);
        int kv_limit = s_kv;
        if (is_causal != 0) {
            int c_lim = q_tile_end + causal_off;
            kv_limit = ((c_lim < s_kv) ? c_lim : s_kv);
        }
        int active_blocks = ((kv_limit > 0) ? (kv_limit + 127) / 128 : 0);
        int lane_q = lane % 4;
        int lane_r = lane / 4;
        int m0_local = warp * 16 + lane_r;
        int row0 = q_row_start + m0_local;
        int row1 = row0 + 8;
        alignas(8) float d_o[64];
        alignas(8) float d_qk[64];
        alignas(8) float d_pv[64];
        alignas(8) unsigned int p8[16];
        alignas(8) float o_tmp[4];
        d_o[0] = 0.0f;
        d_o[1] = 0.0f;
        d_o[2] = 0.0f;
        d_o[3] = 0.0f;
        d_o[4] = 0.0f;
        d_o[5] = 0.0f;
        d_o[6] = 0.0f;
        d_o[7] = 0.0f;
        d_o[8] = 0.0f;
        d_o[9] = 0.0f;
        d_o[10] = 0.0f;
        d_o[11] = 0.0f;
        d_o[12] = 0.0f;
        d_o[13] = 0.0f;
        d_o[14] = 0.0f;
        d_o[15] = 0.0f;
        d_o[16] = 0.0f;
        d_o[17] = 0.0f;
        d_o[18] = 0.0f;
        d_o[19] = 0.0f;
        d_o[20] = 0.0f;
        d_o[21] = 0.0f;
        d_o[22] = 0.0f;
        d_o[23] = 0.0f;
        d_o[24] = 0.0f;
        d_o[25] = 0.0f;
        d_o[26] = 0.0f;
        d_o[27] = 0.0f;
        d_o[28] = 0.0f;
        d_o[29] = 0.0f;
        d_o[30] = 0.0f;
        d_o[31] = 0.0f;
        d_o[32] = 0.0f;
        d_o[33] = 0.0f;
        d_o[34] = 0.0f;
        d_o[35] = 0.0f;
        d_o[36] = 0.0f;
        d_o[37] = 0.0f;
        d_o[38] = 0.0f;
        d_o[39] = 0.0f;
        d_o[40] = 0.0f;
        d_o[41] = 0.0f;
        d_o[42] = 0.0f;
        d_o[43] = 0.0f;
        d_o[44] = 0.0f;
        d_o[45] = 0.0f;
        d_o[46] = 0.0f;
        d_o[47] = 0.0f;
        d_o[48] = 0.0f;
        d_o[49] = 0.0f;
        d_o[50] = 0.0f;
        d_o[51] = 0.0f;
        d_o[52] = 0.0f;
        d_o[53] = 0.0f;
        d_o[54] = 0.0f;
        d_o[55] = 0.0f;
        d_o[56] = 0.0f;
        d_o[57] = 0.0f;
        d_o[58] = 0.0f;
        d_o[59] = 0.0f;
        d_o[60] = 0.0f;
        d_o[61] = 0.0f;
        d_o[62] = 0.0f;
        d_o[63] = 0.0f;
        float row_max0 = -CUDART_INF_F;
        float row_max1 = -CUDART_INF_F;
        float row_sum0 = 0.0f;
        float row_sum1 = 0.0f;
        if (active_blocks > 0) {
            if (warp == 0) {
                if (elect_sync()) {
                    int q_tma_row = ((0) ? qi / 2 * 64 : q_row_start);
                    mbarrier_arrive_expect_tx(q_ready_addr, 8192);
                    asm volatile(
                        "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                        :: "r"(q_smem_addr), "l"((&Q8)), "r"(0), "r"(q_tma_row), "r"(bh_q),
                           "r"(q_ready_addr), "l"(0x12F0000000000000ULL) : "memory");
                    mbarrier_arrive_expect_tx(kv_full_addr, 16384);
                    asm volatile(
                        "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                        :: "r"(kv_smem_addr), "l"((&K8)), "r"(0), "r"(0), "r"(bh_kv),
                           "r"(kv_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    mbarrier_arrive_expect_tx(kv_full_addr + 8, 16384);
                    asm volatile(
                        "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                        :: "r"(kv_smem_addr + 16384), "l"((&VT8)), "r"(0), "r"(0), "r"(bh_kv),
                           "r"(kv_full_addr + 8), "l"(0x14F0000000000000ULL) : "memory");
                    if (active_blocks > 1) {
                        int k1_tma_row = 128;
                        mbarrier_arrive_expect_tx(kv_full_addr + 16, 16384);
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(kv_smem_addr + 32768), "l"((&K8)), "r"(0), "r"(k1_tma_row), "r"(bh_kv),
                               "r"(kv_full_addr + 16), "l"(0x14F0000000000000ULL) : "memory");
                    }
                    mbarrier_arrive_expect_tx(kc_full_addr, 16384);
                    asm volatile(
                        "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                        :: "r"(kc_smem_addr), "l"((&KC8)), "r"(0), "r"(0), "r"(bh_kv),
                           "r"(kc_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                }
            }
            float sq = q_scale[qbase + qi / 2];
            float cq = softmax_scale_log2 * sq;
            alignas(8) unsigned int qc_frag[8];
            int qc_row0_off = (bh_q * s_q_pad + row0) * 16 + lane_q;
            int qc_row1_off = (bh_q * s_q_pad + row1) * 16 + lane_q;
            qc_frag[0] = QC8[qc_row0_off];
            qc_frag[1] = QC8[qc_row1_off];
            qc_frag[2] = QC8[qc_row0_off + 4];
            qc_frag[3] = QC8[qc_row1_off + 4];
            qc_frag[4] = QC8[qc_row0_off + 8];
            qc_frag[5] = QC8[qc_row1_off + 8];
            qc_frag[6] = QC8[qc_row0_off + 8 + 4];
            qc_frag[7] = QC8[qc_row1_off + 8 + 4];
            mbarrier_wait(q_ready_addr, 0);
            uint64_t _wgmma_desc_0 = (((uint64_t)(((q_smem_addr)) >> 4) & 0x3FFFULL) | ((uint64_t)(0) << 16) | ((uint64_t)(64) << 32) | (1ULL << 62));
            uint64_t wgmma_aq = ((uint64_t)make_warp_uniform((uint32_t)(_wgmma_desc_0 >> 32)) << 32) | (uint64_t)make_warp_uniform((uint32_t)_wgmma_desc_0);
            int kv_cur = 0;
            #pragma unroll 1
            for (int kt = 0; kt < active_blocks; kt++) {
                float c_tile = cq * k_scale[kbase + kt];
                mbarrier_wait(kv_full_addr + (kv_cur) * 8, _phase_kv_full);
                if ((kt & 1) == 0) {
                    mbarrier_wait(kc_full_addr, _phase_kc_full_0);
                }
                asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
                uint64_t _wgmma_desc_1 = (((uint64_t)(((kv_smem_addr + (unsigned int)(kv_cur * 16384))) >> 4) & 0x3FFFULL) | ((uint64_t)(0) << 16) | ((uint64_t)(64) << 32) | (1ULL << 62));
                uint64_t wgmma_bk = ((uint64_t)make_warp_uniform((uint32_t)(_wgmma_desc_1 >> 32)) << 32) | (uint64_t)make_warp_uniform((uint32_t)_wgmma_desc_1);
                asm volatile("{\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 0, 1, 1;\n}\n"
                    : "+f"(d_qk[0]), "+f"(d_qk[1]), "+f"(d_qk[2]), "+f"(d_qk[3]), "+f"(d_qk[4]), "+f"(d_qk[5]), "+f"(d_qk[6]), "+f"(d_qk[7]), "+f"(d_qk[8]), "+f"(d_qk[9]), "+f"(d_qk[10]), "+f"(d_qk[11]), "+f"(d_qk[12]), "+f"(d_qk[13]), "+f"(d_qk[14]), "+f"(d_qk[15]), "+f"(d_qk[16]), "+f"(d_qk[17]), "+f"(d_qk[18]), "+f"(d_qk[19]), "+f"(d_qk[20]), "+f"(d_qk[21]), "+f"(d_qk[22]), "+f"(d_qk[23]), "+f"(d_qk[24]), "+f"(d_qk[25]), "+f"(d_qk[26]), "+f"(d_qk[27]), "+f"(d_qk[28]), "+f"(d_qk[29]), "+f"(d_qk[30]), "+f"(d_qk[31]), "+f"(d_qk[32]), "+f"(d_qk[33]), "+f"(d_qk[34]), "+f"(d_qk[35]), "+f"(d_qk[36]), "+f"(d_qk[37]), "+f"(d_qk[38]), "+f"(d_qk[39]), "+f"(d_qk[40]), "+f"(d_qk[41]), "+f"(d_qk[42]), "+f"(d_qk[43]), "+f"(d_qk[44]), "+f"(d_qk[45]), "+f"(d_qk[46]), "+f"(d_qk[47]), "+f"(d_qk[48]), "+f"(d_qk[49]), "+f"(d_qk[50]), "+f"(d_qk[51]), "+f"(d_qk[52]), "+f"(d_qk[53]), "+f"(d_qk[54]), "+f"(d_qk[55]), "+f"(d_qk[56]), "+f"(d_qk[57]), "+f"(d_qk[58]), "+f"(d_qk[59]), "+f"(d_qk[60]), "+f"(d_qk[61]), "+f"(d_qk[62]), "+f"(d_qk[63])
                    : "l"(wgmma_aq), "l"(wgmma_bk)
                    : "memory");
                asm volatile("{\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 1, 1, 1;\n}\n"
                    : "+f"(d_qk[0]), "+f"(d_qk[1]), "+f"(d_qk[2]), "+f"(d_qk[3]), "+f"(d_qk[4]), "+f"(d_qk[5]), "+f"(d_qk[6]), "+f"(d_qk[7]), "+f"(d_qk[8]), "+f"(d_qk[9]), "+f"(d_qk[10]), "+f"(d_qk[11]), "+f"(d_qk[12]), "+f"(d_qk[13]), "+f"(d_qk[14]), "+f"(d_qk[15]), "+f"(d_qk[16]), "+f"(d_qk[17]), "+f"(d_qk[18]), "+f"(d_qk[19]), "+f"(d_qk[20]), "+f"(d_qk[21]), "+f"(d_qk[22]), "+f"(d_qk[23]), "+f"(d_qk[24]), "+f"(d_qk[25]), "+f"(d_qk[26]), "+f"(d_qk[27]), "+f"(d_qk[28]), "+f"(d_qk[29]), "+f"(d_qk[30]), "+f"(d_qk[31]), "+f"(d_qk[32]), "+f"(d_qk[33]), "+f"(d_qk[34]), "+f"(d_qk[35]), "+f"(d_qk[36]), "+f"(d_qk[37]), "+f"(d_qk[38]), "+f"(d_qk[39]), "+f"(d_qk[40]), "+f"(d_qk[41]), "+f"(d_qk[42]), "+f"(d_qk[43]), "+f"(d_qk[44]), "+f"(d_qk[45]), "+f"(d_qk[46]), "+f"(d_qk[47]), "+f"(d_qk[48]), "+f"(d_qk[49]), "+f"(d_qk[50]), "+f"(d_qk[51]), "+f"(d_qk[52]), "+f"(d_qk[53]), "+f"(d_qk[54]), "+f"(d_qk[55]), "+f"(d_qk[56]), "+f"(d_qk[57]), "+f"(d_qk[58]), "+f"(d_qk[59]), "+f"(d_qk[60]), "+f"(d_qk[61]), "+f"(d_qk[62]), "+f"(d_qk[63])
                    : "l"(wgmma_aq + 2ull), "l"(wgmma_bk + 2ull)
                    : "memory");
                asm volatile("{\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 1, 1, 1;\n}\n"
                    : "+f"(d_qk[0]), "+f"(d_qk[1]), "+f"(d_qk[2]), "+f"(d_qk[3]), "+f"(d_qk[4]), "+f"(d_qk[5]), "+f"(d_qk[6]), "+f"(d_qk[7]), "+f"(d_qk[8]), "+f"(d_qk[9]), "+f"(d_qk[10]), "+f"(d_qk[11]), "+f"(d_qk[12]), "+f"(d_qk[13]), "+f"(d_qk[14]), "+f"(d_qk[15]), "+f"(d_qk[16]), "+f"(d_qk[17]), "+f"(d_qk[18]), "+f"(d_qk[19]), "+f"(d_qk[20]), "+f"(d_qk[21]), "+f"(d_qk[22]), "+f"(d_qk[23]), "+f"(d_qk[24]), "+f"(d_qk[25]), "+f"(d_qk[26]), "+f"(d_qk[27]), "+f"(d_qk[28]), "+f"(d_qk[29]), "+f"(d_qk[30]), "+f"(d_qk[31]), "+f"(d_qk[32]), "+f"(d_qk[33]), "+f"(d_qk[34]), "+f"(d_qk[35]), "+f"(d_qk[36]), "+f"(d_qk[37]), "+f"(d_qk[38]), "+f"(d_qk[39]), "+f"(d_qk[40]), "+f"(d_qk[41]), "+f"(d_qk[42]), "+f"(d_qk[43]), "+f"(d_qk[44]), "+f"(d_qk[45]), "+f"(d_qk[46]), "+f"(d_qk[47]), "+f"(d_qk[48]), "+f"(d_qk[49]), "+f"(d_qk[50]), "+f"(d_qk[51]), "+f"(d_qk[52]), "+f"(d_qk[53]), "+f"(d_qk[54]), "+f"(d_qk[55]), "+f"(d_qk[56]), "+f"(d_qk[57]), "+f"(d_qk[58]), "+f"(d_qk[59]), "+f"(d_qk[60]), "+f"(d_qk[61]), "+f"(d_qk[62]), "+f"(d_qk[63])
                    : "l"(wgmma_aq + 4ull), "l"(wgmma_bk + 4ull)
                    : "memory");
                asm volatile("{\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 1, 1, 1;\n}\n"
                    : "+f"(d_qk[0]), "+f"(d_qk[1]), "+f"(d_qk[2]), "+f"(d_qk[3]), "+f"(d_qk[4]), "+f"(d_qk[5]), "+f"(d_qk[6]), "+f"(d_qk[7]), "+f"(d_qk[8]), "+f"(d_qk[9]), "+f"(d_qk[10]), "+f"(d_qk[11]), "+f"(d_qk[12]), "+f"(d_qk[13]), "+f"(d_qk[14]), "+f"(d_qk[15]), "+f"(d_qk[16]), "+f"(d_qk[17]), "+f"(d_qk[18]), "+f"(d_qk[19]), "+f"(d_qk[20]), "+f"(d_qk[21]), "+f"(d_qk[22]), "+f"(d_qk[23]), "+f"(d_qk[24]), "+f"(d_qk[25]), "+f"(d_qk[26]), "+f"(d_qk[27]), "+f"(d_qk[28]), "+f"(d_qk[29]), "+f"(d_qk[30]), "+f"(d_qk[31]), "+f"(d_qk[32]), "+f"(d_qk[33]), "+f"(d_qk[34]), "+f"(d_qk[35]), "+f"(d_qk[36]), "+f"(d_qk[37]), "+f"(d_qk[38]), "+f"(d_qk[39]), "+f"(d_qk[40]), "+f"(d_qk[41]), "+f"(d_qk[42]), "+f"(d_qk[43]), "+f"(d_qk[44]), "+f"(d_qk[45]), "+f"(d_qk[46]), "+f"(d_qk[47]), "+f"(d_qk[48]), "+f"(d_qk[49]), "+f"(d_qk[50]), "+f"(d_qk[51]), "+f"(d_qk[52]), "+f"(d_qk[53]), "+f"(d_qk[54]), "+f"(d_qk[55]), "+f"(d_qk[56]), "+f"(d_qk[57]), "+f"(d_qk[58]), "+f"(d_qk[59]), "+f"(d_qk[60]), "+f"(d_qk[61]), "+f"(d_qk[62]), "+f"(d_qk[63])
                    : "l"(wgmma_aq + 6ull), "l"(wgmma_bk + 6ull)
                    : "memory");
                uint64_t _wgmma_desc_2 = (((uint64_t)(((kc_smem_addr)) >> 4) & 0x3FFFULL) | ((uint64_t)(0) << 16) | ((uint64_t)(64) << 32) | (1ULL << 62));
                uint64_t wgmma_bc = ((uint64_t)make_warp_uniform((uint32_t)(_wgmma_desc_2 >> 32)) << 32) | (uint64_t)make_warp_uniform((uint32_t)_wgmma_desc_2);
                int sub = kt & 1;
                if (sub == 0) {
                    asm volatile("{\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, 1, 1, 1;\n}\n"
                        : "+f"(d_qk[0]), "+f"(d_qk[1]), "+f"(d_qk[2]), "+f"(d_qk[3]), "+f"(d_qk[4]), "+f"(d_qk[5]), "+f"(d_qk[6]), "+f"(d_qk[7]), "+f"(d_qk[8]), "+f"(d_qk[9]), "+f"(d_qk[10]), "+f"(d_qk[11]), "+f"(d_qk[12]), "+f"(d_qk[13]), "+f"(d_qk[14]), "+f"(d_qk[15]), "+f"(d_qk[16]), "+f"(d_qk[17]), "+f"(d_qk[18]), "+f"(d_qk[19]), "+f"(d_qk[20]), "+f"(d_qk[21]), "+f"(d_qk[22]), "+f"(d_qk[23]), "+f"(d_qk[24]), "+f"(d_qk[25]), "+f"(d_qk[26]), "+f"(d_qk[27]), "+f"(d_qk[28]), "+f"(d_qk[29]), "+f"(d_qk[30]), "+f"(d_qk[31]), "+f"(d_qk[32]), "+f"(d_qk[33]), "+f"(d_qk[34]), "+f"(d_qk[35]), "+f"(d_qk[36]), "+f"(d_qk[37]), "+f"(d_qk[38]), "+f"(d_qk[39]), "+f"(d_qk[40]), "+f"(d_qk[41]), "+f"(d_qk[42]), "+f"(d_qk[43]), "+f"(d_qk[44]), "+f"(d_qk[45]), "+f"(d_qk[46]), "+f"(d_qk[47]), "+f"(d_qk[48]), "+f"(d_qk[49]), "+f"(d_qk[50]), "+f"(d_qk[51]), "+f"(d_qk[52]), "+f"(d_qk[53]), "+f"(d_qk[54]), "+f"(d_qk[55]), "+f"(d_qk[56]), "+f"(d_qk[57]), "+f"(d_qk[58]), "+f"(d_qk[59]), "+f"(d_qk[60]), "+f"(d_qk[61]), "+f"(d_qk[62]), "+f"(d_qk[63])
                        : "r"(qc_frag[0]), "r"(qc_frag[1]), "r"(qc_frag[2]), "r"(qc_frag[3]), "l"(wgmma_bc)
                        : "memory");
                    asm volatile("{\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, 1, 1, 1;\n}\n"
                        : "+f"(d_qk[0]), "+f"(d_qk[1]), "+f"(d_qk[2]), "+f"(d_qk[3]), "+f"(d_qk[4]), "+f"(d_qk[5]), "+f"(d_qk[6]), "+f"(d_qk[7]), "+f"(d_qk[8]), "+f"(d_qk[9]), "+f"(d_qk[10]), "+f"(d_qk[11]), "+f"(d_qk[12]), "+f"(d_qk[13]), "+f"(d_qk[14]), "+f"(d_qk[15]), "+f"(d_qk[16]), "+f"(d_qk[17]), "+f"(d_qk[18]), "+f"(d_qk[19]), "+f"(d_qk[20]), "+f"(d_qk[21]), "+f"(d_qk[22]), "+f"(d_qk[23]), "+f"(d_qk[24]), "+f"(d_qk[25]), "+f"(d_qk[26]), "+f"(d_qk[27]), "+f"(d_qk[28]), "+f"(d_qk[29]), "+f"(d_qk[30]), "+f"(d_qk[31]), "+f"(d_qk[32]), "+f"(d_qk[33]), "+f"(d_qk[34]), "+f"(d_qk[35]), "+f"(d_qk[36]), "+f"(d_qk[37]), "+f"(d_qk[38]), "+f"(d_qk[39]), "+f"(d_qk[40]), "+f"(d_qk[41]), "+f"(d_qk[42]), "+f"(d_qk[43]), "+f"(d_qk[44]), "+f"(d_qk[45]), "+f"(d_qk[46]), "+f"(d_qk[47]), "+f"(d_qk[48]), "+f"(d_qk[49]), "+f"(d_qk[50]), "+f"(d_qk[51]), "+f"(d_qk[52]), "+f"(d_qk[53]), "+f"(d_qk[54]), "+f"(d_qk[55]), "+f"(d_qk[56]), "+f"(d_qk[57]), "+f"(d_qk[58]), "+f"(d_qk[59]), "+f"(d_qk[60]), "+f"(d_qk[61]), "+f"(d_qk[62]), "+f"(d_qk[63])
                        : "r"(qc_frag[4]), "r"(qc_frag[(4) + 1]), "r"(qc_frag[(4) + 2]), "r"(qc_frag[(4) + 3]), "l"(wgmma_bc + 2ull)
                        : "memory");
                }
                if (sub == 1) {
                    asm volatile("{\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, 1, 1, 1;\n}\n"
                        : "+f"(d_qk[0]), "+f"(d_qk[1]), "+f"(d_qk[2]), "+f"(d_qk[3]), "+f"(d_qk[4]), "+f"(d_qk[5]), "+f"(d_qk[6]), "+f"(d_qk[7]), "+f"(d_qk[8]), "+f"(d_qk[9]), "+f"(d_qk[10]), "+f"(d_qk[11]), "+f"(d_qk[12]), "+f"(d_qk[13]), "+f"(d_qk[14]), "+f"(d_qk[15]), "+f"(d_qk[16]), "+f"(d_qk[17]), "+f"(d_qk[18]), "+f"(d_qk[19]), "+f"(d_qk[20]), "+f"(d_qk[21]), "+f"(d_qk[22]), "+f"(d_qk[23]), "+f"(d_qk[24]), "+f"(d_qk[25]), "+f"(d_qk[26]), "+f"(d_qk[27]), "+f"(d_qk[28]), "+f"(d_qk[29]), "+f"(d_qk[30]), "+f"(d_qk[31]), "+f"(d_qk[32]), "+f"(d_qk[33]), "+f"(d_qk[34]), "+f"(d_qk[35]), "+f"(d_qk[36]), "+f"(d_qk[37]), "+f"(d_qk[38]), "+f"(d_qk[39]), "+f"(d_qk[40]), "+f"(d_qk[41]), "+f"(d_qk[42]), "+f"(d_qk[43]), "+f"(d_qk[44]), "+f"(d_qk[45]), "+f"(d_qk[46]), "+f"(d_qk[47]), "+f"(d_qk[48]), "+f"(d_qk[49]), "+f"(d_qk[50]), "+f"(d_qk[51]), "+f"(d_qk[52]), "+f"(d_qk[53]), "+f"(d_qk[54]), "+f"(d_qk[55]), "+f"(d_qk[56]), "+f"(d_qk[57]), "+f"(d_qk[58]), "+f"(d_qk[59]), "+f"(d_qk[60]), "+f"(d_qk[61]), "+f"(d_qk[62]), "+f"(d_qk[63])
                        : "r"(qc_frag[0]), "r"(qc_frag[1]), "r"(qc_frag[2]), "r"(qc_frag[3]), "l"(wgmma_bc + 4ull)
                        : "memory");
                    asm volatile("{\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, 1, 1, 1;\n}\n"
                        : "+f"(d_qk[0]), "+f"(d_qk[1]), "+f"(d_qk[2]), "+f"(d_qk[3]), "+f"(d_qk[4]), "+f"(d_qk[5]), "+f"(d_qk[6]), "+f"(d_qk[7]), "+f"(d_qk[8]), "+f"(d_qk[9]), "+f"(d_qk[10]), "+f"(d_qk[11]), "+f"(d_qk[12]), "+f"(d_qk[13]), "+f"(d_qk[14]), "+f"(d_qk[15]), "+f"(d_qk[16]), "+f"(d_qk[17]), "+f"(d_qk[18]), "+f"(d_qk[19]), "+f"(d_qk[20]), "+f"(d_qk[21]), "+f"(d_qk[22]), "+f"(d_qk[23]), "+f"(d_qk[24]), "+f"(d_qk[25]), "+f"(d_qk[26]), "+f"(d_qk[27]), "+f"(d_qk[28]), "+f"(d_qk[29]), "+f"(d_qk[30]), "+f"(d_qk[31]), "+f"(d_qk[32]), "+f"(d_qk[33]), "+f"(d_qk[34]), "+f"(d_qk[35]), "+f"(d_qk[36]), "+f"(d_qk[37]), "+f"(d_qk[38]), "+f"(d_qk[39]), "+f"(d_qk[40]), "+f"(d_qk[41]), "+f"(d_qk[42]), "+f"(d_qk[43]), "+f"(d_qk[44]), "+f"(d_qk[45]), "+f"(d_qk[46]), "+f"(d_qk[47]), "+f"(d_qk[48]), "+f"(d_qk[49]), "+f"(d_qk[50]), "+f"(d_qk[51]), "+f"(d_qk[52]), "+f"(d_qk[53]), "+f"(d_qk[54]), "+f"(d_qk[55]), "+f"(d_qk[56]), "+f"(d_qk[57]), "+f"(d_qk[58]), "+f"(d_qk[59]), "+f"(d_qk[60]), "+f"(d_qk[61]), "+f"(d_qk[62]), "+f"(d_qk[63])
                        : "r"(qc_frag[4]), "r"(qc_frag[(4) + 1]), "r"(qc_frag[(4) + 2]), "r"(qc_frag[(4) + 3]), "l"(wgmma_bc + 6ull)
                        : "memory");
                }
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                if (active_blocks > kt + 1) {
                    if (warp == 0) {
                        if (elect_sync()) {
                            mbarrier_arrive_expect_tx(kv_full_addr + (kv_cur) * 8, 16384);
                            asm volatile(
                                "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                                " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                                :: "r"(kv_smem_addr + (unsigned int)(kv_cur * 16384)), "l"((&VT8)), "r"((kt + 1) * 128), "r"(0), "r"(bh_kv),
                                   "r"(kv_full_addr + (kv_cur) * 8), "l"(0x14F0000000000000ULL) : "memory");
                            if ((kt & 1) == 1) {
                                mbarrier_arrive_expect_tx(kc_full_addr, 16384);
                                asm volatile(
                                    "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                                    " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                                    :: "r"(kc_smem_addr), "l"((&KC8)), "r"(0), "r"((kt / 2 + 1) * 128), "r"(bh_kv),
                                       "r"(kc_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                            }
                        }
                    }
                }
                if ((kt & 1) == 1) {
                    _phase_kc_full_0 ^= 1;
                }
                kv_cur += 1;
                if (kv_cur == 3) { kv_cur = 0; _phase_kv_full ^= 1; }
                int need_mask = ((kt * 128 + 128 > s_kv) ? 1 : 0);
                if (is_causal != 0) {
                    if (kt * 128 + 128 > q_row_start + causal_off + 1) {
                        need_mask = 1;
                    }
                }
                if (need_mask != 0) {
                    int key_base = kt * 128 + 2 * lane_q;
                    int lim0 = s_kv;
                    int lim1 = s_kv;
                    if (is_causal != 0) {
                        int c0_lim = row0 + causal_off + 1;
                        int c1_lim = row1 + causal_off + 1;
                        lim0 = ((c0_lim < s_kv) ? c0_lim : s_kv);
                        lim1 = ((c1_lim < s_kv) ? c1_lim : s_kv);
                    }
                    int key_id_0 = key_base;
                    int r_lim_0 = lim0;
                    d_qk[0] = ((key_id_0 >= r_lim_0) ? -CUDART_INF_F : d_qk[0]);
                    int key_id_1 = key_base + 1;
                    int r_lim_1 = lim0;
                    d_qk[1] = ((key_id_1 >= r_lim_1) ? -CUDART_INF_F : d_qk[1]);
                    int key_id_2 = key_base;
                    int r_lim_2 = lim1;
                    d_qk[2] = ((key_id_2 >= r_lim_2) ? -CUDART_INF_F : d_qk[2]);
                    int key_id_3 = key_base + 1;
                    int r_lim_3 = lim1;
                    d_qk[3] = ((key_id_3 >= r_lim_3) ? -CUDART_INF_F : d_qk[3]);
                    int key_id_4 = key_base + 8;
                    int r_lim_4 = lim0;
                    d_qk[4] = ((key_id_4 >= r_lim_4) ? -CUDART_INF_F : d_qk[4]);
                    int key_id_5 = key_base + 8 + 1;
                    int r_lim_5 = lim0;
                    d_qk[5] = ((key_id_5 >= r_lim_5) ? -CUDART_INF_F : d_qk[5]);
                    int key_id_6 = key_base + 8;
                    int r_lim_6 = lim1;
                    d_qk[6] = ((key_id_6 >= r_lim_6) ? -CUDART_INF_F : d_qk[6]);
                    int key_id_7 = key_base + 8 + 1;
                    int r_lim_7 = lim1;
                    d_qk[7] = ((key_id_7 >= r_lim_7) ? -CUDART_INF_F : d_qk[7]);
                    int key_id_8 = key_base + 16;
                    int r_lim_8 = lim0;
                    d_qk[8] = ((key_id_8 >= r_lim_8) ? -CUDART_INF_F : d_qk[8]);
                    int key_id_9 = key_base + 16 + 1;
                    int r_lim_9 = lim0;
                    d_qk[9] = ((key_id_9 >= r_lim_9) ? -CUDART_INF_F : d_qk[9]);
                    int key_id_10 = key_base + 16;
                    int r_lim_10 = lim1;
                    d_qk[10] = ((key_id_10 >= r_lim_10) ? -CUDART_INF_F : d_qk[10]);
                    int key_id_11 = key_base + 16 + 1;
                    int r_lim_11 = lim1;
                    d_qk[11] = ((key_id_11 >= r_lim_11) ? -CUDART_INF_F : d_qk[11]);
                    int key_id_12 = key_base + 24;
                    int r_lim_12 = lim0;
                    d_qk[12] = ((key_id_12 >= r_lim_12) ? -CUDART_INF_F : d_qk[12]);
                    int key_id_13 = key_base + 24 + 1;
                    int r_lim_13 = lim0;
                    d_qk[13] = ((key_id_13 >= r_lim_13) ? -CUDART_INF_F : d_qk[13]);
                    int key_id_14 = key_base + 24;
                    int r_lim_14 = lim1;
                    d_qk[14] = ((key_id_14 >= r_lim_14) ? -CUDART_INF_F : d_qk[14]);
                    int key_id_15 = key_base + 24 + 1;
                    int r_lim_15 = lim1;
                    d_qk[15] = ((key_id_15 >= r_lim_15) ? -CUDART_INF_F : d_qk[15]);
                    int key_id_16 = key_base + 32;
                    int r_lim_16 = lim0;
                    d_qk[16] = ((key_id_16 >= r_lim_16) ? -CUDART_INF_F : d_qk[16]);
                    int key_id_17 = key_base + 32 + 1;
                    int r_lim_17 = lim0;
                    d_qk[17] = ((key_id_17 >= r_lim_17) ? -CUDART_INF_F : d_qk[17]);
                    int key_id_18 = key_base + 32;
                    int r_lim_18 = lim1;
                    d_qk[18] = ((key_id_18 >= r_lim_18) ? -CUDART_INF_F : d_qk[18]);
                    int key_id_19 = key_base + 32 + 1;
                    int r_lim_19 = lim1;
                    d_qk[19] = ((key_id_19 >= r_lim_19) ? -CUDART_INF_F : d_qk[19]);
                    int key_id_20 = key_base + 40;
                    int r_lim_20 = lim0;
                    d_qk[20] = ((key_id_20 >= r_lim_20) ? -CUDART_INF_F : d_qk[20]);
                    int key_id_21 = key_base + 40 + 1;
                    int r_lim_21 = lim0;
                    d_qk[21] = ((key_id_21 >= r_lim_21) ? -CUDART_INF_F : d_qk[21]);
                    int key_id_22 = key_base + 40;
                    int r_lim_22 = lim1;
                    d_qk[22] = ((key_id_22 >= r_lim_22) ? -CUDART_INF_F : d_qk[22]);
                    int key_id_23 = key_base + 40 + 1;
                    int r_lim_23 = lim1;
                    d_qk[23] = ((key_id_23 >= r_lim_23) ? -CUDART_INF_F : d_qk[23]);
                    int key_id_24 = key_base + 48;
                    int r_lim_24 = lim0;
                    d_qk[24] = ((key_id_24 >= r_lim_24) ? -CUDART_INF_F : d_qk[24]);
                    int key_id_25 = key_base + 48 + 1;
                    int r_lim_25 = lim0;
                    d_qk[25] = ((key_id_25 >= r_lim_25) ? -CUDART_INF_F : d_qk[25]);
                    int key_id_26 = key_base + 48;
                    int r_lim_26 = lim1;
                    d_qk[26] = ((key_id_26 >= r_lim_26) ? -CUDART_INF_F : d_qk[26]);
                    int key_id_27 = key_base + 48 + 1;
                    int r_lim_27 = lim1;
                    d_qk[27] = ((key_id_27 >= r_lim_27) ? -CUDART_INF_F : d_qk[27]);
                    int key_id_28 = key_base + 56;
                    int r_lim_28 = lim0;
                    d_qk[28] = ((key_id_28 >= r_lim_28) ? -CUDART_INF_F : d_qk[28]);
                    int key_id_29 = key_base + 56 + 1;
                    int r_lim_29 = lim0;
                    d_qk[29] = ((key_id_29 >= r_lim_29) ? -CUDART_INF_F : d_qk[29]);
                    int key_id_30 = key_base + 56;
                    int r_lim_30 = lim1;
                    d_qk[30] = ((key_id_30 >= r_lim_30) ? -CUDART_INF_F : d_qk[30]);
                    int key_id_31 = key_base + 56 + 1;
                    int r_lim_31 = lim1;
                    d_qk[31] = ((key_id_31 >= r_lim_31) ? -CUDART_INF_F : d_qk[31]);
                    int key_id_32 = key_base + 64;
                    int r_lim_32 = lim0;
                    d_qk[32] = ((key_id_32 >= r_lim_32) ? -CUDART_INF_F : d_qk[32]);
                    int key_id_33 = key_base + 64 + 1;
                    int r_lim_33 = lim0;
                    d_qk[33] = ((key_id_33 >= r_lim_33) ? -CUDART_INF_F : d_qk[33]);
                    int key_id_34 = key_base + 64;
                    int r_lim_34 = lim1;
                    d_qk[34] = ((key_id_34 >= r_lim_34) ? -CUDART_INF_F : d_qk[34]);
                    int key_id_35 = key_base + 64 + 1;
                    int r_lim_35 = lim1;
                    d_qk[35] = ((key_id_35 >= r_lim_35) ? -CUDART_INF_F : d_qk[35]);
                    int key_id_36 = key_base + 72;
                    int r_lim_36 = lim0;
                    d_qk[36] = ((key_id_36 >= r_lim_36) ? -CUDART_INF_F : d_qk[36]);
                    int key_id_37 = key_base + 72 + 1;
                    int r_lim_37 = lim0;
                    d_qk[37] = ((key_id_37 >= r_lim_37) ? -CUDART_INF_F : d_qk[37]);
                    int key_id_38 = key_base + 72;
                    int r_lim_38 = lim1;
                    d_qk[38] = ((key_id_38 >= r_lim_38) ? -CUDART_INF_F : d_qk[38]);
                    int key_id_39 = key_base + 72 + 1;
                    int r_lim_39 = lim1;
                    d_qk[39] = ((key_id_39 >= r_lim_39) ? -CUDART_INF_F : d_qk[39]);
                    int key_id_40 = key_base + 80;
                    int r_lim_40 = lim0;
                    d_qk[40] = ((key_id_40 >= r_lim_40) ? -CUDART_INF_F : d_qk[40]);
                    int key_id_41 = key_base + 80 + 1;
                    int r_lim_41 = lim0;
                    d_qk[41] = ((key_id_41 >= r_lim_41) ? -CUDART_INF_F : d_qk[41]);
                    int key_id_42 = key_base + 80;
                    int r_lim_42 = lim1;
                    d_qk[42] = ((key_id_42 >= r_lim_42) ? -CUDART_INF_F : d_qk[42]);
                    int key_id_43 = key_base + 80 + 1;
                    int r_lim_43 = lim1;
                    d_qk[43] = ((key_id_43 >= r_lim_43) ? -CUDART_INF_F : d_qk[43]);
                    int key_id_44 = key_base + 88;
                    int r_lim_44 = lim0;
                    d_qk[44] = ((key_id_44 >= r_lim_44) ? -CUDART_INF_F : d_qk[44]);
                    int key_id_45 = key_base + 88 + 1;
                    int r_lim_45 = lim0;
                    d_qk[45] = ((key_id_45 >= r_lim_45) ? -CUDART_INF_F : d_qk[45]);
                    int key_id_46 = key_base + 88;
                    int r_lim_46 = lim1;
                    d_qk[46] = ((key_id_46 >= r_lim_46) ? -CUDART_INF_F : d_qk[46]);
                    int key_id_47 = key_base + 88 + 1;
                    int r_lim_47 = lim1;
                    d_qk[47] = ((key_id_47 >= r_lim_47) ? -CUDART_INF_F : d_qk[47]);
                    int key_id_48 = key_base + 96;
                    int r_lim_48 = lim0;
                    d_qk[48] = ((key_id_48 >= r_lim_48) ? -CUDART_INF_F : d_qk[48]);
                    int key_id_49 = key_base + 96 + 1;
                    int r_lim_49 = lim0;
                    d_qk[49] = ((key_id_49 >= r_lim_49) ? -CUDART_INF_F : d_qk[49]);
                    int key_id_50 = key_base + 96;
                    int r_lim_50 = lim1;
                    d_qk[50] = ((key_id_50 >= r_lim_50) ? -CUDART_INF_F : d_qk[50]);
                    int key_id_51 = key_base + 96 + 1;
                    int r_lim_51 = lim1;
                    d_qk[51] = ((key_id_51 >= r_lim_51) ? -CUDART_INF_F : d_qk[51]);
                    int key_id_52 = key_base + 104;
                    int r_lim_52 = lim0;
                    d_qk[52] = ((key_id_52 >= r_lim_52) ? -CUDART_INF_F : d_qk[52]);
                    int key_id_53 = key_base + 104 + 1;
                    int r_lim_53 = lim0;
                    d_qk[53] = ((key_id_53 >= r_lim_53) ? -CUDART_INF_F : d_qk[53]);
                    int key_id_54 = key_base + 104;
                    int r_lim_54 = lim1;
                    d_qk[54] = ((key_id_54 >= r_lim_54) ? -CUDART_INF_F : d_qk[54]);
                    int key_id_55 = key_base + 104 + 1;
                    int r_lim_55 = lim1;
                    d_qk[55] = ((key_id_55 >= r_lim_55) ? -CUDART_INF_F : d_qk[55]);
                    int key_id_56 = key_base + 112;
                    int r_lim_56 = lim0;
                    d_qk[56] = ((key_id_56 >= r_lim_56) ? -CUDART_INF_F : d_qk[56]);
                    int key_id_57 = key_base + 112 + 1;
                    int r_lim_57 = lim0;
                    d_qk[57] = ((key_id_57 >= r_lim_57) ? -CUDART_INF_F : d_qk[57]);
                    int key_id_58 = key_base + 112;
                    int r_lim_58 = lim1;
                    d_qk[58] = ((key_id_58 >= r_lim_58) ? -CUDART_INF_F : d_qk[58]);
                    int key_id_59 = key_base + 112 + 1;
                    int r_lim_59 = lim1;
                    d_qk[59] = ((key_id_59 >= r_lim_59) ? -CUDART_INF_F : d_qk[59]);
                    int key_id_60 = key_base + 120;
                    int r_lim_60 = lim0;
                    d_qk[60] = ((key_id_60 >= r_lim_60) ? -CUDART_INF_F : d_qk[60]);
                    int key_id_61 = key_base + 120 + 1;
                    int r_lim_61 = lim0;
                    d_qk[61] = ((key_id_61 >= r_lim_61) ? -CUDART_INF_F : d_qk[61]);
                    int key_id_62 = key_base + 120;
                    int r_lim_62 = lim1;
                    d_qk[62] = ((key_id_62 >= r_lim_62) ? -CUDART_INF_F : d_qk[62]);
                    int key_id_63 = key_base + 120 + 1;
                    int r_lim_63 = lim1;
                    d_qk[63] = ((key_id_63 >= r_lim_63) ? -CUDART_INF_F : d_qk[63]);
                }
                float mx0 = -CUDART_INF_F;
                float mx1 = -CUDART_INF_F;
                mx0 = fmaxf(mx0, fmaxf(d_qk[0], d_qk[1]));
                mx1 = fmaxf(mx1, fmaxf(d_qk[2], d_qk[3]));
                mx0 = fmaxf(mx0, fmaxf(d_qk[4], d_qk[5]));
                mx1 = fmaxf(mx1, fmaxf(d_qk[6], d_qk[7]));
                mx0 = fmaxf(mx0, fmaxf(d_qk[8], d_qk[9]));
                mx1 = fmaxf(mx1, fmaxf(d_qk[10], d_qk[11]));
                mx0 = fmaxf(mx0, fmaxf(d_qk[12], d_qk[13]));
                mx1 = fmaxf(mx1, fmaxf(d_qk[14], d_qk[15]));
                mx0 = fmaxf(mx0, fmaxf(d_qk[16], d_qk[17]));
                mx1 = fmaxf(mx1, fmaxf(d_qk[18], d_qk[19]));
                mx0 = fmaxf(mx0, fmaxf(d_qk[20], d_qk[21]));
                mx1 = fmaxf(mx1, fmaxf(d_qk[22], d_qk[23]));
                mx0 = fmaxf(mx0, fmaxf(d_qk[24], d_qk[25]));
                mx1 = fmaxf(mx1, fmaxf(d_qk[26], d_qk[27]));
                mx0 = fmaxf(mx0, fmaxf(d_qk[28], d_qk[29]));
                mx1 = fmaxf(mx1, fmaxf(d_qk[30], d_qk[31]));
                mx0 = fmaxf(mx0, fmaxf(d_qk[32], d_qk[33]));
                mx1 = fmaxf(mx1, fmaxf(d_qk[34], d_qk[35]));
                mx0 = fmaxf(mx0, fmaxf(d_qk[36], d_qk[37]));
                mx1 = fmaxf(mx1, fmaxf(d_qk[38], d_qk[39]));
                mx0 = fmaxf(mx0, fmaxf(d_qk[40], d_qk[41]));
                mx1 = fmaxf(mx1, fmaxf(d_qk[42], d_qk[43]));
                mx0 = fmaxf(mx0, fmaxf(d_qk[44], d_qk[45]));
                mx1 = fmaxf(mx1, fmaxf(d_qk[46], d_qk[47]));
                mx0 = fmaxf(mx0, fmaxf(d_qk[48], d_qk[49]));
                mx1 = fmaxf(mx1, fmaxf(d_qk[50], d_qk[51]));
                mx0 = fmaxf(mx0, fmaxf(d_qk[52], d_qk[53]));
                mx1 = fmaxf(mx1, fmaxf(d_qk[54], d_qk[55]));
                mx0 = fmaxf(mx0, fmaxf(d_qk[56], d_qk[57]));
                mx1 = fmaxf(mx1, fmaxf(d_qk[58], d_qk[59]));
                mx0 = fmaxf(mx0, fmaxf(d_qk[60], d_qk[61]));
                mx1 = fmaxf(mx1, fmaxf(d_qk[62], d_qk[63]));
                float _shfl_xor_sync_3 = __shfl_xor_sync(0xFFFFFFFF, mx0, 1);
                mx0 = fmaxf(mx0, _shfl_xor_sync_3);
                float _shfl_xor_sync_4 = __shfl_xor_sync(0xFFFFFFFF, mx0, 2);
                mx0 = fmaxf(mx0, _shfl_xor_sync_4);
                float _shfl_xor_sync_5 = __shfl_xor_sync(0xFFFFFFFF, mx1, 1);
                mx1 = fmaxf(mx1, _shfl_xor_sync_5);
                float _shfl_xor_sync_6 = __shfl_xor_sync(0xFFFFFFFF, mx1, 2);
                mx1 = fmaxf(mx1, _shfl_xor_sync_6);
                float mx0_s = mx0 * c_tile;
                float mx1_s = mx1 * c_tile;
                int need0 = ((mx0_s > -CUDART_INF_F && (row_max0 == -CUDART_INF_F || mx0_s > row_max0 + 4.0f)) ? 1 : 0);
                int need1 = ((mx1_s > -CUDART_INF_F && (row_max1 == -CUDART_INF_F || mx1_s > row_max1 + 4.0f)) ? 1 : 0);
                int _warp_vote_7 = __any_sync(0xFFFFFFFF, need0 != 0 || need1 != 0);
                int any_rescale = (int)_warp_vote_7;
                float alpha0 = 1.0f;
                float alpha1 = 1.0f;
                if (any_rescale != 0) {
                    float m_new0 = ((need0 != 0) ? mx0_s : row_max0);
                    float m_new1 = ((need1 != 0) ? mx1_s : row_max1);
                    float _exp2_8 = approx_exp2(row_max0 - m_new0);
                    alpha0 = ((need0 != 0 && row_max0 > -CUDART_INF_F) ? _exp2_8 : 1.0f);
                    float _exp2_9 = approx_exp2(row_max1 - m_new1);
                    alpha1 = ((need1 != 0 && row_max1 > -CUDART_INF_F) ? _exp2_9 : 1.0f);
                    row_max0 = m_new0;
                    row_max1 = m_new1;
                }
                float c1024 = c_tile * 1024.0f;
                float bias0 = ((row_max0 > -CUDART_INF_F) ? __fmaf_rn(19.0f - row_max0, 1024.0f, 1.2582912e+07f) : 1.2582912e+07f);
                float bias1 = ((row_max1 > -CUDART_INF_F) ? __fmaf_rn(19.0f - row_max1, 1024.0f, 1.2582912e+07f) : 1.2582912e+07f);
                unsigned int sum_h0 = 0;
                unsigned int sum_h1 = 0;
                float _fma_10;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_10) : "f"(d_qk[0]), "f"(c1024), "f"(bias0));
                float u0_0 = fmaxf(_fma_10, 1.2582912e+07f);
                float _fma_11;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_11) : "f"(d_qk[1]), "f"(c1024), "f"(bias0));
                float u1_0 = fmaxf(_fma_11, 1.2582912e+07f);
                float _fma_12;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_12) : "f"(d_qk[4]), "f"(c1024), "f"(bias0));
                float u2_0 = fmaxf(_fma_12, 1.2582912e+07f);
                float _fma_13;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_13) : "f"(d_qk[5]), "f"(c1024), "f"(bias0));
                float u3_0 = fmaxf(_fma_13, 1.2582912e+07f);
                uint32_t h_lo_0;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_lo_0) : "r"(__as_u32(u0_0)), "r"(__as_u32(u1_0)));
                uint32_t h_hi_0;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_hi_0) : "r"(__as_u32(u2_0)), "r"(__as_u32(u3_0)));
                uint32_t s0_a_0;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s0_a_0) : "r"(sum_h0), "r"(h_lo_0));
                uint32_t s0_b_0;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s0_b_0) : "r"(s0_a_0), "r"(h_hi_0));
                sum_h0 = s0_b_0;
                uint16_t _cvt_satfinite_e4m3x2_f16x2_15;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_15) : "r"(h_lo_0));
                uint16_t _cvt_satfinite_e4m3x2_f16x2_16;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_16) : "r"(h_hi_0));
                uint32_t _mov_b32_pack_u16x2_14;
                asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_14) : "h"(_cvt_satfinite_e4m3x2_f16x2_15), "h"(_cvt_satfinite_e4m3x2_f16x2_16));
                p8[0] = _mov_b32_pack_u16x2_14;
                float _fma_17;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_17) : "f"(d_qk[2]), "f"(c1024), "f"(bias1));
                float u0_1 = fmaxf(_fma_17, 1.2582912e+07f);
                float _fma_18;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_18) : "f"(d_qk[3]), "f"(c1024), "f"(bias1));
                float u1_1 = fmaxf(_fma_18, 1.2582912e+07f);
                float _fma_19;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_19) : "f"(d_qk[6]), "f"(c1024), "f"(bias1));
                float u2_1 = fmaxf(_fma_19, 1.2582912e+07f);
                float _fma_20;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_20) : "f"(d_qk[7]), "f"(c1024), "f"(bias1));
                float u3_1 = fmaxf(_fma_20, 1.2582912e+07f);
                uint32_t h_lo_1;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_lo_1) : "r"(__as_u32(u0_1)), "r"(__as_u32(u1_1)));
                uint32_t h_hi_1;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_hi_1) : "r"(__as_u32(u2_1)), "r"(__as_u32(u3_1)));
                uint32_t s1_a_0;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s1_a_0) : "r"(sum_h1), "r"(h_lo_1));
                uint32_t s1_b_0;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s1_b_0) : "r"(s1_a_0), "r"(h_hi_1));
                sum_h1 = s1_b_0;
                uint16_t _cvt_satfinite_e4m3x2_f16x2_22;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_22) : "r"(h_lo_1));
                uint16_t _cvt_satfinite_e4m3x2_f16x2_23;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_23) : "r"(h_hi_1));
                uint32_t _mov_b32_pack_u16x2_21;
                asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_21) : "h"(_cvt_satfinite_e4m3x2_f16x2_22), "h"(_cvt_satfinite_e4m3x2_f16x2_23));
                p8[1] = _mov_b32_pack_u16x2_21;
                float _fma_24;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_24) : "f"(d_qk[8]), "f"(c1024), "f"(bias0));
                float u0_2 = fmaxf(_fma_24, 1.2582912e+07f);
                float _fma_25;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_25) : "f"(d_qk[9]), "f"(c1024), "f"(bias0));
                float u1_2 = fmaxf(_fma_25, 1.2582912e+07f);
                float _fma_26;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_26) : "f"(d_qk[12]), "f"(c1024), "f"(bias0));
                float u2_2 = fmaxf(_fma_26, 1.2582912e+07f);
                float _fma_27;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_27) : "f"(d_qk[13]), "f"(c1024), "f"(bias0));
                float u3_2 = fmaxf(_fma_27, 1.2582912e+07f);
                uint32_t h_lo_2;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_lo_2) : "r"(__as_u32(u0_2)), "r"(__as_u32(u1_2)));
                uint32_t h_hi_2;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_hi_2) : "r"(__as_u32(u2_2)), "r"(__as_u32(u3_2)));
                uint32_t s0_a_1;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s0_a_1) : "r"(sum_h0), "r"(h_lo_2));
                uint32_t s0_b_1;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s0_b_1) : "r"(s0_a_1), "r"(h_hi_2));
                sum_h0 = s0_b_1;
                uint16_t _cvt_satfinite_e4m3x2_f16x2_29;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_29) : "r"(h_lo_2));
                uint16_t _cvt_satfinite_e4m3x2_f16x2_30;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_30) : "r"(h_hi_2));
                uint32_t _mov_b32_pack_u16x2_28;
                asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_28) : "h"(_cvt_satfinite_e4m3x2_f16x2_29), "h"(_cvt_satfinite_e4m3x2_f16x2_30));
                p8[2] = _mov_b32_pack_u16x2_28;
                float _fma_31;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_31) : "f"(d_qk[10]), "f"(c1024), "f"(bias1));
                float u0_3 = fmaxf(_fma_31, 1.2582912e+07f);
                float _fma_32;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_32) : "f"(d_qk[11]), "f"(c1024), "f"(bias1));
                float u1_3 = fmaxf(_fma_32, 1.2582912e+07f);
                float _fma_33;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_33) : "f"(d_qk[14]), "f"(c1024), "f"(bias1));
                float u2_3 = fmaxf(_fma_33, 1.2582912e+07f);
                float _fma_34;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_34) : "f"(d_qk[15]), "f"(c1024), "f"(bias1));
                float u3_3 = fmaxf(_fma_34, 1.2582912e+07f);
                uint32_t h_lo_3;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_lo_3) : "r"(__as_u32(u0_3)), "r"(__as_u32(u1_3)));
                uint32_t h_hi_3;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_hi_3) : "r"(__as_u32(u2_3)), "r"(__as_u32(u3_3)));
                uint32_t s1_a_1;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s1_a_1) : "r"(sum_h1), "r"(h_lo_3));
                uint32_t s1_b_1;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s1_b_1) : "r"(s1_a_1), "r"(h_hi_3));
                sum_h1 = s1_b_1;
                uint16_t _cvt_satfinite_e4m3x2_f16x2_36;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_36) : "r"(h_lo_3));
                uint16_t _cvt_satfinite_e4m3x2_f16x2_37;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_37) : "r"(h_hi_3));
                uint32_t _mov_b32_pack_u16x2_35;
                asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_35) : "h"(_cvt_satfinite_e4m3x2_f16x2_36), "h"(_cvt_satfinite_e4m3x2_f16x2_37));
                p8[3] = _mov_b32_pack_u16x2_35;
                float _fma_38;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_38) : "f"(d_qk[16]), "f"(c1024), "f"(bias0));
                float u0_4 = fmaxf(_fma_38, 1.2582912e+07f);
                float _fma_39;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_39) : "f"(d_qk[17]), "f"(c1024), "f"(bias0));
                float u1_4 = fmaxf(_fma_39, 1.2582912e+07f);
                float _fma_40;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_40) : "f"(d_qk[20]), "f"(c1024), "f"(bias0));
                float u2_4 = fmaxf(_fma_40, 1.2582912e+07f);
                float _fma_41;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_41) : "f"(d_qk[21]), "f"(c1024), "f"(bias0));
                float u3_4 = fmaxf(_fma_41, 1.2582912e+07f);
                uint32_t h_lo_4;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_lo_4) : "r"(__as_u32(u0_4)), "r"(__as_u32(u1_4)));
                uint32_t h_hi_4;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_hi_4) : "r"(__as_u32(u2_4)), "r"(__as_u32(u3_4)));
                uint32_t s0_a_2;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s0_a_2) : "r"(sum_h0), "r"(h_lo_4));
                uint32_t s0_b_2;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s0_b_2) : "r"(s0_a_2), "r"(h_hi_4));
                sum_h0 = s0_b_2;
                uint16_t _cvt_satfinite_e4m3x2_f16x2_43;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_43) : "r"(h_lo_4));
                uint16_t _cvt_satfinite_e4m3x2_f16x2_44;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_44) : "r"(h_hi_4));
                uint32_t _mov_b32_pack_u16x2_42;
                asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_42) : "h"(_cvt_satfinite_e4m3x2_f16x2_43), "h"(_cvt_satfinite_e4m3x2_f16x2_44));
                p8[4] = _mov_b32_pack_u16x2_42;
                float _fma_45;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_45) : "f"(d_qk[18]), "f"(c1024), "f"(bias1));
                float u0_5 = fmaxf(_fma_45, 1.2582912e+07f);
                float _fma_46;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_46) : "f"(d_qk[19]), "f"(c1024), "f"(bias1));
                float u1_5 = fmaxf(_fma_46, 1.2582912e+07f);
                float _fma_47;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_47) : "f"(d_qk[22]), "f"(c1024), "f"(bias1));
                float u2_5 = fmaxf(_fma_47, 1.2582912e+07f);
                float _fma_48;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_48) : "f"(d_qk[23]), "f"(c1024), "f"(bias1));
                float u3_5 = fmaxf(_fma_48, 1.2582912e+07f);
                uint32_t h_lo_5;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_lo_5) : "r"(__as_u32(u0_5)), "r"(__as_u32(u1_5)));
                uint32_t h_hi_5;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_hi_5) : "r"(__as_u32(u2_5)), "r"(__as_u32(u3_5)));
                uint32_t s1_a_2;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s1_a_2) : "r"(sum_h1), "r"(h_lo_5));
                uint32_t s1_b_2;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s1_b_2) : "r"(s1_a_2), "r"(h_hi_5));
                sum_h1 = s1_b_2;
                uint16_t _cvt_satfinite_e4m3x2_f16x2_50;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_50) : "r"(h_lo_5));
                uint16_t _cvt_satfinite_e4m3x2_f16x2_51;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_51) : "r"(h_hi_5));
                uint32_t _mov_b32_pack_u16x2_49;
                asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_49) : "h"(_cvt_satfinite_e4m3x2_f16x2_50), "h"(_cvt_satfinite_e4m3x2_f16x2_51));
                p8[5] = _mov_b32_pack_u16x2_49;
                float _fma_52;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_52) : "f"(d_qk[24]), "f"(c1024), "f"(bias0));
                float u0_6 = fmaxf(_fma_52, 1.2582912e+07f);
                float _fma_53;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_53) : "f"(d_qk[25]), "f"(c1024), "f"(bias0));
                float u1_6 = fmaxf(_fma_53, 1.2582912e+07f);
                float _fma_54;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_54) : "f"(d_qk[28]), "f"(c1024), "f"(bias0));
                float u2_6 = fmaxf(_fma_54, 1.2582912e+07f);
                float _fma_55;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_55) : "f"(d_qk[29]), "f"(c1024), "f"(bias0));
                float u3_6 = fmaxf(_fma_55, 1.2582912e+07f);
                uint32_t h_lo_6;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_lo_6) : "r"(__as_u32(u0_6)), "r"(__as_u32(u1_6)));
                uint32_t h_hi_6;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_hi_6) : "r"(__as_u32(u2_6)), "r"(__as_u32(u3_6)));
                uint32_t s0_a_3;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s0_a_3) : "r"(sum_h0), "r"(h_lo_6));
                uint32_t s0_b_3;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s0_b_3) : "r"(s0_a_3), "r"(h_hi_6));
                sum_h0 = s0_b_3;
                uint16_t _cvt_satfinite_e4m3x2_f16x2_57;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_57) : "r"(h_lo_6));
                uint16_t _cvt_satfinite_e4m3x2_f16x2_58;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_58) : "r"(h_hi_6));
                uint32_t _mov_b32_pack_u16x2_56;
                asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_56) : "h"(_cvt_satfinite_e4m3x2_f16x2_57), "h"(_cvt_satfinite_e4m3x2_f16x2_58));
                p8[6] = _mov_b32_pack_u16x2_56;
                float _fma_59;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_59) : "f"(d_qk[26]), "f"(c1024), "f"(bias1));
                float u0_7 = fmaxf(_fma_59, 1.2582912e+07f);
                float _fma_60;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_60) : "f"(d_qk[27]), "f"(c1024), "f"(bias1));
                float u1_7 = fmaxf(_fma_60, 1.2582912e+07f);
                float _fma_61;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_61) : "f"(d_qk[30]), "f"(c1024), "f"(bias1));
                float u2_7 = fmaxf(_fma_61, 1.2582912e+07f);
                float _fma_62;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_62) : "f"(d_qk[31]), "f"(c1024), "f"(bias1));
                float u3_7 = fmaxf(_fma_62, 1.2582912e+07f);
                uint32_t h_lo_7;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_lo_7) : "r"(__as_u32(u0_7)), "r"(__as_u32(u1_7)));
                uint32_t h_hi_7;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_hi_7) : "r"(__as_u32(u2_7)), "r"(__as_u32(u3_7)));
                uint32_t s1_a_3;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s1_a_3) : "r"(sum_h1), "r"(h_lo_7));
                uint32_t s1_b_3;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s1_b_3) : "r"(s1_a_3), "r"(h_hi_7));
                sum_h1 = s1_b_3;
                uint16_t _cvt_satfinite_e4m3x2_f16x2_64;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_64) : "r"(h_lo_7));
                uint16_t _cvt_satfinite_e4m3x2_f16x2_65;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_65) : "r"(h_hi_7));
                uint32_t _mov_b32_pack_u16x2_63;
                asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_63) : "h"(_cvt_satfinite_e4m3x2_f16x2_64), "h"(_cvt_satfinite_e4m3x2_f16x2_65));
                p8[7] = _mov_b32_pack_u16x2_63;
                float _fma_66;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_66) : "f"(d_qk[32]), "f"(c1024), "f"(bias0));
                float u0_8 = fmaxf(_fma_66, 1.2582912e+07f);
                float _fma_67;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_67) : "f"(d_qk[33]), "f"(c1024), "f"(bias0));
                float u1_8 = fmaxf(_fma_67, 1.2582912e+07f);
                float _fma_68;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_68) : "f"(d_qk[36]), "f"(c1024), "f"(bias0));
                float u2_8 = fmaxf(_fma_68, 1.2582912e+07f);
                float _fma_69;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_69) : "f"(d_qk[37]), "f"(c1024), "f"(bias0));
                float u3_8 = fmaxf(_fma_69, 1.2582912e+07f);
                uint32_t h_lo_8;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_lo_8) : "r"(__as_u32(u0_8)), "r"(__as_u32(u1_8)));
                uint32_t h_hi_8;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_hi_8) : "r"(__as_u32(u2_8)), "r"(__as_u32(u3_8)));
                uint32_t s0_a_4;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s0_a_4) : "r"(sum_h0), "r"(h_lo_8));
                uint32_t s0_b_4;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s0_b_4) : "r"(s0_a_4), "r"(h_hi_8));
                sum_h0 = s0_b_4;
                uint16_t _cvt_satfinite_e4m3x2_f16x2_71;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_71) : "r"(h_lo_8));
                uint16_t _cvt_satfinite_e4m3x2_f16x2_72;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_72) : "r"(h_hi_8));
                uint32_t _mov_b32_pack_u16x2_70;
                asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_70) : "h"(_cvt_satfinite_e4m3x2_f16x2_71), "h"(_cvt_satfinite_e4m3x2_f16x2_72));
                p8[8] = _mov_b32_pack_u16x2_70;
                float _fma_73;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_73) : "f"(d_qk[34]), "f"(c1024), "f"(bias1));
                float u0_9 = fmaxf(_fma_73, 1.2582912e+07f);
                float _fma_74;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_74) : "f"(d_qk[35]), "f"(c1024), "f"(bias1));
                float u1_9 = fmaxf(_fma_74, 1.2582912e+07f);
                float _fma_75;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_75) : "f"(d_qk[38]), "f"(c1024), "f"(bias1));
                float u2_9 = fmaxf(_fma_75, 1.2582912e+07f);
                float _fma_76;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_76) : "f"(d_qk[39]), "f"(c1024), "f"(bias1));
                float u3_9 = fmaxf(_fma_76, 1.2582912e+07f);
                uint32_t h_lo_9;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_lo_9) : "r"(__as_u32(u0_9)), "r"(__as_u32(u1_9)));
                uint32_t h_hi_9;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_hi_9) : "r"(__as_u32(u2_9)), "r"(__as_u32(u3_9)));
                uint32_t s1_a_4;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s1_a_4) : "r"(sum_h1), "r"(h_lo_9));
                uint32_t s1_b_4;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s1_b_4) : "r"(s1_a_4), "r"(h_hi_9));
                sum_h1 = s1_b_4;
                uint16_t _cvt_satfinite_e4m3x2_f16x2_78;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_78) : "r"(h_lo_9));
                uint16_t _cvt_satfinite_e4m3x2_f16x2_79;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_79) : "r"(h_hi_9));
                uint32_t _mov_b32_pack_u16x2_77;
                asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_77) : "h"(_cvt_satfinite_e4m3x2_f16x2_78), "h"(_cvt_satfinite_e4m3x2_f16x2_79));
                p8[9] = _mov_b32_pack_u16x2_77;
                float _fma_80;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_80) : "f"(d_qk[40]), "f"(c1024), "f"(bias0));
                float u0_10 = fmaxf(_fma_80, 1.2582912e+07f);
                float _fma_81;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_81) : "f"(d_qk[41]), "f"(c1024), "f"(bias0));
                float u1_10 = fmaxf(_fma_81, 1.2582912e+07f);
                float _fma_82;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_82) : "f"(d_qk[44]), "f"(c1024), "f"(bias0));
                float u2_10 = fmaxf(_fma_82, 1.2582912e+07f);
                float _fma_83;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_83) : "f"(d_qk[45]), "f"(c1024), "f"(bias0));
                float u3_10 = fmaxf(_fma_83, 1.2582912e+07f);
                uint32_t h_lo_10;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_lo_10) : "r"(__as_u32(u0_10)), "r"(__as_u32(u1_10)));
                uint32_t h_hi_10;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_hi_10) : "r"(__as_u32(u2_10)), "r"(__as_u32(u3_10)));
                uint32_t s0_a_5;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s0_a_5) : "r"(sum_h0), "r"(h_lo_10));
                uint32_t s0_b_5;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s0_b_5) : "r"(s0_a_5), "r"(h_hi_10));
                sum_h0 = s0_b_5;
                uint16_t _cvt_satfinite_e4m3x2_f16x2_85;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_85) : "r"(h_lo_10));
                uint16_t _cvt_satfinite_e4m3x2_f16x2_86;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_86) : "r"(h_hi_10));
                uint32_t _mov_b32_pack_u16x2_84;
                asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_84) : "h"(_cvt_satfinite_e4m3x2_f16x2_85), "h"(_cvt_satfinite_e4m3x2_f16x2_86));
                p8[10] = _mov_b32_pack_u16x2_84;
                float _fma_87;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_87) : "f"(d_qk[42]), "f"(c1024), "f"(bias1));
                float u0_11 = fmaxf(_fma_87, 1.2582912e+07f);
                float _fma_88;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_88) : "f"(d_qk[43]), "f"(c1024), "f"(bias1));
                float u1_11 = fmaxf(_fma_88, 1.2582912e+07f);
                float _fma_89;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_89) : "f"(d_qk[46]), "f"(c1024), "f"(bias1));
                float u2_11 = fmaxf(_fma_89, 1.2582912e+07f);
                float _fma_90;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_90) : "f"(d_qk[47]), "f"(c1024), "f"(bias1));
                float u3_11 = fmaxf(_fma_90, 1.2582912e+07f);
                uint32_t h_lo_11;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_lo_11) : "r"(__as_u32(u0_11)), "r"(__as_u32(u1_11)));
                uint32_t h_hi_11;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_hi_11) : "r"(__as_u32(u2_11)), "r"(__as_u32(u3_11)));
                uint32_t s1_a_5;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s1_a_5) : "r"(sum_h1), "r"(h_lo_11));
                uint32_t s1_b_5;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s1_b_5) : "r"(s1_a_5), "r"(h_hi_11));
                sum_h1 = s1_b_5;
                uint16_t _cvt_satfinite_e4m3x2_f16x2_92;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_92) : "r"(h_lo_11));
                uint16_t _cvt_satfinite_e4m3x2_f16x2_93;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_93) : "r"(h_hi_11));
                uint32_t _mov_b32_pack_u16x2_91;
                asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_91) : "h"(_cvt_satfinite_e4m3x2_f16x2_92), "h"(_cvt_satfinite_e4m3x2_f16x2_93));
                p8[11] = _mov_b32_pack_u16x2_91;
                float _fma_94;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_94) : "f"(d_qk[48]), "f"(c1024), "f"(bias0));
                float u0_12 = fmaxf(_fma_94, 1.2582912e+07f);
                float _fma_95;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_95) : "f"(d_qk[49]), "f"(c1024), "f"(bias0));
                float u1_12 = fmaxf(_fma_95, 1.2582912e+07f);
                float _fma_96;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_96) : "f"(d_qk[52]), "f"(c1024), "f"(bias0));
                float u2_12 = fmaxf(_fma_96, 1.2582912e+07f);
                float _fma_97;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_97) : "f"(d_qk[53]), "f"(c1024), "f"(bias0));
                float u3_12 = fmaxf(_fma_97, 1.2582912e+07f);
                uint32_t h_lo_12;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_lo_12) : "r"(__as_u32(u0_12)), "r"(__as_u32(u1_12)));
                uint32_t h_hi_12;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_hi_12) : "r"(__as_u32(u2_12)), "r"(__as_u32(u3_12)));
                uint32_t s0_a_6;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s0_a_6) : "r"(sum_h0), "r"(h_lo_12));
                uint32_t s0_b_6;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s0_b_6) : "r"(s0_a_6), "r"(h_hi_12));
                sum_h0 = s0_b_6;
                uint16_t _cvt_satfinite_e4m3x2_f16x2_99;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_99) : "r"(h_lo_12));
                uint16_t _cvt_satfinite_e4m3x2_f16x2_100;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_100) : "r"(h_hi_12));
                uint32_t _mov_b32_pack_u16x2_98;
                asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_98) : "h"(_cvt_satfinite_e4m3x2_f16x2_99), "h"(_cvt_satfinite_e4m3x2_f16x2_100));
                p8[12] = _mov_b32_pack_u16x2_98;
                float _fma_101;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_101) : "f"(d_qk[50]), "f"(c1024), "f"(bias1));
                float u0_13 = fmaxf(_fma_101, 1.2582912e+07f);
                float _fma_102;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_102) : "f"(d_qk[51]), "f"(c1024), "f"(bias1));
                float u1_13 = fmaxf(_fma_102, 1.2582912e+07f);
                float _fma_103;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_103) : "f"(d_qk[54]), "f"(c1024), "f"(bias1));
                float u2_13 = fmaxf(_fma_103, 1.2582912e+07f);
                float _fma_104;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_104) : "f"(d_qk[55]), "f"(c1024), "f"(bias1));
                float u3_13 = fmaxf(_fma_104, 1.2582912e+07f);
                uint32_t h_lo_13;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_lo_13) : "r"(__as_u32(u0_13)), "r"(__as_u32(u1_13)));
                uint32_t h_hi_13;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_hi_13) : "r"(__as_u32(u2_13)), "r"(__as_u32(u3_13)));
                uint32_t s1_a_6;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s1_a_6) : "r"(sum_h1), "r"(h_lo_13));
                uint32_t s1_b_6;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s1_b_6) : "r"(s1_a_6), "r"(h_hi_13));
                sum_h1 = s1_b_6;
                uint16_t _cvt_satfinite_e4m3x2_f16x2_106;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_106) : "r"(h_lo_13));
                uint16_t _cvt_satfinite_e4m3x2_f16x2_107;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_107) : "r"(h_hi_13));
                uint32_t _mov_b32_pack_u16x2_105;
                asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_105) : "h"(_cvt_satfinite_e4m3x2_f16x2_106), "h"(_cvt_satfinite_e4m3x2_f16x2_107));
                p8[13] = _mov_b32_pack_u16x2_105;
                float _fma_108;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_108) : "f"(d_qk[56]), "f"(c1024), "f"(bias0));
                float u0_14 = fmaxf(_fma_108, 1.2582912e+07f);
                float _fma_109;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_109) : "f"(d_qk[57]), "f"(c1024), "f"(bias0));
                float u1_14 = fmaxf(_fma_109, 1.2582912e+07f);
                float _fma_110;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_110) : "f"(d_qk[60]), "f"(c1024), "f"(bias0));
                float u2_14 = fmaxf(_fma_110, 1.2582912e+07f);
                float _fma_111;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_111) : "f"(d_qk[61]), "f"(c1024), "f"(bias0));
                float u3_14 = fmaxf(_fma_111, 1.2582912e+07f);
                uint32_t h_lo_14;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_lo_14) : "r"(__as_u32(u0_14)), "r"(__as_u32(u1_14)));
                uint32_t h_hi_14;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_hi_14) : "r"(__as_u32(u2_14)), "r"(__as_u32(u3_14)));
                uint32_t s0_a_7;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s0_a_7) : "r"(sum_h0), "r"(h_lo_14));
                uint32_t s0_b_7;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s0_b_7) : "r"(s0_a_7), "r"(h_hi_14));
                sum_h0 = s0_b_7;
                uint16_t _cvt_satfinite_e4m3x2_f16x2_113;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_113) : "r"(h_lo_14));
                uint16_t _cvt_satfinite_e4m3x2_f16x2_114;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_114) : "r"(h_hi_14));
                uint32_t _mov_b32_pack_u16x2_112;
                asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_112) : "h"(_cvt_satfinite_e4m3x2_f16x2_113), "h"(_cvt_satfinite_e4m3x2_f16x2_114));
                p8[14] = _mov_b32_pack_u16x2_112;
                float _fma_115;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_115) : "f"(d_qk[58]), "f"(c1024), "f"(bias1));
                float u0_15 = fmaxf(_fma_115, 1.2582912e+07f);
                float _fma_116;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_116) : "f"(d_qk[59]), "f"(c1024), "f"(bias1));
                float u1_15 = fmaxf(_fma_116, 1.2582912e+07f);
                float _fma_117;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_117) : "f"(d_qk[62]), "f"(c1024), "f"(bias1));
                float u2_15 = fmaxf(_fma_117, 1.2582912e+07f);
                float _fma_118;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_118) : "f"(d_qk[63]), "f"(c1024), "f"(bias1));
                float u3_15 = fmaxf(_fma_118, 1.2582912e+07f);
                uint32_t h_lo_15;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_lo_15) : "r"(__as_u32(u0_15)), "r"(__as_u32(u1_15)));
                uint32_t h_hi_15;
                asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h_hi_15) : "r"(__as_u32(u2_15)), "r"(__as_u32(u3_15)));
                uint32_t s1_a_7;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s1_a_7) : "r"(sum_h1), "r"(h_lo_15));
                uint32_t s1_b_7;
                asm("add.f16x2 %0, %1, %2;" : "=r"(s1_b_7) : "r"(s1_a_7), "r"(h_hi_15));
                sum_h1 = s1_b_7;
                uint16_t _cvt_satfinite_e4m3x2_f16x2_120;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_120) : "r"(h_lo_15));
                uint16_t _cvt_satfinite_e4m3x2_f16x2_121;
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_121) : "r"(h_hi_15));
                uint32_t _mov_b32_pack_u16x2_119;
                asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_119) : "h"(_cvt_satfinite_e4m3x2_f16x2_120), "h"(_cvt_satfinite_e4m3x2_f16x2_121));
                p8[15] = _mov_b32_pack_u16x2_119;
                float _cvt_f32_f16_122;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_cvt_f32_f16_122) : "h"((uint16_t)(sum_h0 & 65535)));
                float _cvt_f32_f16_123;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_cvt_f32_f16_123) : "h"((uint16_t)(sum_h0 >> 16)));
                float sum0 = _cvt_f32_f16_122 + _cvt_f32_f16_123;
                float _cvt_f32_f16_124;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_cvt_f32_f16_124) : "h"((uint16_t)(sum_h1 & 65535)));
                float _cvt_f32_f16_125;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_cvt_f32_f16_125) : "h"((uint16_t)(sum_h1 >> 16)));
                float sum1 = _cvt_f32_f16_124 + _cvt_f32_f16_125;
                float _shfl_xor_sync_126 = __shfl_xor_sync(0xFFFFFFFF, sum0, 1);
                sum0 = sum0 + _shfl_xor_sync_126;
                float _shfl_xor_sync_127 = __shfl_xor_sync(0xFFFFFFFF, sum0, 2);
                sum0 = sum0 + _shfl_xor_sync_127;
                float _shfl_xor_sync_128 = __shfl_xor_sync(0xFFFFFFFF, sum1, 1);
                sum1 = sum1 + _shfl_xor_sync_128;
                float _shfl_xor_sync_129 = __shfl_xor_sync(0xFFFFFFFF, sum1, 2);
                sum1 = sum1 + _shfl_xor_sync_129;
                mbarrier_wait(kv_full_addr + (kv_cur) * 8, _phase_kv_full);
                asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
                uint64_t _wgmma_desc_130 = (((uint64_t)(((kv_smem_addr + (unsigned int)(kv_cur * 16384))) >> 4) & 0x3FFFULL) | ((uint64_t)(0) << 16) | ((uint64_t)(64) << 32) | (1ULL << 62));
                uint64_t wgmma_bv = ((uint64_t)make_warp_uniform((uint32_t)(_wgmma_desc_130 >> 32)) << 32) | (uint64_t)make_warp_uniform((uint32_t)_wgmma_desc_130);
                asm volatile("{\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, 0, 1, 1;\n}\n"
                    : "+f"(d_qk[0]), "+f"(d_qk[1]), "+f"(d_qk[2]), "+f"(d_qk[3]), "+f"(d_qk[4]), "+f"(d_qk[5]), "+f"(d_qk[6]), "+f"(d_qk[7]), "+f"(d_qk[8]), "+f"(d_qk[9]), "+f"(d_qk[10]), "+f"(d_qk[11]), "+f"(d_qk[12]), "+f"(d_qk[13]), "+f"(d_qk[14]), "+f"(d_qk[15]), "+f"(d_qk[16]), "+f"(d_qk[17]), "+f"(d_qk[18]), "+f"(d_qk[19]), "+f"(d_qk[20]), "+f"(d_qk[21]), "+f"(d_qk[22]), "+f"(d_qk[23]), "+f"(d_qk[24]), "+f"(d_qk[25]), "+f"(d_qk[26]), "+f"(d_qk[27]), "+f"(d_qk[28]), "+f"(d_qk[29]), "+f"(d_qk[30]), "+f"(d_qk[31]), "+f"(d_qk[32]), "+f"(d_qk[33]), "+f"(d_qk[34]), "+f"(d_qk[35]), "+f"(d_qk[36]), "+f"(d_qk[37]), "+f"(d_qk[38]), "+f"(d_qk[39]), "+f"(d_qk[40]), "+f"(d_qk[41]), "+f"(d_qk[42]), "+f"(d_qk[43]), "+f"(d_qk[44]), "+f"(d_qk[45]), "+f"(d_qk[46]), "+f"(d_qk[47]), "+f"(d_qk[48]), "+f"(d_qk[49]), "+f"(d_qk[50]), "+f"(d_qk[51]), "+f"(d_qk[52]), "+f"(d_qk[53]), "+f"(d_qk[54]), "+f"(d_qk[55]), "+f"(d_qk[56]), "+f"(d_qk[57]), "+f"(d_qk[58]), "+f"(d_qk[59]), "+f"(d_qk[60]), "+f"(d_qk[61]), "+f"(d_qk[62]), "+f"(d_qk[63])
                    : "r"(p8[0]), "r"(p8[1]), "r"(p8[2]), "r"(p8[3]), "l"(wgmma_bv)
                    : "memory");
                asm volatile("{\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, 1, 1, 1;\n}\n"
                    : "+f"(d_qk[0]), "+f"(d_qk[1]), "+f"(d_qk[2]), "+f"(d_qk[3]), "+f"(d_qk[4]), "+f"(d_qk[5]), "+f"(d_qk[6]), "+f"(d_qk[7]), "+f"(d_qk[8]), "+f"(d_qk[9]), "+f"(d_qk[10]), "+f"(d_qk[11]), "+f"(d_qk[12]), "+f"(d_qk[13]), "+f"(d_qk[14]), "+f"(d_qk[15]), "+f"(d_qk[16]), "+f"(d_qk[17]), "+f"(d_qk[18]), "+f"(d_qk[19]), "+f"(d_qk[20]), "+f"(d_qk[21]), "+f"(d_qk[22]), "+f"(d_qk[23]), "+f"(d_qk[24]), "+f"(d_qk[25]), "+f"(d_qk[26]), "+f"(d_qk[27]), "+f"(d_qk[28]), "+f"(d_qk[29]), "+f"(d_qk[30]), "+f"(d_qk[31]), "+f"(d_qk[32]), "+f"(d_qk[33]), "+f"(d_qk[34]), "+f"(d_qk[35]), "+f"(d_qk[36]), "+f"(d_qk[37]), "+f"(d_qk[38]), "+f"(d_qk[39]), "+f"(d_qk[40]), "+f"(d_qk[41]), "+f"(d_qk[42]), "+f"(d_qk[43]), "+f"(d_qk[44]), "+f"(d_qk[45]), "+f"(d_qk[46]), "+f"(d_qk[47]), "+f"(d_qk[48]), "+f"(d_qk[49]), "+f"(d_qk[50]), "+f"(d_qk[51]), "+f"(d_qk[52]), "+f"(d_qk[53]), "+f"(d_qk[54]), "+f"(d_qk[55]), "+f"(d_qk[56]), "+f"(d_qk[57]), "+f"(d_qk[58]), "+f"(d_qk[59]), "+f"(d_qk[60]), "+f"(d_qk[61]), "+f"(d_qk[62]), "+f"(d_qk[63])
                    : "r"(p8[4]), "r"(p8[(4) + 1]), "r"(p8[(4) + 2]), "r"(p8[(4) + 3]), "l"(wgmma_bv + 2ull)
                    : "memory");
                asm volatile("{\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, 1, 1, 1;\n}\n"
                    : "+f"(d_qk[0]), "+f"(d_qk[1]), "+f"(d_qk[2]), "+f"(d_qk[3]), "+f"(d_qk[4]), "+f"(d_qk[5]), "+f"(d_qk[6]), "+f"(d_qk[7]), "+f"(d_qk[8]), "+f"(d_qk[9]), "+f"(d_qk[10]), "+f"(d_qk[11]), "+f"(d_qk[12]), "+f"(d_qk[13]), "+f"(d_qk[14]), "+f"(d_qk[15]), "+f"(d_qk[16]), "+f"(d_qk[17]), "+f"(d_qk[18]), "+f"(d_qk[19]), "+f"(d_qk[20]), "+f"(d_qk[21]), "+f"(d_qk[22]), "+f"(d_qk[23]), "+f"(d_qk[24]), "+f"(d_qk[25]), "+f"(d_qk[26]), "+f"(d_qk[27]), "+f"(d_qk[28]), "+f"(d_qk[29]), "+f"(d_qk[30]), "+f"(d_qk[31]), "+f"(d_qk[32]), "+f"(d_qk[33]), "+f"(d_qk[34]), "+f"(d_qk[35]), "+f"(d_qk[36]), "+f"(d_qk[37]), "+f"(d_qk[38]), "+f"(d_qk[39]), "+f"(d_qk[40]), "+f"(d_qk[41]), "+f"(d_qk[42]), "+f"(d_qk[43]), "+f"(d_qk[44]), "+f"(d_qk[45]), "+f"(d_qk[46]), "+f"(d_qk[47]), "+f"(d_qk[48]), "+f"(d_qk[49]), "+f"(d_qk[50]), "+f"(d_qk[51]), "+f"(d_qk[52]), "+f"(d_qk[53]), "+f"(d_qk[54]), "+f"(d_qk[55]), "+f"(d_qk[56]), "+f"(d_qk[57]), "+f"(d_qk[58]), "+f"(d_qk[59]), "+f"(d_qk[60]), "+f"(d_qk[61]), "+f"(d_qk[62]), "+f"(d_qk[63])
                    : "r"(p8[8]), "r"(p8[(8) + 1]), "r"(p8[(8) + 2]), "r"(p8[(8) + 3]), "l"(wgmma_bv + 4ull)
                    : "memory");
                asm volatile("{\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, 1, 1, 1;\n}\n"
                    : "+f"(d_qk[0]), "+f"(d_qk[1]), "+f"(d_qk[2]), "+f"(d_qk[3]), "+f"(d_qk[4]), "+f"(d_qk[5]), "+f"(d_qk[6]), "+f"(d_qk[7]), "+f"(d_qk[8]), "+f"(d_qk[9]), "+f"(d_qk[10]), "+f"(d_qk[11]), "+f"(d_qk[12]), "+f"(d_qk[13]), "+f"(d_qk[14]), "+f"(d_qk[15]), "+f"(d_qk[16]), "+f"(d_qk[17]), "+f"(d_qk[18]), "+f"(d_qk[19]), "+f"(d_qk[20]), "+f"(d_qk[21]), "+f"(d_qk[22]), "+f"(d_qk[23]), "+f"(d_qk[24]), "+f"(d_qk[25]), "+f"(d_qk[26]), "+f"(d_qk[27]), "+f"(d_qk[28]), "+f"(d_qk[29]), "+f"(d_qk[30]), "+f"(d_qk[31]), "+f"(d_qk[32]), "+f"(d_qk[33]), "+f"(d_qk[34]), "+f"(d_qk[35]), "+f"(d_qk[36]), "+f"(d_qk[37]), "+f"(d_qk[38]), "+f"(d_qk[39]), "+f"(d_qk[40]), "+f"(d_qk[41]), "+f"(d_qk[42]), "+f"(d_qk[43]), "+f"(d_qk[44]), "+f"(d_qk[45]), "+f"(d_qk[46]), "+f"(d_qk[47]), "+f"(d_qk[48]), "+f"(d_qk[49]), "+f"(d_qk[50]), "+f"(d_qk[51]), "+f"(d_qk[52]), "+f"(d_qk[53]), "+f"(d_qk[54]), "+f"(d_qk[55]), "+f"(d_qk[56]), "+f"(d_qk[57]), "+f"(d_qk[58]), "+f"(d_qk[59]), "+f"(d_qk[60]), "+f"(d_qk[61]), "+f"(d_qk[62]), "+f"(d_qk[63])
                    : "r"(p8[12]), "r"(p8[(12) + 1]), "r"(p8[(12) + 2]), "r"(p8[(12) + 3]), "l"(wgmma_bv + 6ull)
                    : "memory");
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
                row_sum0 = __fmaf_rn(row_sum0, alpha0, sum0);
                row_sum1 = __fmaf_rn(row_sum1, alpha1, sum1);
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                if (active_blocks > kt + 2) {
                    if (warp == 0) {
                        if (elect_sync()) {
                            int kn_tma_row = ((0) ? (kt + 2) / 2 * 128 : (kt + 2) * 128);
                            mbarrier_arrive_expect_tx(kv_full_addr + (kv_cur) * 8, 16384);
                            asm volatile(
                                "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                                " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                                :: "r"(kv_smem_addr + (unsigned int)(kv_cur * 16384)), "l"((&K8)), "r"(0), "r"(kn_tma_row), "r"(bh_kv),
                                   "r"(kv_full_addr + (kv_cur) * 8), "l"(0x14F0000000000000ULL) : "memory");
                        }
                    }
                }
                kv_cur += 1;
                if (kv_cur == 3) { kv_cur = 0; _phase_kv_full ^= 1; }
                int vm_base = (kbase + kt) * 128 + 2 * lane_q;
                if (any_rescale != 0) {
                    alignas(8) float vm_0[2];
                    {
                        float2 _v2_131 = *reinterpret_cast<const float2*>(v_mean_aux + vm_base + 0);
                        vm_0[0] = _v2_131.x;
                        vm_0[0 + 1] = _v2_131.y;
                    }
                    d_o[0] = __fmaf_rn(d_o[0], alpha0, __fmaf_rn(sum0, vm_0[0], d_qk[0]));
                    d_o[1] = __fmaf_rn(d_o[1], alpha0, __fmaf_rn(sum0, vm_0[1], d_qk[1]));
                    d_o[2] = __fmaf_rn(d_o[2], alpha1, __fmaf_rn(sum1, vm_0[0], d_qk[2]));
                    d_o[3] = __fmaf_rn(d_o[3], alpha1, __fmaf_rn(sum1, vm_0[1], d_qk[3]));
                    alignas(8) float vm_1[2];
                    {
                        float2 _v2_132 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 8) + 0);
                        vm_1[0] = _v2_132.x;
                        vm_1[0 + 1] = _v2_132.y;
                    }
                    d_o[4] = __fmaf_rn(d_o[4], alpha0, __fmaf_rn(sum0, vm_1[0], d_qk[4]));
                    d_o[5] = __fmaf_rn(d_o[5], alpha0, __fmaf_rn(sum0, vm_1[1], d_qk[5]));
                    d_o[6] = __fmaf_rn(d_o[6], alpha1, __fmaf_rn(sum1, vm_1[0], d_qk[6]));
                    d_o[7] = __fmaf_rn(d_o[7], alpha1, __fmaf_rn(sum1, vm_1[1], d_qk[7]));
                    alignas(8) float vm_2[2];
                    {
                        float2 _v2_133 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 16) + 0);
                        vm_2[0] = _v2_133.x;
                        vm_2[0 + 1] = _v2_133.y;
                    }
                    d_o[8] = __fmaf_rn(d_o[8], alpha0, __fmaf_rn(sum0, vm_2[0], d_qk[8]));
                    d_o[9] = __fmaf_rn(d_o[9], alpha0, __fmaf_rn(sum0, vm_2[1], d_qk[9]));
                    d_o[10] = __fmaf_rn(d_o[10], alpha1, __fmaf_rn(sum1, vm_2[0], d_qk[10]));
                    d_o[11] = __fmaf_rn(d_o[11], alpha1, __fmaf_rn(sum1, vm_2[1], d_qk[11]));
                    alignas(8) float vm_3[2];
                    {
                        float2 _v2_134 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 24) + 0);
                        vm_3[0] = _v2_134.x;
                        vm_3[0 + 1] = _v2_134.y;
                    }
                    d_o[12] = __fmaf_rn(d_o[12], alpha0, __fmaf_rn(sum0, vm_3[0], d_qk[12]));
                    d_o[13] = __fmaf_rn(d_o[13], alpha0, __fmaf_rn(sum0, vm_3[1], d_qk[13]));
                    d_o[14] = __fmaf_rn(d_o[14], alpha1, __fmaf_rn(sum1, vm_3[0], d_qk[14]));
                    d_o[15] = __fmaf_rn(d_o[15], alpha1, __fmaf_rn(sum1, vm_3[1], d_qk[15]));
                    alignas(8) float vm_4[2];
                    {
                        float2 _v2_135 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 32) + 0);
                        vm_4[0] = _v2_135.x;
                        vm_4[0 + 1] = _v2_135.y;
                    }
                    d_o[16] = __fmaf_rn(d_o[16], alpha0, __fmaf_rn(sum0, vm_4[0], d_qk[16]));
                    d_o[17] = __fmaf_rn(d_o[17], alpha0, __fmaf_rn(sum0, vm_4[1], d_qk[17]));
                    d_o[18] = __fmaf_rn(d_o[18], alpha1, __fmaf_rn(sum1, vm_4[0], d_qk[18]));
                    d_o[19] = __fmaf_rn(d_o[19], alpha1, __fmaf_rn(sum1, vm_4[1], d_qk[19]));
                    alignas(8) float vm_5[2];
                    {
                        float2 _v2_136 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 40) + 0);
                        vm_5[0] = _v2_136.x;
                        vm_5[0 + 1] = _v2_136.y;
                    }
                    d_o[20] = __fmaf_rn(d_o[20], alpha0, __fmaf_rn(sum0, vm_5[0], d_qk[20]));
                    d_o[21] = __fmaf_rn(d_o[21], alpha0, __fmaf_rn(sum0, vm_5[1], d_qk[21]));
                    d_o[22] = __fmaf_rn(d_o[22], alpha1, __fmaf_rn(sum1, vm_5[0], d_qk[22]));
                    d_o[23] = __fmaf_rn(d_o[23], alpha1, __fmaf_rn(sum1, vm_5[1], d_qk[23]));
                    alignas(8) float vm_6[2];
                    {
                        float2 _v2_137 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 48) + 0);
                        vm_6[0] = _v2_137.x;
                        vm_6[0 + 1] = _v2_137.y;
                    }
                    d_o[24] = __fmaf_rn(d_o[24], alpha0, __fmaf_rn(sum0, vm_6[0], d_qk[24]));
                    d_o[25] = __fmaf_rn(d_o[25], alpha0, __fmaf_rn(sum0, vm_6[1], d_qk[25]));
                    d_o[26] = __fmaf_rn(d_o[26], alpha1, __fmaf_rn(sum1, vm_6[0], d_qk[26]));
                    d_o[27] = __fmaf_rn(d_o[27], alpha1, __fmaf_rn(sum1, vm_6[1], d_qk[27]));
                    alignas(8) float vm_7[2];
                    {
                        float2 _v2_138 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 56) + 0);
                        vm_7[0] = _v2_138.x;
                        vm_7[0 + 1] = _v2_138.y;
                    }
                    d_o[28] = __fmaf_rn(d_o[28], alpha0, __fmaf_rn(sum0, vm_7[0], d_qk[28]));
                    d_o[29] = __fmaf_rn(d_o[29], alpha0, __fmaf_rn(sum0, vm_7[1], d_qk[29]));
                    d_o[30] = __fmaf_rn(d_o[30], alpha1, __fmaf_rn(sum1, vm_7[0], d_qk[30]));
                    d_o[31] = __fmaf_rn(d_o[31], alpha1, __fmaf_rn(sum1, vm_7[1], d_qk[31]));
                    alignas(8) float vm_8[2];
                    {
                        float2 _v2_139 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 64) + 0);
                        vm_8[0] = _v2_139.x;
                        vm_8[0 + 1] = _v2_139.y;
                    }
                    d_o[32] = __fmaf_rn(d_o[32], alpha0, __fmaf_rn(sum0, vm_8[0], d_qk[32]));
                    d_o[33] = __fmaf_rn(d_o[33], alpha0, __fmaf_rn(sum0, vm_8[1], d_qk[33]));
                    d_o[34] = __fmaf_rn(d_o[34], alpha1, __fmaf_rn(sum1, vm_8[0], d_qk[34]));
                    d_o[35] = __fmaf_rn(d_o[35], alpha1, __fmaf_rn(sum1, vm_8[1], d_qk[35]));
                    alignas(8) float vm_9[2];
                    {
                        float2 _v2_140 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 72) + 0);
                        vm_9[0] = _v2_140.x;
                        vm_9[0 + 1] = _v2_140.y;
                    }
                    d_o[36] = __fmaf_rn(d_o[36], alpha0, __fmaf_rn(sum0, vm_9[0], d_qk[36]));
                    d_o[37] = __fmaf_rn(d_o[37], alpha0, __fmaf_rn(sum0, vm_9[1], d_qk[37]));
                    d_o[38] = __fmaf_rn(d_o[38], alpha1, __fmaf_rn(sum1, vm_9[0], d_qk[38]));
                    d_o[39] = __fmaf_rn(d_o[39], alpha1, __fmaf_rn(sum1, vm_9[1], d_qk[39]));
                    alignas(8) float vm_10[2];
                    {
                        float2 _v2_141 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 80) + 0);
                        vm_10[0] = _v2_141.x;
                        vm_10[0 + 1] = _v2_141.y;
                    }
                    d_o[40] = __fmaf_rn(d_o[40], alpha0, __fmaf_rn(sum0, vm_10[0], d_qk[40]));
                    d_o[41] = __fmaf_rn(d_o[41], alpha0, __fmaf_rn(sum0, vm_10[1], d_qk[41]));
                    d_o[42] = __fmaf_rn(d_o[42], alpha1, __fmaf_rn(sum1, vm_10[0], d_qk[42]));
                    d_o[43] = __fmaf_rn(d_o[43], alpha1, __fmaf_rn(sum1, vm_10[1], d_qk[43]));
                    alignas(8) float vm_11[2];
                    {
                        float2 _v2_142 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 88) + 0);
                        vm_11[0] = _v2_142.x;
                        vm_11[0 + 1] = _v2_142.y;
                    }
                    d_o[44] = __fmaf_rn(d_o[44], alpha0, __fmaf_rn(sum0, vm_11[0], d_qk[44]));
                    d_o[45] = __fmaf_rn(d_o[45], alpha0, __fmaf_rn(sum0, vm_11[1], d_qk[45]));
                    d_o[46] = __fmaf_rn(d_o[46], alpha1, __fmaf_rn(sum1, vm_11[0], d_qk[46]));
                    d_o[47] = __fmaf_rn(d_o[47], alpha1, __fmaf_rn(sum1, vm_11[1], d_qk[47]));
                    alignas(8) float vm_12[2];
                    {
                        float2 _v2_143 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 96) + 0);
                        vm_12[0] = _v2_143.x;
                        vm_12[0 + 1] = _v2_143.y;
                    }
                    d_o[48] = __fmaf_rn(d_o[48], alpha0, __fmaf_rn(sum0, vm_12[0], d_qk[48]));
                    d_o[49] = __fmaf_rn(d_o[49], alpha0, __fmaf_rn(sum0, vm_12[1], d_qk[49]));
                    d_o[50] = __fmaf_rn(d_o[50], alpha1, __fmaf_rn(sum1, vm_12[0], d_qk[50]));
                    d_o[51] = __fmaf_rn(d_o[51], alpha1, __fmaf_rn(sum1, vm_12[1], d_qk[51]));
                    alignas(8) float vm_13[2];
                    {
                        float2 _v2_144 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 104) + 0);
                        vm_13[0] = _v2_144.x;
                        vm_13[0 + 1] = _v2_144.y;
                    }
                    d_o[52] = __fmaf_rn(d_o[52], alpha0, __fmaf_rn(sum0, vm_13[0], d_qk[52]));
                    d_o[53] = __fmaf_rn(d_o[53], alpha0, __fmaf_rn(sum0, vm_13[1], d_qk[53]));
                    d_o[54] = __fmaf_rn(d_o[54], alpha1, __fmaf_rn(sum1, vm_13[0], d_qk[54]));
                    d_o[55] = __fmaf_rn(d_o[55], alpha1, __fmaf_rn(sum1, vm_13[1], d_qk[55]));
                    alignas(8) float vm_14[2];
                    {
                        float2 _v2_145 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 112) + 0);
                        vm_14[0] = _v2_145.x;
                        vm_14[0 + 1] = _v2_145.y;
                    }
                    d_o[56] = __fmaf_rn(d_o[56], alpha0, __fmaf_rn(sum0, vm_14[0], d_qk[56]));
                    d_o[57] = __fmaf_rn(d_o[57], alpha0, __fmaf_rn(sum0, vm_14[1], d_qk[57]));
                    d_o[58] = __fmaf_rn(d_o[58], alpha1, __fmaf_rn(sum1, vm_14[0], d_qk[58]));
                    d_o[59] = __fmaf_rn(d_o[59], alpha1, __fmaf_rn(sum1, vm_14[1], d_qk[59]));
                    alignas(8) float vm_15[2];
                    {
                        float2 _v2_146 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 120) + 0);
                        vm_15[0] = _v2_146.x;
                        vm_15[0 + 1] = _v2_146.y;
                    }
                    d_o[60] = __fmaf_rn(d_o[60], alpha0, __fmaf_rn(sum0, vm_15[0], d_qk[60]));
                    d_o[61] = __fmaf_rn(d_o[61], alpha0, __fmaf_rn(sum0, vm_15[1], d_qk[61]));
                    d_o[62] = __fmaf_rn(d_o[62], alpha1, __fmaf_rn(sum1, vm_15[0], d_qk[62]));
                    d_o[63] = __fmaf_rn(d_o[63], alpha1, __fmaf_rn(sum1, vm_15[1], d_qk[63]));
                } else {
                    alignas(8) float vm_16[2];
                    {
                        float2 _v2_147 = *reinterpret_cast<const float2*>(v_mean_aux + vm_base + 0);
                        vm_16[0] = _v2_147.x;
                        vm_16[0 + 1] = _v2_147.y;
                    }
                    d_o[0] = d_o[0] + __fmaf_rn(sum0, vm_16[0], d_qk[0]);
                    d_o[1] = d_o[1] + __fmaf_rn(sum0, vm_16[1], d_qk[1]);
                    d_o[2] = d_o[2] + __fmaf_rn(sum1, vm_16[0], d_qk[2]);
                    d_o[3] = d_o[3] + __fmaf_rn(sum1, vm_16[1], d_qk[3]);
                    alignas(8) float vm_17[2];
                    {
                        float2 _v2_148 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 8) + 0);
                        vm_17[0] = _v2_148.x;
                        vm_17[0 + 1] = _v2_148.y;
                    }
                    d_o[4] = d_o[4] + __fmaf_rn(sum0, vm_17[0], d_qk[4]);
                    d_o[5] = d_o[5] + __fmaf_rn(sum0, vm_17[1], d_qk[5]);
                    d_o[6] = d_o[6] + __fmaf_rn(sum1, vm_17[0], d_qk[6]);
                    d_o[7] = d_o[7] + __fmaf_rn(sum1, vm_17[1], d_qk[7]);
                    alignas(8) float vm_18[2];
                    {
                        float2 _v2_149 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 16) + 0);
                        vm_18[0] = _v2_149.x;
                        vm_18[0 + 1] = _v2_149.y;
                    }
                    d_o[8] = d_o[8] + __fmaf_rn(sum0, vm_18[0], d_qk[8]);
                    d_o[9] = d_o[9] + __fmaf_rn(sum0, vm_18[1], d_qk[9]);
                    d_o[10] = d_o[10] + __fmaf_rn(sum1, vm_18[0], d_qk[10]);
                    d_o[11] = d_o[11] + __fmaf_rn(sum1, vm_18[1], d_qk[11]);
                    alignas(8) float vm_19[2];
                    {
                        float2 _v2_150 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 24) + 0);
                        vm_19[0] = _v2_150.x;
                        vm_19[0 + 1] = _v2_150.y;
                    }
                    d_o[12] = d_o[12] + __fmaf_rn(sum0, vm_19[0], d_qk[12]);
                    d_o[13] = d_o[13] + __fmaf_rn(sum0, vm_19[1], d_qk[13]);
                    d_o[14] = d_o[14] + __fmaf_rn(sum1, vm_19[0], d_qk[14]);
                    d_o[15] = d_o[15] + __fmaf_rn(sum1, vm_19[1], d_qk[15]);
                    alignas(8) float vm_20[2];
                    {
                        float2 _v2_151 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 32) + 0);
                        vm_20[0] = _v2_151.x;
                        vm_20[0 + 1] = _v2_151.y;
                    }
                    d_o[16] = d_o[16] + __fmaf_rn(sum0, vm_20[0], d_qk[16]);
                    d_o[17] = d_o[17] + __fmaf_rn(sum0, vm_20[1], d_qk[17]);
                    d_o[18] = d_o[18] + __fmaf_rn(sum1, vm_20[0], d_qk[18]);
                    d_o[19] = d_o[19] + __fmaf_rn(sum1, vm_20[1], d_qk[19]);
                    alignas(8) float vm_21[2];
                    {
                        float2 _v2_152 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 40) + 0);
                        vm_21[0] = _v2_152.x;
                        vm_21[0 + 1] = _v2_152.y;
                    }
                    d_o[20] = d_o[20] + __fmaf_rn(sum0, vm_21[0], d_qk[20]);
                    d_o[21] = d_o[21] + __fmaf_rn(sum0, vm_21[1], d_qk[21]);
                    d_o[22] = d_o[22] + __fmaf_rn(sum1, vm_21[0], d_qk[22]);
                    d_o[23] = d_o[23] + __fmaf_rn(sum1, vm_21[1], d_qk[23]);
                    alignas(8) float vm_22[2];
                    {
                        float2 _v2_153 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 48) + 0);
                        vm_22[0] = _v2_153.x;
                        vm_22[0 + 1] = _v2_153.y;
                    }
                    d_o[24] = d_o[24] + __fmaf_rn(sum0, vm_22[0], d_qk[24]);
                    d_o[25] = d_o[25] + __fmaf_rn(sum0, vm_22[1], d_qk[25]);
                    d_o[26] = d_o[26] + __fmaf_rn(sum1, vm_22[0], d_qk[26]);
                    d_o[27] = d_o[27] + __fmaf_rn(sum1, vm_22[1], d_qk[27]);
                    alignas(8) float vm_23[2];
                    {
                        float2 _v2_154 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 56) + 0);
                        vm_23[0] = _v2_154.x;
                        vm_23[0 + 1] = _v2_154.y;
                    }
                    d_o[28] = d_o[28] + __fmaf_rn(sum0, vm_23[0], d_qk[28]);
                    d_o[29] = d_o[29] + __fmaf_rn(sum0, vm_23[1], d_qk[29]);
                    d_o[30] = d_o[30] + __fmaf_rn(sum1, vm_23[0], d_qk[30]);
                    d_o[31] = d_o[31] + __fmaf_rn(sum1, vm_23[1], d_qk[31]);
                    alignas(8) float vm_24[2];
                    {
                        float2 _v2_155 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 64) + 0);
                        vm_24[0] = _v2_155.x;
                        vm_24[0 + 1] = _v2_155.y;
                    }
                    d_o[32] = d_o[32] + __fmaf_rn(sum0, vm_24[0], d_qk[32]);
                    d_o[33] = d_o[33] + __fmaf_rn(sum0, vm_24[1], d_qk[33]);
                    d_o[34] = d_o[34] + __fmaf_rn(sum1, vm_24[0], d_qk[34]);
                    d_o[35] = d_o[35] + __fmaf_rn(sum1, vm_24[1], d_qk[35]);
                    alignas(8) float vm_25[2];
                    {
                        float2 _v2_156 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 72) + 0);
                        vm_25[0] = _v2_156.x;
                        vm_25[0 + 1] = _v2_156.y;
                    }
                    d_o[36] = d_o[36] + __fmaf_rn(sum0, vm_25[0], d_qk[36]);
                    d_o[37] = d_o[37] + __fmaf_rn(sum0, vm_25[1], d_qk[37]);
                    d_o[38] = d_o[38] + __fmaf_rn(sum1, vm_25[0], d_qk[38]);
                    d_o[39] = d_o[39] + __fmaf_rn(sum1, vm_25[1], d_qk[39]);
                    alignas(8) float vm_26[2];
                    {
                        float2 _v2_157 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 80) + 0);
                        vm_26[0] = _v2_157.x;
                        vm_26[0 + 1] = _v2_157.y;
                    }
                    d_o[40] = d_o[40] + __fmaf_rn(sum0, vm_26[0], d_qk[40]);
                    d_o[41] = d_o[41] + __fmaf_rn(sum0, vm_26[1], d_qk[41]);
                    d_o[42] = d_o[42] + __fmaf_rn(sum1, vm_26[0], d_qk[42]);
                    d_o[43] = d_o[43] + __fmaf_rn(sum1, vm_26[1], d_qk[43]);
                    alignas(8) float vm_27[2];
                    {
                        float2 _v2_158 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 88) + 0);
                        vm_27[0] = _v2_158.x;
                        vm_27[0 + 1] = _v2_158.y;
                    }
                    d_o[44] = d_o[44] + __fmaf_rn(sum0, vm_27[0], d_qk[44]);
                    d_o[45] = d_o[45] + __fmaf_rn(sum0, vm_27[1], d_qk[45]);
                    d_o[46] = d_o[46] + __fmaf_rn(sum1, vm_27[0], d_qk[46]);
                    d_o[47] = d_o[47] + __fmaf_rn(sum1, vm_27[1], d_qk[47]);
                    alignas(8) float vm_28[2];
                    {
                        float2 _v2_159 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 96) + 0);
                        vm_28[0] = _v2_159.x;
                        vm_28[0 + 1] = _v2_159.y;
                    }
                    d_o[48] = d_o[48] + __fmaf_rn(sum0, vm_28[0], d_qk[48]);
                    d_o[49] = d_o[49] + __fmaf_rn(sum0, vm_28[1], d_qk[49]);
                    d_o[50] = d_o[50] + __fmaf_rn(sum1, vm_28[0], d_qk[50]);
                    d_o[51] = d_o[51] + __fmaf_rn(sum1, vm_28[1], d_qk[51]);
                    alignas(8) float vm_29[2];
                    {
                        float2 _v2_160 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 104) + 0);
                        vm_29[0] = _v2_160.x;
                        vm_29[0 + 1] = _v2_160.y;
                    }
                    d_o[52] = d_o[52] + __fmaf_rn(sum0, vm_29[0], d_qk[52]);
                    d_o[53] = d_o[53] + __fmaf_rn(sum0, vm_29[1], d_qk[53]);
                    d_o[54] = d_o[54] + __fmaf_rn(sum1, vm_29[0], d_qk[54]);
                    d_o[55] = d_o[55] + __fmaf_rn(sum1, vm_29[1], d_qk[55]);
                    alignas(8) float vm_30[2];
                    {
                        float2 _v2_161 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 112) + 0);
                        vm_30[0] = _v2_161.x;
                        vm_30[0 + 1] = _v2_161.y;
                    }
                    d_o[56] = d_o[56] + __fmaf_rn(sum0, vm_30[0], d_qk[56]);
                    d_o[57] = d_o[57] + __fmaf_rn(sum0, vm_30[1], d_qk[57]);
                    d_o[58] = d_o[58] + __fmaf_rn(sum1, vm_30[0], d_qk[58]);
                    d_o[59] = d_o[59] + __fmaf_rn(sum1, vm_30[1], d_qk[59]);
                    alignas(8) float vm_31[2];
                    {
                        float2 _v2_162 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 120) + 0);
                        vm_31[0] = _v2_162.x;
                        vm_31[0 + 1] = _v2_162.y;
                    }
                    d_o[60] = d_o[60] + __fmaf_rn(sum0, vm_31[0], d_qk[60]);
                    d_o[61] = d_o[61] + __fmaf_rn(sum0, vm_31[1], d_qk[61]);
                    d_o[62] = d_o[62] + __fmaf_rn(sum1, vm_31[0], d_qk[62]);
                    d_o[63] = d_o[63] + __fmaf_rn(sum1, vm_31[1], d_qk[63]);
                }
            }
        }
        int has_m0 = ((row_sum0 > 0.0f) ? 1 : 0);
        int has_m1 = ((row_sum1 > 0.0f) ? 1 : 0);
        float _rcp_163 = approx_rcp(row_sum0);
        float inv0 = ((has_m0 == 1) ? _rcp_163 : 0.0f);
        float _rcp_164 = approx_rcp(row_sum1);
        float inv1 = ((has_m1 == 1) ? _rcp_164 : 0.0f);
        int o_base = ((is_varlen != 0) ? q_start * o_stride_s : batch * o_stride_b) + h_q * o_stride_h;
        int o_row0 = o_base + row0 * o_stride_s + 2 * lane_q;
        int o_row1 = o_row0 + 8 * o_stride_s;
        int vs_base = bh_kv * 128 + 2 * lane_q;
        alignas(8) float vs_0[2];
        {
            float2 _v2_165 = *reinterpret_cast<const float2*>(v_scale + vs_base + 0);
            vs_0[0] = _v2_165.x;
            vs_0[0 + 1] = _v2_165.y;
        }
        o_tmp[0] = d_o[0] * inv0 * vs_0[0];
        o_tmp[1] = d_o[1] * inv0 * vs_0[1];
        o_tmp[2] = d_o[2] * inv1 * vs_0[0];
        o_tmp[3] = d_o[3] * inv1 * vs_0[1];
        if (row0 < s_q) {
            alignas(8) unsigned int packed0_0[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 0], o_tmp[_lp*2+1 + 0]));
                packed0_0[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + o_row0)[0] = reinterpret_cast<unsigned*>(packed0_0)[0];
        }
        if (row1 < s_q) {
            alignas(8) unsigned int packed1_0[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 2], o_tmp[_lp*2+1 + 2]));
                packed1_0[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + o_row1)[0] = reinterpret_cast<unsigned*>(packed1_0)[0];
        }
        alignas(8) float vs_1[2];
        {
            float2 _v2_166 = *reinterpret_cast<const float2*>(v_scale + (vs_base + 8) + 0);
            vs_1[0] = _v2_166.x;
            vs_1[0 + 1] = _v2_166.y;
        }
        o_tmp[0] = d_o[4] * inv0 * vs_1[0];
        o_tmp[1] = d_o[5] * inv0 * vs_1[1];
        o_tmp[2] = d_o[6] * inv1 * vs_1[0];
        o_tmp[3] = d_o[7] * inv1 * vs_1[1];
        if (row0 < s_q) {
            alignas(8) unsigned int packed0_1[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 0], o_tmp[_lp*2+1 + 0]));
                packed0_1[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row0 + 8))[0] = reinterpret_cast<unsigned*>(packed0_1)[0];
        }
        if (row1 < s_q) {
            alignas(8) unsigned int packed1_1[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 2], o_tmp[_lp*2+1 + 2]));
                packed1_1[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row1 + 8))[0] = reinterpret_cast<unsigned*>(packed1_1)[0];
        }
        alignas(8) float vs_2[2];
        {
            float2 _v2_167 = *reinterpret_cast<const float2*>(v_scale + (vs_base + 16) + 0);
            vs_2[0] = _v2_167.x;
            vs_2[0 + 1] = _v2_167.y;
        }
        o_tmp[0] = d_o[8] * inv0 * vs_2[0];
        o_tmp[1] = d_o[9] * inv0 * vs_2[1];
        o_tmp[2] = d_o[10] * inv1 * vs_2[0];
        o_tmp[3] = d_o[11] * inv1 * vs_2[1];
        if (row0 < s_q) {
            alignas(8) unsigned int packed0_2[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 0], o_tmp[_lp*2+1 + 0]));
                packed0_2[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row0 + 16))[0] = reinterpret_cast<unsigned*>(packed0_2)[0];
        }
        if (row1 < s_q) {
            alignas(8) unsigned int packed1_2[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 2], o_tmp[_lp*2+1 + 2]));
                packed1_2[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row1 + 16))[0] = reinterpret_cast<unsigned*>(packed1_2)[0];
        }
        alignas(8) float vs_3[2];
        {
            float2 _v2_168 = *reinterpret_cast<const float2*>(v_scale + (vs_base + 24) + 0);
            vs_3[0] = _v2_168.x;
            vs_3[0 + 1] = _v2_168.y;
        }
        o_tmp[0] = d_o[12] * inv0 * vs_3[0];
        o_tmp[1] = d_o[13] * inv0 * vs_3[1];
        o_tmp[2] = d_o[14] * inv1 * vs_3[0];
        o_tmp[3] = d_o[15] * inv1 * vs_3[1];
        if (row0 < s_q) {
            alignas(8) unsigned int packed0_3[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 0], o_tmp[_lp*2+1 + 0]));
                packed0_3[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row0 + 24))[0] = reinterpret_cast<unsigned*>(packed0_3)[0];
        }
        if (row1 < s_q) {
            alignas(8) unsigned int packed1_3[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 2], o_tmp[_lp*2+1 + 2]));
                packed1_3[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row1 + 24))[0] = reinterpret_cast<unsigned*>(packed1_3)[0];
        }
        alignas(8) float vs_4[2];
        {
            float2 _v2_169 = *reinterpret_cast<const float2*>(v_scale + (vs_base + 32) + 0);
            vs_4[0] = _v2_169.x;
            vs_4[0 + 1] = _v2_169.y;
        }
        o_tmp[0] = d_o[16] * inv0 * vs_4[0];
        o_tmp[1] = d_o[17] * inv0 * vs_4[1];
        o_tmp[2] = d_o[18] * inv1 * vs_4[0];
        o_tmp[3] = d_o[19] * inv1 * vs_4[1];
        if (row0 < s_q) {
            alignas(8) unsigned int packed0_4[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 0], o_tmp[_lp*2+1 + 0]));
                packed0_4[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row0 + 32))[0] = reinterpret_cast<unsigned*>(packed0_4)[0];
        }
        if (row1 < s_q) {
            alignas(8) unsigned int packed1_4[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 2], o_tmp[_lp*2+1 + 2]));
                packed1_4[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row1 + 32))[0] = reinterpret_cast<unsigned*>(packed1_4)[0];
        }
        alignas(8) float vs_5[2];
        {
            float2 _v2_170 = *reinterpret_cast<const float2*>(v_scale + (vs_base + 40) + 0);
            vs_5[0] = _v2_170.x;
            vs_5[0 + 1] = _v2_170.y;
        }
        o_tmp[0] = d_o[20] * inv0 * vs_5[0];
        o_tmp[1] = d_o[21] * inv0 * vs_5[1];
        o_tmp[2] = d_o[22] * inv1 * vs_5[0];
        o_tmp[3] = d_o[23] * inv1 * vs_5[1];
        if (row0 < s_q) {
            alignas(8) unsigned int packed0_5[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 0], o_tmp[_lp*2+1 + 0]));
                packed0_5[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row0 + 40))[0] = reinterpret_cast<unsigned*>(packed0_5)[0];
        }
        if (row1 < s_q) {
            alignas(8) unsigned int packed1_5[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 2], o_tmp[_lp*2+1 + 2]));
                packed1_5[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row1 + 40))[0] = reinterpret_cast<unsigned*>(packed1_5)[0];
        }
        alignas(8) float vs_6[2];
        {
            float2 _v2_171 = *reinterpret_cast<const float2*>(v_scale + (vs_base + 48) + 0);
            vs_6[0] = _v2_171.x;
            vs_6[0 + 1] = _v2_171.y;
        }
        o_tmp[0] = d_o[24] * inv0 * vs_6[0];
        o_tmp[1] = d_o[25] * inv0 * vs_6[1];
        o_tmp[2] = d_o[26] * inv1 * vs_6[0];
        o_tmp[3] = d_o[27] * inv1 * vs_6[1];
        if (row0 < s_q) {
            alignas(8) unsigned int packed0_6[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 0], o_tmp[_lp*2+1 + 0]));
                packed0_6[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row0 + 48))[0] = reinterpret_cast<unsigned*>(packed0_6)[0];
        }
        if (row1 < s_q) {
            alignas(8) unsigned int packed1_6[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 2], o_tmp[_lp*2+1 + 2]));
                packed1_6[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row1 + 48))[0] = reinterpret_cast<unsigned*>(packed1_6)[0];
        }
        alignas(8) float vs_7[2];
        {
            float2 _v2_172 = *reinterpret_cast<const float2*>(v_scale + (vs_base + 56) + 0);
            vs_7[0] = _v2_172.x;
            vs_7[0 + 1] = _v2_172.y;
        }
        o_tmp[0] = d_o[28] * inv0 * vs_7[0];
        o_tmp[1] = d_o[29] * inv0 * vs_7[1];
        o_tmp[2] = d_o[30] * inv1 * vs_7[0];
        o_tmp[3] = d_o[31] * inv1 * vs_7[1];
        if (row0 < s_q) {
            alignas(8) unsigned int packed0_7[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 0], o_tmp[_lp*2+1 + 0]));
                packed0_7[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row0 + 56))[0] = reinterpret_cast<unsigned*>(packed0_7)[0];
        }
        if (row1 < s_q) {
            alignas(8) unsigned int packed1_7[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 2], o_tmp[_lp*2+1 + 2]));
                packed1_7[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row1 + 56))[0] = reinterpret_cast<unsigned*>(packed1_7)[0];
        }
        alignas(8) float vs_8[2];
        {
            float2 _v2_173 = *reinterpret_cast<const float2*>(v_scale + (vs_base + 64) + 0);
            vs_8[0] = _v2_173.x;
            vs_8[0 + 1] = _v2_173.y;
        }
        o_tmp[0] = d_o[32] * inv0 * vs_8[0];
        o_tmp[1] = d_o[33] * inv0 * vs_8[1];
        o_tmp[2] = d_o[34] * inv1 * vs_8[0];
        o_tmp[3] = d_o[35] * inv1 * vs_8[1];
        if (row0 < s_q) {
            alignas(8) unsigned int packed0_8[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 0], o_tmp[_lp*2+1 + 0]));
                packed0_8[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row0 + 64))[0] = reinterpret_cast<unsigned*>(packed0_8)[0];
        }
        if (row1 < s_q) {
            alignas(8) unsigned int packed1_8[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 2], o_tmp[_lp*2+1 + 2]));
                packed1_8[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row1 + 64))[0] = reinterpret_cast<unsigned*>(packed1_8)[0];
        }
        alignas(8) float vs_9[2];
        {
            float2 _v2_174 = *reinterpret_cast<const float2*>(v_scale + (vs_base + 72) + 0);
            vs_9[0] = _v2_174.x;
            vs_9[0 + 1] = _v2_174.y;
        }
        o_tmp[0] = d_o[36] * inv0 * vs_9[0];
        o_tmp[1] = d_o[37] * inv0 * vs_9[1];
        o_tmp[2] = d_o[38] * inv1 * vs_9[0];
        o_tmp[3] = d_o[39] * inv1 * vs_9[1];
        if (row0 < s_q) {
            alignas(8) unsigned int packed0_9[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 0], o_tmp[_lp*2+1 + 0]));
                packed0_9[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row0 + 72))[0] = reinterpret_cast<unsigned*>(packed0_9)[0];
        }
        if (row1 < s_q) {
            alignas(8) unsigned int packed1_9[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 2], o_tmp[_lp*2+1 + 2]));
                packed1_9[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row1 + 72))[0] = reinterpret_cast<unsigned*>(packed1_9)[0];
        }
        alignas(8) float vs_10[2];
        {
            float2 _v2_175 = *reinterpret_cast<const float2*>(v_scale + (vs_base + 80) + 0);
            vs_10[0] = _v2_175.x;
            vs_10[0 + 1] = _v2_175.y;
        }
        o_tmp[0] = d_o[40] * inv0 * vs_10[0];
        o_tmp[1] = d_o[41] * inv0 * vs_10[1];
        o_tmp[2] = d_o[42] * inv1 * vs_10[0];
        o_tmp[3] = d_o[43] * inv1 * vs_10[1];
        if (row0 < s_q) {
            alignas(8) unsigned int packed0_10[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 0], o_tmp[_lp*2+1 + 0]));
                packed0_10[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row0 + 80))[0] = reinterpret_cast<unsigned*>(packed0_10)[0];
        }
        if (row1 < s_q) {
            alignas(8) unsigned int packed1_10[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 2], o_tmp[_lp*2+1 + 2]));
                packed1_10[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row1 + 80))[0] = reinterpret_cast<unsigned*>(packed1_10)[0];
        }
        alignas(8) float vs_11[2];
        {
            float2 _v2_176 = *reinterpret_cast<const float2*>(v_scale + (vs_base + 88) + 0);
            vs_11[0] = _v2_176.x;
            vs_11[0 + 1] = _v2_176.y;
        }
        o_tmp[0] = d_o[44] * inv0 * vs_11[0];
        o_tmp[1] = d_o[45] * inv0 * vs_11[1];
        o_tmp[2] = d_o[46] * inv1 * vs_11[0];
        o_tmp[3] = d_o[47] * inv1 * vs_11[1];
        if (row0 < s_q) {
            alignas(8) unsigned int packed0_11[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 0], o_tmp[_lp*2+1 + 0]));
                packed0_11[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row0 + 88))[0] = reinterpret_cast<unsigned*>(packed0_11)[0];
        }
        if (row1 < s_q) {
            alignas(8) unsigned int packed1_11[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 2], o_tmp[_lp*2+1 + 2]));
                packed1_11[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row1 + 88))[0] = reinterpret_cast<unsigned*>(packed1_11)[0];
        }
        alignas(8) float vs_12[2];
        {
            float2 _v2_177 = *reinterpret_cast<const float2*>(v_scale + (vs_base + 96) + 0);
            vs_12[0] = _v2_177.x;
            vs_12[0 + 1] = _v2_177.y;
        }
        o_tmp[0] = d_o[48] * inv0 * vs_12[0];
        o_tmp[1] = d_o[49] * inv0 * vs_12[1];
        o_tmp[2] = d_o[50] * inv1 * vs_12[0];
        o_tmp[3] = d_o[51] * inv1 * vs_12[1];
        if (row0 < s_q) {
            alignas(8) unsigned int packed0_12[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 0], o_tmp[_lp*2+1 + 0]));
                packed0_12[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row0 + 96))[0] = reinterpret_cast<unsigned*>(packed0_12)[0];
        }
        if (row1 < s_q) {
            alignas(8) unsigned int packed1_12[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 2], o_tmp[_lp*2+1 + 2]));
                packed1_12[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row1 + 96))[0] = reinterpret_cast<unsigned*>(packed1_12)[0];
        }
        alignas(8) float vs_13[2];
        {
            float2 _v2_178 = *reinterpret_cast<const float2*>(v_scale + (vs_base + 104) + 0);
            vs_13[0] = _v2_178.x;
            vs_13[0 + 1] = _v2_178.y;
        }
        o_tmp[0] = d_o[52] * inv0 * vs_13[0];
        o_tmp[1] = d_o[53] * inv0 * vs_13[1];
        o_tmp[2] = d_o[54] * inv1 * vs_13[0];
        o_tmp[3] = d_o[55] * inv1 * vs_13[1];
        if (row0 < s_q) {
            alignas(8) unsigned int packed0_13[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 0], o_tmp[_lp*2+1 + 0]));
                packed0_13[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row0 + 104))[0] = reinterpret_cast<unsigned*>(packed0_13)[0];
        }
        if (row1 < s_q) {
            alignas(8) unsigned int packed1_13[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 2], o_tmp[_lp*2+1 + 2]));
                packed1_13[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row1 + 104))[0] = reinterpret_cast<unsigned*>(packed1_13)[0];
        }
        alignas(8) float vs_14[2];
        {
            float2 _v2_179 = *reinterpret_cast<const float2*>(v_scale + (vs_base + 112) + 0);
            vs_14[0] = _v2_179.x;
            vs_14[0 + 1] = _v2_179.y;
        }
        o_tmp[0] = d_o[56] * inv0 * vs_14[0];
        o_tmp[1] = d_o[57] * inv0 * vs_14[1];
        o_tmp[2] = d_o[58] * inv1 * vs_14[0];
        o_tmp[3] = d_o[59] * inv1 * vs_14[1];
        if (row0 < s_q) {
            alignas(8) unsigned int packed0_14[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 0], o_tmp[_lp*2+1 + 0]));
                packed0_14[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row0 + 112))[0] = reinterpret_cast<unsigned*>(packed0_14)[0];
        }
        if (row1 < s_q) {
            alignas(8) unsigned int packed1_14[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 2], o_tmp[_lp*2+1 + 2]));
                packed1_14[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row1 + 112))[0] = reinterpret_cast<unsigned*>(packed1_14)[0];
        }
        alignas(8) float vs_15[2];
        {
            float2 _v2_180 = *reinterpret_cast<const float2*>(v_scale + (vs_base + 120) + 0);
            vs_15[0] = _v2_180.x;
            vs_15[0 + 1] = _v2_180.y;
        }
        o_tmp[0] = d_o[60] * inv0 * vs_15[0];
        o_tmp[1] = d_o[61] * inv0 * vs_15[1];
        o_tmp[2] = d_o[62] * inv1 * vs_15[0];
        o_tmp[3] = d_o[63] * inv1 * vs_15[1];
        if (row0 < s_q) {
            alignas(8) unsigned int packed0_15[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 0], o_tmp[_lp*2+1 + 0]));
                packed0_15[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row0 + 120))[0] = reinterpret_cast<unsigned*>(packed0_15)[0];
        }
        if (row1 < s_q) {
            alignas(8) unsigned int packed1_15[1];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 2], o_tmp[_lp*2+1 + 2]));
                packed1_15[_lp] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<unsigned*>(O + (o_row1 + 120))[0] = reinterpret_cast<unsigned*>(packed1_15)[0];
        }
    }

    // Cleanup
    __syncthreads();
}

} // extern "C"
