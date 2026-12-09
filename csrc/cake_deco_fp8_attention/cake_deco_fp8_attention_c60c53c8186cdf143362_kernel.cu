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

#define LAUNCH_MIN_BLOCKS 4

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
kernel_cake_deco_fp8_attention_c60c53c8186cdf143362(const __grid_constant__ CUtensorMap Q8, unsigned int* __restrict__ QC8, const __grid_constant__ CUtensorMap K8, const __grid_constant__ CUtensorMap KC8, const __grid_constant__ CUtensorMap VT8, __nv_bfloat16* __restrict__ O, float* __restrict__ q_scale, float* __restrict__ k_scale, float* __restrict__ v_scale, float* __restrict__ v_mean_aux, int* __restrict__ cu_seqlens_q, int* __restrict__ cu_seqlens_kv, int seqlen_q, int seqlen_kv, int num_q_heads, int num_kv_heads, int num_q_blocks, int num_kv_blocks, int is_causal, int is_varlen, int o_stride_b, int o_stride_s, int o_stride_h, float softmax_scale_log2)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int mbar_base = smem;
    #define q_ready_addr (mbar_base + 0)
    #define k_full_addr (mbar_base + 8)
    #define vt_full_addr (mbar_base + 16)
    #define kc_full_addr (mbar_base + 32)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    uint8_t* q_smem = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int q_smem_addr = smem + 1024;
    uint8_t* k_smem = reinterpret_cast<uint8_t*>(smem_raw + 9216);
    const int k_smem_addr = smem + 9216;
    uint8_t* vt_smem = reinterpret_cast<uint8_t*>(smem_raw + 25600);
    const int vt_smem_addr = smem + 25600;
    uint8_t* kc_smem = reinterpret_cast<uint8_t*>(smem_raw + 41984);
    const int kc_smem_addr = smem + 41984;

    // Mbarrier init (5 barriers at smem_raw[0..40))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // q_ready: 1 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            // k_full: 1 barriers, init_count=1
            mbarrier_init(smem + 8, 1);
            // vt_full: 2 barriers, init_count=1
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
    int bh_total = gridDim.x / nq_max;
    int qi = ((is_causal != 0) ? nq_max - 1 - bid / bh_total : bid % nq_max);
    int bh_q = ((is_causal != 0) ? bid % bh_total : bid / nq_max);
    int batch = bh_q / num_q_heads;
    int h_q = bh_q % num_q_heads;
    int group = num_q_heads / num_kv_heads;
    int h_kv = h_q / group;
    int bh_kv = batch * num_kv_heads + h_kv;
    int q_start = ((is_varlen != 0) ? cu_seqlens_q[batch] : 0);
    int s_q = ((is_varlen != 0) ? cu_seqlens_q[batch + 1] - q_start : seqlen_q);
    int s_kv = ((is_varlen != 0) ? cu_seqlens_kv[batch + 1] - cu_seqlens_kv[batch] : seqlen_kv);
    int q_row_start = qi * 64;
    unsigned int _phase_k_full_0 = 0;
    unsigned int _phase_kc_full_0 = 0;
    unsigned int _phase_vt_full = 0;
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
        alignas(8) float d_o[32];
        alignas(8) float d_qk[64];
        alignas(8) float d_pv[32];
        alignas(8) unsigned int p8[16];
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
        float row_max0 = -CUDART_INF_F;
        float row_max1 = -CUDART_INF_F;
        float row_sum0 = 0.0f;
        float row_sum1 = 0.0f;
        if (active_blocks > 0) {
            if (warp == 0) {
                if (elect_sync()) {
                    int q_tma_row = ((1) ? qi / 2 * 64 : q_row_start);
                    mbarrier_arrive_expect_tx(q_ready_addr, 8192);
                    asm volatile(
                        "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                        :: "r"(q_smem_addr), "l"((&Q8)), "r"(0), "r"(q_tma_row), "r"(bh_q),
                           "r"(q_ready_addr), "l"(0x12F0000000000000ULL) : "memory");
                    mbarrier_arrive_expect_tx(k_full_addr, 16384);
                    asm volatile(
                        "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                        :: "r"(k_smem_addr), "l"((&K8)), "r"(0), "r"(0), "r"(bh_kv),
                           "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    mbarrier_arrive_expect_tx(vt_full_addr, 8192);
                    asm volatile(
                        "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                        :: "r"(vt_smem_addr), "l"((&VT8)), "r"(0), "r"(0), "r"(bh_kv),
                           "r"(vt_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                    if (active_blocks > 1) {
                        mbarrier_arrive_expect_tx(vt_full_addr + 8, 8192);
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(vt_smem_addr + 8192), "l"((&VT8)), "r"(128), "r"(0), "r"(bh_kv),
                               "r"(vt_full_addr + 8), "l"(0x14F0000000000000ULL) : "memory");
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
            int vt_cur = 0;
            #pragma unroll 1
            for (int kt = 0; kt < active_blocks; kt++) {
                float c_tile = cq * k_scale[kbase + kt];
                if ((kt & 1) == 0) {
                    mbarrier_wait(k_full_addr, _phase_k_full_0);
                }
                if ((kt & 1) == 0) {
                    mbarrier_wait(kc_full_addr, _phase_kc_full_0);
                }
                asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
                uint64_t _wgmma_desc_1 = (((uint64_t)(((k_smem_addr)) >> 4) & 0x3FFFULL) | ((uint64_t)(0) << 16) | ((uint64_t)(64) << 32) | (1ULL << 62));
                uint64_t wgmma_bk = ((uint64_t)make_warp_uniform((uint32_t)(_wgmma_desc_1 >> 32)) << 32) | (uint64_t)make_warp_uniform((uint32_t)_wgmma_desc_1);
                int q_sub = qi & 1;
                int k_sub = kt & 1;
                if (q_sub == 0) {
                    if (k_sub == 0) {
                        asm volatile("{\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 0, 1, 1;\n}\n"
                            : "+f"(d_qk[0]), "+f"(d_qk[1]), "+f"(d_qk[2]), "+f"(d_qk[3]), "+f"(d_qk[4]), "+f"(d_qk[5]), "+f"(d_qk[6]), "+f"(d_qk[7]), "+f"(d_qk[8]), "+f"(d_qk[9]), "+f"(d_qk[10]), "+f"(d_qk[11]), "+f"(d_qk[12]), "+f"(d_qk[13]), "+f"(d_qk[14]), "+f"(d_qk[15]), "+f"(d_qk[16]), "+f"(d_qk[17]), "+f"(d_qk[18]), "+f"(d_qk[19]), "+f"(d_qk[20]), "+f"(d_qk[21]), "+f"(d_qk[22]), "+f"(d_qk[23]), "+f"(d_qk[24]), "+f"(d_qk[25]), "+f"(d_qk[26]), "+f"(d_qk[27]), "+f"(d_qk[28]), "+f"(d_qk[29]), "+f"(d_qk[30]), "+f"(d_qk[31]), "+f"(d_qk[32]), "+f"(d_qk[33]), "+f"(d_qk[34]), "+f"(d_qk[35]), "+f"(d_qk[36]), "+f"(d_qk[37]), "+f"(d_qk[38]), "+f"(d_qk[39]), "+f"(d_qk[40]), "+f"(d_qk[41]), "+f"(d_qk[42]), "+f"(d_qk[43]), "+f"(d_qk[44]), "+f"(d_qk[45]), "+f"(d_qk[46]), "+f"(d_qk[47]), "+f"(d_qk[48]), "+f"(d_qk[49]), "+f"(d_qk[50]), "+f"(d_qk[51]), "+f"(d_qk[52]), "+f"(d_qk[53]), "+f"(d_qk[54]), "+f"(d_qk[55]), "+f"(d_qk[56]), "+f"(d_qk[57]), "+f"(d_qk[58]), "+f"(d_qk[59]), "+f"(d_qk[60]), "+f"(d_qk[61]), "+f"(d_qk[62]), "+f"(d_qk[63])
                            : "l"(wgmma_aq), "l"(wgmma_bk)
                            : "memory");
                        asm volatile("{\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 1, 1, 1;\n}\n"
                            : "+f"(d_qk[0]), "+f"(d_qk[1]), "+f"(d_qk[2]), "+f"(d_qk[3]), "+f"(d_qk[4]), "+f"(d_qk[5]), "+f"(d_qk[6]), "+f"(d_qk[7]), "+f"(d_qk[8]), "+f"(d_qk[9]), "+f"(d_qk[10]), "+f"(d_qk[11]), "+f"(d_qk[12]), "+f"(d_qk[13]), "+f"(d_qk[14]), "+f"(d_qk[15]), "+f"(d_qk[16]), "+f"(d_qk[17]), "+f"(d_qk[18]), "+f"(d_qk[19]), "+f"(d_qk[20]), "+f"(d_qk[21]), "+f"(d_qk[22]), "+f"(d_qk[23]), "+f"(d_qk[24]), "+f"(d_qk[25]), "+f"(d_qk[26]), "+f"(d_qk[27]), "+f"(d_qk[28]), "+f"(d_qk[29]), "+f"(d_qk[30]), "+f"(d_qk[31]), "+f"(d_qk[32]), "+f"(d_qk[33]), "+f"(d_qk[34]), "+f"(d_qk[35]), "+f"(d_qk[36]), "+f"(d_qk[37]), "+f"(d_qk[38]), "+f"(d_qk[39]), "+f"(d_qk[40]), "+f"(d_qk[41]), "+f"(d_qk[42]), "+f"(d_qk[43]), "+f"(d_qk[44]), "+f"(d_qk[45]), "+f"(d_qk[46]), "+f"(d_qk[47]), "+f"(d_qk[48]), "+f"(d_qk[49]), "+f"(d_qk[50]), "+f"(d_qk[51]), "+f"(d_qk[52]), "+f"(d_qk[53]), "+f"(d_qk[54]), "+f"(d_qk[55]), "+f"(d_qk[56]), "+f"(d_qk[57]), "+f"(d_qk[58]), "+f"(d_qk[59]), "+f"(d_qk[60]), "+f"(d_qk[61]), "+f"(d_qk[62]), "+f"(d_qk[63])
                            : "l"(wgmma_aq + 2ull), "l"(wgmma_bk + 2ull)
                            : "memory");
                    }
                    if (k_sub == 1) {
                        asm volatile("{\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 0, 1, 1;\n}\n"
                            : "+f"(d_qk[0]), "+f"(d_qk[1]), "+f"(d_qk[2]), "+f"(d_qk[3]), "+f"(d_qk[4]), "+f"(d_qk[5]), "+f"(d_qk[6]), "+f"(d_qk[7]), "+f"(d_qk[8]), "+f"(d_qk[9]), "+f"(d_qk[10]), "+f"(d_qk[11]), "+f"(d_qk[12]), "+f"(d_qk[13]), "+f"(d_qk[14]), "+f"(d_qk[15]), "+f"(d_qk[16]), "+f"(d_qk[17]), "+f"(d_qk[18]), "+f"(d_qk[19]), "+f"(d_qk[20]), "+f"(d_qk[21]), "+f"(d_qk[22]), "+f"(d_qk[23]), "+f"(d_qk[24]), "+f"(d_qk[25]), "+f"(d_qk[26]), "+f"(d_qk[27]), "+f"(d_qk[28]), "+f"(d_qk[29]), "+f"(d_qk[30]), "+f"(d_qk[31]), "+f"(d_qk[32]), "+f"(d_qk[33]), "+f"(d_qk[34]), "+f"(d_qk[35]), "+f"(d_qk[36]), "+f"(d_qk[37]), "+f"(d_qk[38]), "+f"(d_qk[39]), "+f"(d_qk[40]), "+f"(d_qk[41]), "+f"(d_qk[42]), "+f"(d_qk[43]), "+f"(d_qk[44]), "+f"(d_qk[45]), "+f"(d_qk[46]), "+f"(d_qk[47]), "+f"(d_qk[48]), "+f"(d_qk[49]), "+f"(d_qk[50]), "+f"(d_qk[51]), "+f"(d_qk[52]), "+f"(d_qk[53]), "+f"(d_qk[54]), "+f"(d_qk[55]), "+f"(d_qk[56]), "+f"(d_qk[57]), "+f"(d_qk[58]), "+f"(d_qk[59]), "+f"(d_qk[60]), "+f"(d_qk[61]), "+f"(d_qk[62]), "+f"(d_qk[63])
                            : "l"(wgmma_aq), "l"(wgmma_bk + 4ull)
                            : "memory");
                        asm volatile("{\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 1, 1, 1;\n}\n"
                            : "+f"(d_qk[0]), "+f"(d_qk[1]), "+f"(d_qk[2]), "+f"(d_qk[3]), "+f"(d_qk[4]), "+f"(d_qk[5]), "+f"(d_qk[6]), "+f"(d_qk[7]), "+f"(d_qk[8]), "+f"(d_qk[9]), "+f"(d_qk[10]), "+f"(d_qk[11]), "+f"(d_qk[12]), "+f"(d_qk[13]), "+f"(d_qk[14]), "+f"(d_qk[15]), "+f"(d_qk[16]), "+f"(d_qk[17]), "+f"(d_qk[18]), "+f"(d_qk[19]), "+f"(d_qk[20]), "+f"(d_qk[21]), "+f"(d_qk[22]), "+f"(d_qk[23]), "+f"(d_qk[24]), "+f"(d_qk[25]), "+f"(d_qk[26]), "+f"(d_qk[27]), "+f"(d_qk[28]), "+f"(d_qk[29]), "+f"(d_qk[30]), "+f"(d_qk[31]), "+f"(d_qk[32]), "+f"(d_qk[33]), "+f"(d_qk[34]), "+f"(d_qk[35]), "+f"(d_qk[36]), "+f"(d_qk[37]), "+f"(d_qk[38]), "+f"(d_qk[39]), "+f"(d_qk[40]), "+f"(d_qk[41]), "+f"(d_qk[42]), "+f"(d_qk[43]), "+f"(d_qk[44]), "+f"(d_qk[45]), "+f"(d_qk[46]), "+f"(d_qk[47]), "+f"(d_qk[48]), "+f"(d_qk[49]), "+f"(d_qk[50]), "+f"(d_qk[51]), "+f"(d_qk[52]), "+f"(d_qk[53]), "+f"(d_qk[54]), "+f"(d_qk[55]), "+f"(d_qk[56]), "+f"(d_qk[57]), "+f"(d_qk[58]), "+f"(d_qk[59]), "+f"(d_qk[60]), "+f"(d_qk[61]), "+f"(d_qk[62]), "+f"(d_qk[63])
                            : "l"(wgmma_aq + 2ull), "l"(wgmma_bk + 6ull)
                            : "memory");
                    }
                }
                if (q_sub == 1) {
                    if (k_sub == 0) {
                        asm volatile("{\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 0, 1, 1;\n}\n"
                            : "+f"(d_qk[0]), "+f"(d_qk[1]), "+f"(d_qk[2]), "+f"(d_qk[3]), "+f"(d_qk[4]), "+f"(d_qk[5]), "+f"(d_qk[6]), "+f"(d_qk[7]), "+f"(d_qk[8]), "+f"(d_qk[9]), "+f"(d_qk[10]), "+f"(d_qk[11]), "+f"(d_qk[12]), "+f"(d_qk[13]), "+f"(d_qk[14]), "+f"(d_qk[15]), "+f"(d_qk[16]), "+f"(d_qk[17]), "+f"(d_qk[18]), "+f"(d_qk[19]), "+f"(d_qk[20]), "+f"(d_qk[21]), "+f"(d_qk[22]), "+f"(d_qk[23]), "+f"(d_qk[24]), "+f"(d_qk[25]), "+f"(d_qk[26]), "+f"(d_qk[27]), "+f"(d_qk[28]), "+f"(d_qk[29]), "+f"(d_qk[30]), "+f"(d_qk[31]), "+f"(d_qk[32]), "+f"(d_qk[33]), "+f"(d_qk[34]), "+f"(d_qk[35]), "+f"(d_qk[36]), "+f"(d_qk[37]), "+f"(d_qk[38]), "+f"(d_qk[39]), "+f"(d_qk[40]), "+f"(d_qk[41]), "+f"(d_qk[42]), "+f"(d_qk[43]), "+f"(d_qk[44]), "+f"(d_qk[45]), "+f"(d_qk[46]), "+f"(d_qk[47]), "+f"(d_qk[48]), "+f"(d_qk[49]), "+f"(d_qk[50]), "+f"(d_qk[51]), "+f"(d_qk[52]), "+f"(d_qk[53]), "+f"(d_qk[54]), "+f"(d_qk[55]), "+f"(d_qk[56]), "+f"(d_qk[57]), "+f"(d_qk[58]), "+f"(d_qk[59]), "+f"(d_qk[60]), "+f"(d_qk[61]), "+f"(d_qk[62]), "+f"(d_qk[63])
                            : "l"(wgmma_aq + 4ull), "l"(wgmma_bk)
                            : "memory");
                        asm volatile("{\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 1, 1, 1;\n}\n"
                            : "+f"(d_qk[0]), "+f"(d_qk[1]), "+f"(d_qk[2]), "+f"(d_qk[3]), "+f"(d_qk[4]), "+f"(d_qk[5]), "+f"(d_qk[6]), "+f"(d_qk[7]), "+f"(d_qk[8]), "+f"(d_qk[9]), "+f"(d_qk[10]), "+f"(d_qk[11]), "+f"(d_qk[12]), "+f"(d_qk[13]), "+f"(d_qk[14]), "+f"(d_qk[15]), "+f"(d_qk[16]), "+f"(d_qk[17]), "+f"(d_qk[18]), "+f"(d_qk[19]), "+f"(d_qk[20]), "+f"(d_qk[21]), "+f"(d_qk[22]), "+f"(d_qk[23]), "+f"(d_qk[24]), "+f"(d_qk[25]), "+f"(d_qk[26]), "+f"(d_qk[27]), "+f"(d_qk[28]), "+f"(d_qk[29]), "+f"(d_qk[30]), "+f"(d_qk[31]), "+f"(d_qk[32]), "+f"(d_qk[33]), "+f"(d_qk[34]), "+f"(d_qk[35]), "+f"(d_qk[36]), "+f"(d_qk[37]), "+f"(d_qk[38]), "+f"(d_qk[39]), "+f"(d_qk[40]), "+f"(d_qk[41]), "+f"(d_qk[42]), "+f"(d_qk[43]), "+f"(d_qk[44]), "+f"(d_qk[45]), "+f"(d_qk[46]), "+f"(d_qk[47]), "+f"(d_qk[48]), "+f"(d_qk[49]), "+f"(d_qk[50]), "+f"(d_qk[51]), "+f"(d_qk[52]), "+f"(d_qk[53]), "+f"(d_qk[54]), "+f"(d_qk[55]), "+f"(d_qk[56]), "+f"(d_qk[57]), "+f"(d_qk[58]), "+f"(d_qk[59]), "+f"(d_qk[60]), "+f"(d_qk[61]), "+f"(d_qk[62]), "+f"(d_qk[63])
                            : "l"(wgmma_aq + 6ull), "l"(wgmma_bk + 2ull)
                            : "memory");
                    }
                    if (k_sub == 1) {
                        asm volatile("{\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 0, 1, 1;\n}\n"
                            : "+f"(d_qk[0]), "+f"(d_qk[1]), "+f"(d_qk[2]), "+f"(d_qk[3]), "+f"(d_qk[4]), "+f"(d_qk[5]), "+f"(d_qk[6]), "+f"(d_qk[7]), "+f"(d_qk[8]), "+f"(d_qk[9]), "+f"(d_qk[10]), "+f"(d_qk[11]), "+f"(d_qk[12]), "+f"(d_qk[13]), "+f"(d_qk[14]), "+f"(d_qk[15]), "+f"(d_qk[16]), "+f"(d_qk[17]), "+f"(d_qk[18]), "+f"(d_qk[19]), "+f"(d_qk[20]), "+f"(d_qk[21]), "+f"(d_qk[22]), "+f"(d_qk[23]), "+f"(d_qk[24]), "+f"(d_qk[25]), "+f"(d_qk[26]), "+f"(d_qk[27]), "+f"(d_qk[28]), "+f"(d_qk[29]), "+f"(d_qk[30]), "+f"(d_qk[31]), "+f"(d_qk[32]), "+f"(d_qk[33]), "+f"(d_qk[34]), "+f"(d_qk[35]), "+f"(d_qk[36]), "+f"(d_qk[37]), "+f"(d_qk[38]), "+f"(d_qk[39]), "+f"(d_qk[40]), "+f"(d_qk[41]), "+f"(d_qk[42]), "+f"(d_qk[43]), "+f"(d_qk[44]), "+f"(d_qk[45]), "+f"(d_qk[46]), "+f"(d_qk[47]), "+f"(d_qk[48]), "+f"(d_qk[49]), "+f"(d_qk[50]), "+f"(d_qk[51]), "+f"(d_qk[52]), "+f"(d_qk[53]), "+f"(d_qk[54]), "+f"(d_qk[55]), "+f"(d_qk[56]), "+f"(d_qk[57]), "+f"(d_qk[58]), "+f"(d_qk[59]), "+f"(d_qk[60]), "+f"(d_qk[61]), "+f"(d_qk[62]), "+f"(d_qk[63])
                            : "l"(wgmma_aq + 4ull), "l"(wgmma_bk + 4ull)
                            : "memory");
                        asm volatile("{\nwgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, 1, 1, 1;\n}\n"
                            : "+f"(d_qk[0]), "+f"(d_qk[1]), "+f"(d_qk[2]), "+f"(d_qk[3]), "+f"(d_qk[4]), "+f"(d_qk[5]), "+f"(d_qk[6]), "+f"(d_qk[7]), "+f"(d_qk[8]), "+f"(d_qk[9]), "+f"(d_qk[10]), "+f"(d_qk[11]), "+f"(d_qk[12]), "+f"(d_qk[13]), "+f"(d_qk[14]), "+f"(d_qk[15]), "+f"(d_qk[16]), "+f"(d_qk[17]), "+f"(d_qk[18]), "+f"(d_qk[19]), "+f"(d_qk[20]), "+f"(d_qk[21]), "+f"(d_qk[22]), "+f"(d_qk[23]), "+f"(d_qk[24]), "+f"(d_qk[25]), "+f"(d_qk[26]), "+f"(d_qk[27]), "+f"(d_qk[28]), "+f"(d_qk[29]), "+f"(d_qk[30]), "+f"(d_qk[31]), "+f"(d_qk[32]), "+f"(d_qk[33]), "+f"(d_qk[34]), "+f"(d_qk[35]), "+f"(d_qk[36]), "+f"(d_qk[37]), "+f"(d_qk[38]), "+f"(d_qk[39]), "+f"(d_qk[40]), "+f"(d_qk[41]), "+f"(d_qk[42]), "+f"(d_qk[43]), "+f"(d_qk[44]), "+f"(d_qk[45]), "+f"(d_qk[46]), "+f"(d_qk[47]), "+f"(d_qk[48]), "+f"(d_qk[49]), "+f"(d_qk[50]), "+f"(d_qk[51]), "+f"(d_qk[52]), "+f"(d_qk[53]), "+f"(d_qk[54]), "+f"(d_qk[55]), "+f"(d_qk[56]), "+f"(d_qk[57]), "+f"(d_qk[58]), "+f"(d_qk[59]), "+f"(d_qk[60]), "+f"(d_qk[61]), "+f"(d_qk[62]), "+f"(d_qk[63])
                            : "l"(wgmma_aq + 6ull), "l"(wgmma_bk + 6ull)
                            : "memory");
                    }
                }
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
                            if ((kt & 1) == 1) {
                                mbarrier_arrive_expect_tx(k_full_addr, 16384);
                                asm volatile(
                                    "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                                    " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                                    :: "r"(k_smem_addr), "l"((&K8)), "r"(0), "r"((kt + 1) / 2 * 128), "r"(bh_kv),
                                       "r"(k_full_addr), "l"(0x14F0000000000000ULL) : "memory");
                            }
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
                if ((kt & 1) == 1) {
                    _phase_k_full_0 ^= 1;
                }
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
                    #pragma unroll
                    for (int k1 = 0; k1 < 64; k1++) {
                        int key_id = key_base + 8 * (k1 >> 2) + (k1 & 1);
                        int r_lim = (((k1 & 3) < 2) ? lim0 : lim1);
                        d_qk[k1] = ((key_id >= r_lim) ? -CUDART_INF_F : d_qk[k1]);
                    }
                }
                float mx0 = -CUDART_INF_F;
                float mx1 = -CUDART_INF_F;
                #pragma unroll
                for (int t = 0; t < 16; t++) {
                    mx0 = fmaxf(mx0, fmaxf(d_qk[4 * t], d_qk[1 + 4 * t]));
                    mx1 = fmaxf(mx1, fmaxf(d_qk[2 + 4 * t], d_qk[3 + 4 * t]));
                }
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
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    int i0 = 8 * k;
                    float _fma_10;
                    asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_10) : "f"(d_qk[i0]), "f"(c1024), "f"(bias0));
                    float u0 = fmaxf(_fma_10, 1.2582912e+07f);
                    float _fma_11;
                    asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_11) : "f"(d_qk[i0 + 1]), "f"(c1024), "f"(bias0));
                    float u1 = fmaxf(_fma_11, 1.2582912e+07f);
                    float _fma_12;
                    asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_12) : "f"(d_qk[i0 + 4]), "f"(c1024), "f"(bias0));
                    float u2 = fmaxf(_fma_12, 1.2582912e+07f);
                    float _fma_13;
                    asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_13) : "f"(d_qk[i0 + 5]), "f"(c1024), "f"(bias0));
                    float u3 = fmaxf(_fma_13, 1.2582912e+07f);
                    uint32_t h0_lo;
                    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h0_lo) : "r"(__as_u32(u0)), "r"(__as_u32(u1)));
                    uint32_t h0_hi;
                    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h0_hi) : "r"(__as_u32(u2)), "r"(__as_u32(u3)));
                    uint32_t s0_a;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(s0_a) : "r"(sum_h0), "r"(h0_lo));
                    uint32_t s0_b;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(s0_b) : "r"(s0_a), "r"(h0_hi));
                    sum_h0 = s0_b;
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_15;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_15) : "r"(h0_lo));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_16;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_16) : "r"(h0_hi));
                    uint32_t _mov_b32_pack_u16x2_14;
                    asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_14) : "h"(_cvt_satfinite_e4m3x2_f16x2_15), "h"(_cvt_satfinite_e4m3x2_f16x2_16));
                    p8[2 * k] = _mov_b32_pack_u16x2_14;
                    float _fma_17;
                    asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_17) : "f"(d_qk[i0 + 2]), "f"(c1024), "f"(bias1));
                    float v0 = fmaxf(_fma_17, 1.2582912e+07f);
                    float _fma_18;
                    asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_18) : "f"(d_qk[i0 + 3]), "f"(c1024), "f"(bias1));
                    float v1 = fmaxf(_fma_18, 1.2582912e+07f);
                    float _fma_19;
                    asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_19) : "f"(d_qk[i0 + 6]), "f"(c1024), "f"(bias1));
                    float v2 = fmaxf(_fma_19, 1.2582912e+07f);
                    float _fma_20;
                    asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_20) : "f"(d_qk[i0 + 7]), "f"(c1024), "f"(bias1));
                    float v3 = fmaxf(_fma_20, 1.2582912e+07f);
                    uint32_t h1_lo;
                    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h1_lo) : "r"(__as_u32(v0)), "r"(__as_u32(v1)));
                    uint32_t h1_hi;
                    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(h1_hi) : "r"(__as_u32(v2)), "r"(__as_u32(v3)));
                    uint32_t s1_a;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(s1_a) : "r"(sum_h1), "r"(h1_lo));
                    uint32_t s1_b;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(s1_b) : "r"(s1_a), "r"(h1_hi));
                    sum_h1 = s1_b;
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_22;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_22) : "r"(h1_lo));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_23;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_23) : "r"(h1_hi));
                    uint32_t _mov_b32_pack_u16x2_21;
                    asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_21) : "h"(_cvt_satfinite_e4m3x2_f16x2_22), "h"(_cvt_satfinite_e4m3x2_f16x2_23));
                    p8[2 * k + 1] = _mov_b32_pack_u16x2_21;
                }
                float _cvt_f32_f16_24;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_cvt_f32_f16_24) : "h"((uint16_t)(sum_h0 & 65535)));
                float _cvt_f32_f16_25;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_cvt_f32_f16_25) : "h"((uint16_t)(sum_h0 >> 16)));
                float sum0 = _cvt_f32_f16_24 + _cvt_f32_f16_25;
                float _cvt_f32_f16_26;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_cvt_f32_f16_26) : "h"((uint16_t)(sum_h1 & 65535)));
                float _cvt_f32_f16_27;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_cvt_f32_f16_27) : "h"((uint16_t)(sum_h1 >> 16)));
                float sum1 = _cvt_f32_f16_26 + _cvt_f32_f16_27;
                float _shfl_xor_sync_28 = __shfl_xor_sync(0xFFFFFFFF, sum0, 1);
                sum0 = sum0 + _shfl_xor_sync_28;
                float _shfl_xor_sync_29 = __shfl_xor_sync(0xFFFFFFFF, sum0, 2);
                sum0 = sum0 + _shfl_xor_sync_29;
                float _shfl_xor_sync_30 = __shfl_xor_sync(0xFFFFFFFF, sum1, 1);
                sum1 = sum1 + _shfl_xor_sync_30;
                float _shfl_xor_sync_31 = __shfl_xor_sync(0xFFFFFFFF, sum1, 2);
                sum1 = sum1 + _shfl_xor_sync_31;
                mbarrier_wait(vt_full_addr + (vt_cur) * 8, _phase_vt_full);
                asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
                uint64_t _wgmma_desc_32 = (((uint64_t)(((vt_smem_addr + (unsigned int)(vt_cur * 8192))) >> 4) & 0x3FFFULL) | ((uint64_t)(0) << 16) | ((uint64_t)(64) << 32) | (1ULL << 62));
                uint64_t wgmma_bv = ((uint64_t)make_warp_uniform((uint32_t)(_wgmma_desc_32 >> 32)) << 32) | (uint64_t)make_warp_uniform((uint32_t)_wgmma_desc_32);
                asm volatile("{\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1;\n}\n"
                    : "+f"(d_pv[0]), "+f"(d_pv[1]), "+f"(d_pv[2]), "+f"(d_pv[3]), "+f"(d_pv[4]), "+f"(d_pv[5]), "+f"(d_pv[6]), "+f"(d_pv[7]), "+f"(d_pv[8]), "+f"(d_pv[9]), "+f"(d_pv[10]), "+f"(d_pv[11]), "+f"(d_pv[12]), "+f"(d_pv[13]), "+f"(d_pv[14]), "+f"(d_pv[15]), "+f"(d_pv[16]), "+f"(d_pv[17]), "+f"(d_pv[18]), "+f"(d_pv[19]), "+f"(d_pv[20]), "+f"(d_pv[21]), "+f"(d_pv[22]), "+f"(d_pv[23]), "+f"(d_pv[24]), "+f"(d_pv[25]), "+f"(d_pv[26]), "+f"(d_pv[27]), "+f"(d_pv[28]), "+f"(d_pv[29]), "+f"(d_pv[30]), "+f"(d_pv[31])
                    : "r"(p8[0]), "r"(p8[1]), "r"(p8[2]), "r"(p8[3]), "l"(wgmma_bv)
                    : "memory");
                asm volatile("{\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1;\n}\n"
                    : "+f"(d_pv[0]), "+f"(d_pv[1]), "+f"(d_pv[2]), "+f"(d_pv[3]), "+f"(d_pv[4]), "+f"(d_pv[5]), "+f"(d_pv[6]), "+f"(d_pv[7]), "+f"(d_pv[8]), "+f"(d_pv[9]), "+f"(d_pv[10]), "+f"(d_pv[11]), "+f"(d_pv[12]), "+f"(d_pv[13]), "+f"(d_pv[14]), "+f"(d_pv[15]), "+f"(d_pv[16]), "+f"(d_pv[17]), "+f"(d_pv[18]), "+f"(d_pv[19]), "+f"(d_pv[20]), "+f"(d_pv[21]), "+f"(d_pv[22]), "+f"(d_pv[23]), "+f"(d_pv[24]), "+f"(d_pv[25]), "+f"(d_pv[26]), "+f"(d_pv[27]), "+f"(d_pv[28]), "+f"(d_pv[29]), "+f"(d_pv[30]), "+f"(d_pv[31])
                    : "r"(p8[4]), "r"(p8[(4) + 1]), "r"(p8[(4) + 2]), "r"(p8[(4) + 3]), "l"(wgmma_bv + 2ull)
                    : "memory");
                asm volatile("{\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1;\n}\n"
                    : "+f"(d_pv[0]), "+f"(d_pv[1]), "+f"(d_pv[2]), "+f"(d_pv[3]), "+f"(d_pv[4]), "+f"(d_pv[5]), "+f"(d_pv[6]), "+f"(d_pv[7]), "+f"(d_pv[8]), "+f"(d_pv[9]), "+f"(d_pv[10]), "+f"(d_pv[11]), "+f"(d_pv[12]), "+f"(d_pv[13]), "+f"(d_pv[14]), "+f"(d_pv[15]), "+f"(d_pv[16]), "+f"(d_pv[17]), "+f"(d_pv[18]), "+f"(d_pv[19]), "+f"(d_pv[20]), "+f"(d_pv[21]), "+f"(d_pv[22]), "+f"(d_pv[23]), "+f"(d_pv[24]), "+f"(d_pv[25]), "+f"(d_pv[26]), "+f"(d_pv[27]), "+f"(d_pv[28]), "+f"(d_pv[29]), "+f"(d_pv[30]), "+f"(d_pv[31])
                    : "r"(p8[8]), "r"(p8[(8) + 1]), "r"(p8[(8) + 2]), "r"(p8[(8) + 3]), "l"(wgmma_bv + 4ull)
                    : "memory");
                asm volatile("{\nwgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1;\n}\n"
                    : "+f"(d_pv[0]), "+f"(d_pv[1]), "+f"(d_pv[2]), "+f"(d_pv[3]), "+f"(d_pv[4]), "+f"(d_pv[5]), "+f"(d_pv[6]), "+f"(d_pv[7]), "+f"(d_pv[8]), "+f"(d_pv[9]), "+f"(d_pv[10]), "+f"(d_pv[11]), "+f"(d_pv[12]), "+f"(d_pv[13]), "+f"(d_pv[14]), "+f"(d_pv[15]), "+f"(d_pv[16]), "+f"(d_pv[17]), "+f"(d_pv[18]), "+f"(d_pv[19]), "+f"(d_pv[20]), "+f"(d_pv[21]), "+f"(d_pv[22]), "+f"(d_pv[23]), "+f"(d_pv[24]), "+f"(d_pv[25]), "+f"(d_pv[26]), "+f"(d_pv[27]), "+f"(d_pv[28]), "+f"(d_pv[29]), "+f"(d_pv[30]), "+f"(d_pv[31])
                    : "r"(p8[12]), "r"(p8[(12) + 1]), "r"(p8[(12) + 2]), "r"(p8[(12) + 3]), "l"(wgmma_bv + 6ull)
                    : "memory");
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
                row_sum0 = __fmaf_rn(row_sum0, alpha0, sum0);
                row_sum1 = __fmaf_rn(row_sum1, alpha1, sum1);
                if (any_rescale != 0) {
                    #pragma unroll
                    for (int k_1 = 0; k_1 < 8; k_1++) {
                        d_o[4 * k_1] = d_o[4 * k_1] * alpha0;
                        d_o[1 + 4 * k_1] = d_o[1 + 4 * k_1] * alpha0;
                        d_o[2 + 4 * k_1] = d_o[2 + 4 * k_1] * alpha1;
                        d_o[3 + 4 * k_1] = d_o[3 + 4 * k_1] * alpha1;
                    }
                }
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                if (active_blocks > kt + 2) {
                    if (warp == 0) {
                        if (elect_sync()) {
                            mbarrier_arrive_expect_tx(vt_full_addr + (vt_cur) * 8, 8192);
                            asm volatile(
                                "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                                " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                                :: "r"(vt_smem_addr + (unsigned int)(vt_cur * 8192)), "l"((&VT8)), "r"((kt + 2) * 128), "r"(0), "r"(bh_kv),
                                   "r"(vt_full_addr + (vt_cur) * 8), "l"(0x14F0000000000000ULL) : "memory");
                        }
                    }
                }
                vt_cur += 1;
                if (vt_cur == 2) { vt_cur = 0; _phase_vt_full ^= 1; }
                int vm_base = (kbase + kt) * 64 + 2 * lane_q;
                #pragma unroll
                for (int k_2 = 0; k_2 < 8; k_2++) {
                    alignas(8) float vm[2];
                    {
                        float2 _v2_33 = *reinterpret_cast<const float2*>(v_mean_aux + (vm_base + 8 * k_2) + 0);
                        vm[0] = _v2_33.x;
                        vm[0 + 1] = _v2_33.y;
                    }
                    d_o[4 * k_2] = d_o[4 * k_2] + __fmaf_rn(sum0, vm[0], d_pv[4 * k_2]);
                    d_o[1 + 4 * k_2] = d_o[1 + 4 * k_2] + __fmaf_rn(sum0, vm[1], d_pv[1 + 4 * k_2]);
                    d_o[2 + 4 * k_2] = d_o[2 + 4 * k_2] + __fmaf_rn(sum1, vm[0], d_pv[2 + 4 * k_2]);
                    d_o[3 + 4 * k_2] = d_o[3 + 4 * k_2] + __fmaf_rn(sum1, vm[1], d_pv[3 + 4 * k_2]);
                }
            }
        }
        int has_m0 = ((row_sum0 > 0.0f) ? 1 : 0);
        int has_m1 = ((row_sum1 > 0.0f) ? 1 : 0);
        float _rcp_34 = approx_rcp(row_sum0);
        float inv0 = ((has_m0 == 1) ? _rcp_34 : 0.0f);
        float _rcp_35 = approx_rcp(row_sum1);
        float inv1 = ((has_m1 == 1) ? _rcp_35 : 0.0f);
        int o_base = ((is_varlen != 0) ? q_start * o_stride_s : batch * o_stride_b) + h_q * o_stride_h;
        int o_row0 = o_base + row0 * o_stride_s + 2 * lane_q;
        int o_row1 = o_row0 + 8 * o_stride_s;
        int vs_base = bh_kv * 64 + 2 * lane_q;
        alignas(8) float o_tmp[4];
        #pragma unroll
        for (int k_3 = 0; k_3 < 8; k_3++) {
            alignas(8) float vs[2];
            {
                float2 _v2_36 = *reinterpret_cast<const float2*>(v_scale + (vs_base + 8 * k_3) + 0);
                vs[0] = _v2_36.x;
                vs[0 + 1] = _v2_36.y;
            }
            o_tmp[0] = d_o[4 * k_3] * inv0 * vs[0];
            o_tmp[1] = d_o[1 + 4 * k_3] * inv0 * vs[1];
            o_tmp[2] = d_o[2 + 4 * k_3] * inv1 * vs[0];
            o_tmp[3] = d_o[3 + 4 * k_3] * inv1 * vs[1];
            if (row0 < s_q) {
                alignas(8) unsigned int packed0[1];
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 0], o_tmp[_lp*2+1 + 0]));
                    packed0[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<unsigned*>(O + (o_row0 + 8 * k_3))[0] = reinterpret_cast<unsigned*>(packed0)[0];
            }
            if (row1 < s_q) {
                alignas(8) unsigned int packed1[1];
                #pragma unroll
                for (int _lp = 0; _lp < 1; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_tmp[_lp*2 + 2], o_tmp[_lp*2+1 + 2]));
                    packed1[_lp] = *(uint32_t*)&_bf2;
                }
                reinterpret_cast<unsigned*>(O + (o_row1 + 8 * k_3))[0] = reinterpret_cast<unsigned*>(packed1)[0];
            }
        }
    }

    // Cleanup
    __syncthreads();
}

} // extern "C"
