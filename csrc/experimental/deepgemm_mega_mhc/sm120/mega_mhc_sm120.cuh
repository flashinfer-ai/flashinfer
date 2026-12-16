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
// Portions derived from DeepGEMM, Copyright (c) 2025 DeepSeek.
// DeepGEMM portions are licensed under MIT; see ../generated/DEEPGEMM_NOTICE.txt.
//
// Mega mHC for SM120a (RTX PRO Blackwell) in standalone CUDA C++:
// HC Post -> [T, 4H] x [4H, 24] TF32 warp-MMA GEMM + sum of squares ->
// sigmoid / Sinkhorn -> HC Pre -> RMSNorm (BF16 output).
// One persistent launch over all SMs; warp_k (T <= 16), wg_k, and chunk-serial
// producer schedules, normal and shifted modes.

#pragma once

namespace mhc {

typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long i64;

constexpr int HC = 4;
constexpr int NOUT = HC * (HC + 2);
constexpr int BLOCK_M = 64;
constexpr int BLOCK_K = 64;
constexpr int CHUNK = 32;
constexpr int NUM_PRODUCER_WGS = 2;
constexpr int NUM_THREADS = 128 * 3;
constexpr int FN_ROW = CHUNK + 4;
constexpr int FN_STAGE_FLOATS = HC * NOUT * FN_ROW;
constexpr int FN_STAGES = 2;
constexpr int NORM_PACK = 256;
constexpr int NORM_UNROLL = 4;
constexpr int NORMAL_MIX_WARP_MAX_PACKS = 6;
constexpr int SCRATCH_WORDS = 64;
constexpr int NORMAL_SLOT_WORD = 4;
constexpr int NORMAL_SLOT_WORDS = 1 + HC;
constexpr int NORMAL_SQR_WORD = 2 * NORMAL_SLOT_WORDS;
constexpr int NORMAL_WG_WORDS = 16;
constexpr int WG_K_FILLED_BAR = 4;
constexpr int WG_K_READ_BAR = 5;
constexpr int NORMAL_SQR_BAR = 6;
constexpr int LINE_BYTES = 128;
constexpr int MAX_M_BLOCKS = (1 << 20) / BLOCK_M;
constexpr int NUM_SPLIT_BARRIERS = 2;
constexpr int MAX_SPLITS = 64;
constexpr int NORM_BARRIER = 0;
constexpr int MIX_BARRIER = 1;
constexpr int INIT_THREAD = NUM_PRODUCER_WGS * 128;
constexpr int SMEM_BYTES = NUM_PRODUCER_WGS * FN_STAGES * FN_STAGE_FLOATS * 4 + SCRATCH_WORDS * 4 + 256;

enum Producer { CHUNK_SERIAL = 0, WG_K = 1, WARP_K = 2 };

struct alignas(64) TensorMap {
    unsigned char bytes[128];
};

struct Args {
    const u16* x;
    const u16* residual;
    const float* post_mix;
    const float* comb;
    const float* prev_mix;
    const float* fn;
    const float* mix_scales;
    const float* mix_bases;
    const u16* weight;
    u16* new_residual;
    float* new_prev_mix;
    float* new_post_mix;
    float* new_comb;
    u16* y;
    float* gemm_partials;
    float* hc_partials;
    float* x1_partials;
    char* barriers;
    u64* launch_epochs;
    int num_tokens;
    int num_splits;
    int num_norm_parts;
    float hc_norm_eps;
    float hc_pre_eps;
    float hc_post_scale;
    float sinkhorn_eps;
    int num_sinkhorn_iters;
    float rmsnorm_eps;
    float rmsnorm_scale;
};

// ------------------------------------------------------------------------------------------------ PTX helpers

__device__ __forceinline__ void ld_nc_v4(const void* p, u32 (&v)[4]) {
    asm("ld.global.nc.L1::no_allocate.v4.b32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "l"(p));
}

// ld_nc_v4 kept in program order (kernel_sm120.ld_nc_v4_pinned): issued before the barrier, not sunk to its use.
__device__ __forceinline__ void ld_nc_v4_pinned(const void* p, u32 (&v)[4]) {
    asm volatile("ld.global.nc.L1::no_allocate.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "l"(p));
}

__device__ __forceinline__ void ld_nc_v4_f32(const void* p, float (&v)[4]) {
    asm("ld.global.nc.L1::no_allocate.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]) : "l"(p));
}

__device__ __forceinline__ float ld_nc_f32(const float* p) {
    float v;
    asm("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

// Coherent 16 B load of data written earlier in this kernel, no L1 allocation, with an L2 cache policy.
__device__ __forceinline__ void ld_v4_hint(const void* p, u64 policy, u32 (&v)[4]) {
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "l"(p), "l"(policy));
}

// ld.global.f32 when pred, else 0 without a memory access.
__device__ __forceinline__ float ld_f32_if(const float* p, int pred) {
    float v;
    asm volatile("{ .reg .pred p; setp.ne.s32 p, %2, 0; mov.f32 %0, 0f00000000; @p ld.global.f32 %0, [%1]; }"
                 : "=f"(v) : "l"(p), "r"(pred));
    return v;
}

__device__ __forceinline__ void st_v4(void* p, u32 a, u32 b, u32 c, u32 d) {
    asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(a), "r"(b), "r"(c), "r"(d));
}

__device__ __forceinline__ void st_v4_hint(void* p, u32 a, u32 b, u32 c, u32 d, u64 policy) {
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.b32 [%0], {%1, %2, %3, %4}, %5;"
                 :: "l"(p), "r"(a), "r"(b), "r"(c), "r"(d), "l"(policy));
}

__device__ __forceinline__ void st_v2_f32(void* p, float a, float b) {
    asm volatile("st.global.v2.f32 [%0], {%1, %2};" :: "l"(p), "f"(a), "f"(b));
}

__device__ __forceinline__ void st_f32(void* p, float a) {
    asm volatile("st.global.f32 [%0], %1;" :: "l"(p), "f"(a));
}

__device__ __forceinline__ u64 policy_evict_last() {
    u64 p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ u64 policy_evict_normal() {
    u64 p;
    asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ u64 policy_evict_first() {
    u64 p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ void prefetch_l2(const void* p) {
    asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(p));
}

__device__ __forceinline__ u64 ld_acquire_u64(const void* p) {
    u64 v;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ u64 ld_relaxed_u64(const void* p) {
    u64 v;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ u64 ld_u64(const void* p) {
    u64 v;
    asm volatile("ld.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_release_u64(void* p, u64 v) {
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ void st_relaxed_u64(void* p, u64 v) {
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ void fence_acq_rel_gpu() {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

__device__ __forceinline__ void red_release_add_u64(void* p, u64 v) {
    asm volatile("red.release.gpu.global.add.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ void red_relaxed_add_u64(void* p, u64 v) {
    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ u32 atom_relaxed_add_u32(void* p, u32 v) {
    u32 old;
    asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

__device__ __forceinline__ void st_u32(void* p, u32 v) {
    asm volatile("st.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void st_u64(void* p, u64 v) {
    asm volatile("st.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ void griddepcontrol_wait() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ u32 smem_addr(const void* p) {
    return static_cast<u32>(__cvta_generic_to_shared(p));
}

// Request the 128 B L2 prefetch explicitly so nvcc/NVRTC emits the L2-prefetched async copy consistently.
__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" :: "r"(smem_addr(smem)), "l"(gmem) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
}

__device__ __forceinline__ void mbar_init(u64* mbar, u32 count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_addr(mbar)), "r"(count) : "memory");
}

__device__ __forceinline__ void fence_proxy_async_shared() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void mbar_arrive(u64* mbar) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(smem_addr(mbar)) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(u64* mbar, u32 bytes) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
                 :: "r"(smem_addr(mbar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait(u64* mbar, u32 phase) {
    const u32 addr = smem_addr(mbar);
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "LAB_WAIT:\n"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, 0x989680;\n"
        "@P1 bra.uni DONE;\n"
        "bra.uni LAB_WAIT;\n"
        "DONE:\n"
        "}\n" :: "r"(addr), "r"(phase) : "memory");
}

__device__ __forceinline__ void tma_load_fn_3d(void* smem, u64* mbar, const TensorMap* map, int h) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%3, 0, 0}], [%2];"
        :: "r"(smem_addr(smem)), "l"(map), "r"(smem_addr(mbar)), "r"(h) : "memory");
}

__device__ __forceinline__ void bar_sync(int id, int num_threads) {
    asm volatile("barrier.cta.sync %0, %1;" :: "r"(id), "r"(num_threads) : "memory");
}

__device__ __forceinline__ void bar_arrive(int id, int num_threads) {
    asm volatile("barrier.cta.arrive %0, %1;" :: "r"(id), "r"(num_threads) : "memory");
}

__device__ __forceinline__ void lds_v4_f32(const float* p, float (&v)[4]) {
    const float4 t = *reinterpret_cast<const float4*>(p);
    v[0] = t.x, v[1] = t.y, v[2] = t.z, v[3] = t.w;
}

__device__ __forceinline__ void sts_v4_f32(float* p, float a, float b, float c, float d) {
    *reinterpret_cast<float4*>(p) = make_float4(a, b, c, d);
}

__device__ __forceinline__ void mma_tf32(u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1, float (&d)[4]) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ u32 cvt_rna_tf32(float a) {
    u32 r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ float bf16_lo(u32 w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16_hi(u32 w) { return __uint_as_float(w & 0xFFFF0000u); }

__device__ __forceinline__ u32 pack_bf16x2(float lo, float hi) {
    u32 r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

// The DSL kernel's math: round-to-nearest intrinsics, never contracted or reassociated (megamhc/ptx.py).
__device__ __forceinline__ float fma_rn(float a, float b, float c) { return __fmaf_rn(a, b, c); }
__device__ __forceinline__ float mul_rn(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float add_rn(float a, float b) { return __fadd_rn(a, b); }

__device__ __forceinline__ float exp_fast(float a) {   // CUDA's __expf: ex2.approx.ftz(x * log2(e))
    float r;
    asm("{ .reg .f32 t; mul.rn.ftz.f32 t, %1, 0f3FB8AA3B; ex2.approx.ftz.f32 %0, t; }" : "=f"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ float rcp_fast(float a) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ float rsqrt_fast(float a) {
    float r;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ float fmax_f32(float a, float b) {
    float r;
    asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m >= 1; m /= 2)
        v = v + __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// ------------------------------------------------------------------------------------------------ the kernel

template <int H, bool SHIFTED, int PRODUCER, int RES_EVICT_LAST_MAX_TOKENS, bool USE_TMA = false>
struct MegaMhc {
    static constexpr int NUM_K_BLOCKS = H / BLOCK_K;
    static constexpr int NORM_PACKS = H / NORM_PACK;
    static constexpr int STAGE_FLOATS = USE_TMA ? (HC * NOUT * CHUNK) : FN_STAGE_FLOATS;
    static constexpr int STAGE_BYTES = STAGE_FLOATS * 4;
    // normal_pre_warps: 3 Pre warps while each holds at most NORMAL_MIX_WARP_MAX_PACKS packs (H <= 4608), else 4
    static constexpr int PRE_WARPS = ((NORM_PACKS + 2) / 3 <= NORMAL_MIX_WARP_MAX_PACKS) ? 3 : 4;
    static constexpr int PRE_BASE = NORM_PACKS / PRE_WARPS;
    static constexpr int PRE_REM = NORM_PACKS % PRE_WARPS;
    static constexpr int PRE_PACKS = PRE_BASE + (PRE_REM ? 1 : 0);

    const Args& a;
    const TensorMap* fn_map;
    int tidx, bidx, num_sms, lane, wg, warp_in_wg, num_m_blocks;
    float* fn_smem;
    u32* scratch;
    u64* mbar;
    u64 epoch;

    __device__ __forceinline__ MegaMhc(const Args& args, float* smem, const TensorMap* fn_tma = nullptr)
        : a(args), fn_map(fn_tma) {
        tidx = threadIdx.x;
        bidx = blockIdx.x;
        num_sms = gridDim.x;
        const int warp = __shfl_sync(0xffffffffu, tidx / 32, 0);
        lane = tidx % 32;
        wg = warp / 4;
        warp_in_wg = warp % 4;
        fn_smem = smem;
        scratch = reinterpret_cast<u32*>(smem + NUM_PRODUCER_WGS * FN_STAGES * STAGE_FLOATS);
        mbar = reinterpret_cast<u64*>(scratch + SCRATCH_WORDS);
        num_m_blocks = (a.num_tokens + BLOCK_M - 1) / BLOCK_M;
    }

    // -------------------------------------------------------------------------------- split barriers

    __device__ __forceinline__ char* line(int barrier_idx, int m_block) const {
        return a.barriers + (static_cast<i64>(barrier_idx) * MAX_M_BLOCKS + m_block) * LINE_BYTES;
    }

    __device__ __forceinline__ u64 state(u64 num_arrived) const {
        return (epoch + 1) * static_cast<u64>(NUM_SPLIT_BARRIERS * MAX_SPLITS) + num_arrived;
    }

    __device__ __forceinline__ void arrive(int barrier_idx, int m_block) const {
        char* l = line(barrier_idx, m_block);
        const u64 base = state(0);
        u64 cur = ld_relaxed_u64(l);
        while (cur - base >= static_cast<u64>(a.num_splits))
            cur = ld_relaxed_u64(l);
        red_release_add_u64(l, 1);
    }

    // Shifted mode: overlap both barrier-line checks (no CCTL.IVALL), flush stores once, and wake MIX_BARRIER first.
    __device__ __forceinline__ void arrive_shifted(int m_block) const {
        char* lm = line(MIX_BARRIER, m_block);
        char* ln = line(NORM_BARRIER, m_block);
        const u64 base = state(0);
        const u64 limit = static_cast<u64>(a.num_splits);
        u64 cm = ld_relaxed_u64(lm);
        u64 cn = ld_relaxed_u64(ln);
        while (cm - base >= limit || cn - base >= limit) {
            if (cm - base >= limit)
                cm = ld_relaxed_u64(lm);
            if (cn - base >= limit)
                cn = ld_relaxed_u64(ln);
        }
        fence_acq_rel_gpu();
        red_relaxed_add_u64(lm, 1);
        red_relaxed_add_u64(ln, 1);
    }

    __device__ __forceinline__ void wait_all_splits(int barrier_idx, int m_block) const {
        const char* l = line(barrier_idx, m_block);
        const u64 target = state(a.num_splits);
        u64 cur = ld_acquire_u64(l);
        while (cur != target)
            cur = ld_acquire_u64(l);
    }

    __device__ __forceinline__ void retire() const {
        __syncthreads();
        if (tidx == 0) {
            const u64 e = ld_u64(a.launch_epochs + bidx);
            st_u64(a.launch_epochs + bidx, e + 1);
        }
    }

    // -------------------------------------------------------------------------------- producers

    __device__ __forceinline__ u64 res_policy() const {
        if constexpr (RES_EVICT_LAST_MAX_TOKENS < 0)
            return policy_evict_last();
        else if constexpr (RES_EVICT_LAST_MAX_TOKENS == 0)
            return policy_evict_normal();
        else
            return a.num_tokens <= RES_EVICT_LAST_MAX_TOKENS ? policy_evict_last() : policy_evict_normal();
    }

    __device__ __forceinline__ void load_coefs(float (&coef)[2][20], float (&prev)[2][4], const int (&load_rows)[2]) const {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            float v[4];
            ld_nc_v4_f32(a.post_mix + static_cast<i64>(load_rows[rr]) * HC, v);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                coef[rr][j] = v[j];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ld_nc_v4_f32(a.comb + static_cast<i64>(load_rows[rr]) * (HC * HC) + i * 4, v);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    coef[rr][4 + 4 * i + j] = v[j];
            }
            if constexpr (SHIFTED) {
                ld_nc_v4_f32(a.prev_mix + static_cast<i64>(load_rows[rr]) * HC, v);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    prev[rr][j] = v[j];
            }
        }
    }

    __device__ __forceinline__ void load_chunk(u32 (&buf)[2][5][4], const int (&load_rows)[2], int h) const {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            ld_nc_v4(a.x + static_cast<i64>(load_rows[rr]) * H + h, buf[rr][0]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
                ld_nc_v4(a.residual + (static_cast<i64>(load_rows[rr]) * HC + i) * H + h, buf[rr][1 + i]);
        }
    }

    __device__ __forceinline__ void issue_fn_chunk(float* stage, int h, int tid_wg) const {
#pragma unroll
        for (int k = 0; k < HC * NOUT * CHUNK / 4 / 128; ++k) {
            const int piece = tid_wg + k * 128;
            const int q4 = piece % (CHUNK / 4);
            const int row = piece / (CHUNK / 4);     // route * NOUT + output
            const int r = row / NOUT;
            const int n = row % NOUT;
            cp_async_16(stage + row * FN_ROW + q4 * 4, a.fn + static_cast<i64>(n) * (HC * H) + static_cast<i64>(r) * H + h + q4 * 4);
        }
        cp_async_commit();
    }

    __device__ __forceinline__ void issue_fn_chunk_warp(float* stage, int h) const {
        const int sub = lane / 8;
        const int q4 = lane % 8;
        const float* src = a.fn + static_cast<i64>(sub) * (HC * H) + h + q4 * 4;
        float* dst = stage + sub * FN_ROW + q4 * 4;
        const float* p[6];
#pragma unroll
        for (int m = 0; m < 6; ++m)
            p[m] = src + static_cast<i64>(4 * m) * (HC * H);
#pragma unroll 1
        for (int r = 0; r < HC; r += 2) {
            const float* q[6];
#pragma unroll
            for (int m = 0; m < 6; ++m)
                q[m] = p[m] + H;
#pragma unroll
            for (int m = 0; m < 6; ++m)
                cp_async_16(dst + 4 * m * FN_ROW, p[m]);
#pragma unroll
            for (int m = 0; m < 6; ++m)
                cp_async_16(dst + (NOUT + 4 * m) * FN_ROW, q[m]);
#pragma unroll
            for (int m = 0; m < 6; ++m)
                p[m] = q[m] + H;
            dst += 2 * NOUT * FN_ROW;
        }
        cp_async_commit();
    }

    template <int NUM_ROWS = 2>
    __device__ __forceinline__ void post_chunk(u32 (&buf)[2][5][4], const float (&coef)[2][20], const float (&prev)[2][4],
                                               float (&stats)[2][2]) const {
#pragma unroll
        for (int rr = 0; rr < NUM_ROWS; ++rr) {
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float xs[2] = {bf16_lo(buf[rr][0][w]), bf16_hi(buf[rr][0][w])};
                float rs[4][2];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    rs[i][0] = bf16_lo(buf[rr][1 + i][w]), rs[i][1] = bf16_hi(buf[rr][1 + i][w]);
                u32 outs[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float halves[2];
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        float v = mul_rn(coef[rr][j], xs[e]);
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            v = fma_rn(coef[rr][4 + 4 * i + j], rs[i][e], v);
                        halves[e] = v;
                    }
                    outs[j] = pack_bf16x2(halves[0], halves[1]);
                }
                float x1[2] = {0.0f, 0.0f};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    buf[rr][1 + j][w] = outs[j];
                    const float rounded[2] = {bf16_lo(outs[j]), bf16_hi(outs[j])};
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        stats[rr][0] = fma_rn(rounded[e], rounded[e], stats[rr][0]);
                        if constexpr (SHIFTED)
                            x1[e] = fma_rn(prev[rr][j], rounded[e], x1[e]);
                    }
                }
                if constexpr (SHIFTED) {
                    const u32 x1w = pack_bf16x2(x1[0], x1[1]);
                    buf[rr][0][w] = x1w;
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float xr = e == 0 ? bf16_lo(x1w) : bf16_hi(x1w);
                        stats[rr][1] = fma_rn(xr, xr, stats[rr][1]);
                    }
                    // Keep ptxas from interleaving all 8 unrolled (rr, w) packs at once and exceeding 168 regs.
                    asm volatile("" : "+f"(stats[rr][0]), "+f"(stats[rr][1]), "+r"(buf[rr][0][w]),
                                      "+r"(buf[rr][1][w]), "+r"(buf[rr][2][w]), "+r"(buf[rr][3][w]),
                                      "+r"(buf[rr][4][w]));
                } else {
                    asm volatile("" : "+f"(stats[rr][0]), "+r"(buf[rr][1][w]), "+r"(buf[rr][2][w]),
                                      "+r"(buf[rr][3][w]), "+r"(buf[rr][4][w]));
                }
            }
        }
    }

    __device__ __forceinline__ void store_chunk(const u32 (&buf)[2][5][4], const int (&rows)[2], int h, u64 res_pol,
                                                u64 x1_pol) const {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            if (rows[rr] < a.num_tokens) {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    st_v4_hint(a.new_residual + (static_cast<i64>(rows[rr]) * HC + j) * H + h, buf[rr][1 + j][0],
                               buf[rr][1 + j][1], buf[rr][1 + j][2], buf[rr][1 + j][3], res_pol);
                if constexpr (SHIFTED)
                    st_v4_hint(a.y + static_cast<i64>(rows[rr]) * H + h, buf[rr][0][0], buf[rr][0][1], buf[rr][0][2],
                               buf[rr][0][3], x1_pol);
            }
        }
    }

    // acc[n-tile] += R'[16 rows, chunk] x fn[chunk, 24] for the 4 routes in TF32 (kernel_sm120.mma_chunk).
    __device__ __forceinline__ void mma_chunk(const u32 (&buf)[2][5][4], float (&acc)[3][4], const float* stage, int g,
                                              int t) const {
#pragma unroll
        for (int r = 0; r < HC; ++r) {
#pragma unroll
            for (int jn = 0; jn < 3; ++jn) {
                float f[8];
                if constexpr (USE_TMA) {
                    const int row = r * NOUT + jn * 8 + g;
                    const int sw = row & 7;
                    const float* rp = stage + row * CHUNK;
                    lds_v4_f32(rp + (((2 * t) ^ sw) << 2), *reinterpret_cast<float (*)[4]>(f));
                    lds_v4_f32(rp + (((2 * t + 1) ^ sw) << 2), *reinterpret_cast<float (*)[4]>(f + 4));
                } else {
                    const float* p = stage + (r * NOUT + jn * 8 + g) * FN_ROW + 8 * t;
                    lds_v4_f32(p, *reinterpret_cast<float (*)[4]>(f));
                    lds_v4_f32(p + 4, *reinterpret_cast<float (*)[4]>(f + 4));
                }
                u32 b[8];
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    b[i] = cvt_rna_tf32(f[i]);
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const u32 w0 = buf[0][1 + r][s];
                    const u32 w1 = buf[1][1 + r][s];
                    mma_tf32(w0 << 16, w1 << 16, w0 & 0xFFFF0000u, w1 & 0xFFFF0000u, b[2 * s], b[2 * s + 1], acc[jn]);
                }
            }
        }
    }

    __device__ __forceinline__ float exchange_word(const float (&acc)[3][4], const float (&stats)[2][2], int e) const {
        return e < 12 ? acc[e / 4][e % 4] : stats[(e - 12) / 2][(e - 12) % 2];
    }

    __device__ __forceinline__ void add_exchange(float (&acc)[3][4], float (&stats)[2][2], const float (&v)[4], int k) const {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int e = 4 * k + q;
            if (e < 12)
                acc[e / 4][e % 4] = acc[e / 4][e % 4] + v[q];
            else
                stats[(e - 12) / 2][(e - 12) % 2] = stats[(e - 12) / 2][(e - 12) % 2] + v[q];
        }
    }

    __device__ __forceinline__ void store_partials(int task, int row_in_block0, const float (&acc)[3][4], float (&stats)[2][2],
                                                   int t) const {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                float s = stats[rr][q];
                s = s + __shfl_xor_sync(0xffffffffu, s, 1);
                s = s + __shfl_xor_sync(0xffffffffu, s, 2);
                stats[rr][q] = s;
            }
        }
        const i64 task_row0 = static_cast<i64>(task) * BLOCK_M + row_in_block0;
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const i64 prow = task_row0 + rr * 8;
#pragma unroll
            for (int jn = 0; jn < 3; ++jn)
                st_v2_f32(a.gemm_partials + prow * NOUT + jn * 8 + 2 * t, acc[jn][2 * rr], acc[jn][2 * rr + 1]);
            if (t == 0) {
                st_f32(a.hc_partials + prow, stats[rr][0]);
                if constexpr (SHIFTED)
                    st_f32(a.x1_partials + prow, stats[rr][1]);
            }
        }
    }

    __device__ __forceinline__ void publish_split(int task, int m_block, int row_in_block0, const float (&acc)[3][4],
                                                  float (&stats)[2][2], int t, int tid_wg, int bar_id) const {
        store_partials(task, row_in_block0, acc, stats, t);
        bar_sync(bar_id, 128);
        if (tid_wg == 0) {
            if constexpr (SHIFTED)
                arrive(NORM_BARRIER, m_block);
            arrive(MIX_BARRIER, m_block);
        }
    }

    // The "chunk" (T > 64 mostly) and "wg_k" (both producer WGs on each task) builds (kernel_sm120.producer).
    __device__ __forceinline__ void producer() const {
        const int g = lane / 4;
        const int t = lane % 4;
        const int tid_wg = warp_in_wg * 32 + lane;
        const int bar_id = 1 + wg;
        const int num_tasks = num_m_blocks * a.num_splits;
        const int split_base = NUM_K_BLOCKS / a.num_splits;
        const int split_rem = NUM_K_BLOCKS % a.num_splits;
        float* stage_base = fn_smem + wg * (FN_STAGES * STAGE_FLOATS);
        u64* mbar_base = mbar + wg * FN_STAGES;
        u32 phase0 = 0, phase1 = 0, xchg_phase = 0;
        const u64 res_pol = res_policy();
        const u64 x1_pol = policy_evict_last();

        float coef[2][20], prev[2][4], acc[3][4], stats[2][2];
        u32 buf[2][5][4];
        constexpr bool wg_k = PRODUCER == WG_K;
        const int task_first = wg_k ? bidx : bidx + wg * num_sms;
        const int task_step = wg_k ? num_sms : NUM_PRODUCER_WGS * num_sms;
        for (int task = task_first; task < num_tasks; task += task_step) {
            const int m_block = task / a.num_splits;
            const int split = task % a.num_splits;
            const int num_task_kb = split_base + (split < split_rem ? 1 : 0);
            const int kb_begin = split * split_base + min(split, split_rem);
            const int row_in_block0 = warp_in_wg * 16 + g;
            const int row0 = m_block * BLOCK_M + row_in_block0;
            const int rows[2] = {row0, row0 + 8};
            // Rows past the last token read a valid row and are never stored or consumed.
            const int load_rows[2] = {min(rows[0], a.num_tokens - 1), min(rows[1], a.num_tokens - 1)};
            load_coefs(coef, prev, load_rows);
#pragma unroll
            for (int i = 0; i < 3; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = 0.0f;
            stats[0][0] = stats[0][1] = stats[1][0] = stats[1][1] = 0.0f;

            int h_begin = kb_begin * BLOCK_K;
            int num_chunks = num_task_kb * (BLOCK_K / CHUNK);
            if constexpr (wg_k) {
                const int half = num_chunks / 2;
                h_begin = h_begin + wg * half * CHUNK;
                num_chunks = wg == 0 ? half : num_chunks - half;
            }
            if constexpr (USE_TMA) {
                if (tid_wg == 0) {
                    mbar_arrive_expect_tx(mbar_base, STAGE_BYTES);
                    tma_load_fn_3d(stage_base, mbar_base, fn_map, h_begin);
                }
            } else {
                issue_fn_chunk(stage_base, h_begin, tid_wg);
            }
            load_chunk(buf, load_rows, h_begin + 8 * t);
            for (int ci = 0; ci < num_chunks; ++ci) {
                const int h = h_begin + ci * CHUNK + 8 * t;
                post_chunk(buf, coef, prev, stats);
                store_chunk(buf, rows, h, res_pol, x1_pol);
                if constexpr (USE_TMA) {
                    const int s = ci & 1;
                    mbar_wait(mbar_base + s, s ? phase1 : phase0);
                    if (s)
                        phase1 ^= 1;
                    else
                        phase0 ^= 1;
                    if (ci + 1 < num_chunks) {
                        if (ci > 0)
                            bar_sync(bar_id, 128);
                        if (tid_wg == 0) {
                            const int ns = (ci + 1) & 1;
                            mbar_arrive_expect_tx(mbar_base + ns, STAGE_BYTES);
                            tma_load_fn_3d(stage_base + ns * STAGE_FLOATS, mbar_base + ns, fn_map,
                                           h_begin + (ci + 1) * CHUNK);
                        }
                    }
                    mma_chunk(buf, acc, stage_base + s * STAGE_FLOATS, g, t);
                    fence_proxy_async_shared();
                } else {
                    // fn chunk ci is in shared memory for every thread, and every warp is done with chunk ci - 1.
                    cp_async_wait_all();
                    bar_sync(bar_id, 128);
                    if (ci + 1 < num_chunks)
                        issue_fn_chunk(stage_base + ((ci + 1) % FN_STAGES) * STAGE_FLOATS,
                                       h_begin + (ci + 1) * CHUNK, tid_wg);
                    mma_chunk(buf, acc, stage_base + (ci % FN_STAGES) * STAGE_FLOATS, g, t);
                }
                if (ci + 1 < num_chunks)
                    load_chunk(buf, load_rows, h + CHUNK);
            }

            if constexpr (wg_k) {
                // WG1 hands its sums to WG0 through its free stage. Word k of thread i sits at k * 128 + i.
                float* xchg = fn_smem + FN_STAGES * STAGE_FLOATS + (num_chunks % FN_STAGES) * STAGE_FLOATS;
                if (wg == 1) {
                    if constexpr (USE_TMA)
                        bar_sync(bar_id, 128);
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        sts_v4_f32(xchg + (k * 128 + tid_wg) * 4, exchange_word(acc, stats, 4 * k),
                                   exchange_word(acc, stats, 4 * k + 1), exchange_word(acc, stats, 4 * k + 2),
                                   exchange_word(acc, stats, 4 * k + 3));
                    if constexpr (USE_TMA) {
                        fence_proxy_async_shared();
                        mbar_arrive(mbar + NUM_PRODUCER_WGS * FN_STAGES);
                        mbar_wait(mbar + NUM_PRODUCER_WGS * FN_STAGES + 1, xchg_phase);
                        xchg_phase ^= 1;
                    } else {
                        bar_arrive(WG_K_FILLED_BAR, 256);
                        bar_sync(WG_K_READ_BAR, 256);       // WG0 has read them: the stages may be reused
                    }
                } else {
                    if constexpr (USE_TMA) {
                        mbar_wait(mbar + NUM_PRODUCER_WGS * FN_STAGES, xchg_phase);
                    } else {
                        bar_sync(WG_K_FILLED_BAR, 256);
                    }
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float v[4];
                        lds_v4_f32(xchg + (k * 128 + tid_wg) * 4, v);
                        add_exchange(acc, stats, v, k);
                    }
                    if constexpr (USE_TMA) {
                        fence_proxy_async_shared();
                        mbar_arrive(mbar + NUM_PRODUCER_WGS * FN_STAGES + 1);
                        xchg_phase ^= 1;
                    } else {
                        bar_arrive(WG_K_READ_BAR, 256);
                    }
                }
                if (wg == 0)
                    publish_split(task, m_block, row_in_block0, acc, stats, t, tid_wg, bar_id);
            } else {
                publish_split(task, m_block, row_in_block0, acc, stats, t, tid_wg, bar_id);
            }
        }
    }

    // The "warp_k" build (T <= 16), WG0 only: warp w takes chunks w, w + 4, ... of each task (producer_warp_k).
    __device__ __forceinline__ void producer_warp_k() const {
        const int g = lane / 4;
        const int t = lane % 4;
        const int w = warp_in_wg;
        const int bar_id = 1 + wg;
        const int num_tasks = num_m_blocks * a.num_splits;
        const int split_base = NUM_K_BLOCKS / a.num_splits;
        const int split_rem = NUM_K_BLOCKS % a.num_splits;
        float* stage = fn_smem + w * STAGE_FLOATS;   // WG1 isn't a producer: its two stages go to warps 2, 3
        u32 phase = 0;
        const u64 res_pol = res_policy();
        const u64 x1_pol = policy_evict_last();

        float coef[2][20], prev[2][4], acc[3][4], stats[2][2];
        u32 buf[2][5][4];
        for (int task = bidx; task < num_tasks; task += num_sms) {
            const int m_block = task / a.num_splits;
            const int split = task % a.num_splits;
            const int num_task_kb = split_base + (split < split_rem ? 1 : 0);
            const int kb_begin = split * split_base + min(split, split_rem);
            const int row0 = m_block * BLOCK_M + g;
            const int rows[2] = {row0, row0 + 8};
            const int load_rows[2] = {min(rows[0], a.num_tokens - 1), min(rows[1], a.num_tokens - 1)};
            load_coefs(coef, prev, load_rows);
#pragma unroll
            for (int i = 0; i < 3; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = 0.0f;
            stats[0][0] = stats[0][1] = stats[1][0] = stats[1][1] = 0.0f;

            const int h_begin = kb_begin * BLOCK_K;
            const int num_chunks = num_task_kb * (BLOCK_K / CHUNK);
            // The activation loads first (WARP_K_ACT_FIRST), then the fn copies, in the block before the chunk loop.
            if (w < num_chunks) {
                load_chunk(buf, load_rows, h_begin + w * CHUNK + 8 * t);
                __syncwarp();
                if constexpr (USE_TMA) {
                    if (lane == 0) {
                        u64* wm = mbar + w;
                        mbar_arrive_expect_tx(wm, STAGE_BYTES);
                        tma_load_fn_3d(stage, wm, fn_map, h_begin + w * CHUNK);
                    }
                } else {
                    issue_fn_chunk_warp(stage, h_begin + w * CHUNK);
                }
            }
            for (int ci = w; ci < num_chunks; ci += 4) {
                const int h = h_begin + ci * CHUNK + 8 * t;
                post_chunk(buf, coef, prev, stats);
                store_chunk(buf, rows, h, res_pol, x1_pol);
                if constexpr (USE_TMA) {
                    mbar_wait(mbar + w, phase);
                    phase ^= 1;
                } else {
                    cp_async_wait_all();
                    __syncwarp();                  // the warp's fn chunk is in shared memory
                }
                mma_chunk(buf, acc, stage, g, t);
                if constexpr (USE_TMA)
                    fence_proxy_async_shared();
                __syncwarp();                  // every lane is done with the stage before it is reused
                if (ci + 4 < num_chunks) {
                    if constexpr (USE_TMA) {
                        if (lane == 0) {
                            u64* wm = mbar + w;
                            mbar_arrive_expect_tx(wm, STAGE_BYTES);
                            tma_load_fn_3d(stage, wm, fn_map, h_begin + (ci + 4) * CHUNK);
                        }
                    } else {
                        issue_fn_chunk_warp(stage, h_begin + (ci + 4) * CHUNK);
                        __syncwarp();
                    }
                    load_chunk(buf, load_rows, h + 4 * CHUNK);
                }
            }

            // Add the warps' accumulators and row sums in warp order (word k of lane l at k * 32 + l of the stage).
            if (w > 0 && w < num_chunks) {
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    sts_v4_f32(stage + (k * 32 + lane) * 4, exchange_word(acc, stats, 4 * k),
                               exchange_word(acc, stats, 4 * k + 1), exchange_word(acc, stats, 4 * k + 2),
                               exchange_word(acc, stats, 4 * k + 3));
                if constexpr (USE_TMA)
                    fence_proxy_async_shared();
            }
            bar_sync(bar_id, 128);
            if (w == 0) {
#pragma unroll
                for (int src = 1; src < 4; ++src) {
                    if (src < num_chunks) {
                        const float* src_stage = fn_smem + src * STAGE_FLOATS;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            float v[4];
                            lds_v4_f32(src_stage + (k * 32 + lane) * 4, v);
                            add_exchange(acc, stats, v, k);
                        }
                    }
                }
                if constexpr (USE_TMA)
                    fence_proxy_async_shared();
            }
            // The stages are read; the next task may load into them.
            bar_sync(bar_id, 128);
            if (w == 0) {
                store_partials(task, g, acc, stats, t);
                __syncwarp();
                if (lane == 0) {
                    if constexpr (SHIFTED)
                        arrive_shifted(m_block);
                    else
                        arrive(MIX_BARRIER, m_block);
                }
            }
        }
    }

    // -------------------------------------------------------------------------------- Mix (one warp per token)

    __device__ __forceinline__ float mix_reduce(int token, float (&comb)[16]) const {
        const int m_block = token / BLOCK_M;
        const int row = token % BLOCK_M;
        const int out_idx = min(lane, NOUT - 1);
        const int group = lane < HC ? 0 : (lane < 2 * HC ? 1 : 2);
        const float scale = ld_nc_f32(a.mix_scales + group);      // kernel inputs: loaded before the wait
        const float base = ld_nc_f32(a.mix_bases + out_idx);
        wait_all_splits(MIX_BARRIER, m_block);

        const i64 first_row = static_cast<i64>(m_block) * a.num_splits * BLOCK_M + row;
        float hc[MAX_SPLITS / 32];
#pragma unroll
        for (int k = 0; k < MAX_SPLITS / 32; ++k) {
            const int sp = lane + 32 * k;
            hc[k] = ld_f32_if(a.hc_partials + first_row + static_cast<i64>(sp) * BLOCK_M, sp < a.num_splits ? 1 : 0);
        }
        float parts[MAX_SPLITS];
#pragma unroll
        for (int sp = 0; sp < MAX_SPLITS; ++sp)
            parts[sp] = ld_f32_if(a.gemm_partials + (first_row + sp * BLOCK_M) * NOUT + out_idx, sp < a.num_splits ? 1 : 0);
        float hc_sqr_sum = 0.0f;
#pragma unroll
        for (int k = 0; k < MAX_SPLITS / 32; ++k)
            hc_sqr_sum = hc_sqr_sum + hc[k];
        hc_sqr_sum = warp_sum(hc_sqr_sum);
        float out = 0.0f;
#pragma unroll
        for (int sp = 0; sp < MAX_SPLITS; ++sp)
            out = out + parts[sp];
        const float rms = rsqrt_fast(fma_rn(hc_sqr_sum, static_cast<float>(1.0 / (HC * H)), a.hc_norm_eps));
        const float affine = fma_rn(mul_rn(out, rms), scale, base);
        const float sigmoid = rcp_fast(add_rn(1.0f, exp_fast(-affine)));
        const float mix = lane < HC ? add_rn(sigmoid, a.hc_pre_eps) : (lane < 2 * HC ? mul_rn(sigmoid, a.hc_post_scale) : affine);
#pragma unroll
        for (int i = 0; i < HC * HC; ++i)
            comb[i] = __shfl_sync(0xffffffffu, mix, 2 * HC + i);
        return mix;
    }

    static __device__ __forceinline__ float sum4(const float (&c)[16], int first, int stride) {
        return (c[first] + c[first + stride]) + (c[first + 2 * stride] + c[first + 3 * stride]);
    }

    __device__ __forceinline__ void normalize_rows(float (&comb)[16], float eps) const {
#pragma unroll
        for (int r = 0; r < HC; ++r) {
            const float inv = rcp_fast(add_rn(sum4(comb, 4 * r, 1), eps));
#pragma unroll
            for (int j = 0; j < HC; ++j)
                comb[4 * r + j] = mul_rn(comb[4 * r + j], inv);
        }
    }

    __device__ __forceinline__ void normalize_cols(float (&comb)[16], float eps) const {
#pragma unroll
        for (int j = 0; j < HC; ++j) {
            const float inv = rcp_fast(add_rn(sum4(comb, j, HC), eps));
#pragma unroll
            for (int r = 0; r < HC; ++r)
                comb[4 * r + j] = mul_rn(comb[4 * r + j], inv);
        }
    }

    // Sinkhorn on the 4x4 Comb logits, then the Post, Comb (and, shifted, next Pre) stores (mix_finish).
    __device__ __forceinline__ void mix_finish(int token, float mix, float (&comb)[16]) const {
        const float eps = a.sinkhorn_eps;
#pragma unroll
        for (int r = 0; r < HC; ++r) {
            const float row_max = fmax_f32(fmax_f32(comb[4 * r], comb[4 * r + 1]), fmax_f32(comb[4 * r + 2], comb[4 * r + 3]));
#pragma unroll
            for (int j = 0; j < HC; ++j)
                comb[4 * r + j] = exp_fast(comb[4 * r + j] - row_max);
            const float inv = rcp_fast(sum4(comb, 4 * r, 1));
#pragma unroll
            for (int j = 0; j < HC; ++j)
                comb[4 * r + j] = fma_rn(comb[4 * r + j], inv, eps);
        }
        normalize_cols(comb, eps);
#pragma unroll 1
        for (int it = 1; it < a.num_sinkhorn_iters; ++it) {
            normalize_rows(comb, eps);
            normalize_cols(comb, eps);
        }

        if (lane < HC) {
            if constexpr (SHIFTED)
                st_f32(a.new_prev_mix + static_cast<i64>(token) * HC + lane, mix);
        } else if (lane < 2 * HC) {
            st_f32(a.new_post_mix + static_cast<i64>(token) * HC + lane - HC, mix);
        }
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < HC; ++r)
                st_v4(a.new_comb + static_cast<i64>(token) * HC * HC + 4 * r, __float_as_uint(comb[4 * r]),
                      __float_as_uint(comb[4 * r + 1]), __float_as_uint(comb[4 * r + 2]), __float_as_uint(comb[4 * r + 3]));
        }
    }

    // -------------------------------------------------------------------------------- Normal mode consumer

    // Warp 0 takes the CTA's next token, reduces its Mix and writes the token and its Pre coefficients to `slot`;
    // the WG meets at the barrier and every warp reads the token (normal_fetch).
    __device__ __forceinline__ int normal_fetch(u32* slot, int bar_id, float (&comb)[16], float& mix) const {
        mix = 0.0f;
        if (warp_in_wg == 0) {
            u32 ticket = 0;
            if (lane == 0)
                ticket = atomicAdd(scratch, 1u);
            ticket = __shfl_sync(0xffffffffu, ticket, 0);
            const int token = bidx + static_cast<int>(ticket) * num_sms;
            if (lane == 0)
                *slot = static_cast<u32>(token);
            if (token < a.num_tokens) {
                mix = mix_reduce(token, comb);
                if (lane < HC)
                    reinterpret_cast<float*>(slot)[1 + lane] = mix;
            }
        }
        bar_sync(bar_id, 128);
        return static_cast<int>(*slot);
    }

    __device__ __forceinline__ float pre_pack(const u16* r_addr, const float (&pre)[4], u64 read_pol, u32 (&retained)[PRE_PACKS][4],
                                              int p, float sqr_sum) const {
        float vals[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            vals[i] = 0.0f;
#pragma unroll
        for (int j = 0; j < HC; ++j) {
            u32 w[4];
            ld_v4_hint(r_addr + j * H, read_pol, w);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                vals[2 * q] = fma_rn(bf16_lo(w[q]), pre[j], vals[2 * q]);
                vals[2 * q + 1] = fma_rn(bf16_hi(w[q]), pre[j], vals[2 * q + 1]);
            }
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const u32 packed = pack_bf16x2(vals[2 * q], vals[2 * q + 1]);
            retained[p][q] = packed;
            const float lo = bf16_lo(packed);
            const float hi = bf16_hi(packed);
            sqr_sum = fma_rn(lo, lo, sqr_sum);
            sqr_sum = fma_rn(hi, hi, sqr_sum);
        }
        return sqr_sum;
    }

    __device__ __forceinline__ void y_pack(u16* y_addr, const u32 (&retained)[PRE_PACKS][4], int p, float scale,
                                           const u32 (&wt)[4]) const {
        u32 out[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const u32 w = retained[p][q];
            const float lo = mul_rn(mul_rn(bf16_lo(w), scale), bf16_lo(wt[q]));
            const float hi = mul_rn(mul_rn(bf16_hi(w), scale), bf16_hi(wt[q]));
            out[q] = pack_bf16x2(lo, hi);
        }
        st_v4(y_addr, out[0], out[1], out[2], out[3]);
    }

    // A Pre warp's part of a token: Pre over its R' packs, the sum of squares across the Pre warps, then y
    // (normal_pre_token). With 4 Pre warps, warp 0 runs the token's Sinkhorn between its Pre and the barrier.
    __device__ __forceinline__ void normal_pre_token(int token, const u32* slot, u32* wg_words, int h0, const u32 (&weights)[PRE_PACKS][4],
                                                     bool last_on, u32 (&retained)[PRE_PACKS][4], float mix,
                                                     float (&comb)[16]) const {
        const int w = warp_in_wg - (4 - PRE_WARPS);
        float* sqr_slot = reinterpret_cast<float*>(wg_words + NORMAL_SQR_WORD);
        const u64 read_pol = policy_evict_first();
        float pre[4];
#pragma unroll
        for (int j = 0; j < HC; ++j)
            pre[j] = reinterpret_cast<const float*>(slot)[1 + j];
        const u16* r_addr = a.new_residual + (static_cast<i64>(token) * (HC * H) + h0);
        const u16* w_addr = a.weight + h0;
        float sqr_sum = 0.0f;
        u32 last_wt[4] = {0, 0, 0, 0};
#pragma unroll
        for (int p = 0; p < PRE_PACKS; ++p) {
            if (p < PRE_PACKS - 1 || PRE_REM == 0) {
                sqr_sum = pre_pack(r_addr + p * NORM_PACK, pre, read_pol, retained, p, sqr_sum);
            } else if (last_on) {
                // The last pack's weights before the barrier (pinned: the compiler would sink them past it).
                ld_nc_v4_pinned(w_addr + p * NORM_PACK, last_wt);
                sqr_sum = pre_pack(r_addr + p * NORM_PACK, pre, read_pol, retained, p, sqr_sum);
            }
        }
        if constexpr (PRE_WARPS == 4) {
            if (warp_in_wg == 0)
                mix_finish(token, mix, comb);
        }
        sqr_sum = warp_sum(sqr_sum);
        if (lane == 0)
            sqr_slot[w] = sqr_sum;
        bar_sync(NORMAL_SQR_BAR + wg, 32 * PRE_WARPS);
        const float* sq = sqr_slot;
        const float s01 = add_rn(sq[0], sq[1]);
        float total;
        if constexpr (PRE_WARPS == 4)
            total = add_rn(s01, add_rn(sq[2], sq[3]));
        else
            total = add_rn(s01, sq[2]);
        const float scale = mul_rn(rsqrt_fast(fma_rn(total, static_cast<float>(1.0 / H), a.rmsnorm_eps)), a.rmsnorm_scale);
        u16* y_addr = a.y + (static_cast<i64>(token) * H + h0);
#pragma unroll
        for (int p = 0; p < PRE_PACKS; ++p) {
            if (p < PRE_PACKS - 1 || PRE_REM == 0) {
                if constexpr (PRODUCER == WARP_K && PRE_WARPS == 3) {
                    y_pack(y_addr + p * NORM_PACK, retained, p, scale, weights[p]);
                } else {
                    u32 wt[4];
                    ld_nc_v4(w_addr + p * NORM_PACK, wt);
                    y_pack(y_addr + p * NORM_PACK, retained, p, scale, wt);
                }
            } else if (last_on) {
                y_pack(y_addr + p * NORM_PACK, retained, p, scale, last_wt);
            }
        }
    }

    __device__ __forceinline__ void normal_consumer() const {
        // normal_pre_packs: a contiguous run of hidden packs per Pre warp, the first PRE_REM warps one more.
        const int w = warp_in_wg - (4 - PRE_WARPS);
        const int first = w * PRE_BASE + (PRE_REM ? min(w, PRE_REM) : 0);
        const int h0 = first * NORM_PACK + lane * 8;
        const bool last_on = PRE_REM ? (w < PRE_REM) : true;
        const int fetch_bar = 1 + wg;
        u32* wg_words = scratch + NORMAL_SLOT_WORD + wg * NORMAL_WG_WORDS;
        u32 retained[PRE_PACKS][4];
        float comb[16];
        // The warp_k build with 3 Pre warps loads the RMSNorm weights once, here (normal_consumer).
        u32 weights[PRE_PACKS][4];
        if constexpr (PRODUCER == WARP_K && PRE_WARPS == 3) {
            const u16* w_src = a.weight + max(h0, 0);       // warp 0's h0 is negative with 3 Pre warps
#pragma unroll
            for (int p = 0; p < PRE_PACKS - (PRE_REM ? 1 : 0); ++p)
                ld_nc_v4_pinned(w_src + p * NORM_PACK, weights[p]);
        }

        int parity = 0;
        float mix;
        int token = normal_fetch(wg_words, fetch_bar, comb, mix);
        while (token < a.num_tokens) {
            const u32* slot = wg_words + parity * NORMAL_SLOT_WORDS;
            if constexpr (PRE_WARPS == 3) {
                if (warp_in_wg == 0)
                    mix_finish(token, mix, comb);
                else
                    normal_pre_token(token, slot, wg_words, h0, weights, last_on, retained, mix, comb);
            } else {
                normal_pre_token(token, slot, wg_words, h0, weights, last_on, retained, mix, comb);
            }
            parity = 1 - parity;
            token = normal_fetch(wg_words + parity * NORMAL_SLOT_WORDS, fetch_bar, comb, mix);
        }
    }

    // -------------------------------------------------------------------------------- Shifted mode consumer

    __device__ __forceinline__ int warp_ticket() const {
        u32 ticket = 0;
        if (lane == 0)
            ticket = atomicAdd(scratch + 1, 1u);
        ticket = __shfl_sync(0xffffffffu, ticket, 0);
        return bidx + static_cast<int>(ticket) * num_sms;
    }

    __device__ __forceinline__ void store_normalized(int token, int h, const u32 (&w)[4], float scale) const {
        u32 wt[4];
        ld_nc_v4(a.weight + h, wt);
        u32 out[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float lo = mul_rn(mul_rn(bf16_lo(w[q]), scale), bf16_lo(wt[q]));
            const float hi = mul_rn(mul_rn(bf16_hi(w[q]), scale), bf16_hi(wt[q]));
            out[q] = pack_bf16x2(lo, hi);
        }
        st_v4(a.y + static_cast<i64>(token) * H + h, out[0], out[1], out[2], out[3]);
    }

    // RMSNorm of one hidden partition of X1 (already in y), from the split sums of X1^2 (norm_task).
    __device__ __forceinline__ void norm_task(int token, int part) const {
        const int m_block = token / BLOCK_M;
        const int row = token % BLOCK_M;
        const int packs_per_part = NORM_PACKS / a.num_norm_parts;
        const int first_pack = part * packs_per_part;
        wait_all_splits(NORM_BARRIER, m_block);
        const i64 first_row = static_cast<i64>(m_block) * a.num_splits * BLOCK_M + row;
        float x1[MAX_SPLITS / 32];
#pragma unroll
        for (int k = 0; k < MAX_SPLITS / 32; ++k) {
            const int sp = lane + 32 * k;
            x1[k] = ld_f32_if(a.x1_partials + first_row + static_cast<i64>(sp) * BLOCK_M, sp < a.num_splits ? 1 : 0);
        }
        float x1_sqr_sum = 0.0f;
#pragma unroll
        for (int k = 0; k < MAX_SPLITS / 32; ++k)
            x1_sqr_sum = x1_sqr_sum + x1[k];
        x1_sqr_sum = warp_sum(x1_sqr_sum);
        const float scale = mul_rn(rsqrt_fast(fma_rn(x1_sqr_sum, static_cast<float>(1.0 / H), a.rmsnorm_eps)), a.rmsnorm_scale);
        const u64 read_pol = policy_evict_first();
        // NORM_UNROLL packs per step, all loads first; a clamped tail load re-reads the part's last pack.
        for (int p0 = 0; p0 < packs_per_part; p0 += NORM_UNROLL) {
            u32 loaded[NORM_UNROLL][4];
#pragma unroll
            for (int u = 0; u < NORM_UNROLL; ++u) {
                const int h = (first_pack + min(p0 + u, packs_per_part - 1)) * NORM_PACK + lane * 8;
                ld_v4_hint(a.y + static_cast<i64>(token) * H + h, read_pol, loaded[u]);
            }
#pragma unroll
            for (int u = 0; u < NORM_UNROLL; ++u) {
                if (p0 + u < packs_per_part)
                    store_normalized(token, (first_pack + p0 + u) * NORM_PACK + lane * 8, loaded[u], scale);
            }
        }
    }

    __device__ __forceinline__ void shifted_consumer() const {
        const int tasks_per_token = a.num_norm_parts + 1;
        const int num_tasks = a.num_tokens * tasks_per_token;
        float comb[16];
        int task = warp_ticket();
        while (task < num_tasks) {
            const int token = task / tasks_per_token;
            const int kind = task % tasks_per_token;
            if (kind == a.num_norm_parts) {
                const float mix = mix_reduce(token, comb);
                mix_finish(token, mix, comb);
            } else {
                norm_task(token, kind);
            }
            task = warp_ticket();
        }
    }

    // -------------------------------------------------------------------------------- entry

    __device__ __forceinline__ void run() {
        // rmsnorm_weight is read only at the very end; bring it into L2 now, each line once.
        if (tidx == INIT_THREAD) {
            for (int ln = bidx; ln < (H * 2) / LINE_BYTES; ln += num_sms)
                prefetch_l2(reinterpret_cast<const char*>(a.weight) + static_cast<i64>(ln) * LINE_BYTES);
        }
        if (tidx < 2)
            scratch[tidx] = 0;   // the consumer queues' tickets
        if constexpr (USE_TMA) {
            if (tidx < NUM_PRODUCER_WGS * FN_STAGES)
                mbar_init(mbar + tidx, 1);
            if constexpr (PRODUCER == WG_K) {
                if (tidx == NUM_PRODUCER_WGS * FN_STAGES || tidx == NUM_PRODUCER_WGS * FN_STAGES + 1)
                    mbar_init(mbar + tidx, 128);
            }
            fence_proxy_async_shared();
        }
        __syncthreads();

        griddepcontrol_wait();
        epoch = ld_acquire_u64(a.launch_epochs + bidx);
        if (tidx == INIT_THREAD) {
            const u64 init_val = state(0);
            fence_acq_rel_gpu();
            for (int mb = bidx; mb < num_m_blocks; mb += num_sms) {
                st_relaxed_u64(line(MIX_BARRIER, mb), init_val);
                if constexpr (SHIFTED)
                    st_relaxed_u64(line(NORM_BARRIER, mb), init_val);
            }
        }

        if constexpr (PRODUCER == WARP_K) {
            if (wg == 0)
                producer_warp_k();
        } else {
            if (wg < NUM_PRODUCER_WGS)
                producer();
        }
        if constexpr (SHIFTED)
            shifted_consumer();
        else
            normal_consumer();
        retire();
    }
};

}  // namespace mhc

template <int H, bool SHIFTED, int PRODUCER, int RES_EVICT_LAST_MAX_TOKENS>
__global__ void __launch_bounds__(mhc::NUM_THREADS, 1) mega_mhc_sm120(const __grid_constant__ mhc::Args args) {
    extern __shared__ __align__(1024) float smem[];
    mhc::MegaMhc<H, SHIFTED, PRODUCER, RES_EVICT_LAST_MAX_TOKENS> k(args, smem);
    k.run();
}

template <int H, bool SHIFTED, int PRODUCER, int RES_EVICT_LAST_MAX_TOKENS>
__global__ void __launch_bounds__(mhc::NUM_THREADS, 1)
mega_mhc_sm120_tma(const __grid_constant__ mhc::Args args, const __grid_constant__ mhc::TensorMap fn_map) {
    extern __shared__ __align__(1024) float smem[];
    mhc::MegaMhc<H, SHIFTED, PRODUCER, RES_EVICT_LAST_MAX_TOKENS, true> k(args, smem, &fn_map);
    k.run();
}
