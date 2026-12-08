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
struct CakeFastDivmod { int32_t divisor; uint32_t multiplier; uint32_t shift_right; };
static_assert(sizeof(CakeFastDivmod) == 12, "CakeFastDivmod CUDA ABI must be 12 bytes");
static_assert(alignof(CakeFastDivmod) == 4, "CakeFastDivmod CUDA ABI must be 4-byte aligned");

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

#define LAUNCH_MIN_BLOCKS 4

#include <math_constants.h>

__device__ __forceinline__ float2 mul_f32x2(float2 a, float2 b) {
    float2 r;
    asm("mul.rn.ftz.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(unsigned long long*)&a), "l"(*(unsigned long long*)&b));
    return r;
}


// ex2_emulation_f32x2 defined in softmax_frag_exp2_cast helper (or standalone)

__device__ __forceinline__ float2 fma_f32x2_rn_ftz(float2 a, float2 b, float2 c) {
    float2 r;
    asm("fma.rn.ftz.f32x2 %0, %1, %2, %3;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b),
          "l"(*(const unsigned long long*)&c));
    return r;
}

extern "C" {

__global__ __launch_bounds__(128, LAUNCH_MIN_BLOCKS) void
kernel_cake_gdp_7b036db8b65d3cd63457(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k, __nv_bfloat16* __restrict__ v, float* __restrict__ initial_state, float* __restrict__ output_state, float* __restrict__ g, float* __restrict__ beta, __nv_bfloat16* __restrict__ out, int* __restrict__ state_indices, int* __restrict__ output_state_indices, int* __restrict__ row_seq, int* __restrict__ row_tok, int* __restrict__ cu_seqlens, CakeFastDivmod heads, float scale, int flags, long long initial_state_size_p0, long long initial_state_stride_p0, long long initial_state_stride_p1, long long initial_state_stride_p2, long long output_state_size_p0, long long output_state_stride_p0, long long output_state_stride_p1, long long output_state_stride_p2, long long q_stride_p0, long long q_stride_p1, long long k_stride_p0, long long k_stride_p1, long long v_stride_p0, long long v_stride_p1, long long g_stride_p0, long long g_stride_p1, long long beta_stride_p0, long long beta_stride_p1, long long out_stride_p0, long long out_stride_p1)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
#if __CUDA_ARCH__ == 1000
    asm volatile("{ .reg .u64 smem_ptr; cvta.to.shared.u64 smem_ptr, %1; cvt.u32.u64 %0, smem_ptr; }" : "=r"(smem) : "l"(smem_raw));
    smem = make_warp_uniform(smem);
#else
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);
#endif

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    float* sK = reinterpret_cast<float*>(smem_raw + 0);
    const int sK_addr = smem + 0;
    float* sQ = reinterpret_cast<float*>(smem_raw + 1536);
    const int sQ_addr = smem + 1536;
    float* sV = reinterpret_cast<float*>(smem_raw + 2048);
    const int sV_addr = smem + 2048;
    float* sAlpha = reinterpret_cast<float*>(smem_raw + 2816);
    const int sAlpha_addr = smem + 2816;
    float* sBeta = reinterpret_cast<float*>(smem_raw + 2820);
    const int sBeta_addr = smem + 2820;

    // === Task calls (declaration order) ===
    uint32_t _fast_div_q_0 = (heads.divisor != 1) ? (__umulhi((uint32_t)((unsigned int)blockIdx.x), heads.multiplier) >> heads.shift_right) : (uint32_t)((unsigned int)blockIdx.x);
    uint32_t _fast_div_r_0 = (uint32_t)((unsigned int)blockIdx.x) - _fast_div_q_0 * (uint32_t)(heads.divisor);
    int row = (int)_fast_div_q_0;
    int h = (int)_fast_div_r_0;
    int tid_0 = tid;
    int lane_local = lane;
    int warp_local = warp;
    int u = tid_0 - tid_0 / 8 * 8;
    int g_row = tid_0 / 8;
    int row0 = g_row * 4;
    unsigned int lane_byte = (unsigned int)(u * 16);
    unsigned int group_byte = (unsigned int)(g_row * 16);
    long long lane_elem = (long long)(u * 4);
    int k_col0 = lane_local * 4;
    int seq = row_seq[row];
    int tok = row_tok[row];
    int seq_start = cu_seqlens[seq];
    int seq_end = cu_seqlens[seq + 1];
    int fresh = ((seq_start == tok && seq_end == tok + 1) ? 1 : 0);
    uint32_t _fast_div_q_1 = (heads.divisor != 1) ? (__umulhi((uint32_t)((unsigned int)gridDim.x), heads.multiplier) >> heads.shift_right) : (uint32_t)((unsigned int)gridDim.x);
    uint32_t _fast_div_r_1 = (uint32_t)((unsigned int)gridDim.x) - _fast_div_q_1 * (uint32_t)(heads.divisor);
    int guard_rows = ((tok == 0 && h == 0) ? (int)_fast_div_q_1 : 0);
    int stale_seen = 0;
    #pragma unroll 1
    for (int other = tid_0; other < guard_rows; other += 128) {
        int o_seq = row_seq[other];
        int o_tok = row_tok[other];
        if (cu_seqlens[o_seq] != o_tok || cu_seqlens[o_seq + 1] != o_tok + 1) {
            stale_seen = 1;
        }
    }
    uint32_t _barrier_vote_0 = __syncthreads_or(stale_seen != 0);
    if (_barrier_vote_0 != 0) {
        fresh = 0;
    }
    alignas(8) float S[64];
    float2 S2[32];
    alignas(8) float k_regs[16];
    float2 k2[8];
    alignas(8) float v_regs[4];
    alignas(8) float o4[4];
    int rd_ok = 0;
    int wr_ok = 0;
    long long rd_head = 0ll;
    long long wr_head = 0ll;
    if (fresh != 0) {
        alignas(8) float r_k[4];
        alignas(8) float r_q[4];
        alignas(8) float r_v[2];
        alignas(8) float r_s[1];
        long long step = (long long)tok * 3ll + (long long)warp_local;
        if (warp_local < 3) {
            {
                uint2 _vld_1;
                _vld_1 = *reinterpret_cast<const uint2*>(k + step * k_stride_p0 + (long long)h * k_stride_p1 + (long long)k_col0);
                uint32_t* _vpairs_1 = reinterpret_cast<uint32_t*>(&_vld_1);
                #pragma unroll
                for (int _pair = 0; _pair < 2; _pair++) {
                    (&r_k[0 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_1[_pair]) << 16);
                    (&r_k[0 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_1[_pair]) & 0xffff0000u);
                }
            }
            long long v_at = step * v_stride_p0 + (long long)h * v_stride_p1 + (long long)(lane_local * 2);
            r_v[0] = (float)v[v_at];
            r_v[1] = (float)v[v_at + 1ll];
            r_s[0] = beta[step * beta_stride_p0 + (long long)h * beta_stride_p1];
        }
        if (warp_local == 3) {
            {
                uint2 _vld_2;
                _vld_2 = *reinterpret_cast<const uint2*>(q + (long long)tok * q_stride_p0 + (long long)h * q_stride_p1 + (long long)k_col0);
                uint32_t* _vpairs_2 = reinterpret_cast<uint32_t*>(&_vld_2);
                #pragma unroll
                for (int _pair = 0; _pair < 2; _pair++) {
                    (&r_q[0 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_2[_pair]) << 16);
                    (&r_q[0 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_2[_pair]) & 0xffff0000u);
                }
            }
            r_s[0] = g[(long long)tok * g_stride_p0 + (long long)h * g_stride_p1];
        }
        int rd_s = state_indices[seq];
        int wr_s = output_state_indices[seq];
        rd_ok = (((flags & 1) != 0 && rd_s >= 0 && initial_state_size_p0 > (long long)rd_s) ? 1 : 0);
        wr_ok = (((flags & 2) != 0 && wr_s >= 0 && output_state_size_p0 > (long long)wr_s) ? 1 : 0);
        rd_head = (long long)rd_s * initial_state_stride_p0 + (long long)h * initial_state_stride_p1;
        wr_head = (long long)wr_s * output_state_stride_p0 + (long long)h * output_state_stride_p1;
        if (rd_ok != 0) {
            {
                float4 _v4 = *reinterpret_cast<const float4*>(initial_state + rd_head + (long long)row0 * initial_state_stride_p2 + lane_elem);
                S[0 + 0] = _v4.x;
                S[0 + 1] = _v4.y;
                S[0 + 2] = _v4.z;
                S[0 + 3] = _v4.w;
            }
            {
                float4 _v4 = *reinterpret_cast<const float4*>(initial_state + rd_head + (long long)row0 * initial_state_stride_p2 + lane_elem + 32ll);
                S[4 + 0] = _v4.x;
                S[4 + 1] = _v4.y;
                S[4 + 2] = _v4.z;
                S[4 + 3] = _v4.w;
            }
            {
                float4 _v4 = *reinterpret_cast<const float4*>(initial_state + rd_head + (long long)row0 * initial_state_stride_p2 + lane_elem + 64ll);
                S[8 + 0] = _v4.x;
                S[8 + 1] = _v4.y;
                S[8 + 2] = _v4.z;
                S[8 + 3] = _v4.w;
            }
            {
                float4 _v4 = *reinterpret_cast<const float4*>(initial_state + rd_head + (long long)row0 * initial_state_stride_p2 + lane_elem + 96ll);
                S[12 + 0] = _v4.x;
                S[12 + 1] = _v4.y;
                S[12 + 2] = _v4.z;
                S[12 + 3] = _v4.w;
            }
            {
                float4 _v4 = *reinterpret_cast<const float4*>(initial_state + rd_head + (long long)row0 * initial_state_stride_p2 + lane_elem + initial_state_stride_p2);
                S[16 + 0] = _v4.x;
                S[16 + 1] = _v4.y;
                S[16 + 2] = _v4.z;
                S[16 + 3] = _v4.w;
            }
            {
                float4 _v4 = *reinterpret_cast<const float4*>(initial_state + rd_head + (long long)row0 * initial_state_stride_p2 + lane_elem + initial_state_stride_p2 + 32ll);
                S[20 + 0] = _v4.x;
                S[20 + 1] = _v4.y;
                S[20 + 2] = _v4.z;
                S[20 + 3] = _v4.w;
            }
            {
                float4 _v4 = *reinterpret_cast<const float4*>(initial_state + rd_head + (long long)row0 * initial_state_stride_p2 + lane_elem + initial_state_stride_p2 + 64ll);
                S[24 + 0] = _v4.x;
                S[24 + 1] = _v4.y;
                S[24 + 2] = _v4.z;
                S[24 + 3] = _v4.w;
            }
            {
                float4 _v4 = *reinterpret_cast<const float4*>(initial_state + rd_head + (long long)row0 * initial_state_stride_p2 + lane_elem + initial_state_stride_p2 + 96ll);
                S[28 + 0] = _v4.x;
                S[28 + 1] = _v4.y;
                S[28 + 2] = _v4.z;
                S[28 + 3] = _v4.w;
            }
            {
                float4 _v4 = *reinterpret_cast<const float4*>(initial_state + rd_head + (long long)row0 * initial_state_stride_p2 + lane_elem + 2ll * initial_state_stride_p2);
                S[32 + 0] = _v4.x;
                S[32 + 1] = _v4.y;
                S[32 + 2] = _v4.z;
                S[32 + 3] = _v4.w;
            }
            {
                float4 _v4 = *reinterpret_cast<const float4*>(initial_state + rd_head + (long long)row0 * initial_state_stride_p2 + lane_elem + 2ll * initial_state_stride_p2 + 32ll);
                S[36 + 0] = _v4.x;
                S[36 + 1] = _v4.y;
                S[36 + 2] = _v4.z;
                S[36 + 3] = _v4.w;
            }
            {
                float4 _v4 = *reinterpret_cast<const float4*>(initial_state + rd_head + (long long)row0 * initial_state_stride_p2 + lane_elem + 2ll * initial_state_stride_p2 + 64ll);
                S[40 + 0] = _v4.x;
                S[40 + 1] = _v4.y;
                S[40 + 2] = _v4.z;
                S[40 + 3] = _v4.w;
            }
            {
                float4 _v4 = *reinterpret_cast<const float4*>(initial_state + rd_head + (long long)row0 * initial_state_stride_p2 + lane_elem + 2ll * initial_state_stride_p2 + 96ll);
                S[44 + 0] = _v4.x;
                S[44 + 1] = _v4.y;
                S[44 + 2] = _v4.z;
                S[44 + 3] = _v4.w;
            }
            {
                float4 _v4 = *reinterpret_cast<const float4*>(initial_state + rd_head + (long long)row0 * initial_state_stride_p2 + lane_elem + 3ll * initial_state_stride_p2);
                S[48 + 0] = _v4.x;
                S[48 + 1] = _v4.y;
                S[48 + 2] = _v4.z;
                S[48 + 3] = _v4.w;
            }
            {
                float4 _v4 = *reinterpret_cast<const float4*>(initial_state + rd_head + (long long)row0 * initial_state_stride_p2 + lane_elem + 3ll * initial_state_stride_p2 + 32ll);
                S[52 + 0] = _v4.x;
                S[52 + 1] = _v4.y;
                S[52 + 2] = _v4.z;
                S[52 + 3] = _v4.w;
            }
            {
                float4 _v4 = *reinterpret_cast<const float4*>(initial_state + rd_head + (long long)row0 * initial_state_stride_p2 + lane_elem + 3ll * initial_state_stride_p2 + 64ll);
                S[56 + 0] = _v4.x;
                S[56 + 1] = _v4.y;
                S[56 + 2] = _v4.z;
                S[56 + 3] = _v4.w;
            }
            {
                float4 _v4 = *reinterpret_cast<const float4*>(initial_state + rd_head + (long long)row0 * initial_state_stride_p2 + lane_elem + 3ll * initial_state_stride_p2 + 96ll);
                S[60 + 0] = _v4.x;
                S[60 + 1] = _v4.y;
                S[60 + 2] = _v4.z;
                S[60 + 3] = _v4.w;
            }
        }
        if (rd_ok == 0) {
            S[0] = 0.0f;
            S[1] = 0.0f;
            S[2] = 0.0f;
            S[3] = 0.0f;
            S[4] = 0.0f;
            S[5] = 0.0f;
            S[6] = 0.0f;
            S[7] = 0.0f;
            S[8] = 0.0f;
            S[9] = 0.0f;
            S[10] = 0.0f;
            S[11] = 0.0f;
            S[12] = 0.0f;
            S[13] = 0.0f;
            S[14] = 0.0f;
            S[15] = 0.0f;
            S[16] = 0.0f;
            S[17] = 0.0f;
            S[18] = 0.0f;
            S[19] = 0.0f;
            S[20] = 0.0f;
            S[21] = 0.0f;
            S[22] = 0.0f;
            S[23] = 0.0f;
            S[24] = 0.0f;
            S[25] = 0.0f;
            S[26] = 0.0f;
            S[27] = 0.0f;
            S[28] = 0.0f;
            S[29] = 0.0f;
            S[30] = 0.0f;
            S[31] = 0.0f;
            S[32] = 0.0f;
            S[33] = 0.0f;
            S[34] = 0.0f;
            S[35] = 0.0f;
            S[36] = 0.0f;
            S[37] = 0.0f;
            S[38] = 0.0f;
            S[39] = 0.0f;
            S[40] = 0.0f;
            S[41] = 0.0f;
            S[42] = 0.0f;
            S[43] = 0.0f;
            S[44] = 0.0f;
            S[45] = 0.0f;
            S[46] = 0.0f;
            S[47] = 0.0f;
            S[48] = 0.0f;
            S[49] = 0.0f;
            S[50] = 0.0f;
            S[51] = 0.0f;
            S[52] = 0.0f;
            S[53] = 0.0f;
            S[54] = 0.0f;
            S[55] = 0.0f;
            S[56] = 0.0f;
            S[57] = 0.0f;
            S[58] = 0.0f;
            S[59] = 0.0f;
            S[60] = 0.0f;
            S[61] = 0.0f;
            S[62] = 0.0f;
            S[63] = 0.0f;
        }
        if (warp_local < 3) {
            float2 x0 = make_float2(r_k[0], r_k[1]);
            float2 x1 = make_float2(r_k[2], r_k[3]);
            float norm = scale;
            sK[warp_local * 128 + k_col0] = x0.x;
            sK[warp_local * 128 + k_col0 + 1] = x0.y;
            sK[warp_local * 128 + k_col0 + 2] = x1.x;
            sK[warp_local * 128 + k_col0 + 3] = x1.y;
            sV[warp_local * 64 + lane_local * 2] = r_v[0];
            sV[warp_local * 64 + lane_local * 2 + 1] = r_v[1];
            if (lane_local == 0) {
                sBeta[warp_local] = r_s[0];
            }
        }
        if (warp_local == 3) {
            float2 x0_1 = make_float2(r_q[0], r_q[1]);
            float2 x1_1 = make_float2(r_q[2], r_q[3]);
            float norm_1 = scale;
            float2 norm2 = make_float2(norm_1, norm_1);
            x0_1 = mul_f32x2(x0_1, norm2);
            x1_1 = mul_f32x2(x1_1, norm2);
            sQ[k_col0] = x0_1.x;
            sQ[k_col0 + 1] = x0_1.y;
            sQ[k_col0 + 2] = x1_1.x;
            sQ[k_col0 + 3] = x1_1.y;
            if (lane_local == 0) {
                sAlpha[0] = r_s[0];
            }
        }
    }
    __syncthreads();
    if (fresh != 0) {
        S2[0] = make_float2(S[0], S[1]);
        S2[1] = make_float2(S[2], S[3]);
        S2[2] = make_float2(S[4], S[5]);
        S2[3] = make_float2(S[6], S[7]);
        S2[4] = make_float2(S[8], S[9]);
        S2[5] = make_float2(S[10], S[11]);
        S2[6] = make_float2(S[12], S[13]);
        S2[7] = make_float2(S[14], S[15]);
        S2[8] = make_float2(S[16], S[17]);
        S2[9] = make_float2(S[18], S[19]);
        S2[10] = make_float2(S[20], S[21]);
        S2[11] = make_float2(S[22], S[23]);
        S2[12] = make_float2(S[24], S[25]);
        S2[13] = make_float2(S[26], S[27]);
        S2[14] = make_float2(S[28], S[29]);
        S2[15] = make_float2(S[30], S[31]);
        S2[16] = make_float2(S[32], S[33]);
        S2[17] = make_float2(S[34], S[35]);
        S2[18] = make_float2(S[36], S[37]);
        S2[19] = make_float2(S[38], S[39]);
        S2[20] = make_float2(S[40], S[41]);
        S2[21] = make_float2(S[42], S[43]);
        S2[22] = make_float2(S[44], S[45]);
        S2[23] = make_float2(S[46], S[47]);
        S2[24] = make_float2(S[48], S[49]);
        S2[25] = make_float2(S[50], S[51]);
        S2[26] = make_float2(S[52], S[53]);
        S2[27] = make_float2(S[54], S[55]);
        S2[28] = make_float2(S[56], S[57]);
        S2[29] = make_float2(S[58], S[59]);
        S2[30] = make_float2(S[60], S[61]);
        S2[31] = make_float2(S[62], S[63]);
        int t0 = 0;
        float alpha = sAlpha[t0];
        float2 alpha2 = make_float2(alpha, alpha);
        S2[0] = mul_f32x2(S2[0], alpha2);
        S2[1] = mul_f32x2(S2[1], alpha2);
        S2[2] = mul_f32x2(S2[2], alpha2);
        S2[3] = mul_f32x2(S2[3], alpha2);
        S2[4] = mul_f32x2(S2[4], alpha2);
        S2[5] = mul_f32x2(S2[5], alpha2);
        S2[6] = mul_f32x2(S2[6], alpha2);
        S2[7] = mul_f32x2(S2[7], alpha2);
        S2[8] = mul_f32x2(S2[8], alpha2);
        S2[9] = mul_f32x2(S2[9], alpha2);
        S2[10] = mul_f32x2(S2[10], alpha2);
        S2[11] = mul_f32x2(S2[11], alpha2);
        S2[12] = mul_f32x2(S2[12], alpha2);
        S2[13] = mul_f32x2(S2[13], alpha2);
        S2[14] = mul_f32x2(S2[14], alpha2);
        S2[15] = mul_f32x2(S2[15], alpha2);
        S2[16] = mul_f32x2(S2[16], alpha2);
        S2[17] = mul_f32x2(S2[17], alpha2);
        S2[18] = mul_f32x2(S2[18], alpha2);
        S2[19] = mul_f32x2(S2[19], alpha2);
        S2[20] = mul_f32x2(S2[20], alpha2);
        S2[21] = mul_f32x2(S2[21], alpha2);
        S2[22] = mul_f32x2(S2[22], alpha2);
        S2[23] = mul_f32x2(S2[23], alpha2);
        S2[24] = mul_f32x2(S2[24], alpha2);
        S2[25] = mul_f32x2(S2[25], alpha2);
        S2[26] = mul_f32x2(S2[26], alpha2);
        S2[27] = mul_f32x2(S2[27], alpha2);
        S2[28] = mul_f32x2(S2[28], alpha2);
        S2[29] = mul_f32x2(S2[29], alpha2);
        S2[30] = mul_f32x2(S2[30], alpha2);
        S2[31] = mul_f32x2(S2[31], alpha2);
        int m_0 = t0 * 3;
        unsigned int kbase_0 = sK_addr + (unsigned int)(m_0 * 512) + lane_byte;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[0])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 3]))
            : "r"(kbase_0));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[4])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 3]))
            : "r"(kbase_0 + 128));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[8])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 3]))
            : "r"(kbase_0 + 256));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[12])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 3]))
            : "r"(kbase_0 + 384));
        k2[0] = make_float2(k_regs[0], k_regs[1]);
        k2[1] = make_float2(k_regs[2], k_regs[3]);
        k2[2] = make_float2(k_regs[4], k_regs[5]);
        k2[3] = make_float2(k_regs[6], k_regs[7]);
        k2[4] = make_float2(k_regs[8], k_regs[9]);
        k2[5] = make_float2(k_regs[10], k_regs[11]);
        k2[6] = make_float2(k_regs[12], k_regs[13]);
        k2[7] = make_float2(k_regs[14], k_regs[15]);
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&v_regs[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_regs[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_regs[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_regs[(0) + 3]))
            : "r"(sV_addr + (unsigned int)(m_0 * 256) + group_byte));
        float beta_0 = sBeta[m_0];
        float2 acc0 = make_float2(0.0f, 0.0f);
        acc0 = fma_f32x2_rn_ftz(S2[0], k2[0], acc0);
        acc0 = fma_f32x2_rn_ftz(S2[1], k2[1], acc0);
        acc0 = fma_f32x2_rn_ftz(S2[2], k2[2], acc0);
        acc0 = fma_f32x2_rn_ftz(S2[3], k2[3], acc0);
        acc0 = fma_f32x2_rn_ftz(S2[4], k2[4], acc0);
        acc0 = fma_f32x2_rn_ftz(S2[5], k2[5], acc0);
        acc0 = fma_f32x2_rn_ftz(S2[6], k2[6], acc0);
        acc0 = fma_f32x2_rn_ftz(S2[7], k2[7], acc0);
        float dot = acc0.x + acc0.y;
        float _shfl_xor_sync_19 = __shfl_xor_sync(0xFFFFFFFF, dot, 1);
        dot = dot + _shfl_xor_sync_19;
        float _shfl_xor_sync_20 = __shfl_xor_sync(0xFFFFFFFF, dot, 2);
        dot = dot + _shfl_xor_sync_20;
        float _shfl_xor_sync_21 = __shfl_xor_sync(0xFFFFFFFF, dot, 4);
        dot = dot + _shfl_xor_sync_21;
        float vn_0 = (v_regs[0] - dot) * beta_0;
        float2 vn2_0 = make_float2(vn_0, vn_0);
        S2[0] = fma_f32x2_rn_ftz(k2[0], vn2_0, S2[0]);
        S2[1] = fma_f32x2_rn_ftz(k2[1], vn2_0, S2[1]);
        S2[2] = fma_f32x2_rn_ftz(k2[2], vn2_0, S2[2]);
        S2[3] = fma_f32x2_rn_ftz(k2[3], vn2_0, S2[3]);
        S2[4] = fma_f32x2_rn_ftz(k2[4], vn2_0, S2[4]);
        S2[5] = fma_f32x2_rn_ftz(k2[5], vn2_0, S2[5]);
        S2[6] = fma_f32x2_rn_ftz(k2[6], vn2_0, S2[6]);
        S2[7] = fma_f32x2_rn_ftz(k2[7], vn2_0, S2[7]);
        float2 acc0_0 = make_float2(0.0f, 0.0f);
        acc0_0 = fma_f32x2_rn_ftz(S2[8], k2[0], acc0_0);
        acc0_0 = fma_f32x2_rn_ftz(S2[9], k2[1], acc0_0);
        acc0_0 = fma_f32x2_rn_ftz(S2[10], k2[2], acc0_0);
        acc0_0 = fma_f32x2_rn_ftz(S2[11], k2[3], acc0_0);
        acc0_0 = fma_f32x2_rn_ftz(S2[12], k2[4], acc0_0);
        acc0_0 = fma_f32x2_rn_ftz(S2[13], k2[5], acc0_0);
        acc0_0 = fma_f32x2_rn_ftz(S2[14], k2[6], acc0_0);
        acc0_0 = fma_f32x2_rn_ftz(S2[15], k2[7], acc0_0);
        float dot_0 = acc0_0.x + acc0_0.y;
        float _shfl_xor_sync_22 = __shfl_xor_sync(0xFFFFFFFF, dot_0, 1);
        dot_0 = dot_0 + _shfl_xor_sync_22;
        float _shfl_xor_sync_23 = __shfl_xor_sync(0xFFFFFFFF, dot_0, 2);
        dot_0 = dot_0 + _shfl_xor_sync_23;
        float _shfl_xor_sync_24 = __shfl_xor_sync(0xFFFFFFFF, dot_0, 4);
        dot_0 = dot_0 + _shfl_xor_sync_24;
        float vn_1 = (v_regs[1] - dot_0) * beta_0;
        float2 vn2_1 = make_float2(vn_1, vn_1);
        S2[8] = fma_f32x2_rn_ftz(k2[0], vn2_1, S2[8]);
        S2[9] = fma_f32x2_rn_ftz(k2[1], vn2_1, S2[9]);
        S2[10] = fma_f32x2_rn_ftz(k2[2], vn2_1, S2[10]);
        S2[11] = fma_f32x2_rn_ftz(k2[3], vn2_1, S2[11]);
        S2[12] = fma_f32x2_rn_ftz(k2[4], vn2_1, S2[12]);
        S2[13] = fma_f32x2_rn_ftz(k2[5], vn2_1, S2[13]);
        S2[14] = fma_f32x2_rn_ftz(k2[6], vn2_1, S2[14]);
        S2[15] = fma_f32x2_rn_ftz(k2[7], vn2_1, S2[15]);
        float2 acc0_1 = make_float2(0.0f, 0.0f);
        acc0_1 = fma_f32x2_rn_ftz(S2[16], k2[0], acc0_1);
        acc0_1 = fma_f32x2_rn_ftz(S2[17], k2[1], acc0_1);
        acc0_1 = fma_f32x2_rn_ftz(S2[18], k2[2], acc0_1);
        acc0_1 = fma_f32x2_rn_ftz(S2[19], k2[3], acc0_1);
        acc0_1 = fma_f32x2_rn_ftz(S2[20], k2[4], acc0_1);
        acc0_1 = fma_f32x2_rn_ftz(S2[21], k2[5], acc0_1);
        acc0_1 = fma_f32x2_rn_ftz(S2[22], k2[6], acc0_1);
        acc0_1 = fma_f32x2_rn_ftz(S2[23], k2[7], acc0_1);
        float dot_1 = acc0_1.x + acc0_1.y;
        float _shfl_xor_sync_25 = __shfl_xor_sync(0xFFFFFFFF, dot_1, 1);
        dot_1 = dot_1 + _shfl_xor_sync_25;
        float _shfl_xor_sync_26 = __shfl_xor_sync(0xFFFFFFFF, dot_1, 2);
        dot_1 = dot_1 + _shfl_xor_sync_26;
        float _shfl_xor_sync_27 = __shfl_xor_sync(0xFFFFFFFF, dot_1, 4);
        dot_1 = dot_1 + _shfl_xor_sync_27;
        float vn_2 = (v_regs[2] - dot_1) * beta_0;
        float2 vn2_2 = make_float2(vn_2, vn_2);
        S2[16] = fma_f32x2_rn_ftz(k2[0], vn2_2, S2[16]);
        S2[17] = fma_f32x2_rn_ftz(k2[1], vn2_2, S2[17]);
        S2[18] = fma_f32x2_rn_ftz(k2[2], vn2_2, S2[18]);
        S2[19] = fma_f32x2_rn_ftz(k2[3], vn2_2, S2[19]);
        S2[20] = fma_f32x2_rn_ftz(k2[4], vn2_2, S2[20]);
        S2[21] = fma_f32x2_rn_ftz(k2[5], vn2_2, S2[21]);
        S2[22] = fma_f32x2_rn_ftz(k2[6], vn2_2, S2[22]);
        S2[23] = fma_f32x2_rn_ftz(k2[7], vn2_2, S2[23]);
        float2 acc0_2 = make_float2(0.0f, 0.0f);
        acc0_2 = fma_f32x2_rn_ftz(S2[24], k2[0], acc0_2);
        acc0_2 = fma_f32x2_rn_ftz(S2[25], k2[1], acc0_2);
        acc0_2 = fma_f32x2_rn_ftz(S2[26], k2[2], acc0_2);
        acc0_2 = fma_f32x2_rn_ftz(S2[27], k2[3], acc0_2);
        acc0_2 = fma_f32x2_rn_ftz(S2[28], k2[4], acc0_2);
        acc0_2 = fma_f32x2_rn_ftz(S2[29], k2[5], acc0_2);
        acc0_2 = fma_f32x2_rn_ftz(S2[30], k2[6], acc0_2);
        acc0_2 = fma_f32x2_rn_ftz(S2[31], k2[7], acc0_2);
        float dot_2 = acc0_2.x + acc0_2.y;
        float _shfl_xor_sync_28 = __shfl_xor_sync(0xFFFFFFFF, dot_2, 1);
        dot_2 = dot_2 + _shfl_xor_sync_28;
        float _shfl_xor_sync_29 = __shfl_xor_sync(0xFFFFFFFF, dot_2, 2);
        dot_2 = dot_2 + _shfl_xor_sync_29;
        float _shfl_xor_sync_30 = __shfl_xor_sync(0xFFFFFFFF, dot_2, 4);
        dot_2 = dot_2 + _shfl_xor_sync_30;
        float vn_3 = (v_regs[3] - dot_2) * beta_0;
        float2 vn2_3 = make_float2(vn_3, vn_3);
        S2[24] = fma_f32x2_rn_ftz(k2[0], vn2_3, S2[24]);
        S2[25] = fma_f32x2_rn_ftz(k2[1], vn2_3, S2[25]);
        S2[26] = fma_f32x2_rn_ftz(k2[2], vn2_3, S2[26]);
        S2[27] = fma_f32x2_rn_ftz(k2[3], vn2_3, S2[27]);
        S2[28] = fma_f32x2_rn_ftz(k2[4], vn2_3, S2[28]);
        S2[29] = fma_f32x2_rn_ftz(k2[5], vn2_3, S2[29]);
        S2[30] = fma_f32x2_rn_ftz(k2[6], vn2_3, S2[30]);
        S2[31] = fma_f32x2_rn_ftz(k2[7], vn2_3, S2[31]);
        int m_1 = t0 * 3 + 1;
        unsigned int kbase_1 = sK_addr + (unsigned int)(m_1 * 512) + lane_byte;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[0])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 3]))
            : "r"(kbase_1));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[4])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 3]))
            : "r"(kbase_1 + 128));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[8])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 3]))
            : "r"(kbase_1 + 256));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[12])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 3]))
            : "r"(kbase_1 + 384));
        k2[0] = make_float2(k_regs[0], k_regs[1]);
        k2[1] = make_float2(k_regs[2], k_regs[3]);
        k2[2] = make_float2(k_regs[4], k_regs[5]);
        k2[3] = make_float2(k_regs[6], k_regs[7]);
        k2[4] = make_float2(k_regs[8], k_regs[9]);
        k2[5] = make_float2(k_regs[10], k_regs[11]);
        k2[6] = make_float2(k_regs[12], k_regs[13]);
        k2[7] = make_float2(k_regs[14], k_regs[15]);
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&v_regs[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_regs[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_regs[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_regs[(0) + 3]))
            : "r"(sV_addr + (unsigned int)(m_1 * 256) + group_byte));
        float beta_1 = sBeta[m_1];
        float2 acc0_3 = make_float2(0.0f, 0.0f);
        acc0_3 = fma_f32x2_rn_ftz(S2[0], k2[0], acc0_3);
        acc0_3 = fma_f32x2_rn_ftz(S2[1], k2[1], acc0_3);
        acc0_3 = fma_f32x2_rn_ftz(S2[2], k2[2], acc0_3);
        acc0_3 = fma_f32x2_rn_ftz(S2[3], k2[3], acc0_3);
        acc0_3 = fma_f32x2_rn_ftz(S2[4], k2[4], acc0_3);
        acc0_3 = fma_f32x2_rn_ftz(S2[5], k2[5], acc0_3);
        acc0_3 = fma_f32x2_rn_ftz(S2[6], k2[6], acc0_3);
        acc0_3 = fma_f32x2_rn_ftz(S2[7], k2[7], acc0_3);
        float dot_3 = acc0_3.x + acc0_3.y;
        float _shfl_xor_sync_31 = __shfl_xor_sync(0xFFFFFFFF, dot_3, 1);
        dot_3 = dot_3 + _shfl_xor_sync_31;
        float _shfl_xor_sync_32 = __shfl_xor_sync(0xFFFFFFFF, dot_3, 2);
        dot_3 = dot_3 + _shfl_xor_sync_32;
        float _shfl_xor_sync_33 = __shfl_xor_sync(0xFFFFFFFF, dot_3, 4);
        dot_3 = dot_3 + _shfl_xor_sync_33;
        float vn_4 = (v_regs[0] - dot_3) * beta_1;
        float2 vn2_4 = make_float2(vn_4, vn_4);
        S2[0] = fma_f32x2_rn_ftz(k2[0], vn2_4, S2[0]);
        S2[1] = fma_f32x2_rn_ftz(k2[1], vn2_4, S2[1]);
        S2[2] = fma_f32x2_rn_ftz(k2[2], vn2_4, S2[2]);
        S2[3] = fma_f32x2_rn_ftz(k2[3], vn2_4, S2[3]);
        S2[4] = fma_f32x2_rn_ftz(k2[4], vn2_4, S2[4]);
        S2[5] = fma_f32x2_rn_ftz(k2[5], vn2_4, S2[5]);
        S2[6] = fma_f32x2_rn_ftz(k2[6], vn2_4, S2[6]);
        S2[7] = fma_f32x2_rn_ftz(k2[7], vn2_4, S2[7]);
        float2 acc0_4 = make_float2(0.0f, 0.0f);
        acc0_4 = fma_f32x2_rn_ftz(S2[8], k2[0], acc0_4);
        acc0_4 = fma_f32x2_rn_ftz(S2[9], k2[1], acc0_4);
        acc0_4 = fma_f32x2_rn_ftz(S2[10], k2[2], acc0_4);
        acc0_4 = fma_f32x2_rn_ftz(S2[11], k2[3], acc0_4);
        acc0_4 = fma_f32x2_rn_ftz(S2[12], k2[4], acc0_4);
        acc0_4 = fma_f32x2_rn_ftz(S2[13], k2[5], acc0_4);
        acc0_4 = fma_f32x2_rn_ftz(S2[14], k2[6], acc0_4);
        acc0_4 = fma_f32x2_rn_ftz(S2[15], k2[7], acc0_4);
        float dot_4 = acc0_4.x + acc0_4.y;
        float _shfl_xor_sync_34 = __shfl_xor_sync(0xFFFFFFFF, dot_4, 1);
        dot_4 = dot_4 + _shfl_xor_sync_34;
        float _shfl_xor_sync_35 = __shfl_xor_sync(0xFFFFFFFF, dot_4, 2);
        dot_4 = dot_4 + _shfl_xor_sync_35;
        float _shfl_xor_sync_36 = __shfl_xor_sync(0xFFFFFFFF, dot_4, 4);
        dot_4 = dot_4 + _shfl_xor_sync_36;
        float vn_5 = (v_regs[1] - dot_4) * beta_1;
        float2 vn2_5 = make_float2(vn_5, vn_5);
        S2[8] = fma_f32x2_rn_ftz(k2[0], vn2_5, S2[8]);
        S2[9] = fma_f32x2_rn_ftz(k2[1], vn2_5, S2[9]);
        S2[10] = fma_f32x2_rn_ftz(k2[2], vn2_5, S2[10]);
        S2[11] = fma_f32x2_rn_ftz(k2[3], vn2_5, S2[11]);
        S2[12] = fma_f32x2_rn_ftz(k2[4], vn2_5, S2[12]);
        S2[13] = fma_f32x2_rn_ftz(k2[5], vn2_5, S2[13]);
        S2[14] = fma_f32x2_rn_ftz(k2[6], vn2_5, S2[14]);
        S2[15] = fma_f32x2_rn_ftz(k2[7], vn2_5, S2[15]);
        float2 acc0_5 = make_float2(0.0f, 0.0f);
        acc0_5 = fma_f32x2_rn_ftz(S2[16], k2[0], acc0_5);
        acc0_5 = fma_f32x2_rn_ftz(S2[17], k2[1], acc0_5);
        acc0_5 = fma_f32x2_rn_ftz(S2[18], k2[2], acc0_5);
        acc0_5 = fma_f32x2_rn_ftz(S2[19], k2[3], acc0_5);
        acc0_5 = fma_f32x2_rn_ftz(S2[20], k2[4], acc0_5);
        acc0_5 = fma_f32x2_rn_ftz(S2[21], k2[5], acc0_5);
        acc0_5 = fma_f32x2_rn_ftz(S2[22], k2[6], acc0_5);
        acc0_5 = fma_f32x2_rn_ftz(S2[23], k2[7], acc0_5);
        float dot_5 = acc0_5.x + acc0_5.y;
        float _shfl_xor_sync_37 = __shfl_xor_sync(0xFFFFFFFF, dot_5, 1);
        dot_5 = dot_5 + _shfl_xor_sync_37;
        float _shfl_xor_sync_38 = __shfl_xor_sync(0xFFFFFFFF, dot_5, 2);
        dot_5 = dot_5 + _shfl_xor_sync_38;
        float _shfl_xor_sync_39 = __shfl_xor_sync(0xFFFFFFFF, dot_5, 4);
        dot_5 = dot_5 + _shfl_xor_sync_39;
        float vn_6 = (v_regs[2] - dot_5) * beta_1;
        float2 vn2_6 = make_float2(vn_6, vn_6);
        S2[16] = fma_f32x2_rn_ftz(k2[0], vn2_6, S2[16]);
        S2[17] = fma_f32x2_rn_ftz(k2[1], vn2_6, S2[17]);
        S2[18] = fma_f32x2_rn_ftz(k2[2], vn2_6, S2[18]);
        S2[19] = fma_f32x2_rn_ftz(k2[3], vn2_6, S2[19]);
        S2[20] = fma_f32x2_rn_ftz(k2[4], vn2_6, S2[20]);
        S2[21] = fma_f32x2_rn_ftz(k2[5], vn2_6, S2[21]);
        S2[22] = fma_f32x2_rn_ftz(k2[6], vn2_6, S2[22]);
        S2[23] = fma_f32x2_rn_ftz(k2[7], vn2_6, S2[23]);
        float2 acc0_6 = make_float2(0.0f, 0.0f);
        acc0_6 = fma_f32x2_rn_ftz(S2[24], k2[0], acc0_6);
        acc0_6 = fma_f32x2_rn_ftz(S2[25], k2[1], acc0_6);
        acc0_6 = fma_f32x2_rn_ftz(S2[26], k2[2], acc0_6);
        acc0_6 = fma_f32x2_rn_ftz(S2[27], k2[3], acc0_6);
        acc0_6 = fma_f32x2_rn_ftz(S2[28], k2[4], acc0_6);
        acc0_6 = fma_f32x2_rn_ftz(S2[29], k2[5], acc0_6);
        acc0_6 = fma_f32x2_rn_ftz(S2[30], k2[6], acc0_6);
        acc0_6 = fma_f32x2_rn_ftz(S2[31], k2[7], acc0_6);
        float dot_6 = acc0_6.x + acc0_6.y;
        float _shfl_xor_sync_40 = __shfl_xor_sync(0xFFFFFFFF, dot_6, 1);
        dot_6 = dot_6 + _shfl_xor_sync_40;
        float _shfl_xor_sync_41 = __shfl_xor_sync(0xFFFFFFFF, dot_6, 2);
        dot_6 = dot_6 + _shfl_xor_sync_41;
        float _shfl_xor_sync_42 = __shfl_xor_sync(0xFFFFFFFF, dot_6, 4);
        dot_6 = dot_6 + _shfl_xor_sync_42;
        float vn_7 = (v_regs[3] - dot_6) * beta_1;
        float2 vn2_7 = make_float2(vn_7, vn_7);
        S2[24] = fma_f32x2_rn_ftz(k2[0], vn2_7, S2[24]);
        S2[25] = fma_f32x2_rn_ftz(k2[1], vn2_7, S2[25]);
        S2[26] = fma_f32x2_rn_ftz(k2[2], vn2_7, S2[26]);
        S2[27] = fma_f32x2_rn_ftz(k2[3], vn2_7, S2[27]);
        S2[28] = fma_f32x2_rn_ftz(k2[4], vn2_7, S2[28]);
        S2[29] = fma_f32x2_rn_ftz(k2[5], vn2_7, S2[29]);
        S2[30] = fma_f32x2_rn_ftz(k2[6], vn2_7, S2[30]);
        S2[31] = fma_f32x2_rn_ftz(k2[7], vn2_7, S2[31]);
        int m_2 = t0 * 3 + 2;
        unsigned int kbase_2 = sK_addr + (unsigned int)(m_2 * 512) + lane_byte;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[0])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 3]))
            : "r"(kbase_2));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[4])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 3]))
            : "r"(kbase_2 + 128));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[8])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 3]))
            : "r"(kbase_2 + 256));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[12])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 3]))
            : "r"(kbase_2 + 384));
        k2[0] = make_float2(k_regs[0], k_regs[1]);
        k2[1] = make_float2(k_regs[2], k_regs[3]);
        k2[2] = make_float2(k_regs[4], k_regs[5]);
        k2[3] = make_float2(k_regs[6], k_regs[7]);
        k2[4] = make_float2(k_regs[8], k_regs[9]);
        k2[5] = make_float2(k_regs[10], k_regs[11]);
        k2[6] = make_float2(k_regs[12], k_regs[13]);
        k2[7] = make_float2(k_regs[14], k_regs[15]);
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&v_regs[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_regs[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_regs[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_regs[(0) + 3]))
            : "r"(sV_addr + (unsigned int)(m_2 * 256) + group_byte));
        float beta_2 = sBeta[m_2];
        float2 acc0_7 = make_float2(0.0f, 0.0f);
        acc0_7 = fma_f32x2_rn_ftz(S2[0], k2[0], acc0_7);
        acc0_7 = fma_f32x2_rn_ftz(S2[1], k2[1], acc0_7);
        acc0_7 = fma_f32x2_rn_ftz(S2[2], k2[2], acc0_7);
        acc0_7 = fma_f32x2_rn_ftz(S2[3], k2[3], acc0_7);
        acc0_7 = fma_f32x2_rn_ftz(S2[4], k2[4], acc0_7);
        acc0_7 = fma_f32x2_rn_ftz(S2[5], k2[5], acc0_7);
        acc0_7 = fma_f32x2_rn_ftz(S2[6], k2[6], acc0_7);
        acc0_7 = fma_f32x2_rn_ftz(S2[7], k2[7], acc0_7);
        float dot_7 = acc0_7.x + acc0_7.y;
        float _shfl_xor_sync_43 = __shfl_xor_sync(0xFFFFFFFF, dot_7, 1);
        dot_7 = dot_7 + _shfl_xor_sync_43;
        float _shfl_xor_sync_44 = __shfl_xor_sync(0xFFFFFFFF, dot_7, 2);
        dot_7 = dot_7 + _shfl_xor_sync_44;
        float _shfl_xor_sync_45 = __shfl_xor_sync(0xFFFFFFFF, dot_7, 4);
        dot_7 = dot_7 + _shfl_xor_sync_45;
        float vn_8 = (v_regs[0] - dot_7) * beta_2;
        float2 vn2_8 = make_float2(vn_8, vn_8);
        S2[0] = fma_f32x2_rn_ftz(k2[0], vn2_8, S2[0]);
        S2[1] = fma_f32x2_rn_ftz(k2[1], vn2_8, S2[1]);
        S2[2] = fma_f32x2_rn_ftz(k2[2], vn2_8, S2[2]);
        S2[3] = fma_f32x2_rn_ftz(k2[3], vn2_8, S2[3]);
        S2[4] = fma_f32x2_rn_ftz(k2[4], vn2_8, S2[4]);
        S2[5] = fma_f32x2_rn_ftz(k2[5], vn2_8, S2[5]);
        S2[6] = fma_f32x2_rn_ftz(k2[6], vn2_8, S2[6]);
        S2[7] = fma_f32x2_rn_ftz(k2[7], vn2_8, S2[7]);
        float2 acc0_8 = make_float2(0.0f, 0.0f);
        acc0_8 = fma_f32x2_rn_ftz(S2[8], k2[0], acc0_8);
        acc0_8 = fma_f32x2_rn_ftz(S2[9], k2[1], acc0_8);
        acc0_8 = fma_f32x2_rn_ftz(S2[10], k2[2], acc0_8);
        acc0_8 = fma_f32x2_rn_ftz(S2[11], k2[3], acc0_8);
        acc0_8 = fma_f32x2_rn_ftz(S2[12], k2[4], acc0_8);
        acc0_8 = fma_f32x2_rn_ftz(S2[13], k2[5], acc0_8);
        acc0_8 = fma_f32x2_rn_ftz(S2[14], k2[6], acc0_8);
        acc0_8 = fma_f32x2_rn_ftz(S2[15], k2[7], acc0_8);
        float dot_8 = acc0_8.x + acc0_8.y;
        float _shfl_xor_sync_46 = __shfl_xor_sync(0xFFFFFFFF, dot_8, 1);
        dot_8 = dot_8 + _shfl_xor_sync_46;
        float _shfl_xor_sync_47 = __shfl_xor_sync(0xFFFFFFFF, dot_8, 2);
        dot_8 = dot_8 + _shfl_xor_sync_47;
        float _shfl_xor_sync_48 = __shfl_xor_sync(0xFFFFFFFF, dot_8, 4);
        dot_8 = dot_8 + _shfl_xor_sync_48;
        float vn_9 = (v_regs[1] - dot_8) * beta_2;
        float2 vn2_9 = make_float2(vn_9, vn_9);
        S2[8] = fma_f32x2_rn_ftz(k2[0], vn2_9, S2[8]);
        S2[9] = fma_f32x2_rn_ftz(k2[1], vn2_9, S2[9]);
        S2[10] = fma_f32x2_rn_ftz(k2[2], vn2_9, S2[10]);
        S2[11] = fma_f32x2_rn_ftz(k2[3], vn2_9, S2[11]);
        S2[12] = fma_f32x2_rn_ftz(k2[4], vn2_9, S2[12]);
        S2[13] = fma_f32x2_rn_ftz(k2[5], vn2_9, S2[13]);
        S2[14] = fma_f32x2_rn_ftz(k2[6], vn2_9, S2[14]);
        S2[15] = fma_f32x2_rn_ftz(k2[7], vn2_9, S2[15]);
        float2 acc0_9 = make_float2(0.0f, 0.0f);
        acc0_9 = fma_f32x2_rn_ftz(S2[16], k2[0], acc0_9);
        acc0_9 = fma_f32x2_rn_ftz(S2[17], k2[1], acc0_9);
        acc0_9 = fma_f32x2_rn_ftz(S2[18], k2[2], acc0_9);
        acc0_9 = fma_f32x2_rn_ftz(S2[19], k2[3], acc0_9);
        acc0_9 = fma_f32x2_rn_ftz(S2[20], k2[4], acc0_9);
        acc0_9 = fma_f32x2_rn_ftz(S2[21], k2[5], acc0_9);
        acc0_9 = fma_f32x2_rn_ftz(S2[22], k2[6], acc0_9);
        acc0_9 = fma_f32x2_rn_ftz(S2[23], k2[7], acc0_9);
        float dot_9 = acc0_9.x + acc0_9.y;
        float _shfl_xor_sync_49 = __shfl_xor_sync(0xFFFFFFFF, dot_9, 1);
        dot_9 = dot_9 + _shfl_xor_sync_49;
        float _shfl_xor_sync_50 = __shfl_xor_sync(0xFFFFFFFF, dot_9, 2);
        dot_9 = dot_9 + _shfl_xor_sync_50;
        float _shfl_xor_sync_51 = __shfl_xor_sync(0xFFFFFFFF, dot_9, 4);
        dot_9 = dot_9 + _shfl_xor_sync_51;
        float vn_10 = (v_regs[2] - dot_9) * beta_2;
        float2 vn2_10 = make_float2(vn_10, vn_10);
        S2[16] = fma_f32x2_rn_ftz(k2[0], vn2_10, S2[16]);
        S2[17] = fma_f32x2_rn_ftz(k2[1], vn2_10, S2[17]);
        S2[18] = fma_f32x2_rn_ftz(k2[2], vn2_10, S2[18]);
        S2[19] = fma_f32x2_rn_ftz(k2[3], vn2_10, S2[19]);
        S2[20] = fma_f32x2_rn_ftz(k2[4], vn2_10, S2[20]);
        S2[21] = fma_f32x2_rn_ftz(k2[5], vn2_10, S2[21]);
        S2[22] = fma_f32x2_rn_ftz(k2[6], vn2_10, S2[22]);
        S2[23] = fma_f32x2_rn_ftz(k2[7], vn2_10, S2[23]);
        float2 acc0_10 = make_float2(0.0f, 0.0f);
        acc0_10 = fma_f32x2_rn_ftz(S2[24], k2[0], acc0_10);
        acc0_10 = fma_f32x2_rn_ftz(S2[25], k2[1], acc0_10);
        acc0_10 = fma_f32x2_rn_ftz(S2[26], k2[2], acc0_10);
        acc0_10 = fma_f32x2_rn_ftz(S2[27], k2[3], acc0_10);
        acc0_10 = fma_f32x2_rn_ftz(S2[28], k2[4], acc0_10);
        acc0_10 = fma_f32x2_rn_ftz(S2[29], k2[5], acc0_10);
        acc0_10 = fma_f32x2_rn_ftz(S2[30], k2[6], acc0_10);
        acc0_10 = fma_f32x2_rn_ftz(S2[31], k2[7], acc0_10);
        float dot_10 = acc0_10.x + acc0_10.y;
        float _shfl_xor_sync_52 = __shfl_xor_sync(0xFFFFFFFF, dot_10, 1);
        dot_10 = dot_10 + _shfl_xor_sync_52;
        float _shfl_xor_sync_53 = __shfl_xor_sync(0xFFFFFFFF, dot_10, 2);
        dot_10 = dot_10 + _shfl_xor_sync_53;
        float _shfl_xor_sync_54 = __shfl_xor_sync(0xFFFFFFFF, dot_10, 4);
        dot_10 = dot_10 + _shfl_xor_sync_54;
        float vn_11 = (v_regs[3] - dot_10) * beta_2;
        float2 vn2_11 = make_float2(vn_11, vn_11);
        S2[24] = fma_f32x2_rn_ftz(k2[0], vn2_11, S2[24]);
        S2[25] = fma_f32x2_rn_ftz(k2[1], vn2_11, S2[25]);
        S2[26] = fma_f32x2_rn_ftz(k2[2], vn2_11, S2[26]);
        S2[27] = fma_f32x2_rn_ftz(k2[3], vn2_11, S2[27]);
        S2[28] = fma_f32x2_rn_ftz(k2[4], vn2_11, S2[28]);
        S2[29] = fma_f32x2_rn_ftz(k2[5], vn2_11, S2[29]);
        S2[30] = fma_f32x2_rn_ftz(k2[6], vn2_11, S2[30]);
        S2[31] = fma_f32x2_rn_ftz(k2[7], vn2_11, S2[31]);
        unsigned int qbase = sQ_addr + (unsigned int)(t0 * 512) + lane_byte;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[0])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 3]))
            : "r"(qbase));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[4])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 3]))
            : "r"(qbase + 128));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[8])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 3]))
            : "r"(qbase + 256));
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
            : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[12])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 3]))
            : "r"(qbase + 384));
        k2[0] = make_float2(k_regs[0], k_regs[1]);
        k2[1] = make_float2(k_regs[2], k_regs[3]);
        k2[2] = make_float2(k_regs[4], k_regs[5]);
        k2[3] = make_float2(k_regs[6], k_regs[7]);
        k2[4] = make_float2(k_regs[8], k_regs[9]);
        k2[5] = make_float2(k_regs[10], k_regs[11]);
        k2[6] = make_float2(k_regs[12], k_regs[13]);
        k2[7] = make_float2(k_regs[14], k_regs[15]);
        float2 acc0_11 = make_float2(0.0f, 0.0f);
        acc0_11 = fma_f32x2_rn_ftz(S2[0], k2[0], acc0_11);
        acc0_11 = fma_f32x2_rn_ftz(S2[1], k2[1], acc0_11);
        acc0_11 = fma_f32x2_rn_ftz(S2[2], k2[2], acc0_11);
        acc0_11 = fma_f32x2_rn_ftz(S2[3], k2[3], acc0_11);
        acc0_11 = fma_f32x2_rn_ftz(S2[4], k2[4], acc0_11);
        acc0_11 = fma_f32x2_rn_ftz(S2[5], k2[5], acc0_11);
        acc0_11 = fma_f32x2_rn_ftz(S2[6], k2[6], acc0_11);
        acc0_11 = fma_f32x2_rn_ftz(S2[7], k2[7], acc0_11);
        float dot_11 = acc0_11.x + acc0_11.y;
        float _shfl_xor_sync_55 = __shfl_xor_sync(0xFFFFFFFF, dot_11, 1);
        dot_11 = dot_11 + _shfl_xor_sync_55;
        float _shfl_xor_sync_56 = __shfl_xor_sync(0xFFFFFFFF, dot_11, 2);
        dot_11 = dot_11 + _shfl_xor_sync_56;
        float _shfl_xor_sync_57 = __shfl_xor_sync(0xFFFFFFFF, dot_11, 4);
        dot_11 = dot_11 + _shfl_xor_sync_57;
        o4[0] = dot_11;
        float2 acc0_12 = make_float2(0.0f, 0.0f);
        acc0_12 = fma_f32x2_rn_ftz(S2[8], k2[0], acc0_12);
        acc0_12 = fma_f32x2_rn_ftz(S2[9], k2[1], acc0_12);
        acc0_12 = fma_f32x2_rn_ftz(S2[10], k2[2], acc0_12);
        acc0_12 = fma_f32x2_rn_ftz(S2[11], k2[3], acc0_12);
        acc0_12 = fma_f32x2_rn_ftz(S2[12], k2[4], acc0_12);
        acc0_12 = fma_f32x2_rn_ftz(S2[13], k2[5], acc0_12);
        acc0_12 = fma_f32x2_rn_ftz(S2[14], k2[6], acc0_12);
        acc0_12 = fma_f32x2_rn_ftz(S2[15], k2[7], acc0_12);
        float dot_12 = acc0_12.x + acc0_12.y;
        float _shfl_xor_sync_58 = __shfl_xor_sync(0xFFFFFFFF, dot_12, 1);
        dot_12 = dot_12 + _shfl_xor_sync_58;
        float _shfl_xor_sync_59 = __shfl_xor_sync(0xFFFFFFFF, dot_12, 2);
        dot_12 = dot_12 + _shfl_xor_sync_59;
        float _shfl_xor_sync_60 = __shfl_xor_sync(0xFFFFFFFF, dot_12, 4);
        dot_12 = dot_12 + _shfl_xor_sync_60;
        o4[1] = dot_12;
        float2 acc0_13 = make_float2(0.0f, 0.0f);
        acc0_13 = fma_f32x2_rn_ftz(S2[16], k2[0], acc0_13);
        acc0_13 = fma_f32x2_rn_ftz(S2[17], k2[1], acc0_13);
        acc0_13 = fma_f32x2_rn_ftz(S2[18], k2[2], acc0_13);
        acc0_13 = fma_f32x2_rn_ftz(S2[19], k2[3], acc0_13);
        acc0_13 = fma_f32x2_rn_ftz(S2[20], k2[4], acc0_13);
        acc0_13 = fma_f32x2_rn_ftz(S2[21], k2[5], acc0_13);
        acc0_13 = fma_f32x2_rn_ftz(S2[22], k2[6], acc0_13);
        acc0_13 = fma_f32x2_rn_ftz(S2[23], k2[7], acc0_13);
        float dot_13 = acc0_13.x + acc0_13.y;
        float _shfl_xor_sync_61 = __shfl_xor_sync(0xFFFFFFFF, dot_13, 1);
        dot_13 = dot_13 + _shfl_xor_sync_61;
        float _shfl_xor_sync_62 = __shfl_xor_sync(0xFFFFFFFF, dot_13, 2);
        dot_13 = dot_13 + _shfl_xor_sync_62;
        float _shfl_xor_sync_63 = __shfl_xor_sync(0xFFFFFFFF, dot_13, 4);
        dot_13 = dot_13 + _shfl_xor_sync_63;
        o4[2] = dot_13;
        float2 acc0_14 = make_float2(0.0f, 0.0f);
        acc0_14 = fma_f32x2_rn_ftz(S2[24], k2[0], acc0_14);
        acc0_14 = fma_f32x2_rn_ftz(S2[25], k2[1], acc0_14);
        acc0_14 = fma_f32x2_rn_ftz(S2[26], k2[2], acc0_14);
        acc0_14 = fma_f32x2_rn_ftz(S2[27], k2[3], acc0_14);
        acc0_14 = fma_f32x2_rn_ftz(S2[28], k2[4], acc0_14);
        acc0_14 = fma_f32x2_rn_ftz(S2[29], k2[5], acc0_14);
        acc0_14 = fma_f32x2_rn_ftz(S2[30], k2[6], acc0_14);
        acc0_14 = fma_f32x2_rn_ftz(S2[31], k2[7], acc0_14);
        float dot_14 = acc0_14.x + acc0_14.y;
        float _shfl_xor_sync_64 = __shfl_xor_sync(0xFFFFFFFF, dot_14, 1);
        dot_14 = dot_14 + _shfl_xor_sync_64;
        float _shfl_xor_sync_65 = __shfl_xor_sync(0xFFFFFFFF, dot_14, 2);
        dot_14 = dot_14 + _shfl_xor_sync_65;
        float _shfl_xor_sync_66 = __shfl_xor_sync(0xFFFFFFFF, dot_14, 4);
        dot_14 = dot_14 + _shfl_xor_sync_66;
        o4[3] = dot_14;
        if (u == 0) {
            alignas(8) unsigned int packed[2];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o4[_lp*2 + 0], o4[_lp*2+1 + 0]));
                packed[_lp] = *(uint32_t*)&_bf2;
            }
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o4[_lp*2 + 2], o4[_lp*2+1 + 2]));
                packed[_lp + 1] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int2*>(out + ((long long)tok * out_stride_p0 + (long long)h * out_stride_p1 + (long long)row0))[0] = reinterpret_cast<int2*>(packed)[0];
        }
        if (wr_ok != 0) {
            long long wr_base = wr_head + (long long)row0 * output_state_stride_p2 + lane_elem;
            alignas(8) float r_h[4];
            r_h[0] = S2[0].x;
            r_h[1] = S2[0].y;
            r_h[2] = S2[1].x;
            r_h[3] = S2[1].y;
            {
                float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                *reinterpret_cast<float4*>(output_state + wr_base) = _v4;
            }
            r_h[0] = S2[2].x;
            r_h[1] = S2[2].y;
            r_h[2] = S2[3].x;
            r_h[3] = S2[3].y;
            {
                float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                *reinterpret_cast<float4*>(output_state + wr_base + 32ll) = _v4;
            }
            r_h[0] = S2[4].x;
            r_h[1] = S2[4].y;
            r_h[2] = S2[5].x;
            r_h[3] = S2[5].y;
            {
                float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                *reinterpret_cast<float4*>(output_state + wr_base + 64ll) = _v4;
            }
            r_h[0] = S2[6].x;
            r_h[1] = S2[6].y;
            r_h[2] = S2[7].x;
            r_h[3] = S2[7].y;
            {
                float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                *reinterpret_cast<float4*>(output_state + wr_base + 96ll) = _v4;
            }
            r_h[0] = S2[8].x;
            r_h[1] = S2[8].y;
            r_h[2] = S2[9].x;
            r_h[3] = S2[9].y;
            {
                float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                *reinterpret_cast<float4*>(output_state + wr_base + output_state_stride_p2) = _v4;
            }
            r_h[0] = S2[10].x;
            r_h[1] = S2[10].y;
            r_h[2] = S2[11].x;
            r_h[3] = S2[11].y;
            {
                float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                *reinterpret_cast<float4*>(output_state + wr_base + output_state_stride_p2 + 32ll) = _v4;
            }
            r_h[0] = S2[12].x;
            r_h[1] = S2[12].y;
            r_h[2] = S2[13].x;
            r_h[3] = S2[13].y;
            {
                float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                *reinterpret_cast<float4*>(output_state + wr_base + output_state_stride_p2 + 64ll) = _v4;
            }
            r_h[0] = S2[14].x;
            r_h[1] = S2[14].y;
            r_h[2] = S2[15].x;
            r_h[3] = S2[15].y;
            {
                float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                *reinterpret_cast<float4*>(output_state + wr_base + output_state_stride_p2 + 96ll) = _v4;
            }
            r_h[0] = S2[16].x;
            r_h[1] = S2[16].y;
            r_h[2] = S2[17].x;
            r_h[3] = S2[17].y;
            {
                float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                *reinterpret_cast<float4*>(output_state + wr_base + 2ll * output_state_stride_p2) = _v4;
            }
            r_h[0] = S2[18].x;
            r_h[1] = S2[18].y;
            r_h[2] = S2[19].x;
            r_h[3] = S2[19].y;
            {
                float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                *reinterpret_cast<float4*>(output_state + wr_base + 2ll * output_state_stride_p2 + 32ll) = _v4;
            }
            r_h[0] = S2[20].x;
            r_h[1] = S2[20].y;
            r_h[2] = S2[21].x;
            r_h[3] = S2[21].y;
            {
                float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                *reinterpret_cast<float4*>(output_state + wr_base + 2ll * output_state_stride_p2 + 64ll) = _v4;
            }
            r_h[0] = S2[22].x;
            r_h[1] = S2[22].y;
            r_h[2] = S2[23].x;
            r_h[3] = S2[23].y;
            {
                float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                *reinterpret_cast<float4*>(output_state + wr_base + 2ll * output_state_stride_p2 + 96ll) = _v4;
            }
            r_h[0] = S2[24].x;
            r_h[1] = S2[24].y;
            r_h[2] = S2[25].x;
            r_h[3] = S2[25].y;
            {
                float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                *reinterpret_cast<float4*>(output_state + wr_base + 3ll * output_state_stride_p2) = _v4;
            }
            r_h[0] = S2[26].x;
            r_h[1] = S2[26].y;
            r_h[2] = S2[27].x;
            r_h[3] = S2[27].y;
            {
                float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                *reinterpret_cast<float4*>(output_state + wr_base + 3ll * output_state_stride_p2 + 32ll) = _v4;
            }
            r_h[0] = S2[28].x;
            r_h[1] = S2[28].y;
            r_h[2] = S2[29].x;
            r_h[3] = S2[29].y;
            {
                float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                *reinterpret_cast<float4*>(output_state + wr_base + 3ll * output_state_stride_p2 + 64ll) = _v4;
            }
            r_h[0] = S2[30].x;
            r_h[1] = S2[30].y;
            r_h[2] = S2[31].x;
            r_h[3] = S2[31].y;
            {
                float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                *reinterpret_cast<float4*>(output_state + wr_base + 3ll * output_state_stride_p2 + 96ll) = _v4;
            }
        }
    }
    if (fresh == 0) {
        if (tid_0 == 0) {
            *(reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(out)) + (0)) = 2143322048;
        }
    }
}

} // extern "C"
