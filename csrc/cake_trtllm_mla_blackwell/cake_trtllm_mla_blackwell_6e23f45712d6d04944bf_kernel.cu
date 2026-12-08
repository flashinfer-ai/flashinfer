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

__device__ __forceinline__ int make_warp_uniform(int x) {
    int result;
    asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1F, 0xFFFFFFFF;"
                 : "=r"(result) : "r"(x));
    return result;
}

#include <math_constants.h>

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


__device__ __forceinline__ float max_noftz(float a, float b) {
    float c;
    asm("max.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
    return c;
}



// ex2_emulation_f32x2 defined in softmax_frag_exp2_cast helper (or standalone)

__device__ __forceinline__ float2 mul_f32x2_rn_noftz(float2 a, float2 b) {
    float2 r;
    asm("mul.rn.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b));
    return r;
}

extern "C" {

__global__ __launch_bounds__(256) void
kernel_cake_trtllm_mla_blackwell_6e23f45712d6d04944bf(__nv_bfloat16* __restrict__ partial_O, float* __restrict__ partial_stats, __nv_bfloat16* __restrict__ O, float* __restrict__ LSE, int num_split, int num_reduce_ctas, int num_queries, float bmm2_scale)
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
    float* r_wmax = reinterpret_cast<float*>(smem_raw + 0);
    const int _r_wmax_addr = smem + 0;
    float* r_wsum = reinterpret_cast<float*>(smem_raw + 32);
    const int _r_wsum_addr = smem + 32;
    float* r_acc = reinterpret_cast<float*>(smem_raw + 64);
    const int _r_acc_addr = smem + 64;

    // === Task calls (declaration order) ===
    asm volatile("griddepcontrol.wait;" ::: "memory");
    int ws_row = blockIdx.y;
    int ws_head = blockIdx.x / 2;
    int ws_half = blockIdx.x % 2;
    int ws_split_base = ws_row * num_split;
    int ws_dim = ws_half * 256 + lane * 8;
    alignas(8) float ws_acc[8];
    #pragma unroll
    for (int e_init = 0; e_init < 8; e_init++) {
        ws_acc[e_init] = 0.0f;
    }
    float m_run = -CUDART_INF_F;
    float s_run = 0.0f;
    #pragma unroll 2
    for (int sp = warp; sp < num_split; sp += 8) {
        alignas(8) float st_pair[2];
        {
            float2 _v2_0 = *reinterpret_cast<const float2*>(partial_stats + ((ws_split_base + sp) * 128 + ws_head) * 2 + 0);
            st_pair[0] = _v2_0.x;
            st_pair[0 + 1] = _v2_0.y;
        }
        alignas(8) float vec_o[8];
        {
            const uint4* _vptr_1 = reinterpret_cast<const uint4*>(partial_O + ((ws_split_base + sp) * 128 + ws_head) * 512 + ws_dim + 0);
            uint4 _vld_1[1];
            #pragma unroll
            for (int _blk = 0; _blk < 1; _blk++) {
                _vld_1[_blk] = _vptr_1[_blk];
                uint32_t* _vpairs_1 = reinterpret_cast<uint32_t*>(&_vld_1[_blk]);
                #pragma unroll
                for (int _pair = 0; _pair < 4; _pair++) {
                    (&vec_o[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_1[_pair]) << 16);
                    (&vec_o[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_1[_pair]) & 0xffff0000u);
                }
            }
        }
        float nxt_m;
        asm("max.f32 %0, %1, %2;" : "=f"(nxt_m) : "f"(m_run), "f"(st_pair[0]));
        float _exp2_2 = approx_exp2(m_run - nxt_m);
        float p_sc = ((m_run != -CUDART_INF_F) ? _exp2_2 : 0.0f);
        float _exp2_3 = approx_exp2(st_pair[0] - nxt_m);
        float l_sc = ((st_pair[0] != -CUDART_INF_F) ? _exp2_3 : 0.0f);
        #pragma unroll
        for (int e_fma = 0; e_fma < 8; e_fma++) {
            ws_acc[e_fma] = __fmaf_rn(ws_acc[e_fma], p_sc, vec_o[e_fma] * l_sc);
        }
        s_run = __fmaf_rn(s_run, p_sc, st_pair[1] * l_sc);
        m_run = nxt_m;
    }
    if (lane == 0) {
        r_wmax[warp] = m_run;
        r_wsum[warp] = s_run;
    }
    if (warp > 0) {
        if (warp < num_split) {
            #pragma unroll
            for (int e_st = 0; e_st < 8; e_st++) {
                r_acc[((warp - 1) * 8 + e_st) * 32 + lane] = ws_acc[e_st];
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
        float g_max = m_run;
        #pragma unroll
        for (int wi_m = 1; wi_m < 8; wi_m++) {
            if (wi_m < num_split) {
                g_max = max_noftz(g_max, r_wmax[wi_m]);
            }
        }
        float _exp2_4 = approx_exp2(m_run - g_max);
        float w0 = ((m_run != -CUDART_INF_F) ? _exp2_4 : 0.0f);
        float g_sum = s_run * w0;
        #pragma unroll
        for (int e_sc = 0; e_sc < 8; e_sc++) {
            ws_acc[e_sc] = ws_acc[e_sc] * w0;
        }
        #pragma unroll
        for (int wi_a = 1; wi_a < 8; wi_a++) {
            if (wi_a < num_split) {
                float mi = r_wmax[wi_a];
                float si = r_wsum[wi_a];
                float _exp2_5 = approx_exp2(mi - g_max);
                float wi_sc = ((mi != -CUDART_INF_F) ? _exp2_5 : 0.0f);
                g_sum = __fmaf_rn(si, wi_sc, g_sum);
                #pragma unroll
                for (int e_ld = 0; e_ld < 8; e_ld++) {
                    ws_acc[e_ld] = __fmaf_rn(r_acc[((wi_a - 1) * 8 + e_ld) * 32 + lane], wi_sc, ws_acc[e_ld]);
                }
            }
        }
        float _rcp_6 = approx_rcp(g_sum);
        float inv_sum = ((g_sum > 0.0f) ? _rcp_6 : 0.0f);
        alignas(8) float scaled[8];
        const float2 _scale2_7 = {inv_sum * bmm2_scale, inv_sum * bmm2_scale};
        #pragma unroll
        for (int _ls = 0; _ls < 4; _ls++)
            reinterpret_cast<float2*>(scaled)[_ls] = mul_f32x2_rn_noftz(reinterpret_cast<float2*>(ws_acc)[_ls], _scale2_7);
        alignas(8) unsigned int packed[4];
        #pragma unroll
        for (int _lp = 0; _lp < 1; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(scaled[_lp*2 + 0], scaled[_lp*2+1 + 0]));
            packed[_lp] = *(uint32_t*)&_bf2;
        }
        #pragma unroll
        for (int _lp = 0; _lp < 1; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(scaled[_lp*2 + 2], scaled[_lp*2+1 + 2]));
            packed[_lp + 1] = *(uint32_t*)&_bf2;
        }
        #pragma unroll
        for (int _lp = 0; _lp < 1; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(scaled[_lp*2 + 4], scaled[_lp*2+1 + 4]));
            packed[_lp + 2] = *(uint32_t*)&_bf2;
        }
        #pragma unroll
        for (int _lp = 0; _lp < 1; _lp++) {
            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(scaled[_lp*2 + 6], scaled[_lp*2+1 + 6]));
            packed[_lp + 3] = *(uint32_t*)&_bf2;
        }
        reinterpret_cast<int4*>(O + ((ws_row * 128 + ws_head) * 512 + ws_dim))[0] = reinterpret_cast<int4*>(packed)[0];
        if (ws_half == 0) {
            if (lane == 0) {
                float _log2_8;
                asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(_log2_8) : "f"(g_sum));
                LSE[ws_row * 128 + ws_head] = ((g_sum > 0.0f) ? g_max + _log2_8 : -CUDART_INF_F);
            }
        }
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

} // extern "C"

