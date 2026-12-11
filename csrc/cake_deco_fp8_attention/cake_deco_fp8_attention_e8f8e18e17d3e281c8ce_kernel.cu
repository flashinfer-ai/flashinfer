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

#define LAUNCH_MIN_BLOCKS 2

#include <math_constants.h>


__device__ __forceinline__ __half2 __as_f16x2(unsigned int v) {
    __half2_raw raw;
    raw.x = static_cast<unsigned short>(v);
    raw.y = static_cast<unsigned short>(v >> 16);
    return __half2(raw);
}

extern "C" {

__global__ __launch_bounds__(256, LAUNCH_MIN_BLOCKS) void
kernel_cake_deco_fp8_attention_e8f8e18e17d3e281c8ce(__nv_bfloat16* __restrict__ Q, __nv_bfloat16* __restrict__ K, float* __restrict__ mean_k, float* __restrict__ B_rot, int* __restrict__ cu_seqlens_q, int* __restrict__ cu_seqlens_kv, int seqlen_q, int seqlen_kv, int num_q_heads, int num_kv_heads, int is_varlen, int q_stride_b, int q_stride_s, int q_stride_h, int k_stride_b, int k_stride_s, int k_stride_h)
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
    float* g_smem = reinterpret_cast<float*>(smem_raw + 0);
    const int g_addr = smem + 0;
    unsigned int* x_hi_smem = reinterpret_cast<unsigned int*>(smem_raw + 65536);
    const int x_hi_addr = smem + 65536;
    unsigned int* x_lo_smem = reinterpret_cast<unsigned int*>(smem_raw + 83968);
    const int x_lo_addr = smem + 83968;
    float* b_smem = reinterpret_cast<float*>(smem_raw + 65536);
    const int b_addr = smem + 65536;
    float* y_smem = reinterpret_cast<float*>(smem_raw + 82432);
    const int y_addr = smem + 82432;
    float* s_smem = reinterpret_cast<float*>(smem_raw + 99328);
    const int s_addr = smem + 99328;
    float* red_smem = reinterpret_cast<float*>(smem_raw + 103552);
    const int red_addr = smem + 103552;

    // === Task calls (declaration order) ===
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    int bh_kv = bid;
    int batch = bh_kv / num_kv_heads;
    int h_kv = bh_kv % num_kv_heads;
    int group = num_q_heads / num_kv_heads;
    int q_start = ((is_varlen != 0) ? cu_seqlens_q[batch] : 0);
    int s_q = ((is_varlen != 0) ? cu_seqlens_q[batch + 1] - q_start : seqlen_q);
    int kv_start = ((is_varlen != 0) ? cu_seqlens_kv[batch] : 0);
    int s_kv = ((is_varlen != 0) ? cu_seqlens_kv[batch + 1] - kv_start : seqlen_kv);
    int sub = tid & 7;
    int trow = tid >> 3;
    int col_e = sub * 16;
    float sgn_hi = (((105 >> sub & 1) == 1) ? -1.0f : 1.0f);
    int tr = tid >> 4;
    int tc = tid & 15;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    alignas(8) float mk[16];
    #pragma unroll
    for (int quad = 0; quad < 4; quad++) {
        alignas(8) float mload[4];
        {
            float4 _v4 = *reinterpret_cast<const float4*>(mean_k + (bh_kv * 128 + col_e + quad * 4) + 0);
            mload[0 + 0] = _v4.x;
            mload[0 + 1] = _v4.y;
            mload[0 + 2] = _v4.z;
            mload[0 + 3] = _v4.w;
        }
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            mk[quad * 4 + e] = mload[e];
        }
    }
    int q_batch_base = ((is_varlen != 0) ? q_start * q_stride_s : batch * q_stride_b) + col_e;
    int k_batch_base = ((is_varlen != 0) ? kv_start * k_stride_s : batch * k_stride_b) + col_e;
    #pragma unroll 1
    for (int is_k = 0; is_k < 2; is_k++) {
        int s_len = ((is_k == 1) ? s_kv : s_q);
        int h_base = ((is_k == 1) ? h_kv : h_kv * group);
        int h_cnt = ((is_k == 1) ? 1 : group);
        int stride_s = ((is_k == 1) ? k_stride_s : q_stride_s);
        int stride_h = ((is_k == 1) ? k_stride_h : q_stride_h);
        int base_off = ((is_k == 1) ? k_batch_base : q_batch_base);
        long long tot_rows = (long long)s_len * (long long)h_cnt;
        int n_s = ((tot_rows < 64ll) ? (int)tot_rows : 64);
        alignas(8) float r_vals[32];
        alignas(8) float tmp[16];
        alignas(8) float row_buf[16];
        float amax = 0.0f;
        #pragma unroll
        for (int ps = 0; ps < 2; ps++) {
            int r_idx = ps * 32 + trow;
            int valid = ((r_idx < n_s) ? 1 : 0);
            long long lin = ((valid == 1) ? (long long)r_idx * tot_rows / (long long)n_s : 0ll);
            int gh = h_base + (int)(lin % (long long)h_cnt);
            int tok = (int)(lin / (long long)h_cnt);
            alignas(8) float vload[16];
            if (valid == 1) {
                if (is_k == 1) {
                    {
                        const uint4* _vptr_1 = reinterpret_cast<const uint4*>(K + (base_off + gh * stride_h + tok * stride_s) + 0);
                        uint4 _vld_1[2];
                        #pragma unroll
                        for (int _blk = 0; _blk < 2; _blk++) {
                            _vld_1[_blk] = _vptr_1[_blk];
                            uint32_t* _vpairs_1 = reinterpret_cast<uint32_t*>(&_vld_1[_blk]);
                            #pragma unroll
                            for (int _pair = 0; _pair < 4; _pair++) {
                                (&vload[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_1[_pair]) << 16);
                                (&vload[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_1[_pair]) & 0xffff0000u);
                            }
                        }
                    }
                    #pragma unroll
                    for (int e_1 = 0; e_1 < 16; e_1++) {
                        float _sub_2;
                        asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_2) : "f"(vload[e_1]), "f"(mk[e_1]));
                        row_buf[e_1] = _sub_2;
                    }
                } else {
                    {
                        const uint4* _vptr_3 = reinterpret_cast<const uint4*>(Q + (base_off + gh * stride_h + tok * stride_s) + 0);
                        uint4 _vld_3[2];
                        #pragma unroll
                        for (int _blk = 0; _blk < 2; _blk++) {
                            _vld_3[_blk] = _vptr_3[_blk];
                            uint32_t* _vpairs_3 = reinterpret_cast<uint32_t*>(&_vld_3[_blk]);
                            #pragma unroll
                            for (int _pair = 0; _pair < 4; _pair++) {
                                (&vload[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_3[_pair]) << 16);
                                (&vload[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_3[_pair]) & 0xffff0000u);
                            }
                        }
                    }
                    #pragma unroll
                    for (int e_2 = 0; e_2 < 16; e_2++) {
                        row_buf[e_2] = vload[e_2];
                    }
                }
            } else {
                #pragma unroll
                for (int e_3 = 0; e_3 < 16; e_3++) {
                    row_buf[e_3] = 0.0f;
                }
            }
            #pragma unroll
            for (int ix = 0; ix < 16; ix++) {
                float sgn_lo = (((46290 >> ix & 1) == 1) ? -0.088388346f : 0.088388346f);
                row_buf[ix] = row_buf[ix] * (sgn_hi * sgn_lo);
            }
            #pragma unroll
            for (int sb = 0; sb < 4; sb++) {
                int step = 1 << sb;
                #pragma unroll
                for (int ix_1 = 0; ix_1 < 16; ix_1++) {
                    tmp[ix_1] = (((ix_1 & step) != 0) ? row_buf[ix_1 ^ step] - row_buf[ix_1] : row_buf[ix_1] + row_buf[ix_1 ^ step]);
                }
                #pragma unroll
                for (int k1 = 0; k1 < 16; k1++) {
                    row_buf[k1] = tmp[k1];
                }
            }
            #pragma unroll
            for (int k = 0; k < 3; k++) {
                int delta = 1 << k;
                int neg = sub >> k & 1;
                #pragma unroll
                for (int k1_1 = 0; k1_1 < 16; k1_1++) {
                    float t_val = __shfl_xor_sync(0xFFFFFFFF, row_buf[k1_1], delta);
                    row_buf[k1_1] = ((neg == 1) ? t_val - row_buf[k1_1] : row_buf[k1_1] + t_val);
                }
            }
            #pragma unroll
            for (int e_4 = 0; e_4 < 16; e_4++) {
                float rv = ((valid == 1) ? row_buf[e_4] : 0.0f);
                r_vals[ps * 16 + e_4] = rv;
                amax = fmaxf(amax, fabsf(rv));
            }
        }
        #pragma unroll
        for (int st = 0; st < 5; st++) {
            float _shfl_xor_sync_4 = __shfl_xor_sync(0xFFFFFFFF, amax, 16 >> st);
            amax = fmaxf(amax, _shfl_xor_sync_4);
        }
        if (lane == 0) {
            red_smem[warp] = amax;
        }
        __syncthreads();
        amax = red_smem[lane & 7];
        #pragma unroll
        for (int st_1 = 0; st_1 < 3; st_1++) {
            float _shfl_xor_sync_5 = __shfl_xor_sync(0xFFFFFFFF, amax, 4 >> st_1);
            amax = fmaxf(amax, _shfl_xor_sync_5);
        }
        float _fdiv_6 = __fdiv_rn(64.0f, amax);
        float inv_ax = ((amax > 1e-12f) ? _fdiv_6 : 0.0f);
        float sq_sum = 0.0f;
        #pragma unroll
        for (int e_5 = 0; e_5 < 16; e_5++) {
            float x0_s = r_vals[e_5] * inv_ax;
            float x1_s = r_vals[16 + e_5] * inv_ax;
            sq_sum = __fmaf_rn(x0_s, x0_s, __fmaf_rn(x1_s, x1_s, sq_sum));
            uint32_t h_hi;
            asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h_hi) : "f"(x1_s), "f"(x0_s));
            float2 f_hi = __half22float2(__as_f16x2(h_hi));
            uint32_t h_lo;
            asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(h_lo) : "f"(x1_s - f_hi.y), "f"(x0_s - f_hi.x));
            x_hi_smem[(col_e + e_5) * 36 + trow] = h_hi;
            x_lo_smem[(col_e + e_5) * 36 + trow] = h_lo;
        }
        #pragma unroll
        for (int st_2 = 0; st_2 < 5; st_2++) {
            float _shfl_xor_sync_7 = __shfl_xor_sync(0xFFFFFFFF, sq_sum, 16 >> st_2);
            sq_sum = sq_sum + _shfl_xor_sync_7;
        }
        if (lane == 0) {
            red_smem[8 + warp] = sq_sum;
        }
        __syncthreads();
        float tr_cur = 0.0f;
        #pragma unroll
        for (int wi = 0; wi < 8; wi++) {
            tr_cur = tr_cur + red_smem[8 + wi];
        }
        float inv_tr_cur = __fdiv_rn(1.0f, fmaxf(tr_cur, 1e-12f));
        int w_m = ((1) ? warp : warp & 3);
        int w_half_base = ((1) ? 0 : (warp >> 2) * 32);
        unsigned int a_x_byte = (unsigned int)(((w_m * 16 + (lane & 15)) * 36 + (lane >> 4) * 4) * 4);
        int b_x_lane = (((lane >> 4) * 8 + (lane & 7)) * 36 + (lane >> 3 & 1) * 4) * 4;
        int row0_g = w_m * 16 + gid;
        int row1_g = row0_g + 8;
        #pragma unroll 1
        for (int hh = 0; hh < 2; hh++) {
            int col_base_g = w_half_base + hh * 64;
            alignas(8) float g_acc[32];
            #pragma unroll
            for (int z = 0; z < 32; z++) {
                g_acc[z] = 0.0f;
            }
            #pragma unroll
            for (int k16 = 0; k16 < 4; k16++) {
                unsigned int k_byte = (unsigned int)(k16 * 32);
                alignas(8) unsigned int a_hi[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_hi[0]), "=r"(a_hi[1]), "=r"(a_hi[2]), "=r"(a_hi[3])
                    : "r"(x_hi_addr + a_x_byte + k_byte)
                    : "memory");
                alignas(8) unsigned int b_hi[16];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b_hi[0]), "=r"(b_hi[1]), "=r"(b_hi[2]), "=r"(b_hi[3])
                    : "r"(x_hi_addr + (unsigned int)(col_base_g * 36 * 4 + b_x_lane) + k_byte)
                    : "memory");
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b_hi[4]), "=r"(b_hi[5]), "=r"(b_hi[6]), "=r"(b_hi[7])
                    : "r"(x_hi_addr + (unsigned int)((col_base_g + 16) * 36 * 4 + b_x_lane) + k_byte)
                    : "memory");
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b_hi[8]), "=r"(b_hi[9]), "=r"(b_hi[10]), "=r"(b_hi[11])
                    : "r"(x_hi_addr + (unsigned int)((col_base_g + 32) * 36 * 4 + b_x_lane) + k_byte)
                    : "memory");
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b_hi[12]), "=r"(b_hi[13]), "=r"(b_hi[14]), "=r"(b_hi[15])
                    : "r"(x_hi_addr + (unsigned int)((col_base_g + 48) * 36 * 4 + b_x_lane) + k_byte)
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g_acc[0]), "+f"(g_acc[1]), "+f"(g_acc[2]), "+f"(g_acc[3])
                    : "r"(a_hi[0]), "r"(a_hi[1]), "r"(a_hi[2]), "r"(a_hi[3]), "r"(b_hi[0]), "r"(b_hi[1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g_acc[4]), "+f"(g_acc[(4) + 1]), "+f"(g_acc[(4) + 2]), "+f"(g_acc[(4) + 3])
                    : "r"(a_hi[0]), "r"(a_hi[1]), "r"(a_hi[2]), "r"(a_hi[3]), "r"(b_hi[2]), "r"(b_hi[(2) + 1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g_acc[8]), "+f"(g_acc[(8) + 1]), "+f"(g_acc[(8) + 2]), "+f"(g_acc[(8) + 3])
                    : "r"(a_hi[0]), "r"(a_hi[1]), "r"(a_hi[2]), "r"(a_hi[3]), "r"(b_hi[4]), "r"(b_hi[(4) + 1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g_acc[12]), "+f"(g_acc[(12) + 1]), "+f"(g_acc[(12) + 2]), "+f"(g_acc[(12) + 3])
                    : "r"(a_hi[0]), "r"(a_hi[1]), "r"(a_hi[2]), "r"(a_hi[3]), "r"(b_hi[6]), "r"(b_hi[(6) + 1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g_acc[16]), "+f"(g_acc[(16) + 1]), "+f"(g_acc[(16) + 2]), "+f"(g_acc[(16) + 3])
                    : "r"(a_hi[0]), "r"(a_hi[1]), "r"(a_hi[2]), "r"(a_hi[3]), "r"(b_hi[8]), "r"(b_hi[(8) + 1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g_acc[20]), "+f"(g_acc[(20) + 1]), "+f"(g_acc[(20) + 2]), "+f"(g_acc[(20) + 3])
                    : "r"(a_hi[0]), "r"(a_hi[1]), "r"(a_hi[2]), "r"(a_hi[3]), "r"(b_hi[10]), "r"(b_hi[(10) + 1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g_acc[24]), "+f"(g_acc[(24) + 1]), "+f"(g_acc[(24) + 2]), "+f"(g_acc[(24) + 3])
                    : "r"(a_hi[0]), "r"(a_hi[1]), "r"(a_hi[2]), "r"(a_hi[3]), "r"(b_hi[12]), "r"(b_hi[(12) + 1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g_acc[28]), "+f"(g_acc[(28) + 1]), "+f"(g_acc[(28) + 2]), "+f"(g_acc[(28) + 3])
                    : "r"(a_hi[0]), "r"(a_hi[1]), "r"(a_hi[2]), "r"(a_hi[3]), "r"(b_hi[14]), "r"(b_hi[(14) + 1]));
                alignas(8) unsigned int a_lo[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a_lo[0]), "=r"(a_lo[1]), "=r"(a_lo[2]), "=r"(a_lo[3])
                    : "r"(x_lo_addr + a_x_byte + k_byte)
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g_acc[0]), "+f"(g_acc[1]), "+f"(g_acc[2]), "+f"(g_acc[3])
                    : "r"(a_lo[0]), "r"(a_lo[1]), "r"(a_lo[2]), "r"(a_lo[3]), "r"(b_hi[0]), "r"(b_hi[1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g_acc[4]), "+f"(g_acc[(4) + 1]), "+f"(g_acc[(4) + 2]), "+f"(g_acc[(4) + 3])
                    : "r"(a_lo[0]), "r"(a_lo[1]), "r"(a_lo[2]), "r"(a_lo[3]), "r"(b_hi[2]), "r"(b_hi[(2) + 1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g_acc[8]), "+f"(g_acc[(8) + 1]), "+f"(g_acc[(8) + 2]), "+f"(g_acc[(8) + 3])
                    : "r"(a_lo[0]), "r"(a_lo[1]), "r"(a_lo[2]), "r"(a_lo[3]), "r"(b_hi[4]), "r"(b_hi[(4) + 1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g_acc[12]), "+f"(g_acc[(12) + 1]), "+f"(g_acc[(12) + 2]), "+f"(g_acc[(12) + 3])
                    : "r"(a_lo[0]), "r"(a_lo[1]), "r"(a_lo[2]), "r"(a_lo[3]), "r"(b_hi[6]), "r"(b_hi[(6) + 1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g_acc[16]), "+f"(g_acc[(16) + 1]), "+f"(g_acc[(16) + 2]), "+f"(g_acc[(16) + 3])
                    : "r"(a_lo[0]), "r"(a_lo[1]), "r"(a_lo[2]), "r"(a_lo[3]), "r"(b_hi[8]), "r"(b_hi[(8) + 1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g_acc[20]), "+f"(g_acc[(20) + 1]), "+f"(g_acc[(20) + 2]), "+f"(g_acc[(20) + 3])
                    : "r"(a_lo[0]), "r"(a_lo[1]), "r"(a_lo[2]), "r"(a_lo[3]), "r"(b_hi[10]), "r"(b_hi[(10) + 1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g_acc[24]), "+f"(g_acc[(24) + 1]), "+f"(g_acc[(24) + 2]), "+f"(g_acc[(24) + 3])
                    : "r"(a_lo[0]), "r"(a_lo[1]), "r"(a_lo[2]), "r"(a_lo[3]), "r"(b_hi[12]), "r"(b_hi[(12) + 1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g_acc[28]), "+f"(g_acc[(28) + 1]), "+f"(g_acc[(28) + 2]), "+f"(g_acc[(28) + 3])
                    : "r"(a_lo[0]), "r"(a_lo[1]), "r"(a_lo[2]), "r"(a_lo[3]), "r"(b_hi[14]), "r"(b_hi[(14) + 1]));
                alignas(8) unsigned int b_lo[16];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b_lo[0]), "=r"(b_lo[1]), "=r"(b_lo[2]), "=r"(b_lo[3])
                    : "r"(x_lo_addr + (unsigned int)(col_base_g * 36 * 4 + b_x_lane) + k_byte)
                    : "memory");
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b_lo[4]), "=r"(b_lo[5]), "=r"(b_lo[6]), "=r"(b_lo[7])
                    : "r"(x_lo_addr + (unsigned int)((col_base_g + 16) * 36 * 4 + b_x_lane) + k_byte)
                    : "memory");
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b_lo[8]), "=r"(b_lo[9]), "=r"(b_lo[10]), "=r"(b_lo[11])
                    : "r"(x_lo_addr + (unsigned int)((col_base_g + 32) * 36 * 4 + b_x_lane) + k_byte)
                    : "memory");
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b_lo[12]), "=r"(b_lo[13]), "=r"(b_lo[14]), "=r"(b_lo[15])
                    : "r"(x_lo_addr + (unsigned int)((col_base_g + 48) * 36 * 4 + b_x_lane) + k_byte)
                    : "memory");
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g_acc[0]), "+f"(g_acc[1]), "+f"(g_acc[2]), "+f"(g_acc[3])
                    : "r"(a_hi[0]), "r"(a_hi[1]), "r"(a_hi[2]), "r"(a_hi[3]), "r"(b_lo[0]), "r"(b_lo[1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g_acc[4]), "+f"(g_acc[(4) + 1]), "+f"(g_acc[(4) + 2]), "+f"(g_acc[(4) + 3])
                    : "r"(a_hi[0]), "r"(a_hi[1]), "r"(a_hi[2]), "r"(a_hi[3]), "r"(b_lo[2]), "r"(b_lo[(2) + 1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g_acc[8]), "+f"(g_acc[(8) + 1]), "+f"(g_acc[(8) + 2]), "+f"(g_acc[(8) + 3])
                    : "r"(a_hi[0]), "r"(a_hi[1]), "r"(a_hi[2]), "r"(a_hi[3]), "r"(b_lo[4]), "r"(b_lo[(4) + 1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g_acc[12]), "+f"(g_acc[(12) + 1]), "+f"(g_acc[(12) + 2]), "+f"(g_acc[(12) + 3])
                    : "r"(a_hi[0]), "r"(a_hi[1]), "r"(a_hi[2]), "r"(a_hi[3]), "r"(b_lo[6]), "r"(b_lo[(6) + 1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g_acc[16]), "+f"(g_acc[(16) + 1]), "+f"(g_acc[(16) + 2]), "+f"(g_acc[(16) + 3])
                    : "r"(a_hi[0]), "r"(a_hi[1]), "r"(a_hi[2]), "r"(a_hi[3]), "r"(b_lo[8]), "r"(b_lo[(8) + 1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g_acc[20]), "+f"(g_acc[(20) + 1]), "+f"(g_acc[(20) + 2]), "+f"(g_acc[(20) + 3])
                    : "r"(a_hi[0]), "r"(a_hi[1]), "r"(a_hi[2]), "r"(a_hi[3]), "r"(b_lo[10]), "r"(b_lo[(10) + 1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g_acc[24]), "+f"(g_acc[(24) + 1]), "+f"(g_acc[(24) + 2]), "+f"(g_acc[(24) + 3])
                    : "r"(a_hi[0]), "r"(a_hi[1]), "r"(a_hi[2]), "r"(a_hi[3]), "r"(b_lo[12]), "r"(b_lo[(12) + 1]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g_acc[28]), "+f"(g_acc[(28) + 1]), "+f"(g_acc[(28) + 2]), "+f"(g_acc[(28) + 3])
                    : "r"(a_hi[0]), "r"(a_hi[1]), "r"(a_hi[2]), "r"(a_hi[3]), "r"(b_lo[14]), "r"(b_lo[(14) + 1]));
            }
            if (is_k == 0) {
                #pragma unroll
                for (int nt = 0; nt < 8; nt++) {
                    int c0 = col_base_g + nt * 8 + tid4 * 2;
                    g_smem[row0_g * 128 + c0] = g_acc[4 * nt] * inv_tr_cur;
                    g_smem[row0_g * 128 + c0 + 1] = g_acc[4 * nt + 1] * inv_tr_cur;
                    g_smem[row1_g * 128 + c0] = g_acc[4 * nt + 2] * inv_tr_cur;
                    g_smem[row1_g * 128 + c0 + 1] = g_acc[4 * nt + 3] * inv_tr_cur;
                }
            } else {
                #pragma unroll
                for (int nt_1 = 0; nt_1 < 8; nt_1++) {
                    int c0_1 = col_base_g + nt_1 * 8 + tid4 * 2;
                    int i00 = row0_g * 128 + c0_1;
                    int i10 = row1_g * 128 + c0_1;
                    g_smem[i00] = __fmaf_rn(g_acc[4 * nt_1], inv_tr_cur, g_smem[i00]);
                    g_smem[i00 + 1] = __fmaf_rn(g_acc[4 * nt_1 + 1], inv_tr_cur, g_smem[i00 + 1]);
                    g_smem[i10] = __fmaf_rn(g_acc[4 * nt_1 + 2], inv_tr_cur, g_smem[i10]);
                    g_smem[i10 + 1] = __fmaf_rn(g_acc[4 * nt_1 + 3], inv_tr_cur, g_smem[i10 + 1]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll 1
    for (int bp = 0; bp < 16; bp++) {
        int lin_b = tid + bp * 256;
        int row_h = lin_b / 32;
        int col_j = lin_b % 32;
        int mask = row_h & (col_j * 5 + 3 & 127);
        int par = mask ^ mask >> 4;
        par = par ^ par >> 2;
        par = par ^ par >> 1;
        b_smem[row_h * 33 + col_j] = (((par & 1) == 1) ? -0.088388346f : 0.088388346f);
    }
    __syncthreads();
    #pragma unroll 1
    for (int it = 0; it < 3; it++) {
        if (it < 2) {
            alignas(8) float y_acc[16];
            #pragma unroll
            for (int z_1 = 0; z_1 < 16; z_1++) {
                y_acc[z_1] = 0.0f;
            }
            #pragma unroll 4
            for (int kk = 0; kk < 128; kk++) {
                alignas(8) float av[8];
                alignas(8) float bv[2];
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    av[i] = g_smem[(tr + 16 * i) * 128 + kk];
                }
                #pragma unroll
                for (int j = 0; j < 2; j++) {
                    bv[j] = b_smem[kk * 33 + tc + 16 * j];
                }
                #pragma unroll
                for (int i_1 = 0; i_1 < 8; i_1++) {
                    float ai = av[i_1];
                    #pragma unroll
                    for (int j_1 = 0; j_1 < 2; j_1++) {
                        y_acc[i_1 * 2 + j_1] = __fmaf_rn(ai, bv[j_1], y_acc[i_1 * 2 + j_1]);
                    }
                }
            }
            #pragma unroll
            for (int i_2 = 0; i_2 < 8; i_2++) {
                int yr = (tr + 16 * i_2) * 33;
                #pragma unroll
                for (int j_2 = 0; j_2 < 2; j_2++) {
                    y_smem[yr + tc + 16 * j_2] = y_acc[i_2 * 2 + j_2];
                }
            }
        } else {
            #pragma unroll 1
            for (int bp_1 = 0; bp_1 < 16; bp_1++) {
                int lin_b_1 = tid + bp_1 * 256;
                int row_h_1 = lin_b_1 / 32;
                int col_j_1 = lin_b_1 % 32;
                y_smem[row_h_1 * 33 + col_j_1] = b_smem[row_h_1 * 33 + col_j_1];
            }
        }
        __syncthreads();
        #pragma unroll 1
        for (int sp = 0; sp < 4; sp++) {
            int idx_s = tid + sp * 256;
            int si = idx_s / 32;
            int sj = idx_s % 32;
            if (si >= sj) {
                float acc_s = 0.0f;
                #pragma unroll 4
                for (int dd = 0; dd < 128; dd++) {
                    acc_s = __fmaf_rn(y_smem[dd * 33 + si], y_smem[dd * 33 + sj], acc_s);
                }
                s_smem[si * 33 + sj] = acc_s;
            }
        }
        __syncthreads();
        if (warp == 0) {
            alignas(8) float s_row[32];
            #pragma unroll
            for (int j_3 = 0; j_3 < 32; j_3++) {
                s_row[j_3] = ((lane < 32 && j_3 <= lane) ? s_smem[lane * 33 + j_3] : 0.0f);
            }
            float s_diag_self = ((lane < 32) ? s_smem[lane * 33 + lane] : 0.0f);
            float s_diag0 = __shfl_sync(0xFFFFFFFF, s_diag_self, 0);
            #pragma unroll
            for (int k_1 = 0; k_1 < 32; k_1++) {
                float piv = __shfl_sync(0xFFFFFFFF, s_row[k_1], k_1);
                int valid_k = ((piv > 1e-14f && piv > s_diag0 * 1e-10f) ? 1 : 0);
                float _rsqrt_8 = rsqrtf(piv);
                float inv_d = ((valid_k == 1) ? _rsqrt_8 : 0.0f);
                float l_ik = ((lane >= k_1 && lane < 32 && valid_k == 1) ? s_row[k_1] * inv_d : 0.0f);
                if (lane < 32) {
                    s_smem[lane * 33 + k_1] = l_ik;
                }
                if (lane == k_1) {
                    red_smem[k_1] = inv_d;
                }
                #pragma unroll
                for (int j_4 = 0; j_4 < 32; j_4++) {
                    if (j_4 > k_1) {
                        float l_jk = __shfl_sync(0xFFFFFFFF, l_ik, j_4);
                        if (lane >= j_4 && lane < 32) {
                            s_row[j_4] = __fmaf_rn(-l_ik, l_jk, s_row[j_4]);
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (tid < 128) {
            int y_row_off = tid * 33;
            #pragma unroll 1
            for (int j_5 = 0; j_5 < 32; j_5++) {
                float val = y_smem[y_row_off + j_5];
                int l_off = j_5 * 33;
                #pragma unroll 4
                for (int kk_1 = 0; kk_1 < j_5; kk_1++) {
                    val = __fmaf_rn(-s_smem[l_off + kk_1], b_smem[y_row_off + kk_1], val);
                }
                b_smem[y_row_off + j_5] = val * red_smem[j_5];
            }
        }
        __syncthreads();
    }
    int out_head = bh_kv * 128 * 32;
    #pragma unroll 1
    for (int bp_2 = 0; bp_2 < 16; bp_2++) {
        int lin_b_2 = tid + bp_2 * 256;
        int row_h_2 = lin_b_2 / 32;
        int col_j_2 = lin_b_2 % 32;
        *(reinterpret_cast<float*>(B_rot + (out_head + lin_b_2)) + (0)) = b_smem[row_h_2 * 33 + col_j_2];
    }
}

} // extern "C"
