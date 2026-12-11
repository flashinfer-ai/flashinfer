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



__device__ __forceinline__ void cp_async_bulk_gmem2smem(
    unsigned smem_addr, const void* gmem_ptr, unsigned bytes, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
        " [%0], [%1], %2, [%3];"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(bytes), "r"(mbar_addr)
        : "memory");
}

extern "C" {

__global__ __launch_bounds__(128, LAUNCH_MIN_BLOCKS) void
kernel_cake_kda_prefill_4a4d66c1a51c3aee797c(float* __restrict__ split_state, __nv_bfloat16* __restrict__ map_state_bf16, float* __restrict__ carry, __nv_bfloat16* __restrict__ carry_hi, __nv_bfloat16* __restrict__ carry_lo, float* __restrict__ final_state, int write_final_state, int num_heads, int* __restrict__ part_cu_seqlens, int* __restrict__ final_indices, long long final_slot_stride, __nv_bfloat16* __restrict__ final_state_bf16, float* __restrict__ rows, long long* __restrict__ row_starts, int write_rows)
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

    const int mbar_base = smem;
    #define map_full_addr (mbar_base + 0)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    __nv_bfloat16* smem_m = reinterpret_cast<__nv_bfloat16*>(smem_raw + 1024);
    const int smem_m_addr = smem + 1024;
    float* smem_carry = reinterpret_cast<float*>(smem_raw + 66560);
    const int smem_carry_addr = smem + 66560;
    float* smem_part = reinterpret_cast<float*>(smem_raw + 68608);
    const int smem_part_addr = smem + 68608;

    // Kernel setup ops
    asm volatile("griddepcontrol.wait;" ::: "memory");

    // Mbarrier init (2 barriers at smem_raw[0..16))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // --- pipeline 'map_ring' ---
            // map_full: 2 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            mbarrier_init(smem + 8, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncthreads();

    // === Task calls (declaration order) ===
    int sequence = bid / 32 / num_heads;
    int task = bid / 32 % num_heads;
    int part_begin = part_cu_seqlens[sequence];
    int part_stop = part_cu_seqlens[sequence + 1];
    int scan_stop = ((write_final_state == 0) ? part_stop - 1 : part_stop);
    int row_band = bid % 32;
    int row = row_band * 4 + warp;
    int col = lane * 4;
    row = row_band * 4;
    col = tid;
    alignas(8) float hi_reg[4];
    alignas(8) float lo_reg[4];
    if (part_begin > 0) {
        alignas(8) float zero[4];
        zero[0] = 0.0f;
        zero[1] = 0.0f;
        zero[2] = 0.0f;
        zero[3] = 0.0f;
        for (int value_row = 0; value_row < 4; value_row++) {
            carry[((part_begin - 1) * num_heads + task) * 16384 + (row + value_row) * 128 + col] = zero[value_row];
        }
    }
    unsigned int _phase_map_full = 0;
    if (part_stop - part_begin > 1) {
        unsigned int map_slot = 0;
        if (scan_stop - part_begin > 1) {
            if (warp == 0) {
                if (elect_sync()) {
                    mbarrier_arrive_expect_tx(map_full_addr + (map_slot) * 8, 32768);
                    cp_async_bulk_gmem2smem(smem_m_addr + map_slot * 32768, reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(map_state_bf16) + (unsigned long long)((part_begin * num_heads + task) * 16384) * (unsigned long long)2), 32768, map_full_addr + (map_slot) * 8);
                }
            }
        }
        alignas(8) float carry_reg[4];
        alignas(8) float next_state[4];
        for (int value_row_1 = 0; value_row_1 < 4; value_row_1++) {
            carry_reg[value_row_1] = split_state[(part_begin * num_heads + task) * 16384 + (row + value_row_1) * 128 + col];
        }
        for (int value_row_2 = 0; value_row_2 < 4; value_row_2++) {
            next_state[value_row_2] = split_state[((part_begin + 1) * num_heads + task) * 16384 + (row + value_row_2) * 128 + col];
        }
        __syncthreads();
        float2 accum01 = make_float2(0.0f, 0.0f);
        float2 accum23 = make_float2(0.0f, 0.0f);
        #pragma unroll 1
        for (int part = part_begin + 1; part < scan_stop; part++) {
            for (int value_row_3 = 0; value_row_3 < 4; value_row_3++) {
                carry[((part - 1) * num_heads + task) * 16384 + (row + value_row_3) * 128 + col] = carry_reg[value_row_3];
            }
            if (write_rows != 0) {
                long long row_start = row_starts[part];
                long long row_offset = (row_start * (long long)num_heads + (long long)task) * 16384ll + (long long)(row * 128 + col);
                for (int value_row_4 = 0; value_row_4 < 4; value_row_4++) {
                    rows[row_offset + (long long)(value_row_4 * 128)] = carry_reg[value_row_4];
                }
            }
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_carry_addr + (unsigned int)(col * 4 * 4)), "r"(__float_as_uint(carry_reg[0])), "r"(__float_as_uint(carry_reg[1])), "r"(__float_as_uint(carry_reg[2])), "r"(__float_as_uint(carry_reg[3])));
            alignas(8) float accum[4];
            for (int out_col = 0; out_col < 4; out_col++) {
                accum[out_col] = next_state[out_col];
            }
            if (scan_stop > part + 1) {
                for (int value_row_5 = 0; value_row_5 < 4; value_row_5++) {
                    next_state[value_row_5] = split_state[((part + 1) * num_heads + task) * 16384 + (row + value_row_5) * 128 + col];
                }
            }
            if (scan_stop > part + 1) {
                if (warp == 0) {
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(map_full_addr + (((map_slot + 1 < 2) ? map_slot + 1 : (unsigned int)0)) * 8, 32768);
                        cp_async_bulk_gmem2smem(smem_m_addr + ((map_slot + 1 < 2) ? map_slot + 1 : (unsigned int)0) * 32768, reinterpret_cast<const void*>(reinterpret_cast<const uint8_t*>(map_state_bf16) + (unsigned long long)((part * num_heads + task) * 16384) * (unsigned long long)2), 32768, map_full_addr + (((map_slot + 1 < 2) ? map_slot + 1 : (unsigned int)0)) * 8);
                    }
                }
            }
            __syncthreads();
            mbarrier_wait(map_full_addr + (map_slot) * 8, _phase_map_full);
            unsigned int panel_base = smem_m_addr + map_slot * 32768;
            float2 partial[8];
            partial[0] = make_float2(0.0f, 0.0f);
            partial[1] = make_float2(0.0f, 0.0f);
            partial[2] = make_float2(0.0f, 0.0f);
            partial[3] = make_float2(0.0f, 0.0f);
            partial[4] = make_float2(0.0f, 0.0f);
            partial[5] = make_float2(0.0f, 0.0f);
            partial[6] = make_float2(0.0f, 0.0f);
            partial[7] = make_float2(0.0f, 0.0f);
            unsigned int map_lane = panel_base + (unsigned int)((warp * 32 * 128 + lane * 4) * 2);
            unsigned int tile_warp = smem_carry_addr + (unsigned int)(warp * 32 * 4 * 4);
            #pragma unroll
            for (int inner = 0; inner < 32; inner++) {
                alignas(8) unsigned int packed_m[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&packed_m[0])), "=r"(*reinterpret_cast<uint32_t*>(&packed_m[(0) + 1]))
                    : "r"(map_lane + (unsigned int)(inner * 128 * 2)));
                alignas(8) float map_cols[4];
                uint32_t _prmt_0;
                asm("prmt.b32 %0, %1, %2, 0x1044;" : "=r"(_prmt_0) : "r"(packed_m[0]), "r"(0));
                map_cols[0] = __uint_as_float(_prmt_0);
                map_cols[1] = __uint_as_float(packed_m[0] & 4294901760u);
                uint32_t _prmt_1;
                asm("prmt.b32 %0, %1, %2, 0x1044;" : "=r"(_prmt_1) : "r"(packed_m[1]), "r"(0));
                map_cols[2] = __uint_as_float(_prmt_1);
                map_cols[3] = __uint_as_float(packed_m[1] & 4294901760u);
                alignas(8) float carry_values[4];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&carry_values[0])), "=r"(*reinterpret_cast<uint32_t*>(&carry_values[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&carry_values[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&carry_values[(0) + 3]))
                    : "r"(tile_warp + (unsigned int)(inner * 4 * 4)));
                partial[0] = fma_f32x2_rn_ftz(make_float2(carry_values[0], carry_values[0]), make_float2(map_cols[0], map_cols[1]), partial[0]);
                partial[1] = fma_f32x2_rn_ftz(make_float2(carry_values[0], carry_values[0]), make_float2(map_cols[2], map_cols[3]), partial[1]);
                partial[2] = fma_f32x2_rn_ftz(make_float2(carry_values[1], carry_values[1]), make_float2(map_cols[0], map_cols[1]), partial[2]);
                partial[3] = fma_f32x2_rn_ftz(make_float2(carry_values[1], carry_values[1]), make_float2(map_cols[2], map_cols[3]), partial[3]);
                partial[4] = fma_f32x2_rn_ftz(make_float2(carry_values[2], carry_values[2]), make_float2(map_cols[0], map_cols[1]), partial[4]);
                partial[5] = fma_f32x2_rn_ftz(make_float2(carry_values[2], carry_values[2]), make_float2(map_cols[2], map_cols[3]), partial[5]);
                partial[6] = fma_f32x2_rn_ftz(make_float2(carry_values[3], carry_values[3]), make_float2(map_cols[0], map_cols[1]), partial[6]);
                partial[7] = fma_f32x2_rn_ftz(make_float2(carry_values[3], carry_values[3]), make_float2(map_cols[2], map_cols[3]), partial[7]);
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_part_addr + (unsigned int)((warp * 4 * 128 + lane * 4) * 4)), "r"(__float_as_uint(partial[0].x)), "r"(__float_as_uint(partial[0].y)), "r"(__float_as_uint(partial[1].x)), "r"(__float_as_uint(partial[1].y)) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_part_addr + (unsigned int)(((warp * 4 + 1) * 128 + lane * 4) * 4)), "r"(__float_as_uint(partial[2].x)), "r"(__float_as_uint(partial[2].y)), "r"(__float_as_uint(partial[3].x)), "r"(__float_as_uint(partial[3].y)) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_part_addr + (unsigned int)(((warp * 4 + 2) * 128 + lane * 4) * 4)), "r"(__float_as_uint(partial[4].x)), "r"(__float_as_uint(partial[4].y)), "r"(__float_as_uint(partial[5].x)), "r"(__float_as_uint(partial[5].y)) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_part_addr + (unsigned int)(((warp * 4 + 3) * 128 + lane * 4) * 4)), "r"(__float_as_uint(partial[6].x)), "r"(__float_as_uint(partial[6].y)), "r"(__float_as_uint(partial[7].x)), "r"(__float_as_uint(partial[7].y)) : "memory");
            __syncthreads();
            map_slot += 1;
            if (map_slot == 2) { map_slot = 0; _phase_map_full ^= 1; }
            alignas(8) float partials[16];
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&partials[0])) : "r"(smem_part_addr + (unsigned int)(col * 4)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&partials[1])) : "r"(smem_part_addr + (unsigned int)((128 + col) * 4)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&partials[2])) : "r"(smem_part_addr + (unsigned int)((256 + col) * 4)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&partials[3])) : "r"(smem_part_addr + (unsigned int)((384 + col) * 4)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&partials[4])) : "r"(smem_part_addr + (unsigned int)((512 + col) * 4)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&partials[5])) : "r"(smem_part_addr + (unsigned int)((640 + col) * 4)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&partials[6])) : "r"(smem_part_addr + (unsigned int)((768 + col) * 4)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&partials[7])) : "r"(smem_part_addr + (unsigned int)((896 + col) * 4)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&partials[8])) : "r"(smem_part_addr + (unsigned int)((1024 + col) * 4)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&partials[9])) : "r"(smem_part_addr + (unsigned int)((1152 + col) * 4)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&partials[10])) : "r"(smem_part_addr + (unsigned int)((1280 + col) * 4)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&partials[11])) : "r"(smem_part_addr + (unsigned int)((1408 + col) * 4)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&partials[12])) : "r"(smem_part_addr + (unsigned int)((1536 + col) * 4)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&partials[13])) : "r"(smem_part_addr + (unsigned int)((1664 + col) * 4)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&partials[14])) : "r"(smem_part_addr + (unsigned int)((1792 + col) * 4)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&partials[15])) : "r"(smem_part_addr + (unsigned int)((1920 + col) * 4)));
            carry_reg[0] = accum[0] + partials[0] + partials[4] + partials[8] + partials[12];
            carry_reg[1] = accum[1] + partials[1] + partials[5] + partials[9] + partials[13];
            carry_reg[2] = accum[2] + partials[2] + partials[6] + partials[10] + partials[14];
            carry_reg[3] = accum[3] + partials[3] + partials[7] + partials[11] + partials[15];
        }
        if (write_final_state != 0) {
            int slot = final_indices[sequence];
            long long final_offset = (long long)slot * final_slot_stride + (long long)task * 16384ll + (long long)(row * 128 + col);
            if (write_final_state == 1) {
                for (int value_row_6 = 0; value_row_6 < 4; value_row_6++) {
                    final_state[final_offset + (long long)(value_row_6 * 128)] = carry_reg[value_row_6];
                }
            } else {
                for (int value_row_7 = 0; value_row_7 < 4; value_row_7++) {
                    final_state_bf16[final_offset + (long long)(value_row_7 * 128)] = (__nv_bfloat16)carry_reg[value_row_7];
                }
            }
        }
        if (write_final_state == 0) {
            for (int value_row_8 = 0; value_row_8 < 4; value_row_8++) {
                carry[((part_stop - 2) * num_heads + task) * 16384 + (row + value_row_8) * 128 + col] = carry_reg[value_row_8];
            }
            if (write_rows != 0) {
                long long row_start_1 = row_starts[part_stop - 1];
                long long row_offset_1 = (row_start_1 * (long long)num_heads + (long long)task) * 16384ll + (long long)(row * 128 + col);
                for (int value_row_9 = 0; value_row_9 < 4; value_row_9++) {
                    rows[row_offset_1 + (long long)(value_row_9 * 128)] = carry_reg[value_row_9];
                }
            }
        }
    } else if (write_final_state != 0) {
        alignas(8) float single_state[4];
        for (int value_row_10 = 0; value_row_10 < 4; value_row_10++) {
            single_state[value_row_10] = split_state[(part_begin * num_heads + task) * 16384 + (row + value_row_10) * 128 + col];
        }
        int slot_1 = final_indices[sequence];
        long long final_offset_1 = (long long)slot_1 * final_slot_stride + (long long)task * 16384ll + (long long)(row * 128 + col);
        if (write_final_state == 1) {
            for (int value_row_11 = 0; value_row_11 < 4; value_row_11++) {
                final_state[final_offset_1 + (long long)(value_row_11 * 128)] = single_state[value_row_11];
            }
        } else {
            for (int value_row_12 = 0; value_row_12 < 4; value_row_12++) {
                final_state_bf16[final_offset_1 + (long long)(value_row_12 * 128)] = (__nv_bfloat16)single_state[value_row_12];
            }
        }
    }
    __threadfence();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

    // Cleanup
    __syncthreads();
}

} // extern "C"
