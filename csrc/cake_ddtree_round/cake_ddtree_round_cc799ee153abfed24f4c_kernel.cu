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

#define LAUNCH_MIN_BLOCKS 1

#include <math_constants.h>

extern "C" {

__global__ __launch_bounds__(512, LAUNCH_MIN_BLOCKS) void
kernel_cake_ddtree_round_cc799ee153abfed24f4c(int* __restrict__ support_ids, float* __restrict__ unary_values, __half* __restrict__ selector_z, int* __restrict__ anchor_token, int* __restrict__ base_len, __half* __restrict__ pred_codebook, __half* __restrict__ succ_codebook, int n_tree, int* __restrict__ node_token, int* __restrict__ node_parent, int* __restrict__ node_depth, int* __restrict__ verify_pos, float* __restrict__ node_score, unsigned int* __restrict__ anc_mask, int* __restrict__ valid_count, int* __restrict__ cand_token, float* __restrict__ cand_logp, int* __restrict__ cand_state)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    int* tab_token = reinterpret_cast<int*>(smem_raw + 0);
    const int tab_token_addr = smem + 0;
    float* tab_logp = reinterpret_cast<float*>(smem_raw + 7168);
    const int tab_logp_addr = smem + 7168;
    int* tab_state = reinterpret_cast<int*>(smem_raw + 14336);
    const int tab_state_addr = smem + 14336;

    // === Task calls (declaration order) ===
    int anchor = anchor_token[0];
    #pragma unroll 1
    for (int item = warp; item < 97; item += 16) {
        int row = ((item == 0) ? 0 : 1 + (item - 1 >> 4));
        int state = ((item == 0) ? 0 : item - 1 & 15);
        int pred = anchor;
        if (item != 0) {
            pred = support_ids[(row - 1) * 16 + state];
        }
        alignas(8) float query[8];
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            query[r] = 0.0f;
        }
        if (pred >= 0 && pred < 248320) {
            alignas(8) float pred_row[8];
            alignas(8) float z_row[8];
            {
                const uint4* _vptr_0 = reinterpret_cast<const uint4*>(pred_codebook + pred * 256 + lane * 8);
                uint4 _vld_0[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_0[_blk] = _vptr_0[_blk];
                    uint32_t* _vpairs_0 = reinterpret_cast<uint32_t*>(&_vld_0[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            ".reg .b16 h_lo, h_hi;\n\t"
                            ".reg .b32 f_lo, f_hi;\n\t"
                            "mov.b32 {h_lo, h_hi}, %1;\n\t"
                            "cvt.f32.f16 f_lo, h_lo;\n\t"
                            "cvt.f32.f16 f_hi, h_hi;\n\t"
                            "mov.b64 %0, {f_lo, f_hi};\n\t"
                            "}\n"
                            : "=l"(*reinterpret_cast<unsigned long long*>(&pred_row[0 + _blk * 8 + _pair * 2]))
                            : "r"(_vpairs_0[_pair]));
                    }
                }
            }
            {
                const uint4* _vptr_1 = reinterpret_cast<const uint4*>(selector_z + row * 256 + lane * 8);
                uint4 _vld_1[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_1[_blk] = _vptr_1[_blk];
                    uint32_t* _vpairs_1 = reinterpret_cast<uint32_t*>(&_vld_1[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        asm volatile(
                            "{\n\t"
                            ".reg .b16 h_lo, h_hi;\n\t"
                            ".reg .b32 f_lo, f_hi;\n\t"
                            "mov.b32 {h_lo, h_hi}, %1;\n\t"
                            "cvt.f32.f16 f_lo, h_lo;\n\t"
                            "cvt.f32.f16 f_hi, h_hi;\n\t"
                            "mov.b64 %0, {f_lo, f_hi};\n\t"
                            "}\n"
                            : "=l"(*reinterpret_cast<unsigned long long*>(&z_row[0 + _blk * 8 + _pair * 2]))
                            : "r"(_vpairs_1[_pair]));
                    }
                }
            }
            #pragma unroll
            for (int r_1 = 0; r_1 < 8; r_1++) {
                query[r_1] = pred_row[r_1] * z_row[r_1];
            }
        }
        int cand = -1;
        float unary = 0.0f;
        if (lane < 16) {
            cand = support_ids[row * 16 + lane];
            unary = unary_values[row * 16 + lane];
        }
        int valid = ((lane < 16 && cand >= 0 && cand < 248320) ? 1 : 0);
        #pragma unroll
        for (int other = 0; other < 16; other++) {
            int other_id = __shfl_sync(0xFFFFFFFF, cand, other);
            if (other < lane && other_id == cand) {
                valid = 0;
            }
        }
        float dot = 0.0f;
        alignas(8) float succ_row[8];
        #pragma unroll
        for (int c = 0; c < 16; c++) {
            int cand_c = __shfl_sync(0xFFFFFFFF, cand, c);
            int valid_c = __shfl_sync(0xFFFFFFFF, valid, c);
            float partial = 0.0f;
            if (valid_c != 0) {
                {
                    const uint4* _vptr_2 = reinterpret_cast<const uint4*>(succ_codebook + cand_c * 256 + lane * 8);
                    uint4 _vld_2[1];
                    #pragma unroll
                    for (int _blk = 0; _blk < 1; _blk++) {
                        _vld_2[_blk] = _vptr_2[_blk];
                        uint32_t* _vpairs_2 = reinterpret_cast<uint32_t*>(&_vld_2[_blk]);
                        #pragma unroll
                        for (int _pair = 0; _pair < 4; _pair++) {
                            asm volatile(
                                "{\n\t"
                                ".reg .b16 h_lo, h_hi;\n\t"
                                ".reg .b32 f_lo, f_hi;\n\t"
                                "mov.b32 {h_lo, h_hi}, %1;\n\t"
                                "cvt.f32.f16 f_lo, h_lo;\n\t"
                                "cvt.f32.f16 f_hi, h_hi;\n\t"
                                "mov.b64 %0, {f_lo, f_hi};\n\t"
                                "}\n"
                                : "=l"(*reinterpret_cast<unsigned long long*>(&succ_row[0 + _blk * 8 + _pair * 2]))
                                : "r"(_vpairs_2[_pair]));
                        }
                    }
                }
                #pragma unroll
                for (int r_2 = 0; r_2 < 8; r_2++) {
                    partial = __fmaf_rn(query[r_2], succ_row[r_2], partial);
                }
            }
            #pragma unroll
            for (int step = 0; step < 5; step++) {
                float _shfl_xor_sync_3 = __shfl_xor_sync(0xFFFFFFFF, partial, 16 >> step);
                partial += _shfl_xor_sync_3;
            }
            if (lane == c) {
                dot = partial;
            }
        }
        float score = ((valid != 0) ? unary + dot : -CUDART_INF_F);
        bool has = score > -CUDART_INF_F;
        float row_max = score;
        #pragma unroll
        for (int step_1 = 0; step_1 < 5; step_1++) {
            float _shfl_xor_sync_4 = __shfl_xor_sync(0xFFFFFFFF, row_max, 16 >> step_1);
            row_max = fmaxf(row_max, _shfl_xor_sync_4);
        }
        float _exp_5 = expf(score - row_max);
        float weight = ((has) ? _exp_5 : 0.0f);
        float total = weight;
        #pragma unroll
        for (int step_2 = 0; step_2 < 5; step_2++) {
            float _shfl_xor_sync_6 = __shfl_xor_sync(0xFFFFFFFF, total, 16 >> step_2);
            total += _shfl_xor_sync_6;
        }
        float _log_7 = logf(total);
        float logp = score - (row_max + _log_7);
        int rank = 0;
        #pragma unroll
        for (int c_1 = 0; c_1 < 16; c_1++) {
            float score_o = __shfl_sync(0xFFFFFFFF, score, c_1);
            int cand_o = __shfl_sync(0xFFFFFFFF, cand, c_1);
            if (score_o > score || score_o == score && (cand_o < cand || cand_o == cand && c_1 < lane)) {
                rank += 1;
            }
        }
        unsigned int _warp_vote_8 = __ballot_sync(0xFFFFFFFF, has);
        int filled = (int)(unsigned int)__popc(_warp_vote_8);
        int base = (row * 16 + state) * 16;
        if (has) {
            tab_token[base + rank] = cand;
            tab_logp[base + rank] = logp;
            tab_state[base + rank] = lane;
        }
        if (lane < 16 && lane >= filled) {
            tab_token[base + lane] = 0;
            tab_logp[base + lane] = -CUDART_INF_F;
            tab_state[base + lane] = 0;
        }
    }
    __syncthreads();
    if (warp == 0) {
        alignas(8) int tok[2];
        alignas(8) int par[2];
        alignas(8) int dep[2];
        alignas(8) int st[2];
        alignas(8) int nxt[2];
        alignas(8) float sc[2];
        alignas(8) unsigned int anc_lo[2];
        alignas(8) unsigned int anc_hi[2];
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            bool root = lane + 32 * h == 0;
            tok[h] = ((root) ? anchor : 0);
            par[h] = -1;
            dep[h] = 0;
            st[h] = 0;
            nxt[h] = 0;
            sc[h] = ((root) ? 0.0f : -CUDART_INF_F);
            anc_lo[h] = ((root) ? 1u : 0u);
            anc_hi[h] = 0;
        }
        int count = 1;
        #pragma unroll 1
        for (int _ = 1; _ < n_tree; _++) {
            float best_score = -CUDART_INF_F;
            int best_node = 64;
            int best_token = 0;
            int best_state = 0;
            int best_depth = 0;
            unsigned int best_lo = 0;
            unsigned int best_hi = 0;
            #pragma unroll
            for (int h_1 = 0; h_1 < 2; h_1++) {
                int node = lane + 32 * h_1;
                if (node < count && dep[h_1] < 7 && nxt[h_1] < 4) {
                    int entry = (dep[h_1] * 16 + st[h_1]) * 16 + nxt[h_1];
                    float slot_logp = tab_logp[entry];
                    if (slot_logp > -1.7014117e+38f) {
                        float prefix = sc[h_1] + slot_logp;
                        if (best_node == 64 || prefix > best_score) {
                            best_score = prefix;
                            best_node = node;
                            best_token = tab_token[entry];
                            best_state = tab_state[entry];
                            best_depth = dep[h_1];
                            best_lo = anc_lo[h_1];
                            best_hi = anc_hi[h_1];
                        }
                    }
                }
            }
            float win_score = best_score;
            int win_node = best_node;
            #pragma unroll
            for (int step_3 = 0; step_3 < 5; step_3++) {
                float other_score = __shfl_xor_sync(0xFFFFFFFF, win_score, 16 >> step_3);
                int other_node = __shfl_xor_sync(0xFFFFFFFF, win_node, 16 >> step_3);
                if (other_node < 64 && (win_node == 64 || other_score > win_score || other_score == win_score && other_node < win_node)) {
                    win_score = other_score;
                    win_node = other_node;
                }
            }
            int owner = win_node & 31;
            int new_token = __shfl_sync(0xFFFFFFFF, best_token, owner);
            int new_state = __shfl_sync(0xFFFFFFFF, best_state, owner);
            int _shfl_sync_9 = __shfl_sync(0xFFFFFFFF, best_depth, owner);
            int new_depth = _shfl_sync_9 + 1;
            unsigned int parent_lo = __shfl_sync(0xFFFFFFFF, best_lo, owner);
            unsigned int parent_hi = __shfl_sync(0xFFFFFFFF, best_hi, owner);
            if (win_node < 64) {
                unsigned int bit = 1u << (unsigned int)(count & 31);
                #pragma unroll
                for (int h_2 = 0; h_2 < 2; h_2++) {
                    int node_1 = lane + 32 * h_2;
                    if (node_1 == count) {
                        tok[h_2] = new_token;
                        par[h_2] = win_node;
                        dep[h_2] = new_depth;
                        st[h_2] = new_state;
                        nxt[h_2] = 0;
                        sc[h_2] = win_score;
                        anc_lo[h_2] = ((count < 32) ? parent_lo | bit : parent_lo);
                        anc_hi[h_2] = ((count < 32) ? parent_hi : parent_hi | bit);
                    }
                    if (node_1 == win_node) {
                        nxt[h_2] = nxt[h_2] + 1;
                    }
                }
                count += 1;
            }
        }
        int committed = base_len[0];
        #pragma unroll
        for (int h_3 = 0; h_3 < 2; h_3++) {
            int node_2 = lane + 32 * h_3;
            node_token[node_2] = tok[h_3];
            node_parent[node_2] = par[h_3];
            node_depth[node_2] = dep[h_3];
            verify_pos[node_2] = ((node_2 < count) ? committed + dep[h_3] : 0);
            node_score[node_2] = sc[h_3];
            anc_mask[2 * node_2] = anc_lo[h_3];
            anc_mask[2 * node_2 + 1] = anc_hi[h_3];
        }
        if (lane == 0) {
            valid_count[0] = count;
        }
    } else {
        #pragma unroll 1
        for (int entry_1 = tid - 32; entry_1 < 1792; entry_1 += 480) {
            int slot = entry_1 & 15;
            int state_1 = entry_1 >> 4 & 15;
            int row_1 = entry_1 >> 8;
            int token_v = 0;
            float logp_v = -CUDART_INF_F;
            int state_v = 0;
            if (slot < 4 && (row_1 > 0 || state_1 == 0)) {
                token_v = tab_token[entry_1];
                logp_v = tab_logp[entry_1];
                state_v = tab_state[entry_1];
            }
            if ((unsigned long long)cand_token != 0ull) {
                cand_token[entry_1] = token_v;
            }
            if ((unsigned long long)cand_logp != 0ull) {
                cand_logp[entry_1] = logp_v;
            }
            if ((unsigned long long)cand_state != 0ull) {
                cand_state[entry_1] = state_v;
            }
        }
    }
}

} // extern "C"
