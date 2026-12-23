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

extern "C" {

__global__ __launch_bounds__(128, LAUNCH_MIN_BLOCKS) void
kernel_cake_ddtree_round_80500b0d87f008200471(int* __restrict__ node_token, int* __restrict__ node_parent, int* __restrict__ node_argmax, int* __restrict__ valid_count, unsigned int* __restrict__ tap_tree, unsigned int* __restrict__ kv_tree, uint8_t* __restrict__ gdn_stash, unsigned int* __restrict__ conv_x_tree, unsigned int* __restrict__ kv_cache, float* __restrict__ gdn_state, unsigned int* __restrict__ conv_state, int* __restrict__ base_len, int* __restrict__ accept_idx, int* __restrict__ out_tokens, int* __restrict__ accepted_count, int* __restrict__ anchor_token, unsigned int* __restrict__ tap_hidden, unsigned int* __restrict__ ticket, int C)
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
    int* walk_idx = reinterpret_cast<int*>(smem_raw + 0);
    const int walk_idx_addr = smem + 0;
    int* walk_tok = reinterpret_cast<int*>(smem_raw + 64);
    const int walk_tok_addr = smem + 64;
    int* walk_len = reinterpret_cast<int*>(smem_raw + 128);
    const int walk_len_addr = smem + 128;
    int* base_cell = reinterpret_cast<int*>(smem_raw + 132);
    const int base_cell_addr = smem + 132;
    int* last_cell = reinterpret_cast<int*>(smem_raw + 136);
    const int last_cell_addr = smem + 136;

    // === Task calls (declaration order) ===
    if (warp == 0) {
        int count_valid = valid_count[0];
        int par_lo = node_parent[lane];
        int tok_lo = node_token[lane];
        int par_hi = node_parent[lane + 32];
        int tok_hi = node_token[lane + 32];
        int cur = 0;
        int rows = 0;
        int walking = 1;
        #pragma unroll 1
        for (int step = 0; step < 16; step++) {
            if (walking != 0 && cur < count_valid) {
                int token = node_argmax[cur];
                if (lane == 0) {
                    walk_idx[rows] = cur;
                    walk_tok[rows] = token;
                }
                rows += 1;
                unsigned int hit_lo = __ballot_sync(0xFFFFFFFF, lane >= 1 && lane < count_valid && par_lo == cur && tok_lo == token);
                int _find_first_set_0 = __ffs(hit_lo);
                int nxt = _find_first_set_0 - 1;
                unsigned int hit_hi = __ballot_sync(0xFFFFFFFF, lane + 32 < count_valid && par_hi == cur && tok_hi == token);
                if (hit_lo == 0 && hit_hi != 0) {
                    int _find_first_set_1 = __ffs(hit_hi);
                    nxt = _find_first_set_1 + 31;
                }
                if (nxt < 0) {
                    walking = 0;
                } else {
                    cur = nxt;
                }
            } else {
                walking = 0;
            }
        }
        if (lane == 0) {
            walk_len[0] = rows;
        }
    }
    if (tid == 0) {
        base_cell[0] = base_len[0];
    }
    __syncthreads();
    int accepted = walk_len[0];
    int committed = base_cell[0];
    #pragma unroll 1
    for (int item = bid; item < 2304; item += num_bids) {
        int layer = item / 48;
        int head = item - layer * 48;
        int column = item * 16384 + tid;
        alignas(8) float s[128];
        #pragma unroll
        for (int k = 0; k < 128; k++) {
            s[k] = gdn_state[column + k * 128];
        }
        #pragma unroll 1
        for (int i = 0; i < accepted; i++) {
            int cell = (layer * 64 + walk_idx[i]) * 20864;
            float* kn = reinterpret_cast<float*>(gdn_stash + (cell + head / 3 * 512));
            float gamma = reinterpret_cast<float*>(gdn_stash + (cell + 8192 + head * 4))[0];
            float beta = reinterpret_cast<float*>(gdn_stash + (cell + 8384 + head * 4))[0];
            float value = (float)reinterpret_cast<__half*>(gdn_stash + (cell + 8576 + (head * 128 + tid) * 2))[0];
            alignas(8) float kn4[4];
            float w = 0.0f;
            #pragma unroll
            for (int c = 0; c < 32; c++) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(kn + c * 4 + 0);
                    kn4[0 + 0] = _v4.x;
                    kn4[0 + 1] = _v4.y;
                    kn4[0 + 2] = _v4.z;
                    kn4[0 + 3] = _v4.w;
                }
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    s[c * 4 + j] = s[c * 4 + j] * gamma;
                    w = __fmaf_rn(s[c * 4 + j], kn4[j], w);
                }
            }
            float delta = (value - w) * beta;
            #pragma unroll
            for (int c_1 = 0; c_1 < 32; c_1++) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(kn + c_1 * 4 + 0);
                    kn4[0 + 0] = _v4.x;
                    kn4[0 + 1] = _v4.y;
                    kn4[0 + 2] = _v4.z;
                    kn4[0 + 3] = _v4.w;
                }
                #pragma unroll
                for (int j_1 = 0; j_1 < 4; j_1++) {
                    s[c_1 * 4 + j_1] = __fmaf_rn(kn4[j_1], delta, s[c_1 * 4 + j_1]);
                }
            }
        }
        #pragma unroll
        for (int k_1 = 0; k_1 < 128; k_1++) {
            *(reinterpret_cast<float*>(gdn_state + (column + k_1 * 128)) + (0)) = s[k_1];
        }
    }
    for (int q = bid * 128 + tid; q < accepted * 4096; q += num_bids * 128) {
        int row = q / 32;
        int chunk = q - row * 32;
        int i_1 = row / 128;
        int r = row - i_1 * 128;
        alignas(8) unsigned int words[4];
        {
            uint4 _uv4_4 = *reinterpret_cast<const uint4*>(kv_tree + ((r * 64 + walk_idx[i_1]) * 128 + chunk * 4) + 0);
            words[0 + 0] = _uv4_4.x;
            words[0 + 1] = _uv4_4.y;
            words[0 + 2] = _uv4_4.z;
            words[0 + 3] = _uv4_4.w;
        }
        long long position = (long long)r * (long long)C + (long long)(committed + i_1);
        reinterpret_cast<int4*>(kv_cache + (position * 128ll + (long long)(chunk * 4)))[0] = reinterpret_cast<int4*>(words)[0];
    }
    for (int q_1 = bid * 128 + tid; q_1 < 245760; q_1 += num_bids * 128) {
        int layer_1 = q_1 / 5120;
        int pair = q_1 - layer_1 * 5120;
        alignas(8) unsigned int old[4];
        {
            uint4 _uv4_5 = *reinterpret_cast<const uint4*>(conv_state + q_1 * 4 + 0);
            old[0 + 0] = _uv4_5.x;
            old[0 + 1] = _uv4_5.y;
            old[0 + 2] = _uv4_5.z;
            old[0 + 3] = _uv4_5.w;
        }
        alignas(8) unsigned int new_[4];
        #pragma unroll
        for (int j_2 = 0; j_2 < 4; j_2++) {
            int src = accepted + j_2;
            unsigned int lo = 0;
            unsigned int hi = 0;
            if (src >= 4) {
                int node = walk_idx[src - 4];
                unsigned int x = conv_x_tree[(layer_1 * 64 + node) * 5120 + pair];
                lo = x & 65535;
                hi = x >> 16;
            } else {
                lo = ((src < 2) ? old[0] : old[1]) >> (unsigned int)((src & 1) * 16) & 65535;
                hi = ((src < 2) ? old[2] : old[3]) >> (unsigned int)((src & 1) * 16) & 65535;
            }
            if (j_2 % 2 == 0) {
                new_[j_2 / 2] = lo;
                new_[2 + j_2 / 2] = hi;
            } else {
                new_[j_2 / 2] = new_[j_2 / 2] | lo << 16;
                new_[2 + j_2 / 2] = new_[2 + j_2 / 2] | hi << 16;
            }
        }
        reinterpret_cast<int4*>(conv_state + q_1 * 4)[0] = reinterpret_cast<int4*>(new_)[0];
    }
    for (int q_2 = bid * 128 + tid; q_2 < accepted * 3200; q_2 += num_bids * 128) {
        int i_2 = q_2 / 3200;
        int chunk_1 = q_2 - i_2 * 3200;
        alignas(8) unsigned int words_1[4];
        {
            uint4 _uv4_6 = *reinterpret_cast<const uint4*>(tap_tree + (walk_idx[i_2] * 12800 + chunk_1 * 4) + 0);
            words_1[0 + 0] = _uv4_6.x;
            words_1[0 + 1] = _uv4_6.y;
            words_1[0 + 2] = _uv4_6.z;
            words_1[0 + 3] = _uv4_6.w;
        }
        reinterpret_cast<int4*>(tap_hidden + (i_2 * 12800 + chunk_1 * 4))[0] = reinterpret_cast<int4*>(words_1)[0];
    }
    __syncthreads();
    if (tid == 0) {
        int is_last = 0;
        uint32_t arrival;
        asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
            : "=r"(arrival) : "l"(ticket), "r"(static_cast<uint32_t>((unsigned int)(num_bids - 1))) : "memory");
        if (arrival == (unsigned int)(num_bids - 1)) {
            is_last = 1;
        }
        last_cell[0] = is_last;
    }
    __syncthreads();
    if (last_cell[0] != 0) {
        if (tid < 16) {
            int index = -1;
            if (tid < accepted) {
                index = walk_idx[tid];
            }
            *(reinterpret_cast<int*>(accept_idx + tid) + (0)) = index;
        }
        if (tid < 17) {
            int token_1 = 0;
            if (tid < accepted) {
                token_1 = walk_tok[tid];
            }
            *(reinterpret_cast<int*>(out_tokens + tid) + (0)) = token_1;
        }
        if (tid == 0) {
            int anchor = walk_tok[accepted - 1];
            int advanced = committed + accepted;
            *(reinterpret_cast<int*>(accepted_count + 0) + (0)) = accepted;
            *(reinterpret_cast<int*>(anchor_token + 0) + (0)) = anchor;
            *(reinterpret_cast<int*>(base_len + 0) + (0)) = advanced;
        }
    }
}

} // extern "C"
