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
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

#include "tvm_ffi_utils.h"

namespace flashinfer {
namespace tiered_sparse_mla {

struct TieredPartitionState {
  int32_t num_unique_misses;
  int32_t overflow_flag;
  uint32_t epoch;
  uint32_t reserved;
};

// Overflow bitmask flags written to state->overflow_flag:
// bit 0 (1): unique host misses exceeded max_unique_misses
// bit 1 (2): out-of-range logical or physical KV index encountered
// bit 2 (4): per-token host misses exceeded max_miss_topk
constexpr int32_t kOverflowUniqueCap = 1;
constexpr int32_t kOverflowIndexRange = 2;
constexpr int32_t kOverflowMissTopkCap = 4;

__device__ __forceinline__ uint32_t hash_u32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

__global__ void TieredSparseMLAResetKernel(TieredPartitionState* __restrict__ state,
                                           uint64_t* __restrict__ hash_keys,
                                           uint64_t* __restrict__ hash_vals,
                                           uint32_t hash_capacity) {
  __shared__ uint32_t s_epoch;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    state->num_unique_misses = 0;
    state->overflow_flag = 0;
    uint32_t next_epoch = state->epoch + 1u;
    if (next_epoch == 0u) {
      next_epoch = 1u;
    }
    state->epoch = next_epoch;
    s_epoch = next_epoch;
  }
  __syncthreads();
  // On initial call or 32-bit epoch wraparound (once every ~4.29B calls), scrub the table.
  if (s_epoch == 1u) {
    for (uint32_t i = threadIdx.x; i < hash_capacity; i += blockDim.x) {
      hash_keys[i] = 0ull;
      hash_vals[i] = 0ull;
    }
  }
}

template <int BLOCK_THREADS = 512>
__global__ void TieredSparseMLAPartitionKernel(
    const int32_t* __restrict__ indices, int64_t indices_stride0,
    const int32_t* __restrict__ topk_length, const int32_t* __restrict__ slot_map,
    int64_t slot_map_size, int32_t num_tokens, int32_t topk, int64_t n_hbm, int64_t n_host,
    int32_t max_miss_topk, int32_t max_unique_misses, uint32_t hash_mask,
    uint64_t* __restrict__ hash_keys, uint64_t* __restrict__ hash_vals,
    TieredPartitionState* __restrict__ state, int32_t* __restrict__ hit_indices,
    int32_t* __restrict__ hit_topk_length, int32_t* __restrict__ miss_staging_indices,
    int32_t* __restrict__ miss_topk_length, int32_t* __restrict__ unique_host_rows) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  if (t >= num_tokens) {
    return;
  }

  __shared__ int32_t s_hit_count;
  __shared__ int32_t s_miss_count;
  if (threadIdx.x == 0) {
    s_hit_count = 0;
    s_miss_count = 0;
  }
  __syncthreads();

  const uint32_t epoch = state->epoch;
  const uint64_t epoch_hi = static_cast<uint64_t>(epoch) << 32;
  int32_t eff_k = topk;
  if (topk_length != nullptr) {
    int32_t len = topk_length[t];
    eff_k = len < 0 ? 0 : (len < topk ? len : topk);
  }

  const int32_t* row_indices = indices + static_cast<int64_t>(t) * indices_stride0;
  int32_t* row_hits = hit_indices + static_cast<int64_t>(t) * topk;
  int32_t* row_misses = miss_staging_indices + static_cast<int64_t>(t) * max_miss_topk;
  const uint32_t hash_cap = hash_mask + 1u;

  for (int32_t k_base = 0; k_base < eff_k; k_base += BLOCK_THREADS) {
    const int32_t k = k_base + static_cast<int32_t>(threadIdx.x);
    bool is_hit = false;
    bool is_miss = false;
    int32_t hit_slot = -1;
    int32_t staging_slot = -1;

    if (k < eff_k) {
      const int32_t raw_idx = row_indices[k];
      if (raw_idx >= 0) {
        int64_t phys = raw_idx;
        bool valid = true;
        if (slot_map != nullptr) {
          if (static_cast<int64_t>(raw_idx) >= slot_map_size) {
            atomicOr(&state->overflow_flag, kOverflowIndexRange);
            valid = false;
          } else {
            phys = slot_map[raw_idx];
          }
        }
        if (valid && phys >= 0) {
          if (phys < n_hbm) {
            is_hit = true;
            hit_slot = static_cast<int32_t>(phys);
          } else if (phys < n_hbm + n_host) {
            const uint32_t host_row = static_cast<uint32_t>(phys - n_hbm);
            const uint64_t target_key = epoch_hi | static_cast<uint64_t>(host_row);
            uint32_t slot = hash_u32(host_row) & hash_mask;
            bool resolved = false;

            for (uint32_t probe = 0; probe < hash_cap; ++probe) {
              uint64_t cur = *(reinterpret_cast<const volatile uint64_t*>(&hash_keys[slot]));
              bool won = false;
              if (cur != target_key && (cur >> 32) != epoch) {
                uint64_t prev = atomicCAS(reinterpret_cast<unsigned long long*>(&hash_keys[slot]),
                                          static_cast<unsigned long long>(cur),
                                          static_cast<unsigned long long>(target_key));
                if (prev == cur) {
                  won = true;
                  cur = target_key;
                } else {
                  cur = prev;
                }
              }

              // Do not break inside `if (won)` so intra-warp duplicate lanes reconverge after
              // `hash_vals[slot]` is published, preventing intra-warp producer-consumer deadlock.
              if (won) {
                const uint32_t won_mask = __activemask();
                const int lane = threadIdx.x & 31;
                const int leader = __ffs(won_mask) - 1;
                int32_t warp_u_base = 0;
                if (lane == leader) {
                  warp_u_base = atomicAdd(&state->num_unique_misses, __popc(won_mask));
                }
                warp_u_base = __shfl_sync(won_mask, warp_u_base, leader);
                const int32_t u = warp_u_base + __popc(won_mask & ((1u << lane) - 1u));
                uint32_t pub = 0xFFFFFFFFu;
                if (u < max_unique_misses) {
                  unique_host_rows[u] = static_cast<int32_t>(host_row);
                  pub = static_cast<uint32_t>(u);
                } else {
                  atomicOr(&state->overflow_flag, kOverflowUniqueCap);
                }
                const uint64_t published_val = epoch_hi | static_cast<uint64_t>(pub);
                asm volatile("st.release.gpu.global.u64 [%0], %1;"
                             :
                             : "l"(&hash_vals[slot]), "l"(published_val)
                             : "memory");
                if (pub != 0xFFFFFFFFu) {
                  is_miss = true;
                  staging_slot = static_cast<int32_t>(pub);
                }
                resolved = true;
              }
              if (!resolved && cur == target_key) {
                uint64_t v;
                for (;;) {
                  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];"
                               : "=l"(v)
                               : "l"(&hash_vals[slot]));
                  if ((v >> 32) == epoch) {
                    break;
                  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                  __nanosleep(32);
#endif
                }
                uint32_t pub = static_cast<uint32_t>(v);
                if (pub != 0xFFFFFFFFu) {
                  is_miss = true;
                  staging_slot = static_cast<int32_t>(pub);
                }
                resolved = true;
              }
              if (resolved) {
                break;
              }
              slot = (slot + 1u) & hash_mask;
            }
            if (!resolved) {
              atomicOr(&state->overflow_flag, kOverflowUniqueCap);
            }
          } else {
            atomicOr(&state->overflow_flag, kOverflowIndexRange);
          }
        }
      }
    }

    // Warp-aggregated compaction for HBM hits
    const uint32_t hit_mask = __ballot_sync(0xFFFFFFFFu, is_hit);
    if (hit_mask != 0u) {
      const int lane = threadIdx.x & 31;
      const int leader = __ffs(hit_mask) - 1;
      int32_t warp_base = 0;
      if (lane == leader) {
        warp_base = atomicAdd(&s_hit_count, __popc(hit_mask));
      }
      warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, leader);
      if (is_hit) {
        const int32_t pos = warp_base + __popc(hit_mask & ((1u << lane) - 1u));
        if (pos < topk) {
          row_hits[pos] = hit_slot;
        }
      }
    }

    // Warp-aggregated compaction for Host misses
    const uint32_t miss_mask = __ballot_sync(0xFFFFFFFFu, is_miss);
    if (miss_mask != 0u) {
      const int lane = threadIdx.x & 31;
      const int leader = __ffs(miss_mask) - 1;
      int32_t warp_base = 0;
      if (lane == leader) {
        warp_base = atomicAdd(&s_miss_count, __popc(miss_mask));
      }
      warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, leader);
      if (is_miss) {
        const int32_t pos = warp_base + __popc(miss_mask & ((1u << lane) - 1u));
        if (pos < max_miss_topk) {
          row_misses[pos] = staging_slot;
        } else {
          atomicOr(&state->overflow_flag, kOverflowMissTopkCap);
        }
      }
    }
  }

  __syncthreads();
  const int32_t final_hits = s_hit_count < topk ? s_hit_count : topk;
  const int32_t final_misses = s_miss_count < max_miss_topk ? s_miss_count : max_miss_topk;
  const int32_t hit_pad_end = ((final_hits + 63) & ~63) < topk ? ((final_hits + 63) & ~63) : topk;
  const int32_t miss_pad_end =
      ((final_misses + 63) & ~63) < max_miss_topk ? ((final_misses + 63) & ~63) : max_miss_topk;

  for (int32_t i = final_hits + static_cast<int32_t>(threadIdx.x); i < hit_pad_end;
       i += BLOCK_THREADS) {
    row_hits[i] = -1;
  }
  for (int32_t i = final_misses + static_cast<int32_t>(threadIdx.x); i < miss_pad_end;
       i += BLOCK_THREADS) {
    row_misses[i] = -1;
  }
  if (threadIdx.x == 0) {
    hit_topk_length[t] = final_hits;
    miss_topk_length[t] = final_misses;
  }
}

__global__ void TieredSparseMLAUvaGatherKernel(const char* __restrict__ host_dev_ptr,
                                               int64_t host_row_stride_bytes,
                                               char* __restrict__ staging_ptr,
                                               int64_t staging_row_stride_bytes, int32_t row_bytes,
                                               const int32_t* __restrict__ unique_host_rows,
                                               const TieredPartitionState* __restrict__ state,
                                               int32_t max_unique_misses) {
  int32_t num_unique = state->num_unique_misses;
  if (num_unique <= 0) {
    return;
  }
  if (num_unique > max_unique_misses) {
    num_unique = max_unique_misses;
  }

  const int32_t warp_id = static_cast<int32_t>(blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32);
  const int32_t total_warps = static_cast<int32_t>(gridDim.x * (blockDim.x / 32));
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);

  const bool vec16_ok =
      ((reinterpret_cast<uintptr_t>(host_dev_ptr) | reinterpret_cast<uintptr_t>(staging_ptr) |
        static_cast<uintptr_t>(host_row_stride_bytes) |
        static_cast<uintptr_t>(staging_row_stride_bytes) | static_cast<uintptr_t>(row_bytes)) &
       0xFu) == 0u;

  // Each warp streams one cold host row at a time (keeping active 4 KiB host pages within the
  // CPU root-complex IOTLB working set while 24-32 CTAs saturate PCIe Gen5 MLP).
  for (int32_t u = warp_id; u < num_unique; u += total_warps) {
    const int32_t host_row = unique_host_rows[u];
    const char* src = host_dev_ptr + static_cast<int64_t>(host_row) * host_row_stride_bytes;
    char* dst = staging_ptr + static_cast<int64_t>(u) * staging_row_stride_bytes;

    if (vec16_ok) {
      const int32_t num_vec = row_bytes >> 4;
      const uint4* src4 = reinterpret_cast<const uint4*>(src);
      uint4* dst4 = reinterpret_cast<uint4*>(dst);
      for (int32_t idx = lane; idx < num_vec; idx += 32) {
        uint4 v;
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(src4 + idx));
        dst4[idx] = v;
      }
    } else {
      for (int32_t idx = lane; idx < row_bytes; idx += 32) {
        uint32_t b;
        asm volatile("ld.global.cv.u8 %0, [%1];" : "=r"(b) : "l"(src + idx));
        dst[idx] = static_cast<char>(b);
      }
    }
  }
}

constexpr float kLog2E = 1.4426950408889634f;

__global__ void TieredSparseMLALseCombineKernel(
    const nv_bfloat16* __restrict__ out_hit, int64_t out_hit_stride_t, int64_t out_hit_stride_h,
    const float* __restrict__ lse_hit, int64_t lse_hit_stride_t,
    const nv_bfloat16* __restrict__ out_miss, int64_t out_miss_stride_t, int64_t out_miss_stride_h,
    const float* __restrict__ lse_miss, int64_t lse_miss_stride_t,
    const int32_t* __restrict__ hit_topk_length, const int32_t* __restrict__ miss_topk_length,
    const float* __restrict__ attn_sink, nv_bfloat16* __restrict__ output, int64_t out_stride_t,
    int64_t out_stride_h, float* __restrict__ out_lse, int64_t out_lse_stride_t, float lse_scale,
    int32_t num_tokens, int32_t num_heads, int32_t d_v) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const int32_t warp_in_block = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t h = static_cast<int32_t>(blockIdx.y * (blockDim.x >> 5) + warp_in_block);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  if (t >= num_tokens || h >= num_heads) {
    return;
  }

  // Sub-call LSEs are stored in base-2 (log2), while attn_sink is natural log (ln).
  const bool has_hit = hit_topk_length[t] > 0;
  const bool has_miss = miss_topk_length[t] > 0;
  const float lh = has_hit ? lse_hit[t * lse_hit_stride_t + h] : -INFINITY;
  const float lm = has_miss ? lse_miss[t * lse_miss_stride_t + h] : -INFINITY;
  const float ls = (attn_sink != nullptr) ? (attn_sink[h] * kLog2E) : -INFINITY;

  nv_bfloat16* dst_row = output + t * out_stride_t + h * out_stride_h;

  if (isnan(lh) || isnan(lm) || isnan(ls)) {
    for (int32_t d = lane; d < d_v; d += 32) {
      dst_row[d] = __float2bfloat16_rn(NAN);
    }
    if (out_lse != nullptr && lane == 0) {
      out_lse[t * out_lse_stride_t + h] = NAN;
    }
    return;
  }

  const float m = fmaxf(fmaxf(lh, lm), ls);

  if (isinf(m) && m < 0.0f) {
    for (int32_t d = lane; d < d_v; d += 32) {
      dst_row[d] = __float2bfloat16_rn(0.0f);
    }
    if (out_lse != nullptr && lane == 0) {
      out_lse[t * out_lse_stride_t + h] = -INFINITY;
    }
    return;
  }

  float wh;
  float wm;
  float ws;
  if (isinf(m) && m > 0.0f) {
    wh = (isinf(lh) && lh > 0.0f) ? 1.0f : 0.0f;
    wm = (isinf(lm) && lm > 0.0f) ? 1.0f : 0.0f;
    ws = (isinf(ls) && ls > 0.0f) ? 1.0f : 0.0f;
  } else {
    wh = (isinf(lh) && lh < 0.0f) ? 0.0f : exp2f(lh - m);
    wm = (isinf(lm) && lm < 0.0f) ? 0.0f : exp2f(lm - m);
    ws = (isinf(ls) && ls < 0.0f) ? 0.0f : exp2f(ls - m);
  }
  const float z = wh + wm + ws;
  const float inv_z = 1.0f / z;
  const float scale_h = wh * inv_z;
  const float scale_m = wm * inv_z;

  const nv_bfloat16* hit_row =
      has_hit ? (out_hit + t * out_hit_stride_t + h * out_hit_stride_h) : nullptr;
  const nv_bfloat16* miss_row =
      has_miss ? (out_miss + t * out_miss_stride_t + h * out_miss_stride_h) : nullptr;

  const bool vec2_ok =
      ((d_v & 1) == 0) &&
      (((reinterpret_cast<uintptr_t>(dst_row) | reinterpret_cast<uintptr_t>(hit_row) |
         reinterpret_cast<uintptr_t>(miss_row)) &
        0x3u) == 0u);

  if (vec2_ok) {
    const int32_t d2_end = d_v >> 1;
    const nv_bfloat162* hit2 = reinterpret_cast<const nv_bfloat162*>(hit_row);
    const nv_bfloat162* miss2 = reinterpret_cast<const nv_bfloat162*>(miss_row);
    nv_bfloat162* dst2 = reinterpret_cast<nv_bfloat162*>(dst_row);
    for (int32_t i = lane; i < d2_end; i += 32) {
      float2 acc = make_float2(0.0f, 0.0f);
      if (has_hit) {
        float2 hv = __bfloat1622float2(hit2[i]);
        acc.x += scale_h * hv.x;
        acc.y += scale_h * hv.y;
      }
      if (has_miss) {
        float2 mv = __bfloat1622float2(miss2[i]);
        acc.x += scale_m * mv.x;
        acc.y += scale_m * mv.y;
      }
      dst2[i] = __floats2bfloat162_rn(acc.x, acc.y);
    }
  } else {
    for (int32_t d = lane; d < d_v; d += 32) {
      float acc = 0.0f;
      if (has_hit) {
        acc += scale_h * __bfloat162float(hit_row[d]);
      }
      if (has_miss) {
        acc += scale_m * __bfloat162float(miss_row[d]);
      }
      dst_row[d] = __float2bfloat16_rn(acc);
    }
  }

  if (out_lse != nullptr && lane == 0) {
    out_lse[t * out_lse_stride_t + h] =
        (isinf(m) && m > 0.0f) ? INFINITY : ((m + log2f(z)) * lse_scale);
  }
}

}  // namespace tiered_sparse_mla
}  // namespace flashinfer

using namespace flashinfer;
using namespace flashinfer::tiered_sparse_mla;
using tvm::ffi::Optional;

void tiered_sparse_mla_partition(TensorView indices, Optional<TensorView> topk_length,
                                 Optional<TensorView> slot_map, int64_t n_hbm, int64_t n_host,
                                 TensorView hash_keys, TensorView hash_vals, TensorView state_buf,
                                 TensorView hit_indices, TensorView hit_topk_length,
                                 TensorView miss_staging_indices, TensorView miss_topk_length,
                                 TensorView unique_host_rows) {
  CHECK_CUDA(indices);
  CHECK_CUDA(hash_keys);
  CHECK_CUDA(hash_vals);
  CHECK_CUDA(state_buf);
  CHECK_CUDA(hit_indices);
  CHECK_CUDA(hit_topk_length);
  CHECK_CUDA(miss_staging_indices);
  CHECK_CUDA(miss_topk_length);
  CHECK_CUDA(unique_host_rows);

  const int32_t dev_id = indices.device().device_id;
  TVM_FFI_ICHECK_EQ(hash_keys.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(hash_vals.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(state_buf.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(hit_indices.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(hit_topk_length.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(miss_staging_indices.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(miss_topk_length.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(unique_host_rows.device().device_id, dev_id);

  CHECK_DIM(2, indices);
  CHECK_DIM(1, hash_keys);
  CHECK_DIM(1, hash_vals);
  CHECK_DIM(1, state_buf);
  CHECK_DIM(2, hit_indices);
  CHECK_DIM(1, hit_topk_length);
  CHECK_DIM(2, miss_staging_indices);
  CHECK_DIM(1, miss_topk_length);
  CHECK_DIM(1, unique_host_rows);

  TVM_FFI_ICHECK_EQ(indices.stride(1), 1) << "indices last dimension must be contiguous";
  TVM_FFI_ICHECK(encode_dlpack_dtype(indices.dtype()) == int32_code) << "indices must be int32";
  TVM_FFI_ICHECK(encode_dlpack_dtype(hash_keys.dtype()) == int64_code) << "hash_keys must be int64";
  TVM_FFI_ICHECK(encode_dlpack_dtype(hash_vals.dtype()) == int64_code) << "hash_vals must be int64";
  TVM_FFI_ICHECK(encode_dlpack_dtype(state_buf.dtype()) == int32_code) << "state_buf must be int32";
  TVM_FFI_ICHECK(encode_dlpack_dtype(hit_indices.dtype()) == int32_code)
      << "hit_indices must be int32";
  TVM_FFI_ICHECK(encode_dlpack_dtype(hit_topk_length.dtype()) == int32_code)
      << "hit_topk_length must be int32";
  TVM_FFI_ICHECK(encode_dlpack_dtype(miss_staging_indices.dtype()) == int32_code)
      << "miss_staging_indices must be int32";
  TVM_FFI_ICHECK(encode_dlpack_dtype(miss_topk_length.dtype()) == int32_code)
      << "miss_topk_length must be int32";
  TVM_FFI_ICHECK(encode_dlpack_dtype(unique_host_rows.dtype()) == int32_code)
      << "unique_host_rows must be int32";

  TVM_FFI_ICHECK(n_hbm >= 0 && n_hbm <= INT32_MAX) << "n_hbm out of int32 range";
  TVM_FFI_ICHECK(n_host >= 0 && n_host <= INT32_MAX) << "n_host out of int32 range";
  TVM_FFI_ICHECK(indices.size(0) <= INT32_MAX && indices.size(1) <= INT32_MAX);
  TVM_FFI_ICHECK(miss_staging_indices.size(1) > 0 && miss_staging_indices.size(1) <= INT32_MAX);
  TVM_FFI_ICHECK(unique_host_rows.size(0) > 0 && unique_host_rows.size(0) <= INT32_MAX);
  TVM_FFI_ICHECK(hash_keys.size(0) > 0 && hash_keys.size(0) <= (1LL << 30));

  const int32_t num_tokens = static_cast<int32_t>(indices.size(0));
  const int32_t topk = static_cast<int32_t>(indices.size(1));
  const int32_t max_miss_topk = static_cast<int32_t>(miss_staging_indices.size(1));
  const int32_t max_unique_misses = static_cast<int32_t>(unique_host_rows.size(0));
  const uint32_t hash_capacity = static_cast<uint32_t>(hash_keys.size(0));

  TVM_FFI_ICHECK((hash_capacity & (hash_capacity - 1u)) == 0u)
      << "hash_keys capacity must be a positive power of two";
  TVM_FFI_ICHECK_EQ(hash_vals.size(0), hash_keys.size(0));
  TVM_FFI_ICHECK_GE(state_buf.size(0), 4);
  TVM_FFI_ICHECK_EQ(hit_indices.size(0), num_tokens);
  TVM_FFI_ICHECK_EQ(hit_indices.size(1), topk);
  TVM_FFI_ICHECK_EQ(hit_topk_length.size(0), num_tokens);
  TVM_FFI_ICHECK_EQ(miss_staging_indices.size(0), num_tokens);
  TVM_FFI_ICHECK_EQ(miss_topk_length.size(0), num_tokens);

  CHECK_CONTIGUOUS(hash_keys);
  CHECK_CONTIGUOUS(hash_vals);
  CHECK_CONTIGUOUS(state_buf);
  CHECK_CONTIGUOUS(hit_indices);
  CHECK_CONTIGUOUS(hit_topk_length);
  CHECK_CONTIGUOUS(miss_staging_indices);
  CHECK_CONTIGUOUS(miss_topk_length);
  CHECK_CONTIGUOUS(unique_host_rows);

  const int32_t* topk_len_ptr = nullptr;
  if (topk_length.has_value()) {
    CHECK_CUDA(topk_length.value());
    TVM_FFI_ICHECK_EQ(topk_length.value().device().device_id, dev_id);
    CHECK_DIM(1, topk_length.value());
    CHECK_CONTIGUOUS(topk_length.value());
    TVM_FFI_ICHECK(encode_dlpack_dtype(topk_length.value().dtype()) == int32_code)
        << "topk_length must be int32";
    TVM_FFI_ICHECK_EQ(topk_length.value().size(0), num_tokens);
    topk_len_ptr = static_cast<const int32_t*>(topk_length.value().data_ptr());
  }

  const int32_t* slot_map_ptr = nullptr;
  int64_t slot_map_size = 0;
  if (slot_map.has_value()) {
    CHECK_CUDA(slot_map.value());
    TVM_FFI_ICHECK_EQ(slot_map.value().device().device_id, dev_id);
    CHECK_DIM(1, slot_map.value());
    CHECK_CONTIGUOUS(slot_map.value());
    TVM_FFI_ICHECK(encode_dlpack_dtype(slot_map.value().dtype()) == int32_code)
        << "slot_map must be int32";
    slot_map_ptr = static_cast<const int32_t*>(slot_map.value().data_ptr());
    slot_map_size = slot_map.value().size(0);
  }

  ffi::CUDADeviceGuard device_guard(dev_id);
  auto stream = get_stream(indices.device());
  auto* state_ptr = static_cast<TieredPartitionState*>(state_buf.data_ptr());
  auto* hk_ptr = static_cast<uint64_t*>(hash_keys.data_ptr());
  auto* hv_ptr = static_cast<uint64_t*>(hash_vals.data_ptr());

  TieredSparseMLAResetKernel<<<1, 256, 0, stream>>>(state_ptr, hk_ptr, hv_ptr, hash_capacity);
  if (num_tokens > 0 && topk > 0) {
    TieredSparseMLAPartitionKernel<512><<<num_tokens, 512, 0, stream>>>(
        static_cast<const int32_t*>(indices.data_ptr()), indices.stride(0), topk_len_ptr,
        slot_map_ptr, slot_map_size, num_tokens, topk, n_hbm, n_host, max_miss_topk,
        max_unique_misses, hash_capacity - 1u, hk_ptr, hv_ptr, state_ptr,
        static_cast<int32_t*>(hit_indices.data_ptr()),
        static_cast<int32_t*>(hit_topk_length.data_ptr()),
        static_cast<int32_t*>(miss_staging_indices.data_ptr()),
        static_cast<int32_t*>(miss_topk_length.data_ptr()),
        static_cast<int32_t*>(unique_host_rows.data_ptr()));
  }
  cudaError_t err = cudaGetLastError();
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "tiered_sparse_mla_partition failed: " << cudaGetErrorString(err);
}

void tiered_sparse_mla_uva_gather(TensorView host_kv_cache, int64_t host_row_stride_bytes,
                                  TensorView staging_kv_cache, int64_t staging_row_stride_bytes,
                                  int64_t row_bytes, TensorView unique_host_rows,
                                  TensorView state_buf, int64_t num_io_ctas) {
  CHECK_CUDA(staging_kv_cache);
  CHECK_CUDA(unique_host_rows);
  CHECK_CUDA(state_buf);
  const int32_t dev_id = staging_kv_cache.device().device_id;
  TVM_FFI_ICHECK_EQ(unique_host_rows.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(state_buf.device().device_id, dev_id);

  CHECK_DIM(1, unique_host_rows);
  CHECK_DIM(1, state_buf);
  CHECK_CONTIGUOUS(staging_kv_cache);
  CHECK_CONTIGUOUS(unique_host_rows);
  CHECK_CONTIGUOUS(state_buf);
  TVM_FFI_ICHECK(encode_dlpack_dtype(host_kv_cache.dtype()) == uint8_code)
      << "host_kv_cache must be uint8";
  TVM_FFI_ICHECK(encode_dlpack_dtype(staging_kv_cache.dtype()) == uint8_code)
      << "staging_kv_cache must be uint8";
  TVM_FFI_ICHECK(encode_dlpack_dtype(unique_host_rows.dtype()) == int32_code)
      << "unique_host_rows must be int32";
  TVM_FFI_ICHECK(encode_dlpack_dtype(state_buf.dtype()) == int32_code) << "state_buf must be int32";
  TVM_FFI_ICHECK_GE(state_buf.size(0), 4);
  TVM_FFI_ICHECK(host_kv_cache.device().device_type == kDLCPU ||
                 host_kv_cache.device().device_type == kDLCUDAHost)
      << "host_kv_cache must reside on pinned host memory";

  TVM_FFI_ICHECK(row_bytes > 0 && row_bytes <= INT32_MAX) << "invalid row_bytes";
  TVM_FFI_ICHECK_GE(host_row_stride_bytes, row_bytes);
  TVM_FFI_ICHECK_GE(staging_row_stride_bytes, row_bytes);
  TVM_FFI_ICHECK(unique_host_rows.size(0) > 0 && unique_host_rows.size(0) <= INT32_MAX);

  if (host_kv_cache.size(0) == 0) {
    return;
  }

  const int32_t max_unique_misses = static_cast<int32_t>(unique_host_rows.size(0));
  int64_t staging_total_bytes = 1;
  for (int d = 0; d < staging_kv_cache.ndim(); ++d) {
    staging_total_bytes *= staging_kv_cache.size(d);
  }
  const int64_t required_staging_bytes =
      static_cast<int64_t>(max_unique_misses - 1) * staging_row_stride_bytes + row_bytes;
  TVM_FFI_ICHECK_GE(staging_total_bytes, required_staging_bytes)
      << "staging_kv_cache byte capacity is smaller than max_unique_misses * staging_row_stride";

  ffi::CUDADeviceGuard device_guard(dev_id);
  auto stream = get_stream(staging_kv_cache.device());

  void* host_dev_void = nullptr;
  cudaError_t ptr_err =
      cudaHostGetDevicePointer(&host_dev_void, host_kv_cache.data_ptr(), /*flags=*/0);
  TVM_FFI_ICHECK(ptr_err == cudaSuccess)
      << "host_kv_cache must be page-locked (pin_memory=True) for UVA gather: "
      << cudaGetErrorString(ptr_err);

  const int32_t grid_ctas = static_cast<int32_t>(num_io_ctas > 0 ? num_io_ctas : 24);

  TieredSparseMLAUvaGatherKernel<<<grid_ctas, 256, 0, stream>>>(
      static_cast<const char*>(host_dev_void), host_row_stride_bytes,
      static_cast<char*>(staging_kv_cache.data_ptr()), staging_row_stride_bytes,
      static_cast<int32_t>(row_bytes), static_cast<const int32_t*>(unique_host_rows.data_ptr()),
      static_cast<const TieredPartitionState*>(state_buf.data_ptr()), max_unique_misses);

  cudaError_t err = cudaGetLastError();
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "tiered_sparse_mla_uva_gather failed: " << cudaGetErrorString(err);
}

void tiered_sparse_mla_lse_combine(TensorView out_hit, TensorView lse_hit, TensorView out_miss,
                                   TensorView lse_miss, TensorView hit_topk_length,
                                   TensorView miss_topk_length, Optional<TensorView> attn_sink,
                                   TensorView output, Optional<TensorView> out_lse,
                                   double lse_scale) {
  CHECK_CUDA(out_hit);
  CHECK_CUDA(lse_hit);
  CHECK_CUDA(out_miss);
  CHECK_CUDA(lse_miss);
  CHECK_CUDA(hit_topk_length);
  CHECK_CUDA(miss_topk_length);
  CHECK_CUDA(output);

  const int32_t dev_id = output.device().device_id;
  TVM_FFI_ICHECK_EQ(out_hit.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(lse_hit.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(out_miss.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(lse_miss.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(hit_topk_length.device().device_id, dev_id);
  TVM_FFI_ICHECK_EQ(miss_topk_length.device().device_id, dev_id);

  CHECK_DIM(3, out_hit);
  CHECK_DIM(2, lse_hit);
  CHECK_DIM(3, out_miss);
  CHECK_DIM(2, lse_miss);
  CHECK_DIM(1, hit_topk_length);
  CHECK_DIM(1, miss_topk_length);
  CHECK_DIM(3, output);

  TVM_FFI_ICHECK(encode_dlpack_dtype(out_hit.dtype()) == bfloat16_code) << "out_hit must be bf16";
  TVM_FFI_ICHECK(encode_dlpack_dtype(out_miss.dtype()) == bfloat16_code) << "out_miss must be bf16";
  TVM_FFI_ICHECK(encode_dlpack_dtype(output.dtype()) == bfloat16_code) << "output must be bf16";
  TVM_FFI_ICHECK(encode_dlpack_dtype(lse_hit.dtype()) == float32_code) << "lse_hit must be fp32";
  TVM_FFI_ICHECK(encode_dlpack_dtype(lse_miss.dtype()) == float32_code) << "lse_miss must be fp32";
  TVM_FFI_ICHECK(encode_dlpack_dtype(hit_topk_length.dtype()) == int32_code)
      << "hit_topk_length must be int32";
  TVM_FFI_ICHECK(encode_dlpack_dtype(miss_topk_length.dtype()) == int32_code)
      << "miss_topk_length must be int32";

  CHECK_CONTIGUOUS(hit_topk_length);
  CHECK_CONTIGUOUS(miss_topk_length);
  TVM_FFI_ICHECK_EQ(out_hit.stride(2), 1);
  TVM_FFI_ICHECK_EQ(out_miss.stride(2), 1);
  TVM_FFI_ICHECK_EQ(output.stride(2), 1);
  TVM_FFI_ICHECK_EQ(lse_hit.stride(1), 1);
  TVM_FFI_ICHECK_EQ(lse_miss.stride(1), 1);

  const int32_t num_tokens = static_cast<int32_t>(output.size(0));
  const int32_t num_heads = static_cast<int32_t>(output.size(1));
  const int32_t d_v = static_cast<int32_t>(output.size(2));

  TVM_FFI_ICHECK_EQ(out_hit.size(0), num_tokens);
  TVM_FFI_ICHECK_EQ(out_hit.size(1), num_heads);
  TVM_FFI_ICHECK_EQ(out_hit.size(2), d_v);
  TVM_FFI_ICHECK_EQ(out_miss.size(0), num_tokens);
  TVM_FFI_ICHECK_EQ(out_miss.size(1), num_heads);
  TVM_FFI_ICHECK_EQ(out_miss.size(2), d_v);
  TVM_FFI_ICHECK_EQ(lse_hit.size(0), num_tokens);
  TVM_FFI_ICHECK_EQ(lse_hit.size(1), num_heads);
  TVM_FFI_ICHECK_EQ(lse_miss.size(0), num_tokens);
  TVM_FFI_ICHECK_EQ(lse_miss.size(1), num_heads);
  TVM_FFI_ICHECK_EQ(hit_topk_length.size(0), num_tokens);
  TVM_FFI_ICHECK_EQ(miss_topk_length.size(0), num_tokens);

  const float* sink_ptr = nullptr;
  if (attn_sink.has_value()) {
    CHECK_CUDA(attn_sink.value());
    TVM_FFI_ICHECK_EQ(attn_sink.value().device().device_id, dev_id);
    CHECK_DIM(1, attn_sink.value());
    CHECK_CONTIGUOUS(attn_sink.value());
    TVM_FFI_ICHECK(encode_dlpack_dtype(attn_sink.value().dtype()) == float32_code)
        << "attn_sink must be float32";
    TVM_FFI_ICHECK_EQ(attn_sink.value().size(0), num_heads);
    sink_ptr = static_cast<const float*>(attn_sink.value().data_ptr());
  }

  float* out_lse_ptr = nullptr;
  int64_t out_lse_stride_t = 0;
  if (out_lse.has_value()) {
    CHECK_CUDA(out_lse.value());
    TVM_FFI_ICHECK_EQ(out_lse.value().device().device_id, dev_id);
    CHECK_DIM(2, out_lse.value());
    TVM_FFI_ICHECK(encode_dlpack_dtype(out_lse.value().dtype()) == float32_code)
        << "out_lse must be float32";
    TVM_FFI_ICHECK_EQ(out_lse.value().size(0), num_tokens);
    TVM_FFI_ICHECK_EQ(out_lse.value().size(1), num_heads);
    TVM_FFI_ICHECK_EQ(out_lse.value().stride(1), 1);
    out_lse_ptr = static_cast<float*>(out_lse.value().data_ptr());
    out_lse_stride_t = out_lse.value().stride(0);
  }

  if (num_tokens == 0 || num_heads == 0) {
    return;
  }

  ffi::CUDADeviceGuard device_guard(dev_id);
  auto stream = get_stream(output.device());

  constexpr int kWarpsPerBlock = 4;
  dim3 grid(num_tokens, (num_heads + kWarpsPerBlock - 1) / kWarpsPerBlock);
  dim3 block(kWarpsPerBlock * 32);

  TieredSparseMLALseCombineKernel<<<grid, block, 0, stream>>>(
      static_cast<const nv_bfloat16*>(out_hit.data_ptr()), out_hit.stride(0), out_hit.stride(1),
      static_cast<const float*>(lse_hit.data_ptr()), lse_hit.stride(0),
      static_cast<const nv_bfloat16*>(out_miss.data_ptr()), out_miss.stride(0), out_miss.stride(1),
      static_cast<const float*>(lse_miss.data_ptr()), lse_miss.stride(0),
      static_cast<const int32_t*>(hit_topk_length.data_ptr()),
      static_cast<const int32_t*>(miss_topk_length.data_ptr()), sink_ptr,
      static_cast<nv_bfloat16*>(output.data_ptr()), output.stride(0), output.stride(1), out_lse_ptr,
      out_lse_stride_t, static_cast<float>(lse_scale), num_tokens, num_heads, d_v);

  cudaError_t err = cudaGetLastError();
  TVM_FFI_ICHECK(err == cudaSuccess)
      << "tiered_sparse_mla_lse_combine failed: " << cudaGetErrorString(err);
}
