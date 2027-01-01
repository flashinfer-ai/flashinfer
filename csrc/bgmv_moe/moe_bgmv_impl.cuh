#pragma once

/*
 * Multi-LoRA MoE BGMV CUDA Kernel Implementation.
 *
 * Two kernels:
 *   1. Shrink: y[slice, pair, rank] += x[token] @ lora_a[expert, lora_id]
 *      - Compute-bound, uses async pipeline, RANK_TILE tiling, multi-pair blocking
 *   2. Expand: y[token, feat] += shrink_out[pair, rank] @ lora_b[expert, lora_id] * topk_weight
 *      - Memory-bound, uses warp-level reduction
 *
 * Grid (shrink): (ceil(num_pairs/PPB), ceil(feat_out/RANK_TILE), num_slices)
 * Grid (expand): (num_pairs, feat_out/(ty*tz), num_slices)
 *
 * Copyright (c) 2025 by FlashInfer team.
 * Licensed under the Apache License, Version 2.0.
 */

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <cuda/pipeline>
#include <flashinfer/vec_dtypes.cuh>

#include "kernel_config.h"

using namespace flashinfer;

namespace cg = cooperative_groups;

// ============================================================
// MoE BGMV Shrink Sliced Kernel
//
// Optimizations:
//   1. RANK_TILE tiling — reuse X tile across RANK_TILE weight rows
//   2. Multi-pair — PPB pairs per block (PPB=4 decode, PPB=1 prefill)
//   3. Deep pipeline — NUM_STAGES async pipeline stages (3 decode, 2 prefill)
//
// Uses dynamic shared memory so that large configurations compile for all archs.
// The host wrapper calls cudaFuncSetAttribute on sm_80+ to raise the limit.
// ============================================================
template <int feat_in, int feat_out, int RANK_TILE, int PAIRS_PER_BLOCK, int NUM_STAGES,
          size_t vec_size, size_t X_copy_size, size_t W_copy_size, int tx, int ty, typename in_T,
          typename out_T, typename W_T, bool PER_PAIR_INPUT = false>
__global__ void moe_bgmv_shrink_sliced_kernel(
    out_T* __restrict__ Y, const in_T* __restrict__ X, W_T** __restrict__ w_ptr,
    const int64_t* __restrict__ sorted_token_ids, const int64_t* __restrict__ expert_ids,
    const int64_t* __restrict__ lora_indices, int64_t num_pairs, int64_t num_experts,
    int64_t num_tokens, int64_t lora_stride, float scale) {
  const int slice_id = blockIdx.z;
  const int pair_block_idx = blockIdx.x;
  const int rank_tile_idx = blockIdx.y;
  const int j0 = rank_tile_idx * RANK_TILE;
  const int p0 = pair_block_idx * PAIRS_PER_BLOCK;

  auto block = cg::this_thread_block();
  constexpr size_t tile_size = tx * ty * vec_size;
  constexpr size_t num_tiles = (feat_in + tile_size - 1) / tile_size;

  // Per-pair metadata
  const in_T* X_tok[PAIRS_PER_BLOCK];
  const W_T* W_base[PAIRS_PER_BLOCK];
  bool pair_valid[PAIRS_PER_BLOCK];

#pragma unroll
  for (int pp = 0; pp < PAIRS_PER_BLOCK; ++pp) {
    const int pair_idx = p0 + pp;
    if (pair_idx < num_pairs) {
      const int64_t token_idx = sorted_token_ids[pair_idx];
      if (token_idx >= 0 && token_idx < num_tokens) {
        const int64_t eid = expert_ids[pair_idx];
        const int64_t lid = lora_indices[token_idx];
        if (lid >= 0) {
          // PER_PAIR_INPUT: input row = pair (FC2 activation) vs token (FC1).
          const int64_t in_row = PER_PAIR_INPUT ? static_cast<int64_t>(pair_idx) : token_idx;
          X_tok[pp] = X + in_row * feat_in;
          W_base[pp] = w_ptr[slice_id * num_experts + eid] + lid * lora_stride + j0 * feat_in;
          pair_valid[pp] = true;
          continue;
        }
      }
    }
    X_tok[pp] = nullptr;
    W_base[pp] = nullptr;
    pair_valid[pp] = false;
  }

  bool any_valid = false;
#pragma unroll
  for (int pp = 0; pp < PAIRS_PER_BLOCK; ++pp) any_valid |= pair_valid[pp];
  if (!any_valid) return;

  // Dynamic shared memory layout
  extern __shared__ char smem[];
  constexpr size_t x_elems = NUM_STAGES * PAIRS_PER_BLOCK * tile_size;
  constexpr size_t w_elems = NUM_STAGES * PAIRS_PER_BLOCK * RANK_TILE * tile_size;
  in_T* X_shared = reinterpret_cast<in_T*>(smem);
  W_T* W_shared = reinterpret_cast<W_T*>(smem + x_elems * sizeof(in_T));
  float* y_warpwise =
      reinterpret_cast<float*>(smem + x_elems * sizeof(in_T) + w_elems * sizeof(W_T));

  auto pipe = cuda::make_pipeline();
  const size_t toff = (threadIdx.y * tx + threadIdx.x) * vec_size;

  float y_acc[PAIRS_PER_BLOCK][RANK_TILE];
#pragma unroll
  for (int pp = 0; pp < PAIRS_PER_BLOCK; ++pp)
#pragma unroll
    for (int r = 0; r < RANK_TILE; ++r) y_acc[pp][r] = 0.f;

  vec_t<in_T, vec_size> x_vec;
  vec_t<W_T, vec_size> w_vec;

  // Prologue: fill pipeline
  constexpr size_t pro = (num_tiles < NUM_STAGES) ? num_tiles : NUM_STAGES;
#pragma unroll
  for (size_t t = 0; t < pro; ++t) {
    const size_t s = t % NUM_STAGES;
    const size_t tb = t * tile_size;
    pipe.producer_acquire();
#pragma unroll
    for (int pp = 0; pp < PAIRS_PER_BLOCK; ++pp) {
      if (pair_valid[pp] && tb + toff < feat_in) {
        cuda::memcpy_async(X_shared + (s * PAIRS_PER_BLOCK + pp) * tile_size + toff,
                           X_tok[pp] + tb + toff, cuda::aligned_size_t<X_copy_size>(X_copy_size),
                           pipe);
#pragma unroll
        for (int r = 0; r < RANK_TILE; ++r)
          if (j0 + r < feat_out)
            cuda::memcpy_async(
                W_shared + ((s * PAIRS_PER_BLOCK + pp) * RANK_TILE + r) * tile_size + toff,
                W_base[pp] + r * feat_in + tb + toff,
                cuda::aligned_size_t<W_copy_size>(W_copy_size), pipe);
      }
    }
    pipe.producer_commit();
  }

  // Main loop
  for (size_t t = pro; t < num_tiles; ++t) {
    const size_t cs = (t - pro) % NUM_STAGES;
    pipe.consumer_wait();
    block.sync();
#pragma unroll
    for (int pp = 0; pp < PAIRS_PER_BLOCK; ++pp) {
      if (!pair_valid[pp]) continue;
      x_vec.load(X_shared + (cs * PAIRS_PER_BLOCK + pp) * tile_size + toff);
#pragma unroll
      for (int r = 0; r < RANK_TILE; ++r) {
        if (j0 + r < feat_out) {
          w_vec.load(W_shared + ((cs * PAIRS_PER_BLOCK + pp) * RANK_TILE + r) * tile_size + toff);
          float sum = 0.f;
#pragma unroll
          for (size_t i = 0; i < vec_size; ++i) sum += float(w_vec[i]) * float(x_vec[i]) * scale;
#pragma unroll
          for (size_t off = tx / 2; off > 0; off /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, off);
          if (threadIdx.x == 0) y_warpwise[pp * RANK_TILE * ty + r * ty + threadIdx.y] = sum;
        }
      }
    }
    block.sync();
#pragma unroll
    for (int pp = 0; pp < PAIRS_PER_BLOCK; ++pp) {
      if (!pair_valid[pp]) continue;
#pragma unroll
      for (int r = 0; r < RANK_TILE; ++r)
        if (j0 + r < feat_out) {
          float v = 0.f;
          for (int w = 0; w < ty; ++w) v += y_warpwise[pp * RANK_TILE * ty + r * ty + w];
          y_acc[pp][r] += v;
        }
    }
    block.sync();
    pipe.consumer_release();

    // Load next tile
    const size_t ls = t % NUM_STAGES;
    const size_t tb = t * tile_size;
    pipe.producer_acquire();
#pragma unroll
    for (int pp = 0; pp < PAIRS_PER_BLOCK; ++pp) {
      if (pair_valid[pp] && tb + toff < feat_in) {
        cuda::memcpy_async(X_shared + (ls * PAIRS_PER_BLOCK + pp) * tile_size + toff,
                           X_tok[pp] + tb + toff, cuda::aligned_size_t<X_copy_size>(X_copy_size),
                           pipe);
#pragma unroll
        for (int r = 0; r < RANK_TILE; ++r)
          if (j0 + r < feat_out)
            cuda::memcpy_async(
                W_shared + ((ls * PAIRS_PER_BLOCK + pp) * RANK_TILE + r) * tile_size + toff,
                W_base[pp] + r * feat_in + tb + toff,
                cuda::aligned_size_t<W_copy_size>(W_copy_size), pipe);
      }
    }
    pipe.producer_commit();
  }

  // Epilogue: drain remaining pipeline stages
  for (size_t t = (num_tiles > pro ? num_tiles - pro : 0); t < num_tiles; ++t) {
    const size_t cs = t % NUM_STAGES;
    const size_t ts = t * tile_size;
    pipe.consumer_wait();
    block.sync();
#pragma unroll
    for (int pp = 0; pp < PAIRS_PER_BLOCK; ++pp) {
      if (!pair_valid[pp]) continue;
      x_vec.load(X_shared + (cs * PAIRS_PER_BLOCK + pp) * tile_size + toff);
#pragma unroll
      for (int r = 0; r < RANK_TILE; ++r) {
        if (j0 + r < feat_out) {
          w_vec.load(W_shared + ((cs * PAIRS_PER_BLOCK + pp) * RANK_TILE + r) * tile_size + toff);
          float sum = 0.f;
#pragma unroll
          for (size_t i = 0; i < vec_size; ++i) sum += float(w_vec[i]) * float(x_vec[i]) * scale;
#pragma unroll
          for (size_t off = tx / 2; off > 0; off /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, off);
          if (threadIdx.x == 0) {
            if (t == num_tiles - 1) sum = (ts + threadIdx.y * tx * vec_size < feat_in) ? sum : 0.f;
            y_warpwise[pp * RANK_TILE * ty + r * ty + threadIdx.y] = sum;
          }
        }
      }
    }
    block.sync();
#pragma unroll
    for (int pp = 0; pp < PAIRS_PER_BLOCK; ++pp) {
      if (!pair_valid[pp]) continue;
#pragma unroll
      for (int r = 0; r < RANK_TILE; ++r)
        if (j0 + r < feat_out) {
          float v = 0.f;
          for (int w = 0; w < ty; ++w) v += y_warpwise[pp * RANK_TILE * ty + r * ty + w];
          y_acc[pp][r] += v;
        }
    }
    block.sync();
    pipe.consumer_release();
  }

  // Write results
  if (block.thread_rank() == 0) {
#pragma unroll
    for (int pp = 0; pp < PAIRS_PER_BLOCK; ++pp) {
      if (!pair_valid[pp]) continue;
#pragma unroll
      for (int r = 0; r < RANK_TILE; ++r)
        if (j0 + r < feat_out)
          Y[slice_id * num_pairs * feat_out + (p0 + pp) * feat_out + j0 + r] +=
              static_cast<out_T>(y_acc[pp][r]);
    }
  }
}

// ============================================================
// MoE BGMV Shrink Direct Kernel (decode fast-path)
//
// One CTA per (pair, rank, slice): block of NTHREADS strides the full feat_in
// contraction with 128-bit vectorized loads (vec_t), then a warp+block reduction
// writes the single output element. Fuses the contraction with scale+cast and
// uses no shared-memory staging / async pipeline.
//
// Rationale: in the decode regime (num_pairs small), the pipelined sliced kernel
// launches only ceil(num_pairs/PPB)*ceil(feat_out/RANK_TILE) blocks -> a few SMs
// active, launch-starved. Mapping one block per output element raises resident
// blocks ~feat_out-fold and removes the smem-staging overhead, which dominates
// when there is no inter-pair reuse to amortize it. Dtype/accumulation preserved
// (fp32 accumulate, out_T cast). Prefill keeps the pipelined kernel unchanged.
// ============================================================
template <int feat_in, int feat_out, int NTHREADS, size_t vec_size, typename in_T, typename out_T,
          typename W_T>
__global__ void moe_bgmv_shrink_direct_kernel(
    out_T* __restrict__ Y, const in_T* __restrict__ X, W_T** __restrict__ w_ptr,
    const int64_t* __restrict__ sorted_token_ids, const int64_t* __restrict__ expert_ids,
    const int64_t* __restrict__ lora_indices, int64_t num_pairs, int64_t num_experts,
    int64_t num_tokens, int64_t lora_stride, float scale) {
  const int slice_id = blockIdx.z;
  const int pair = blockIdx.x;
  const int r = blockIdx.y;  // rank index in [0, feat_out)
  const int tid = threadIdx.x;

  const int64_t token_idx = sorted_token_ids[pair];
  bool valid = (token_idx >= 0 && token_idx < num_tokens);
  int64_t lid = -1, eid = 0;
  if (valid) {
    lid = lora_indices[token_idx];
    valid = (lid >= 0);
    if (valid) eid = expert_ids[pair];
  }
  if (!valid) return;  // leave the (pre-zeroed / accumulated) output element untouched

  const W_T* Wrow = w_ptr[slice_id * num_experts + eid] + lid * lora_stride + (int64_t)r * feat_in;
  const in_T* Xrow = X + token_idx * (int64_t)feat_in;

  constexpr int NVEC = feat_in / vec_size;
  float acc = 0.f;
  vec_t<in_T, vec_size> xv;
  vec_t<W_T, vec_size> wv;
  for (int i = tid; i < NVEC; i += NTHREADS) {
    xv.load(Xrow + i * vec_size);
    wv.load(Wrow + i * vec_size);
#pragma unroll
    for (int j = 0; j < (int)vec_size; ++j) acc += float(xv[j]) * float(wv[j]);
  }
  // scalar tail — only emitted when feat_in is not a multiple of vec_size. All compiled
  // `wide` values are multiples of 8 (== vec_size), so this is dropped at compile time and
  // the hot loop above is purely 128-bit vectorized (verified in SASS / ncu sectors-per-req).
  if constexpr (feat_in % vec_size != 0) {
    for (int i = NVEC * vec_size + tid; i < feat_in; i += NTHREADS)
      acc += float(Xrow[i]) * float(Wrow[i]);
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  static_assert(NTHREADS % 32 == 0, "moe_bgmv_shrink_direct_kernel requires full warps");
  __shared__ float warp_sum[NTHREADS / 32];
  if ((tid & 31) == 0) warp_sum[tid >> 5] = acc;
  __syncthreads();
  if (tid == 0) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < NTHREADS / 32; ++i) s += warp_sum[i];
    Y[slice_id * num_pairs * feat_out + (int64_t)pair * feat_out + r] +=
        static_cast<out_T>(s * scale);
  }
}

// ============================================================
// MoE BGMV Expand Sliced Kernel
// ============================================================
// FINALIZE=true: combine a token's experts (output row = token, *topk_w, atomicAdd).
// FINALIZE=false: per-pair, unweighted plain store (output row = pair). Both early-return
// skipped pairs into a caller-pre-zeroed Y; only the final write differs (if constexpr).
template <int feat_in, int feat_out, size_t vec_size, int tx, int ty, int tz, typename in_T,
          typename W_T, bool FINALIZE = true>
__global__ void moe_bgmv_expand_sliced_kernel(
    float* __restrict__ Y, const in_T* __restrict__ X, W_T** __restrict__ w_ptr,
    const int64_t* __restrict__ sorted_token_ids, const int64_t* __restrict__ expert_ids,
    const int64_t* __restrict__ lora_indices, const float* __restrict__ topk_weights,
    const int64_t* __restrict__ slice_start_loc, int64_t num_pairs, int64_t num_experts,
    int64_t total_feat_out, int32_t current_feat_out, int64_t num_tokens, int64_t lora_stride,
    float scale) {
  size_t pair_idx = blockIdx.x;
  size_t tile_idx = blockIdx.y;
  int64_t token_idx = sorted_token_ids[pair_idx];
  if (token_idx < 0 || token_idx >= num_tokens) return;
  int64_t lora_id = lora_indices[token_idx];
  if (lora_id < 0) return;
  int slice_id = blockIdx.z;
  int64_t expert_id = expert_ids[pair_idx];
  int64_t col_offset = slice_start_loc[slice_id];
  const W_T* W = w_ptr[slice_id * num_experts + expert_id] + lora_id * lora_stride;
  auto block = cg::this_thread_block();
  vec_t<in_T, vec_size> x_vec;
  x_vec.load(X + slice_id * num_pairs * feat_in + pair_idx * feat_in + threadIdx.x * vec_size);
  vec_t<W_T, vec_size> w_vec;
  w_vec.load(W + (tile_idx * tz * ty) * feat_in + block.thread_rank() * vec_size);
  float sum = 0.f;
#pragma unroll
  for (size_t i = 0; i < vec_size; ++i) sum += float(w_vec[i]) * float(x_vec[i]) * scale;
  cg::thread_block_tile<tx> g = cg::tiled_partition<tx>(block);
#pragma unroll
  for (size_t offset = tx / 2; offset > 0; offset /= 2) sum += g.shfl_down(sum, offset);
  sum = g.shfl(sum, 0);
  if (threadIdx.x == 0) {
    int out_col = col_offset + tile_idx * (tz * ty) + threadIdx.z * ty + threadIdx.y;
    if constexpr (FINALIZE) {
      float topk_w = topk_weights[pair_idx];
      atomicAdd(Y + token_idx * total_feat_out + out_col, sum * topk_w);
    } else {
      Y[pair_idx * total_feat_out + out_col] = sum;
    }
  }
}

// ============================================================
// Host-side dispatch: Shrink
// ============================================================

// Default for PER_PAIR_INPUT lives on the forward declaration in moe_bgmv_config.h.
template <int feat_in, int feat_out, typename in_T, typename out_T, typename W_T,
          bool PER_PAIR_INPUT>
void moe_bgmv_shrink_sliced(out_T* __restrict__ Y, const in_T* __restrict__ X,
                            W_T** __restrict__ w_ptr, const int64_t* sorted_token_ids,
                            const int64_t* expert_ids, const int64_t* lora_indices,
                            int64_t num_pairs, int64_t num_slices, int64_t num_experts,
                            int64_t num_tokens, int64_t lora_stride, float scale,
                            cudaStream_t stream) {
  constexpr int cfg_tx = MoeShrinkKernelConfig::tx;
  constexpr int cfg_ty = MoeShrinkKernelConfig::ty;
  constexpr int RT = MoeShrinkKernelConfig::rank_tile;
  constexpr int gy = (feat_out + RT - 1) / RT;
  constexpr size_t fvs = MoeShrinkKernelConfig::vec_size;

  // Runtime: detect sm_90+ and query the device's opt-in dynamic shared-memory limit.
  int dev = 0;
  cudaGetDevice(&dev);
  int sm_major = 0;
  cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, dev);
  int max_smem_optin = 0;
  cudaDeviceGetAttribute(&max_smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  const bool extended = (sm_major >= 9);
  const bool decode = (num_pairs <= MoeShrinkKernelConfig::decode_threshold);

  // Decode fast-path: one block per (pair, rank, slice) with vectorized contraction.
  // All compiled `wide` (feat_in) values are multiples of 8, so 128-bit loads apply.
  // Gated on `extended` (sm_90+): the fast-path is only measured/tuned on Hopper+, and the
  // baseline decode tuning is likewise gated on `extended`. On sm_80 and below we keep the
  // proven pipelined sliced kernel rather than silently rerouting an unbenchmarked path.
  // FC2 LoRA supplies one input per pair (PER_PAIR_INPUT=true); the direct kernel reads one
  // input per token, so that mode must keep the pipelined kernel below.
  if (extended && decode) {
    constexpr int FUSED_NT = 128;
    constexpr size_t FUSED_VEC = 8;
    if constexpr (!PER_PAIR_INPUT && feat_in % FUSED_VEC == 0) {
      dim3 gfused((int)num_pairs, feat_out, (int)num_slices);
      moe_bgmv_shrink_direct_kernel<feat_in, feat_out, FUSED_NT, FUSED_VEC, in_T, out_T, W_T>
          <<<gfused, FUSED_NT, 0, stream>>>(Y, X, w_ptr, sorted_token_ids, expert_ids, lora_indices,
                                            num_pairs, num_experts, num_tokens, lora_stride, scale);
      return;
    }
  }

#define SHRINK_SLICED_SHMEM(PPB, NSTG, VS)                                           \
  (static_cast<size_t>((NSTG)) * (PPB) * cfg_tx * cfg_ty * (VS) * sizeof(in_T) +     \
   static_cast<size_t>((NSTG)) * (PPB) * RT * cfg_tx * cfg_ty * (VS) * sizeof(W_T) + \
   static_cast<size_t>((PPB)) * RT * cfg_ty * sizeof(float))

#define LAUNCH(PPB, NSTG, VS)                                                                  \
  do {                                                                                         \
    constexpr size_t shmem = SHRINK_SLICED_SHMEM((PPB), (NSTG), (VS));                         \
    auto kfn = &moe_bgmv_shrink_sliced_kernel<feat_in, feat_out, RT, (PPB), (NSTG), (VS),      \
                                              (VS) * sizeof(in_T), (VS) * sizeof(W_T), cfg_tx, \
                                              cfg_ty, in_T, out_T, W_T, PER_PAIR_INPUT>;       \
    if constexpr (shmem > 48 * 1024) {                                                         \
      const cudaError_t attr_err = cudaFuncSetAttribute(                                       \
          kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shmem));          \
      if (attr_err != cudaSuccess) return;                                                     \
    }                                                                                          \
    dim3 g((int)((num_pairs + (PPB) - 1) / (PPB)), gy, num_slices);                            \
    kfn<<<g, dim3(cfg_tx, cfg_ty), shmem, stream>>>(Y, X, w_ptr, sorted_token_ids, expert_ids, \
                                                    lora_indices, num_pairs, num_experts,      \
                                                    num_tokens, lora_stride, scale);           \
  } while (0)

#define DISPATCH(VS)                                                              \
  do {                                                                            \
    constexpr int PPB_DEC = MoeShrinkKernelConfig::pairs_per_block_decode;        \
    constexpr int NSTG_EXT = MoeShrinkKernelConfig::num_stages_extended;          \
    constexpr int PPB_PRE = MoeShrinkKernelConfig::pairs_per_block_prefill;       \
    constexpr int NSTG_DEF = MoeShrinkKernelConfig::num_stages_default;           \
    constexpr size_t decode_shmem = SHRINK_SLICED_SHMEM(PPB_DEC, NSTG_EXT, (VS)); \
    if (extended && decode && max_smem_optin > 0 &&                               \
        decode_shmem <= static_cast<size_t>(max_smem_optin)) {                    \
      LAUNCH(PPB_DEC, NSTG_EXT, VS);                                              \
    } else {                                                                      \
      LAUNCH(PPB_PRE, NSTG_DEF, VS);                                              \
    }                                                                             \
  } while (0)

  if constexpr (feat_in % (fvs * cfg_tx) == 0) {
    DISPATCH(fvs);
  } else if constexpr (feat_in % (fvs / 2 * cfg_tx) == 0) {
    DISPATCH(fvs / 2);
  } else if constexpr (feat_in % (fvs / 4 * cfg_tx) == 0) {
    DISPATCH(fvs / 4);
  } else if constexpr (feat_in % cfg_tx == 0) {
    DISPATCH(1);
  }

#undef DISPATCH
#undef LAUNCH
#undef SHRINK_SLICED_SHMEM
}

// ============================================================
// MoE BGMV Expand Kernel: coalesced 128-bit W loads.
//
// Each thread loads a contiguous 128-bit (uint4 = 8xbf16) chunk of W per pass, so a warp reads
// fully-coalesced; PASSES independent loads overlap memory latency. Partial dot products are
// reduced across the FEAT_IN/8 lanes of a column group, then atomic-added (one add per output
// column per pair). fp32 accumulate; no shared-memory W staging.
// ============================================================
// __launch_bounds__(BLK, 4): min 4 blocks/SM (not 8). At BLK=256, requiring 8 blocks/SM caps the
// compiler at 32 regs/thread (256*8 = 2048 = max threads/SM), which spills to local memory at
// FEAT_IN=64 (uint4 raw[PASSES] alone is 32 regs) — measured 84 B spill and ~1.5x slower. This
// kernel is bandwidth-bound, so 4 blocks/SM (64 regs) is ample occupancy and spill-free.
template <int FEAT_IN, int FEAT_OUT, int BLK, int COLS_PER_BLOCK, typename in_T, typename W_T>
__global__ void __launch_bounds__(BLK, 4) moe_bgmv_expand_opt_kernel(
    float* __restrict__ Y, const in_T* __restrict__ X, W_T** __restrict__ w_ptr,
    const int64_t* __restrict__ sorted_token_ids, const int64_t* __restrict__ expert_ids,
    const int64_t* __restrict__ lora_indices, const float* __restrict__ topk_weights,
    const int64_t* __restrict__ slice_start_loc, int64_t num_pairs, int64_t num_experts,
    int64_t total_feat_out, int64_t num_tokens, int64_t lora_stride, float scale) {
  constexpr int KVEC = 8;  // 8 bf16 = 128-bit
  static_assert(sizeof(W_T) == 2, "moe_bgmv_expand_opt_kernel requires 16-bit weights");
  constexpr int KGROUPS = FEAT_IN / KVEC;  // K-slices per column (rank/8)
  constexpr int PASSES = COLS_PER_BLOCK / (BLK / KGROUPS);
  // Shape invariants the reduction layout relies on (dispatcher only advertises FEAT_IN % 8 == 0).
  // A future rank whose KGROUPS is not a power of two, or that does not tile BLK / COLS_PER_BLOCK
  // evenly, would silently mis-reduce columns; fail fast at compile time instead.
  static_assert(FEAT_IN % KVEC == 0, "moe_bgmv_expand_opt_kernel requires FEAT_IN % 8 == 0");
  static_assert((KGROUPS & (KGROUPS - 1)) == 0,
                "moe_bgmv_expand_opt_kernel requires power-of-two KGROUPS");
  static_assert(BLK % KGROUPS == 0,
                "moe_bgmv_expand_opt_kernel requires BLK to be divisible by KGROUPS");
  static_assert(COLS_PER_BLOCK % (BLK / KGROUPS) == 0,
                "moe_bgmv_expand_opt_kernel requires an integral number of passes");
  const int pair_idx = blockIdx.x;
  const int64_t token_idx = sorted_token_ids[pair_idx];
  if (token_idx < 0 || token_idx >= num_tokens) return;
  const int64_t lora_id = lora_indices[token_idx];
  if (lora_id < 0) return;
  const int slice_id = blockIdx.z;
  const int64_t expert_id = expert_ids[pair_idx];
  const float topk_w = topk_weights[pair_idx];
  const int64_t col_offset = slice_start_loc[slice_id];
  const W_T* __restrict__ W = w_ptr[slice_id * num_experts + expert_id] + lora_id * lora_stride;

  const int tid = threadIdx.x;
  __shared__ float Xs[FEAT_IN];
  if (tid < FEAT_IN)
    Xs[tid] = float(X[slice_id * num_pairs * FEAT_IN + pair_idx * FEAT_IN + tid]) * scale;
  __syncthreads();

  const int sub = tid % KGROUPS;             // which 8-wide K slice
  const int base_col = tid / KGROUPS;        // column within group
  const int cols_per_group = BLK / KGROUPS;  // = 64 for BLK256/KGROUPS4
  const int col_base = blockIdx.y * COLS_PER_BLOCK;

  float xs[KVEC];
#pragma unroll
  for (int j = 0; j < KVEC; ++j) xs[j] = Xs[sub * KVEC + j];

  uint4 raw[PASSES];
#pragma unroll
  for (int i = 0; i < PASSES; ++i) {
    const int col = col_base + base_col + i * cols_per_group;
    raw[i] = (col < FEAT_OUT)
                 ? *reinterpret_cast<const uint4*>(W + (int64_t)col * FEAT_IN + sub * KVEC)
                 : uint4{0, 0, 0, 0};
  }
#pragma unroll
  for (int i = 0; i < PASSES; ++i) {
    const W_T* b = reinterpret_cast<const W_T*>(&raw[i]);
    float p = 0.f;
#pragma unroll
    for (int j = 0; j < KVEC; ++j) p += float(b[j]) * xs[j];
#pragma unroll
    for (int off = KGROUPS / 2; off > 0; off >>= 1) p += __shfl_xor_sync(0xffffffffu, p, off);
    if (sub == 0) {
      const int col = col_base + base_col + i * cols_per_group;
      if (col < FEAT_OUT) atomicAdd(Y + token_idx * total_feat_out + col_offset + col, p * topk_w);
    }
  }
}

// Host-side dispatch: Expand
// ============================================================

// Default for FINALIZE lives on the forward declaration in moe_bgmv_config.h.
template <int feat_in, int feat_out, typename in_T, typename W_T, bool FINALIZE>
void moe_bgmv_expand_sliced(float* __restrict__ Y, const in_T* __restrict__ X,
                            W_T** __restrict__ w_ptr, const int64_t* sorted_token_ids,
                            const int64_t* expert_ids, const int64_t* lora_indices,
                            const float* topk_weights, const int64_t* slice_start_loc,
                            int64_t num_pairs, int64_t num_slices, int64_t num_experts,
                            int64_t total_feat_out, int32_t current_feat_out, int64_t num_tokens,
                            int64_t lora_stride, float scale, cudaStream_t stream) {
  // Optimized path: coalesced 128-bit (uint4 = 8xbf16) W loads. Requires feat_in % 8 == 0 (all
  // compiled ranks 8/16/32/64). Faster across shapes and token counts except feat_in == 64 at
  // small batch (num_pairs < 256), where its shuffle-reduction overhead is not amortized; that
  // corner keeps the original tiled kernel below. The optimized kernel atomically accumulates
  // weighted results per token, so FC1 LoRA's unweighted per-pair store (FINALIZE=false) must
  // also use the original kernel.
  if constexpr (FINALIZE && feat_in % 8 == 0) {
    if ((feat_in <= 32) || (num_pairs >= 256)) {
      constexpr int E_BLK = 256;
      constexpr int E_COLS = 256;
      dim3 g((int)num_pairs, (feat_out + E_COLS - 1) / E_COLS, (int)num_slices);
      moe_bgmv_expand_opt_kernel<feat_in, feat_out, E_BLK, E_COLS, in_T, W_T>
          <<<g, E_BLK, 0, stream>>>(Y, X, w_ptr, sorted_token_ids, expert_ids, lora_indices,
                                    topk_weights, slice_start_loc, num_pairs, num_experts,
                                    total_feat_out, num_tokens, lora_stride, scale);
      return;
    }
  }

  constexpr size_t vec_size = MoeExpandKernelConfig::vec_size;
  constexpr int tz = MoeExpandKernelConfig::tz;
  static_assert(feat_in % vec_size == 0);
  constexpr int tx = feat_in / vec_size;

  if constexpr (32 % tx == 0 && feat_out % (32 / tx * tz) == 0) {
    constexpr int ty = 32 / tx;
    moe_bgmv_expand_sliced_kernel<feat_in, feat_out, vec_size, tx, ty, tz, in_T, W_T, FINALIZE>
        <<<dim3(num_pairs, feat_out / (ty * tz), num_slices), dim3(tx, ty, tz), 0, stream>>>(
            Y, X, w_ptr, sorted_token_ids, expert_ids, lora_indices, topk_weights, slice_start_loc,
            num_pairs, num_experts, total_feat_out, current_feat_out, num_tokens, lora_stride,
            scale);
  } else if constexpr (16 % tx == 0 && feat_out % (16 / tx * tz) == 0) {
    constexpr int ty = 16 / tx;
    moe_bgmv_expand_sliced_kernel<feat_in, feat_out, vec_size, tx, ty, tz, in_T, W_T, FINALIZE>
        <<<dim3(num_pairs, feat_out / (ty * tz), num_slices), dim3(tx, ty, tz), 0, stream>>>(
            Y, X, w_ptr, sorted_token_ids, expert_ids, lora_indices, topk_weights, slice_start_loc,
            num_pairs, num_experts, total_feat_out, current_feat_out, num_tokens, lora_stride,
            scale);
  } else if constexpr (8 % tx == 0 && feat_out % (8 / tx * tz) == 0) {
    constexpr int ty = 8 / tx;
    moe_bgmv_expand_sliced_kernel<feat_in, feat_out, vec_size, tx, ty, tz, in_T, W_T, FINALIZE>
        <<<dim3(num_pairs, feat_out / (ty * tz), num_slices), dim3(tx, ty, tz), 0, stream>>>(
            Y, X, w_ptr, sorted_token_ids, expert_ids, lora_indices, topk_weights, slice_start_loc,
            num_pairs, num_experts, total_feat_out, current_feat_out, num_tokens, lora_stride,
            scale);
  }
}

// ============================================================
// Instantiation macros
// ============================================================
// Instantiate both PER_PAIR_INPUT values.
#define INST_MOE_BGMV_SHRINK_SLICED(feat_in, feat_out, in_T, out_T, W_T)                  \
  template void moe_bgmv_shrink_sliced<feat_in, feat_out, in_T, out_T, W_T, false>(       \
      out_T* __restrict__, const in_T* __restrict__, W_T** __restrict__, const int64_t*,  \
      const int64_t*, const int64_t*, int64_t, int64_t, int64_t, int64_t, int64_t, float, \
      cudaStream_t);                                                                      \
  template void moe_bgmv_shrink_sliced<feat_in, feat_out, in_T, out_T, W_T, true>(        \
      out_T* __restrict__, const in_T* __restrict__, W_T** __restrict__, const int64_t*,  \
      const int64_t*, const int64_t*, int64_t, int64_t, int64_t, int64_t, int64_t, float, \
      cudaStream_t);

// Instantiate both FINALIZE values.
#define INST_MOE_BGMV_EXPAND_SLICED(feat_in, feat_out, in_T, W_T)                              \
  template void moe_bgmv_expand_sliced<feat_in, feat_out, in_T, W_T, true>(                    \
      float* __restrict__, const in_T* __restrict__, W_T** __restrict__, const int64_t*,       \
      const int64_t*, const int64_t*, const float*, const int64_t*, int64_t, int64_t, int64_t, \
      int64_t, int32_t, int64_t, int64_t, float, cudaStream_t);                                \
  template void moe_bgmv_expand_sliced<feat_in, feat_out, in_T, W_T, false>(                   \
      float* __restrict__, const in_T* __restrict__, W_T** __restrict__, const int64_t*,       \
      const int64_t*, const int64_t*, const float*, const int64_t*, int64_t, int64_t, int64_t, \
      int64_t, int32_t, int64_t, int64_t, float, cudaStream_t);

#define INST_MOE_BGMV_TWOSIDE(in_T, out_T, W_T, narrow, wide) \
  INST_MOE_BGMV_SHRINK_SLICED(wide, narrow, in_T, out_T, W_T) \
  INST_MOE_BGMV_EXPAND_SLICED(narrow, wide, in_T, W_T)
