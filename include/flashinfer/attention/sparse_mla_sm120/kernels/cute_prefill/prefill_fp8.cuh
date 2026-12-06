// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cute/atom/copy_traits_sm75.hpp>
#include <cute/atom/mma_traits_sm120.hpp>
#include <cutlass/pipeline/sm90_pipeline.hpp>

#include "../../arch/barrier.cuh"
#include "../../arch/mma_sm120.cuh"
#include "../../model/scale_convert.cuh"
#include "common.cuh"
namespace flashinfer::sparse_mla_sm120::cute_prefill::integrated {
// CTA: one query token, up to 32 heads, 64 sparse candidates/tile, 512 features.
// All heads of this query use the same candidate indices. Head ranges below are
// relative to head_base; warp numbers are local to their 128-thread warpgroup.
//
// Phase 1: WG2 loads K (warps 0/1) and V (warps 2/3) on independent pipelines.
// Phase 2: WG0 computes QK and publishes complete score tiles to WG1.
// Phase 3: WG1 maintains online softmax and accumulates PV in registers.
// Phase 4: WG1 normalizes and writes the output after all candidate tiles.
// Phases 1-3 overlap; the numbering describes dataflow, not CTA-wide barriers.
// Mega specializes Q RoPE and inverse-output-RoPE/FP8 conversion at compile time.
// Broadcast each warp-uniform arrival address to avoid the predicated/address-offset
// code generation that produces async-copy racecheck reports.
using Params = PagedParams;
enum class Role { load_k, load_v, mma_qk, mma_pv };
using Pipeline = cutlass::PipelineAsync<3>;
struct alignas(128) Shared {
  uint8_t k[3][2][64 * 128];  // (stage, feature-half, candidate, feature)
  uint8_t v[3][64 * 128];     // (stage, candidate, feature)
  uint8_t k_sf[2][64 * 16];   // (tile parity, candidate, 32-feature scale group)
  uint8_t v_sf[2][64 * 16];   // Same (candidate, feature-group) layout as the cache.
  float scores[2][32 * 64];   // (tile parity, head, candidate), swizzled below.
  Pipeline::SharedStorage k_pipeline, v_pipeline;
};
static_assert(sizeof(Shared) == 94336);
// K and V use three ring slots independently of the feature-loop extent.
// K: (candidate=64, micro-feature=128, feature-half=2, ring-slot=3).
// V: (candidate=64, micro-feature=128, ring-slot=3).
using MicroLayout =
    decltype(composition(Swizzle<3, 4, 3>{}, Layout<Shape<_64, _128>, Stride<_128, _1>>{}));
using MicroTransposed =
    decltype(composition(Swizzle<3, 4, 3>{}, Layout<Shape<_128, _64>, Stride<_1, _128>>{}));

// Score swizzle (float elements): row bit0 -> column bit4, row bit1 -> column bit3.
// It preserves QK's 2-float stores and PV's 4-float loads.
// Named barriers: 1 QK-local; 2/3 S-ready; 4/5 S-free.
// PQuantGroup defaults to 32; development harnesses can instantiate 64.
// Both use the same 64-candidate load tile and shared-memory allocation.
// The softmax reduction spans 64 candidates regardless of PQuantGroup;
// quantization-group size alone does not determine FP32 reduction order.
// Host validation accepts H=8/16/32/64. FullHeadTiles is selected for H%32==0;
// the remaining cases contain only whole eight-head PV warps.
template <bool Mega, int PQuantGroup = 32, bool FullHeadTiles = false, bool Inline = true,
          bool HasRope = false, ScaleMode Mode = ScaleMode::Ue8m0G32, int HeadTile = 32>
__global__ __launch_bounds__(384, 1) void prefill(Params p) {
  static_assert(HeadTile == 16 || HeadTile == 32);
  static_assert(HeadTile == 32 || (!Mega && Mode == ScaleMode::Pow2Fp32G128));
  constexpr int QDim = HasRope ? 576 : 512;
  constexpr int KMicros = HasRope ? 3 : 2;
  constexpr int RopeSmemStride = 80;  // 64B (32 bf16) + 16B pad: 16B-aligned & bank-conflict-free
  static_assert(PQuantGroup == 32 || PQuantGroup == 64);
  extern __shared__ __align__(128) unsigned char raw[];
  auto& sm = *reinterpret_cast<Shared*>(raw);
  const int lane = threadIdx.x % 32;
  const int wg = threadIdx.x / 128;
  const int warp = (threadIdx.x % 128) / 32;
  const Role role = wg == 0    ? Role::mma_qk
                    : wg == 1  ? Role::mma_pv
                    : warp < 2 ? Role::load_k
                               : Role::load_v;
  Pipeline::Params k_params, v_params;
  k_params.producer_arv_count = v_params.producer_arv_count = 64;
  k_params.consumer_arv_count = v_params.consumer_arv_count = 128;
  k_params.dst_blockid = v_params.dst_blockid = 0;
  k_params.role = role == Role::mma_qk
                      ? Pipeline::ThreadCategory::Consumer
                      : (role == Role::load_k ? Pipeline::ThreadCategory::Producer
                                              : Pipeline::ThreadCategory::NonParticipant);
  v_params.role = role == Role::mma_pv
                      ? Pipeline::ThreadCategory::Consumer
                      : (role == Role::load_v ? Pipeline::ThreadCategory::Producer
                                              : Pipeline::ThreadCategory::NonParticipant);
  Pipeline k_pipeline(sm.k_pipeline, k_params);
  Pipeline v_pipeline(sm.v_pipeline, v_params);
  __syncthreads();
  // Traverse the main selection, then the extra selection; each has its own
  // length and padded index width. Round each selection up to a 64-row tile.
  // Loaders zero-fill negative IDs and tails; QK masks their scores to -infinity.
  const int head_tiles = (p.heads + HeadTile - 1) / HeadTile;
  const int token = blockIdx.x / head_tiles;
  const int head_base = (blockIdx.x % head_tiles) * HeadTile;
  const int main_len = max(0, min(p.topk, p.lengths ? p.lengths[token] : p.topk));
  const int extra_len =
      max(0, min(p.extra_topk, p.extra_lengths ? p.extra_lengths[token] : p.extra_topk));
  const int main_tiles = (main_len + 63) / 64;
  const int tiles = main_tiles + (extra_len + 63) / 64;
  Mma mma;
  auto thr_mma = mma.get_slice(lane);

  // Register redistribution must execute uniformly across the loader warpgroup,
  // before its two-warp K and V roles diverge.
  if (wg == 2) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");

  if (role == Role::load_k) {
    // Phase 1a — K loader: WG2, warps 0/1.
    // Warp 0: K[0:64,   0:256]; warp 1: K[0:64, 256:512].
    // Each warp copies two 128-feature microtiles per candidate tile. Both
    // halves share one K pipeline state; K advances independently of V.
    auto write_state = cutlass::make_producer_start_state<Pipeline>();
    const int loader_tid = threadIdx.x % 64;
#pragma unroll 1
    for (int tile = 0; tile < tiles; ++tile) {
      const bool extra = tile >= main_tiles;
      const int tile_start = (extra ? tile - main_tiles : tile) * 64;
      const int length = extra ? extra_len : main_len;
      const size_t stride = extra ? p.extra_indices_stride : p.indices_stride;
      const int* ids = (extra ? p.extra_indices : p.indices) + size_t(token) * stride;
      // Cache all 64 sparse row IDs and resolved row pointers once per tile.
      const int id_lo = tile_start + lane < length ? ids[tile_start + lane] : -1;
      const int id_hi = tile_start + lane + 32 < length ? ids[tile_start + lane + 32] : -1;
      const uintptr_t ptr_lo =
          reinterpret_cast<uintptr_t>(cache_row<Inline, false, HasRope>(p, extra, id_lo));
      const uintptr_t ptr_hi =
          reinterpret_cast<uintptr_t>(cache_row<Inline, false, HasRope>(p, extra, id_hi));
#pragma unroll 1
      for (int micro = 0; micro < KMicros; ++micro) {
        // Acquire FREE before writing either scales or payload. Scale factors
        // are copied once per candidate tile; payload slots advance per microtile.
        k_pipeline.producer_acquire(write_state);
        const int stage = write_state.index();
        if (micro == 0) {
          int id = warp ? id_hi : id_lo;
          uint8_t* dst = sm.k_sf[tile & 1] + loader_tid * 16;
          uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
          const uint8_t* src = Inline
                                   ? reinterpret_cast<const uint8_t*>(warp ? ptr_hi : ptr_lo) + 512
                                   : cache_row<Inline, true, HasRope>(p, extra, id);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(address), "l"(src),
                       "r"(id >= 0 ? 16 : 0)
                       : "memory");
        }
        uint8_t* dst = sm.k[stage][warp];
        if (HasRope && micro == 2) {
          // Load 32 BF16 RoPE features (64B) per candidate into sm.k[stage][warp]
          // using an 80B row stride (5,120 B <= 8,192 B, zero extra SMEM).
          const int d = (lane & 3) * 16;
          const int n0 = lane >> 2;
#pragma unroll 4
          for (int iter = 0; iter < 4; ++iter) {
            int n = n0 + iter * 8;
            int id = __shfl_sync(0xffffffff, id_lo, n);
            uintptr_t row = __shfl_sync(0xffffffff, ptr_lo, n);
            uint32_t address =
                static_cast<uint32_t>(__cvta_generic_to_shared(dst + n * RopeSmemStride + d));
            const uint8_t* src = reinterpret_cast<const uint8_t*>(row) + 528 + warp * 64 + d;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(address), "l"(src),
                         "r"(id >= 0 ? 16 : 0)
                         : "memory");
          }
#pragma unroll 4
          for (int iter = 0; iter < 4; ++iter) {
            int n = n0 + iter * 8;
            int id = __shfl_sync(0xffffffff, id_hi, n);
            uintptr_t row = __shfl_sync(0xffffffff, ptr_hi, n);
            uint32_t address = static_cast<uint32_t>(
                __cvta_generic_to_shared(dst + (n + 32) * RopeSmemStride + d));
            const uint8_t* src = reinterpret_cast<const uint8_t*>(row) + 528 + warp * 64 + d;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(address), "l"(src),
                         "r"(id >= 0 ? 16 : 0)
                         : "memory");
          }
        } else {
          const int feature_base = micro * 128 + warp * 256;
          const int d = (lane & 7) * 16;
          const int n0 = lane >> 3;
#pragma unroll 4
          for (int iter = 0; iter < 8; ++iter) {
            int n = n0 + iter * 4;
            int id = __shfl_sync(0xffffffff, id_lo, n);
            uintptr_t row = __shfl_sync(0xffffffff, ptr_lo, n);
            uint32_t address =
                static_cast<uint32_t>(__cvta_generic_to_shared(dst + MicroLayout{}(n, d)));
            const uint8_t* src = reinterpret_cast<const uint8_t*>(row) + feature_base + d;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(address), "l"(src),
                         "r"(id >= 0 ? 16 : 0)
                         : "memory");
          }
#pragma unroll 4
          for (int iter = 0; iter < 8; ++iter) {
            int n = n0 + iter * 4;
            int id = __shfl_sync(0xffffffff, id_hi, n);
            uintptr_t row = __shfl_sync(0xffffffff, ptr_hi, n);
            uint32_t address =
                static_cast<uint32_t>(__cvta_generic_to_shared(dst + MicroLayout{}(n + 32, d)));
            const uint8_t* src = reinterpret_cast<const uint8_t*>(row) + feature_base + d;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(address), "l"(src),
                         "r"(id >= 0 ? 16 : 0)
                         : "memory");
          }
        }
        // Publish READY through hardware completion of the preceding async
        // copies (single noinc arrive — avoids PipelineAsync double-arrive).
        {
          uint64_t const* barrier = k_pipeline.producer_get_barrier(write_state.index());
          unsigned address = __shfl_sync(0xffffffff, cute::cast_smem_ptr_to_uint(barrier), 0);
          cutlass::arch::cpasync_barrier_arrive_noinc(
              reinterpret_cast<uint64_t const*>(__cvta_shared_to_generic(address)));
        }
        ++write_state;
      }
    }
    k_pipeline.producer_tail(write_state);
  } else if (role == Role::load_v) {
    // Phase 1b — V loader: WG2, warps 2/3.
    // The 64 loader threads cooperate on V[0:64, 0:512], advancing through
    // four 128-feature microtiles per candidate tile on their own pipeline.
    auto write_state = cutlass::make_producer_start_state<Pipeline>();
    const int loader_tid = threadIdx.x % 64;
#pragma unroll 1
    for (int tile = 0; tile < tiles; ++tile) {
      const bool extra = tile >= main_tiles;
      const int tile_start = (extra ? tile - main_tiles : tile) * 64;
      const int length = extra ? extra_len : main_len;
      const size_t stride = extra ? p.extra_indices_stride : p.indices_stride;
      const int* ids = (extra ? p.extra_indices : p.indices) + size_t(token) * stride;
      // Cache all 64 sparse row IDs and resolved row pointers once per tile.
      const int id_lo = tile_start + lane < length ? ids[tile_start + lane] : -1;
      const int id_hi = tile_start + lane + 32 < length ? ids[tile_start + lane + 32] : -1;
      const uintptr_t ptr_lo =
          reinterpret_cast<uintptr_t>(cache_row<Inline, false, HasRope>(p, extra, id_lo));
      const uintptr_t ptr_hi =
          reinterpret_cast<uintptr_t>(cache_row<Inline, false, HasRope>(p, extra, id_hi));
#pragma unroll 1
      for (int micro = 0; micro < 4; ++micro) {
        // Acquire FREE before issuing async writes to scales or payload.
        // Copy the scale tile only on the first microtile, in cache order.
        v_pipeline.producer_acquire(write_state);
        const int stage = write_state.index();
        if (micro == 0) {
          int id = (warp % 2) ? id_hi : id_lo;
          uint8_t* dst = sm.v_sf[tile & 1] + loader_tid * 16;
          uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
          const uint8_t* src =
              Inline ? reinterpret_cast<const uint8_t*>((warp % 2) ? ptr_hi : ptr_lo) + 512
                     : cache_row<Inline, true, HasRope>(p, extra, id);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(address), "l"(src),
                       "r"(id >= 0 ? 16 : 0)
                       : "memory");
        }
        uint8_t* dst = sm.v[stage];
        const int feature_base = micro * 128;
        const int d = (lane & 7) * 16;
        const int n0 = (loader_tid >> 3);
#pragma unroll 4
        for (int iter = 0; iter < 4; ++iter) {
          int n = n0 + iter * 8;
          int id = __shfl_sync(0xffffffff, id_lo, n);
          uintptr_t row = __shfl_sync(0xffffffff, ptr_lo, n);
          uint32_t address =
              static_cast<uint32_t>(__cvta_generic_to_shared(dst + MicroLayout{}(n, d)));
          const uint8_t* src = reinterpret_cast<const uint8_t*>(row) + feature_base + d;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(address), "l"(src),
                       "r"(id >= 0 ? 16 : 0)
                       : "memory");
        }
#pragma unroll 4
        for (int iter = 0; iter < 4; ++iter) {
          int n = n0 + iter * 8;
          int id = __shfl_sync(0xffffffff, id_hi, n);
          uintptr_t row = __shfl_sync(0xffffffff, ptr_hi, n);
          uint32_t address =
              static_cast<uint32_t>(__cvta_generic_to_shared(dst + MicroLayout{}(n + 32, d)));
          const uint8_t* src = reinterpret_cast<const uint8_t*>(row) + feature_base + d;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(address), "l"(src),
                       "r"(id >= 0 ? 16 : 0)
                       : "memory");
        }
        // Publish the async scale and payload copies through the same READY
        // handshake (single noinc arrive — avoids PipelineAsync double-arrive).
        {
          uint64_t const* barrier = v_pipeline.producer_get_barrier(write_state.index());
          unsigned address = __shfl_sync(0xffffffff, cute::cast_smem_ptr_to_uint(barrier), 0);
          cutlass::arch::cpasync_barrier_arrive_noinc(
              reinterpret_cast<uint64_t const*>(__cvta_shared_to_generic(address)));
        }
        ++write_state;
      }
    }
    v_pipeline.producer_tail(write_state);
  } else if (role == Role::mma_qk) {
    // Phase 2 — QK: WG0. Each warp computes a partial S[16 heads, 64 candidates].
    // warp 0: heads  0:16, features   0:256
    // warp 1: heads 16:32, features   0:256
    // warp 2: heads  0:16, features 256:512
    // warp 3: heads 16:32, features 256:512
    const float* cs = nullptr;
    if constexpr (Mega) cs = p.cos_sin + size_t(p.positions[token]) * 64;
    asm volatile("setmaxnreg.inc.sync.aligned.u32 208;" ::: "memory");
    // Prologue: load Q once, optionally apply RoPE on features 448:512, then
    // retain FP8 Q fragments and their 32-feature scales across all candidate tiles.
    auto cQ = make_identity_tensor(Shape<_16, _256>{});
    auto tQcQ = thr_mma.partition_A(cQ);
    auto tQrQ = make_tensor<E4>(shape(tQcQ));
    auto rQScale = make_tensor<float>(Shape<_2, _8>{});
    uint8_t rQScaleU8[8] = {};
    constexpr int QKN = HeadTile == 16 ? 4 : 8;
    const int h0 = head_base + (HeadTile == 16 ? 0 : (warp % 2) * 16);
    const int cand_base = HeadTile == 16 ? (warp % 2) * 32 : 0;
    const int d0 = (warp / 2) * 256;
// No Q SMEM stage. Each A fragment has two rows, eight features/row/lane.
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float q[16];
#pragma unroll
      for (int v = 0; v < 16; v += 4) {
        auto coord = tQcQ(v, 0, k);
        int h = h0 + get<0>(coord), d = d0 + get<1>(coord);
        uint2 packed =
            h < p.heads
                ? *reinterpret_cast<const uint2*>(p.q + (size_t(token) * p.heads + h) * QDim + d)
                : make_uint2(0, 0);
        auto q4 = make_tensor(make_rmem_ptr(reinterpret_cast<bf16*>(&packed)), Layout<_4>{});
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float x = to_float(q4(j));
          if (Mega && d + j >= 448) {
            float y = to_float(q4(j ^ 1));
            x = to_float(to_bf16(mega_rotate<false>(x, y, d + j, cs)));
          }
          q[v + j] = x;
        }
      }
#pragma unroll
      for (int row = 0; row < 2; ++row) {
        float amax = 1.e-4f;
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(q[(j / 4) * 8 + row * 4 + j % 4]));
        amax = row_max4(amax);
        uint32_t bits = (__float_as_uint(amax / 448.f) + 0x007fffff) & 0x7f800000;
        float scale = __uint_as_float(bits);
        if constexpr (Mode == ScaleMode::Pow2Fp32G128) {
          if (row == (lane & 1)) rQScaleU8[k] = static_cast<uint8_t>(bits >> 23);
        } else {
          rQScale(row, k) = scale;
        }
        auto rQ_packed = recast<uint32_t>(tQrQ);
#pragma unroll
        for (int part = 0; part < 2; ++part) {
          int v = part * 8 + row * 4;
          rQ_packed(part * 2 + row, 0, k) =
              cvt_e4m3x4(q[v] / scale, q[v + 1] / scale, q[v + 2] / scale, q[v + 3] / scale);
        }
      }
    }
    uint32_t rQRope[2][4] = {};
    if constexpr (HasRope) {
      const int gid = lane >> 2;
      const int tid = lane & 3;
      const int r0 = h0 + gid;
      const int r1 = h0 + gid + 8;
      const int rope_base = 512 + (warp / 2) * 32;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        int col = rope_base + ks * 16;
        if (r0 < p.heads) {
          const bf16* q0 = p.q + (size_t(token) * p.heads + r0) * QDim + col;
          rQRope[ks][0] = *reinterpret_cast<const uint32_t*>(q0 + tid * 2);
          rQRope[ks][2] = *reinterpret_cast<const uint32_t*>(q0 + 8 + tid * 2);
        }
        if (r1 < p.heads) {
          const bf16* q1 = p.q + (size_t(token) * p.heads + r1) * QDim + col;
          rQRope[ks][1] = *reinterpret_cast<const uint32_t*>(q1 + tid * 2);
          rQRope[ks][3] = *reinterpret_cast<const uint32_t*>(q1 + 8 + tid * 2);
        }
      }
    }
    auto cS = make_identity_tensor(Shape<_16, Int<QKN * 8>>{});
    auto tScS = thr_mma.partition_C(cS);
    auto tSrS = thr_mma.partition_fragment_C(cS);

    Pipeline::PipelineState read_state;
    for (int tile = 0; tile < tiles; ++tile) {
      const int slot = tile & 1;
      // Reuse a score slot only after PV has copied its previous contents.
      if (tile >= 2) bar_sync_alt<4, 5, 256>(slot);
      const bool extra = tile >= main_tiles;
      const int tile_start = (extra ? tile - main_tiles : tile) * 64;
      const int length = extra ? extra_len : main_len;
      const size_t stride = extra ? p.extra_indices_stride : p.indices_stride;
      const int* ids = (extra ? p.extra_indices : p.indices) + size_t(token) * stride;
      clear(tSrS);
      // Contract the warp's 256 features in eight 32-feature MMA steps.
      // Each READY microtile supplies four steps; release it after the last read.
      if constexpr (Mode == ScaleMode::Pow2Fp32G128) {
        // SM120 hardware block-scaled MMA accumulates directly into tSrS with
        // power-of-two Q and K scales (zero rPartial / FP32 scale multiplies).
        using ScaledOp = SM120::BLOCKSCALED::SM120_16x8x32_TN_VS<E4, E4, float, float_ue8m0_t, 32>;
        MMA_Atom<ScaledOp> scaled_mma;
        uint8_t rKScaleU8[2][QKN];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int micro = k / 4;
          const int stage = read_state.index();
          if (k % 4 == 0) {
            k_pipeline.consumer_wait(read_state);
            if (k == 0) {
#pragma unroll
              for (int n = 0; n < QKN; ++n) {
                int cand = cand_base + n * 8 + (lane >> 2);
                const float* sf_ptr =
                    reinterpret_cast<const float*>(sm.k_sf[slot] + cand * 16 + (warp / 2) * 8);
                rKScaleU8[0][n] = fp32_exponent_byte(sf_ptr[0]);
                rKScaleU8[1][n] = fp32_exponent_byte(sf_ptr[1]);
              }
            }
          }
          auto sK = make_tensor(make_smem_ptr(reinterpret_cast<E4*>(sm.k[stage][warp / 2])),
                                MicroLayout{});
          auto sKTile = local_tile(sK, Shape<Int<QKN * 8>, _32>{},
                                   make_coord(HeadTile == 16 ? (warp % 2) : 0, k % 4));
          auto tSrK = make_tensor<E4>(Shape<Shape<_4, _2>, Int<QKN>, _1>{});
          auto copy_mma = make_tiled_mma(SM89_16x8x32_F32E4M3E4M3F32_TN{},
                                         Layout<Shape<_1, _1, _1>>{}, Tile<_16, _16, _32>{});
          auto copy_k = make_tiled_copy_B(Copy_Atom<SM75_U32x4_LDSM_N, E4>{}, copy_mma);
          auto thr_copy_k = copy_k.get_slice(lane);
          auto tSrK_cv = thr_copy_k.retile_D(tSrK);
          copy(copy_k, thr_copy_k.partition_S(sKTile), tSrK_cv);
          auto sfA = make_tensor<uint8_t>(Layout<_32, _0>{});
          auto sfB = make_tensor<uint8_t>(Layout<_32, _0>{});
          sfA(0) = rQScaleU8[k];
#pragma unroll
          for (int n = 0; n < QKN; ++n) {
            sfB(0) = rKScaleU8[micro][n];
            auto score = tSrS(_, 0, n);
            scaled_mma.call(score, make_zip_tensor(tQrQ(_, 0, k), sfA),
                            make_zip_tensor(tSrK(_, n, 0), sfB), score);
          }
          if (k % 4 == 3) {
            k_pipeline.consumer_release(read_state);
            ++read_state;
          }
        }
      } else {
        // Capture all scales for this feature half on the first READY microtile.
        auto rKScale =
            make_tensor<uint32_t>(Shape<_2, _2, _8>{});  // (micro, candidate-pair, N tile)
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int micro = k / 4;
          const int stage = read_state.index();
          if (k % 4 == 0) {
            k_pipeline.consumer_wait(read_state);
            if (k == 0) {
#pragma unroll
              for (int n = 0; n < 8; ++n) {
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                  int candidate = get<1>(tScS(c, 0, n));
                  uint2 packed =
                      *reinterpret_cast<const uint2*>(sm.k_sf[slot] + candidate * 16 + d0 / 32);
                  rKScale(0, c, n) = packed.x;
                  rKScale(1, c, n) = packed.y;
                }
              }
            }
          }
          auto sK = make_tensor(make_smem_ptr(reinterpret_cast<E4*>(sm.k[stage][warp / 2])),
                                MicroLayout{});
          auto sKTile = local_tile(sK, Shape<_64, _32>{}, make_coord(_0{}, k % 4));
          auto tSrK = make_tensor<E4>(Shape<Shape<_4, _2>, _8, _1>{});
          auto rPartial = thr_mma.partition_fragment_C(cS);
          clear(rPartial);
          auto copy_mma = make_tiled_mma(SM89_16x8x32_F32E4M3E4M3F32_TN{},
                                         Layout<Shape<_1, _1, _1>>{}, Tile<_16, _16, _32>{});
          auto copy_k = make_tiled_copy_B(Copy_Atom<SM75_U32x4_LDSM_N, E4>{}, copy_mma);
          auto thr_copy_k = copy_k.get_slice(lane);
          auto tSrK_cv = thr_copy_k.retile_D(tSrK);
          copy(copy_k, thr_copy_k.partition_S(sKTile), tSrK_cv);
          gemm(mma, tQrQ(_, _, k), tSrK(_, _, 0), rPartial);
#pragma unroll
          for (int n = 0; n < 8; ++n) {
#pragma unroll
            for (int v = 0; v < 4; ++v) {
              auto coord = tScS(v, 0, n);
              int row = get<0>(coord) / 8;
              uint8_t sf = (rKScale(micro, v % 2, n) >> ((k % 4) * 8)) & 255;
              float scale = rQScale(row, k) * ue8(sf);
              tSrS(v, 0, n) += rPartial(v, 0, n) * scale;
            }
          }
          if (k % 4 == 3) {
            k_pipeline.consumer_release(read_state);
            ++read_state;
          }
        }
      }
      if constexpr (HasRope) {
        k_pipeline.consumer_wait(read_state);
        const uint8_t* kr_base = sm.k[read_state.index()][warp / 2];
        const int gid = lane >> 2;
        const int tid = lane & 3;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
          for (int n = 0; n < QKN; ++n) {
            int cand = cand_base + n * 8 + gid;
            const bf16* kr =
                reinterpret_cast<const bf16*>(kr_base + cand * RopeSmemStride) + ks * 16;
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(kr + tid * 2);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(kr + 8 + tid * 2);
            MmaBf16Result r =
                mma_bf16_m16n8k16(rQRope[ks][0], rQRope[ks][1], rQRope[ks][2], rQRope[ks][3], b0,
                                  b1, tSrS(0, 0, n), tSrS(1, 0, n), tSrS(2, 0, n), tSrS(3, 0, n));
            tSrS(0, 0, n) = r.d0;
            tSrS(1, 0, n) = r.d1;
            tSrS(2, 0, n) = r.d2;
            tSrS(3, 0, n) = r.d3;
          }
        }
        k_pipeline.consumer_release(read_state);
        ++read_state;
      }
      // Combine feature halves: warps 0/1 store their partial scores; warps 2/3
      // add the other half, apply attention scaling and mask invalid candidates.
      // Publish S-ready only after all 512 features have contributed.
      auto sS_full = make_tensor(
          make_smem_ptr(sm.scores[slot] + (HeadTile == 16 ? 0 : (warp % 2) * 16 * 64)),
          composition(
              Swizzle<2, 3, 3>{},
              make_layout(Layout<Shape<_2, _2, _4>, Stride<_128, _64, _256>>{}, Layout<_64>{})));
      auto sS = [&]() {
        if constexpr (HeadTile == 16)
          return local_tile(sS_full, Shape<_16, _32>{}, make_coord(_0{}, warp % 2));
        else
          return sS_full;
      }();
      auto tSsS = thr_mma.partition_C(sS);
      if (warp < 2) copy_aligned(tSrS, tSsS);
      bar_sync_t<1, 128>();
      if (warp >= 2) {
        auto rOther = make_tensor_like(tSrS);
        copy_aligned(tSsS, rOther);
// A visited tile has length > 0. Clamp only the index load to keep
// tail accesses in bounds; retain the original position for masking.
// Each candidate occurs in two head rows of the C fragment.
#pragma unroll
        for (int n = 0; n < QKN; ++n) {
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            int candidate = cand_base + get<1>(tScS(c, 0, n));
            int position = tile_start + candidate;
            int id = ids[min(position, length - 1)];
            int valid = int(position < length) & int(id >= 0);
#pragma unroll
            for (int row = 0; row < 2; ++row) {
              int v = row * 2 + c;
              float score = (rOther(v, 0, n) + tSrS(v, 0, n)) * (p.sm_scale * LOG2E);
              tSrS(v, 0, n) = valid ? score : -INFINITY;
            }
          }
        }
        copy_aligned(tSrS, tSsS);
      }
      bar_sync_t<1, 128>();
      bar_arrive_alt<2, 3, 256>(slot);
    }
  } else if (role == Role::mma_pv) {
    // Phase 3 — Online softmax and PV: WG1.
    // Warp w owns heads [8*w, 8*(w+1)) and all 512 output features.
    // Running max, denominator and unnormalized output survive across tiles.
    asm volatile("setmaxnreg.inc.sync.aligned.u32 256;" ::: "memory");
    // CuTe GEMM modes: M=features, N=heads, K=candidates.
    // A=V^T[512,64], B=P[8,64], C=O^T[512,8]. Four lanes own one head's P.
    constexpr int OutDim = HeadTile == 16 ? 256 : 512;
    constexpr int OutM = OutDim / 16;
    constexpr int OutGroups = OutDim / 32;
    const int pv_head_warp = HeadTile == 16 ? (warp % 2) : warp;
    const int d_half = HeadTile == 16 ? (warp / 2) : 0;
    const int h0 = head_base + pv_head_warp * 8;
    auto cP = make_identity_tensor(Shape<_8, _64>{});
    auto tPcP = thr_mma.partition_B(cP);
    auto rP = make_tensor<float>(shape(tPcP));
    auto rP8 = make_tensor<E4>(shape(tPcP));
    auto cO = make_identity_tensor(Shape<Int<OutDim>, _8>{});
    auto tOcO = thr_mma.partition_C(cO);
    auto rO = thr_mma.partition_fragment_C(cO);
    clear(rO);
    float row_m = -INFINITY, row_l = 0.f;
    const int own_head = lane / 4;
    Pipeline::PipelineState read_state;
    for (int tile = 0; tile < tiles; ++tile) {
      int slot = tile & 1;
      // Acquire S-ready, copy the score tile to registers, then return S-free.
      // QK may reuse SMEM while this warp computes softmax and PV from registers.
      bar_sync_alt<2, 3, 256>(slot);
      auto sS = make_tensor(
          make_smem_ptr(sm.scores[slot] + pv_head_warp * 8 * 64),
          composition(
              Swizzle<2, 3, 3>{},
              make_layout(Layout<Shape<_2, _2, _2>, Stride<_128, _64, _256>>{}, Layout<_64>{})));
      copy(thr_mma.partition_B(sS), rP);
      bar_arrive_alt<4, 5, 256>(slot);
      // Scores use log2 units: P=exp2(S-new_m). Rescale the old denominator
      // and output by alpha=exp2(old_m-new_m) before adding this tile.
      float tile_m = -INFINITY;
#pragma unroll
      for (int i = 0; i < size(rP); ++i) tile_m = fmaxf(tile_m, rP(i));
      float new_m = fmaxf(row_m, row_max4(tile_m));
      float alpha = isfinite(row_m) ? exp2f(row_m - new_m) : 0.f;
      float tile_l = 0.f;
#pragma unroll
      for (int i = 0; i < size(rP); ++i) {
        rP(i) = isfinite(rP(i)) ? exp2f(rP(i) - new_m) : 0.f;
        tile_l += rP(i);
      }
      row_l = row_l * alpha + row_sum4(tile_l);
      row_m = new_m;
      // Each thread owns two head columns. Compute their rescaling factors
      // once to avoid repeating shuffles for every feature tile.
      float alpha0 = __shfl_sync(0xffffffff, alpha, (lane % 4) * 8);
      float alpha1 = __shfl_sync(0xffffffff, alpha, (lane % 4) * 8 + 4);
#pragma unroll
      for (int m = 0; m < OutM; ++m) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          rO(v, m, 0) *= (v % 2 == 0 ? alpha0 : alpha1);
        }
      }
      // Visit all 16 output-feature groups (32 features each). Four groups
      // consume one 128-feature V microtile, followed by its FREE release.
      // A native-layout word holds four adjacent feature-group scales for one
      // candidate. Load it once per microtile and select its byte per group.
      if constexpr (Mode == ScaleMode::Pow2Fp32G128) {
        // All four 32-feature groups in a 128-feature microtile share one FP32
        // V scale. Quantize P once per microtile and pre-broadcast scale0/scale1.
#pragma unroll
        for (int micro = 0; micro < 4; ++micro) {
          const int stage = read_state.index();
          v_pipeline.consumer_wait(read_state);
          if (HeadTile == 32 || (micro / 2) == d_half) {
            const int local_micro = HeadTile == 16 ? (micro % 2) : micro;
            float scale0[64 / PQuantGroup], scale1[64 / PQuantGroup];
            {
              auto rScaled = make_tensor_like(rP);
#pragma unroll
              for (int k = 0; k < 2; ++k) {
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                  int n = get<1>(tPcP(v, 0, k));
                  float vsf = *reinterpret_cast<const float*>(sm.v_sf[slot] + n * 16 + micro * 4);
                  rScaled(v, 0, k) = rP(v, 0, k) * vsf;
                }
              }
              float inv_scale[64 / PQuantGroup];
#pragma unroll
              for (int g = 0; g < 64 / PQuantGroup; ++g) {
                float amax = 1.e-10f;
#pragma unroll
                for (int k = 0; k < PQuantGroup / 32; ++k) {
#pragma unroll
                  for (int v = 0; v < 8; ++v)
                    amax = fmaxf(amax, fabsf(rScaled(v, 0, g * (PQuantGroup / 32) + k)));
                }
                float ps = row_max4(amax) / 448.f;
                inv_scale[g] = 1.f / ps;
                scale0[g] = __shfl_sync(0xffffffff, ps, (lane % 4) * 8);
                scale1[g] = __shfl_sync(0xffffffff, ps, (lane % 4) * 8 + 4);
              }
#pragma unroll
              for (int k = 0; k < 2; ++k) {
                auto rP8_packed = recast<uint32_t>(rP8(_, _, k));
                float inv = inv_scale[k / (PQuantGroup / 32)];
#pragma unroll
                for (int i = 0; i < size(rP8_packed); ++i)
                  rP8_packed(i) =
                      cvt_e4m3x4(rScaled(i * 4, 0, k) * inv, rScaled(i * 4 + 1, 0, k) * inv,
                                 rScaled(i * 4 + 2, 0, k) * inv, rScaled(i * 4 + 3, 0, k) * inv);
              }
            }
            auto sVStage =
                make_tensor(make_smem_ptr(reinterpret_cast<E4*>(sm.v[stage])), MicroTransposed{});
            auto tiled_copy = make_tiled_copy_A(Copy_Atom<SM120_U8x16_LDSM_T_RAW, E4>{}, mma);
            auto thr_copy = tiled_copy.get_slice(lane);
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
              const int group = local_micro * 4 + sub;
              auto sV = local_tile(sVStage, Shape<_32, _64>{}, make_coord(sub, _0{}));
              auto rV = thr_mma.partition_fragment_A(sV);
              auto rV_cv = thr_copy.retile_D(rV);
              copy(tiled_copy, thr_copy.partition_S(sV), rV_cv);
              auto rPV = thr_mma.partition_fragment_C(make_identity_tensor(Shape<_32, _8>{}));
#pragma unroll
              for (int g = 0; g < 64 / PQuantGroup; ++g) {
                clear(rPV);
                if constexpr (PQuantGroup == 64)
                  gemm(mma, rV, rP8, rPV);
                else
                  gemm(mma, rV(_, _, g), rP8(_, _, g), rPV);
#pragma unroll
                for (int m = 0; m < 2; ++m) {
#pragma unroll
                  for (int v = 0; v < 4; ++v)
                    rO(v, group * 2 + m, 0) += rPV(v, m, 0) * (v % 2 == 0 ? scale0[g] : scale1[g]);
                }
              }
            }
          }
          v_pipeline.consumer_release(read_state);
          ++read_state;
        }
      } else {
        auto rVScale = make_tensor<uint32_t>(Shape<_8, _2>{});  // (candidate fragment, K tile)
        float p_scale[64 / PQuantGroup];
#pragma unroll
        for (int group = 0; group < 16; ++group) {
          const int micro = group / 4;
          const int stage = read_state.index();
          if (group % 4 == 0) {
            v_pipeline.consumer_wait(read_state);
#pragma unroll
            for (int k = 0; k < 2; ++k) {
#pragma unroll
              for (int v = 0; v < 8; ++v) {
                int n = get<1>(tPcP(v, 0, k));
                rVScale(v, k) =
                    *reinterpret_cast<const uint32_t*>(sm.v_sf[slot] + n * 16 + micro * 4);
              }
            }
          }
          auto rScaled = make_tensor_like(rP);
#pragma unroll
          for (int k = 0; k < 2; ++k) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
              float vsf = ue8((rVScale(v, k) >> ((group % 4) * 8)) & 255);
              rScaled(v, 0, k) = rP(v, 0, k) * vsf;
            }
          }
#pragma unroll
          for (int g = 0; g < 64 / PQuantGroup; ++g) {
            float amax = 1.e-10f;
#pragma unroll
            for (int k = 0; k < PQuantGroup / 32; ++k) {
#pragma unroll
              for (int v = 0; v < 8; ++v)
                amax = fmaxf(amax, fabsf(rScaled(v, 0, g * (PQuantGroup / 32) + k)));
            }
            p_scale[g] = row_max4(amax) / 448.f;
          }
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            auto rP8_packed = recast<uint32_t>(rP8(_, _, k));
            float scale = p_scale[k / (PQuantGroup / 32)];
#pragma unroll
            for (int i = 0; i < size(rP8_packed); ++i)
              rP8_packed(i) =
                  cvt_e4m3x4(rScaled(i * 4, 0, k) / scale, rScaled(i * 4 + 1, 0, k) / scale,
                             rScaled(i * 4 + 2, 0, k) / scale, rScaled(i * 4 + 3, 0, k) / scale);
          }
          auto sVStage =
              make_tensor(make_smem_ptr(reinterpret_cast<E4*>(sm.v[stage])), MicroTransposed{});
          auto sV = local_tile(sVStage, Shape<_32, _64>{}, make_coord(group % 4, _0{}));
          auto rV = thr_mma.partition_fragment_A(sV);
          auto tiled_copy = make_tiled_copy_A(Copy_Atom<SM120_U8x16_LDSM_T_RAW, E4>{}, mma);
          auto thr_copy = tiled_copy.get_slice(lane);
          auto rV_cv = thr_copy.retile_D(rV);
          copy(tiled_copy, thr_copy.partition_S(sV), rV_cv);
          auto rPV = thr_mma.partition_fragment_C(make_identity_tensor(Shape<_32, _8>{}));
#pragma unroll
          for (int g = 0; g < 64 / PQuantGroup; ++g) {
            clear(rPV);
            if constexpr (PQuantGroup == 64)
              gemm(mma, rV, rP8, rPV);
            else
              gemm(mma, rV(_, _, g), rP8(_, _, g), rPV);
            float scale0 = __shfl_sync(0xffffffff, p_scale[g], (lane % 4) * 8);
            float scale1 = __shfl_sync(0xffffffff, p_scale[g], (lane % 4) * 8 + 4);
#pragma unroll
            for (int m = 0; m < 2; ++m) {
#pragma unroll
              for (int v = 0; v < 4; ++v)
                rO(v, group * 2 + m, 0) += rPV(v, m, 0) * (v % 2 == 0 ? scale0 : scale1);
            }
          }
          if (group % 4 == 3) {
            v_pipeline.consumer_release(read_state);
            ++read_state;
          }
        }
      }
    }
    // Supported head counts are multiples of eight. All pipeline/barrier
    // participation is complete; each PV warp now owns eight valid heads or none.
    if constexpr (!FullHeadTiles) {
      if (h0 >= p.heads) return;
    }
    const float* cs = nullptr;
    if constexpr (Mega) cs = p.cos_sin + size_t(p.positions[token]) * 64;
    // Phase 4 — PV epilogue, once all main and extra candidate tiles are consumed.
    // The sink contributes to the softmax denominator but has no value vector.
    // Write LSE in the caller's units; an empty row without a sink gets -infinity
    // and zero output. Normalize at the BF16 context rounding boundary.
    float denominator = row_l;
    float out_factor = 1.f;
    float sink = p.sink ? p.sink[h0 + own_head] * LOG2E : -INFINITY;
    const bool write_lse = (HeadTile == 32 || d_half == 0) && ((lane % 4) == 0);
    if (sink == INFINITY) {
      out_factor = 0.f;
      denominator = 1.f;
      if (write_lse) p.lse[size_t(token) * p.lse_stride + h0 + own_head] = INFINITY;
    } else if (sink != -INFINITY) {
      float shift = fmaxf(row_m, sink);
      out_factor = isfinite(row_m) ? exp2f(row_m - shift) : 0.f;
      denominator = row_l * out_factor + exp2f(sink - shift);
      if (write_lse)
        p.lse[size_t(token) * p.lse_stride + h0 + own_head] =
            (shift + log2f(denominator)) * p.lse_scale;
    } else if (write_lse) {
      p.lse[size_t(token) * p.lse_stride + h0 + own_head] =
          row_l > 0.f ? (row_m + log2f(row_l)) * p.lse_scale : -INFINITY;
    }
    // Mega=false writes BF16 context. Mega=true applies inverse RoPE to the
    // normalized BF16 context, then emits FP8 output and one scale per 32 features.
    // Whole inactive PV warps have exited; output stores need no head predicates.
    float norm = denominator > 0.f ? out_factor / denominator : 0.f;
    float norm0 = __shfl_sync(0xffffffff, norm, (lane % 4) * 8);
    float norm1 = __shfl_sync(0xffffffff, norm, (lane % 4) * 8 + 4);
#pragma unroll
    for (int group = 0; group < OutGroups; ++group) {
      float vals[8];
#pragma unroll
      for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          auto coord = tOcO(v, group * 2 + m, 0);
          int d = get<0>(coord) + d_half * 256;
          float x = to_float(to_bf16(rO(v, group * 2 + m, 0) * (v % 2 == 0 ? norm0 : norm1)));
          if constexpr (Mega) {
            float y = __shfl_xor_sync(0xffffffff, x, 4);
            vals[m * 4 + v] = mega_rotate<false>(x, y, d, cs, true);
          } else {
            int h = h0 + get<1>(coord);
            p.bf16_output[(size_t(token) * p.heads + h) * 512 + d] = to_bf16(x);
          }
        }
      }
      if constexpr (Mega) {
#pragma unroll
        for (int head_col = 0; head_col < 2; ++head_col) {
          float amax = 1.e-4f;
#pragma unroll
          for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(vals[j * 2 + head_col]));
#pragma unroll
          for (int delta = 4; delta <= 16; delta *= 2)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, delta));
          uint32_t bits = (__float_as_uint(amax / 448.f) + 0x007fffff) & 0x7f800000;
          float inv = __uint_as_float(0x7f000000u - bits);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int m = j / 2, v = (j % 2) * 2 + head_col;
            auto coord = tOcO(v, group * 2 + m, 0);
            int d = get<0>(coord), h = h0 + get<1>(coord);
            size_t offset = (size_t(token) * p.heads + h) * 512 + d;
            p.output[offset] = quantize_e4m3_byte(vals[j * 2 + head_col] * inv);
            if ((d % 32) == 0) p.scales[offset / 32] = bits >> 23;
          }
        }
      }
    }
  } else {
    CUTE_INVALID_CONTROL_PATH("Unreachable prefill role");
  }
}
}  // namespace flashinfer::sparse_mla_sm120::cute_prefill::integrated
