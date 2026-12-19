/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Fused direct-land NVFP4 sentinel dispatch + cooperative multi-CTA routing and
// fused permuted MoE finalize + sentinel BF16 combine kernels.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "flashinfer/comm/moe_alltoall_sentinel_fused.cuh"
#include "tensorrt_llm/common/envUtils.h"

namespace flashinfer {
namespace moe_alltoall_sentinel {
namespace {

using tensorrt_llm::common::launchWithPdlWhenEnabled;

#if MOE_A2A_SENTINEL_COMPILE

__device__ __forceinline__ int load_acquire_gpu(int const* ptr) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ void store_release_gpu(int* ptr, int v) {
  asm volatile("st.release.gpu.global.s32 [%0], %1;" ::"l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void store_relaxed_sys(void* ptr, uint4 v) {
  asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(ptr), "r"(v.x), "r"(v.y),
               "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void store_cg(void* ptr, uint4 v) {
  asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 load_vec(void const* ptr) {
  return *reinterpret_cast<uint4 const*>(ptr);
}

__device__ __forceinline__ void unpack_bf16x8(uint4 v, float (&f)[8]) {
  uint32_t const w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f[2 * i] = __uint_as_float(w[i] << 16);
    f[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
  }
}

__device__ __forceinline__ uint4 pack_bf16x8(float const (&f)[8]) {
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __nv_bfloat162 h = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
    w[i] = *reinterpret_cast<uint32_t*>(&h);
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ void list_target_ranks_fused(int32_t const* topk_target_ranks, int t,
                                                        int top_k, int* s_tsrc, int* s_tn) {
  int const lane = threadIdx.x;
  int const r = (lane < top_k) ? topk_target_ranks[static_cast<int64_t>(t) * top_k + lane] : -1;
  uint32_t const valid = __ballot_sync(0xffffffffu, r >= 0);
  if (r >= 0) {
    uint32_t const below = (1u << lane) - 1u;
    s_tsrc[__popc(valid & below)] = r;
  }
  if (lane == 0) *s_tn = __popc(valid);
}

template <bool PUBLISH_SCRATCH>
__device__ __forceinline__ void warp_scan_local_expert_tiles(FusedDispatchParams const& p,
                                                             int const* s_cnt, int* s_off,
                                                             int const lane, int const tile_log2) {
  int const c0 = lane < p.num_local ? s_cnt[lane] : 0;
  int const c1 = lane + 32 < p.num_local ? s_cnt[lane + 32] : 0;
  int const c2 = lane + 64 < p.num_local ? s_cnt[lane + 64] : 0;
  int const c3 = lane + 96 < p.num_local ? s_cnt[lane + 96] : 0;
  int const k0 = (c0 + (1 << tile_log2) - 1) >> tile_log2;
  int const k1 = (c1 + (1 << tile_log2) - 1) >> tile_log2;
  int const k2 = (c2 + (1 << tile_log2) - 1) >> tile_log2;
  int const k3 = (c3 + (1 << tile_log2) - 1) >> tile_log2;
  int i0 = k0, i1 = k1, i2 = k2, i3 = k3;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int const v0 = __shfl_up_sync(0xffffffffu, i0, d);
    int const v1 = __shfl_up_sync(0xffffffffu, i1, d);
    int const v2 = __shfl_up_sync(0xffffffffu, i2, d);
    int const v3 = __shfl_up_sync(0xffffffffu, i3, d);
    if (lane >= d) {
      i0 += v0;
      i1 += v1;
      i2 += v2;
      i3 += v3;
    }
  }
  int const tot0 = __shfl_sync(0xffffffffu, i0, 31);
  int const tot1 = tot0 + __shfl_sync(0xffffffffu, i1, 31);
  int const tot2 = tot1 + __shfl_sync(0xffffffffu, i2, 31);
  int const o0 = i0 - k0;
  int const o1 = tot0 + i1 - k1;
  int const o2 = tot1 + i2 - k2;
  int const o3 = tot2 + i3 - k3;
  s_off[lane] = o0;
  s_off[lane + 32] = o1;
  s_off[lane + 64] = o2;
  s_off[lane + 96] = o3;
  if constexpr (PUBLISH_SCRATCH) {
    if (lane < p.num_local) p.scratch[kFusedScratchOffOffset + lane] = o0 << tile_log2;
    if (lane + 32 < p.num_local) p.scratch[kFusedScratchOffOffset + lane + 32] = o1 << tile_log2;
    if (lane + 64 < p.num_local) p.scratch[kFusedScratchOffOffset + lane + 64] = o2 << tile_log2;
    if (lane + 96 < p.num_local) p.scratch[kFusedScratchOffOffset + lane + 96] = o3 << tile_log2;
  }
  if (lane == 31) {
    int const total = tot2 + i3;
    s_off[kFusedMaxLocalExperts] = total;
    *p.s_nne = total;
    *p.s_total = total << tile_log2;
  }
}

template <int THREADS>
__device__ __forceinline__ void publish_routing_tiles(FusedDispatchParams const& p,
                                                      int const* s_cnt, int const* s_off,
                                                      int const tid, int const tile_log2) {
  int const total = s_off[kFusedMaxLocalExperts];
  for (int c = tid; c < total; c += THREADS) {
    int e = 0;
    while (e + 1 < p.num_local && s_off[e + 1] <= c) ++e;
    int const lim1 = (c + 1) << tile_log2;
    int const lim = min(lim1, (s_off[e] << tile_log2) + s_cnt[e]);
    if (c < p.s_cta_cap) {
      p.s_cta_batch[c] = e;
      p.s_cta_mn[c] = lim;
    }
    for (int row = lim; row < lim1; ++row)
      if (row < p.s_p2t_cap) p.s_p2t[row] = -1;
  }
  for (int e = tid; e < p.num_experts; e += THREADS) {
    int const le = e - p.local_offset;
    p.s_ntpe[e] = (le >= 0 && le < p.num_local) ? s_cnt[le] : 0;
  }
}

// Cooperative multi-CTA routing (R CTAs, blockIdx.x in [0, R)).
// CTA r handles source ranks src = r, r + R, ... and writes into a strictly
// disjoint slice of p.s_list. Supports up to kFusedMaxLocalExperts (128).
template <int TOPK, int THREADS>
__device__ __forceinline__ void route_cta_mcta(FusedDispatchParams const& p, int const r) {
  constexpr int IDV = topk_row_vectors(TOPK);
  constexpr int ROWB = 16 * IDV;
  constexpr int VPT = (THREADS >= 256) ? 4 : 8;

  __shared__ int s_cnt[kFusedMaxLocalExperts];
  __shared__ int s_base[kFusedMaxLocalExperts];
  __shared__ int s_off[kFusedMaxLocalExperts + 1];
  __shared__ int s_set, s_target_ready, s_nloc, s_is_last;

  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const ep = p.ep_size;
  int const me = p.ep_rank;
  int const T = p.T;
  int const R = p.route_ctas;
  int const ranks_per_cta = ep / R;

  wait_for_previous_kernel();
  if (tid < kFusedMaxLocalExperts) {
    s_cnt[tid] = 0;
    s_base[tid] = 0;
  }
  if (tid == 0) {
    int const epoch = load_volatile_int(p.round_state + kEpoch);
    s_set = epoch & 1;
    s_target_ready = epoch + 1;
    s_nloc = 0;
    s_is_last = 0;
  }
  __syncthreads();

  int const set = s_set;
  int const target_ready = s_target_ready;
  uint8_t const* const ids_rows =
      p.fi_ws0 + static_cast<int64_t>(me) * p.fi_stride + p.ids_offset + set * p.ids_set_bytes;
  uint32_t const inv = static_cast<uint32_t>(p.invalid_id);

  // Disjoint slice of s_list for CTA r: capacity = 2 * ranks_per_cta * T * TOPK ints.
  int32_t* const my_list = p.s_list + static_cast<int64_t>(r) * (2 * ranks_per_cta * T * TOPK);

  int const items = ranks_per_cta * T * IDV;
  long long const wait_start = clock64();
  bool timed_out = false;

  for (int base = 0; base < items && !timed_out; base += THREADS * VPT) {
    uint4 vals[VPT];
    uint32_t pending = 0;
#pragma unroll
    for (int j = 0; j < VPT; ++j) {
      int const i = base + j * THREADS + tid;
      vals[j] = splat(inv);
      if (i >= items) continue;
      int const local_r = i / (T * IDV);
      int const src = r + local_r * R;
      int const t = (i / IDV) % T;
      int const v = i % IDV;
      if (src == me) {
        if (t < p.n_local_tokens) {
          uint32_t w[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            int const k = 4 * v + q;
            w[q] = k < TOPK ? static_cast<uint32_t>(p.ids_in[static_cast<int64_t>(t) * TOPK + k])
                            : inv;
          }
          vals[j] = make_uint4(w[0], w[1], w[2], w[3]);
        }
      } else {
        pending |= 1u << j;
      }
    }
    for (int spins = 1; pending; ++spins) {
      uint4 got[VPT];
#pragma unroll
      for (int j = 0; j < VPT; ++j) {
        if (!((pending >> j) & 1u)) continue;
        int const i = base + j * THREADS + tid;
        int const local_r = i / (T * IDV);
        int const src = r + local_r * R;
        int const t = (i / IDV) % T;
        int const v = i % IDV;
        got[j] = load_volatile(ids_rows + landing_row(ep, src, t) * ROWB + v * 16);
      }
#pragma unroll
      for (int j = 0; j < VPT; ++j) {
        if (((pending >> j) & 1u) && has_arrived(got[j], kIdsSentinel)) {
          vals[j] = got[j];
          pending &= ~(1u << j);
        }
      }
      if (pending && (spins & 63) == 0 && clock64() - wait_start > p.timeout_cycles) {
        timed_out = true;
        break;
      }
    }
#pragma unroll
    for (int j = 0; j < VPT; ++j) {
      int const i = base + j * THREADS + tid;
      if (i >= items) continue;
      int const local_r = i / (T * IDV);
      int const src = r + local_r * R;
      int const t = (i / IDV) % T;
      int const v = i % IDV;
      uint32_t const w[4] = {vals[j].x, vals[j].y, vals[j].z, vals[j].w};
      int64_t const ent0 = (static_cast<int64_t>(src) * T + t) * TOPK + 4 * v;
      if constexpr (TOPK % 4 == 0) {
        *reinterpret_cast<int4*>(p.s_e2p + ent0) = make_int4(-1, -1, -1, -1);
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        int const k = 4 * v + q;
        if (k >= TOPK) continue;
        if constexpr (TOPK % 4 != 0) p.s_e2p[ent0 + q] = -1;
        int const le = static_cast<int>(w[q]) - p.local_offset;
        if (w[q] != kIdsSentinel && le >= 0 && le < p.num_local) {
          int const lrank = atomicAdd(&s_cnt[le], 1);
          int const at = atomicAdd(&s_nloc, 1);
          my_list[2 * at] = static_cast<int>(ent0 + q);
          my_list[2 * at + 1] = (le << 24) | lrank;
        }
      }
    }
  }
  if (timed_out)
    report_and_trap(p.round_state, me, "timed out waiting for peer ids (fused dispatch route)");
  __syncthreads();

  int const tile_log2 = p.tile_log2;

  if (R == 1) {
    if (tid < 32) warp_scan_local_expert_tiles<false>(p, s_cnt, s_off, lane, tile_log2);
    __syncthreads();
    publish_routing_tiles<THREADS>(p, s_cnt, s_off, tid, tile_log2);
    int const nloc = s_nloc;
    for (int i = tid; i < nloc; i += THREADS) {
      int const ent = my_list[2 * i];
      int const code = my_list[2 * i + 1];
      int const perm = (s_off[code >> 24] << tile_log2) + (code & 0xFFFFFF);
      p.s_e2p[ent] = perm;
      if (perm < p.s_p2t_cap) p.s_p2t[perm] = p.p2_expanded ? ent : ent / TOPK;
    }
    return;
  }

  // Multi-CTA Phase 2: aggregate per-CTA counts into device scratch.
  if (tid < p.num_local) {
    int const c = s_cnt[tid];
    s_base[tid] = (c > 0) ? atomicAdd(p.scratch + kFusedScratchCountOffset + tid, c) : 0;
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    int const prev = atomicAdd(p.scratch + kFusedScratchDoneOffset, 1);
    s_is_last = (prev == R - 1) ? 1 : 0;
  }
  __syncthreads();

  if (s_is_last) {
    if (tid < p.num_local) {
      s_cnt[tid] = p.scratch[kFusedScratchCountOffset + tid];
      p.scratch[kFusedScratchCountOffset + tid] = 0;
    }
    if (tid == 0) p.scratch[kFusedScratchDoneOffset] = 0;
    __syncthreads();

    if (tid < 32) warp_scan_local_expert_tiles<true>(p, s_cnt, s_off, lane, tile_log2);
    __threadfence();
    __syncthreads();
    if (tid == 0) store_release_gpu(p.scratch + kFusedScratchReadyOffset, target_ready);

    publish_routing_tiles<THREADS>(p, s_cnt, s_off, tid, tile_log2);
    __syncthreads();
    if (tid < p.num_local) s_off[tid] <<= tile_log2;
    __syncthreads();
  } else {
    if (tid == 0) {
      for (int spins = 1;; ++spins) {
        if (load_acquire_gpu(p.scratch + kFusedScratchReadyOffset) == target_ready) break;
        if ((spins & 63) == 0 && clock64() - wait_start > p.timeout_cycles) {
          timed_out = true;
          break;
        }
      }
    }
    if (timed_out)
      report_and_trap(p.round_state, me, "timed out waiting for multi-CTA route publish");
    __syncthreads();
    if (tid < p.num_local) s_off[tid] = p.scratch[kFusedScratchOffOffset + tid];
    __syncthreads();
  }

  // Multi-CTA Phase 3: each routing CTA scatters its own local entries.
  int const nloc = s_nloc;
  for (int i = tid; i < nloc; i += THREADS) {
    int const ent = my_list[2 * i];
    int const code = my_list[2 * i + 1];
    int const le = code >> 24;
    int const perm = s_off[le] + s_base[le] + (code & 0xFFFFFF);
    p.s_e2p[ent] = perm;
    if (perm < p.s_p2t_cap) p.s_p2t[perm] = p.p2_expanded ? ent : ent / TOPK;
  }
}

#endif  // MOE_A2A_SENTINEL_COMPILE

// ============================================================================
// Direct-land NVFP4 sentinel dispatch + optional concurrent multi-CTA routing.
// ============================================================================
template <int TOPK, int THREADS>
__global__ void __launch_bounds__(THREADS)
    moeA2ASentinelFusedDispatchKernel(FusedDispatchParams const p) {
#if MOE_A2A_SENTINEL_COMPILE
  constexpr int IDV = topk_row_vectors(TOPK);
  constexpr int ROWB = 16 * IDV;

  // Routing CTAs occupy blockIdx.x in [0, p.route_ctas) so they are Wave-0 co-resident.
  int const r_ctas = p.has_slot ? p.route_ctas : 0;
  if (static_cast<int>(blockIdx.x) < r_ctas) {
    route_cta_mcta<TOPK, THREADS>(p, static_cast<int>(blockIdx.x));
    __syncthreads();
    allow_next_kernel();
    return;
  }

  int const blk = static_cast<int>(blockIdx.x) - r_ctas;
  int const tid = threadIdx.x;
  int const lane = tid & 31;
  int const t = blk / p.blocks_per_token;
  int const chunk = blk % p.blocks_per_token;
  int const vec = chunk * THREADS + tid;
  int const row_vectors = p.payload_vectors + p.scale_vectors;
  int const ep = p.ep_size;
  int const me = p.ep_rank;
  int const T = p.T;

  __shared__ unsigned long long s_target_mask, s_mask;
  __shared__ int s_set, s_nsrc;
  __shared__ __align__(16) uint32_t s_ids_row[4 * IDV];
  __shared__ __align__(16) uint32_t s_w_row[4 * IDV];
  __shared__ int s_src[kMaxRanks];

  wait_for_previous_kernel();
  bool const tok = t < p.n_local_tokens;
  if (tid < 32) {
    int epoch = 0;
    if (lane == 0) epoch = load_volatile_int(p.round_state + kEpoch);
    uint32_t weight = 0;
    if (chunk == 0 && tok && lane < TOPK) weight = p.w_in[static_cast<int64_t>(t) * TOPK + lane];
    int expert = -1;
    int rank = -1;
    if (tok && lane < TOPK) {
      expert = p.ids_in[static_cast<int64_t>(t) * TOPK + lane];
      rank = (expert >= 0 && expert < p.num_experts) ? expert / p.experts_per_rank : -1;
    }
    uint32_t const same = __match_any_sync(0xffffffffu, rank);
    int const target_rank = (rank >= 0 && __ffs(same) - 1 == lane) ? rank : -1;
    uint32_t const lo = __reduce_or_sync(0xffffffffu, rank >= 0 && rank < 32 ? 1u << rank : 0u);
    uint32_t const hi = __reduce_or_sync(0xffffffffu, rank >= 32 ? 1u << (rank - 32) : 0u);
    uint32_t const inv = static_cast<uint32_t>(p.invalid_id);
    if (lane < 4 * IDV) {
      uint32_t const id = static_cast<uint32_t>(expert);
      s_ids_row[lane] = lane < TOPK ? canonicalize_expert_id(id, inv) : inv;
      s_w_row[lane] = lane < TOPK ? canonicalize_word(weight) : 0u;
    }
    if (chunk == 0 && tok && lane < TOPK)
      p.topk_target_ranks[static_cast<int64_t>(t) * TOPK + lane] = target_rank;
    if (lane == 0) {
      s_set = epoch & 1;
      s_target_mask =
          static_cast<unsigned long long>(lo) | (static_cast<unsigned long long>(hi) << 32);
      s_mask = 0ull;
    }
  }
  __syncthreads();
  uint64_t const tm = s_target_mask;
  int const set = s_set;
  int64_t const my_row = static_cast<int64_t>(me) * T + t;

  // D3: ring-rotated ids + weights push so peer traffic spreads across destinations.
  if (chunk == 0) {
    uint4 const no_target = splat(static_cast<uint32_t>(p.invalid_id));
    int64_t const land = landing_row(ep, me, t) * ROWB;
    int const rot_d3 = (me + t) % ep;
    for (int item = tid; item < ep * IDV; item += THREADS) {
      int const raw_peer = item / IDV;
      int const v = item % IDV;
      int const peer = (raw_peer + rot_d3) % ep;
      bool const is_target = (tm >> peer) & 1ull;
      uint4 const ids = is_target ? reinterpret_cast<uint4 const*>(s_ids_row)[v] : no_target;
      if (peer == me) {
        uint32_t const words[4] = {ids.x, ids.y, ids.z, ids.w};
        uint4 const wv = reinterpret_cast<uint4 const*>(s_w_row)[v];
        uint32_t const wwords[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          int const k = 4 * v + q;
          if (k >= TOPK) continue;
          p.recv_ids[my_row * TOPK + k] = static_cast<int32_t>(words[q]);
          if (is_target) {
            p.recv_w[my_row * TOPK + k] = wwords[q];
            if (p.has_slot) p.s_w[my_row * TOPK + k] = wwords[q];
          }
        }
        continue;
      }
      uint8_t* const pw = p.fi_ws0 + static_cast<int64_t>(peer) * p.fi_stride + land + v * 16;
      store_relaxed_sys(pw + p.ids_offset + set * p.ids_set_bytes, ids);
      if (is_target)
        store_relaxed_sys(pw + p.weights_offset, reinterpret_cast<uint4 const*>(s_w_row)[v]);
    }
  }

  // D2: ring-rotated canonical NVFP4 payload + scale push directly into landing rows.
  if (tm && vec < row_vectors) {
    bool const pay = vec < p.payload_vectors;
    uint4 v;
    int64_t off;
    if (pay) {
      v = *reinterpret_cast<uint4 const*>(p.hs + static_cast<int64_t>(t) * p.payload_row_bytes +
                                          vec * 16);
      v = make_uint4(canonicalize_fp4x8(v.x), canonicalize_fp4x8(v.y), canonicalize_fp4x8(v.z),
                     canonicalize_fp4x8(v.w));
      off = p.pay_offset + my_row * p.payload_row_bytes + vec * 16;
    } else {
      int const sv = vec - p.payload_vectors;
      v = *reinterpret_cast<uint4 const*>(p.hs_scale + static_cast<int64_t>(t) * p.scale_row_bytes +
                                          sv * 16);
      v = make_uint4(canonicalize_word(v.x), canonicalize_word(v.y), canonicalize_word(v.z),
                     canonicalize_word(v.w));
      off = p.scale_offset + my_row * p.scale_row_bytes + sv * 16;
    }
    int const rot = (me + t) % ep;
    uint64_t const ep_mask = (ep == 64) ? ~0ull : ((1ull << ep) - 1ull);
    uint64_t m_rot = (rot == 0) ? tm : (((tm >> rot) | (tm << (ep - rot))) & ep_mask);
    for (; m_rot;) {
      int const d = pop_lowest_rank(m_rot);
      int const dst_r = (d + rot >= ep) ? (d + rot - ep) : (d + rot);
      uint8_t* const dst = p.fr_ws0 + static_cast<int64_t>(dst_r) * p.fr_stride + off;
      if (dst_r == me) {
        *reinterpret_cast<uint4*>(dst) = v;
      } else {
        store_relaxed_sys(dst, v);
      }
    }
  }

  // D4: poll peer ids rows.
  if (tid == 0 && ((tm >> me) & 1ull)) atomicOr(&s_mask, 1ull << me);
  bool timed_out = false;
  long long const wait_start = clock64();
  if (tid < ep * IDV) {
    int const src = tid / IDV;
    int const v = tid % IDV;
    if (src != me) {
      uint8_t const* const addr = p.fi_ws0 + static_cast<int64_t>(me) * p.fi_stride + p.ids_offset +
                                  set * p.ids_set_bytes + landing_row(ep, src, t) * ROWB + v * 16;
      uint4 ids;
      for (int spins = 1;; ++spins) {
        ids = load_volatile(addr);
        if (has_arrived(ids, kIdsSentinel)) break;
        if ((spins & 63) == 0 && clock64() - wait_start > p.timeout_cycles) {
          timed_out = true;
          break;
        }
      }
      if (!timed_out) {
        uint32_t const inv = static_cast<uint32_t>(p.invalid_id);
        if (ids.x != inv || ids.y != inv || ids.z != inv || ids.w != inv)
          atomicOr(&s_mask, 1ull << src);
        uint32_t const words[4] = {ids.x, ids.y, ids.z, ids.w};
        int64_t const row = static_cast<int64_t>(src) * T + t;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          int const k = 4 * v + q;
          if (k >= TOPK) continue;
          if (chunk == 0) p.recv_ids[row * TOPK + k] = static_cast<int32_t>(words[q]);
        }
      }
    }
  }
  if (timed_out)
    report_and_trap(p.round_state, me, "timed out waiting for peer ids (fused dispatch)");
  __syncthreads();
  uint64_t const mask = s_mask;
  if (chunk == 0 && tid == 0) {
    p.recv_source_mask[t] = mask;
    p.rearm_mask[t] = mask;
  }
  if (tid < 32) list_sources(mask & ~(1ull << me), s_src, &s_nsrc);
  __syncthreads();
  int const nsrc = s_nsrc;

  // D6: poll, copy and re-arm weights rows.
  if (chunk == 0 && tid < nsrc * IDV) {
    int const src = s_src[tid / IDV];
    int const v = tid % IDV;
    uint8_t* const addr = p.fi_ws0 + static_cast<int64_t>(me) * p.fi_stride + p.weights_offset +
                          landing_row(ep, src, t) * ROWB + v * 16;
    uint4 w;
    for (int spins = 1;; ++spins) {
      w = load_volatile(addr);
      if (has_arrived(w, kDataSentinel)) break;
      if ((spins & 63) == 0 && clock64() - wait_start > p.timeout_cycles) {
        timed_out = true;
        break;
      }
    }
    if (!timed_out) {
      uint32_t const words[4] = {w.x, w.y, w.z, w.w};
      int64_t const row = static_cast<int64_t>(src) * T + t;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        int const k = 4 * v + q;
        if (k >= TOPK) continue;
        p.recv_w[row * TOPK + k] = words[q];
        if (p.has_slot) p.s_w[row * TOPK + k] = words[q];
      }
      store_volatile(addr, splat(kDataSentinel));
    }
  }
  if (timed_out)
    report_and_trap(p.round_state, me, "timed out waiting for peer weights (fused dispatch)");

  // D5: poll landed NVFP4 payload + scale rows in-place.
  if (vec < row_vectors && nsrc > 0) {
    bool const pay = vec < p.payload_vectors;
    int64_t const rb = pay ? p.payload_row_bytes : p.scale_row_bytes;
    uint8_t const* const col =
        p.fr_ws0 + static_cast<int64_t>(me) * p.fr_stride +
        (pay ? p.pay_offset + static_cast<int64_t>(vec) * 16
             : p.scale_offset + static_cast<int64_t>(vec - p.payload_vectors) * 16);
    uint32_t const sentinel = pay ? kFusedNvfp4DataSentinel : kDataSentinel;
    for (int first = 0; first < nsrc && !timed_out; first += 8) {
      int const n = min(8, nsrc - first);
      uint8_t const* addr[8];
#pragma unroll
      for (int j = 0; j < 8; ++j)
        addr[j] = j < n ? col + (static_cast<int64_t>(s_src[first + j]) * T + t) * rb : col;
      uint32_t pending = (1u << n) - 1u;
      for (int spins = 1; pending; ++spins) {
        uint4 v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
          if ((pending >> j) & 1u) v[j] = load_volatile(addr[j]);
#pragma unroll
        for (int j = 0; j < 8; ++j)
          if (((pending >> j) & 1u) && has_arrived(v[j], sentinel)) pending &= ~(1u << j);
        if (pending && (spins & 63) == 0 && clock64() - wait_start > p.timeout_cycles) {
          timed_out = true;
          break;
        }
      }
    }
  }
  if (timed_out)
    report_and_trap(p.round_state, me, "timed out waiting for peer rows (fused dispatch)");
  allow_next_kernel();
#else
  __trap();
#endif
}

// ============================================================================
// Re-arm direct-land NVFP4 landing rows (and ids + epoch when !REARM_ONLY).
// ============================================================================
template <int TOPK, int THREADS, bool REARM_ONLY>
__global__ void __launch_bounds__(THREADS)
    moeA2ASentinelFusedDispatchCloseKernel(FusedDispatchCloseParams const p) {
#if MOE_A2A_SENTINEL_COMPILE
  constexpr int IDV = topk_row_vectors(TOPK);
  constexpr int ROWB = 16 * IDV;
  int const tid = threadIdx.x;
  __shared__ int s_set;
  wait_for_previous_kernel();
  int set = 0;
  if constexpr (!REARM_ONLY) {
    if (tid == 0) s_set = load_volatile_int(p.round_state + kEpoch) & 1;
    __syncthreads();
    set = s_set;
  }
  uint8_t* const ids_rows = REARM_ONLY ? nullptr
                                       : (p.fi_ws0 + static_cast<int64_t>(p.ep_rank) * p.fi_stride +
                                          p.ids_offset + set * p.ids_set_bytes);
  uint8_t* const fr = p.fr_ws0 + static_cast<int64_t>(p.ep_rank) * p.fr_stride;
  int const rv = p.payload_vectors + p.scale_vectors;
  for (int t = static_cast<int>(blockIdx.x); t < p.T; t += static_cast<int>(gridDim.x)) {
    if constexpr (!REARM_ONLY) {
      for (int item = tid; item < p.ep_size * IDV; item += THREADS) {
        int const src = item / IDV;
        int const v = item % IDV;
        if (src == p.ep_rank) continue;
        store_cg(ids_rows + landing_row(p.ep_size, src, t) * ROWB + v * 16, splat(kIdsSentinel));
      }
    }
    for (uint64_t m = p.rearm_mask[t]; m;) {
      int64_t const row = static_cast<int64_t>(pop_lowest_rank(m)) * p.T + t;
      for (int v = tid; v < rv; v += THREADS) {
        if (v < p.payload_vectors) {
          store_cg(fr + p.pay_offset + row * p.payload_row_bytes + v * 16,
                   splat(kFusedNvfp4DataSentinel));
        } else {
          store_cg(fr + p.scale_offset + row * p.scale_row_bytes + (v - p.payload_vectors) * 16,
                   splat(kDataSentinel));
        }
      }
    }
  }
  __syncthreads();
  if constexpr (!REARM_ONLY) {
    if (tid == 0) {
      __threadfence_system();
      int const prev = atomicAdd(p.round_state + kFinishedCombineBlocks, 1);
      if (prev == static_cast<int>(gridDim.x) - 1) {
        atomicExch(p.round_state + kFinishedCombineBlocks, 0);
        atomicAdd(p.round_state + kEpoch, 1);
      }
    }
  } else {
    if (tid == 0) __threadfence_system();
  }
  allow_next_kernel();
#else
  __trap();
#endif
}

// ============================================================================
// Fused permuted MoE finalize + sentinel BF16 combine + optional residual add.
// Every CTA pushes all its chunks for token t before polling peer partials.
// ============================================================================
template <int TOPK, int SOURCE_LANES, int CHUNKS_PER_CTA>
__global__ void __launch_bounds__(kNumThreads, 8)
    moeA2ASentinelFusedFinalizeCombineKernel(FusedFinalizeCombineParams const p) {
#if MOE_A2A_SENTINEL_COMPILE
  int const ctas_per_token = p.blocks_per_token / CHUNKS_PER_CTA;
  int const lane = (SOURCE_LANES == 1) ? 0 : (static_cast<int>(blockIdx.x) % SOURCE_LANES);
  int const cta_chunk = (static_cast<int>(blockIdx.x) / SOURCE_LANES) % ctas_per_token;
  int const t = static_cast<int>(blockIdx.x) / (SOURCE_LANES * ctas_per_token);
  int const tid = threadIdx.x;
  constexpr int kMaxPerLane = kMaxRanks / SOURCE_LANES;

  __shared__ int s_src[kMaxPerLane];
  __shared__ int s_n;
  __shared__ int s_idx[kMaxPerLane][TOPK];
  __shared__ float s_w[kMaxPerLane][TOPK];

  // Prologue (before PDL wait): routing metadata was published before GEMM1.
  if (tid < 32) {
    uint64_t const all = p.recv_source_mask[t];
    bool const own = (all >> p.ep_rank) & 1ull;
    uint64_t const mask = all & ~(1ull << p.ep_rank);
    int const first = own ? 1 : 0;
    uint32_t const low = static_cast<uint32_t>(mask);
    uint32_t const high = static_cast<uint32_t>(mask >> 32);
    uint32_t const below = (1u << tid) - 1u;
    if ((low >> tid) & 1u) {
      int const j = first + __popc(low & below);
      if constexpr (SOURCE_LANES == 1) {
        s_src[j] = tid;
      } else {
        if (j % SOURCE_LANES == lane) s_src[j / SOURCE_LANES] = tid;
      }
    }
    if ((high >> tid) & 1u) {
      int const j = first + __popc(low) + __popc(high & below);
      if constexpr (SOURCE_LANES == 1) {
        s_src[j] = 32 + tid;
      } else {
        if (j % SOURCE_LANES == lane) s_src[j / SOURCE_LANES] = 32 + tid;
      }
    }
    if (tid == 0) {
      if (own && lane == 0) s_src[0] = p.ep_rank;
      int const total = first + __popc(low) + __popc(high);
      if constexpr (SOURCE_LANES == 1) {
        s_n = total;
      } else {
        s_n = total > lane ? (total - lane + SOURCE_LANES - 1) / SOURCE_LANES : 0;
      }
    }
  }
  __syncthreads();
  int const n = s_n;
  for (int i = tid; i < n * TOPK; i += kNumThreads) {
    int const j = i / TOPK;
    int const k = i % TOPK;
    int64_t const r = static_cast<int64_t>(s_src[j]) * p.T + t;
    s_idx[j][k] = p.idx[r * TOPK + k];
    s_w[j][k] = p.weights_fp32
                    ? static_cast<float const*>(p.weights)[r * TOPK + k]
                    : __bfloat162float(static_cast<__nv_bfloat16 const*>(p.weights)[r * TOPK + k]);
  }
  __syncthreads();

  // Wait for GEMM2 output.
  wait_for_previous_kernel();

  // Push phase: finalize in ascending top-k slot order and send all chunks owned by this CTA.
  int64_t const row_bytes = static_cast<int64_t>(p.H) * 2;
#pragma unroll
  for (int ci = 0; ci < CHUNKS_PER_CTA; ++ci) {
    int const chunk = cta_chunk * CHUNKS_PER_CTA + ci;
    int const vec = chunk * kNumThreads + tid;
    if (vec * 8 < p.H) {
      for (int j = 0; j < n; ++j) {
        uint4 v[TOPK];
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
          int const pi = s_idx[j][k];
          if (pi >= 0)
            v[k] = load_vec(p.rows + static_cast<int64_t>(pi) * p.row_stride_bytes + vec * 16);
        }
        float acc[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = 0.f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
          if (s_idx[j][k] < 0) continue;
          float x[8];
          unpack_bf16x8(v[k], x);
          float const w = s_w[j][k];
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[e] = __fmaf_rn(w, x[e], acc[e]);
        }
        uint4 const out = pack_bf16x8(acc);
        int const s = s_src[j];
        if (s == p.ep_rank) {
          *reinterpret_cast<uint4*>(p.own_out + (static_cast<int64_t>(s) * p.T + t) * row_bytes +
                                    vec * 16) = out;
        } else {
          uint8_t* const dst = p.ws0 + static_cast<int64_t>(s) * p.ws_stride + p.combine_offset +
                               (static_cast<int64_t>(p.ep_rank) * p.T + t) * row_bytes + vec * 16;
          store_volatile(dst, canonicalize_partial(out));
        }
      }
    }
  }

  // Receive phase: poll peer combine landings, reduce in FP32, re-arm, and fold optional residual.
  __shared__ int s_tsrc[TOPK > 8 ? TOPK : 8];
  __shared__ int s_tn;
  if (lane == 0 && t < p.local_num_tokens) {
    if (tid < 32) list_target_ranks_fused(p.topk_target_ranks, t, TOPK, s_tsrc, &s_tn);
    __syncthreads();
    int const tn = s_tn;
    bool timed_out = false;
    long long const wait_start = clock64();
    uint4 const sentinel = splat(kDataSentinel);
#pragma unroll
    for (int ci = 0; ci < CHUNKS_PER_CTA; ++ci) {
      int const chunk = cta_chunk * CHUNKS_PER_CTA + ci;
      int const vec = chunk * kNumThreads + tid;
      if (vec * 8 < p.H && !timed_out) {
        float acc[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = 0.f;
        for (int i = 0; i < tn && !timed_out; ++i) {
          int const r = s_tsrc[i];
          int64_t const row_off = (static_cast<int64_t>(r) * p.T + t) * row_bytes + vec * 16;
          uint4 got;
          if (r == p.ep_rank) {
            got = load_vec(p.own_out + row_off);
          } else {
            uint8_t* const addr = p.my_combine_landing + row_off;
            for (int spins = 1;; ++spins) {
              got = load_volatile(addr);
              if (has_arrived(got, kDataSentinel)) break;
              if ((spins & 63) == 0 && clock64() - wait_start > p.timeout_cycles) {
                timed_out = true;
                break;
              }
            }
            if (!timed_out) store_volatile(addr, sentinel);
          }
          if (!timed_out) {
            float x[8];
            unpack_bf16x8(got, x);
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] = __fadd_rn(acc[e], x[e]);
          }
        }
        if (!timed_out) {
          uint4 routed = (tn > 0) ? pack_bf16x8(acc) : make_uint4(0u, 0u, 0u, 0u);
          if (p.residual != nullptr) {
            uint4 const res = *reinterpret_cast<uint4 const*>(
                p.residual + static_cast<int64_t>(t) * p.residual_stride_bytes + vec * 16);
            float a[8], b[8];
            unpack_bf16x8(routed, a);
            unpack_bf16x8(res, b);
#pragma unroll
            for (int e = 0; e < 8; ++e) a[e] = __fadd_rn(b[e], a[e]);
            routed = pack_bf16x8(a);
          }
          *reinterpret_cast<uint4*>(p.output + (static_cast<int64_t>(t) * p.H) * 2 + vec * 16) =
              routed;
        }
      }
    }
    if (timed_out)
      report_and_trap(p.round_state, p.ep_rank, "timed out waiting for a peer (fused combine)");
  }

  allow_next_kernel();

  __syncthreads();
  if (tid == 0) {
    __threadfence();
    int const prev = atomicAdd(p.counters + t, 1);
    if (prev == ctas_per_token * SOURCE_LANES - 1) {
      p.recv_source_mask[t] = 0ull;
      p.counters[t] = 0;
    }
  }
#else
  __trap();
#endif
}

template <int TOPK, int SOURCE_LANES, int CHUNKS_PER_CTA>
void launch_finalize_combine_cfg(FusedFinalizeCombineParams const& p, bool enable_pdl,
                                 cudaStream_t stream) {
  int const ctas_per_token = p.blocks_per_token / CHUNKS_PER_CTA;
  launchWithPdlWhenEnabled(
      "moeA2ASentinelFusedFinalizeCombineKernel", enable_pdl,
      moeA2ASentinelFusedFinalizeCombineKernel<TOPK, SOURCE_LANES, CHUNKS_PER_CTA>,
      dim3(p.T * ctas_per_token * SOURCE_LANES), dim3(kNumThreads), 0, stream, p);
}

template <int TOPK>
void launch_finalize_combine_topk(FusedFinalizeCombineParams const& p, int source_lanes,
                                  bool enable_pdl, cudaStream_t stream) {
  bool const two_chunks = (p.blocks_per_token % 2) == 0 && p.T > 64;
  if (source_lanes == 1) {
    if (two_chunks) {
      launch_finalize_combine_cfg<TOPK, 1, 2>(p, enable_pdl, stream);
    } else {
      launch_finalize_combine_cfg<TOPK, 1, 1>(p, enable_pdl, stream);
    }
  } else if (source_lanes == 2) {
    if (two_chunks) {
      launch_finalize_combine_cfg<TOPK, 2, 2>(p, enable_pdl, stream);
    } else {
      launch_finalize_combine_cfg<TOPK, 2, 1>(p, enable_pdl, stream);
    }
  } else {
    launch_finalize_combine_cfg<TOPK, 4, 1>(p, enable_pdl, stream);
  }
}

template <int THREADS>
void launch_fused_dispatch_impl(FusedDispatchParams const& p, int top_k, bool enable_pdl,
                                cudaStream_t stream) {
  dim3 const grid(p.T * p.blocks_per_token + (p.has_slot ? p.route_ctas : 0));
  dim3 const block(THREADS);
  switch (top_k) {
    case 8:
      launchWithPdlWhenEnabled("moeA2ASentinelFusedDispatchKernel", enable_pdl,
                               moeA2ASentinelFusedDispatchKernel<8, THREADS>, grid, block, 0,
                               stream, p);
      break;
    case 6:
      launchWithPdlWhenEnabled("moeA2ASentinelFusedDispatchKernel", enable_pdl,
                               moeA2ASentinelFusedDispatchKernel<6, THREADS>, grid, block, 0,
                               stream, p);
      break;
    default:
      launchWithPdlWhenEnabled("moeA2ASentinelFusedDispatchKernel", enable_pdl,
                               moeA2ASentinelFusedDispatchKernel<4, THREADS>, grid, block, 0,
                               stream, p);
      break;
  }
}

template <int THREADS, bool REARM_ONLY>
void launch_fused_close_impl(FusedDispatchCloseParams const& p, int top_k, bool enable_pdl,
                             cudaStream_t stream) {
  dim3 const grid(p.T);
  dim3 const block(THREADS);
  switch (top_k) {
    case 8:
      launchWithPdlWhenEnabled("moeA2ASentinelFusedDispatchCloseKernel", enable_pdl,
                               moeA2ASentinelFusedDispatchCloseKernel<8, THREADS, REARM_ONLY>, grid,
                               block, 0, stream, p);
      break;
    case 6:
      launchWithPdlWhenEnabled("moeA2ASentinelFusedDispatchCloseKernel", enable_pdl,
                               moeA2ASentinelFusedDispatchCloseKernel<6, THREADS, REARM_ONLY>, grid,
                               block, 0, stream, p);
      break;
    default:
      launchWithPdlWhenEnabled("moeA2ASentinelFusedDispatchCloseKernel", enable_pdl,
                               moeA2ASentinelFusedDispatchCloseKernel<4, THREADS, REARM_ONLY>, grid,
                               block, 0, stream, p);
      break;
  }
}

}  // namespace

void moe_a2a_sentinel_fused_dispatch_launch(FusedDispatchParams const& params, int top_k,
                                            int threads, bool enable_pdl, cudaStream_t stream) {
  if (threads == 256) {
    launch_fused_dispatch_impl<256>(params, top_k, enable_pdl, stream);
  } else {
    launch_fused_dispatch_impl<128>(params, top_k, enable_pdl, stream);
  }
}

void moe_a2a_sentinel_fused_dispatch_close_launch(FusedDispatchCloseParams const& params, int top_k,
                                                  int threads, bool rearm_only, bool enable_pdl,
                                                  cudaStream_t stream) {
  if (threads == 256) {
    if (rearm_only) {
      launch_fused_close_impl<256, true>(params, top_k, enable_pdl, stream);
    } else {
      launch_fused_close_impl<256, false>(params, top_k, enable_pdl, stream);
    }
  } else {
    if (rearm_only) {
      launch_fused_close_impl<128, true>(params, top_k, enable_pdl, stream);
    } else {
      launch_fused_close_impl<128, false>(params, top_k, enable_pdl, stream);
    }
  }
}

void moe_a2a_sentinel_fused_finalize_combine_launch(FusedFinalizeCombineParams const& params,
                                                    int source_lanes, bool enable_pdl,
                                                    cudaStream_t stream) {
  switch (params.topk) {
    case 8:
      launch_finalize_combine_topk<8>(params, source_lanes, enable_pdl, stream);
      break;
    case 6:
      launch_finalize_combine_topk<6>(params, source_lanes, enable_pdl, stream);
      break;
    case 4:
      launch_finalize_combine_topk<4>(params, source_lanes, enable_pdl, stream);
      break;
    case 2:
      launch_finalize_combine_topk<2>(params, source_lanes, enable_pdl, stream);
      break;
    case 1:
      launch_finalize_combine_topk<1>(params, source_lanes, enable_pdl, stream);
      break;
    default:
      FLASHINFER_CHECK(false,
                       "Unsupported top_k for fused sentinel finalize+combine: ", params.topk);
  }
}

}  // namespace moe_alltoall_sentinel
}  // namespace flashinfer
