// SPDX-License-Identifier: Apache-2.0
// Small-T FP8 Down+Inject for H <= 11264 and T <= small_rows_cap<H>().
// A 16-CTA cluster keeps all token tiles in each CTA. The register-ring
// fallback retains the small-path numerical contract for larger H or when
// the launch stream's resources cannot schedule such a cluster.
//
// Down is a large-K, narrow-N GEMM (K = 4H, N = L + 4, M = T): K is split over
// a 16-CTA cluster (four ranks per branch) and partial dots meet through DSMEM.
//  * One grid of 16 * ceil((L + 4) / 64) CTAs for every T. A grid per 8-token
//    tile re-read the weights once per tile and, at 2 CTAs/SM (at most 14
//    resident 16-CTA clusters on GB300), ran 18 clusters in two waves at T > 16.
//    Here all NT tiles reuse one register copy of the weights; registers grow
//    with NT, not the cluster count.
//  * The CTA's branch and K slice for every token, zero-filled past T, and the
//    carried sums are staged with one L1-allocating cp.async group (one round
//    trip). Token rows are skewed by 16 bytes so the eight rows of an MMA B
//    fragment fall in distinct banks; fragments are read in K order.
//  * The two K-half warps of a column group add their partials in shared memory
//    before sending: half the remote stores and owner partials.
//  * Epilogue: warp j < NT reduces token tile j of the CTA's owned columns.
#pragma once
#include <cooperative_groups.h>

#include <algorithm>
#include <type_traits>

#include "weight_only.cuh"

namespace flashinfer::hc_sum::w8a16::down_nt {

constexpr int kClusterSize = 16;
constexpr int kColumns = 64;  // output channels per cluster
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kSplit = kClusterSize / detail::kBranches;  // K parts per branch
constexpr int kOwned = kColumns / kClusterSize;           // columns reduced per CTA
static_assert(kOwned * detail::kTokenTile == 32, "one owner warp");

__device__ __forceinline__ uint32_t smem_addr(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint32_t mapa_rank(uint32_t addr, uint32_t rank) {
  uint32_t out;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(out) : "r"(addr), "r"(rank));
  return out;
}

// Self-sends also take this path: PTX ISA 9.3 allows a shared::cluster target
// in the executing CTA of a multi-CTA cluster.
__device__ __forceinline__ void st_async_v2(uint32_t dst, float a, float b, uint32_t bar) {
  asm volatile(
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" ::"r"(
          dst),
      "f"(a), "f"(b), "r"(bar)
      : "memory");
}

__device__ __forceinline__ void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}

__device__ __forceinline__ void cluster_wait_acquire() {
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(bar)), "r"(count)
               : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_addr(bar)),
               "r"(bytes)
               : "memory");
}

// Cluster-scope acquire: the completing transactions are peers' st.async,
// whose complete_tx releases at cluster scope.
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred done;\n"
      "WAIT_%=:\n"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 done, [%0], %1;\n"
      "@!done bra WAIT_%=;\n"
      "}\n" ::"r"(smem_addr(bar)),
      "r"(parity)
      : "memory");
}

template <bool NoAllocate>
__device__ __forceinline__ void load_weight_stream(uint32_t (&dst)[4], const uint8_t* src,
                                                   bool valid) {
  if constexpr (!NoAllocate) {
    detail::load_weight(dst, src, valid);
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = 0u;
    if (valid) {
      asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                   : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
                   : "l"(src));
    }
  }
}

// A lane holds the raw weights of its warp's whole K range (H / 8) in
// registers: H / 64 words. The largest H whose NT <= 3 instances still compile
// without spills (sm_103a, CUDA 13.3: 220/240/252 registers); from H = 12288
// the NT = 3 instance spills, so larger H keeps the register-ring kernel.
constexpr int kMaxHidden = 11264;

// Token rows of the small-T path per H. All token tiles share one
// register copy of the weights (H / 64 words per lane) next to 16 accumulators
// per tile: without spills up to NT = 10 at H = 2560, 8 at 4096 and 6 at 6144
// (sm_103a, CUDA 13.3), with the dynamic plus static shared memory within 227 KB.
template <int H>
constexpr int small_rows_cap() {
  return H <= 2560 ? 80 : H <= 4096 ? 64 : H <= 6144 ? 48 : detail::kMaxRows;
}
constexpr int kMaxSmallRows = 80;  // over all H

// L1-allocating 16-byte copy; src_bytes = 0 zero-fills the destination.
__device__ __forceinline__ void cp_async_ca16(uint32_t dst, const void* src, uint32_t src_bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(src_bytes)
               : "memory");
}

template <int H>
__host__ __device__ constexpr int slice_row_bytes() {
  return H / kSplit * 2 + 16;
}

template <int H, int NT>
__global__ void __launch_bounds__(kThreads)
    down_nt_kernel(const detail::DownParams __grid_constant__ p) {
  using namespace detail;
  static_assert(H >= 512 && H % 512 == 0 && H <= kMaxHidden);
  static_assert(NT >= 1 && NT * kTokenTile <= kMaxSmallRows);
  constexpr int kKW = 2;      // weight rows per lane: g and g + 8
  constexpr int kKH = 2;      // warps splitting one column group's K
  constexpr int kChains = 4;  // independent accumulators per token tile
  constexpr int kGroups = kWarps / kKH;
  constexpr int kSlice = H / kSplit;
  constexpr int kWarpK = kSlice / kKH;
  constexpr int kSteps = kWarpK / kStepK;
  constexpr int kTokens = NT * kTokenTile;
  constexpr int kRowBytes = slice_row_bytes<H>();
  constexpr uint32_t kInboxBytes = kClusterSize * kOwned * kTokens * sizeof(float);
  static_assert(kGroups * 8 * kKW == kColumns && kSteps * kStepK == kWarpK);
  // Token tiles per epilogue warp (the K-half 0 warps): w, w + kGroups, ...
  constexpr int kEpiTiles = (NT + kGroups - 1) / kGroups;

  extern __shared__ __align__(16) uint8_t s_act[];  // [kTokens][kRowBytes]
  // [source rank][owned column][token], written only by peers' st.async.
  __shared__ __align__(16) float inbox[kClusterSize][kOwned][kTokens];
  __shared__ __align__(16) float s_sum[kTokens][kBranches];
  __shared__ __align__(16) float2 s_pair[kGroups][kKW][NT][32];
  __shared__ __align__(8) uint64_t reduce_done;

  // Scheduling only: dependents' griddepcontrol.wait still waits for this grid.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  const int rank = int(cooperative_groups::this_cluster().block_rank());
  const int branch = rank / kSplit;
  const int part = rank % kSplit;
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int g = lane / 4;
  const int quad = lane % 4;
  const int cg = warp % kGroups;
  const int kh = warp / kGroups;
  const int outputs = p.lowrank + kBranches;
  const int n0 = int(blockIdx.x / kClusterSize) * kColumns;
  const int k0 = part * kSlice;

  // Immutable raw weights, all in flight before the dependency wait. Channels
  // past L + 4 load zero from a clamped row; every lane runs every MMA.
  uint32_t weights[kSteps][kKW][4];
#pragma unroll
  for (int i = 0; i < kKW; ++i) {
    const int n = n0 + 8 * kKW * cg + g + 8 * i;
    const bool valid = n < outputs;
    const uint8_t* w = p.qdown + (int64_t(branch) * p.npad + min(n, outputs - 1)) * H + k0 +
                       kh * kWarpK + 16 * quad;
#pragma unroll
    for (int b = 0; b < kSteps; ++b) load_weight_stream<true>(weights[b][i], w + b * kStepK, valid);
  }

  // Epilogue warp w < min(NT, kGroups) reduces token tiles w, w + kGroups, ...:
  // lane reduces owned column lane / 8 for token 8j + lane % 8 of tile j.
  const bool epi = warp < NT && warp < kGroups;
  const int oc = lane / kTokenTile;
  const int out_n = n0 + kOwned * rank + oc;
  float scale[kBranches] = {};
  if (epi && out_n < outputs) {
#pragma unroll
    for (int c = 0; c < kBranches; ++c) scale[c] = __ldg(p.scales + int64_t(c) * p.npad + out_n);
  }

  if (tid == 0) {
    mbar_init(&reduce_done, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  // Publishes the initialization only; the paired wait precedes the first
  // remote store, so peers' arrival overlaps this CTA's MMAs.
  cluster_arrive_relaxed();

  // Activations and carried sums may still be produced on this stream.
  asm volatile("griddepcontrol.wait;" ::: "memory");
  constexpr int kChunks = kSlice / 8;
  const uint32_t act = smem_addr(s_act);
  for (int c = tid; c < kTokens * kChunks; c += kThreads) {
    const int t = c / kChunks;
    const int k8 = c - t * kChunks;
    const bool valid = t < p.rows;
    cp_async_ca16(act + t * kRowBytes + k8 * 16,
                  p.residual + (int64_t(valid ? t : 0) * kBranches + branch) * H + k0 + k8 * 8,
                  valid ? 16u : 0u);
  }
  for (int t = tid; t < p.rows; t += kThreads) {
    cp_async_ca16(smem_addr(&s_sum[t][0]), p.sums + int64_t(t) * kBranches, 16u);
  }
  // The barrier's only arrival. Peers' bytes may land earlier (pending tx goes
  // negative); the phase cannot complete before this arrival.
  if (tid == 0) mbar_arrive_expect_tx(&reduce_done, kInboxBytes);
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  float inv[kEpiTiles][kBranches] = {};
  if (epi && out_n < outputs) {
#pragma unroll
    for (int i = 0; i < kEpiTiles; ++i) {
      const int out_t = (warp + i * kGroups) * kTokenTile + lane % kTokenTile;
      if (out_t < p.rows) {
#pragma unroll
        for (int c = 0; c < kBranches; ++c) {
          inv[i][c] = rsqrtf(s_sum[out_t][c] * (1.0f / H) + p.eps);
        }
      }
    }
  }

  // B fragment word i of tile j = elements 16q + 2i, 2i + 1 of token row 8j + g:
  // the K order of mma_k64. MMA u of step b accumulates into chain (4b + u) % 4.
  float acc[NT][kChains][4] = {};
#pragma unroll
  for (int b = 0; b < kSteps; ++b) {
    uint32_t x[NT][8];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const uint8_t* src =
          s_act + (j * kTokenTile + g) * kRowBytes + (kh * kWarpK + b * kStepK + 16 * quad) * 2;
      const uint4 lo = *reinterpret_cast<const uint4*>(src);
      const uint4 hi = *reinterpret_cast<const uint4*>(src + 16);
      x[j][0] = lo.x;
      x[j][1] = lo.y;
      x[j][2] = lo.z;
      x[j][3] = lo.w;
      x[j][4] = hi.x;
      x[j][5] = hi.y;
      x[j][6] = hi.z;
      x[j][7] = hi.w;
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      uint32_t lo0, hi0, lo1, hi1;
      e4m3x4_to_bf16x4(weights[b][0][u], lo0, hi0);
      e4m3x4_to_bf16x4(weights[b][1][u], lo1, hi1);
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        mma_bf16(acc[j][(4 * b + u) % kChains], lo0, lo1, hi0, hi1, x[j][2 * u], x[j][2 * u + 1]);
      }
    }
  }

  // acc[j][c][2h + e] = channel row g + 8h, token 8j + 2q + e. Chains add in
  // order, then K half 0 adds K half 1.
  float dot[NT][kKW][2];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int h = 0; h < kKW; ++h) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        dot[j][h][e] = acc[j][0][2 * h + e];
#pragma unroll
        for (int c = 1; c < kChains; ++c) dot[j][h][e] += acc[j][c][2 * h + e];
      }
    }
  }
  if (kh == 1) {
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int h = 0; h < kKW; ++h) {
        s_pair[cg][h][j][lane] = make_float2(dot[j][h][0], dot[j][h][1]);
      }
    }
  }
  __syncthreads();
  // Every peer's reduce_done is initialized past this point.
  cluster_wait_acquire();
  if (kh == 1) return;
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int h = 0; h < kKW; ++h) {
      const float2 other = s_pair[cg][h][j][lane];
      dot[j][h][0] += other.x;
      dot[j][h][1] += other.y;
    }
  }
  // Every K-half 0 lane sends, including masked channels and tokens, so each
  // owner receives exactly kInboxBytes.
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int h = 0; h < kKW; ++h) {
      const int col = 8 * kKW * cg + g + 8 * h;
      const uint32_t dst_rank = col / kOwned;
      const uint32_t dst =
          mapa_rank(smem_addr(&inbox[rank][col % kOwned][j * kTokenTile + 2 * quad]), dst_rank);
      st_async_v2(dst, dot[j][h][0], dot[j][h][1], mapa_rank(smem_addr(&reduce_done), dst_rank));
    }
  }

  if (!epi) return;
  // Unconditional for every epilogue warp: peers' stores into this inbox must
  // complete before the CTA exits, even when none of its columns are outputs.
  mbar_wait(&reduce_done, 0);
  if (out_n >= outputs) return;
#pragma unroll
  for (int i = 0; i < kEpiTiles; ++i) {
    const int out_t = (warp + i * kGroups) * kTokenTile + lane % kTokenTile;
    if (out_t >= p.rows) break;  // later tiles are past T as well
    float raw = 0.0f;
#pragma unroll
    for (int c = 0; c < kBranches; ++c) {
      float branch_dot = 0.0f;
#pragma unroll
      for (int s = 0; s < kSplit; ++s) branch_dot += inbox[c * kSplit + s][oc][out_t];
      raw += branch_dot * scale[c] * inv[i][c];
    }
    const float x = 0.25f * raw;
    if (out_n < p.lowrank) {
      p.down[int64_t(out_t) * p.down_stride + out_n] = __float2bfloat16_rn(x * sigmoid(x));
    } else {
      p.alpha[out_t * kBranches + out_n - p.lowrank] = 2.0f * sigmoid(x);
    }
  }
}

namespace detail_launch {

template <int H, int NT>
cudaError_t configure(size_t& smem) {
  const auto kernel = down_nt_kernel<H, NT>;
  smem = size_t(NT) * detail::kTokenTile * slice_row_bytes<H>();
  // Clusters above 8 CTAs need a per-kernel opt-in. Setting it every launch is
  // idempotent, per current device, and not stream-ordered.
  cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  if (err == cudaSuccess) {
    err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
  }
  return err;
}

template <int H, int NT>
cudaError_t launch(const detail::DownParams& params, int64_t tiles, cudaStream_t stream) {
  size_t smem = 0;
  const cudaError_t err = configure<H, NT>(smem);
  if (err != cudaSuccess) return err;
  cudaLaunchAttribute attributes[2]{};
  attributes[0].id = cudaLaunchAttributeClusterDimension;
  attributes[0].val.clusterDim.x = kClusterSize;
  attributes[0].val.clusterDim.y = 1;
  attributes[0].val.clusterDim.z = 1;
  attributes[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attributes[1].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(unsigned(tiles * kClusterSize));
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = smem;
  config.stream = stream;
  config.attrs = attributes;
  config.numAttrs = 2;
  return cudaLaunchKernelEx(&config, down_nt_kernel<H, NT>, params);
}

// Query the launch stream: device-only caching misses resource partitions and
// a mutable process-wide cache would race between independent host callers.
template <int H, int NT>
bool cluster_supported(cudaStream_t stream) {
  size_t smem = 0;
  int clusters = 0;
  cudaError_t err = configure<H, NT>(smem);
  if (err == cudaSuccess) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim.x = kClusterSize;
    attr.val.clusterDim.y = 1;
    attr.val.clusterDim.z = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(kClusterSize);
    config.blockDim = dim3(kThreads);
    config.dynamicSmemBytes = smem;
    config.stream = stream;
    config.attrs = &attr;
    config.numAttrs = 1;
    err = cudaOccupancyMaxActiveClusters(&clusters, down_nt_kernel<H, NT>, &config);
  }
  if (err != cudaSuccess) (void)cudaGetLastError();
  return err == cudaSuccess && clusters > 0;
}

}  // namespace detail_launch

// The register kernel handles at most 24 rows per launch. Keep the same small-T
// arithmetic for the full fused-path envelope when clusters are unavailable.
template <int H>
cudaError_t launch_fallback(const nv_bfloat16* residual, const float* sums, const uint8_t* qdown,
                            const float* scales, nv_bfloat16* down, float* alpha, int rows,
                            int lowrank, int npad, int down_stride, float eps,
                            cudaStream_t stream) {
  if (rows < 0 || rows > small_rows_cap<H>()) return cudaErrorInvalidValue;
  for (int start = 0; start < rows; start += detail::kMaxRows) {
    const int count = std::min(rows - start, detail::kMaxRows);
    const cudaError_t err = w8a16::launch_down<H>(
        residual + int64_t(start) * 4 * H, sums + int64_t(start) * 4, qdown, scales,
        down + int64_t(start) * down_stride, alpha + int64_t(start) * 4, count, lowrank, npad,
        down_stride, eps, stream);
    if (err != cudaSuccess) return err;
  }
  return cudaSuccess;
}

// Same arguments, checks and outputs as w8a16::launch_down (up to FP32
// summation order), which it calls for H > kMaxHidden or when a 16-CTA cluster
// cannot be scheduled.
template <int H>
cudaError_t launch_down(const nv_bfloat16* residual, const float* sums, const uint8_t* qdown,
                        const float* scales, nv_bfloat16* down, float* alpha, int rows, int lowrank,
                        int npad, int down_stride, float eps, cudaStream_t stream) {
  static_assert(H > 0 && H % 512 == 0 && H <= 16384);
  using namespace detail;
  if constexpr (H > kMaxHidden) {
    if (rows > kMaxRows) return cudaErrorNotSupported;  // the ring kernel's limit
    return w8a16::launch_down<H>(residual, sums, qdown, scales, down, alpha, rows, lowrank, npad,
                                 down_stride, eps, stream);
  } else {
    const int64_t outputs = int64_t(lowrank) + kBranches;
    constexpr int kRowsCap = small_rows_cap<H>();
    if (rows < 0 || rows > kRowsCap || lowrank <= 0 || lowrank % kStepK != 0 || npad < outputs ||
        npad % 8 != 0 || down_stride < lowrank || !valid_eps(eps) || !aligned(residual, 16) ||
        !aligned(qdown, 16) || !aligned(sums, 16)) {
      return cudaErrorInvalidValue;
    }
    if (rows == 0) return cudaSuccess;
    // Keeps grid.x and the device-side channel index n0 + kColumns - 1 within int.
    const int64_t tiles = (outputs + kColumns - 1) / kColumns;
    if (tiles * kColumns > INT32_MAX) return cudaErrorInvalidValue;
    const DownParams params{residual, sums,    qdown, scales,      down, alpha,
                            rows,     lowrank, npad,  down_stride, eps};
    const auto fallback = [&]() -> cudaError_t {
      return launch_fallback<H>(residual, sums, qdown, scales, down, alpha, rows, lowrank, npad,
                                down_stride, eps, stream);
    };
    const auto run = [&](auto nt) -> cudaError_t {
      constexpr int NT = decltype(nt)::value;
      if constexpr (NT * kTokenTile > kRowsCap) {
        return cudaErrorInvalidValue;
      } else {
        if (!detail_launch::cluster_supported<H, NT>(stream)) return fallback();
        return detail_launch::launch<H, NT>(params, tiles, stream);
      }
    };
    switch (ceil_div(rows, kTokenTile)) {
      case 1:
        return run(std::integral_constant<int, 1>{});
      case 2:
        return run(std::integral_constant<int, 2>{});
      case 3:
        return run(std::integral_constant<int, 3>{});
      case 4:
        return run(std::integral_constant<int, 4>{});
      case 5:
        return run(std::integral_constant<int, 5>{});
      case 6:
        return run(std::integral_constant<int, 6>{});
      case 7:
        return run(std::integral_constant<int, 7>{});
      case 8:
        return run(std::integral_constant<int, 8>{});
      case 9:
        return run(std::integral_constant<int, 9>{});
      case 10:
        return run(std::integral_constant<int, 10>{});
      default:
        return cudaErrorInvalidValue;
    }
  }
}

}  // namespace flashinfer::hc_sum::w8a16::down_nt
