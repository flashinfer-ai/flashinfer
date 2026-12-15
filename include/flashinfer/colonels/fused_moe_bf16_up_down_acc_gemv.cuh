#pragma once

#include <algorithm>
#include <cstring>
#include <cuda/ptx>
#include <type_traits>

#include "fused_moe_activation.cuh"
#include "fused_moe_helpers.cuh"

namespace moe_gemv {

__device__ __forceinline__ float2 unpack_bf16x2(uint32_t word) {
  __nv_bfloat162 values;
  memcpy(&values, &word, sizeof(values));
  return __bfloat1622float2(values);
}

__device__ __forceinline__ float dot2(float2 a, float2 b) { return a.x * b.x + a.y * b.y; }

struct InputVec {
  float2 v[4];

  __device__ __forceinline__ static InputVec load(const bf16* ptr) {
    const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    return {
        {unpack_bf16x2(raw.x), unpack_bf16x2(raw.y), unpack_bf16x2(raw.z), unpack_bf16x2(raw.w)}};
  }

  __device__ __forceinline__ float dot(uint4 wv) const {
    return dot2(v[0], unpack_bf16x2(wv.x)) + dot2(v[1], unpack_bf16x2(wv.y)) +
           dot2(v[2], unpack_bf16x2(wv.z)) + dot2(v[3], unpack_bf16x2(wv.w));
  }
};

template <int ROWS, int TILE, bool BLOCKED_WEIGHTS>
__device__ __forceinline__ void stage_weights(unsigned char* dst, const CUtensorMap* map,
                                              uint64_t* full, int row, int tile, int expert,
                                              uint64_t policy) {
  // Both layouts stage 64-column chunks in the same 128-byte swizzle.
  expect_bytes(full, ROWS * TILE * sizeof(bf16));
  if constexpr (BLOCKED_WEIGHTS) {
    load_async_4d_with_policy(dst, map, full, 0, row, tile * (TILE / 64), expert, policy);
  } else {
    for (int chunk = 0; chunk < TILE / 64; ++chunk) {
      load_async_4d_with_policy(dst + chunk * ROWS * 128, map, full, tile * TILE + chunk * 64, row,
                                0, expert, policy);
    }
  }
}

template <int BN, int BK, int WARPS, int STAGES, moe_activation::Kind ACTIVATION,
          bool BLOCKED_WEIGHTS>
__global__ __launch_bounds__((WARPS + 1) * 32, 1) void up_activation(
    const bf16* x, const __grid_constant__ CUtensorMap tensor_map_w13, bf16* intermediate,
    bf16* out_to_clear, ColonelsRoutingIds topk_ids, ColonelsRoutingWeights topk_weights, int top_k,
    int N, int K, int num_experts, float scaling_factor,
    typename moe_activation::Traits<ACTIVATION>::Params activation_params, int M,
    bool weight_eviction) {
  using Activation = moe_activation::Traits<ACTIVATION>;
  constexpr int UP_FACTOR = Activation::GATED ? 2 : 1;
  constexpr int ROWS = BN / WARPS;
  constexpr int VEC_ELEMS = 16 / int(sizeof(bf16));
  constexpr int STEPS = (BK / VEC_ELEMS > 32) ? (BK / VEC_ELEMS) / 32 : 1;
  constexpr int STEP_K = BK / STEPS;
  constexpr int LANES = STEP_K / VEC_ELEMS;
  constexpr int GROUPS = 32 / LANES;
  constexpr int ACC_ROWS = ROWS / GROUPS;
  constexpr bool WARP_SHUFFLE_EPILOGUE = (LANES < 32) && (ROWS % 16 == 0);
  constexpr int GROUP_ROWS = 16 / GROUPS;
  static_assert(BK == 64 || BK == 128 || BK == 256 || BK == 512);
  static_assert(BN % WARPS == 0 && BN % 16 == 0);
  static_assert(ROWS % GROUPS == 0 && ACC_ROWS > 0);
  static_assert(LANES == 32 ? (ROWS % 4 == 0 && BN <= 128)
                            : (LANES == 16 ? ROWS % 8 == 0 : ROWS % 16 == 0));
  // DOWN can prefetch weights while UP produces the activations it will wait for.
  cudaTriggerProgrammaticLaunchCompletion();
  // DOWN waits for all UP blocks. Clear before any exits, even for fully masked rows.
  if (out_to_clear) {
    const size_t block = size_t(blockIdx.y) * gridDim.x + blockIdx.x;
    const size_t stride = size_t(gridDim.x) * gridDim.y * blockDim.x;
    const size_t vectors = size_t(M) * (K / 8);
    for (size_t i = block * blockDim.x + threadIdx.x; i < vectors; i += stride)
      reinterpret_cast<uint4*>(out_to_clear)[i] = make_uint4(0, 0, 0, 0);
  }
  int tile_id = blockIdx.x;
  int route = blockIdx.y;
  const int expert = topk_ids[route];
  // DOWN ignores invalid routes, so their scratch rows need not be initialized.
  if (expert < 0 || expert >= num_experts) return;
  const int token = route / top_k;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int block_row = tile_id * BN;
  extern __shared__ __align__(1024) unsigned char storage[];
  __shared__ uint64_t full[STAGES], empty[STAGES];
  if (threadIdx.x < STAGES) {
    init_barrier(full + threadIdx.x, 1, 0);
    init_barrier(empty + threadIdx.x, WARPS, 0);
  }
  cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
  __syncthreads();
  const int tiles = K / BK;
  if (warp == 0) {
    // Small UP tiles keep the ring resident alongside enough consumer warps.
    if (elect_sync()) {
      const uint64_t tma_policy = tma_cache_policy(weight_eviction);
      for (int tile = 0; tile < tiles; ++tile) {
        const int stage = tile % STAGES;
        if (tile >= STAGES) wait(empty + stage, ((tile / STAGES) - 1) & 1);
        unsigned char* stage_weights_ptr = storage + stage * (BN * BK * sizeof(bf16));
        stage_weights<BN, BK, BLOCKED_WEIGHTS>(stage_weights_ptr, &tensor_map_w13, full + stage,
                                               block_row, tile, expert, tma_policy);
      }
    }
    return;
  }

  const int first_row = block_row + (warp - 1) * ROWS;
  intermediate += size_t(route) * (N / UP_FACTOR) + first_row / UP_FACTOR;
  float acc[ACC_ROWS] = {};
  const int lane_k = (lane % LANES) * VEC_ELEMS;
  const int base_chunk = lane_k / 64;
  const int col_bytes = (lane_k % 64) * int(sizeof(bf16));
  for (int tile = 0; tile < tiles; ++tile) {
    const int stage = tile % STAGES;
    const unsigned char* stage_weights_ptr = storage + stage * (BN * BK * sizeof(bf16));
    const int base_k = tile * BK + lane_k;
    // Input loads are independent of TMA's ready barrier; prefetch all steps before waiting.
    InputVec xv_buf[STEPS];
    for (int s = 0; s < STEPS; ++s) {
      const int k = base_k + s * STEP_K;
      xv_buf[s] = InputVec::load(x + size_t(token) * K + k);
    }
    wait(full + stage, (tile / STAGES) & 1);
    for (int step = 0; step < STEPS; ++step) {
      const InputVec& xv = xv_buf[step];
      const int chunk = step * (STEP_K / 64) + base_chunk;
      for (int n = 0; n < ACC_ROWS; ++n) {
        const int local_row = WARP_SHUFFLE_EPILOGUE
                                  ? (warp - 1) * ROWS + (n / GROUP_ROWS) * 16 +
                                        (lane / LANES) * GROUP_ROWS + n % GROUP_ROWS
                                  : (warp - 1) * ROWS + (lane / LANES) * ACC_ROWS + n;
        const int offset = (chunk * BN + local_row) * 128 + col_bytes;
        const uint4 wv = *reinterpret_cast<const uint4*>(stage_weights_ptr + swizzle<3>(offset));
        acc[n] += xv.dot(wv);
      }
    }
    __syncwarp();
    if (lane == 0) arrive(empty + stage, 1);
  }
  for (int n = 0; n < ACC_ROWS; ++n) {
    for (int delta = LANES / 2; delta > 0; delta /= 2)
      acc[n] += __shfl_xor_sync(0xffffffff, acc[n], delta, LANES);
  }
  const float routing_scale = topk_weights[route] * scaling_factor;
  if constexpr (!WARP_SHUFFLE_EPILOGUE) {
    __shared__ float partial[BN];
    for (int n = 0; n < ACC_ROWS; ++n) {
      if (lane % LANES == 0) partial[(warp - 1) * ROWS + (lane / LANES) * ACC_ROWS + n] = acc[n];
    }
    // The producer has exited; only consumer warps exchange the gate/up sums.
    asm volatile("bar.sync 1, %0;" ::"n"(WARPS * 32) : "memory");
    if (warp == 1) {
      for (int i = lane; i < BN / UP_FACTOR; i += 32) {
        float value;
        if constexpr (Activation::GATED) {
          const int gate = (i / 8) * 16 + i % 8;
          value = moe_activation::apply<Activation>(partial[gate], partial[gate + 8],
                                                    activation_params);
        } else {
          value = moe_activation::apply<Activation>(partial[i], activation_params);
        }
        intermediate[i] = bf16(value * routing_scale);
      }
    }
  } else {
    using StoreVec = std::conditional_t<GROUP_ROWS == 8, uint4, uint2>;
    for (int i = 0; i < ROWS / 16; ++i) {
      __align__(sizeof(StoreVec)) bf16 packed[GROUP_ROWS];
      for (int j = 0; j < GROUP_ROWS; ++j) {
        float value;
        if constexpr (Activation::GATED) {
          // Gate/up rows are interleaved in groups of eight across the two warp halves.
          const float up = __shfl_xor_sync(0xffffffff, acc[i * GROUP_ROWS + j], 16);
          value = moe_activation::apply<Activation>(acc[i * GROUP_ROWS + j], up, activation_params);
        } else {
          value = moe_activation::apply<Activation>(acc[i * GROUP_ROWS + j], activation_params);
        }
        packed[j] = bf16(value * routing_scale);
      }
      if (lane % LANES == 0 && (!Activation::GATED || lane < 16)) {
        const int offset = i * (16 / UP_FACTOR) + (lane / LANES) * GROUP_ROWS;
        *reinterpret_cast<StoreVec*>(intermediate + offset) =
            *reinterpret_cast<const StoreVec*>(packed);
      }
    }
  }
}

template <int BK, int BN, int WARPS, int STAGES, bool BLOCKED_WEIGHTS>
__global__ __launch_bounds__((WARPS + 1) * 32, 1) void down_reduce(
    const bf16* intermediate, const __grid_constant__ CUtensorMap tensor_map_w2, bf16* out,
    ColonelsRoutingIds topk_ids, int top_k, int N, int K, int num_experts, bool weight_eviction) {
  static_assert(BN == 64 || BN == 128 || BN == 256);
  constexpr int ROWS = BK / WARPS;
  constexpr int VEC_ELEMS = 16 / int(sizeof(bf16));
  // Match lane groups to the valid columns, keeping 16-byte reads per lane.
  constexpr int LANES = BN / VEC_ELEMS;
  constexpr int GROUPS = 32 / LANES;
  static_assert(BK % WARPS == 0 && ROWS % GROUPS == 0 && ROWS > 0 && BK % 16 == 0);
  // Allow a following PDL-aware GEMM to start while DOWN reduces the output.
  cudaTriggerProgrammaticLaunchCompletion();
  int tile_id = blockIdx.x;
  int route = blockIdx.y;
  const int expert = topk_ids[route];
  if (expert < 0 || expert >= num_experts) return;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int first_row = tile_id * BK;
  const int tiles = (N + BN - 1) / BN;
  extern __shared__ __align__(1024) unsigned char storage[];
  __shared__ uint64_t full[STAGES], empty[STAGES];
  __shared__ __align__(16) bf16 result[BK];
  if (threadIdx.x < STAGES) {
    init_barrier(full + threadIdx.x, 1, 0);
    init_barrier(empty + threadIdx.x, WARPS, 0);
  }
  cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
  __syncthreads();

  if (warp == 0) {
    // This warp only stages weights. It can fill the ring before UP finishes.
    if (elect_sync()) {
      const uint64_t tma_policy = tma_cache_policy(weight_eviction);
      for (int tile = 0; tile < tiles; ++tile) {
        const int stage = tile % STAGES;
        if (tile >= STAGES) wait(empty + stage, ((tile / STAGES) - 1) & 1);
        unsigned char* stage_weights_ptr = storage + stage * (BK * BN * sizeof(bf16));
        if (BLOCKED_WEIGHTS && N % 64 == 0)
          stage_weights<BK, BN, true>(stage_weights_ptr, &tensor_map_w2, full + stage, first_row,
                                      tile, expert, tma_policy);
        else
          stage_weights<BK, BN, false>(stage_weights_ptr, &tensor_map_w2, full + stage, first_row,
                                       tile, expert, tma_policy);
      }
    }
  } else {
    // Only consumers access activations, after the PDL dependency is satisfied.
    cudaGridDependencySynchronize();
    const int consumer = warp - 1;
    const bf16* hidden = intermediate + size_t(route) * N;
    float acc[ROWS / GROUPS] = {};
    const int k = (lane % LANES) * VEC_ELEMS;
    const int chunk = k / 64;
    const int col_bytes = (k % 64) * int(sizeof(bf16));
    for (int tile = 0; tile < tiles; ++tile) {
      const int stage = tile % STAGES;
      const int column = tile * BN + k;
      const unsigned char* stage_weights_ptr = storage + stage * (BK * BN * sizeof(bf16));
      // Start activation loads before waiting for the matching TMA weight tile.
      InputVec xv{};
      if (column < N) xv = InputVec::load(hidden + column);
      wait(full + stage, (tile / STAGES) & 1);
      if (column < N) {
        for (int n = 0; n < ROWS / GROUPS; ++n) {
          const int local_row = consumer * ROWS + n * GROUPS + lane / LANES;
          const int offset = (chunk * BK + local_row) * 128 + col_bytes;
          const uint4 packed =
              *reinterpret_cast<const uint4*>(stage_weights_ptr + swizzle<3>(offset));
          acc[n] += xv.dot(packed);
        }
      }
      // Each consumer warp releases its rows only after all its shared reads finish.
      __syncwarp();
      if (lane == 0) arrive(empty + stage, 1);
    }
    for (int n = 0; n < ROWS / GROUPS; ++n) {
      float value = acc[n];
      for (int delta = LANES / 2; delta > 0; delta /= 2)
        value += __shfl_xor_sync(0xffffffff, value, delta, LANES);
      if (lane % LANES == 0) result[consumer * ROWS + n * GROUPS + lane / LANES] = bf16(value);
    }
  }
  cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
  __syncthreads();
  if (warp == 1 && elect_sync()) {
    cuda::ptx::cp_reduce_async_bulk(cuda::ptx::space_global, cuda::ptx::space_shared,
                                    cuda::ptx::op_add, out + size_t(route / top_k) * K + first_row,
                                    result, BK * sizeof(bf16));
    cuda::ptx::cp_async_bulk_commit_group();
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
}

template <bool BLOCKED_WEIGHTS, int WARPS, int STAGES, typename Up, typename Down, typename Params>
bool launch(Up up, Down down, int bn, int up_bk, int bk, int down_bn, const bf16* x, bf16* w1,
            bf16* w2, bf16* out, bf16* intermediate, ColonelsRoutingIds ids,
            ColonelsRoutingWeights weights, int top_k, int m, int n, int k, int i, int experts,
            float scale, Params params, bool clear_output, bool weight_eviction,
            cudaStream_t stream) {
  constexpr int max_grid_y = 65535;
  if (top_k <= 0 || top_k > max_grid_y || k % up_bk || k % bk || n % bn) return false;
  CUtensorMap up_map{}, down_map{};
  auto encode = [&](CUtensorMap* map, bf16* weight, int rows, int cols, int tile_rows,
                    int tile_cols) {
    if constexpr (BLOCKED_WEIGHTS) {
      return encode_bf16_weight_map(map, weight, experts, rows, cols, tile_rows, tile_cols);
    } else {
      return encode_bf16_weight_map_row_major(map, weight, experts, rows, cols, tile_rows);
    }
  };
  if (!encode(&up_map, w1, n, k, bn, up_bk) ||
      !(i % 64 == 0 ? encode(&down_map, w2, k, i, bk, down_bn)
                    : encode_bf16_weight_map_row_major(&down_map, w2, experts, k, i, bk)))
    return false;

  const int up_bytes = bn * up_bk * STAGES * sizeof(bf16);
  const int down_bytes = bk * down_bn * STAGES * sizeof(bf16);
  gpuErrchk(cudaFuncSetAttribute(up, cudaFuncAttributeMaxDynamicSharedMemorySize, up_bytes));
  gpuErrchk(cudaFuncSetAttribute(down, cudaFuncAttributeMaxDynamicSharedMemorySize, down_bytes));
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t up_config{};
  up_config.blockDim = dim3((WARPS + 1) * 32);
  up_config.dynamicSmemBytes = up_bytes;
  up_config.stream = stream;
  cudaLaunchConfig_t down_config = up_config;
  down_config.dynamicSmemBytes = down_bytes;
  down_config.attrs = &attr;
  down_config.numAttrs = 1;

  // Keep every token's routes in one grid so UP clears each output row exactly once.
  const int tokens_per_grid = max_grid_y / top_k;
  for (int first = 0; first < m;) {
    const int count = std::min(m - first, tokens_per_grid);
    const size_t route = size_t(first) * top_k;
    const size_t row = size_t(first) * k;
    up_config.gridDim = dim3(n / bn, count * top_k);
    down_config.gridDim = dim3(k / bk, count * top_k);
    gpuErrchk(cudaLaunchKernelEx(&up_config, up, x + row, up_map, intermediate + route * i,
                                 clear_output ? out + row : nullptr, ids + route, weights + route,
                                 top_k, n, k, experts, scale, params, count, weight_eviction));
    gpuErrchk(cudaLaunchKernelEx(&down_config, down, intermediate + route * i, down_map, out + row,
                                 ids + route, top_k, i, k, experts, weight_eviction));
    first += count;
  }
  return true;
}

}  // namespace moe_gemv
