/*
 * Copyright (c) 2025 by FlashInfer team.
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
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <flashinfer/cutlass_utils.cuh>
#include <flashinfer/utils.cuh>
#include <optional>
#include <type_traits>
#include <utility>

#include "tvm_ffi_utils.h"

using namespace flashinfer;

#define DISPATCH_DLPACK_INPUT_OUTPUT_DTYPE(input_dtype, output_dtype, c_type_in, c_type_out, ...) \
  [&]() -> bool {                                                                                 \
    return DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(output_dtype, c_type_out, [&] {                    \
      return DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP8(input_dtype, c_type_in,                           \
                                                [&] { return __VA_ARGS__(); });                   \
    });                                                                                           \
  }()

#define DISPATCH_SCALE_GRANULARITY(scale_granularity_m, scale_granularity_n, scale_granularity_k, \
                                   SCALE_GRANULARITY_M, SCALE_GRANULARITY_N, SCALE_GRANULARITY_K, \
                                   ...)                                                           \
  [&]() -> bool {                                                                                 \
    /* SM120/SM121 Cooperative schedule uses 128x128x128 tile shape */                            \
    /* TODO (yongwww): PingPong schedule (64x128x128) will need additional dispatch logic */      \
    constexpr int SCALE_GRANULARITY_K = 128;                                                      \
    if (scale_granularity_k != 128) {                                                             \
      TVM_FFI_ICHECK(false)                                                                       \
          << "SM120/SM121 requires scale_granularity_k=128. CUTLASS enforces ScaleGranularityK "  \
             "must "                                                                              \
             "equal tile shape K dimension (128 for both Cooperative and PingPong schedules).";   \
      return false;                                                                               \
    }                                                                                             \
    /* Support (1,128,128) and (128,128,128) as per SM100's approach */                           \
    if (scale_granularity_m == 1 && scale_granularity_n == 128) {                                 \
      constexpr int SCALE_GRANULARITY_M = 1;                                                      \
      constexpr int SCALE_GRANULARITY_N = 128;                                                    \
      return __VA_ARGS__();                                                                       \
    } else if (scale_granularity_m == 128 && scale_granularity_n == 128) {                        \
      constexpr int SCALE_GRANULARITY_M = 128;                                                    \
      constexpr int SCALE_GRANULARITY_N = 128;                                                    \
      return __VA_ARGS__();                                                                       \
    }                                                                                             \
    TVM_FFI_ICHECK(false) << "SM120: Unsupported scale granularity combination ("                 \
                          << scale_granularity_m << "," << scale_granularity_n << ","             \
                          << scale_granularity_k << ")";                                          \
    return false;                                                                                 \
  }()

#define DISPATCH_SCALE_MAJOR_K(scale_major_mode, SCALE_MAJOR_K, ...) \
  [&]() -> bool {                                                    \
    if (scale_major_mode == "K") {                                   \
      constexpr bool SCALE_MAJOR_K = true;                           \
      return __VA_ARGS__();                                          \
    } else if (scale_major_mode == "MN") {                           \
      constexpr bool SCALE_MAJOR_K = false;                          \
      return __VA_ARGS__();                                          \
    }                                                                \
    TVM_FFI_ICHECK(false) << "Unsupported Scale Major Mode";         \
    return false;                                                    \
  }()

namespace flashinfer {
namespace gemm {

template <int ScaleGranularityM, int ScaleGranularityN, int ScaleGranularityK, bool ScaleMajorK,
          typename DTypeIn, typename DTypeOut>
cudaError_t CutlassGroupwiseScaledGEMMSM120(void* float_buffer, size_t float_buffer_size_in_bytes,
                                            DTypeIn* A_ptr, DTypeIn* B_ptr, float* SFA_ptr,
                                            float* SFB_ptr, DTypeOut* C_ptr, int m, int n, int k,
                                            int l, cudaStream_t stream);

template <int ScaleGranularityM, int ScaleGranularityN, int ScaleGranularityK, bool ScaleMajorK,
          int TileN, bool UseStreamK = false, typename DTypeIn, typename DTypeOut>
cudaError_t CutlassGroupwiseScaledGEMMSM120LowLatency(void* float_buffer,
                                                      size_t float_buffer_size_in_bytes,
                                                      DTypeIn* A_ptr, DTypeIn* B_ptr,
                                                      float* SFA_ptr, float* SFB_ptr,
                                                      DTypeOut* C_ptr, int m, int n, int k, int l,
                                                      cudaStream_t stream);

namespace {

// Largest M each swap-AB tile may serve, from #9464's sweep of 10 FP8 linear shapes on a
// 188-SM GPU; above kTileN64MaxM the 128x128 kernel runs.
constexpr int kTileN32MaxM = 32;
constexpr int kTileN64MaxM = 192;
constexpr int kBaselineTileN = 128;

// CUTLASS's deterministic Stream-K reduction holds one FP32 accumulator per element of the
// 128xTileN tile plus a barrier block per tile, on top of a fixed headroom.
constexpr size_t kSwapAbTileM = 128;
constexpr size_t kStreamKBarrierBytesPerTile = 256;
constexpr size_t kStreamKWorkspaceHeadroomBytes = 65536;

// A bogus count would silently steer the tile choice, so the query's own error goes back instead.
inline cudaError_t QueryActiveDeviceSmCount(int64_t& sm_count) {
  int device_id = 0;
  FLASHINFER_CUDA_CALL(cudaGetDevice(&device_id));
  int count = 0;
  FLASHINFER_CUDA_CALL(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device_id));
  if (count <= 0) {
    return cudaErrorInvalidValue;
  }
  sm_count = count;
  return cudaSuccess;
}

inline size_t StreamKWorkspaceBytes(int64_t tiles, int tile_n) {
  const size_t bytes_per_tile =
      kSwapAbTileM * static_cast<size_t>(tile_n) * sizeof(float) + kStreamKBarrierBytesPerTile;
  return static_cast<size_t>(tiles) * bytes_per_tile + kStreamKWorkspaceHeadroomBytes;
}

}  // namespace

// A narrow swap-AB tile runs only where it needs no more waves than the 128x128 kernel, the gate
// from #9464: a tile that adds a wave costs more than the rows it fills. Within that gate, a grid
// of exactly two waves of the 64-wide tile goes through the Stream-K scheduler as a whole, so the
// SMs that the partial wave would leave idle share the K loop with the full wave instead of
// waiting for it.
template <int ScaleGranularityM, int ScaleGranularityN, int ScaleGranularityK, bool ScaleMajorK,
          typename DTypeIn, typename DTypeOut>
cudaError_t SelectAndLaunchSM120Groupwise(void* float_buffer, size_t workspace_size_in_bytes,
                                          DTypeIn* A_ptr, DTypeIn* B_ptr, float* SFA_ptr,
                                          float* SFB_ptr, DTypeOut* D_ptr, int m, int n, int k,
                                          int l, cudaStream_t stream) {
  auto launch_baseline = [&]() {
    return CutlassGroupwiseScaledGEMMSM120<ScaleGranularityM, ScaleGranularityN, ScaleGranularityK,
                                           ScaleMajorK>(float_buffer, workspace_size_in_bytes,
                                                        A_ptr, B_ptr, SFA_ptr, SFB_ptr, D_ptr, m, n,
                                                        k, l, stream);
  };

  if constexpr (ScaleGranularityM != 1) {
    return launch_baseline();
  } else {
    if (m <= 0 || n <= 0 || k <= 0 || l <= 0) {
      return launch_baseline();
    }

    int64_t sm = 0;
    FLASHINFER_CUDA_CALL(QueryActiveDeviceSmCount(sm));
    const int64_t weight_tiles = ceil_div<int64_t>(n, kBaselineTileN) * l;
    auto grid_tiles = [&](int tile_n) { return weight_tiles * ceil_div<int64_t>(m, tile_n); };
    auto num_waves = [&](int64_t tiles) { return (tiles + sm - 1) / sm; };
    const int64_t baseline_waves = num_waves(grid_tiles(kBaselineTileN));

    auto launch_swap_ab = [&](auto tile_n_tag, auto use_stream_k_tag) {
      return CutlassGroupwiseScaledGEMMSM120LowLatency<
          ScaleGranularityM, ScaleGranularityN, ScaleGranularityK, ScaleMajorK,
          decltype(tile_n_tag)::value, decltype(use_stream_k_tag)::value>(
          float_buffer, workspace_size_in_bytes, A_ptr, B_ptr, SFA_ptr, SFB_ptr, D_ptr, m, n, k, l,
          stream);
    };

    // The first tile that is both narrow enough for this M and no slower in waves wins.
    auto try_swap_ab_tile = [&](auto tile_n_tag, int max_m) -> std::optional<cudaError_t> {
      constexpr int tile_n = decltype(tile_n_tag)::value;
      if (m > max_m) {
        return std::nullopt;
      }
      const int64_t tiles = grid_tiles(tile_n);
      if (num_waves(tiles) > baseline_waves) {
        return std::nullopt;
      }
      // Only the 64-wide tile reaches the scheduler: at 32 it loses to data-parallel in 10 of its
      // 20 firing cells (Qwen n=34816 k=5120, m=1..32, each +1.8% to +4.6%).
      if constexpr (tile_n == 64) {
        const bool two_waves = tiles > sm && tiles <= 2 * sm;
        if (two_waves && workspace_size_in_bytes >= StreamKWorkspaceBytes(tiles, tile_n)) {
          const cudaError_t status = launch_swap_ab(tile_n_tag, std::true_type{});
          if (status == cudaSuccess) {
            return status;
          }
          // cudaErrorInsufficientDriver is the header's "the workspace cannot hold the reduction"
          // and cudaErrorNotSupported is CUTLASS's "this tile I cannot implement": neither is a
          // failed run, so the same tile without the scheduler takes the launch.
          if (status != cudaErrorInsufficientDriver && status != cudaErrorNotSupported) {
            return status;
          }
        }
      }
      return launch_swap_ab(tile_n_tag, std::false_type{});
    };

    const auto selected_tile_32 = try_swap_ab_tile(std::integral_constant<int, 32>{}, kTileN32MaxM);
    if (selected_tile_32) {
      return *selected_tile_32;
    }
    const auto selected_tile_64 = try_swap_ab_tile(std::integral_constant<int, 64>{}, kTileN64MaxM);
    if (selected_tile_64) {
      return *selected_tile_64;
    }
    return launch_baseline();
  }
}

}  // namespace gemm
}  // namespace flashinfer

void CutlassGemmGroupwiseScaledSM120(TensorView float_workspace_buffer, TensorView A, TensorView B,
                                     TensorView SFA, TensorView SFB, TensorView C,
                                     int64_t scale_granularity_m, int64_t scale_granularity_n,
                                     int64_t scale_granularity_k, std::string scale_major_mode) {
  ffi::CUDADeviceGuard device_guard(float_workspace_buffer.device().device_id);
  auto stream = get_stream(C.device());

  // Ensure scales are contiguous
  // Note: We keep the original shape and let the kernel's layout handle interpretation
  CHECK_CONTIGUOUS(SFA);
  CHECK_CONTIGUOUS(SFB);

  DISPATCH_SCALE_MAJOR_K(scale_major_mode, SCALE_MAJOR_K, [&] {
    return DISPATCH_DLPACK_INPUT_OUTPUT_DTYPE(A.dtype(), C.dtype(), c_type_in, c_type_out, [&] {
      return DISPATCH_SCALE_GRANULARITY(
          scale_granularity_m, scale_granularity_n, scale_granularity_k, SCALE_GRANULARITY_M,
          SCALE_GRANULARITY_N, SCALE_GRANULARITY_K, [&] {
            using cutlass_t_in = cutlass_dtype_t<c_type_in>;
            using cutlass_t_out = cutlass_dtype_t<c_type_out>;

            // Handle both 2D and 3D tensors (BMM)
            int m, n, k, l;
            if (A.ndim() == 2) {
              // 2D case: simple matrix multiplication
              m = A.size(0);
              k = A.size(1);
              n = B.size(0);
              l = 1;  // no batch dimension
            } else if (A.ndim() == 3) {
              // 3D case: batch matrix multiplication
              l = A.size(0);  // batch size
              m = A.size(1);  // per-batch m dimension
              k = A.size(2);  // per-batch k dimension
              n = B.size(2);  // per-batch n dimension (B is [batch, k, n] column-major)
            } else {
              return false;  // Unsupported tensor dimension
            }

            const size_t workspace_size_in_bytes =
                get_element_size(float_workspace_buffer) * float_workspace_buffer.numel();
            const cudaError_t status = flashinfer::gemm::SelectAndLaunchSM120Groupwise<
                SCALE_GRANULARITY_M, SCALE_GRANULARITY_N, SCALE_GRANULARITY_K, SCALE_MAJOR_K>(
                static_cast<void*>(float_workspace_buffer.data_ptr()), workspace_size_in_bytes,
                static_cast<cutlass_t_in*>(A.data_ptr()), static_cast<cutlass_t_in*>(B.data_ptr()),
                static_cast<float*>(SFA.data_ptr()), static_cast<float*>(SFB.data_ptr()),
                static_cast<cutlass_t_out*>(C.data_ptr()), m, n, k, l,
                stream);  // C is the output (D)
            TVM_FFI_ICHECK_EQ(status, cudaSuccess)
                << "Failed to run cutlass gemm groupwise scaled sm120: "
                << cudaGetErrorString(status);
            return true;
          });
    });
  });
}
