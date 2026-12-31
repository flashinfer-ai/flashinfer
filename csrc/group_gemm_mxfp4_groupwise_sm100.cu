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
#include <flashinfer/cutlass_utils.cuh>

#include "tvm_ffi_utils.h"

using namespace flashinfer;

#define DISPATCH_MMA_SM(mma_sm, MMA_SM, ...)       \
  [&]() -> bool {                                  \
    if (mma_sm == 1) {                             \
      constexpr int MMA_SM = 1;                    \
      return __VA_ARGS__();                        \
    } else if (mma_sm == 2) {                      \
      constexpr int MMA_SM = 2;                    \
      return __VA_ARGS__();                        \
    }                                              \
    TVM_FFI_ICHECK(false) << "Unsupported MMA SM"; \
    return false;                                  \
  }()

#define DISPATCH_TILE_M(tile_m, TILE_M, ...)       \
  [&]() -> bool {                                  \
    if (tile_m == 128) {                           \
      constexpr int TILE_M = 128;                  \
      return __VA_ARGS__();                        \
    }                                              \
    TVM_FFI_ICHECK(false) << "Unsupported TILE M"; \
    return false;                                  \
  }()

#define DISPATCH_TILE_N(tile_n, TILE_N, ...)       \
  [&]() -> bool {                                  \
    if (tile_n == 64) {                            \
      constexpr int TILE_N = 64;                   \
      return __VA_ARGS__();                        \
    } else if (tile_n == 128) {                    \
      constexpr int TILE_N = 128;                  \
      return __VA_ARGS__();                        \
    } else if (tile_n == 192) {                    \
      constexpr int TILE_N = 192;                  \
      return __VA_ARGS__();                        \
    } else if (tile_n == 256) {                    \
      constexpr int TILE_N = 256;                  \
      return __VA_ARGS__();                        \
    }                                              \
    TVM_FFI_ICHECK(false) << "Unsupported TILE N"; \
    return false;                                  \
  }()

#define DISPATCH_TILE_K(tile_k, TILE_K, ...)       \
  [&]() -> bool {                                  \
    if (tile_k == 128) {                           \
      constexpr int TILE_K = 128;                  \
      return __VA_ARGS__();                        \
    } else if (tile_k == 256) {                    \
      constexpr int TILE_K = 256;                  \
      return __VA_ARGS__();                        \
    }                                              \
    TVM_FFI_ICHECK(false) << "Unsupported TILE K"; \
    return false;                                  \
  }()

#define DISPATCH_SWAP_AB(swap_ab, SWAP_AB, ...)     \
  [&]() -> bool {                                   \
    if (swap_ab == true) {                          \
      constexpr bool SWAP_AB = true;                \
      return __VA_ARGS__();                         \
    } else if (swap_ab == false) {                  \
      constexpr bool SWAP_AB = false;               \
      return __VA_ARGS__();                         \
    }                                               \
    TVM_FFI_ICHECK(false) << "Unsupported SWAP AB"; \
    return false;                                   \
  }()

#define DISPATCH_DLPACK_INPUT_OUTPUT_DTYPE(input_a_dtype, input_b_dtype, sf_a_dtype, sf_b_dtype, \
                                           output_dtype, c_type_in_a, c_type_in_b, c_type_sf_a,  \
                                           c_type_sf_b, c_type_out, ...)                         \
  [&]() -> bool {                                                                                \
    return DISPATCH_DLPACK_DTYPE_TO_CTYPE(output_dtype, c_type_out, [&] {                        \
      return DISPATCH_DLPACK_DTYPE_TO_CTYPE_SF(sf_b_dtype, c_type_sf_b, [&] {                    \
        return DISPATCH_DLPACK_DTYPE_TO_CTYPE_SF(sf_a_dtype, c_type_sf_a, [&] {                  \
          return DISPATCH_DLPACK_DTYPE_TO_CTYPE(input_b_dtype, c_type_in_b, [&] {                \
            return DISPATCH_DLPACK_DTYPE_TO_CTYPE(input_a_dtype, c_type_in_a,                    \
                                                  [&] { return __VA_ARGS__(); });                \
          });                                                                                    \
        });                                                                                      \
      });                                                                                        \
    });                                                                                          \
  }()

template <typename T_A, typename T_B, typename T_SFA, typename T_SFB, typename T_OUT>
constexpr bool is_valid_config() {
  if constexpr ((std::is_same_v<T_A, __nv_fp8_e4m3> || std::is_same_v<T_A, __nv_fp8_e5m2>) &&
                std::is_same_v<T_B, __nv_fp4_e2m1> && std::is_same_v<T_SFA, __nv_fp8_e8m0> &&
                std::is_same_v<T_SFB, __nv_fp8_e8m0> &&
                (std::is_same_v<T_OUT, nv_half> || std::is_same_v<T_OUT, nv_bfloat16>)) {
    return true;
  }
  return false;
}

namespace flashinfer {
namespace group_gemm {

template <int TileM, int TileN, int TileK, int MmaSM, bool SwapAB, typename DTypeInA,
          typename DTypeInB, typename DTypeSFA, typename DTypeSFB, typename DTypeOut>
cudaError_t CutlassMXFP4GroupwiseScaledGroupGEMMSM100(
    void* int_buffer, size_t int_buffer_size_in_bytes, void* float_buffer,
    size_t float_buffer_size_in_bytes, DTypeInA* A, DTypeInB* B, DTypeSFA* SFA, DTypeSFB* SFB,
    DTypeOut* D, int* m_indptr, int n, int k, int num_groups, cudaStream_t stream);

}  // namespace group_gemm
}  // namespace flashinfer

void CutlassGroupGemmMXFP4GroupwiseScaledSM100(TensorView int_workspace_buffer,
                                               TensorView float_workspace_buffer, TensorView A,
                                               TensorView B, TensorView SFA, TensorView SFB,
                                               TensorView D, TensorView m_indptr, int64_t n,
                                               int64_t k, int64_t mma_sm, int64_t tile_m,
                                               int64_t tile_n, int64_t tile_k, bool swap_ab) {
  ffi::CUDADeviceGuard device_guard(float_workspace_buffer.device().device_id);
  CHECK_CUDA(A);
  auto stream = get_stream(A.device());
  CHECK_DEVICE(B, A);
  CHECK_DEVICE(SFA, A);
  CHECK_DEVICE(SFB, A);
  CHECK_DEVICE(D, A);
  CHECK_DEVICE(m_indptr, A);
  CHECK_DIM(2, A);
  CHECK_DIM(3, B);
  CHECK_DIM(2, SFA);
  CHECK_DIM(3, SFB);
  CHECK_DIM(2, D);
  CHECK_DIM(1, m_indptr);
  TVM_FFI_ICHECK_GE(m_indptr.size(0), 1) << "m_indptr must have at least 1 element";

  int64_t cum_m = A.size(0);
  int num_groups = m_indptr.size(0) - 1;
  TVM_FFI_ICHECK_EQ(B.size(0), num_groups) << "B.size(0) must equal num_groups";
  TVM_FFI_ICHECK_EQ(D.size(0), cum_m) << "D.size(0) must equal A.size(0)";
  TVM_FFI_ICHECK_EQ(D.size(1), n) << "D.size(1) must equal n";
  constexpr int64_t kAlignmentSwizzledMN = 128;
  constexpr int64_t kScaleGranularity = 32;
  int64_t sf_k = ((k + kScaleGranularity * 4 - 1) / (kScaleGranularity * 4)) * 4;
  int64_t sf_n = ((n + kAlignmentSwizzledMN - 1) / kAlignmentSwizzledMN) * kAlignmentSwizzledMN;
  int64_t min_sfa_rows =
      (cum_m > 0 && num_groups > 0)
          ? ((cum_m + (kAlignmentSwizzledMN - 1) * num_groups) / kAlignmentSwizzledMN) *
                kAlignmentSwizzledMN
          : 0;
  TVM_FFI_ICHECK_GE(SFA.size(0), min_sfa_rows)
      << "a_scale must have at least " << min_sfa_rows << " rows, but got " << SFA.size(0);
  TVM_FFI_ICHECK_EQ(SFA.size(1), sf_k)
      << "a_scale.shape[1] must equal " << sf_k << ", but got " << SFA.size(1);
  TVM_FFI_ICHECK_EQ(SFB.size(0), num_groups)
      << "b_scale.shape[0] must equal " << num_groups << ", but got " << SFB.size(0);
  TVM_FFI_ICHECK_GE(SFB.size(1), sf_n)
      << "b_scale.shape[1] must be at least " << sf_n << ", but got " << SFB.size(1);
  TVM_FFI_ICHECK_EQ(SFB.size(2), sf_k)
      << "b_scale.shape[2] must equal " << sf_k << ", but got " << SFB.size(2);
  if (cum_m == 0 || num_groups == 0) {
    return;
  }
  DISPATCH_DLPACK_INPUT_OUTPUT_DTYPE(
      A.dtype(), B.dtype(), SFA.dtype(), SFB.dtype(), D.dtype(), c_type_in_a, c_type_in_b,
      c_type_sf_a, c_type_sf_b, c_type_out, [&] {
        return DISPATCH_MMA_SM(mma_sm, MMA_SM, [&] {
          return DISPATCH_TILE_M(tile_m, TILE_M, [&] {
            return DISPATCH_TILE_N(tile_n, TILE_N, [&] {
              return DISPATCH_TILE_K(tile_k, TILE_K, [&] {
                return DISPATCH_SWAP_AB(swap_ab, SWAP_AB, [&] {
                  if constexpr (is_valid_config<c_type_in_a, c_type_in_b, c_type_sf_a, c_type_sf_b,
                                                c_type_out>()) {
                    using cutlass_t_in_a = cutlass_dtype_t<c_type_in_a>;
                    using cutlass_t_in_b = cutlass_dtype_t<c_type_in_b>;
                    using cutlass_t_sf_a = cutlass_dtype_t<c_type_sf_a>;
                    using cutlass_t_sf_b = cutlass_dtype_t<c_type_sf_b>;
                    using cutlass_t_out = cutlass_dtype_t<c_type_out>;
                    auto status = flashinfer::group_gemm::CutlassMXFP4GroupwiseScaledGroupGEMMSM100<
                        TILE_M, TILE_N, TILE_K, MMA_SM, SWAP_AB>(
                        static_cast<int*>(int_workspace_buffer.data_ptr()),
                        get_element_size(int_workspace_buffer) * int_workspace_buffer.size(0),
                        static_cast<float*>(float_workspace_buffer.data_ptr()),
                        get_element_size(float_workspace_buffer) * float_workspace_buffer.size(0),
                        static_cast<cutlass_t_in_a*>(A.data_ptr()),
                        static_cast<cutlass_t_in_b*>(B.data_ptr()),
                        static_cast<cutlass_t_sf_a*>(SFA.data_ptr()),
                        static_cast<cutlass_t_sf_b*>(SFB.data_ptr()),
                        static_cast<cutlass_t_out*>(D.data_ptr()),
                        static_cast<int*>(m_indptr.data_ptr()), n, k, num_groups, stream);
                    TVM_FFI_ICHECK_EQ(status, cudaSuccess)
                        << "Failed to run cutlass mxfp4 group gemm groupwise scaled sm100: "
                        << cudaGetErrorString(status);
                    return true;
                  } else {
                    TVM_FFI_ICHECK(false) << "Unsupported input data type";
                    return false;
                  }
                });
              });
            });
          });
        });
      });
}
