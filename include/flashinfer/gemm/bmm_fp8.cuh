/*
 * Copyright (c) 2024 by FlashInfer team.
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
#ifndef FLASHINFER_GEMM_BMM_FP8_CUH_
#define FLASHINFER_GEMM_BMM_FP8_CUH_

#include <cublasLt.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>

#include "../exception.h"

#define FLASHINFER_CUBLAS_CHECK(EXPR)                                           \
  {                                                                             \
    cublasStatus_t e = (EXPR);                                                  \
    FLASHINFER_CHECK(e == CUBLAS_STATUS_SUCCESS,                                \
                     "CUBLAS Error: " + std::string(cublasGetStatusString(e))); \
  }

#ifndef NDEBUG
#define FLASHINFER_CUBLAS_CALL(EXPR)                                                             \
  {                                                                                              \
    cublasStatus_t e = (EXPR);                                                                   \
    if (e != CUBLAS_STATUS_SUCCESS) {                                                            \
      std::cerr << "CUBLAS Error: " << cublasGetStatusString(e) << " (" << e << ") " << __FILE__ \
                << ": line " << __LINE__ << " at function " << #EXPR << std::endl;               \
      return e;                                                                                  \
    }                                                                                            \
  }
#else
#define FLASHINFER_CUBLAS_CALL(EXPR)  \
  {                                   \
    cublasStatus_t e = (EXPR);        \
    if (e != CUBLAS_STATUS_SUCCESS) { \
      return e;                       \
    }                                 \
  }
#endif

namespace flashinfer {

namespace bmm_fp8 {

template <typename T, cublasStatus_t (*destructor)(T*)>
struct CuBlasLtDeleter {
  void operator()(T* x) {
    if (x != nullptr) {
      FLASHINFER_CUBLAS_CHECK(destructor(x));
    }
  }
};

template <typename T, cublasStatus_t (*destructor)(T*)>
class CuBlasLtDescriptor {
 public:
  T* descriptor() const { return descriptor_.get(); }
  T* descriptor() { return descriptor_.get(); }

 protected:
  std::unique_ptr<T, CuBlasLtDeleter<T, destructor>> descriptor_;
};

class CuBlasLtMatmulDescriptor
    : public CuBlasLtDescriptor<cublasLtMatmulDescOpaque_t, &cublasLtMatmulDescDestroy> {
 public:
  CuBlasLtMatmulDescriptor(cublasComputeType_t compute_type, cudaDataType_t scale_type) {
    cublasLtMatmulDesc_t raw_descriptor = nullptr;
    FLASHINFER_CUBLAS_CHECK(cublasLtMatmulDescCreate(&raw_descriptor, compute_type, scale_type));
    descriptor_.reset(raw_descriptor);
  }
  template <typename T>
  inline void setAttribute(cublasLtMatmulDescAttributes_t attr, const T value) {
    FLASHINFER_CUBLAS_CHECK(
        ::cublasLtMatmulDescSetAttribute(descriptor(), attr, &value, sizeof(T)));
  }
};

class CuBlasLtMatrixLayout
    : public CuBlasLtDescriptor<cublasLtMatrixLayoutOpaque_t, &cublasLtMatrixLayoutDestroy> {
 public:
  CuBlasLtMatrixLayout(cudaDataType_t type, uint64_t rows, uint64_t cols, int64_t ld,
                       bool t = false) {
    cublasLtMatrixLayout_t raw_descriptor = nullptr;
    FLASHINFER_CUBLAS_CHECK(
        cublasLtMatrixLayoutCreate(&raw_descriptor, type, t ? cols : rows, t ? rows : cols, ld));
    descriptor_.reset(raw_descriptor);
  }
  template <typename T>
  inline void setAttribute(cublasLtMatrixLayoutAttribute_t attr, const T value) {
    FLASHINFER_CUBLAS_CHECK(
        ::cublasLtMatrixLayoutSetAttribute(descriptor(), attr, &value, sizeof(T)));
  }
};

class CuBlasLtMatmulPreference : public CuBlasLtDescriptor<cublasLtMatmulPreferenceOpaque_t,
                                                           &cublasLtMatmulPreferenceDestroy> {
 public:
  CuBlasLtMatmulPreference() {
    cublasLtMatmulPreference_t raw_descriptor = nullptr;
    FLASHINFER_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&raw_descriptor));
    descriptor_.reset(raw_descriptor);
  }
  template <typename T>
  inline void setAttribute(cublasLtMatmulPreferenceAttributes_t attr, const T value) {
    FLASHINFER_CUBLAS_CHECK(
        ::cublasLtMatmulPreferenceSetAttribute(descriptor(), attr, &value, sizeof(T)));
  }
};

template <typename T>
cudaDataType_t get_cuda_data_type() {
  if constexpr (std::is_same_v<T, __nv_fp8_e4m3>) {
    return CUDA_R_8F_E4M3;
  } else if constexpr (std::is_same_v<T, __nv_fp8_e5m2>) {
    return CUDA_R_8F_E5M2;
  } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    return CUDA_R_16BF;
  } else if constexpr (std::is_same_v<T, half>) {
    return CUDA_R_16F;
  } else {
    FLASHINFER_ERROR("Unsupported type");
  }
}

static constexpr int kMaxFp8Algorithms = 100;
static constexpr size_t kAlgoBytes = sizeof(cublasLtMatmulAlgo_t);
static constexpr int kAlgoIdentityFields = 10;

// The raw descriptor is an execution handle, not a portable cross-rank identity.
// This order is part of the private Python/C++ contract. The last field reserves
// the workspace bound supplied when the candidates were enumerated.
static constexpr std::array<cublasLtMatmulAlgoConfigAttributes_t, 9> kAlgoIdentityAttrs = {
    CUBLASLT_ALGO_CONFIG_ID,
    CUBLASLT_ALGO_CONFIG_TILE_ID,
    CUBLASLT_ALGO_CONFIG_STAGES_ID,
    CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
    CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
    CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,
    CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,
    CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID,
    CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID,
};

inline bool get_algo_identity(const void* algo_desc, size_t workspace_size, int64_t* identity) {
  cublasLtMatmulAlgo_t algo;
  std::memcpy(&algo, algo_desc, kAlgoBytes);
  for (size_t j = 0; j < kAlgoIdentityAttrs.size(); ++j) {
    uint32_t value = 0;
    size_t written = 0;
    if (kAlgoIdentityAttrs[j] == CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID ||
        kAlgoIdentityAttrs[j] == CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID) {
      // Some algorithms do not expose these fields. Preserve their unavailability
      // instead of comparing an uninitialized value; duplicate identities are rejected.
      cublasStatus_t status = cublasLtMatmulAlgoConfigGetAttribute(&algo, kAlgoIdentityAttrs[j],
                                                                   &value, sizeof(value), &written);
      identity[j] = (status == CUBLAS_STATUS_SUCCESS && written == sizeof(value))
                        ? static_cast<int64_t>(value)
                        : -1;
    } else if (cublasLtMatmulAlgoConfigGetAttribute(&algo, kAlgoIdentityAttrs[j], &value,
                                                    sizeof(value),
                                                    &written) != CUBLAS_STATUS_SUCCESS ||
               written != sizeof(value)) {
      identity[0] = -1 - static_cast<int64_t>(j);
      return false;
    } else {
      identity[j] = value;
    }
  }
  identity[kAlgoIdentityAttrs.size()] = static_cast<int64_t>(workspace_size);
  return true;
}

// Leading key field that keeps the problems of different GEMM entry points apart.
static constexpr int64_t kFp8ProblemTag = 1;
static constexpr int64_t kBf16ProblemTag = 2;

/*! \brief The algorithm chosen to run one problem, and whether it is the caller's descriptor. */
struct ResolvedAlgo {
  cublasLtMatmulAlgo_t algo;
  bool from_descriptor;
};

/*!
 * \brief Choose the algorithm that runs a problem.
 *
 * A caller-provided descriptor (kAlgoBytes of a serialized cublasLtMatmulAlgo_t, e.g. one
 * the heuristic returned for another M) runs when cublasLtMatmulAlgoCheck accepts it for
 * this problem and its workspace requirement fits in \p workspace_size_in_bytes. Otherwise,
 * or when \p algo_desc is null, the heuristic's top algorithm for this problem runs.
 */
inline cublasStatus_t resolve_algo(cublasLtHandle_t lt_handle, cublasLtMatmulDesc_t matmul_desc,
                                   cublasLtMatrixLayout_t a_layout, cublasLtMatrixLayout_t b_layout,
                                   cublasLtMatrixLayout_t d_layout, size_t workspace_size_in_bytes,
                                   const void* algo_desc, ResolvedAlgo* resolved) {
  if (algo_desc != nullptr) {
    std::memcpy(&resolved->algo, algo_desc, kAlgoBytes);
    cublasLtMatmulHeuristicResult_t check = {};
    if (cublasLtMatmulAlgoCheck(lt_handle, matmul_desc, a_layout, b_layout, d_layout, d_layout,
                                &resolved->algo, &check) == CUBLAS_STATUS_SUCCESS &&
        check.state == CUBLAS_STATUS_SUCCESS && check.workspaceSize <= workspace_size_in_bytes) {
      resolved->from_descriptor = true;
      return CUBLAS_STATUS_SUCCESS;
    }
  }

  CuBlasLtMatmulPreference preference;
  preference.setAttribute(CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, workspace_size_in_bytes);
  cublasLtMatmulHeuristicResult_t heuristic_result = {};
  int returned_result = 0;
  FLASHINFER_CUBLAS_CALL(cublasLtMatmulAlgoGetHeuristic(lt_handle, matmul_desc, a_layout, b_layout,
                                                        d_layout, d_layout, preference.descriptor(),
                                                        1, &heuristic_result, &returned_result));
  if (returned_result == 0) {
    return CUBLAS_STATUS_NOT_SUPPORTED;
  }
  resolved->algo = heuristic_result.algo;
  resolved->from_descriptor = false;
  return CUBLAS_STATUS_SUCCESS;
}

/*!
 * \brief Memo of resolve_algo() per (descriptor, exact problem).
 *
 * Keeps cublasLtMatmulAlgoCheck and the heuristic query off the steady-state path: after
 * the first call for a problem, a lookup returns the algorithm to run. The memo is bounded:
 * once it holds kMaxEntries it is cleared, and the next call for each problem resolves again
 * (host-side queries, safe under CUDA graph capture).
 */
class ResolvedAlgoCache {
 public:
  static constexpr size_t kMaxEntries = 4096;

  // The key is the problem fields followed by the descriptor bytes (none for the heuristic
  // default); the caller lists every field that affects the algorithm's validity.
  static std::string make_key(const void* algo_desc, std::initializer_list<int64_t> problem) {
    std::string key;
    key.reserve(problem.size() * sizeof(int64_t) + kAlgoBytes);
    for (int64_t field : problem) {
      key.append(reinterpret_cast<const char*>(&field), sizeof(field));
    }
    if (algo_desc != nullptr) {
      key.append(static_cast<const char*>(algo_desc), kAlgoBytes);
    }
    return key;
  }

  cublasStatus_t resolve(const std::string& key, cublasLtHandle_t lt_handle,
                         cublasLtMatmulDesc_t matmul_desc, cublasLtMatrixLayout_t a_layout,
                         cublasLtMatrixLayout_t b_layout, cublasLtMatrixLayout_t d_layout,
                         size_t workspace_size_in_bytes, const void* algo_desc,
                         ResolvedAlgo* resolved) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto it = entries_.find(key);
      if (it != entries_.end()) {
        *resolved = it->second;
        return CUBLAS_STATUS_SUCCESS;
      }
    }
    FLASHINFER_CUBLAS_CALL(resolve_algo(lt_handle, matmul_desc, a_layout, b_layout, d_layout,
                                        workspace_size_in_bytes, algo_desc, resolved));
    std::lock_guard<std::mutex> lock(mutex_);
    if (entries_.size() >= kMaxEntries) {
      entries_.clear();
    }
    entries_.emplace(key, *resolved);
    return CUBLAS_STATUS_SUCCESS;
  }

 private:
  std::mutex mutex_;
  std::unordered_map<std::string, ResolvedAlgo> entries_;
};

inline ResolvedAlgoCache& resolved_algo_cache() {
  static ResolvedAlgoCache cache;
  return cache;
}

/*!
 * \brief Set up cuBLASLt descriptors for FP8 BMM.
 *
 * Factors out the common descriptor creation shared by the heuristic query
 * and run_with_descriptor paths.
 */
template <typename AT, typename BT, typename DT>
struct Fp8GemmDescriptors {
  CuBlasLtMatmulDescriptor matmul_desc;
  CuBlasLtMatrixLayout a_layout;
  CuBlasLtMatrixLayout b_layout;
  CuBlasLtMatrixLayout d_layout;

  Fp8GemmDescriptors(int batch_size, int m, int n, int k, const float* A_scale,
                     const float* B_scale, const DT* bias)
      : matmul_desc(CUBLAS_COMPUTE_32F, CUDA_R_32F),
        a_layout(get_cuda_data_type<AT>(), m, k, k, true),
        b_layout(get_cuda_data_type<BT>(), k, n, k),
        d_layout(get_cuda_data_type<DT>(), m, n, m) {
    matmul_desc.setAttribute(CUBLASLT_MATMUL_DESC_TRANSA, CUBLAS_OP_T);
    matmul_desc.setAttribute(CUBLASLT_MATMUL_DESC_TRANSB, CUBLAS_OP_N);
    int8_t fast_accum = 1;
    matmul_desc.setAttribute(CUBLASLT_MATMUL_DESC_FAST_ACCUM, fast_accum);

    const void* A_scale_ptr = static_cast<const void*>(A_scale);
    const void* B_scale_ptr = static_cast<const void*>(B_scale);
    matmul_desc.setAttribute(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, A_scale_ptr);
    matmul_desc.setAttribute(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, B_scale_ptr);

    if constexpr (std::is_same_v<AT, __nv_fp8_e5m2> && std::is_same_v<BT, __nv_fp8_e5m2>) {
      FLASHINFER_ERROR("Unsupported combination: both A and B are e5m2");
    }

    if (bias != nullptr) {
      // One value per row of the column-major D, shared by all batches.
      matmul_desc.setAttribute(CUBLASLT_MATMUL_DESC_EPILOGUE, CUBLASLT_EPILOGUE_BIAS);
      matmul_desc.setAttribute(CUBLASLT_MATMUL_DESC_BIAS_POINTER, static_cast<const void*>(bias));
      matmul_desc.setAttribute(CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, get_cuda_data_type<DT>());
    }

    if (batch_size > 1) {
      int64_t stride_a = m * k;
      int64_t stride_b = k * n;
      int64_t stride_d = m * n;
      a_layout.setAttribute(CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, batch_size);
      a_layout.setAttribute(CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, stride_a);
      b_layout.setAttribute(CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, batch_size);
      b_layout.setAttribute(CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, stride_b);
      d_layout.setAttribute(CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, batch_size);
      d_layout.setAttribute(CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, stride_d);
    }
  }
};

/*!
 * \brief Query heuristics and serialize all cublasLtMatmulAlgo_t structs for FP8 BMM.
 */
template <typename AT, typename BT, typename DT>
int get_fp8_algorithms(int batch_size, int m, int n, int k, const float* A_scale,
                       const float* B_scale, const DT* bias, size_t workspace_size_in_bytes,
                       cublasLtHandle_t lt_handle, void* algo_buf, int max_algos,
                       int64_t* identities) {
  Fp8GemmDescriptors<AT, BT, DT> desc(batch_size, m, n, k, A_scale, B_scale, bias);

  CuBlasLtMatmulPreference preference;
  preference.setAttribute(CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, workspace_size_in_bytes);

  int request_count = (max_algos > kMaxFp8Algorithms) ? kMaxFp8Algorithms : max_algos;
  std::array<cublasLtMatmulHeuristicResult_t, kMaxFp8Algorithms> results;
  int returned_count = 0;
  cublasStatus_t status = cublasLtMatmulAlgoGetHeuristic(
      lt_handle, desc.matmul_desc.descriptor(), desc.a_layout.descriptor(),
      desc.b_layout.descriptor(), desc.d_layout.descriptor(), desc.d_layout.descriptor(),
      preference.descriptor(), request_count, results.data(), &returned_count);
  if (status != CUBLAS_STATUS_SUCCESS) return 0;

  auto* out = static_cast<uint8_t*>(algo_buf);
  for (int i = 0; i < returned_count; ++i) {
    std::memcpy(out + i * kAlgoBytes, &results[i].algo, kAlgoBytes);
    if (!get_algo_identity(out + i * kAlgoBytes, workspace_size_in_bytes,
                           identities + i * kAlgoIdentityFields)) {
      return identities[i * kAlgoIdentityFields] - 1000;
    }
  }
  return returned_count;
}

/*!
 * \brief Run FP8 BMM with a caller-provided cuBLASLt algorithm descriptor.
 *
 * See resolve_algo() for how \p algo_desc is validated and when the heuristic
 * default runs instead; \p used_descriptor reports which one ran.
 */
template <typename AT, typename BT, typename DT>
cublasStatus_t bmm_fp8_run_with_descriptor(void* workspace, size_t workspace_size_in_bytes,
                                           const AT* A, const BT* B, DT* D, int batch_size, int m,
                                           int n, int k, const float* A_scale, const float* B_scale,
                                           const DT* bias, cublasLtHandle_t lt_handle,
                                           cudaStream_t stream, int device_id,
                                           const void* algo_desc, bool* used_descriptor) {
  Fp8GemmDescriptors<AT, BT, DT> desc(batch_size, m, n, k, A_scale, B_scale, bias);

  // The bias epilogue and the bias pointer's alignment both affect which algorithms apply.
  const auto bias_address = reinterpret_cast<uintptr_t>(bias);
  const int64_t bias_alignment =
      bias_address == 0 ? 0 : std::min<uintptr_t>(bias_address & -bias_address, 256);
  const std::string key = ResolvedAlgoCache::make_key(
      algo_desc, {kFp8ProblemTag, device_id, batch_size, m, n, k, get_cuda_data_type<AT>(),
                  get_cuda_data_type<BT>(), get_cuda_data_type<DT>(), bias_alignment,
                  static_cast<int64_t>(workspace_size_in_bytes)});
  ResolvedAlgo resolved;
  FLASHINFER_CUBLAS_CALL(resolved_algo_cache().resolve(
      key, lt_handle, desc.matmul_desc.descriptor(), desc.a_layout.descriptor(),
      desc.b_layout.descriptor(), desc.d_layout.descriptor(), workspace_size_in_bytes, algo_desc,
      &resolved));
  *used_descriptor = resolved.from_descriptor;

  const float alpha = 1.0f;
  const float beta = 0.0f;
  FLASHINFER_CUBLAS_CALL(cublasLtMatmul(
      lt_handle, desc.matmul_desc.descriptor(), &alpha, A, desc.a_layout.descriptor(), B,
      desc.b_layout.descriptor(), &beta, nullptr, desc.d_layout.descriptor(), D,
      desc.d_layout.descriptor(), &resolved.algo, workspace, workspace_size_in_bytes, stream));
  return CUBLAS_STATUS_SUCCESS;
}

template <typename AT, typename BT, typename DT>
cublasStatus_t bmm_fp8_internal_cublaslt(void* workspace, size_t workspace_size_in_bytes,
                                         const AT* A, const BT* B, DT* D, int batch_size, int m,
                                         int n, int k, const float* A_scale, const float* B_scale,
                                         const DT* bias, cublasLtHandle_t lt_handle,
                                         cudaStream_t stream) {
  Fp8GemmDescriptors<AT, BT, DT> desc(batch_size, m, n, k, A_scale, B_scale, bias);

  CuBlasLtMatmulPreference preference;
  preference.setAttribute(CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, workspace_size_in_bytes);
  cublasLtMatmulHeuristicResult_t heuristic_result = {};
  int returned_result = 0;
  FLASHINFER_CUBLAS_CALL(cublasLtMatmulAlgoGetHeuristic(
      lt_handle, desc.matmul_desc.descriptor(), desc.a_layout.descriptor(),
      desc.b_layout.descriptor(), desc.d_layout.descriptor(), desc.d_layout.descriptor(),
      preference.descriptor(), 1, &heuristic_result, &returned_result));
  if (returned_result == 0) {
    return CUBLAS_STATUS_NOT_SUPPORTED;
  }

  const float alpha = 1.0f;
  const float beta = 0.0f;
  FLASHINFER_CUBLAS_CALL(cublasLtMatmul(lt_handle, desc.matmul_desc.descriptor(), &alpha, A,
                                        desc.a_layout.descriptor(), B, desc.b_layout.descriptor(),
                                        &beta, nullptr, desc.d_layout.descriptor(), D,
                                        desc.d_layout.descriptor(), &heuristic_result.algo,
                                        workspace, workspace_size_in_bytes, stream));
  return CUBLAS_STATUS_SUCCESS;
}

}  // namespace bmm_fp8
}  // namespace flashinfer

#endif  // FLASHINFER_GEMM_BMM_FP8_CUH_
