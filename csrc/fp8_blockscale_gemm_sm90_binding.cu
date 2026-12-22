
#include <tvm/ffi/extra/module.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <type_traits>
#include <vector>

#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/kernels/cutlass_kernels/fp8_blockscale_gemm/fp8_blockscale_gemm.h"
#include "tvm_ffi_utils.h"

namespace kernels = tensorrt_llm::kernels::fp8_blockscale_gemm;

using tvm::ffi::Function;
using tvm::ffi::Optional;
using tvm::ffi::TensorView;

inline void* tensor_data_ptr(const TensorView& t) {
  auto* base = static_cast<char*>(t.data_ptr());
  return base != nullptr ? static_cast<void*>(base + t.byte_offset()) : nullptr;
}

#ifdef FLASHINFER_ENABLE_FP8_E4M3
inline bool is_fp8_e4m3fn(DLDataType dtype) {
  return encode_dlpack_dtype(dtype) == float8_e4m3fn_code;
}
#else
inline bool is_fp8_e4m3fn(DLDataType) { return false; }
#endif

/**
 * @brief FP8 Block-Scale GEMM binding for SM90
 *
 * Supports:
 * - BF16 + BF16 → BF16
 * - BF16 + FP8 → BF16 (weight-only quantization)
 * - FP8 + FP8 → BF16 (W8A8 full quantization)
 *
 * @note Output is always BF16
 */
class Fp8BlockScaleGemmRunner : public tvm::ffi::ModuleObj {
 public:
  Fp8BlockScaleGemmRunner() {
    // Instantiate runners for all supported combinations
    runner_bf16_bf16_ = std::make_unique<
        kernels::CutlassFp8BlockScaleGemmRunner<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16>>();

    runner_bf16_fp8_ = std::make_unique<
        kernels::CutlassFp8BlockScaleGemmRunner<__nv_bfloat16, __nv_fp8_e4m3, __nv_bfloat16>>();

    runner_fp8_fp8_ = std::make_unique<
        kernels::CutlassFp8BlockScaleGemmRunner<__nv_fp8_e4m3, __nv_fp8_e4m3, __nv_bfloat16>>();
  }

  ~Fp8BlockScaleGemmRunner() = default;

  const char* type_key() const { return "flashinfer.Fp8BlockScaleGemmRunner"; }
  const char* kind() const final { return "fp8_blockscale_gemm_runner"; }

  Optional<Function> GetFunction(const tvm::ffi::String& name) {
    if (name == "run_gemm") {
      return Function::FromTyped([this](TensorView input, TensorView weight, TensorView output,
                                        Optional<TensorView> scales_a,
                                        Optional<TensorView> scales_b, bool enable_pdl) {
        runGemm(input, weight, output, scales_a, scales_b, enable_pdl);
      });
    } else if (name == "fp8_quantize_1x128") {
      return Function::FromTyped(
          [this](TensorView input, TensorView output, TensorView scales, bool use_ue8m0) {
            fp8_quantize_1x128(input, output, scales, use_ue8m0);
          });
    } else if (name == "get_workspace_size") {
      return Function::FromTyped(
          [this](int64_t shape_m, int64_t shape_n, int64_t shape_k) -> int64_t {
            // Legacy callers need space for both internal quantizations.
            return getWorkspaceSizeForDtypes(shape_m, shape_n, shape_k, false, false);
          });
    } else if (name == "get_workspace_size_for_dtypes") {
      return Function::FromTyped([this](int64_t shape_m, int64_t shape_n, int64_t shape_k,
                                        bool input_is_fp8, bool weight_is_fp8) -> int64_t {
        return getWorkspaceSizeForDtypes(shape_m, shape_n, shape_k, input_is_fp8, weight_is_fp8);
      });
    } else if (name == "get_swap_ab_m_threshold") {
      return Function::FromTyped([](int64_t num_device_sms) -> int64_t {
        return static_cast<int64_t>(kernels::getSwapAbMThreshold(static_cast<int>(num_device_sms)));
      });
    } else if (name == "configure_workspace") {
      return Function::FromTyped([this](TensorView workspace) { configureWorkspace(workspace); });
    }
    return std::nullopt;
  }

 private:
  /**
   * @brief Runtime dtype dispatch
   */
  kernels::CutlassFp8BlockScaleGemmRunnerInterface* selectRunner(bool input_is_fp8,
                                                                 bool weight_is_fp8) {
    if (!input_is_fp8 && !weight_is_fp8) {
      return runner_bf16_bf16_.get();
    } else if (!input_is_fp8 && weight_is_fp8) {
      return runner_bf16_fp8_.get();
    } else if (input_is_fp8 && weight_is_fp8) {
      return runner_fp8_fp8_.get();  // W8A8
    } else {
      // FP8 input + BF16 weight is not supported by TensorRT-LLM
      return nullptr;
    }
  }

  void runGemm(const TensorView& input, const TensorView& weight, const TensorView& output,
               const Optional<TensorView>& scales_a, const Optional<TensorView>& scales_b,
               bool enable_pdl) {
    CHECK_CUDA(input);
    CHECK_DEVICE(weight, input);
    CHECK_DEVICE(output, input);
    CHECK_DIM(2, input);
    CHECK_DIM(2, weight);
    CHECK_DIM(2, output);

    ffi::CUDADeviceGuard device_guard(input.device().device_id);
    auto stream = get_stream(input.device());

    auto input_ptr = tensor_data_ptr(input);
    auto weight_ptr = tensor_data_ptr(weight);
    auto output_ptr = tensor_data_ptr(output);

    int64_t shape_m = input.size(0);
    int64_t shape_k = input.size(1);
    int64_t shape_n = weight.size(0);

    TVM_FFI_ICHECK(shape_k == weight.size(1)) << "K dimension mismatch";
    TVM_FFI_ICHECK(output.size(0) == shape_m && output.size(1) == shape_n)
        << "output shape mismatch";
    TVM_FFI_ICHECK(shape_k % 16 == 0) << "K must be a multiple of 16, (K=" << shape_k << ")";
    TVM_FFI_ICHECK(shape_n % 16 == 0) << "N must be a multiple of 16, (N=" << shape_n << ")";

    bool input_is_fp8 = is_fp8_e4m3fn(input.dtype());
    bool weight_is_fp8 = is_fp8_e4m3fn(weight.dtype());
    auto* runner = selectRunner(input_is_fp8, weight_is_fp8);
    TVM_FFI_ICHECK(runner != nullptr) << "Unsupported dtype combination";
    if (shape_m == 0 || shape_n == 0) return;
    TVM_FFI_ICHECK(output_ptr != nullptr) << "output is null";
    if (shape_k == 0) {
      auto const out_dtype = encode_dlpack_dtype(output.dtype());
      TVM_FFI_ICHECK(out_dtype == bfloat16_code || out_dtype == float16_code)
          << "output must be bfloat16 or float16";
      TVM_FFI_ICHECK(output.stride(1) == 1 && (shape_m == 1 || output.stride(0) >= shape_n))
          << "output must be row-major contiguous along N";
      auto* output_bytes = static_cast<char*>(output_ptr);
      size_t const row_bytes = static_cast<size_t>(shape_n) * sizeof(uint16_t);
      size_t const pitch_bytes =
          shape_m == 1 ? row_bytes : static_cast<size_t>(output.stride(0)) * sizeof(uint16_t);
      cudaError_t err = cudaMemset2DAsync(output_bytes, pitch_bytes, 0, row_bytes,
                                          static_cast<size_t>(shape_m), stream);
      TVM_FFI_ICHECK(err == cudaSuccess) << "cudaMemset2DAsync failed: " << cudaGetErrorString(err);
      return;
    }

    TVM_FFI_ICHECK(input_ptr != nullptr) << "input is null";
    TVM_FFI_ICHECK(weight_ptr != nullptr) << "weight is null";

    // Validate scale requirements
    if (input_is_fp8) {
      TVM_FFI_ICHECK(scales_a.has_value() && scales_a.value().data_ptr() != nullptr)
          << "scales_a is required for FP8 input";
      CHECK_DEVICE(scales_a.value(), input);
    }

    if (weight_is_fp8) {
      TVM_FFI_ICHECK(scales_b.has_value() && scales_b.value().data_ptr() != nullptr)
          << "scales_b is required for FP8 weight";
      CHECK_DEVICE(scales_b.value(), input);
      // Validate scale shape: should be (N, K/128) for per-token or (N/128, K/128) for per-block
      int64_t expected_scale_k = (shape_k + 127) / 128;
      int64_t scale_dim0 = scales_b.value().size(0);
      int64_t scale_dim1 = scales_b.value().size(1);

      bool is_per_token = (scale_dim0 == shape_n && scale_dim1 == expected_scale_k);
      bool is_per_block = (scale_dim0 == (shape_n + 127) / 128 && scale_dim1 == expected_scale_k);

      TVM_FFI_ICHECK(is_per_token || is_per_block)
          << "scales_b shape mismatch: expected (" << shape_n << ", " << expected_scale_k
          << ") for per-token or (" << ((shape_n + 127) / 128) << ", " << expected_scale_k
          << ") for per-block, got (" << scale_dim0 << ", " << scale_dim1 << ")";
    }

    // Extract scale pointers
    float const* scales_a_ptr =
        scales_a.has_value() ? reinterpret_cast<float const*>(tensor_data_ptr(scales_a.value()))
                             : nullptr;
    float const* scales_b_ptr =
        scales_b.has_value() ? reinterpret_cast<float const*>(tensor_data_ptr(scales_b.value()))
                             : nullptr;

    if (!(input_is_fp8 && weight_is_fp8)) {
      TVM_FFI_ICHECK(workspace_ != nullptr)
          << "Workspace not configured. Call configure_workspace first.";
    }

    // TensorRT-LLM has two gemm() methods:
    // 1. gemm(void*, ...) - for internal quantization (BF16 inputs)
    // 2. gemm(__nv_fp8_e4m3*, int, __nv_fp8_e4m3*, int, ...) - for pre-quantized FP8 inputs
    if (input_is_fp8 && weight_is_fp8) {
      // W8A8: Use the pre-quantized FP8 path
      auto* fp8_input = reinterpret_cast<__nv_fp8_e4m3*>(input_ptr);
      auto* fp8_weight = reinterpret_cast<__nv_fp8_e4m3*>(weight_ptr);
      auto* bf16_output = reinterpret_cast<__nv_bfloat16*>(output_ptr);

      runner->gemm(fp8_input, shape_k,    // input with leading dimension
                   fp8_weight, shape_k,   // weight with leading dimension
                   bf16_output, shape_n,  // output with leading dimension
                   shape_m, shape_n, shape_k, scales_a_ptr, scales_b_ptr, stream, enable_pdl);
    } else {
      // BF16+BF16 or BF16+FP8: Use internal quantization path
      runner->gemm(output_ptr, input_ptr, weight_ptr, shape_m, shape_n, shape_k, stream,
                   scales_a_ptr, scales_b_ptr, enable_pdl);
    }
  }

  void fp8_quantize_1x128(const TensorView input, TensorView output, TensorView scales,
                          bool use_ue8m0) {
    TVM_FFI_ICHECK(!use_ue8m0) << "use_ue8m0 is not supported by fp8_quantize_1x128";
    CHECK_DIM(2, input);
    CHECK_DIM(2, output);
    CHECK_DIM(2, scales);
    CHECK_INPUT(input);
    CHECK_INPUT(output);
    CHECK_INPUT(scales);
    CHECK_DEVICE(output, input);
    CHECK_DEVICE(scales, input);

    auto const m = input.size(0);
    auto const n = input.size(1);

    TVM_FFI_ICHECK(m >= 0 && m <= std::numeric_limits<int32_t>::max())
        << "M must be a nonnegative int32";
    TVM_FFI_ICHECK(n >= 0 && n <= std::numeric_limits<int32_t>::max())
        << "N must be a nonnegative int32";
    const auto dtype = encode_dlpack_dtype(input.dtype());
    TVM_FFI_ICHECK(dtype == bfloat16_code || dtype == float16_code)
        << "Expected BF16 or FP16 for 1x128 quantization";
    TVM_FFI_ICHECK(is_fp8_e4m3fn(output.dtype())) << "output must be float8_e4m3fn";
    TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(scales.dtype()), float32_code)
        << "scales must be float32";
    CHECK_SHAPE(output, input);
    int64_t const k_groups = (n + 127) / 128;
    int64_t const padded_m = ((m + 3) / 4) * 4;
    TVM_FFI_ICHECK(scales.size(0) == k_groups && scales.size(1) == padded_m)
        << "scales shape mismatch";
    if (m == 0 || n == 0) return;
    TVM_FFI_ICHECK(input.data_ptr() != nullptr && output.data_ptr() != nullptr &&
                   scales.data_ptr() != nullptr)
        << "quantize input/output tensors must be non-null";

    // Check view start addresses so neither vectorized nor scalar loads/stores misalign.
    auto* input_bytes = static_cast<char*>(tensor_data_ptr(input));
    auto* output_bytes = static_cast<char*>(tensor_data_ptr(output));
    auto* scale_bytes = static_cast<char*>(tensor_data_ptr(scales));
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(input_bytes) % 2, 0u)
        << "input must be 2-byte aligned";
    TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(scale_bytes) % 4, 0u)
        << "scales must be 4-byte aligned";

    ffi::CUDADeviceGuard device_guard(input.device().device_id);
    auto* act_buffer = reinterpret_cast<__nv_fp8_e4m3*>(output_bytes);
    auto* act_scale_buffer = reinterpret_cast<float*>(scale_bytes);
    auto stream = get_stream(input.device());

    if (dtype == float16_code) {
      kernels::fp8_1x128_cs(act_buffer, act_scale_buffer,
                            reinterpret_cast<__half const*>(input_bytes), n, m, stream);
    } else {
      runner_bf16_fp8_->fp8CS1x128(act_buffer, act_scale_buffer,
                                   reinterpret_cast<__nv_bfloat16 const*>(input_bytes), n, m,
                                   stream);
    }
  }

  int64_t getWorkspaceSizeForDtypes(int64_t shape_m, int64_t shape_n, int64_t shape_k,
                                    bool input_is_fp8, bool weight_is_fp8) {
    auto* runner = selectRunner(input_is_fp8, weight_is_fp8);
    TVM_FFI_ICHECK(runner != nullptr) << "Unsupported dtype combination";
    for (int64_t dim : {shape_m, shape_n, shape_k}) {
      TVM_FFI_ICHECK(dim >= 0 && dim <= std::numeric_limits<int>::max())
          << "GEMM dimensions must fit in a nonnegative int32";
    }
    if (shape_m == 0 || shape_n == 0 || shape_k == 0) {
      return 0;
    }
    size_t const act_ws = runner->getActWorkspaceSize(shape_m, shape_k);
    size_t const weight_ws = runner->getWeightWorkspaceSize(shape_n, shape_k);
    TVM_FFI_ICHECK(act_ws <= static_cast<size_t>(std::numeric_limits<int64_t>::max()) - weight_ws)
        << "Workspace size overflows int64";
    return static_cast<int64_t>(act_ws + weight_ws);
  }

  void configureWorkspace(const TensorView& workspace) {
    auto workspace_ptr = static_cast<char*>(tensor_data_ptr(workspace));
    workspace_ = workspace_ptr;

    runner_bf16_bf16_->configureWorkspace(workspace_ptr);
    runner_bf16_fp8_->configureWorkspace(workspace_ptr);
    runner_fp8_fp8_->configureWorkspace(workspace_ptr);
  }

  std::unique_ptr<
      kernels::CutlassFp8BlockScaleGemmRunner<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16>>
      runner_bf16_bf16_;
  std::unique_ptr<
      kernels::CutlassFp8BlockScaleGemmRunner<__nv_bfloat16, __nv_fp8_e4m3, __nv_bfloat16>>
      runner_bf16_fp8_;
  std::unique_ptr<
      kernels::CutlassFp8BlockScaleGemmRunner<__nv_fp8_e4m3, __nv_fp8_e4m3, __nv_bfloat16>>
      runner_fp8_fp8_;

  char* workspace_ = nullptr;
};

tvm::ffi::Module init() {
  auto ptr = tvm::ffi::make_object<Fp8BlockScaleGemmRunner>();
  return tvm::ffi::Module(ptr);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(init, init);
