/*
 * Copyright (c) 2020-2023, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Ignore CUTLASS warnings about type punning
#ifdef __GNUC__  // Check if the compiler is GCC or Clang
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wstrict-aliasing"
#endif

#include "cute/tensor.hpp"
#include "cutlass/array.h"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/default_epilogue.hpp"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_grouped.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/gemm/kernel/default_gemm_grouped.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/numeric_conversion.h"
#include "cutlass/tensor_ref.h"
#include "cutlass_extensions/compute_occupancy.h"
#include "cutlass_extensions/epilogue_helpers.h"
#include "cutlass_extensions/gemm/kernel/default_fpA_intB_traits.h"
#include "cutlass_extensions/gemm/kernel/moe_cutlass_kernel.h"
#include "cutlass_extensions/gemm/threadblock/default_mma.h"

#ifdef __GNUC__  // Check if the compiler is GCC or Clang
#pragma GCC diagnostic pop
#endif

#include <cuda.h>
#include <cuda_fp16.h>
#include <math.h>

#include <mutex>
#include <sstream>

#include "../include/moe_gemm_kernels.h"
#include "./launchers/moe_gemm_tma_ws_launcher.h"
#include "./moe_tma_warp_specialized_traits.h"
#include "flashinfer/trtllm/common/config.h"
#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/kernels/cutlass_kernels/cutlass_heuristic.h"
#include "tensorrt_llm/kernels/cutlass_kernels/cutlass_type_conversion.h"

TRTLLM_NAMESPACE_BEGIN

namespace kernels::cutlass_kernels_oss {
#if defined(ENABLE_FP4)
using tensorrt_llm::kernels::cutlass_kernels::Fp4Type;
#endif
using tensorrt_llm::kernels::cutlass_kernels::TmaWarpSpecializedGroupedGemmInput;
using EpilogueFusion = TmaWarpSpecializedGroupedGemmInput::EpilogueFusion;

// The Windows port splits the nested generic lambdas into an explicit template: the MSVC host
// compiler fails on the original form. Behaviour is identical.
template <typename Arch, typename T, typename WeightType, typename OutputType, typename EpilogueTag,
          EpilogueFusion FUSION, typename TileShape, typename ClusterShape, bool IsMXFPX,
          bool DynamicCga, bool SwapAB>
auto getDispatchFunctionForSM100Impl(cutlass_extensions::EpilogueScheduleType epilogue_schedule) {
#if defined(ENABLE_FP4)
  constexpr bool is_block_scaled =
      IsMXFPX || std::is_same_v<T, Fp4Type> || std::is_same_v<WeightType, Fp4Type>;
#else
  constexpr bool is_block_scaled = IsMXFPX;
#endif
  if constexpr ((!is_block_scaled || Arch::kMinComputeCapability == 103) &&
                FUSION != EpilogueFusion::FINALIZE && FUSION != EpilogueFusion::ACTIVATION) {
    auto func_map = std::array{
        &kernels::cutlass_kernels_oss::tma_warp_specialized_generic_moe_gemm_kernelLauncher<
            Arch, T, WeightType, OutputType, cutlass::epilogue::PtrArrayNoSmemWarpSpecialized,
            EpilogueTag, FUSION, TileShape, ClusterShape, IsMXFPX, DynamicCga, false, SwapAB>,
        &kernels::cutlass_kernels_oss::tma_warp_specialized_generic_moe_gemm_kernelLauncher<
            Arch, T, WeightType, OutputType, cutlass::epilogue::PtrArrayTmaWarpSpecialized,
            EpilogueTag, FUSION, TileShape, ClusterShape, IsMXFPX, DynamicCga, false, SwapAB>

    };
    bool const tma_epilogue = epilogue_schedule == cutlass_extensions::EpilogueScheduleType::TMA;
    return func_map[tma_epilogue];
  } else {
    static_assert(FUSION == EpilogueFusion::FINALIZE || Arch::kMinComputeCapability != 103,
                  "SM103 should support both epilogue schedules");
    TLLM_CHECK_WITH_INFO(
        epilogue_schedule == cutlass_extensions::EpilogueScheduleType::TMA,
        "No Smem epilogue schedule is not supported for block scaled types, finalize "
        "fusion, or activation fusion");
    return &kernels::cutlass_kernels_oss::tma_warp_specialized_generic_moe_gemm_kernelLauncher<
        Arch, T, WeightType, OutputType, cutlass::epilogue::PtrArrayTmaWarpSpecialized, EpilogueTag,
        FUSION, TileShape, ClusterShape, IsMXFPX, DynamicCga, false, SwapAB>;
  }
}

template <typename Arch, typename T, typename WeightType, typename OutputType, typename EpilogueTag,
          EpilogueFusion FUSION, typename TileShape, typename ClusterShape, bool IsMXFPX>
auto getDispatchFunctionForSM100(cutlass_extensions::EpilogueScheduleType epilogue_schedule,
                                 bool dynamic_cga, bool swap_ab) {
  if constexpr (FUSION == EpilogueFusion::ACTIVATION) {
    TLLM_CHECK_WITH_INFO(!swap_ab, "Activation epilogue fusion does not support swap_ab tactics");
    if (dynamic_cga) {
      return getDispatchFunctionForSM100Impl<Arch, T, WeightType, OutputType, EpilogueTag, FUSION,
                                             TileShape, ClusterShape, IsMXFPX, true, false>(
          epilogue_schedule);
    }
    return getDispatchFunctionForSM100Impl<Arch, T, WeightType, OutputType, EpilogueTag, FUSION,
                                           TileShape, ClusterShape, IsMXFPX, false, false>(
        epilogue_schedule);
  } else {
    if (swap_ab) {
      if (dynamic_cga) {
        return getDispatchFunctionForSM100Impl<Arch, T, WeightType, OutputType, EpilogueTag, FUSION,
                                               TileShape, ClusterShape, IsMXFPX, true, true>(
            epilogue_schedule);
      }
      return getDispatchFunctionForSM100Impl<Arch, T, WeightType, OutputType, EpilogueTag, FUSION,
                                             TileShape, ClusterShape, IsMXFPX, false, true>(
          epilogue_schedule);
    }
    if (dynamic_cga) {
      return getDispatchFunctionForSM100Impl<Arch, T, WeightType, OutputType, EpilogueTag, FUSION,
                                             TileShape, ClusterShape, IsMXFPX, true, false>(
          epilogue_schedule);
    }
    return getDispatchFunctionForSM100Impl<Arch, T, WeightType, OutputType, EpilogueTag, FUSION,
                                           TileShape, ClusterShape, IsMXFPX, false, false>(
        epilogue_schedule);
  }
}

template <typename Arch, typename T, typename WeightType, typename OutputType, typename EpilogueTag,
          EpilogueFusion FUSION, typename TileShape, typename ClusterShape, bool IsMXFPX>
void dispatchMoeGemmFinalDispatchTmaWarpSpecialized(
    TmaWarpSpecializedGroupedGemmInput hopper_input, int num_experts,
    cutlass_extensions::CutlassGemmConfig gemm_config, int multi_processor_count,
    cudaStream_t stream, int* occupancy, size_t* workspace_size) {
  static_assert(
      (Arch::kMinComputeCapability == 90 &&
       kernels::cutlass_kernels::isValidHopperMOESpecialisation<T, WeightType, EpilogueTag>()) ||
          (Arch::kMinComputeCapability >= 100 &&
           kernels::cutlass_kernels::isValidBlackwellMOESpecialisation<T, WeightType,
                                                                       EpilogueTag>()),
      "Invalid TMA WS configuration invoked, fallback to Sm80");

  TLLM_CHECK_WITH_INFO(workspace_size || hopper_input.isValid(),
                       "Hopper specialisation is missing additional input information");

  if constexpr (Arch::kMinComputeCapability < 90) {
    TLLM_THROW("Invalid architecture instantiated");
  }
#ifndef COMPILE_HOPPER_TMA_GROUPED_GEMMS
  else if constexpr (Arch::kMinComputeCapability >= 90 && Arch::kMinComputeCapability < 100) {
    TLLM_THROW(
        "Please recompile with support for hopper by passing 90-real as an arch to "
        "build_wheel.py.");
  }
#endif
#ifndef COMPILE_BLACKWELL_SM103_TMA_GROUPED_GEMMS
  else if constexpr (Arch::kMinComputeCapability == 103) {
    TLLM_THROW(
        "Please recompile with support for blackwell by passing 103-real as an arch to "
        "build_wheel.py.");
  }
#endif
#ifndef COMPILE_BLACKWELL_TMA_GROUPED_GEMMS
  else if constexpr (Arch::kMinComputeCapability >= 100 && Arch::kMinComputeCapability < 120) {
    TLLM_THROW(
        "Please recompile with support for blackwell by passing 100-real as an arch to "
        "build_wheel.py.");
  }
#endif
#ifndef COMPILE_BLACKWELL_SM120_TMA_GROUPED_GEMMS
  else if constexpr (Arch::kMinComputeCapability >= 120) {
    TLLM_THROW(
        "Please recompile with support for blackwell by passing 120-real as an arch to "
        "build_wheel.py.");
  }
#endif
  else {
#if defined(ENABLE_FP4)
    constexpr static bool is_wfp4afp8 =
        std::is_same_v<T, __nv_fp8_e4m3> && std::is_same_v<WeightType, Fp4Type>;
#else
    constexpr static bool is_wfp4afp8 = false;
#endif
#if defined(ENABLE_FP8)
    constexpr static bool is_wfp8afp8 =
        std::is_same_v<T, __nv_fp8_e4m3> && std::is_same_v<WeightType, __nv_fp8_e4m3>;
#else
    constexpr static bool is_wfp8afp8 = false;
#endif
    constexpr static bool supports_mxfpx = is_wfp4afp8 || is_wfp8afp8;
    if constexpr (IsMXFPX && !supports_mxfpx) {
      TLLM_THROW("MXFPX is not supported for the selected weight combination");
    } else if constexpr (!IsMXFPX && is_wfp4afp8) {
      TLLM_THROW("MXFPX is the only supported scaling type for WFP4AFP8");
    } else {
      if constexpr (Arch::kMinComputeCapability >= 100 && Arch::kMinComputeCapability < 120) {
        bool const dynamic_cga =
            gemm_config.dynamic_cluster_shape != cutlass_extensions::ClusterShape::Undefined;
        bool const swap_ab = hopper_input.swap_ab;
        auto cluster_shape =
            cutlass_extensions::enum_to_shape_tuple(gemm_config.dynamic_cluster_shape);
        auto cluster_shape_cute = cute::Shape<int32_t, int32_t, cute::_1>{
            std::get<0>(cluster_shape), std::get<1>(cluster_shape), cute::_1{}};
        auto cluster_shape_fallback =
            cutlass_extensions::enum_to_shape_tuple(gemm_config.fallback_cluster_shape);
        auto cluster_shape_cute_fallback = cute::Shape<int32_t, int32_t, cute::_1>{
            std::get<0>(cluster_shape_fallback), std::get<1>(cluster_shape_fallback), cute::_1{}};

        // HACK debug the gemm_config used to produce selected_func
        // std::cout << "[SM100 gemm_config] sm_version=" << gemm_config.sm_version
        //           << ", tile_config_sm100=" << static_cast<int>(gemm_config.tile_config_sm100)
        //           << ", epilogue_schedule=" << static_cast<int>(gemm_config.epilogue_schedule)
        //           << ", dynamic_cluster_shape=" <<
        //           static_cast<int>(gemm_config.dynamic_cluster_shape)
        //           << ", fallback_cluster_shape="
        // << static_cast<int>(gemm_config.fallback_cluster_shape) << std::endl;

        auto selected_func =
            getDispatchFunctionForSM100<Arch, T, WeightType, OutputType, EpilogueTag, FUSION,
                                        TileShape, ClusterShape, IsMXFPX>(
                gemm_config.epilogue_schedule, dynamic_cga, swap_ab);
        selected_func(hopper_input, num_experts, multi_processor_count, stream, occupancy,
                      workspace_size, cluster_shape_cute, cluster_shape_cute_fallback);
      } else if constexpr (Arch::kMinComputeCapability >= 120 ||
                           Arch::kMinComputeCapability == 90) {
        using EpilogueSchedule = void;  // These are hardcoded in the launcher
        constexpr bool dynamic_cga = false;
        auto selected_func =
            hopper_input.swap_ab
                ? kernels::cutlass_kernels_oss::
                      tma_warp_specialized_generic_moe_gemm_kernelLauncher<
                          Arch, T, WeightType, OutputType, EpilogueSchedule, EpilogueTag, FUSION,
                          TileShape, ClusterShape, IsMXFPX, dynamic_cga, false, true>
                : kernels::cutlass_kernels_oss::
                      tma_warp_specialized_generic_moe_gemm_kernelLauncher<
                          Arch, T, WeightType, OutputType, EpilogueSchedule, EpilogueTag, FUSION,
                          TileShape, ClusterShape, IsMXFPX, dynamic_cga, false, false>;
        selected_func(hopper_input, num_experts, multi_processor_count, stream, occupancy,
                      workspace_size, {}, {});
      }
    }
  }
}

template <typename Arch, typename CtaShape, typename ClusterShape, typename DataType,
          typename WeightType, bool IsMXFPX>
constexpr bool are_tile_shapes_supported_sm100() {
  // We use a runtime cluster shape for SM100, so we only support 1x1x1 and 2x1x1 cluster shapes.
  if (cute::size<0>(ClusterShape{}) > 2 || cute::size<1>(ClusterShape{}) != 1 ||
      cute::size<2>(ClusterShape{}) != 1) {
    return false;
  }

  using namespace cute;
  // This is the epilogue shape. The MMA shape will be twice this for 2SM
  constexpr auto TileM = size<0>(CtaShape{});
  constexpr auto TileN = size<1>(CtaShape{});

  if constexpr (Arch::kMinComputeCapability == 103) {
#if defined(ENABLE_FP4)
    return std::is_same_v<DataType, Fp4Type> && std::is_same_v<WeightType, Fp4Type> &&
           TileM == 128 && (TileN == 128 || TileN == 256);
#else
    return false;
#endif
  }

  if constexpr (TileM != 64 && TileM != 128) {
    return false;
  }

#ifdef ENABLE_FP4
  if constexpr (std::is_same_v<DataType, Fp4Type> || std::is_same_v<WeightType, Fp4Type>) {
    // if (TileN % 64 != 0 || TileN < 128)
    // {
    //     return false;
    // }
    if ((TileN != 64 && TileN != 128 && TileN != 256) || TileM != 128) {
      return false;
    }
  }
#endif

#ifdef ENABLE_FP8
  if constexpr (IsMXFPX && std::is_same_v<DataType, __nv_fp8_e4m3> &&
                std::is_same_v<WeightType, __nv_fp8_e4m3>) {
    if ((TileN != 64 && TileN != 128 && TileN != 256) || TileM != 128) {
      return false;
    }
  }
#endif

  if constexpr (std::is_same_v<DataType, __nv_fp8_e4m3>) {
    if constexpr ((TileN == 16 || TileN == 8) && cute::size<0>(ClusterShape{}) == 1 &&
                  cute::size<1>(ClusterShape{}) == 1) {
      return true;
    }
  }

  if constexpr (TileN % 32 != 0 || TileN < 32 || TileN > 256) {
    return false;
  }

  if constexpr (cute::size<0>(ClusterShape{}) % 2 == 0 && TileN % 64 != 0) {
    return false;
  }

  return true;
}

template <typename CtaShape, typename ClusterShape, typename DataType>
constexpr bool are_tile_shapes_supported_sm120() {
  using namespace cute;
  if constexpr (cute::size<0>(ClusterShape{}) != 1 || cute::size<1>(ClusterShape{}) != 1 ||
                cute::size<2>(ClusterShape{}) != 1) {
    return false;
  }
  // This is the epilogue shape. The MMA shape will be twice this for 2SM
  constexpr auto TileM = size<0>(CtaShape{});
  constexpr auto TileN = size<1>(CtaShape{});
  constexpr auto TileK = size<2>(CtaShape{});

  return (TileM == 128 && TileN == 128 && TileK == 128) ||
         (TileM == 128 && TileN == 128 && TileK == 256) ||
         (TileM == 128 && TileN == 64 && TileK == 128) ||
         (TileM == 128 && TileN == 64 && TileK == 256) ||
         (TileM == 128 && TileN == 32 && TileK == 128) ||
         (TileM == 128 && TileN == 32 && TileK == 256) ||
         (TileM == 128 && TileN == 256 && TileK == 128) ||
         (TileM == 256 && TileN == 128 && TileK == 128);
}

/*
    1x1x1 cluster shape is are supported for any tile shape.

    2x1x1 cluster shape is only supported for when the M tile is at least 128.

    1x2x1 cluster shape is only supported when the N tile is at least 128.

    2x2x1 cluster shape is only supported when both the M and N tiles are at least 128.

    We make the above restrictions are to improve compilation speed in TRT-LLM by pruning kernels
    that may not be very useful in practice.
 */
template <typename Arch, typename CTAShape, typename ClusterShape, typename DataType,
          typename WeightType, bool IsMXFPX>
constexpr bool are_tile_shapes_supported() {
  if constexpr (Arch::kMinComputeCapability >= 100 && Arch::kMinComputeCapability < 120) {
    return are_tile_shapes_supported_sm100<Arch, CTAShape, ClusterShape, DataType, WeightType,
                                           IsMXFPX>();
  } else if constexpr (Arch::kMinComputeCapability == 120 || Arch::kMinComputeCapability == 121) {
    return are_tile_shapes_supported_sm120<CTAShape, ClusterShape, DataType>();
  }

  using namespace cute;
  [[maybe_unused]] constexpr int cta_m = get<0>(CTAShape{});
  [[maybe_unused]] constexpr int cta_n = get<1>(CTAShape{});
  constexpr int cga_m = get<0>(ClusterShape{});
  constexpr int cga_n = get<1>(ClusterShape{});

  if constexpr (cga_m == _1{} && cga_n == _1{}) {
    return true;
  } else if constexpr (cga_m == _2{} && cga_n == _1{} && cta_m >= _128{}) {
    return true;
  } else if constexpr (cga_m == _1{} && cga_n == _2{} && cta_n >= _128{}) {
    return true;
  } else if constexpr (cga_m == _2{} && cga_n == _2{} && cta_m >= _128{} && cta_n >= _128{}) {
    return true;
  } else {
    return false;
  }
}

template <typename Arch, typename T, typename WeightType, typename OutputType, typename EpilogueTag,
          EpilogueFusion FUSION, typename TileShape, bool IsMXFPX>
void dispatchMoeGemmSelectClusterShapeTmaWarpSpecialized(
    TmaWarpSpecializedGroupedGemmInput hopper_input, int num_experts,
    cutlass_extensions::CutlassGemmConfig gemm_config, int multi_processor_count,
    cudaStream_t stream, int* occupancy, size_t* workspace_size) {
  using namespace cute;
  // This uses the fallback cluster shape for sm100 if a dynamic cluster shape is requested.
  switch (gemm_config.cluster_shape) {
#define SHAPE_CASE(M, N, K)                                                                        \
  case cutlass_extensions::ClusterShape::ClusterShape_##M##x##N##x##K: {                           \
    using ClusterShape = Shape<_##M, _##N, _##K>;                                                  \
    if constexpr (are_tile_shapes_supported<Arch, TileShape, ClusterShape, T, WeightType,          \
                                            IsMXFPX>()) {                                          \
      dispatchMoeGemmFinalDispatchTmaWarpSpecialized<Arch, T, WeightType, OutputType, EpilogueTag, \
                                                     FUSION, TileShape, ClusterShape, IsMXFPX>(    \
          hopper_input, num_experts, gemm_config, multi_processor_count, stream, occupancy,        \
          workspace_size);                                                                         \
      break;                                                                                       \
    } else {                                                                                       \
      TLLM_THROW(                                                                                  \
          "%s\nUnsupported tile (%d, %d, %d) and cluster (%d, %d, %d) shape combination for arch " \
          "%d.\nConfig "                                                                           \
          "was %s",                                                                                \
          __PRETTY_FUNCTION__, (int)cute::get<0>(TileShape{}), (int)cute::get<1>(TileShape{}),     \
          (int)cute::get<2>(TileShape{}), M, N, K, (int)Arch::kMinComputeCapability,               \
          gemm_config.toString().c_str());                                                         \
    }                                                                                              \
  }

    SHAPE_CASE(1, 1, 1)
    SHAPE_CASE(1, 2, 1)

    SHAPE_CASE(2, 1, 1)
    SHAPE_CASE(2, 2, 1)

#undef SHAPE_CASE
    default:
      TLLM_THROW("Unsupported cluster shape config %d for MoE gemm.",
                 (int)gemm_config.cluster_shape);
  }
}

template <typename T, typename WeightType, typename OutputType, typename EpilogueTag,
          EpilogueFusion FUSION>
void dispatchMoeGemmSelectTileShapeTmaWarpSpecialized(
    TmaWarpSpecializedGroupedGemmInput hopper_input, int num_experts,
    cutlass_extensions::CutlassGemmConfig gemm_config, int multi_processor_count,
    cudaStream_t stream, int* occupancy, size_t* workspace_size) {
  using namespace cute;
  auto dispatch_by_mxfpx = [&](auto is_mxfpx_t) {
    constexpr bool IsMXFPX = decltype(is_mxfpx_t)::value;

#define SHAPE_CASE(SMVERSION, M, N, K)                                                       \
  case cutlass_extensions::CutlassTileConfigSM##SMVERSION::CtaShape##M##x##N##x##K##B: {     \
    constexpr int KtileBytes =                                                               \
        (K * 8) /                                                                            \
        cutlass::sizeof_bits<                                                                \
            typename kernels::cutlass_kernels::TllmToCutlassTypeAdapter<T>::type>::value;    \
    using KTileDim = Int<KtileBytes>;                                                        \
    using TileShape = Shape<_##M, _##N, KTileDim>;                                           \
    dispatchMoeGemmSelectClusterShapeTmaWarpSpecialized<cutlass::arch::Sm##SMVERSION, T,     \
                                                        WeightType, OutputType, EpilogueTag, \
                                                        FUSION, TileShape, IsMXFPX>(         \
        hopper_input, num_experts, gemm_config, multi_processor_count, stream, occupancy,    \
        workspace_size);                                                                     \
    break;                                                                                   \
  }
#define DEFAULT_CASE(SMVERSION)                                                 \
  case cutlass_extensions::CutlassTileConfigSM##SMVERSION::Undefined:           \
    TLLM_THROW("GEMM config undefined.");                                       \
    break;                                                                      \
  case cutlass_extensions::CutlassTileConfigSM##SMVERSION::ChooseWithHeuristic: \
    TLLM_THROW("GEMM config should have already been set by heuristic.");       \
    break;                                                                      \
  default:                                                                      \
    TLLM_THROW("Unsupported tile shape config %d for MoE gemm.",                \
               (int)gemm_config.tile_config_sm##SMVERSION);                     \
    break;

    if (gemm_config.sm_version == 90) {
      if constexpr (!IsMXFPX && kernels::cutlass_kernels::isValidHopperMOESpecialisation<
                                    T, WeightType, EpilogueTag, FUSION>()) {
        switch (gemm_config.tile_config_sm90) {
          SHAPE_CASE(90, 128, 16, 128)
          SHAPE_CASE(90, 128, 32, 128)
          SHAPE_CASE(90, 128, 64, 128)
          SHAPE_CASE(90, 128, 128, 128)
          SHAPE_CASE(90, 128, 256, 128)
          SHAPE_CASE(90, 256, 128, 128)
          DEFAULT_CASE(90)
        }
      } else {
        TLLM_THROW("Unsupported SM90 configuration requested");
      }
    }
#if defined(ENABLE_FP4) && defined(COMPILE_BLACKWELL_SM103_TMA_GROUPED_GEMMS)
    // Check this before SM100 because we fall back to SM100 if not NVFP4
    else if (gemm_config.sm_version == 103 && std::is_same_v<T, Fp4Type> &&
             std::is_same_v<WeightType, Fp4Type>) {
      if constexpr (FUSION != EpilogueFusion::ACTIVATION &&
                    kernels::cutlass_kernels::isValidBlackwellMOESpecialisation<
                        T, WeightType, EpilogueTag, FUSION>()) {
        switch (gemm_config.tile_config_sm100) {
          SHAPE_CASE(103, 128, 128, 128)
          SHAPE_CASE(103, 128, 256, 128)

          DEFAULT_CASE(100)  // 100 because we use the same member variable for SM100 and SM103
        }
      } else {
        TLLM_THROW("Unsupported SM103 configuration requested");
      }
    }
#endif
    else if (gemm_config.sm_version >= 100 && gemm_config.sm_version < 120) {
      if constexpr (kernels::cutlass_kernels::isValidBlackwellMOESpecialisation<
                        T, WeightType, EpilogueTag, FUSION>()) {
        if constexpr (FUSION == EpilogueFusion::ACTIVATION) {
          // Match the activation operations emitted by generate_kernels.py. The K dimension in
          // the tactic enum is bytes; SHAPE_CASE converts it to elements for each input dtype.
          switch (gemm_config.tile_config_sm100) {
            SHAPE_CASE(100, 128, 64, 128)
            SHAPE_CASE(100, 128, 128, 128)
            SHAPE_CASE(100, 128, 256, 128)
            DEFAULT_CASE(100)
          }
        } else {
          switch (gemm_config.tile_config_sm100) {
            SHAPE_CASE(100, 64, 32, 128)
            SHAPE_CASE(100, 64, 64, 128)
            SHAPE_CASE(100, 64, 128, 128)
            SHAPE_CASE(100, 64, 256, 128)

            SHAPE_CASE(100, 128, 16, 128)
            SHAPE_CASE(100, 128, 32, 128)
            SHAPE_CASE(100, 128, 64, 128)
            SHAPE_CASE(100, 128, 128, 128)
            SHAPE_CASE(100, 128, 256, 128)

            // SHAPE_CASE(100, 128, 128, 64)
            // SHAPE_CASE(100, 128, 256, 64)
            DEFAULT_CASE(100)
          }
        }
      } else {
        TLLM_THROW("Unsupported SM100 configuration requested");
      }
    } else if (gemm_config.sm_version == 120 || gemm_config.sm_version == 121) {
      char const* const pretty_function = __PRETTY_FUNCTION__;
      TLLM_LOG_TRACE("At %s, SM120 config=%d", pretty_function,
                     (int)(gemm_config.tile_config_sm120));
      if constexpr (kernels::cutlass_kernels::isValidSM120MOESpecialisation<
                        T, WeightType, EpilogueTag, FUSION>()
                    // W-MXFP8 enablement: on SM120/121, plain (non-MX) fp8xfp8
                    // grouped is invalid (falls back to an SM90 collective); only emit the MX
                    // path so the MXFPX=false launcher is never referenced (else undefined
                    // symbol at load).
                    && (IsMXFPX ||
                        !(std::is_same_v<T, __nv_fp8_e4m3> &&
                          std::is_same_v<WeightType, __nv_fp8_e4m3>))) {
        switch (gemm_config.tile_config_sm120) {
#if !defined(_WIN32)
          SHAPE_CASE(120, 128, 32, 64)
          SHAPE_CASE(120, 128, 32, 128)
          SHAPE_CASE(120, 128, 64, 64)
          SHAPE_CASE(120, 128, 64, 128)
#endif
          SHAPE_CASE(120, 128, 128, 64)
          SHAPE_CASE(120, 128, 128, 128)
          SHAPE_CASE(120, 128, 256, 64)
          SHAPE_CASE(120, 256, 128, 64)
          DEFAULT_CASE(120)
        }
      }
    }
#undef SHAPE_CASE
#undef DEFAULT_CASE
  };

  bool const use_mxfpx = hopper_input.fpX_block_scaling_type ==
                         TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::MXFPX;
  if constexpr (FUSION == EpilogueFusion::ACTIVATION) {
    if constexpr (std::is_same_v<T, __nv_fp8_e4m3>) {
      TLLM_CHECK_WITH_INFO(use_mxfpx, "MXFP8 activation epilogue fusion requires block scaling");
      dispatch_by_mxfpx(tensorrt_llm::common::ConstBool<true>{});
    } else {
      TLLM_CHECK_WITH_INFO(!use_mxfpx,
                           "BF16 activation epilogue fusion does not use block scaling");
      dispatch_by_mxfpx(tensorrt_llm::common::ConstBool<false>{});
    }
  } else if (use_mxfpx) {
    dispatch_by_mxfpx(tensorrt_llm::common::ConstBool<true>{});
  } else {
    dispatch_by_mxfpx(tensorrt_llm::common::ConstBool<false>{});
  }
}

template <typename T, typename WeightType, typename OutputType, EpilogueFusion FUSION>
size_t calcMaxWorkspaceSizeTmaWarpSpecialized(
    int num_experts, cutlass_extensions::CutlassGemmConfig gemm_config, int multi_processor_count,
    TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType fpX_block_scaling_type) {
  size_t count = 0;
  TmaWarpSpecializedGroupedGemmInput input{};
  input.fpX_block_scaling_type = fpX_block_scaling_type;
  // Most of the values are ignored for WS size calculation. We reuse the function to reduce the
  // template bloat
  dispatchMoeGemmSelectTileShapeTmaWarpSpecialized<T, WeightType, OutputType,
                                                   cutlass_extensions::EpilogueOpDefault, FUSION>(
      input, num_experts, gemm_config, multi_processor_count, cudaStream_t{0}, nullptr, &count);
  return count;
}

}  // namespace kernels::cutlass_kernels_oss

TRTLLM_NAMESPACE_END
