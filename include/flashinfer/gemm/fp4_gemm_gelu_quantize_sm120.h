/*
 * Copyright (c) 2026 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef FLASHINFER_GEMM_FP4_GEMM_GELU_QUANTIZE_SM120_H_
#define FLASHINFER_GEMM_FP4_GEMM_GELU_QUANTIZE_SM120_H_

#include <cstddef>
#include <cstdint>

#include "cute/tensor.hpp"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/thread/activation.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

namespace flashinfer::gemm {

static __global__ void clear_fp4_scale_tail(uint32_t* tail, int valid_rows) {
  // Each 128x4 atom stores four 32-row planes interleaved in 4-byte words.
  const int row = threadIdx.x / 4 + (threadIdx.x % 4) * 32;
  if (row >= valid_rows) {
    tail[blockIdx.x * 128 + threadIdx.x] = 0;
  }
}

inline cudaError_t clear_fp4_gelu_scale_padding(void* scales, int m, int n, cudaStream_t stream) {
  const int column_tiles = n / 64;
  auto* tail = static_cast<uint32_t*>(scales) + size_t(m / 128) * 128 * column_tiles;
  clear_fp4_scale_tail<<<column_tiles, 128, 0, stream>>>(tail, m % 128);
  return cudaGetLastError();
}

inline cutlass::Status fp4_gemm_gelu_quantize_sm120(const void* a, const void* b,
                                                    const void* a_descale, const void* b_descale,
                                                    const float* alpha, const void* bias,
                                                    const float* output_global_scale, void* out,
                                                    void* out_scale, int m, int n, int k,
                                                    int device_id, cudaStream_t stream) {
  using namespace cute;
  using Arch = cutlass::arch::Sm120;
  using OpClass = cutlass::arch::OpClassBlockScaledTensorOp;
  using PackedElement = cutlass::float_e2m1_t;
  using Scale = cutlass::float_ue4m3_t;
  using Operand = cutlass::nv_float4_t<PackedElement>;
  using Bias = cutlass::bfloat16_t;
  using Tile = Shape<_128, _128, _128>;
  using Cluster = Shape<_1, _1, _1>;
  using RowMajor = cutlass::layout::RowMajor;
  using ColumnMajor = cutlass::layout::ColumnMajor;
  using Fusion = cutlass::epilogue::fusion::LinCombPerColBiasEltActBlockScaleFactor<
      cutlass::epilogue::thread::GELU_taylor, 16, PackedElement, float, Scale, RowMajor, Bias,
      void>;
  using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      Arch, OpClass, Tile, Cluster, cutlass::epilogue::collective::EpilogueTileAuto, float, float,
      void, RowMajor, 32, PackedElement, RowMajor, 32,
      cutlass::epilogue::collective::EpilogueScheduleAuto, Fusion>::CollectiveOp;
  using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      Arch, OpClass, Operand, RowMajor, 32, Operand, ColumnMajor, 32, float, Tile, Cluster,
      cutlass::gemm::collective::StageCountAutoCarveout<sizeof(typename Epilogue::SharedStorage)>,
      cutlass::gemm::KernelTmaWarpSpecializedCooperative>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Mainloop, Epilogue,
                                                      cutlass::gemm::StaticPersistentScheduler>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
  using ScaleLayout = typename Mainloop::Sm1xxBlkScaledConfig;

  Gemm::Arguments args{};
  args.mode = cutlass::gemm::GemmUniversalMode::kGemm;
  args.problem_shape = make_shape(m, n, k, 1);
  args.mainloop.ptr_A = static_cast<const PackedElement*>(a);
  args.mainloop.ptr_B = static_cast<const PackedElement*>(b);
  args.mainloop.ptr_SFA = static_cast<const Scale*>(a_descale);
  args.mainloop.ptr_SFB = static_cast<const Scale*>(b_descale);
  args.mainloop.dA = cutlass::make_cute_packed_stride(Kernel::StrideA{}, make_shape(m, k, 1));
  args.mainloop.dB = cutlass::make_cute_packed_stride(Kernel::StrideB{}, make_shape(n, k, 1));
  args.mainloop.layout_SFA = ScaleLayout::tile_atom_to_shape_SFA(args.problem_shape);
  args.mainloop.layout_SFB = ScaleLayout::tile_atom_to_shape_SFB(args.problem_shape);
  args.epilogue.ptr_D = static_cast<PackedElement*>(out);
  args.epilogue.dC = cutlass::make_cute_packed_stride(Kernel::StrideC{}, make_shape(m, n, 1));
  args.epilogue.dD = cutlass::make_cute_packed_stride(Kernel::StrideD{}, make_shape(m, n, 1));
  args.epilogue.thread.alpha_ptr = alpha;
  args.epilogue.thread.bias_ptr = static_cast<const Bias*>(bias);
  args.epilogue.thread.norm_constant_ptr = output_global_scale;
  args.epilogue.thread.block_scale_factor_ptr = static_cast<Scale*>(out_scale);
  args.hw_info.device_id = device_id;
  args.hw_info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(device_id);

  auto status = Gemm::can_implement(args);
  if (status != cutlass::Status::kSuccess) {
    return status;
  }
  // The static persistent scheduler and this epilogue need no workspace.
  return Gemm{}(args, nullptr, stream);
}

}  // namespace flashinfer::gemm

#endif  // FLASHINFER_GEMM_FP4_GEMM_GELU_QUANTIZE_SM120_H_
