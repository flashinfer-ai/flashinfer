/*
 * Copyright (c) 2023 by FlashInfer team.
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

#include <cutlass/fast_math.h>
#include <cutlass/numeric_conversion.h>

#include <cstdint>
#include <cstring>
#include <flashinfer/attention/mask.cuh>
#include <flashinfer/attention/scheduler.cuh>
#include <flashinfer/layout.cuh>
#include <flashinfer/math.cuh>

#include "batch_prefill_sm90_config.inc"
#include "tvm/ffi/container/array.h"
#include "tvm_ffi_utils.h"

namespace flashinfer {

template <uint32_t HEAD_DIM_QK, uint32_t HEAD_DIM_VO, MaskMode MASK_MODE, bool LEFT_SLIDING_WINDOW,
          bool SAME_SCHEDULE_FOR_ALL_HEADS, typename AttentionVariant, typename Params>
cudaError_t BatchPrefillWithRaggedKVCacheDispatched(Params& params, bool enable_pdl,
                                                    cudaStream_t stream);

template <uint32_t HEAD_DIM_QK, uint32_t HEAD_DIM_VO, MaskMode MASK_MODE, bool LEFT_SLIDING_WINDOW,
          bool SAME_SCHEDULE_FOR_ALL_HEADS, typename AttentionVariant, typename Params>
cudaError_t BatchPrefillWithPagedKVCacheDispatched(Params& params, bool enable_pdl,
                                                   cudaStream_t stream);

}  // namespace flashinfer

using namespace flashinfer;

using tvm::ffi::Array;
using tvm::ffi::Optional;

namespace flashinfer::sm90_prefill_detail {

void CheckPackGQATensorAlignment(ffi::TensorView t, const char* name) {
  const int64_t elem_size = static_cast<int64_t>(get_element_size(t));
  TVM_FFI_ICHECK_EQ(t.stride(2), 1) << "SM90 PACK_GQA requires unit innermost stride for " << name;
  TVM_FFI_ICHECK_EQ(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16, 0u)
      << "SM90 PACK_GQA requires 16-byte aligned base pointer for " << name;
  TVM_FFI_ICHECK_EQ((t.stride(0) * elem_size) % 16, 0)
      << "SM90 PACK_GQA requires 16-byte aligned token stride for " << name;
  TVM_FFI_ICHECK_EQ((t.stride(1) * elem_size) % 16, 0)
      << "SM90 PACK_GQA requires 16-byte aligned head stride for " << name;
}

template <typename DTypeO, int HEAD_DIM_VO, typename IdType>
__global__ void SplitKVCombineKernel(
    const float* __restrict__ o_accum, const float* __restrict__ lse_accum,
    const SplitMergeDesc<IdType>* __restrict__ merge_descs,
    const IdType* __restrict__ merge_row_indptr, const uint32_t* __restrict__ num_merge_tiles_ptr,
    DTypeO* __restrict__ o_ptr, float* __restrict__ lse_ptr, int64_t o_stride_n, int64_t o_stride_h,
    int num_qo_heads, bool pack_gqa, cutlass::FastDivmod group_size_fastdiv, bool enable_pdl) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if (enable_pdl) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
  }
#endif
  const uint32_t num_tiles = *num_merge_tiles_ptr;
  if (num_tiles == 0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (enable_pdl) {
      asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    }
#endif
    return;
  }
  const int64_t total_rows = static_cast<int64_t>(merge_row_indptr[num_tiles]);
  const int lane = threadIdx.x;
  const int64_t row_stride = static_cast<int64_t>(gridDim.x) * blockDim.y;
  int64_t row_gid = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;

  static_assert(HEAD_DIM_VO % 4 == 0);
  constexpr int kNumVecs = HEAD_DIM_VO / 4;
  constexpr int kVecsPerLane = (kNumVecs + 31) / 32;
  constexpr int kMaxCachedChunks = 4;  // 128 splits cached in 4 registers per lane

  cutlass::NumericConverter<DTypeO, float, cutlass::FloatRoundStyle::round_to_nearest> conv;

  for (; row_gid < total_rows; row_gid += row_stride) {
    // Binary search upper_bound - 1 on merge_row_indptr[0..num_tiles].
    uint32_t lo = 0;
    uint32_t hi = num_tiles;
    while (lo + 1 < hi) {
      const uint32_t mid = lo + ((hi - lo) >> 1);
      if (static_cast<int64_t>(merge_row_indptr[mid]) <= row_gid) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const SplitMergeDesc<IdType> desc = merge_descs[lo];
    const int local_row = static_cast<int>(row_gid - static_cast<int64_t>(merge_row_indptr[lo]));
    const int num_splits = desc.num_splits;
    const int64_t row_slot_base =
        static_cast<int64_t>(desc.slot_base) + int64_t(local_row) * num_splits;

    int q_pos = static_cast<int>(desc.q_tile_start) + local_row;
    int g = 0;
    if (pack_gqa) {
      group_size_fastdiv(q_pos, g, q_pos);
    }
    const int64_t out_row = static_cast<int64_t>(desc.qo_indptr) + q_pos;
    const int64_t out_head = static_cast<int64_t>(desc.head_idx) + g;
    DTypeO* out_base = o_ptr + out_row * o_stride_n + out_head * o_stride_h;

    float lse_cache[kMaxCachedChunks];
    float lse_max = -math::inf;
    const int num_chunks = (num_splits + 31) >> 5;
    for (int c = 0; c < num_chunks; ++c) {
      const int s = (c << 5) + lane;
      const float ls = s < num_splits ? lse_accum[row_slot_base + s] : -math::inf;
      if (c < kMaxCachedChunks) {
        lse_cache[c] = ls;
      }
      lse_max = fmaxf(lse_max, ls);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      lse_max = fmaxf(lse_max, __shfl_xor_sync(0xffffffff, lse_max, offset));
    }

    if (lse_max == -math::inf) {
      static_assert(sizeof(DTypeO) == 2, "SplitKVCombineKernel uint2 store requires 16-bit DTypeO");
      const DTypeO zero_val = conv(0.0f);
      const DTypeO zero_vals[4] = {zero_val, zero_val, zero_val, zero_val};
#pragma unroll
      for (int v = 0; v < kVecsPerLane; ++v) {
        const int vec_idx = (v << 5) + lane;
        if (vec_idx < kNumVecs) {
          DTypeO* dst = out_base + vec_idx * 4;
          if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
            uint2 packed;
            memcpy(&packed, zero_vals, sizeof(uint2));
            *reinterpret_cast<uint2*>(dst) = packed;
          } else {
            dst[0] = zero_val;
            dst[1] = zero_val;
            dst[2] = zero_val;
            dst[3] = zero_val;
          }
        }
      }
      if (lse_ptr != nullptr && lane == 0) {
        lse_ptr[out_row * int64_t(num_qo_heads) + out_head] = -math::inf;
      }
      continue;
    }

    float denom = 0.0f;
    for (int c = 0; c < num_chunks; ++c) {
      const int s = (c << 5) + lane;
      float ls = -math::inf;
      if (c < kMaxCachedChunks) {
        ls = lse_cache[c];
      } else if (s < num_splits) {
        ls = lse_accum[row_slot_base + s];
      }
      const float w = (s < num_splits && ls != -math::inf) ? exp2f(ls - lse_max) : 0.0f;
      if (c < kMaxCachedChunks) {
        lse_cache[c] = w;
      }
      denom += w;
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      denom += __shfl_xor_sync(0xffffffff, denom, offset);
    }
    const float inv_denom = 1.0f / denom;

    float4 acc[kVecsPerLane];
#pragma unroll
    for (int v = 0; v < kVecsPerLane; ++v) {
      acc[v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    for (int s = 0; s < num_splits; ++s) {
      const int c = s >> 5;
      float w_raw;
      if (c < kMaxCachedChunks) {
        w_raw = __shfl_sync(0xffffffff, lse_cache[c], s & 31);
      } else {
        const float ls = lse_accum[row_slot_base + s];
        w_raw = (ls != -math::inf) ? exp2f(ls - lse_max) : 0.0f;
      }
      const float ws = w_raw * inv_denom;
      if (ws == 0.0f) continue;
      const float4* src_row =
          reinterpret_cast<const float4*>(o_accum + (row_slot_base + s) * HEAD_DIM_VO);
#pragma unroll
      for (int v = 0; v < kVecsPerLane; ++v) {
        const int vec_idx = (v << 5) + lane;
        if (vec_idx < kNumVecs) {
          const float4 ov = src_row[vec_idx];
          acc[v].x += ws * ov.x;
          acc[v].y += ws * ov.y;
          acc[v].z += ws * ov.z;
          acc[v].w += ws * ov.w;
        }
      }
    }

#pragma unroll
    for (int v = 0; v < kVecsPerLane; ++v) {
      const int vec_idx = (v << 5) + lane;
      if (vec_idx < kNumVecs) {
        const DTypeO out_vals[4] = {conv(acc[v].x), conv(acc[v].y), conv(acc[v].z), conv(acc[v].w)};
        DTypeO* dst = out_base + vec_idx * 4;
        if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
          uint2 packed;
          memcpy(&packed, out_vals, sizeof(uint2));
          *reinterpret_cast<uint2*>(dst) = packed;
        } else {
          dst[0] = out_vals[0];
          dst[1] = out_vals[1];
          dst[2] = out_vals[2];
          dst[3] = out_vals[3];
        }
      }
    }

    if (lse_ptr != nullptr && lane == 0) {
      lse_ptr[out_row * int64_t(num_qo_heads) + out_head] = lse_max + math::ptx_log2(denom);
    }
  }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if (enable_pdl) {
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  }
#endif
}

template <typename DTypeO, int HEAD_DIM_VO, typename IdType>
cudaError_t LaunchSplitKVCombine(const PrefillPlanSM90Info& plan_info, void* float_buffer_ptr,
                                 void* int_buffer_ptr, DTypeO* o_ptr, float* lse_ptr,
                                 int64_t o_stride_n, int64_t o_stride_h, int num_qo_heads,
                                 int group_size, bool enable_pdl, cudaStream_t stream) {
  if (!plan_info.split_kv || plan_info.combine_eager_rows == 0) {
    return cudaSuccess;
  }
  int device = 0;
  FLASHINFER_CUDA_CALL(cudaGetDevice(&device));
  int num_sm = 0;
  FLASHINFER_CUDA_CALL(cudaDeviceGetAttribute(&num_sm, cudaDevAttrMultiProcessorCount, device));

  dim3 block_dim;
  dim3 grid_dim;
  if (plan_info.combine_eager_rows > 0) {
    const int64_t rows = plan_info.combine_eager_rows;
    if (rows <= num_sm) {
      block_dim = dim3(32, 1);
      grid_dim = dim3(static_cast<unsigned>(rows));
    } else {
      block_dim = dim3(32, 4);
      grid_dim = dim3(static_cast<unsigned>(flashinfer::ceil_div(rows, int64_t(4))));
    }
  } else {
    // CUDA graph mode: persistent fixed grid over runtime merge_row_indptr[*num_merge_tiles_ptr].
    block_dim = dim3(32, 4);
    grid_dim = dim3(static_cast<unsigned>(num_sm * 2));
  }

  const float* o_accum = GetPtrFromBaseOffset<float>(float_buffer_ptr, plan_info.v_offset);
  const float* lse_accum = GetPtrFromBaseOffset<float>(float_buffer_ptr, plan_info.s_offset);
  const auto* merge_descs =
      GetPtrFromBaseOffset<SplitMergeDesc<IdType>>(int_buffer_ptr, plan_info.merge_desc_offset);
  const IdType* merge_row_indptr =
      GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.merge_row_indptr_offset);
  const uint32_t* num_merge_tiles_ptr =
      GetPtrFromBaseOffset<uint32_t>(int_buffer_ptr, plan_info.num_merge_tiles_offset);
  const bool pack_gqa = plan_info.pack_gqa;
  cutlass::FastDivmod group_size_fastdiv(group_size);

  if (enable_pdl) {
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = grid_dim;
    config.blockDim = block_dim;
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    config.attrs = attrs;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, SplitKVCombineKernel<DTypeO, HEAD_DIM_VO, IdType>, o_accum,
                              lse_accum, merge_descs, merge_row_indptr, num_merge_tiles_ptr, o_ptr,
                              lse_ptr, o_stride_n, o_stride_h, num_qo_heads, pack_gqa,
                              group_size_fastdiv, enable_pdl);
  }
  SplitKVCombineKernel<DTypeO, HEAD_DIM_VO, IdType><<<grid_dim, block_dim, 0, stream>>>(
      o_accum, lse_accum, merge_descs, merge_row_indptr, num_merge_tiles_ptr, o_ptr, lse_ptr,
      o_stride_n, o_stride_h, num_qo_heads, pack_gqa, group_size_fastdiv, false);
  return cudaGetLastError();
}

}  // namespace flashinfer::sm90_prefill_detail

using flashinfer::sm90_prefill_detail::CheckPackGQATensorAlignment;
using flashinfer::sm90_prefill_detail::LaunchSplitKVCombine;

Array<int64_t> BatchPrefillWithKVCacheSM90Plan(
    ffi::TensorView float_workspace_buffer, ffi::TensorView int_workspace_buffer,
    ffi::TensorView page_locked_int_workspace_buffer, ffi::TensorView qo_indptr,
    ffi::TensorView kv_indptr, ffi::TensorView kv_len_arr, int64_t total_num_rows,
    int64_t batch_size, int64_t num_qo_heads, int64_t num_kv_heads, int64_t page_size,
    bool enable_cuda_graph, int64_t head_dim_qk, int64_t head_dim_vo, bool causal,
    int64_t window_left, bool disable_split_kv) {
  TVM_FFI_ICHECK_EQ(get_element_size(qo_indptr), sizeof(IdType))
      << "qo_indptr dtype mismatch with compiled IdType";
  TVM_FFI_ICHECK_EQ(get_element_size(kv_indptr), sizeof(IdType))
      << "kv_indptr dtype mismatch with compiled IdType";
  TVM_FFI_ICHECK_EQ(get_element_size(kv_len_arr), sizeof(IdType))
      << "kv_len_arr dtype mismatch with compiled IdType";
  size_t float_workspace_size_in_bytes =
      float_workspace_buffer.size(0) * get_element_size(float_workspace_buffer);
  size_t int_workspace_size_in_bytes =
      int_workspace_buffer.size(0) * get_element_size(int_workspace_buffer);

  flashinfer::PrefillPlanSM90Info plan_info;

  ffi::CUDADeviceGuard device_guard(float_workspace_buffer.device().device_id);
  const cudaStream_t stream = get_stream(float_workspace_buffer.device());
  const bool allow_split_kv =
      !disable_split_kv && window_left < 0 && SupportsPackGQA<DefaultVariantForPlan>::value;

  cudaError_t status = PrefillSM90Plan(
      float_workspace_buffer.data_ptr(), float_workspace_size_in_bytes,
      int_workspace_buffer.data_ptr(), page_locked_int_workspace_buffer.data_ptr(),
      int_workspace_size_in_bytes, plan_info, static_cast<IdType*>(qo_indptr.data_ptr()),
      static_cast<IdType*>(kv_indptr.data_ptr()), static_cast<IdType*>(kv_len_arr.data_ptr()),
      total_num_rows, batch_size, num_qo_heads, num_kv_heads, head_dim_qk, head_dim_vo, page_size,
      causal, enable_cuda_graph,
      /*sizeof_dtype_o=*/2, stream, SupportsPackGQA<DefaultVariantForPlan>::value,
      static_cast<int32_t>(window_left), allow_split_kv);

  TVM_FFI_ICHECK(status == cudaSuccess)
      << "PrefillSM90Plan failed with error: " << cudaGetErrorString(status);

  return Array(plan_info.ToVector());
}

Array<int64_t> BatchPrefillWithKVCacheSM90WorkspaceSize(
    ffi::TensorView device_buffer, ffi::TensorView qo_indptr, ffi::TensorView kv_indptr,
    ffi::TensorView kv_len_arr, int64_t total_num_rows, int64_t batch_size, int64_t num_qo_heads,
    int64_t num_kv_heads, int64_t page_size, bool enable_cuda_graph, int64_t head_dim_qk,
    int64_t head_dim_vo, bool causal, int64_t window_left, bool disable_split_kv) {
  TVM_FFI_ICHECK_EQ(get_element_size(qo_indptr), sizeof(IdType))
      << "qo_indptr dtype mismatch with compiled IdType";
  TVM_FFI_ICHECK_EQ(get_element_size(kv_indptr), sizeof(IdType))
      << "kv_indptr dtype mismatch with compiled IdType";
  TVM_FFI_ICHECK_EQ(get_element_size(kv_len_arr), sizeof(IdType))
      << "kv_len_arr dtype mismatch with compiled IdType";
  size_t float_workspace_size_in_bytes = 0;
  size_t int_workspace_size_in_bytes = 0;

  ffi::CUDADeviceGuard device_guard(device_buffer.device().device_id);
  const cudaStream_t stream = get_stream(device_buffer.device());
  const bool allow_split_kv =
      !disable_split_kv && window_left < 0 && SupportsPackGQA<DefaultVariantForPlan>::value;

  cudaError_t status = PrefillSM90PlanWorkspaceSize(
      float_workspace_size_in_bytes, int_workspace_size_in_bytes,
      static_cast<IdType*>(qo_indptr.data_ptr()), static_cast<IdType*>(kv_indptr.data_ptr()),
      static_cast<IdType*>(kv_len_arr.data_ptr()), total_num_rows, batch_size, num_qo_heads,
      num_kv_heads, head_dim_qk, head_dim_vo, page_size, causal, enable_cuda_graph,
      /*sizeof_dtype_o=*/2, stream, SupportsPackGQA<DefaultVariantForPlan>::value,
      static_cast<int32_t>(window_left), allow_split_kv);

  TVM_FFI_ICHECK(status == cudaSuccess)
      << "PrefillSM90PlanWorkspaceSize failed with error: " << cudaGetErrorString(status);

  std::vector<int64_t> workspace_sizes = {
      static_cast<int64_t>(float_workspace_size_in_bytes),
      static_cast<int64_t>(int_workspace_size_in_bytes),
  };
  return Array(workspace_sizes);
}

void BatchPrefillWithRaggedKVCacheSM90Run(
    ffi::TensorView float_workspace_buffer, ffi::TensorView int_workspace_buffer,
    Array<int64_t> plan_info_vec, ffi::TensorView q, ffi::TensorView k, ffi::TensorView v,
    ffi::TensorView qo_indptr, ffi::TensorView kv_indptr, ffi::TensorView o,
    Optional<ffi::TensorView> maybe_lse, int64_t mask_mode_code, int64_t layout,
    int64_t window_left, bool enable_pdl ADDITIONAL_FUNC_PARAMS) {
  PrefillPlanSM90Info plan_info;
  plan_info.FromVector(std::vector<int64_t>(plan_info_vec.begin(), plan_info_vec.end()));

  if (maybe_lse) {
    const auto& lse = *maybe_lse;
    TVM_FFI_ICHECK_EQ(lse.size(0), q.size(0));
    TVM_FFI_ICHECK_EQ(lse.size(1), q.size(1));
  }
  if (q.size(0) == 0) return;

  if (plan_info.pack_gqa) {
    CheckPackGQATensorAlignment(q, "q");
    CheckPackGQATensorAlignment(o, "o");
  }

  void* float_buffer_ptr = float_workspace_buffer.data_ptr();
  void* int_buffer_ptr = int_workspace_buffer.data_ptr();

  int64_t head_dim_qk = q.size(2);
  int64_t head_dim_vo = v.size(2);

  QKVLayout kv_layout = static_cast<QKVLayout>(layout);

  ffi::CUDADeviceGuard device_guard(float_workspace_buffer.device().device_id);
  const cudaStream_t stream = get_stream(float_workspace_buffer.device());
  const MaskMode mask_mode = static_cast<MaskMode>(mask_mode_code);
  bool use_swa = window_left >= 0;
  TVM_FFI_ICHECK(!plan_info.split_kv || (!use_swa && mask_mode != MaskMode::kMultiItemScoring))
      << "SM90 split-KV is incompatible with sliding window or multi-item scoring";

  DISPATCH_context(
      DTypeQ, DTypeKV, DTypeO, IdType, MASK_MODE, HEAD_DIM_QK, HEAD_DIM_VO, USE_SLIDING_WINDOW,
      USE_LOGITS_SOFT_CAP, AttentionVariant, RaggedParams, PagedParams, [&] {
        RaggedParams params;

        params.q_ptr = static_cast<DTypeQ*>(q.data_ptr());
        params.k_ptr = static_cast<DTypeKV*>(k.data_ptr());
        params.v_ptr = static_cast<DTypeKV*>(v.data_ptr());
        params.o_ptr = static_cast<DTypeO*>(o.data_ptr());
        params.lse_ptr = maybe_lse ? static_cast<float*>(maybe_lse.value().data_ptr()) : nullptr;
        params.q_stride_n = q.stride(0);
        params.q_stride_h = q.stride(1);
        params.o_stride_n = o.stride(0);
        params.o_stride_h = o.stride(1);
        if (kv_layout == QKVLayout::kNHD) {
          params.k_stride_n = k.stride(0);
          params.k_stride_h = k.stride(1);
          params.v_stride_n = v.stride(0);
          params.v_stride_h = v.stride(1);
        } else {
          params.k_stride_h = k.stride(0);
          params.k_stride_n = k.stride(1);
          params.v_stride_h = v.stride(0);
          params.v_stride_n = v.stride(1);
        }
        params.nnz_qo = q.size(0);
        params.nnz_kv = k.size(kv_layout == QKVLayout::kNHD ? 0 : 1);
        params.num_qo_heads = q.size(1);
        params.num_kv_heads = k.size(kv_layout == QKVLayout::kNHD ? 1 : 0);
        params.group_size = params.num_qo_heads / params.num_kv_heads;
        params.window_left = window_left;
        params.causal = mask_mode_code == 1;
        params.cta_tile_q = plan_info.cta_tile_q;
        params.pack_gqa = plan_info.pack_gqa;
        params.qo_tile_indices =
            GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.qo_tile_indices_offset);
        params.qo_indptr = GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.qo_indptr_offset);
        params.kv_indptr = GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.kv_indptr_offset);
        params.qo_lens = GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.qo_len_offset);
        params.kv_lens = GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.kv_len_offset);
        params.head_indices =
            GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.head_indices_offset);
        params.work_indptr =
            GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.work_indptr_offset);
        params.batch_indices =
            GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.batch_indices_offset);
        if (plan_info.split_kv) {
          params.split_idx =
              GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.split_idx_offset);
          params.num_splits =
              GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.num_splits_offset);
          params.partial_slot_base =
              GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.partial_slot_base_offset);
          params.o_accum_ptr = GetPtrFromBaseOffset<float>(float_buffer_ptr, plan_info.v_offset);
          params.lse_accum_ptr = GetPtrFromBaseOffset<float>(float_buffer_ptr, plan_info.s_offset);
        }

        ADDITIONAL_PARAMS_SETTER

        bool same_schedule_for_all_heads = plan_info.same_schedule_for_all_heads;
        DISPATCH_BOOL(same_schedule_for_all_heads, SAME_SCHEDULER_FOR_ALL_HEADS, [&] {
          cudaError_t status = BatchPrefillWithRaggedKVCacheDispatched<
              HEAD_DIM_QK, HEAD_DIM_VO, MASK_MODE, USE_SLIDING_WINDOW, SAME_SCHEDULER_FOR_ALL_HEADS,
              AttentionVariant>(params, enable_pdl, stream);

          TVM_FFI_ICHECK(status == cudaSuccess)
              << "BatchPrefillWithRaggedKVCacheSM90Run failed with error: "
              << cudaGetErrorString(status);
          if (plan_info.split_kv) {
            status = LaunchSplitKVCombine<DTypeO, HEAD_DIM_VO, IdType>(
                plan_info, float_buffer_ptr, int_buffer_ptr, params.o_ptr, params.lse_ptr,
                params.o_stride_n, params.o_stride_h, params.num_qo_heads, params.group_size,
                enable_pdl, stream);
            TVM_FFI_ICHECK(status == cudaSuccess)
                << "SplitKVCombineKernel failed with error: " << cudaGetErrorString(status);
          }
          return true;
        });
      });
}

void BatchPrefillWithPagedKVCacheSM90Run(
    ffi::TensorView float_workspace_buffer, ffi::TensorView int_workspace_buffer,
    Array<int64_t> plan_info_vec, ffi::TensorView q, ffi::TensorView paged_k_cache,
    ffi::TensorView paged_v_cache, ffi::TensorView qo_indptr, ffi::TensorView paged_kv_indptr,
    ffi::TensorView paged_kv_indices, ffi::TensorView paged_kv_last_page_len, ffi::TensorView o,
    Optional<ffi::TensorView> maybe_lse, int64_t mask_mode_code, int64_t layout,
    int64_t window_left, bool enable_pdl ADDITIONAL_FUNC_PARAMS) {
  PrefillPlanSM90Info plan_info;
  plan_info.FromVector(std::vector<int64_t>(plan_info_vec.begin(), plan_info_vec.end()));

  if (maybe_lse) {
    const auto& lse = *maybe_lse;
    TVM_FFI_ICHECK_EQ(lse.size(0), q.size(0));
    TVM_FFI_ICHECK_EQ(lse.size(1), q.size(1));
  }
  if (q.size(0) == 0) return;

  if (plan_info.pack_gqa) {
    CheckPackGQATensorAlignment(q, "q");
    CheckPackGQATensorAlignment(o, "o");
  }
  QKVLayout kv_layout = static_cast<QKVLayout>(layout);
  int64_t num_kv_heads, page_size;
  int64_t head_dim_qk = q.size(2);
  int64_t head_dim_vo = paged_v_cache.size(3);
  if (kv_layout == QKVLayout::kHND) {
    num_kv_heads = paged_k_cache.size(1);
    page_size = paged_k_cache.size(2);
  } else {
    page_size = paged_k_cache.size(1);
    num_kv_heads = paged_k_cache.size(2);
  }

  void* float_buffer_ptr = float_workspace_buffer.data_ptr();
  void* int_buffer_ptr = int_workspace_buffer.data_ptr();

  ffi::CUDADeviceGuard device_guard(float_workspace_buffer.device().device_id);
  const cudaStream_t stream = get_stream(float_workspace_buffer.device());
  const MaskMode mask_mode = static_cast<MaskMode>(mask_mode_code);
  bool use_swa = window_left >= 0;
  TVM_FFI_ICHECK(!plan_info.split_kv || (!use_swa && mask_mode != MaskMode::kMultiItemScoring))
      << "SM90 split-KV is incompatible with sliding window or multi-item scoring";

  DISPATCH_context(
      DTypeQ, DTypeKV, DTypeO, IdType, MASK_MODE, HEAD_DIM_QK, HEAD_DIM_VO, USE_SLIDING_WINDOW,
      USE_LOGITS_SOFT_CAP, AttentionVariant, RaggedParams, PagedParams, [&] {
        PagedParams params;

        params.q_ptr = static_cast<DTypeQ*>(q.data_ptr());
        params.k_ptr = static_cast<DTypeKV*>(paged_k_cache.data_ptr());
        params.v_ptr = static_cast<DTypeKV*>(paged_v_cache.data_ptr());
        params.o_ptr = static_cast<DTypeO*>(o.data_ptr());
        params.lse_ptr = maybe_lse ? static_cast<float*>(maybe_lse.value().data_ptr()) : nullptr;
        params.q_stride_n = q.stride(0);
        params.q_stride_h = q.stride(1);
        params.o_stride_n = o.stride(0);
        params.o_stride_h = o.stride(1);
        if (kv_layout == QKVLayout::kNHD) {
          // (num_pages, page_size, num_heads, head_dim)
          params.k_stride_n = paged_k_cache.stride(1);
          params.k_stride_h = paged_k_cache.stride(2);
          params.v_stride_n = paged_v_cache.stride(1);
          params.v_stride_h = paged_v_cache.stride(2);
          // For sparse paged KV cache, store the stride between pages
          params.k_page_stride = paged_k_cache.stride(0);
          params.v_page_stride = paged_v_cache.stride(0);
        } else {
          // (num_pages, num_heads, page_size, head_dim)
          params.k_stride_h = paged_k_cache.stride(1);
          params.k_stride_n = paged_k_cache.stride(2);
          params.v_stride_h = paged_v_cache.stride(1);
          params.v_stride_n = paged_v_cache.stride(2);
          // For sparse paged KV cache, store the stride between pages
          params.k_page_stride = paged_k_cache.stride(0);
          params.v_page_stride = paged_v_cache.stride(0);
        }
        // Sparse mainloop assumes K and V have same strides for efficiency
        TVM_FFI_ICHECK_EQ(params.k_page_stride, params.v_page_stride)
            << "K and V must have same page stride for sparse attention";
        TVM_FFI_ICHECK_EQ(params.k_stride_n, params.v_stride_n)
            << "K and V must have same stride_n for sparse attention";
        params.nnz_qo = q.size(0);
        params.num_qo_heads = q.size(1);
        params.num_kv_heads = num_kv_heads;
        params.group_size = params.num_qo_heads / num_kv_heads;
        params.page_size = page_size;
        params.window_left = window_left;
        params.causal = mask_mode_code == 1;
        params.cta_tile_q = plan_info.cta_tile_q;
        params.pack_gqa = plan_info.pack_gqa;
        params.qo_tile_indices =
            GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.qo_tile_indices_offset);
        params.qo_indptr = GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.qo_indptr_offset);
        params.kv_indptr = GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.kv_indptr_offset);
        params.qo_lens = GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.qo_len_offset);
        params.kv_lens = GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.kv_len_offset);
        params.head_indices =
            GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.head_indices_offset);
        params.work_indptr =
            GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.work_indptr_offset);
        params.batch_indices =
            GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.batch_indices_offset);
        params.kv_indices = static_cast<IdType*>(paged_kv_indices.data_ptr());
        if (plan_info.split_kv) {
          params.split_idx =
              GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.split_idx_offset);
          params.num_splits =
              GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.num_splits_offset);
          params.partial_slot_base =
              GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.partial_slot_base_offset);
          params.o_accum_ptr = GetPtrFromBaseOffset<float>(float_buffer_ptr, plan_info.v_offset);
          params.lse_accum_ptr = GetPtrFromBaseOffset<float>(float_buffer_ptr, plan_info.s_offset);
        }

        ADDITIONAL_PARAMS_SETTER

        bool same_schedule_for_all_heads = plan_info.same_schedule_for_all_heads;
        DISPATCH_BOOL(same_schedule_for_all_heads, SAME_SCHEDULER_FOR_ALL_HEADS, [&] {
          cudaError_t status = BatchPrefillWithPagedKVCacheDispatched<
              HEAD_DIM_QK, HEAD_DIM_VO, MASK_MODE, USE_SLIDING_WINDOW, SAME_SCHEDULER_FOR_ALL_HEADS,
              AttentionVariant>(params, enable_pdl, stream);

          TVM_FFI_ICHECK(status == cudaSuccess)
              << "BatchPrefillWithPagedKVCacheSM90Run failed with error: "
              << cudaGetErrorString(status);
          if (plan_info.split_kv) {
            status = LaunchSplitKVCombine<DTypeO, HEAD_DIM_VO, IdType>(
                plan_info, float_buffer_ptr, int_buffer_ptr, params.o_ptr, params.lse_ptr,
                params.o_stride_n, params.o_stride_h, params.num_qo_heads, params.group_size,
                enable_pdl, stream);
            TVM_FFI_ICHECK(status == cudaSuccess)
                << "SplitKVCombineKernel failed with error: " << cudaGetErrorString(status);
          }
          return true;
        });
      });
}
