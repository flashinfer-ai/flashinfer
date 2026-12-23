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
#include <flashinfer/attention/cascade.cuh>
#include <flashinfer/attention/variants.cuh>
#include <flashinfer/pos_enc.cuh>

#include "pod_config.inc"
#include "tvm_ffi_utils.h"

namespace flashinfer {
template <uint32_t HEAD_DIM_QK, uint32_t HEAD_DIM_VO, PosEncodingMode POS_ENCODING_MODE,
          bool USE_FP16_QK_REDUCTION, MaskMode MASK_MODE_P, uint32_t CTA_TILE_Q,
          MaskMode MASK_MODE_D, typename PrefillAttentionVariant, typename DecodeAttentionVariant,
          typename PrefillParams, typename DecodeParams>
cudaError_t PODWithKVCacheTensorDispatched(PrefillParams prefill_params,
                                           typename PrefillParams::DTypeO* tmp,
                                           DecodeParams decode_params,
                                           typename DecodeParams::DTypeO* tmp_v, float* tmp_s,
                                           bool enable_pdl, cudaStream_t stream);

// Explicit instantiations owned by pod.cu to satisfy `extern template` declarations
// in the 16 per-mask kernel TUs without duplicating CUDA entry kernels.
template cudaError_t MergeStates<DTypeO, DTypeO>(DTypeO* v, float* s, DTypeO* v_merged,
                                                 float* s_merged, uint32_t num_index_sets,
                                                 uint32_t seq_len, uint32_t num_heads,
                                                 uint32_t head_dim, cudaStream_t stream);
template cudaError_t VariableLengthMergeStates<DTypeO, DTypeO, IdType>(
    DTypeO* v, float* s, IdType* indptr, DTypeO* v_merged, float* s_merged, uint32_t max_seq_len,
    uint32_t* seq_len, uint32_t num_heads, uint32_t head_dim, bool enable_pdl, cudaStream_t stream);

}  // namespace flashinfer

using namespace flashinfer;

using tvm::ffi::Array;
using tvm::ffi::Optional;

// Windows C1060 fix (the Windows port): the parameter assignments live in a separate template
// function because MSVC runs out of heap space on the large lambda bodies of DISPATCH_context.
template <MaskMode MASK_MODE_P, MaskMode MASK_MODE_D, typename DTypeQ, typename DTypeO,
          typename DTypeKV, uint32_t HEAD_DIM_QK, bool USE_SLIDING_WINDOW_P,
          bool USE_SLIDING_WINDOW_D, bool USE_LOGITS_SOFT_CAP, int HEAD_DIM_VO,
          auto POS_ENCODING_MODE, bool USE_FP16_QK_REDUCTION, typename PrefillParams,
          typename DecodeParams>
void pod_with_kv_cache_tensor_impl_(
    PrefillParams& prefill_params, DecodeParams& decode_params, const int64_t* k_strides_d,
    const int64_t* v_strides_d, TensorView q_p, TensorView k_p, TensorView v_p, TensorView o_p,
    Optional<TensorView> maybe_lse_p, unsigned int num_qo_heads, unsigned int num_kv_heads,
    unsigned int qo_len_p, unsigned int kv_len_p, uint32_t q_stride_n_p, uint32_t q_stride_h_p,
    uint32_t k_stride_n_p, uint32_t k_stride_h_p, uint32_t v_stride_n_p, uint32_t v_stride_h_p,
    int64_t window_left_p, Optional<TensorView> maybe_custom_mask_p,
    Optional<TensorView> maybe_alibi_slopes_p, double logits_soft_cap_p, double sm_scale_p,
    double rope_rcp_scale_p, double rope_rcp_theta_p, TensorView q_d, int64_t page_size_d,
    int64_t batch_size, QKVLayout kv_layout_d, TensorView paged_k_cache_d,
    TensorView paged_v_cache_d, TensorView paged_kv_indices_d, TensorView paged_kv_indptr_d,
    TensorView paged_kv_last_page_len_d, TensorView qo_indptr_d, TensorView o_d,
    Optional<TensorView> maybe_lse_d, int64_t window_left_d,
    Optional<TensorView> maybe_mask_indptr_d, Optional<TensorView> maybe_alibi_slopes_d,
    double logits_soft_cap_d, double sm_scale_d, double rope_rcp_scale_d, double rope_rcp_theta_d,
    void* int_buffer_ptr, const PrefillPlanInfo& plan_info) {
  using IdType = int32_t;

  // get q_stride_n and q_stride_h
  const auto q_stride_n_d = q_d.stride(0);
  const auto q_stride_h_d = q_d.stride(1);
  {
    // Make params a reference to prefill_params to set values
    PrefillParams& params = prefill_params;
    params.q = static_cast<DTypeQ*>(q_p.data_ptr());
    params.k = static_cast<DTypeKV*>(k_p.data_ptr());
    params.v = static_cast<DTypeKV*>(v_p.data_ptr());
    params.o = static_cast<DTypeO*>(o_p.data_ptr());
    params.lse =
        maybe_lse_p.has_value() ? static_cast<float*>(maybe_lse_p.value().data_ptr()) : nullptr;
    params.num_qo_heads = num_qo_heads;
    params.num_kv_heads = num_kv_heads;
    params.group_size = uint_fastdiv(num_qo_heads / num_kv_heads);
    params.qo_len = qo_len_p;
    params.kv_len = kv_len_p;
    params.q_stride_n = q_stride_n_p;
    params.q_stride_h = q_stride_h_p;
    params.k_stride_n = k_stride_n_p;
    params.k_stride_h = k_stride_h_p;
    params.v_stride_n = v_stride_n_p;
    params.v_stride_h = v_stride_h_p;

    params.window_left = window_left_p;
    params.partition_kv = false;

    params.maybe_custom_mask = maybe_custom_mask_p.has_value()
                                   ? static_cast<uint8_t*>(maybe_custom_mask_p.value().data_ptr())
                                   : nullptr;
    params.maybe_alibi_slopes = maybe_alibi_slopes_p.has_value()
                                    ? static_cast<float*>(maybe_alibi_slopes_p.value().data_ptr())
                                    : nullptr;
    params.logits_soft_cap = logits_soft_cap_p;
    params.sm_scale = sm_scale_p;
    params.rope_rcp_scale = rope_rcp_scale_p;
    params.rope_rcp_theta = rope_rcp_theta_p;
  }
  {
    DecodeParams& params = decode_params;
    params.q = static_cast<DTypeQ*>(q_d.data_ptr());
    paged_kv_t<DTypeKV, IdType> paged_kv(
        num_kv_heads, page_size_d, HEAD_DIM_VO, batch_size, kv_layout_d,
        static_cast<DTypeKV*>(paged_k_cache_d.data_ptr()),
        static_cast<DTypeKV*>(paged_v_cache_d.data_ptr()), k_strides_d, v_strides_d,
        static_cast<IdType*>(paged_kv_indices_d.data_ptr()),
        static_cast<IdType*>(paged_kv_indptr_d.data_ptr()),
        static_cast<IdType*>(paged_kv_last_page_len_d.data_ptr()));
    params.paged_kv = paged_kv;
    params.q_indptr = static_cast<IdType*>(qo_indptr_d.data_ptr());
    params.o = static_cast<DTypeO*>(o_d.data_ptr());

    params.lse =
        maybe_lse_d.has_value() ? static_cast<float*>(maybe_lse_d.value().data_ptr()) : nullptr;
    params.num_qo_heads = num_qo_heads;
    params.group_size = uint_fastdiv(num_qo_heads / paged_kv.num_heads);
    params.q_stride_n = q_stride_n_d;
    params.q_stride_h = q_stride_h_d;
    params.window_left = window_left_d;

    params.request_indices = nullptr;
    params.qo_tile_indices = nullptr;
    params.kv_tile_indices = nullptr;
    params.merge_indptr = nullptr;
    params.o_indptr = nullptr;
    params.kv_chunk_size_ptr = nullptr;
    params.block_valid_mask = nullptr;
    params.total_num_rows = nullptr;
    params.max_total_num_rows = 0;
    params.padded_batch_size = 0;
    params.partition_kv = false;

    params.maybe_mask_indptr = maybe_mask_indptr_d.has_value()
                                   ? static_cast<int32_t*>(maybe_mask_indptr_d.value().data_ptr())
                                   : nullptr;
    params.maybe_alibi_slopes = maybe_alibi_slopes_d.has_value()
                                    ? static_cast<float*>(maybe_alibi_slopes_d.value().data_ptr())
                                    : nullptr;
    params.logits_soft_cap = logits_soft_cap_d;
    params.sm_scale = sm_scale_d;
    params.rope_rcp_scale = rope_rcp_scale_d;
    params.rope_rcp_theta = rope_rcp_theta_d;

    params.request_indices =
        GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.request_indices_offset);
    params.qo_tile_indices =
        GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.qo_tile_indices_offset);
    params.kv_tile_indices =
        GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.kv_tile_indices_offset);
    params.o_indptr = GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.o_indptr_offset);
    params.kv_chunk_size_ptr =
        GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.kv_chunk_size_ptr_offset);
    if (plan_info.split_kv) {
      params.merge_indptr =
          GetPtrFromBaseOffset<IdType>(int_buffer_ptr, plan_info.merge_indptr_offset);
    }
    params.padded_batch_size = plan_info.padded_batch_size;
    params.max_total_num_rows = plan_info.total_num_rows;
    if (plan_info.enable_cuda_graph) {
      params.block_valid_mask =
          GetPtrFromBaseOffset<bool>(int_buffer_ptr, plan_info.block_valid_mask_offset);
      params.total_num_rows =
          GetPtrFromBaseOffset<uint32_t>(int_buffer_ptr, plan_info.total_num_rows_offset);
    }
  }
}

void pod_with_kv_cache_tensor(
    // Prefill params
    TensorView q_p, TensorView k_p, TensorView v_p, TensorView tmp_p, TensorView o_p,
    Optional<TensorView> maybe_lse_p, int64_t mask_mode_code_p, int64_t layout_p,
    int64_t window_left_p, Optional<TensorView> maybe_custom_mask_p,
    Optional<TensorView> maybe_alibi_slopes_p, double logits_soft_cap_p, double sm_scale_p,
    double rope_rcp_scale_p, double rope_rcp_theta_p,
    // Decode params
    TensorView float_workspace_buffer_d, TensorView int_workspace_buffer_d,
    Array<int64_t> plan_info_vec, TensorView q_d, TensorView paged_k_cache_d,
    TensorView paged_v_cache_d, TensorView qo_indptr_d, TensorView paged_kv_indptr_d,
    TensorView paged_kv_indices_d, TensorView paged_kv_last_page_len_d, TensorView o_d,
    Optional<TensorView> maybe_lse_d, int64_t mask_mode_code_d, int64_t layout_d,
    int64_t window_left_d, Optional<TensorView> maybe_custom_mask_d,
    Optional<TensorView> maybe_mask_indptr_d, Optional<TensorView> maybe_alibi_slopes_d,
    double logits_soft_cap_d, double sm_scale_d, double rope_rcp_scale_d, double rope_rcp_theta_d,
    bool enable_pdl) {
  // Prefill setup
  unsigned int head_dim_qk = q_p.size(2);
  unsigned int kv_len_p, qo_len_p, num_kv_heads, num_qo_heads;
  QKVLayout kv_layout_p = static_cast<QKVLayout>(layout_p);
  qo_len_p = q_p.size(0);
  num_qo_heads = q_p.size(1);
  uint32_t q_stride_n_p = q_p.stride(0), q_stride_h_p = q_p.stride(1), k_stride_n_p, k_stride_h_p,
           v_stride_n_p, v_stride_h_p;
  if (kv_layout_p == QKVLayout::kNHD) {
    kv_len_p = k_p.size(0);
    num_kv_heads = k_p.size(1);
    k_stride_n_p = k_p.stride(0);
    k_stride_h_p = k_p.stride(1);
    v_stride_n_p = v_p.stride(0);
    v_stride_h_p = v_p.stride(1);
  } else {
    kv_len_p = k_p.size(1);
    num_kv_heads = k_p.size(0);
    k_stride_h_p = k_p.stride(0);
    k_stride_n_p = k_p.stride(1);
    v_stride_h_p = v_p.stride(0);
    v_stride_n_p = v_p.stride(1);
  }
  if (maybe_lse_p.has_value()) {
    const auto& lse = maybe_lse_p.value();
    TVM_FFI_ICHECK_EQ(lse.size(0), qo_len_p);
    TVM_FFI_ICHECK_EQ(lse.size(1), num_qo_heads);
  }

  const MaskMode mask_mode_p = static_cast<MaskMode>(mask_mode_code_p);

  // Decode setup (TensorView decode = batched prefill)
  PrefillPlanInfo plan_info;
  plan_info.FromVector(std::vector<int64_t>(plan_info_vec.begin(), plan_info_vec.end()));
  QKVLayout kv_layout_d = static_cast<QKVLayout>(layout_d);
  int64_t batch_size = paged_kv_indptr_d.size(0) - 1;
  int64_t num_qo_heads_d = q_d.size(1);

  TVM_FFI_ICHECK_EQ(num_qo_heads, num_qo_heads_d)
      << "POD currently requires same # Query heads for prefill and decode";

  int64_t num_kv_heads_d, page_size_d;
  uint32_t head_dim_qk_d = q_d.size(2);
  if (kv_layout_d == QKVLayout::kHND) {
    num_kv_heads_d = paged_k_cache_d.size(1);
    page_size_d = paged_k_cache_d.size(2);
  } else {
    page_size_d = paged_k_cache_d.size(1);
    num_kv_heads_d = paged_k_cache_d.size(2);
  }
  TVM_FFI_ICHECK_EQ(num_kv_heads, num_kv_heads_d)
      << "POD currently requires same # KV heads for prefill and decode; Prefill: " << num_kv_heads
      << ", Decode: " << num_kv_heads_d;

  if (maybe_lse_d.has_value()) {
    const auto& lse = maybe_lse_d.value();
    TVM_FFI_ICHECK_EQ(lse.size(0), q_d.size(0));
    TVM_FFI_ICHECK_EQ(lse.size(1), q_d.size(1));
  }

  void* float_buffer_ptr = static_cast<void*>(float_workspace_buffer_d.data_ptr());
  void* int_buffer_ptr = static_cast<void*>(int_workspace_buffer_d.data_ptr());

  const MaskMode mask_mode_d = static_cast<MaskMode>(mask_mode_code_d);

  // get q_stride_n and q_stride_h
  const auto q_stride_n_d = q_d.stride(0);
  const auto q_stride_h_d = q_d.stride(1);

  // get independent K/V cache strides
  auto k_strides_d = paged_k_cache_d.strides();
  auto v_strides_d = paged_v_cache_d.strides();
  TVM_FFI_ICHECK_EQ(k_strides_d.size(), v_strides_d.size());

  ffi::CUDADeviceGuard device_guard(float_workspace_buffer_d.device().device_id);
  const cudaStream_t stream = get_stream(float_workspace_buffer_d.device());

  DISPATCH_context(
      MASK_MODE_P, MASK_MODE_D, DTypeQ, DTypeKV, HEAD_DIM_QK, USE_SLIDING_WINDOW_P,
      USE_SLIDING_WINDOW_D, USE_LOGITS_SOFT_CAP, [&] {
        PrefillParams prefill_params;
        DecodeParams decode_params;
        pod_with_kv_cache_tensor_impl_<MASK_MODE_P, MASK_MODE_D, DTypeQ, DTypeO, DTypeKV,
                                       HEAD_DIM_QK, USE_SLIDING_WINDOW_P, USE_SLIDING_WINDOW_D,
                                       USE_LOGITS_SOFT_CAP, HEAD_DIM_VO, POS_ENCODING_MODE,
                                       USE_FP16_QK_REDUCTION, PrefillParams, DecodeParams>(
            prefill_params, decode_params, k_strides_d.data(), v_strides_d.data(), q_p, k_p, v_p,
            o_p, maybe_lse_p, num_qo_heads, num_kv_heads, qo_len_p, kv_len_p, q_stride_n_p,
            q_stride_h_p, k_stride_n_p, k_stride_h_p, v_stride_n_p, v_stride_h_p, window_left_p,
            maybe_custom_mask_p, maybe_alibi_slopes_p, logits_soft_cap_p, sm_scale_p,
            rope_rcp_scale_p, rope_rcp_theta_p, q_d, page_size_d, batch_size, kv_layout_d,
            paged_k_cache_d, paged_v_cache_d, paged_kv_indices_d, paged_kv_indptr_d,
            paged_kv_last_page_len_d, qo_indptr_d, o_d, maybe_lse_d, window_left_d,
            maybe_mask_indptr_d, maybe_alibi_slopes_d, logits_soft_cap_d, sm_scale_d,
            rope_rcp_scale_d, rope_rcp_theta_d, int_buffer_ptr, plan_info);

        DTypeO* tmp_v = nullptr;
        float* tmp_s = nullptr;
        if (plan_info.split_kv) {
          tmp_v = GetPtrFromBaseOffset<DTypeO>(float_buffer_ptr, plan_info.v_offset);
          tmp_s = GetPtrFromBaseOffset<float>(float_buffer_ptr, plan_info.s_offset);
        }

        constexpr bool use_custom_mask_p = MASK_MODE_P == MaskMode::kCustom;
        using PrefillAttentionVariant =
            DefaultAttention</*use_custom_mask=*/use_custom_mask_p, USE_SLIDING_WINDOW_P,
                             USE_LOGITS_SOFT_CAP, /*use_alibi_bias=*/false>;
        constexpr bool use_custom_mask_d = MASK_MODE_D == MaskMode::kCustom;
        using DecodeAttentionVariant =
            DefaultAttention</*use_custom_mask=*/use_custom_mask_d, USE_SLIDING_WINDOW_D,
                             USE_LOGITS_SOFT_CAP, /*use_alibi_bias=*/false>;
        // DISPATCH_CTA_TILE_Q(plan_info.cta_tile_q, CTA_TILE_Q, {
        constexpr size_t CTA_TILE_Q = 16;
        cudaError_t status = flashinfer::PODWithKVCacheTensorDispatched<
            HEAD_DIM_QK, HEAD_DIM_VO, POS_ENCODING_MODE, USE_FP16_QK_REDUCTION, MASK_MODE_P,
            CTA_TILE_Q, MASK_MODE_D, PrefillAttentionVariant, DecodeAttentionVariant>(
            prefill_params, static_cast<DTypeO*>(tmp_p.data_ptr()), decode_params, tmp_v, tmp_s,
            enable_pdl, stream);
        TVM_FFI_ICHECK(status == cudaSuccess)
            << "PODWithKVCache kernel launch failed, error: " << cudaGetErrorString(status);
        //});
      });
}
