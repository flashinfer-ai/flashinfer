/*
 * Copyright (c) 2026 by FlashInfer team.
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
// QSA native sparse-attention kernel (K/V tile buffer shared; see qsa_native.cuh).
#include <cstdint>
#include <flashinfer/attention/qsa_native.cuh>

#include "tvm_ffi_utils.h"

using namespace flashinfer;
using qsa_native::AttnParams;
using qsa_native::LogitsParams;
using qsa_native::MergeParams;
using qsa_native::PrefillLogitsParams;
using tvm::ffi::Optional;

namespace {

constexpr int kMaxGridDimYZ = 65535;

inline int clamp_grid_dim(int value) { return value < kMaxGridDimYZ ? value : kMaxGridDimYZ; }

template <int QFmt, int KVFmt, int OutFmt>
cudaError_t launch_attn_one(const AttnParams& p, cudaStream_t stream) {
  constexpr size_t kSmem = qsa_native::AttnSmemLayout<KVFmt>::kTotalBytes;
  const int grid_y = clamp_grid_dim(p.num_kv_heads);
  qsa_native::attn_splitk_kernel<QFmt, KVFmt, OutFmt>
      <<<dim3(p.num_rows, grid_y, p.num_splits), qsa_native::kThreads, kSmem, stream>>>(p);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  if (p.num_splits > 1) {
    const MergeParams mp{
        p.partial_out,
        p.partial_max,
        p.partial_sum,
        p.gate,
        p.out,
        p.gate_stride_row,
        p.gate_stride_head,
        p.out_stride_row,
        p.out_stride_head,
        static_cast<int64_t>(p.num_rows) * p.num_qo_heads * qsa_native::kHeadDim,
        p.num_rows,
        p.num_qo_heads,
        p.num_splits,
        p.output_scale,
    };
    const int merge_y = clamp_grid_dim(p.num_qo_heads);
    qsa_native::merge_splitk_kernel<OutFmt>
        <<<dim3(p.num_rows, merge_y), qsa_native::kHeadDim, 0, stream>>>(mp);
    err = cudaGetLastError();
  }
  return err;
}

template <int QFmt, int KVFmt>
cudaError_t launch_logits_one(const LogitsParams& p, cudaStream_t stream) {
  const int grid_y = clamp_grid_dim(p.num_tiles);
  qsa_native::paged_mqa_logits_kernel<QFmt, KVFmt>
      <<<dim3(p.num_requests, grid_y), qsa_native::kThreads, qsa_native::kIndexerSmemBytes,
         stream>>>(p);
  return cudaGetLastError();
}

template <int QFmt, int KVFmt>
cudaError_t launch_prefill_logits_one(const PrefillLogitsParams& p, cudaStream_t stream) {
  const int tile_rows = p.num_queries < p.max_query_len ? p.num_queries : p.max_query_len;
  const int row_tiles =
      static_cast<int>((static_cast<int64_t>(tile_rows) + qsa_native::kIndexerPrefillTileRows - 1) /
                       qsa_native::kIndexerPrefillTileRows);
  const int col_tiles = static_cast<int>(
      (static_cast<int64_t>(p.logits_width) + qsa_native::kIndexerPrefillTileCols - 1) /
      qsa_native::kIndexerPrefillTileCols);
  const int grid_y = clamp_grid_dim(row_tiles);
  const int grid_z = clamp_grid_dim(col_tiles);
  qsa_native::paged_mqa_prefill_logits_kernel<QFmt, KVFmt>
      <<<dim3(p.num_requests, grid_y, grid_z), qsa_native::kIndexerPrefillThreads,
         qsa_native::kIndexerPrefillSmemBytes, stream>>>(p);
  return cudaGetLastError();
}

using AttnLauncher = cudaError_t (*)(const AttnParams&, cudaStream_t);

struct AttnFormatEntry {
  int q_format;
  int kv_format;
  int out_format;
  AttnLauncher launch;
};

cudaError_t launch_attn_formats(const AttnParams& p, int q_format, int kv_format, int out_format,
                                cudaStream_t stream) {
  static constexpr AttnFormatEntry kEntries[] = {
      {0, 0, 0, &launch_attn_one<0, 0, 0>}, {0, 1, 0, &launch_attn_one<0, 1, 0>},
      {1, 0, 0, &launch_attn_one<1, 0, 0>}, {1, 1, 0, &launch_attn_one<1, 1, 0>},
      {1, 1, 1, &launch_attn_one<1, 1, 1>}, {1, 2, 1, &launch_attn_one<1, 2, 1>},
      {2, 1, 1, &launch_attn_one<2, 1, 1>}, {2, 2, 1, &launch_attn_one<2, 2, 1>},
  };
  for (const AttnFormatEntry& e : kEntries) {
    if (e.q_format == q_format && e.kv_format == kv_format && e.out_format == out_format) {
      return e.launch(p, stream);
    }
  }
  return cudaErrorInvalidValue;
}

template <typename Params>
struct IndexerFormatEntry {
  int q_format;
  int kv_format;
  cudaError_t (*launch)(const Params&, cudaStream_t);
};

template <typename Params, size_t N>
cudaError_t launch_indexer_formats(const Params& p, int q_format, int kv_format,
                                   cudaStream_t stream,
                                   const IndexerFormatEntry<Params> (&entries)[N]) {
  for (const auto& e : entries) {
    if (e.q_format == q_format && e.kv_format == kv_format) return e.launch(p, stream);
  }
  return cudaErrorInvalidValue;
}

cudaError_t launch_logits_formats(const LogitsParams& p, int q_format, int kv_format,
                                  cudaStream_t stream) {
  static constexpr IndexerFormatEntry<LogitsParams> kEntries[] = {
      {0, 0, &launch_logits_one<0, 0>},
      {1, 0, &launch_logits_one<1, 0>},
      {1, 2, &launch_logits_one<1, 2>},
      {2, 2, &launch_logits_one<2, 2>},
  };
  return launch_indexer_formats(p, q_format, kv_format, stream, kEntries);
}

cudaError_t launch_prefill_logits_formats(const PrefillLogitsParams& p, int q_format, int kv_format,
                                          cudaStream_t stream) {
  static constexpr IndexerFormatEntry<PrefillLogitsParams> kEntries[] = {
      {0, 0, &launch_prefill_logits_one<0, 0>},
      {1, 0, &launch_prefill_logits_one<1, 0>},
      {1, 2, &launch_prefill_logits_one<1, 2>},
      {2, 2, &launch_prefill_logits_one<2, 2>},
  };
  return launch_indexer_formats(p, q_format, kv_format, stream, kEntries);
}

template <typename Params>
void fill_indexer_params(Params& p, const TensorView& q, const TensorView& k_cache,
                         const TensorView& page_table, const TensorView& visible,
                         const TensorView& logits) {
  const int64_t q_elem = get_element_size(q);
  const int64_t k_elem = get_element_size(k_cache);
  p.q = static_cast<const uint8_t*>(q.data_ptr());
  p.k_cache = static_cast<const uint8_t*>(k_cache.data_ptr());
  p.page_table = static_cast<const int32_t*>(page_table.data_ptr());
  p.visible = static_cast<const int32_t*>(visible.data_ptr());
  p.logits = static_cast<float*>(logits.data_ptr());
  p.q_stride_row = q.strides()[0] * q_elem;
  p.q_stride_head = q.strides()[1] * q_elem;
  p.k_stride_block = k_cache.strides()[0] * k_elem;
  p.k_stride_token = k_cache.strides()[1] * k_elem;
  p.table_stride_req = page_table.strides()[0];
  p.logits_stride_row = logits.strides()[0];
  p.num_requests = static_cast<int>(page_table.size(0));
  p.num_heads = static_cast<int>(q.size(1));
  p.page_size = static_cast<int>(k_cache.size(1));
  p.table_width = static_cast<int>(page_table.size(1));
  p.columns = static_cast<int>(page_table.size(1) * k_cache.size(1));
  p.num_blocks = static_cast<int>(k_cache.size(0));
}

}  // namespace

namespace flashinfer {
namespace qsa_native {

cudaError_t LaunchSparsePagedAttention(const AttnParams& p, int q_format, int kv_format,
                                       int out_format, cudaStream_t stream) {
  return launch_attn_formats(p, q_format, kv_format, out_format, stream);
}

cudaError_t LaunchPagedMqaLogits(const LogitsParams& p, int q_format, int kv_format,
                                 cudaStream_t stream) {
  return launch_logits_formats(p, q_format, kv_format, stream);
}

cudaError_t LaunchPagedMqaPrefillLogits(const PrefillLogitsParams& p, int q_format, int kv_format,
                                        cudaStream_t stream) {
  return launch_prefill_logits_formats(p, q_format, kv_format, stream);
}

}  // namespace qsa_native
}  // namespace flashinfer

void QsaNativeSparsePagedAttentionRun(TensorView q, TensorView k_data, TensorView v_data,
                                      TensorView indices, TensorView block_table,
                                      TensorView token_to_req, TensorView gate, TensorView out,
                                      double score_scale, double output_scale, int64_t q_format,
                                      int64_t kv_format, int64_t out_format, int64_t num_splits,
                                      Optional<TensorView> k_sf, Optional<TensorView> v_sf) {
  AttnParams p{};
  const int64_t q_elem = get_element_size(q);
  const int64_t kv_elem = get_element_size(k_data);
  p.q = static_cast<const uint8_t*>(q.data_ptr());
  p.k_data = static_cast<const uint8_t*>(k_data.data_ptr());
  p.v_data = static_cast<const uint8_t*>(v_data.data_ptr());
  p.k_scale = nullptr;
  p.v_scale = nullptr;
  TVM_FFI_ICHECK_EQ(k_sf.has_value(), v_sf.has_value())
      << "k_sf and v_sf must be provided together";
  if (k_sf.has_value()) {
    const TensorView& ks = k_sf.value();
    const TensorView& vs = v_sf.value();
    CHECK_CUDA(ks);
    CHECK_CUDA(vs);
    CHECK_DEVICE(ks, q);
    CHECK_DEVICE(vs, q);
    CHECK_DIM(3, ks);
    CHECK_DIM(3, vs);
    CHECK_INPUT_TYPE(ks, dl_float32);
    CHECK_INPUT_TYPE(vs, dl_float32);
    TVM_FFI_ICHECK_EQ(ks.size(0), k_data.size(0)) << "k_sf block dim must match k_data";
    TVM_FFI_ICHECK_EQ(ks.size(1), k_data.size(1)) << "k_sf page dim must match k_data";
    TVM_FFI_ICHECK_EQ(ks.size(2), k_data.size(2)) << "k_sf head dim must match k_data";
    TVM_FFI_ICHECK_EQ(vs.size(0), v_data.size(0)) << "v_sf block dim must match v_data";
    TVM_FFI_ICHECK_EQ(vs.size(1), v_data.size(1)) << "v_sf page dim must match v_data";
    TVM_FFI_ICHECK_EQ(vs.size(2), v_data.size(2)) << "v_sf head dim must match v_data";
    p.k_scale = static_cast<const float*>(ks.data_ptr());
    p.v_scale = static_cast<const float*>(vs.data_ptr());
    p.k_scale_stride_block = ks.stride(0);
    p.k_scale_stride_token = ks.stride(1);
    p.k_scale_stride_head = ks.stride(2);
    p.v_scale_stride_block = vs.stride(0);
    p.v_scale_stride_token = vs.stride(1);
    p.v_scale_stride_head = vs.stride(2);
  }
  p.indices = static_cast<const int32_t*>(indices.data_ptr());
  p.block_table = static_cast<const int32_t*>(block_table.data_ptr());
  p.token_to_req = static_cast<const int32_t*>(token_to_req.data_ptr());
  p.gate = static_cast<const uint8_t*>(gate.data_ptr());
  p.out = static_cast<uint8_t*>(out.data_ptr());

  p.q_stride_row = q.strides()[0] * q_elem;
  p.q_stride_head = q.strides()[1] * q_elem;
  p.k_stride_block = k_data.strides()[0] * kv_elem;
  p.k_stride_token = k_data.strides()[1] * kv_elem;
  p.k_stride_head = k_data.strides()[2] * kv_elem;
  p.v_stride_block = v_data.strides()[0] * kv_elem;
  p.v_stride_token = v_data.strides()[1] * kv_elem;
  p.v_stride_head = v_data.strides()[2] * kv_elem;
  p.indices_stride_row = indices.strides()[0];
  p.table_stride_req = block_table.strides()[0];
  p.gate_stride_row = gate.strides()[0] * 2;
  p.gate_stride_head = gate.strides()[1] * 2;
  p.out_stride_row = out.strides()[0] * 2;
  p.out_stride_head = out.strides()[1] * 2;
  p.score_scale = static_cast<float>(score_scale);
  p.output_scale = static_cast<float>(output_scale);
  p.num_rows = static_cast<int>(q.size(0));
  p.num_qo_heads = static_cast<int>(q.size(1));
  p.num_kv_heads = static_cast<int>(k_data.size(2));
  p.group_size = p.num_qo_heads / p.num_kv_heads;
  p.num_blocks = static_cast<int>(k_data.size(0));
  p.page_size = static_cast<int>(k_data.size(1));
  p.num_requests = static_cast<int>(block_table.size(0));
  p.table_width = static_cast<int>(block_table.size(1));
  const int64_t topk = indices.size(1) - 1;
  p.topk = static_cast<int>(topk);
  p.num_tiles = static_cast<int>((topk + qsa_native::kTileTokens - 1) / qsa_native::kTileTokens);
  // Split-K scratch uses the environment tensor allocator supplied by the
  // Python FFI call manager. Without it, fall back to a single split so the
  // kernel never depends on the optional allocator registration.
  int effective_splits = static_cast<int>(num_splits);
  if (effective_splits < 1) effective_splits = 1;
  if (effective_splits > qsa_native::kMaxSplits) {
    effective_splits = qsa_native::kMaxSplits;
  }
  if (effective_splits > 1 && TVMFFIEnvGetDLPackManagedTensorAllocator() == nullptr) {
    effective_splits = 1;
  }
  p.num_splits = effective_splits;
  p.partial_out = p.partial_max = p.partial_sum = nullptr;

  ffi::CUDADeviceGuard device_guard(q.device().device_id);
  Optional<ffi::Tensor> partial_out, partial_stats;
  if (effective_splits > 1) {
    partial_out =
        alloc_tensor({effective_splits, q.size(0), q.size(1), q.size(2)}, dl_float32, q.device());
    partial_stats =
        alloc_tensor({2, effective_splits, q.size(0), q.size(1)}, dl_float32, q.device());
    float* stats = static_cast<float*>(partial_stats.value().data_ptr());
    const int64_t stats_count = static_cast<int64_t>(effective_splits) * q.size(0) * q.size(1);
    p.partial_out = static_cast<float*>(partial_out.value().data_ptr());
    p.partial_max = stats;
    p.partial_sum = stats + stats_count;
  }
  const cudaError_t status = qsa_native::LaunchSparsePagedAttention(
      p, static_cast<int>(q_format), static_cast<int>(kv_format), static_cast<int>(out_format),
      get_stream(q.device()));
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "QSA native sparse paged attention failed: " << cudaGetErrorString(status);
}

void QsaNativePagedMqaLogitsRun(TensorView q, TensorView k_cache, TensorView page_table,
                                TensorView visible, TensorView logits, int64_t decode_query_len,
                                int64_t q_format, int64_t kv_format) {
  LogitsParams p{};
  fill_indexer_params(p, q, k_cache, page_table, visible, logits);
  p.decode_query_len = static_cast<int>(decode_query_len);
  p.num_tiles =
      static_cast<int>((static_cast<int64_t>(p.columns) + qsa_native::kIndexerTileCols - 1) /
                       qsa_native::kIndexerTileCols);

  ffi::CUDADeviceGuard device_guard(q.device().device_id);
  const cudaError_t status = qsa_native::LaunchPagedMqaLogits(
      p, static_cast<int>(q_format), static_cast<int>(kv_format), get_stream(q.device()));
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "QSA native paged MQA logits failed: " << cudaGetErrorString(status);
}

void QsaNativePagedMqaPrefillLogitsRun(TensorView q, TensorView k_cache, TensorView page_table,
                                       TensorView query_start_loc, TensorView visible,
                                       TensorView logits, int64_t max_query_len,
                                       int64_t query_offset, int64_t num_queries, int64_t q_format,
                                       int64_t kv_format) {
  PrefillLogitsParams p{};
  fill_indexer_params(p, q, k_cache, page_table, visible, logits);
  p.query_start_loc = static_cast<const int32_t*>(query_start_loc.data_ptr());
  p.logits_width = static_cast<int>(logits.size(1));
  p.max_query_len = static_cast<int>(max_query_len);
  p.query_offset = static_cast<int>(query_offset);
  p.num_queries = static_cast<int>(num_queries);

  ffi::CUDADeviceGuard device_guard(q.device().device_id);
  const cudaError_t status = qsa_native::LaunchPagedMqaPrefillLogits(
      p, static_cast<int>(q_format), static_cast<int>(kv_format), get_stream(q.device()));
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "QSA native paged MQA prefill logits failed: " << cudaGetErrorString(status);
}

int64_t QsaNativeAttnSmemBytes(int64_t kv_format) {
  if (kv_format < 0 || kv_format > 2) return 0;
  constexpr int64_t kBytes[] = {qsa_native::AttnSmemLayout<0>::kTotalBytes,
                                qsa_native::AttnSmemLayout<1>::kTotalBytes,
                                qsa_native::AttnSmemLayout<2>::kTotalBytes};
  return kBytes[kv_format];
}

int64_t QsaNativeAttnTileTokens() { return qsa_native::kTileTokens; }
