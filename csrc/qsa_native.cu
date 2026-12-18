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
#include <cmath>
#include <cstdint>
#include <flashinfer/attention/qsa_native.cuh>
#include <limits>
#include <numeric>
#include <utility>

#include "tvm_ffi_utils.h"

using namespace flashinfer;
using qsa_native::AttnParams;
using qsa_native::LogitsParams;
using qsa_native::MergeParams;
using qsa_native::PrefillLogitsParams;
using tvm::ffi::Optional;

namespace {

DLDataType format_dtype(int64_t format, const char* name) {
  static const DLDataType kFormats[] = {dl_float16, dl_float8_e4m3fn, dl_bfloat16};
  TVM_FFI_CHECK(format >= 0 && format <= 2, ValueError) << name << " must be 0, 1 or 2";
  return kFormats[format];
}

DLDataType out_format_dtype(int64_t format, const char* name) {
  static const DLDataType kFormats[] = {dl_float16, dl_bfloat16};
  TVM_FFI_CHECK(format >= 0 && format <= 1, ValueError) << name << " must be 0 or 1";
  return kFormats[format];
}

DLDataType indexer_kv_format_dtype(int64_t format, const char* name) {
  TVM_FFI_CHECK(format == 0 || format == 2, ValueError)
      << name << " must be 0 (float16) or 2 (bfloat16)";
  return format == 0 ? dl_float16 : dl_bfloat16;
}

int checked_int(int64_t value, const char* name) {
  TVM_FFI_CHECK(value >= 0 && value <= std::numeric_limits<int>::max(), ValueError)
      << name << " must be in [0, " << std::numeric_limits<int>::max() << "]";
  return static_cast<int>(value);
}

bool device_supports_bf16(int device_id) {
  ffi::CUDADeviceGuard guard(device_id);
  int major = 0;
  TVM_FFI_ICHECK_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_id),
                    cudaSuccess);
  return major >= 8;
}

void check_tensor(const TensorView& tensor, const char* name, DLDataType dtype, int ndim,
                  int device_id) {
  TVM_FFI_CHECK(tensor.device().device_type == kDLCUDA, ValueError)
      << name << " must be a CUDA tensor";
  TVM_FFI_CHECK(tensor.device().device_id == device_id, ValueError)
      << name << " must be on the same device as q";
  TVM_FFI_CHECK(encode_dlpack_dtype(tensor.dtype()) == encode_dlpack_dtype(dtype), ValueError)
      << name << " has an unexpected dtype for the requested format";
  TVM_FFI_CHECK(tensor.ndim() == ndim, ValueError) << name << " must be " << ndim << "D";
}

void check_dim_contiguous(const TensorView& tensor, int dim, const char* name,
                          const char* message) {
  TVM_FFI_CHECK(tensor.size(dim) <= 1 || tensor.strides()[dim] == 1, ValueError) << name << message;
}

void check_last_dim_contiguous(const TensorView& tensor, const char* name) {
  check_dim_contiguous(tensor, tensor.ndim() - 1, name, " must have a contiguous last dim");
}

void check_contiguous_1d(const TensorView& tensor, const char* name) {
  check_dim_contiguous(tensor, 0, name, " must be contiguous");
}

void check_no_aliased_rows(const TensorView& tensor, const char* name) {
  for (int i = 0; i < tensor.ndim(); ++i) {
    TVM_FFI_CHECK(tensor.size(i) <= 1 || tensor.strides()[i] != 0, ValueError)
        << name << " must not alias rows through a zero stride";
  }
  if (tensor.ndim() < 2) return;
  const int last = tensor.ndim() - 1;
  const int64_t width = tensor.size(last) > 1 ? tensor.size(last) : 1;
  int64_t sizes[2] = {0, 0};
  int64_t strides[2] = {0, 0};
  int active = 0;
  for (int i = 0; i < last; ++i) {
    if (tensor.size(i) <= 1) continue;
    int64_t stride = tensor.strides()[i];
    TVM_FFI_CHECK(stride != std::numeric_limits<int64_t>::min(), ValueError)
        << name << " stride overflows";
    if (stride < 0) stride = -stride;
    TVM_FFI_CHECK(active < 2, ValueError) << name << " has too many strided outer dimensions";
    sizes[active] = tensor.size(i);
    strides[active] = stride;
    ++active;
  }
  if (active == 0) return;
  auto reject = [name]() {
    TVM_FFI_CHECK(false, ValueError) << name << " must not have overlapping logical elements";
  };
  for (int i = 0; i < active; ++i) {
    if (strides[i] < width) reject();
  }
  if (active == 1) return;
  int64_t first_n = sizes[0], first_s = strides[0];
  int64_t second_n = sizes[1], second_s = strides[1];
  if (first_n > second_n) {
    std::swap(first_n, second_n);
    std::swap(first_s, second_s);
  }
  TVM_FFI_CHECK(first_s <= std::numeric_limits<int64_t>::max() / (first_n - 1), ValueError)
      << name << " strides overflow";
  TVM_FFI_CHECK(second_s <= std::numeric_limits<int64_t>::max() / (second_n - 1), ValueError)
      << name << " strides overflow";
  // Adjacent slots in the iterated dimension are at least width apart.
  // Check whether any slot of the other dimension lands closer than width.
  for (int64_t i = 1; i < first_n; ++i) {
    const int64_t target = i * first_s;
    int64_t quotient = target / second_s;
    const int64_t remainder = target % second_s;
    if (remainder >= second_s - remainder) ++quotient;
    int64_t other = quotient < 1 ? 1 : quotient;
    if (other > second_n - 1) other = second_n - 1;
    const int64_t diff = target - other * second_s;
    if (diff > -width && diff < width) reject();
  }
}

void check_alignment(const TensorView& tensor, const char* name, uint64_t num_bytes) {
  const int last = tensor.ndim() - 1;
  const int64_t last_size = tensor.size(last);
  const int64_t last_stride = tensor.strides()[last];
  int64_t outer_gcd = 0;
  for (int i = 0; i < last; ++i) {
    const int64_t size = tensor.size(i);
    const int64_t stride = tensor.strides()[i];
    if (size > 1 && stride != 0) {
      TVM_FFI_CHECK(stride != std::numeric_limits<int64_t>::min(), ValueError)
          << name << " stride overflows";
      outer_gcd = std::gcd(outer_gcd, stride);
    }
  }
  const uint64_t base = reinterpret_cast<uintptr_t>(tensor.data_ptr());
  const uint64_t elem = static_cast<uint64_t>(get_element_size(tensor));
  TVM_FFI_CHECK(static_cast<uint64_t>(outer_gcd) <= std::numeric_limits<uint64_t>::max() / elem,
                ValueError)
      << name << " strides overflow";
  const uint64_t outer_bytes = elem * static_cast<uint64_t>(outer_gcd);
  TVM_FFI_CHECK(
      (last_size <= 1 || last_stride == 1) && std::gcd(base, outer_bytes) % num_bytes == 0,
      ValueError)
      << name << " needs a contiguous last dim and " << num_bytes
      << "-byte aligned base and outer strides";
}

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

struct IndexerArgs {
  int device_id;
  int q_rows;
  int num_heads;
  int num_blocks;
  int page_size;
  int num_requests;
  int table_width;
  int columns;
};

void check_indexer_common(const TensorView& q, const TensorView& k_cache,
                          const TensorView& page_table, const TensorView* query_start_loc,
                          const TensorView& visible, const TensorView& logits, int64_t q_format,
                          int64_t kv_format, IndexerArgs* args) {
  const DLDataType q_dtype = format_dtype(q_format, "q_format");
  const DLDataType kv_dtype = indexer_kv_format_dtype(kv_format, "kv_format");
  const int q_fmt = static_cast<int>(q_format);
  const int kv_fmt = static_cast<int>(kv_format);
  TVM_FFI_CHECK(qsa_native::qsa_kv_formats_compatible(q_fmt, kv_fmt), ValueError)
      << "unsupported indexer q/kv format combination";
  TVM_FFI_CHECK(q.device().device_type == kDLCUDA, ValueError) << "q must be a CUDA tensor";
  const int device_id = q.device().device_id;
  TVM_FFI_CHECK(!(q_fmt == 2 || kv_fmt == 2) || device_supports_bf16(device_id), RuntimeError)
      << "QSA native bfloat16 indexer requires compute capability 8.0 or newer";
  check_tensor(q, "q", q_dtype, 3, device_id);
  check_tensor(k_cache, "k_cache", kv_dtype, 4, device_id);
  check_tensor(page_table, "page_table", dl_int32, 2, device_id);
  if (query_start_loc != nullptr) {
    check_tensor(*query_start_loc, "query_start_loc", dl_int32, 1, device_id);
  }
  check_tensor(visible, "visible_blocks", dl_int32, 1, device_id);
  check_tensor(logits, "logits", dl_float32, 2, device_id);

  args->device_id = device_id;
  args->q_rows = checked_int(q.size(0), "q.size(0)");
  args->num_heads = checked_int(q.size(1), "q.size(1)");
  TVM_FFI_CHECK(q.size(2) == qsa_native::kIndexerHeadDim, ValueError)
      << "q last dim must be " << qsa_native::kIndexerHeadDim;
  TVM_FFI_CHECK(args->num_heads >= 1 && args->num_heads <= 8, ValueError)
      << "indexer num_heads must be in [1, 8]";
  TVM_FFI_CHECK(k_cache.size(2) == 1 && k_cache.size(3) == qsa_native::kIndexerHeadDim, ValueError)
      << "k_cache must be [num_blocks, page_size, 1, " << qsa_native::kIndexerHeadDim << "]";
  args->num_blocks = checked_int(k_cache.size(0), "k_cache.size(0)");
  args->page_size = checked_int(k_cache.size(1), "k_cache.size(1)");
  TVM_FFI_CHECK(args->num_blocks > 0 && args->page_size > 0, ValueError)
      << "k_cache must be non-empty";
  TVM_FFI_CHECK(page_table.size(0) > 0 && page_table.size(1) > 0, ValueError)
      << "page_table must be non-empty";
  args->num_requests = checked_int(page_table.size(0), "page_table.size(0)");
  args->table_width = checked_int(page_table.size(1), "page_table.size(1)");
  const int64_t columns64 = static_cast<int64_t>(args->table_width) * args->page_size;
  TVM_FFI_CHECK(columns64 <= std::numeric_limits<int>::max(), ValueError)
      << "page_table columns exceed int32";
  args->columns = static_cast<int>(columns64);
  if (query_start_loc != nullptr) {
    TVM_FFI_CHECK(query_start_loc->size(0) == static_cast<int64_t>(args->num_requests) + 1,
                  ValueError)
        << "query_start_loc must have shape [num_requests + 1]";
  }
  TVM_FFI_CHECK(visible.size(0) == q.size(0), ValueError)
      << "visible_blocks must have shape [rows]";
}

void check_indexer_layouts(const TensorView& q, const TensorView& k_cache,
                           const TensorView& page_table, const TensorView* query_start_loc,
                           const TensorView& visible, const TensorView& logits) {
  check_last_dim_contiguous(q, "q");
  check_last_dim_contiguous(k_cache, "k_cache");
  check_last_dim_contiguous(page_table, "page_table");
  check_last_dim_contiguous(logits, "logits");
  if (query_start_loc != nullptr) check_contiguous_1d(*query_start_loc, "query_start_loc");
  check_contiguous_1d(visible, "visible_blocks");
  check_alignment(q, "q", 4);
  check_alignment(k_cache, "k_cache", 16);
  check_alignment(page_table, "page_table", 4);
  if (query_start_loc != nullptr) check_alignment(*query_start_loc, "query_start_loc", 4);
  check_alignment(visible, "visible_blocks", 4);
  check_alignment(logits, "logits", 4);
  check_no_aliased_rows(logits, "logits");
}

template <typename Params>
void fill_indexer_params(Params& p, const TensorView& q, const TensorView& k_cache,
                         const TensorView& page_table, const TensorView& visible,
                         const TensorView& logits, const IndexerArgs& args) {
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
  p.num_requests = args.num_requests;
  p.num_heads = args.num_heads;
  p.page_size = args.page_size;
  p.table_width = args.table_width;
  p.columns = args.columns;
  p.num_blocks = args.num_blocks;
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
                                      int64_t kv_format, int64_t out_format, int64_t num_splits) {
  const DLDataType q_dtype = format_dtype(q_format, "q_format");
  const DLDataType kv_dtype = format_dtype(kv_format, "kv_format");
  const DLDataType out_dtype = out_format_dtype(out_format, "out_format");
  const int q_fmt = static_cast<int>(q_format);
  const int kv_fmt = static_cast<int>(kv_format);
  const int out_fmt = static_cast<int>(out_format);
  TVM_FFI_CHECK(num_splits >= 1 && num_splits <= qsa_native::kMaxSplits, ValueError)
      << "num_splits must be in [1, " << qsa_native::kMaxSplits << "]";
  TVM_FFI_CHECK(qsa_native::qsa_attn_formats_compatible(q_fmt, kv_fmt, out_fmt), ValueError)
      << "unsupported attention q/kv/out format combination";
  const float score_scale_f = static_cast<float>(score_scale);
  const float output_scale_f = static_cast<float>(output_scale);
  TVM_FFI_CHECK(std::isfinite(score_scale_f) && score_scale_f > 0, ValueError)
      << "score_scale must be positive finite";
  TVM_FFI_CHECK(std::isfinite(output_scale_f) && output_scale_f > 0, ValueError)
      << "output_scale must be positive finite";

  TVM_FFI_CHECK(q.device().device_type == kDLCUDA, ValueError) << "q must be a CUDA tensor";
  const int device_id = q.device().device_id;
  TVM_FFI_CHECK(!(q_fmt == 2 || kv_fmt == 2 || out_fmt == 1) || device_supports_bf16(device_id),
                RuntimeError)
      << "QSA native bfloat16 attention requires compute capability 8.0 or newer";
  check_tensor(q, "q", q_dtype, 3, device_id);
  check_tensor(k_data, "k_data", kv_dtype, 4, device_id);
  check_tensor(v_data, "v_data", kv_dtype, 4, device_id);
  check_tensor(indices, "indices", dl_int32, 2, device_id);
  check_tensor(block_table, "block_table", dl_int32, 2, device_id);
  check_tensor(token_to_req, "token_to_req", dl_int32, 1, device_id);
  check_tensor(gate, "gate", out_dtype, 3, device_id);
  check_tensor(out, "out", out_dtype, 3, device_id);

  const int64_t num_rows64 = q.size(0);
  const int num_rows = checked_int(num_rows64, "q.size(0)");
  const int num_qo_heads = checked_int(q.size(1), "q.size(1)");
  TVM_FFI_CHECK(q.size(2) == qsa_native::kHeadDim, ValueError)
      << "q last dim must be " << qsa_native::kHeadDim;
  TVM_FFI_CHECK(k_data.size(0) == v_data.size(0) && k_data.size(1) == v_data.size(1) &&
                    k_data.size(2) == v_data.size(2) && k_data.size(3) == v_data.size(3),
                ValueError)
      << "k_data and v_data must have the same shape";
  TVM_FFI_CHECK(k_data.size(3) == qsa_native::kHeadDim, ValueError)
      << "k_data last dim must be " << qsa_native::kHeadDim;
  const int num_blocks = checked_int(k_data.size(0), "k_data.size(0)");
  const int page_size = checked_int(k_data.size(1), "k_data.size(1)");
  const int num_kv_heads = checked_int(k_data.size(2), "k_data.size(2)");
  TVM_FFI_CHECK(num_blocks > 0 && page_size > 0 && num_kv_heads > 0, ValueError)
      << "k_data must be non-empty";
  TVM_FFI_CHECK(num_qo_heads > 0 && num_qo_heads % num_kv_heads == 0, ValueError)
      << "num_qo_heads must be a positive multiple of num_kv_heads";
  const int group_size = num_qo_heads / num_kv_heads;
  TVM_FFI_CHECK(group_size <= 16, ValueError) << "QSA group size must be at most 16";

  TVM_FFI_CHECK(indices.size(0) == num_rows64 && indices.size(1) >= 2, ValueError)
      << "indices must be int32 [rows, selection_width + 1]";
  const int topk = checked_int(indices.size(1) - 1, "indices.size(1) - 1");
  const int64_t num_tiles64 =
      (static_cast<int64_t>(topk) + qsa_native::kTileTokens - 1) / qsa_native::kTileTokens;
  TVM_FFI_CHECK(num_tiles64 <= std::numeric_limits<int>::max(), ValueError)
      << "selection tile count exceeds int32";
  const int num_tiles = static_cast<int>(num_tiles64);
  TVM_FFI_CHECK(block_table.size(0) > 0 && block_table.size(1) > 0, ValueError)
      << "block_table must be non-empty";
  const int num_requests = checked_int(block_table.size(0), "block_table.size(0)");
  const int table_width = checked_int(block_table.size(1), "block_table.size(1)");
  TVM_FFI_CHECK(token_to_req.size(0) == num_rows64, ValueError)
      << "token_to_req must have shape [rows]";
  TVM_FFI_CHECK(
      gate.size(0) == num_rows64 && gate.size(1) == q.size(1) && gate.size(2) == q.size(2),
      ValueError)
      << "gate must have the shape of q";
  TVM_FFI_CHECK(out.size(0) == num_rows64 && out.size(1) == q.size(1) && out.size(2) == q.size(2),
                ValueError)
      << "out must have the shape of q";
  check_last_dim_contiguous(q, "q");
  check_last_dim_contiguous(k_data, "k_data");
  check_last_dim_contiguous(v_data, "v_data");
  check_last_dim_contiguous(indices, "indices");
  check_last_dim_contiguous(block_table, "block_table");
  check_last_dim_contiguous(gate, "gate");
  check_last_dim_contiguous(out, "out");
  check_contiguous_1d(token_to_req, "token_to_req");
  check_alignment(q, "q", 4);
  check_alignment(k_data, "k_data", 16);
  check_alignment(v_data, "v_data", 16);
  check_alignment(indices, "indices", 4);
  check_alignment(block_table, "block_table", 4);
  check_alignment(token_to_req, "token_to_req", 4);
  check_alignment(gate, "gate", 4);
  check_alignment(out, "out", 4);
  check_no_aliased_rows(out, "out");
  if (num_rows64 == 0) return;

  AttnParams p{};
  const int64_t q_elem = get_element_size(q);
  const int64_t kv_elem = get_element_size(k_data);
  p.q = static_cast<const uint8_t*>(q.data_ptr());
  p.k_data = static_cast<const uint8_t*>(k_data.data_ptr());
  p.v_data = static_cast<const uint8_t*>(v_data.data_ptr());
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
  p.score_scale = score_scale_f;
  p.output_scale = output_scale_f;
  p.num_rows = num_rows;
  p.num_qo_heads = num_qo_heads;
  p.num_kv_heads = num_kv_heads;
  p.group_size = group_size;
  p.num_blocks = num_blocks;
  p.page_size = page_size;
  p.num_requests = num_requests;
  p.table_width = table_width;
  p.topk = topk;
  p.num_tiles = num_tiles;
  // Split-K scratch uses the environment tensor allocator supplied by the
  // Python FFI call manager. Without it, fall back to a single split so the
  // kernel never depends on the optional allocator registration.
  int effective_splits = static_cast<int>(num_splits);
  if (effective_splits > 1 && TVMFFIEnvGetDLPackManagedTensorAllocator() == nullptr) {
    effective_splits = 1;
  }
  p.num_splits = effective_splits;

  ffi::CUDADeviceGuard device_guard(q.device().device_id);
  Optional<ffi::Tensor> partial_out, partial_stats;
  p.partial_out = p.partial_max = p.partial_sum = nullptr;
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
  IndexerArgs args{};
  check_indexer_common(q, k_cache, page_table, nullptr, visible, logits, q_format, kv_format,
                       &args);
  const int decode_qlen = checked_int(decode_query_len, "decode_query_len");
  TVM_FFI_CHECK(decode_qlen >= 1, ValueError) << "decode_query_len must be at least 1";
  const int64_t columns64 = static_cast<int64_t>(args.table_width) * args.page_size;
  const int64_t expected_rows = static_cast<int64_t>(args.num_requests) * decode_qlen;
  TVM_FFI_CHECK(expected_rows == q.size(0), ValueError)
      << "q rows must equal num_requests * decode_query_len";
  TVM_FFI_CHECK(logits.size(0) == q.size(0) && logits.size(1) >= columns64, ValueError)
      << "logits must be float32 [rows, columns] with at least table_width * page_size "
         "columns";
  check_indexer_layouts(q, k_cache, page_table, nullptr, visible, logits);

  LogitsParams p{};
  fill_indexer_params(p, q, k_cache, page_table, visible, logits, args);
  p.decode_query_len = decode_qlen;
  p.num_tiles = static_cast<int>((columns64 + qsa_native::kIndexerTileCols - 1) /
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
  IndexerArgs args{};
  check_indexer_common(q, k_cache, page_table, &query_start_loc, visible, logits, q_format,
                       kv_format, &args);
  const int mql = checked_int(max_query_len, "max_query_len");
  TVM_FFI_CHECK(mql >= 1, ValueError) << "max_query_len must be at least 1";
  const int qoff = checked_int(query_offset, "query_offset");
  const int nq = checked_int(num_queries, "num_queries");
  TVM_FFI_CHECK(static_cast<int64_t>(qoff) + nq <= args.q_rows, ValueError)
      << "query_offset + num_queries must not exceed q rows";
  TVM_FFI_CHECK(logits.size(0) == nq && logits.size(1) > 0, ValueError)
      << "logits must be float32 [num_queries, logits_width]";
  const int logits_width = checked_int(logits.size(1), "logits.size(1)");
  check_indexer_layouts(q, k_cache, page_table, &query_start_loc, visible, logits);
  if (nq == 0) return;

  PrefillLogitsParams p{};
  fill_indexer_params(p, q, k_cache, page_table, visible, logits, args);
  p.query_start_loc = static_cast<const int32_t*>(query_start_loc.data_ptr());
  p.logits_width = logits_width;
  p.max_query_len = mql;
  p.query_offset = qoff;
  p.num_queries = nq;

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
