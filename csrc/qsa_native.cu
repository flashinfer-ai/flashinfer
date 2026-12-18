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
  if (format == 0) return dl_float16;
  if (format == 1) return dl_float8_e4m3fn;
  if (format == 2) return dl_bfloat16;
  TVM_FFI_CHECK(false, ValueError) << name << " must be 0, 1 or 2";
  return dl_float16;
}

DLDataType out_format_dtype(int64_t format, const char* name) {
  if (format == 0) return dl_float16;
  if (format == 1) return dl_bfloat16;
  TVM_FFI_CHECK(false, ValueError) << name << " must be 0 or 1";
  return dl_float16;
}

DLDataType indexer_kv_format_dtype(int64_t format, const char* name) {
  if (format == 0) return dl_float16;
  if (format == 2) return dl_bfloat16;
  TVM_FFI_CHECK(false, ValueError) << name << " must be 0 (float16) or 2 (bfloat16)";
  return dl_float16;
}

int checked_int(int64_t value, const char* name) {
  TVM_FFI_CHECK(value >= 0 && value <= std::numeric_limits<int>::max(), ValueError)
      << name << " must be in [0, " << std::numeric_limits<int>::max() << "]";
  return static_cast<int>(value);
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

void check_last_dim_contiguous(const TensorView& tensor, const char* name) {
  const int last = tensor.ndim() - 1;
  TVM_FFI_CHECK(tensor.size(last) <= 1 || tensor.strides()[last] == 1, ValueError)
      << name << " must have a contiguous last dim";
}

void check_contiguous_1d(const TensorView& tensor, const char* name) {
  TVM_FFI_CHECK(tensor.size(0) <= 1 || tensor.strides()[0] == 1, ValueError)
      << name << " must be contiguous";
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
  // Adjacent slots in the iterated dimension are at least width apart.
  // Check whether any slot of the other dimension lands closer than width.
  for (int64_t i = 1; i < first_n; ++i) {
    const int64_t target = i * first_s;
    int64_t quotient = target / second_s;
    if (2 * (target % second_s) >= second_s) ++quotient;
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
      outer_gcd = std::gcd(outer_gcd, stride);
    }
  }
  const uint64_t base = reinterpret_cast<uintptr_t>(tensor.data_ptr());
  const uint64_t outer_bytes =
      static_cast<uint64_t>(get_element_size(tensor)) * static_cast<uint64_t>(outer_gcd);
  TVM_FFI_CHECK(
      (last_size <= 1 || last_stride == 1) && std::gcd(base, outer_bytes) % num_bytes == 0,
      ValueError)
      << name << " needs a contiguous last dim and " << num_bytes
      << "-byte aligned base and outer strides";
}

constexpr int kMaxGridDimYZ = 65535;

inline int clamp_grid_dim(int value) { return value < kMaxGridDimYZ ? value : kMaxGridDimYZ; }

template <int QFmt, int KVFmt, int OutFmt, bool kForceScalar>
cudaError_t launch_attn_one(const AttnParams& p, cudaStream_t stream) {
  constexpr size_t kSmem = qsa_native::AttnSmemLayout<KVFmt>::kTotalBytes;
  const int grid_y = clamp_grid_dim(p.num_kv_heads);
  qsa_native::attn_splitk_kernel<QFmt, KVFmt, OutFmt, kForceScalar>
      <<<dim3(p.num_rows, grid_y, p.num_splits), qsa_native::kThreads, kSmem, stream>>>(p);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  if (p.num_splits > 1) {
    MergeParams mp;
    mp.partial_out = p.partial_out;
    mp.partial_max = p.partial_max;
    mp.partial_sum = p.partial_sum;
    mp.gate = p.gate;
    mp.out = p.out;
    mp.gate_stride_row = p.gate_stride_row;
    mp.gate_stride_head = p.gate_stride_head;
    mp.out_stride_row = p.out_stride_row;
    mp.out_stride_head = p.out_stride_head;
    mp.split_stride = static_cast<int64_t>(p.num_rows) * p.num_qo_heads * qsa_native::kHeadDim;
    mp.num_rows = p.num_rows;
    mp.num_qo_heads = p.num_qo_heads;
    mp.num_splits = p.num_splits;
    mp.output_scale = p.output_scale;
    const int merge_y = clamp_grid_dim(p.num_qo_heads);
    qsa_native::merge_splitk_kernel<OutFmt>
        <<<dim3(p.num_rows, merge_y), qsa_native::kHeadDim, 0, stream>>>(mp);
    err = cudaGetLastError();
  }
  return err;
}

template <int QFmt, int KVFmt, bool kForceScalar>
cudaError_t launch_logits_one(const LogitsParams& p, cudaStream_t stream) {
  const int grid_y = clamp_grid_dim(p.num_tiles);
  qsa_native::paged_mqa_logits_kernel<QFmt, KVFmt, kForceScalar>
      <<<dim3(p.num_requests, grid_y), qsa_native::kThreads, qsa_native::kIndexerSmemBytes,
         stream>>>(p);
  return cudaGetLastError();
}

template <int QFmt, int KVFmt, bool kForceScalar>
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
  qsa_native::paged_mqa_prefill_logits_kernel<QFmt, KVFmt, kForceScalar>
      <<<dim3(p.num_requests, grid_y, grid_z), qsa_native::kIndexerPrefillThreads,
         qsa_native::kIndexerPrefillSmemBytes, stream>>>(p);
  return cudaGetLastError();
}

template <int QFmt, int KVFmt, bool kForceScalar>
cudaError_t launch_attn_out(const AttnParams& p, int out_format, cudaStream_t stream) {
  if constexpr (QFmt == 0) {
    // float16: float16 or FP8 KV, float16 output.
    if constexpr (KVFmt == 0 || KVFmt == 1) {
      if (out_format == 0) return launch_attn_one<QFmt, KVFmt, 0, kForceScalar>(p, stream);
    }
  } else if constexpr (QFmt == 2) {
    // bfloat16: bfloat16 or FP8 KV, bfloat16 output.
    if constexpr (KVFmt == 1 || KVFmt == 2) {
      if (out_format == 1) return launch_attn_one<QFmt, KVFmt, 1, kForceScalar>(p, stream);
    }
  } else if constexpr (QFmt == 1) {
    // FP8 Q combines with either low-precision format, using that format's output;
    // FP8 KV accepts either output format.
    if constexpr (KVFmt == 1) {
      if (out_format == 0) return launch_attn_one<1, 1, 0, kForceScalar>(p, stream);
      if (out_format == 1) return launch_attn_one<1, 1, 1, kForceScalar>(p, stream);
    } else if constexpr (KVFmt == 0) {
      if (out_format == 0) return launch_attn_one<1, 0, 0, kForceScalar>(p, stream);
    } else if constexpr (KVFmt == 2) {
      if (out_format == 1) return launch_attn_one<1, 2, 1, kForceScalar>(p, stream);
    }
  }
  return cudaErrorInvalidValue;
}

template <int QFmt, bool kForceScalar>
cudaError_t launch_attn_kv(const AttnParams& p, int kv_format, int out_format,
                           cudaStream_t stream) {
  if (kv_format == 0) return launch_attn_out<QFmt, 0, kForceScalar>(p, out_format, stream);
  if (kv_format == 1) return launch_attn_out<QFmt, 1, kForceScalar>(p, out_format, stream);
  if (kv_format == 2) return launch_attn_out<QFmt, 2, kForceScalar>(p, out_format, stream);
  return cudaErrorInvalidValue;
}

template <bool kForceScalar>
cudaError_t launch_attn_formats(const AttnParams& p, int q_format, int kv_format, int out_format,
                                cudaStream_t stream) {
  if (q_format == 0) return launch_attn_kv<0, kForceScalar>(p, kv_format, out_format, stream);
  if (q_format == 1) return launch_attn_kv<1, kForceScalar>(p, kv_format, out_format, stream);
  if (q_format == 2) return launch_attn_kv<2, kForceScalar>(p, kv_format, out_format, stream);
  return cudaErrorInvalidValue;
}

template <int QFmt, int KVFmt, bool kForceScalar>
cudaError_t launch_logits_format(const LogitsParams& p, cudaStream_t stream) {
  return launch_logits_one<QFmt, KVFmt, kForceScalar>(p, stream);
}

template <int QFmt, int KVFmt, bool kForceScalar>
cudaError_t launch_prefill_logits_format(const PrefillLogitsParams& p, cudaStream_t stream) {
  return launch_prefill_logits_one<QFmt, KVFmt, kForceScalar>(p, stream);
}

template <bool kForceScalar>
cudaError_t launch_logits_formats(const LogitsParams& p, int q_format, int kv_format,
                                  cudaStream_t stream) {
  if (q_format == 0 && kv_format == 0) return launch_logits_format<0, 0, kForceScalar>(p, stream);
  if (q_format == 2 && kv_format == 2) return launch_logits_format<2, 2, kForceScalar>(p, stream);
  if (q_format == 1 && kv_format == 0) return launch_logits_format<1, 0, kForceScalar>(p, stream);
  if (q_format == 1 && kv_format == 2) return launch_logits_format<1, 2, kForceScalar>(p, stream);
  return cudaErrorInvalidValue;
}

template <bool kForceScalar>
cudaError_t launch_prefill_logits_formats(const PrefillLogitsParams& p, int q_format, int kv_format,
                                          cudaStream_t stream) {
  if (q_format == 0 && kv_format == 0)
    return launch_prefill_logits_format<0, 0, kForceScalar>(p, stream);
  if (q_format == 2 && kv_format == 2)
    return launch_prefill_logits_format<2, 2, kForceScalar>(p, stream);
  if (q_format == 1 && kv_format == 0)
    return launch_prefill_logits_format<1, 0, kForceScalar>(p, stream);
  if (q_format == 1 && kv_format == 2)
    return launch_prefill_logits_format<1, 2, kForceScalar>(p, stream);
  return cudaErrorInvalidValue;
}

}  // namespace

namespace flashinfer {
namespace qsa_native {

cudaError_t LaunchSparsePagedAttention(const AttnParams& p, int q_format, int kv_format,
                                       int out_format, cudaStream_t stream, bool force_scalar) {
  if (force_scalar) return launch_attn_formats<true>(p, q_format, kv_format, out_format, stream);
  return launch_attn_formats<false>(p, q_format, kv_format, out_format, stream);
}

cudaError_t LaunchPagedMqaLogits(const LogitsParams& p, int q_format, int kv_format,
                                 cudaStream_t stream, bool force_scalar) {
  if (force_scalar) return launch_logits_formats<true>(p, q_format, kv_format, stream);
  return launch_logits_formats<false>(p, q_format, kv_format, stream);
}

cudaError_t LaunchPagedMqaPrefillLogits(const PrefillLogitsParams& p, int q_format, int kv_format,
                                        cudaStream_t stream, bool force_scalar) {
  if (force_scalar) return launch_prefill_logits_formats<true>(p, q_format, kv_format, stream);
  return launch_prefill_logits_formats<false>(p, q_format, kv_format, stream);
}

}  // namespace qsa_native
}  // namespace flashinfer

void QsaNativeSparsePagedAttentionRunImpl(TensorView q, TensorView k_data, TensorView v_data,
                                          TensorView indices, TensorView block_table,
                                          TensorView token_to_req, TensorView gate, TensorView out,
                                          double score_scale, double output_scale, int64_t q_format,
                                          int64_t kv_format, int64_t out_format, int64_t num_splits,
                                          bool force_scalar) {
  const DLDataType q_dtype = format_dtype(q_format, "q_format");
  const DLDataType kv_dtype = format_dtype(kv_format, "kv_format");
  const DLDataType out_dtype = out_format_dtype(out_format, "out_format");
  TVM_FFI_CHECK(num_splits >= 1 && num_splits <= qsa_native::kMaxSplits, ValueError)
      << "num_splits must be in [1, " << qsa_native::kMaxSplits << "]";

  TVM_FFI_CHECK(q.device().device_type == kDLCUDA, ValueError) << "q must be a CUDA tensor";
  const int device_id = q.device().device_id;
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
  p.score_scale = static_cast<float>(score_scale);
  p.output_scale = static_cast<float>(output_scale);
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
      get_stream(q.device()), force_scalar);
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "QSA native sparse paged attention failed: " << cudaGetErrorString(status);
}

void QsaNativeSparsePagedAttentionRun(TensorView q, TensorView k_data, TensorView v_data,
                                      TensorView indices, TensorView block_table,
                                      TensorView token_to_req, TensorView gate, TensorView out,
                                      double score_scale, double output_scale, int64_t q_format,
                                      int64_t kv_format, int64_t out_format, int64_t num_splits) {
  QsaNativeSparsePagedAttentionRunImpl(q, k_data, v_data, indices, block_table, token_to_req, gate,
                                       out, score_scale, output_scale, q_format, kv_format,
                                       out_format, num_splits, false);
}

void QsaNativeSparsePagedAttentionRunScalar(TensorView q, TensorView k_data, TensorView v_data,
                                            TensorView indices, TensorView block_table,
                                            TensorView token_to_req, TensorView gate,
                                            TensorView out, double score_scale, double output_scale,
                                            int64_t q_format, int64_t kv_format, int64_t out_format,
                                            int64_t num_splits) {
  QsaNativeSparsePagedAttentionRunImpl(q, k_data, v_data, indices, block_table, token_to_req, gate,
                                       out, score_scale, output_scale, q_format, kv_format,
                                       out_format, num_splits, true);
}

void QsaNativePagedMqaLogitsRunImpl(TensorView q, TensorView k_cache, TensorView page_table,
                                    TensorView visible, TensorView logits, int64_t decode_query_len,
                                    int64_t q_format, int64_t kv_format, bool force_scalar) {
  const DLDataType q_dtype = format_dtype(q_format, "q_format");
  const DLDataType kv_dtype = indexer_kv_format_dtype(kv_format, "kv_format");

  TVM_FFI_CHECK(q.device().device_type == kDLCUDA, ValueError) << "q must be a CUDA tensor";
  const int device_id = q.device().device_id;
  check_tensor(q, "q", q_dtype, 3, device_id);
  check_tensor(k_cache, "k_cache", kv_dtype, 4, device_id);
  check_tensor(page_table, "page_table", dl_int32, 2, device_id);
  check_tensor(visible, "visible_blocks", dl_int32, 1, device_id);
  check_tensor(logits, "logits", dl_float32, 2, device_id);

  const int num_rows = checked_int(q.size(0), "q.size(0)");
  const int num_heads = checked_int(q.size(1), "q.size(1)");
  TVM_FFI_CHECK(q.size(2) == qsa_native::kIndexerHeadDim, ValueError)
      << "q last dim must be " << qsa_native::kIndexerHeadDim;
  TVM_FFI_CHECK(num_heads >= 1 && num_heads <= 8, ValueError)
      << "indexer num_heads must be in [1, 8]";
  const int decode_qlen = checked_int(decode_query_len, "decode_query_len");
  TVM_FFI_CHECK(decode_qlen >= 1, ValueError) << "decode_query_len must be at least 1";
  TVM_FFI_CHECK(k_cache.size(2) == 1 && k_cache.size(3) == qsa_native::kIndexerHeadDim, ValueError)
      << "k_cache must be [num_blocks, page_size, 1, " << qsa_native::kIndexerHeadDim << "]";
  const int num_blocks = checked_int(k_cache.size(0), "k_cache.size(0)");
  const int page_size = checked_int(k_cache.size(1), "k_cache.size(1)");
  TVM_FFI_CHECK(num_blocks > 0 && page_size > 0, ValueError) << "k_cache must be non-empty";
  TVM_FFI_CHECK(page_table.size(0) > 0 && page_table.size(1) > 0, ValueError)
      << "page_table must be non-empty";
  const int num_requests = checked_int(page_table.size(0), "page_table.size(0)");
  const int table_width = checked_int(page_table.size(1), "page_table.size(1)");
  const int64_t columns64 = static_cast<int64_t>(table_width) * page_size;
  TVM_FFI_CHECK(columns64 <= std::numeric_limits<int>::max(), ValueError)
      << "page_table columns exceed int32";
  const int columns = static_cast<int>(columns64);
  const int64_t expected_rows = static_cast<int64_t>(num_requests) * decode_qlen;
  TVM_FFI_CHECK(expected_rows == q.size(0), ValueError)
      << "q rows must equal num_requests * decode_query_len";
  TVM_FFI_CHECK(visible.size(0) == q.size(0), ValueError)
      << "visible_blocks must have shape [rows]";
  TVM_FFI_CHECK(logits.size(0) == q.size(0) && logits.size(1) >= columns64, ValueError)
      << "logits must be float32 [rows, columns] with at least table_width * page_size "
         "columns";
  check_last_dim_contiguous(q, "q");
  check_last_dim_contiguous(k_cache, "k_cache");
  check_last_dim_contiguous(page_table, "page_table");
  check_last_dim_contiguous(logits, "logits");
  check_contiguous_1d(visible, "visible_blocks");
  check_alignment(q, "q", 4);
  check_alignment(k_cache, "k_cache", 16);
  check_alignment(logits, "logits", 4);
  check_no_aliased_rows(logits, "logits");

  LogitsParams p{};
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
  p.num_requests = num_requests;
  p.decode_query_len = decode_qlen;
  p.num_heads = num_heads;
  p.page_size = page_size;
  p.table_width = table_width;
  p.columns = columns;
  p.num_blocks = num_blocks;
  p.num_tiles = static_cast<int>((columns64 + qsa_native::kIndexerTileCols - 1) /
                                 qsa_native::kIndexerTileCols);

  ffi::CUDADeviceGuard device_guard(q.device().device_id);
  const cudaError_t status =
      qsa_native::LaunchPagedMqaLogits(p, static_cast<int>(q_format), static_cast<int>(kv_format),
                                       get_stream(q.device()), force_scalar);
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "QSA native paged MQA logits failed: " << cudaGetErrorString(status);
}

void QsaNativePagedMqaLogitsRun(TensorView q, TensorView k_cache, TensorView page_table,
                                TensorView visible, TensorView logits, int64_t decode_query_len,
                                int64_t q_format, int64_t kv_format) {
  QsaNativePagedMqaLogitsRunImpl(q, k_cache, page_table, visible, logits, decode_query_len,
                                 q_format, kv_format, false);
}

void QsaNativePagedMqaLogitsRunScalar(TensorView q, TensorView k_cache, TensorView page_table,
                                      TensorView visible, TensorView logits,
                                      int64_t decode_query_len, int64_t q_format,
                                      int64_t kv_format) {
  QsaNativePagedMqaLogitsRunImpl(q, k_cache, page_table, visible, logits, decode_query_len,
                                 q_format, kv_format, true);
}

void QsaNativePagedMqaPrefillLogitsRunImpl(TensorView q, TensorView k_cache, TensorView page_table,
                                           TensorView query_start_loc, TensorView visible,
                                           TensorView logits, int64_t max_query_len,
                                           int64_t query_offset, int64_t num_queries,
                                           int64_t q_format, int64_t kv_format, bool force_scalar) {
  const DLDataType q_dtype = format_dtype(q_format, "q_format");
  const DLDataType kv_dtype = indexer_kv_format_dtype(kv_format, "kv_format");

  TVM_FFI_CHECK(q.device().device_type == kDLCUDA, ValueError) << "q must be a CUDA tensor";
  const int device_id = q.device().device_id;
  check_tensor(q, "q", q_dtype, 3, device_id);
  check_tensor(k_cache, "k_cache", kv_dtype, 4, device_id);
  check_tensor(page_table, "page_table", dl_int32, 2, device_id);
  check_tensor(query_start_loc, "query_start_loc", dl_int32, 1, device_id);
  check_tensor(visible, "visible_blocks", dl_int32, 1, device_id);
  check_tensor(logits, "logits", dl_float32, 2, device_id);

  const int q_rows = checked_int(q.size(0), "q.size(0)");
  const int num_heads = checked_int(q.size(1), "q.size(1)");
  TVM_FFI_CHECK(q.size(2) == qsa_native::kIndexerHeadDim, ValueError)
      << "q last dim must be " << qsa_native::kIndexerHeadDim;
  TVM_FFI_CHECK(num_heads >= 1 && num_heads <= 8, ValueError)
      << "indexer num_heads must be in [1, 8]";
  TVM_FFI_CHECK(k_cache.size(2) == 1 && k_cache.size(3) == qsa_native::kIndexerHeadDim, ValueError)
      << "k_cache must be [num_blocks, page_size, 1, " << qsa_native::kIndexerHeadDim << "]";
  const int num_blocks = checked_int(k_cache.size(0), "k_cache.size(0)");
  const int page_size = checked_int(k_cache.size(1), "k_cache.size(1)");
  TVM_FFI_CHECK(num_blocks > 0 && page_size > 0, ValueError) << "k_cache must be non-empty";
  TVM_FFI_CHECK(page_table.size(0) > 0 && page_table.size(1) > 0, ValueError)
      << "page_table must be non-empty";
  const int num_requests = checked_int(page_table.size(0), "page_table.size(0)");
  const int table_width = checked_int(page_table.size(1), "page_table.size(1)");
  const int64_t columns64 = static_cast<int64_t>(table_width) * page_size;
  TVM_FFI_CHECK(columns64 <= std::numeric_limits<int>::max(), ValueError)
      << "page_table columns exceed int32";
  const int columns = static_cast<int>(columns64);
  TVM_FFI_CHECK(query_start_loc.size(0) == static_cast<int64_t>(num_requests) + 1, ValueError)
      << "query_start_loc must have shape [num_requests + 1]";
  TVM_FFI_CHECK(visible.size(0) == q.size(0), ValueError)
      << "visible_blocks must have shape [rows]";
  const int mql = checked_int(max_query_len, "max_query_len");
  TVM_FFI_CHECK(mql >= 1, ValueError) << "max_query_len must be at least 1";
  const int qoff = checked_int(query_offset, "query_offset");
  const int nq = checked_int(num_queries, "num_queries");
  TVM_FFI_CHECK(static_cast<int64_t>(qoff) + nq <= q_rows, ValueError)
      << "query_offset + num_queries must not exceed q rows";
  TVM_FFI_CHECK(logits.size(0) == nq && logits.size(1) > 0, ValueError)
      << "logits must be float32 [num_queries, logits_width]";
  const int logits_width = checked_int(logits.size(1), "logits.size(1)");
  check_last_dim_contiguous(q, "q");
  check_last_dim_contiguous(k_cache, "k_cache");
  check_last_dim_contiguous(page_table, "page_table");
  check_last_dim_contiguous(logits, "logits");
  check_contiguous_1d(query_start_loc, "query_start_loc");
  check_contiguous_1d(visible, "visible_blocks");
  check_alignment(q, "q", 4);
  check_alignment(k_cache, "k_cache", 16);
  check_alignment(logits, "logits", 4);
  check_no_aliased_rows(logits, "logits");
  if (nq == 0) return;

  PrefillLogitsParams p{};
  const int64_t q_elem = get_element_size(q);
  const int64_t k_elem = get_element_size(k_cache);
  p.q = static_cast<const uint8_t*>(q.data_ptr());
  p.k_cache = static_cast<const uint8_t*>(k_cache.data_ptr());
  p.page_table = static_cast<const int32_t*>(page_table.data_ptr());
  p.query_start_loc = static_cast<const int32_t*>(query_start_loc.data_ptr());
  p.visible = static_cast<const int32_t*>(visible.data_ptr());
  p.logits = static_cast<float*>(logits.data_ptr());
  p.q_stride_row = q.strides()[0] * q_elem;
  p.q_stride_head = q.strides()[1] * q_elem;
  p.k_stride_block = k_cache.strides()[0] * k_elem;
  p.k_stride_token = k_cache.strides()[1] * k_elem;
  p.table_stride_req = page_table.strides()[0];
  p.logits_stride_row = logits.strides()[0];
  p.num_requests = num_requests;
  p.num_heads = num_heads;
  p.page_size = page_size;
  p.table_width = table_width;
  p.columns = columns;
  p.logits_width = logits_width;
  p.num_blocks = num_blocks;
  p.max_query_len = mql;
  p.query_offset = qoff;
  p.num_queries = nq;

  ffi::CUDADeviceGuard device_guard(q.device().device_id);
  const cudaError_t status = qsa_native::LaunchPagedMqaPrefillLogits(
      p, static_cast<int>(q_format), static_cast<int>(kv_format), get_stream(q.device()),
      force_scalar);
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "QSA native paged MQA prefill logits failed: " << cudaGetErrorString(status);
}

void QsaNativePagedMqaPrefillLogitsRun(TensorView q, TensorView k_cache, TensorView page_table,
                                       TensorView query_start_loc, TensorView visible,
                                       TensorView logits, int64_t max_query_len,
                                       int64_t query_offset, int64_t num_queries, int64_t q_format,
                                       int64_t kv_format) {
  QsaNativePagedMqaPrefillLogitsRunImpl(q, k_cache, page_table, query_start_loc, visible, logits,
                                        max_query_len, query_offset, num_queries, q_format,
                                        kv_format, false);
}

void QsaNativePagedMqaPrefillLogitsRunScalar(TensorView q, TensorView k_cache,
                                             TensorView page_table, TensorView query_start_loc,
                                             TensorView visible, TensorView logits,
                                             int64_t max_query_len, int64_t query_offset,
                                             int64_t num_queries, int64_t q_format,
                                             int64_t kv_format) {
  QsaNativePagedMqaPrefillLogitsRunImpl(q, k_cache, page_table, query_start_loc, visible, logits,
                                        max_query_len, query_offset, num_queries, q_format,
                                        kv_format, true);
}

int64_t QsaNativeAttnSmemBytes(int64_t kv_format) {
  if (kv_format == 0) return qsa_native::AttnSmemLayout<0>::kTotalBytes;
  if (kv_format == 1) return qsa_native::AttnSmemLayout<1>::kTotalBytes;
  if (kv_format == 2) return qsa_native::AttnSmemLayout<2>::kTotalBytes;
  return 0;
}

int64_t QsaNativeAttnTileTokens() { return qsa_native::kTileTokens; }
