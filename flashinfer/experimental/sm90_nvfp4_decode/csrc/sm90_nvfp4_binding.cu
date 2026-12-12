/*
 * Copyright (c) 2026 by FlashInfer team.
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
// TVM-FFI binding of the experimental SM90 NVFP4 paged decode (sm90_nvfp4_decode.cuh).
// Destination-passing style: every output and workspace view is allocated by the Python backend
// (flashinfer/experimental/sm90_nvfp4_decode/backend.py), which also validates shapes first; the
// checks here are the last line of defence against misuse from other callers.
#include <cmath>
#include <cstdint>

#include "sm90_nvfp4_decode.cuh"
#include "tvm_ffi_utils.h"

using tvm::ffi::Optional;
using namespace flashinfer::sm90_nvfp4_decode;

// q [batch, num_qo_heads, 128] bf16; kv_cache [num_pages, num_kv_heads, 9216] uint8; block_tables
// [batch, max_pages] int32; seq_lens [batch] int32 (>= 1, <= 64 max_pages: a precondition, not
// checked on the device); o_partial / ml_partial: workspace views (see backend.py; unused when
// num_splits == 1); out [batch, num_qo_heads, 128] bf16; maybe_lse [batch, num_qo_heads] fp32.
// num_qo_heads / num_kv_heads must be 4 or 8.
void sm90_nvfp4_paged_decode(TensorView q, TensorView kv_cache, TensorView block_tables,
                             TensorView seq_lens, TensorView o_partial, TensorView ml_partial,
                             TensorView out, Optional<TensorView> maybe_lse, double sm_scale,
                             double k_scale, double v_scale, int64_t num_splits) {
  CHECK_INPUT_AND_TYPE(q, dl_bfloat16);
  CHECK_INPUT_AND_TYPE(kv_cache, dl_uint8);
  CHECK_INPUT_AND_TYPE(block_tables, dl_int32);
  CHECK_INPUT_AND_TYPE(seq_lens, dl_int32);
  CHECK_INPUT_AND_TYPE(o_partial, dl_float32);
  CHECK_INPUT_AND_TYPE(ml_partial, dl_float32);
  CHECK_INPUT_AND_TYPE(out, dl_bfloat16);
  CHECK_DIM(3, q);
  CHECK_DIM(3, kv_cache);
  CHECK_DIM(2, block_tables);
  CHECK_DIM(1, seq_lens);
  CHECK_DIM(3, out);
  CHECK_DEVICE(kv_cache, q);
  CHECK_DEVICE(block_tables, q);
  CHECK_DEVICE(seq_lens, q);
  CHECK_DEVICE(out, q);
  CHECK_DEVICE(o_partial, q);
  CHECK_DEVICE(ml_partial, q);
  // TMA bulk copies need a 16-byte-aligned source; the page stride (9216) keeps every page aligned
  // once the base is.
  TVM_FFI_ICHECK(reinterpret_cast<uintptr_t>(kv_cache.data_ptr()) % 16 == 0)
      << "kv_cache must start at a 16-byte-aligned address";
  const int64_t batch = q.size(0), num_qo_heads = q.size(1), num_kv_heads = kv_cache.size(1);
  TVM_FFI_ICHECK_EQ(q.size(2), kHeadDim) << "head_dim must be 128";
  TVM_FFI_ICHECK_EQ(kv_cache.size(2), kPageBytes)
      << "kv_cache must be [num_pages, num_kv_heads, 9216]";
  TVM_FFI_ICHECK(num_kv_heads > 0 && num_qo_heads % num_kv_heads == 0)
      << "num_qo_heads must be a multiple of num_kv_heads";
  const int64_t group = num_qo_heads / num_kv_heads;
  TVM_FFI_ICHECK(group == 4 || group == 8)
      << "num_qo_heads / num_kv_heads must be 4 or 8, got " << group;
  TVM_FFI_ICHECK_EQ(block_tables.size(0), batch);
  TVM_FFI_ICHECK_EQ(seq_lens.size(0), batch);
  // The launch puts the batch in grid.z (limit 65535); stage bounds are computed in int32.
  TVM_FFI_ICHECK(batch <= 65535) << "batch must be at most 65535";
  TVM_FFI_ICHECK(block_tables.size(1) <= (int64_t{INT32_MAX} - 256) / 64)
      << "max_num_pages too large: 64 * max_num_pages must stay well below 2^31";
  TVM_FFI_ICHECK(num_splits >= 1) << "num_splits must be >= 1";
  TVM_FFI_ICHECK_EQ(o_partial.numel(), batch * num_kv_heads * num_splits * group * kHeadDim);
  TVM_FFI_ICHECK_EQ(ml_partial.numel(), batch * num_kv_heads * num_splits * group * 2);
  TVM_FFI_ICHECK(out.size(0) == batch && out.size(1) == num_qo_heads && out.size(2) == kHeadDim)
      << "out must be [batch, num_qo_heads, 128]";
  float* lse_ptr = nullptr;
  if (maybe_lse.has_value()) {
    TensorView lse = maybe_lse.value();
    CHECK_INPUT_AND_TYPE(lse, dl_float32);
    CHECK_DEVICE(lse, q);
    CHECK_DIM(2, lse);
    TVM_FFI_ICHECK(lse.size(0) == batch && lse.size(1) == num_qo_heads)
        << "lse must be [batch, num_qo_heads]";
    lse_ptr = static_cast<float*>(lse.data_ptr());
  }

  Sm90Nvfp4DecodeParams p;
  p.q = static_cast<const __nv_bfloat16*>(q.data_ptr());
  p.pages = static_cast<const uint8_t*>(kv_cache.data_ptr());
  p.block_table = static_cast<const int*>(block_tables.data_ptr());
  p.seq_lens = static_cast<const int*>(seq_lens.data_ptr());
  p.o_partial = static_cast<float*>(o_partial.data_ptr());
  p.ml_partial = static_cast<float*>(ml_partial.data_ptr());
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  p.lse = lse_ptr;
  p.batch = static_cast<int>(batch);
  p.num_kv_heads = static_cast<int>(num_kv_heads);
  p.group_size = static_cast<int>(group);
  p.max_pages = static_cast<int>(block_tables.size(1));
  p.num_splits = static_cast<int>(num_splits);
  // log2(e) turns the scores into base 2; 2^14 undoes the E2M1 bit placement (value * 2^-14) of K
  // and V.
  p.score_mul = static_cast<float>(sm_scale * 1.4426950408889634 * k_scale * 16384.0);
  p.out_mul = static_cast<float>(v_scale * 16384.0);
  // The 2^14 factors must not overflow FP32 (the Python API takes any positive finite scale).
  TVM_FFI_ICHECK(std::isfinite(p.score_mul) && p.score_mul > 0.f && std::isfinite(p.out_mul) &&
                 p.out_mul > 0.f)
      << "sm_scale * k_scale * 2^14 and v_scale * 2^14 must be positive and finite in fp32";

  ffi::CUDADeviceGuard device_guard(q.device().device_id);
  const cudaStream_t stream = get_stream(q.device());
  cudaError_t status = Sm90Nvfp4PagedDecode(p, stream);
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "sm90_nvfp4_paged_decode failed: " << cudaGetErrorString(status);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(sm90_nvfp4_paged_decode, sm90_nvfp4_paged_decode);
