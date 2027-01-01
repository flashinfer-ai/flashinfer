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
#include <cmath>
#include <limits>

#include "flashinfer/qk_norm_rope.cuh"
#include "tvm_ffi_utils.h"

namespace {
bool Overlaps(TensorView a, TensorView b) {
  const auto ab = reinterpret_cast<uintptr_t>(a.data_ptr());
  const auto bb = reinterpret_cast<uintptr_t>(b.data_ptr());
  const auto as = a.numel() * get_element_size(a);
  const auto bs = b.numel() * get_element_size(b);
  return as > 0 && bs > 0 && ab < bb + bs && bb < ab + as;
}
}  // namespace

void qk_rmsnorm_rope_append(TensorView qkv, TensorView q_weight, TensorView k_weight,
                            TensorView cos_sin_cache, TensorView positions, TensorView slot_mapping,
                            TensorView key_cache, TensorView value_cache, TensorView out_q,
                            int64_t num_q_heads, double eps) {
  for (auto t : {qkv, q_weight, k_weight, cos_sin_cache, positions, slot_mapping, key_cache,
                 value_cache, out_q}) {
    CHECK_INPUT(t);
    CHECK_DEVICE(qkv, t);
  }
  CHECK_DIM(2, qkv);
  CHECK_DIM(1, q_weight);
  CHECK_DIM(1, k_weight);
  CHECK_DIM(2, cos_sin_cache);
  CHECK_DIM(1, positions);
  CHECK_DIM(1, slot_mapping);
  CHECK_DIM(4, key_cache);
  CHECK_DIM(4, value_cache);
  CHECK_DIM(3, out_q);
  CHECK_SHAPE(key_cache, value_cache);
  for (auto t : {qkv, q_weight, k_weight, key_cache, value_cache, out_q}) {
    TVM_FFI_ICHECK_EQ(t.dtype(), dl_bfloat16) << "QKV, weights and outputs must be BF16";
  }
  TVM_FFI_ICHECK_EQ(cos_sin_cache.dtype(), dl_float32);
  TVM_FFI_ICHECK(positions.dtype() == dl_int32 || positions.dtype() == dl_int64);
  TVM_FFI_ICHECK(slot_mapping.dtype() == dl_int32 || slot_mapping.dtype() == dl_int64);
  TVM_FFI_ICHECK(std::isfinite(static_cast<float>(eps)) && static_cast<float>(eps) > 0)
      << "eps must be finite and positive in FP32";
  const int64_t num_kv_heads = key_cache.size(2);
  const int64_t tokens = qkv.size(0);
  TVM_FFI_ICHECK(num_q_heads > 0 && num_kv_heads > 0 && num_q_heads % num_kv_heads == 0)
      << "num_q_heads must be a positive multiple of num_kv_heads";
  TVM_FFI_ICHECK(num_q_heads + num_kv_heads <= 65535);
  TVM_FFI_ICHECK(tokens <= std::numeric_limits<int>::max());
  TVM_FFI_ICHECK_EQ(key_cache.size(3), 128) << "head dimension must be 128";
  TVM_FFI_ICHECK(key_cache.size(0) > 0 && key_cache.size(1) > 0);
  TVM_FFI_ICHECK_EQ(q_weight.size(0), 128);
  TVM_FFI_ICHECK_EQ(k_weight.size(0), 128);
  TVM_FFI_ICHECK_EQ(cos_sin_cache.size(1), 128);
  TVM_FFI_ICHECK_GT(cos_sin_cache.size(0), 0);
  TVM_FFI_ICHECK_EQ(qkv.size(1), (num_q_heads + 2 * num_kv_heads) * 128);
  TVM_FFI_ICHECK_EQ(positions.size(0), tokens);
  TVM_FFI_ICHECK_EQ(slot_mapping.size(0), tokens);
  TVM_FFI_ICHECK_EQ(out_q.size(0), tokens);
  TVM_FFI_ICHECK_EQ(out_q.size(1), num_q_heads);
  TVM_FFI_ICHECK_EQ(out_q.size(2), 128);
  for (auto output : {out_q, key_cache, value_cache}) {
    for (auto input : {qkv, q_weight, k_weight, cos_sin_cache, positions, slot_mapping}) {
      TVM_FFI_ICHECK(!Overlaps(output, input)) << "outputs must not overlap inputs";
    }
  }
  TVM_FFI_ICHECK(!Overlaps(out_q, key_cache) && !Overlaps(out_q, value_cache) &&
                 !Overlaps(key_cache, value_cache))
      << "outputs must not overlap";
  ffi::CUDADeviceGuard guard(qkv.device().device_id);
  DISPATCH_DLPACK_IDTYPE_TO_CTYPE(positions.dtype(), PosType, [&] {
    DISPATCH_DLPACK_IDTYPE_TO_CTYPE(slot_mapping.dtype(), SlotType, [&] {
      const auto status = flashinfer::QKRMSNormRopeAppend(
          static_cast<const __nv_bfloat16*>(qkv.data_ptr()),
          static_cast<const __nv_bfloat16*>(q_weight.data_ptr()),
          static_cast<const __nv_bfloat16*>(k_weight.data_ptr()),
          static_cast<const float*>(cos_sin_cache.data_ptr()),
          static_cast<const PosType*>(positions.data_ptr()),
          static_cast<const SlotType*>(slot_mapping.data_ptr()),
          static_cast<__nv_bfloat16*>(out_q.data_ptr()),
          static_cast<__nv_bfloat16*>(key_cache.data_ptr()),
          static_cast<__nv_bfloat16*>(value_cache.data_ptr()), int(tokens), int(num_q_heads),
          int(num_kv_heads), float(eps), get_stream(qkv.device()));
      TVM_FFI_ICHECK_EQ(status, cudaSuccess) << cudaGetErrorString(status);
      return true;
    });
    return true;
  });
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, qk_rmsnorm_rope_append);
