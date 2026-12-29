"""
Copyright (c) 2024 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import os

import jinja2

from . import env as jit_env
from .core import JitSpec, gen_jit_spec
from .utils import write_if_different

activation_templ = r"""
#include <flashinfer/activation.cuh>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>
#include "tvm_ffi_utils.h"

{% set func_name = act_func_name ~ '_and_mul' %}

using namespace flashinfer;

{{ act_func_def }}

void {{ func_name }}(TensorView out, TensorView input, bool enable_pdl) {
  CHECK_CUDA(input);
  CHECK_CUDA(out);
  CHECK_DEVICE(out, input);
  CHECK_SAME_DTYPE(out, input);
  TVM_FFI_CHECK(input.ndim() >= 1 && out.ndim() == input.ndim(), ValueError)
      << "input and out must have matching rank >= 1";
  const int last_dim = input.ndim() - 1;
  const int64_t last_dim_size = input.size(last_dim);
  TVM_FFI_CHECK(last_dim_size >= 0 && last_dim_size % 2 == 0, ValueError)
      << "The last dimension of input must be even (2 * hidden_size).";
  TVM_FFI_CHECK(last_dim_size / 2 <= std::numeric_limits<int>::max(), ValueError)
      << "hidden_size exceeds int32 limit";
  const int d = static_cast<int>(last_dim_size / 2);
  TVM_FFI_CHECK(out.size(last_dim) == d, ValueError)
      << "out last dimension must equal input.size(-1) / 2";

  bool has_zero_dim = (d == 0);
  for (int i = 0; i < last_dim; ++i) {
    TVM_FFI_CHECK(out.size(i) == input.size(i), ValueError)
        << "out.size(" << i << ") and input.size(" << i << ") mismatch";
    if (input.size(i) == 0) {
      has_zero_dim = true;
    }
  }
  int64_t num_tokens = 0;
  if (!has_zero_dim) {
    num_tokens = 1;
    for (int i = 0; i < last_dim; ++i) {
      TVM_FFI_CHECK(num_tokens <= std::numeric_limits<int32_t>::max() / input.size(i), ValueError)
          << "num_tokens exceeds CUDA gridDim.x limit";
      num_tokens *= input.size(i);
    }
  }

  auto resolve_row_stride = [](const TensorView& t, int last_axis, int64_t rows,
                               int64_t min_stride, const char* name) -> int64_t {
    if (rows <= 1) {
      return 0;
    }
    int inner_lead = -1;
    for (int axis = last_axis - 1; axis >= 0; --axis) {
      if (t.size(axis) > 1) {
        inner_lead = axis;
        break;
      }
    }
    TVM_FFI_CHECK(inner_lead >= 0, ValueError) << name << " invalid leading dimensions";
    const int64_t row_stride = t.stride(inner_lead);
    TVM_FFI_CHECK(row_stride >= min_stride, ValueError)
        << name << " row stride must be >= " << min_stride << ", got " << row_stride;
    int64_t expected = row_stride;
    int prev_axis = inner_lead;
    for (int axis = inner_lead - 1; axis >= 0; --axis) {
      if (t.size(axis) <= 1) {
        continue;
      }
      if (expected > 0) {
        TVM_FFI_CHECK(expected <= std::numeric_limits<int64_t>::max() / t.size(prev_axis),
                      ValueError)
            << name << " stride product overflows int64";
      }
      expected *= t.size(prev_axis);
      TVM_FFI_CHECK(t.stride(axis) == expected, ValueError)
          << name << " leading dims are not foldable into a uniform row stride: stride(" << axis
          << ")=" << t.stride(axis) << ", expected " << expected;
      prev_axis = axis;
    }
    return row_stride;
  };

  int64_t in_row_stride = 0;
  int64_t out_row_stride = 0;
  if (!has_zero_dim) {
    TVM_FFI_CHECK(input.stride(last_dim) == 1, ValueError)
        << "input must be contiguous along the last dimension";
    TVM_FFI_CHECK(d == 1 || out.stride(last_dim) == 1, ValueError)
        << "out must be contiguous along the last dimension";
    in_row_stride = resolve_row_stride(input, last_dim, num_tokens, 0, "input");
    out_row_stride = resolve_row_stride(out, last_dim, num_tokens, d, "out");
  }

  ffi::CUDADeviceGuard device_guard(out.device().device_id);
  DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(input.dtype(), c_type, [&] {
    if (has_zero_dim) {
      return true;
    }

    const uintptr_t in_addr = reinterpret_cast<uintptr_t>(
        static_cast<const char*>(input.data_ptr()) + input.byte_offset());
    const uintptr_t out_addr = reinterpret_cast<uintptr_t>(
        static_cast<char*>(out.data_ptr()) + out.byte_offset());
    TVM_FFI_CHECK(in_addr % sizeof(c_type) == 0 && out_addr % sizeof(c_type) == 0, ValueError)
        << "input and out pointers must be aligned to element size";
    const c_type* in_ptr = reinterpret_cast<const c_type*>(in_addr);
    c_type* out_ptr = reinterpret_cast<c_type*>(out_addr);

    // Reject overlapping input/output byte spans to honor __restrict__ and prevent inter-CTA races.
    const uint64_t max_span_elems = std::numeric_limits<uint64_t>::max() / sizeof(c_type);
    const uint64_t in_width = static_cast<uint64_t>(2) * static_cast<uint64_t>(d);
    const uint64_t out_width = static_cast<uint64_t>(d);
    uint64_t in_span_elems = in_width;
    uint64_t out_span_elems = out_width;
    if (num_tokens > 1) {
      const uint64_t row_steps = static_cast<uint64_t>(num_tokens - 1);
      TVM_FFI_CHECK(static_cast<uint64_t>(in_row_stride) <= (max_span_elems - in_width) / row_steps,
                    ValueError)
          << "input byte span overflows address space";
      TVM_FFI_CHECK(
          static_cast<uint64_t>(out_row_stride) <= (max_span_elems - out_width) / row_steps,
          ValueError)
          << "out byte span overflows address space";
      in_span_elems += row_steps * static_cast<uint64_t>(in_row_stride);
      out_span_elems += row_steps * static_cast<uint64_t>(out_row_stride);
    }
    const uint64_t in_span_bytes = in_span_elems * sizeof(c_type);
    const uint64_t out_span_bytes = out_span_elems * sizeof(c_type);
    TVM_FFI_CHECK(in_addr <= std::numeric_limits<uintptr_t>::max() - in_span_bytes &&
                      out_addr <= std::numeric_limits<uintptr_t>::max() - out_span_bytes,
                  ValueError)
        << "input or out byte range overflows address space";
    const uintptr_t in_end = in_addr + static_cast<uintptr_t>(in_span_bytes);
    const uintptr_t out_end = out_addr + static_cast<uintptr_t>(out_span_bytes);
    bool disjoint = (in_end <= out_addr || out_end <= in_addr);
    if (!disjoint && num_tokens > 1 && in_row_stride == out_row_stride && in_row_stride > 0) {
      const uint64_t period = static_cast<uint64_t>(in_row_stride) * sizeof(c_type);
      const uint64_t in_width_bytes = in_width * sizeof(c_type);
      const uint64_t out_width_bytes = out_width * sizeof(c_type);
      if (in_width_bytes + out_width_bytes <= period) {
        uint64_t rem = 0;
        if (out_addr >= in_addr) {
          rem = static_cast<uint64_t>(out_addr - in_addr) % period;
        } else {
          const uint64_t back = static_cast<uint64_t>(in_addr - out_addr) % period;
          rem = (back == 0) ? 0 : (period - back);
        }
        if (rem >= in_width_bytes && period - rem >= out_width_bytes) {
          disjoint = true;
        }
      }
    }
    TVM_FFI_CHECK(disjoint, ValueError) << "input and out must not overlap in memory";

    int num_sms_attr = 0;
    cudaError_t sm_count_err = cudaDeviceGetAttribute(&num_sms_attr, cudaDevAttrMultiProcessorCount,
                                                      out.device().device_id);
    TVM_FFI_ICHECK(sm_count_err == cudaSuccess)
        << "Failed to query SM count: " << cudaGetErrorString(sm_count_err);
    const uint32_t num_sms = num_sms_attr;
    const cudaStream_t stream = get_stream(out.device());

    cudaLaunchConfig_t config;
    config.gridDim = static_cast<uint32_t>(num_tokens);
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = enable_pdl;
    config.numAttrs = 1;
    config.attrs = attrs;

    auto launch = [&](auto vec_size_tag) {
      constexpr uint32_t vec_size = decltype(vec_size_tag)::value;
      // Cap the block size instead of scaling it with d: at large d (e.g. 8192)
      // the old `min(d / vec_size, 1024U)` sizing drove blockDim to 1024, which
      // raises per-block register pressure enough to limit how many blocks can
      // be resident per SM at once. The kernel body already loops over
      // d / vec_size in strides of blockDim.x, so capping the block size lets
      // more blocks co-reside per SM instead of growing a single block; this
      // improves achieved occupancy and DRAM throughput on sm_100a without
      // changing kernel semantics (measured ~15-20% lower latency and ~10pp
      // higher DRAM throughput at d=8192 on B200; the exact gain depends on the
      // compiler's register allocation for this kernel).
      config.blockDim = std::min(static_cast<uint32_t>(d) / vec_size, 256U);
      const uint32_t block_size = config.blockDim.x;
      const uint32_t num_vecs = static_cast<uint32_t>(d) / vec_size;
      // With fewer rows than 2 blocks per SM, one block per row leaves most SMs idle. Split
      // each row across enough blocks for about 2 per SM, or more (up to 4 per SM) until each
      // thread has at most 2 vectors, which it then loads together. Never split finer than
      // one vector per thread. Larger batches keep the one-block-per-row kernel: in a GH200
      // sweep the unrolled launch was not reliably faster there (up to 7% slower for bf16
      // gelu_tanh at 512 rows).
      uint32_t split = 1;
      bool unroll = false;
      if (num_vecs > 0 && num_tokens > 0 && num_tokens < 2 * num_sms) {
        const uint32_t rows = static_cast<uint32_t>(num_tokens);
        const uint32_t spread = 2 * num_sms / rows;
        const uint32_t fit = std::min(ceil_div(num_vecs, 2 * block_size), 4 * num_sms / rows);
        split = std::min(std::max(spread, fit), ceil_div(num_vecs, block_size));
        unroll = ceil_div(num_vecs, block_size * split) >= 2;
      }
      const bool is_contiguous =
          (num_tokens <= 1) ||
          (in_row_stride == static_cast<int64_t>(2) * d && out_row_stride == d);
      if (split == 1 && !unroll) {
        if (is_contiguous) {
          auto kernel =
              flashinfer::activation::act_and_mul_kernel<c_type, {{ act_func_name }}, vec_size>;
          cudaLaunchKernelEx(&config, kernel, out_ptr, in_ptr, d);
        } else {
          auto kernel = flashinfer::activation::act_and_mul_strided_kernel<
              c_type, {{ act_func_name }}, vec_size>;
          cudaLaunchKernelEx(&config, kernel, out_ptr, in_ptr, d, in_row_stride, out_row_stride);
        }
        return;
      }
      config.gridDim = static_cast<uint32_t>(num_tokens * split);
      if (is_contiguous) {
        auto kernel = unroll ? flashinfer::activation::act_and_mul_split_kernel<
                                   c_type, {{ act_func_name }}, vec_size, 2>
                             : flashinfer::activation::act_and_mul_split_kernel<
                                   c_type, {{ act_func_name }}, vec_size, 1>;
        cudaLaunchKernelEx(&config, kernel, out_ptr, in_ptr, d, split);
      } else {
        auto kernel = unroll ? flashinfer::activation::act_and_mul_split_strided_kernel<
                                   c_type, {{ act_func_name }}, vec_size, 2>
                             : flashinfer::activation::act_and_mul_split_strided_kernel<
                                   c_type, {{ act_func_name }}, vec_size, 1>;
        cudaLaunchKernelEx(&config, kernel, out_ptr, in_ptr, d, split, in_row_stride,
                           out_row_stride);
      }
    };

    // Pick the widest power-of-two vector width dividing d, the base pointers
    // (in elements), and active row strides so unaligned offset views and
    // strided layouts never issue misaligned vector loads or stores.
    // Note: without prologue/epilogue peeling, odd element offsets or odd row
    // strides drop the entire launch to vec_size = 1 (scalar loads/stores).
    constexpr uint32_t max_vec_size = 16 / sizeof(c_type);
    uint64_t align_mask = static_cast<uint64_t>(d) |
                          static_cast<uint64_t>(in_addr / sizeof(c_type)) |
                          static_cast<uint64_t>(out_addr / sizeof(c_type));
    if (num_tokens > 1) {
      align_mask |= static_cast<uint64_t>(in_row_stride) |
                    static_cast<uint64_t>(out_row_stride);
    }
    if (align_mask % max_vec_size == 0) {
      launch(std::integral_constant<uint32_t, max_vec_size>{});
    } else if (align_mask % 4 == 0) {
      launch(std::integral_constant<uint32_t, 4>{});
    } else if (align_mask % 2 == 0) {
      launch(std::integral_constant<uint32_t, 2>{});
    } else {
      launch(std::integral_constant<uint32_t, 1>{});
    }

    cudaError_t err = cudaGetLastError();
    TVM_FFI_ICHECK(err == cudaSuccess) << "Failed to launch kernel: " << cudaGetErrorString(err);

    return true;
  });
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC({{ func_name }}, {{ func_name }});
"""


def get_act_and_mul_cu_str(act_func_name: str, act_func_def: str) -> str:
    template = jinja2.Template(activation_templ)
    return template.render(act_func_name=act_func_name, act_func_def=act_func_def)


silu_def_cu_str = r"""
__device__ __forceinline__ float silu(const float& val) {
  return val / (1.0f + __expf(-val));
}
"""

gelu_def_cu_str = r"""
__device__ __forceinline__ float gelu(const float& val) {
  constexpr float kAlpha = M_SQRT1_2;
  return val * 0.5f * (1.0f + ::erf(val * kAlpha));
}
"""

gelu_def_tanh_cu_str = r"""
__device__ __forceinline__ float gelu_tanh(const float& val) {
  const float cdf =
      0.5f * (1.0f + math::tanh((0.7978845608028654f * (val + 0.044715f * val * val * val))));
  return val * cdf;
}
"""

act_func_def_str = {
    "silu": silu_def_cu_str,
    "gelu": gelu_def_cu_str,
    "gelu_tanh": gelu_def_tanh_cu_str,
}


def gen_act_and_mul_module(act_func_name: str) -> JitSpec:
    act_func_def = act_func_def_str[act_func_name]
    gen_directory = jit_env.FLASHINFER_GEN_SRC_DIR
    os.makedirs(gen_directory, exist_ok=True)
    sources = [gen_directory / f"{act_func_name}_and_mul.cu"]
    write_if_different(
        sources[0],
        get_act_and_mul_cu_str(act_func_name, act_func_def),
    )
    return gen_jit_spec(
        f"{act_func_name}_and_mul",
        sources,
    )
