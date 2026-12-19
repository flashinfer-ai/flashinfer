# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU regression for the USE_DIFF_OF_SQUARES LayerNorm variance path (issue #11029).

The public Python wrappers always select ``use_diff_of_squares = false``, so a
CPU-only numerical model cannot catch a regression in the CUDA clamp. This test
JIT-compiles a tiny wrapper that instantiates the real ``generalLayerNorm``
kernel with ``USE_DIFF_OF_SQUARES = true`` and feeds it constant float32 rows
large enough for ``E[x^2] - E[x]^2`` to go negative under FMA contraction.
Without the clamp, ``rsqrtf`` returns NaN and the normalized row is all NaN.
"""

import hashlib
import pathlib

import pytest
import torch
from torch.utils.cpp_extension import load_inline

_FLASHINFER_INCLUDE = str(pathlib.Path(__file__).resolve().parents[2] / "include")

_CPP_SOURCE = r"""
void layernorm_diff_of_squares(at::Tensor input, at::Tensor gamma, at::Tensor out, double eps);
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

#include <flashinfer/norm.cuh>

void layernorm_diff_of_squares(at::Tensor input, at::Tensor gamma, at::Tensor out, double eps) {
  int tokens = static_cast<int>(input.size(0));
  int hidden_dim = static_cast<int>(input.size(1));

  dim3 grid(tokens);
  dim3 block(std::min(hidden_dim, 1024));
  block.x = 32 * ((block.x + 31) / 32);
  size_t shmem_size = static_cast<size_t>(hidden_dim) * sizeof(float);

  flashinfer::norm::dispatch_layernorm_type<float, float, int8_t>(
      input.data_ptr<float>(), gamma.data_ptr<float>(), nullptr, out.data_ptr<float>(),
      static_cast<float>(eps), tokens, hidden_dim, hidden_dim, hidden_dim,
      nullptr,   // clamp_ptr
      nullptr,   // scale_orig_quant_per_tensor
      nullptr,   // scale_orig_quant_per_token
      nullptr,   // sum_per_token
      nullptr,   // normed_output_quant
      false,     // has_fp8_min_scaling
      grid, block, shmem_size, at::cuda::getCurrentCUDAStream(),
      true);     // USE_DIFF_OF_SQUARES
}
"""


@pytest.fixture(scope="module")
def layernorm_diff_of_squares_module():
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    header = pathlib.Path(_FLASHINFER_INCLUDE) / "flashinfer" / "norm.cuh"
    digest = hashlib.sha256(header.read_bytes()).hexdigest()[:8]
    return load_inline(
        name=f"test_layernorm_diff_of_squares_clamp_{digest}",
        cpp_sources=[_CPP_SOURCE],
        cuda_sources=[_CUDA_SOURCE],
        extra_include_paths=[_FLASHINFER_INCLUDE],
        extra_cuda_cflags=[
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_HALF2_OPERATORS__",
            "-U__CUDA_NO_BFLOAT16_OPERATORS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        ],
        functions=["layernorm_diff_of_squares"],
        verbose=False,
    )


@pytest.mark.parametrize("value,hidden_dim", [(10000.1, 8), (1000.3, 16)])
def test_cuda_diff_of_squares_clamp_keeps_output_finite(
    layernorm_diff_of_squares_module, value, hidden_dim
):
    x = torch.full((1, hidden_dim), value, dtype=torch.float32, device="cuda")
    gamma = torch.ones(hidden_dim, dtype=torch.float32, device="cuda")
    out = torch.empty_like(x)

    layernorm_diff_of_squares_module.layernorm_diff_of_squares(x, gamma, out, 1e-5)
    torch.cuda.synchronize()

    assert torch.isfinite(out).all(), (
        f"USE_DIFF_OF_SQUARES produced non-finite output for constant input "
        f"{value} with hidden_dim={hidden_dim}: {out}"
    )
    torch.testing.assert_close(out, torch.zeros_like(out), rtol=0, atol=1e-3)
