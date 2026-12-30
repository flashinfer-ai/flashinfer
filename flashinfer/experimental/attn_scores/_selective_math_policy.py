# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Numerical modes for selective TopK."""

import torch


def _validate_math_mode(math_mode):
    if not isinstance(math_mode, str) or math_mode not in ("relu_fast", "relu_strict"):
        raise ValueError("math_mode must be 'relu_fast' or 'relu_strict'")
    return math_mode


_FP16_ACC_TOP_K = {4: (512, 1024, 2048), 32: (512, 2048), 64: (2048,)}


def validate_acc_dtype(
    acc_dtype, math_mode, *, qkv_dtype, num_heads, logits_dtype, top_k
):
    """Type the filter (K2) accumulates the QK dots in: FP32, or FP16 where the FP16 head math can read it."""
    if acc_dtype == torch.float32:
        return acc_dtype
    if acc_dtype != torch.float16:
        raise ValueError("acc_dtype must be torch.float32 or torch.float16")
    if (
        math_mode != "native_fp16"
        or qkv_dtype != "fp8"
        or num_heads not in _FP16_ACC_TOP_K
        or logits_dtype != torch.float16
        or top_k not in _FP16_ACC_TOP_K[num_heads]
    ):
        raise ValueError(
            "acc_dtype=torch.float16 requires math_mode='native_fp16', FP8 inputs, torch.float16 logits "
            "and H4 (top_k=512, 1024 or 2048), H32 (top_k=2048 or 512) or H64 (top_k=2048); got "
            f"math_mode={math_mode!r}, qkv_dtype={qkv_dtype!r}, num_heads={num_heads!r}, "
            f"logits_dtype={logits_dtype!r}, top_k={top_k!r}"
        )
    return acc_dtype


def validate_math_mode(math_mode, *, qkv_dtype, num_heads, logits_dtype):
    if qkv_dtype == "mxfp8" and math_mode == "relu_fast":
        raise ValueError("MXFP8 requires strict ReLU; relu_fast is unsupported")
    if math_mode in ("native_bf16", "native_fp16"):
        if (
            qkv_dtype not in ("fp8", "mxfp4", "mxfp8")
            or num_heads not in (4, 32, 64)
            or logits_dtype not in (torch.float16, torch.bfloat16, torch.float32)
        ):
            raise ValueError(
                f"{math_mode} requires FP8, MXFP8 or MXFP4 inputs, H4/H32/H64 and FP16/BF16/FP32 logits"
            )
        return math_mode
    return _validate_math_mode(math_mode)
