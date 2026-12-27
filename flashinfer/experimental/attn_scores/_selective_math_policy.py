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

import functools
import logging

import torch


@functools.cache
def _log_prefill_fallback(unsupported):
    logging.getLogger(__name__).warning(
        "backend='primsts' resolved to backend='cutedsl': unsupported %s",
        ", ".join(unsupported),
    )


def _validate_math_mode(math_mode):
    if not isinstance(math_mode, str) or math_mode not in ("relu_fast", "relu_strict"):
        raise ValueError("math_mode must be 'relu_fast' or 'relu_strict'")
    return math_mode


_FP16_ACC_TOP_K = {4: (512, 1024, 2048), 32: (512, 2048), 64: (2048,)}
_PRIMS_TS_FP16_ACC_TOP_K = {**_FP16_ACC_TOP_K, 8: (512, 2048)}


def supports_native_recovery(num_heads, top_k, *, primsts_fp16):
    return num_heads in _FP16_ACC_TOP_K or (
        primsts_fp16 and top_k in _PRIMS_TS_FP16_ACC_TOP_K.get(num_heads, ())
    )


def validate_acc_dtype(
    acc_dtype,
    math_mode,
    *,
    qkv_dtype,
    num_heads,
    logits_dtype,
    top_k,
    backend="cutedsl",
):
    """Type the filter (K2) accumulates the QK dots in: FP32, or FP16 where the FP16 head math can read it."""
    if acc_dtype == torch.float32:
        return acc_dtype
    if acc_dtype != torch.float16:
        raise ValueError("acc_dtype must be torch.float32 or torch.float16")
    supported = _PRIMS_TS_FP16_ACC_TOP_K if backend == "primsts" else _FP16_ACC_TOP_K
    if (
        math_mode != "native_fp16"
        or qkv_dtype != "fp8"
        or logits_dtype != torch.float16
        or top_k not in supported.get(num_heads, ())
    ):
        raise ValueError(
            "acc_dtype=torch.float16 requires math_mode='native_fp16', FP8 inputs, torch.float16 logits "
            "and H4 (top_k=512, 1024 or 2048), H32 (top_k=2048 or 512) or H64 (top_k=2048); "
            "H8 (top_k=512 or 2048) additionally requires backend='primsts'; "
            f"got math_mode={math_mode!r}, qkv_dtype={qkv_dtype!r}, num_heads={num_heads!r}, "
            f"logits_dtype={logits_dtype!r}, top_k={top_k!r}"
        )
    return acc_dtype


def validate_math_mode(
    math_mode, *, qkv_dtype, num_heads, logits_dtype, backend="cutedsl"
):
    if qkv_dtype == "mxfp8" and math_mode == "relu_fast":
        raise ValueError("MXFP8 requires strict ReLU; relu_fast is unsupported")
    if math_mode in ("native_bf16", "native_fp16"):
        heads = (
            _PRIMS_TS_FP16_ACC_TOP_K
            if backend == "primsts"
            and math_mode == "native_fp16"
            and qkv_dtype == "fp8"
            and logits_dtype == torch.float16
            else _FP16_ACC_TOP_K
        )
        if (
            qkv_dtype not in ("fp8", "mxfp4", "mxfp8")
            or num_heads not in heads
            or logits_dtype not in (torch.float16, torch.bfloat16, torch.float32)
        ):
            supported = "/".join(f"H{h}" for h in sorted(heads))
            raise ValueError(
                f"{math_mode} requires FP8, MXFP8 or MXFP4 inputs, {supported} and FP16/BF16/FP32 logits"
            )
        return math_mode
    return _validate_math_mode(math_mode)


def prefer_fp16_prefill(options):
    """Use the packed H4 filter within the single-request shortlist envelope."""
    from .prims_ts.attn_score_config import AttnScoreBindingEnvelope, TacticRejected

    if (
        options["num_heads"] != 4
        or options["max_batch_size"] != 1
        or options["max_chunk_size"] > AttnScoreBindingEnvelope.prefill_query_rows
        or options["candidate_capacity"]
        or options["publish_candidate_blocks"]
        or options["return_topk_scores"]
        or options["sort"]
        or options["deterministic"]
        or type(options["compression_ratio"]) is not int
        or options["compression_ratio"] <= 0
    ):
        return False
    try:
        AttnScoreBindingEnvelope.validate_context(
            options["max_context_length"] // options["compression_ratio"]
        )
    except TacticRejected:
        return False
    return (
        resolve_prefill_backend(
            "primsts",
            num_heads=4,
            head_dim=options["head_dim"],
            qkv_dtype=options["qkv_dtype"],
            weights_dtype=options["weights_dtype"],
            logits_dtype=options["logits_dtype"],
            math_mode=options["math_mode"],
            acc_dtype=options["acc_dtype"],
            fp16_filter=True,
        )
        == "primsts"
    )


def resolve_prefill_backend(
    backend,
    *,
    num_heads,
    head_dim,
    qkv_dtype,
    weights_dtype,
    logits_dtype,
    math_mode,
    acc_dtype=torch.float32,
    fp16_filter=False,
):
    """Resolve the input contract once, before binding captured stage launches."""
    if backend not in ("cutedsl", "primsts"):
        raise ValueError("unsupported selective prefill backend")
    if math_mode is None:
        math_mode = "relu_strict" if qkv_dtype == "mxfp8" else "relu_fast"
    validate_math_mode(
        math_mode,
        qkv_dtype=qkv_dtype,
        num_heads=num_heads,
        logits_dtype=logits_dtype,
        backend=backend,
    )
    if (
        backend == "primsts"
        and fp16_filter
        and num_heads in _PRIMS_TS_FP16_ACC_TOP_K
        and head_dim == 128
        and qkv_dtype == "fp8"
        and weights_dtype == torch.float32
        and logits_dtype == torch.float16
        and math_mode == "native_fp16"
        and acc_dtype == torch.float16
    ):
        return "primsts"
    requirements = (
        ("num_heads", num_heads, num_heads in (4, 8, 32, 64)),
        ("head_dim", head_dim, head_dim == 128),
        ("qkv_dtype", qkv_dtype, qkv_dtype == "fp8"),
        ("weights_dtype", weights_dtype, weights_dtype == torch.float32),
        ("logits_dtype", logits_dtype, logits_dtype == torch.float32),
        ("math_mode", math_mode, math_mode in ("relu_fast", "relu_strict")),
    )
    unsupported = tuple(
        f"{field}={value!r}" for field, value, valid in requirements if not valid
    )
    cutedsl_geometry = num_heads in (4, 32, 64) and head_dim == 128
    cutedsl = (
        cutedsl_geometry
        and qkv_dtype in ("fp8", "mxfp4", "mxfp8")
        and weights_dtype in (torch.float32, torch.bfloat16)
        and logits_dtype in (torch.float16, torch.bfloat16, torch.float32)
    )
    if backend == "primsts" and not unsupported:
        return "primsts"
    if cutedsl:
        if backend == "primsts":
            _log_prefill_fallback(unsupported)
        return "cutedsl"
    contract = (
        f"num_heads={num_heads}, "
        f"head_dim={head_dim}, qkv_dtype={qkv_dtype!r}, "
        f"weights_dtype={weights_dtype}, logits_dtype={logits_dtype}, "
        f"math_mode={math_mode!r}"
    )
    if backend == "cutedsl":
        geometry = "" if cutedsl_geometry else " (supports H4/H32/H64 and head_dim=128)"
        suggestion = "" if unsupported else "; use backend='primsts' for this input"
        raise ValueError(
            f"backend='cutedsl' does not support {contract}{geometry}{suggestion}"
        )
    raise ValueError(
        f"No selective prefill backend supports {contract} (requested backend={backend!r})"
    )
