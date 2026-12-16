# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The registry entry of the batch-invariant RMSNorm class (:data:`flashinfer.batch_invariant.CLASSES`).

The receipt is a cuDNN receipt, ``rmsnorm-cudnn-<dtype>-h<hidden>-<digest>``. The digest covers the frontend's class
name (``rmsnorm.bi.v1[<dtype>,H=,V=,L=]``: the granule ``V`` and the lane count ``L`` of the sum of squares follow from
the hidden size and the input dtype), the numerical note and the engine, and the cuDNN Frontend and CuTe DSL versions,
as for the cuDNN GEMM classes. The weight dtype is widened exactly and the output is the FP32 result rounded to its
dtype; the batch and the placement are not dimensions."""

from __future__ import annotations

from typing import Any, Dict, Union

import torch

_DTYPES = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
}


def _rmsnorm_fingerprint(hidden: int, dtype: Union[torch.dtype, str]) -> str:
    import hashlib

    from .. import _dist_version
    from ...norm.batch_invariant import _ENGINE, _TAGS, _frontend, class_name

    dtype = _DTYPES.get(dtype, dtype) if isinstance(dtype, str) else dtype
    name = class_name(int(hidden), dtype)
    ident = "|".join(
        (
            name,
            "BATCH_INVARIANT",
            _ENGINE,
            f"cudnn-frontend {_frontend().cudnn.__version__}",
            f"nvidia-cutlass-dsl {_dist_version('nvidia-cutlass-dsl')}",
        )
    )
    digest = hashlib.sha256(ident.encode()).hexdigest()[:16]
    return f"rmsnorm-cudnn-{_TAGS[dtype]}-h{int(hidden)}-{digest}"


def register(classes: Dict[str, Any], class_info: Any) -> None:
    """Add the RMSNorm class to the mode's registry (called by ``flashinfer.batch_invariant`` at import): the hidden
    size and the input dtype are the dimensions."""
    classes["rmsnorm"] = class_info(
        "rmsnorm.bi", ("hidden", "dtype"), _rmsnorm_fingerprint
    )
