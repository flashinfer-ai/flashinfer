# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Rubin route staging with the existing launch-binding control."""

import os
from typing import TYPE_CHECKING, Optional

from ..routing_staging import stage_routes as _stage_routes

if TYPE_CHECKING:
    from .....tensors import EplbRouting, MoEEpTensors


def _use_tvm_ffi() -> bool:
    return os.environ.get("FLASHINFER_SM107_PREP_TVM_FFI", "1") != "0"


def stage_packed_inputs(
    t: "MoEEpTensors",
    workspace,
    *,
    scale_cols: int,
    eplb_routing: Optional["EplbRouting"] = None,
) -> bool:
    from ..routing_staging import stage_packed_inputs as _stage_packed_inputs

    return _stage_packed_inputs(
        t,
        workspace,
        scale_cols=scale_cols,
        use_tvm_ffi=_use_tvm_ffi(),
        zero_masked_scores=False,
        eplb_routing=eplb_routing,
    )


def stage_routes(
    ids,
    scores,
    ids_out,
    scores_out,
    *,
    workspace,
    eplb_routing: Optional["EplbRouting"] = None,
) -> None:
    _stage_routes(
        ids,
        scores,
        ids_out,
        scores_out,
        workspace=workspace,
        use_tvm_ffi=_use_tvm_ffi(),
        zero_masked_scores=False,
        eplb_routing=eplb_routing,
    )
