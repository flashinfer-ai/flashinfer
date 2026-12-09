# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Explicit SM12x NVFP4 FC2/shared-add/TP2/TP4 PCIe fusion APIs."""

from .api import (
    create_fc2_ar_fusion_workspace,
    prepare_fc2_ar_fusion,
    route_fc2_ar_fusion,
    select_fc2_ar_fusion_tactic,
    fc2_ar_fusion,
    tune_fc2_ar_fusion,
)

__all__ = [
    "create_fc2_ar_fusion_workspace",
    "prepare_fc2_ar_fusion",
    "route_fc2_ar_fusion",
    "select_fc2_ar_fusion_tactic",
    "fc2_ar_fusion",
    "tune_fc2_ar_fusion",
]
