# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Previous import path of the fused staging launcher.

The launcher is in ``flashinfer.moe_ep.backends.mega.kernel.quant_stage``. The
names below are the same objects, so both paths use one compile cache and one
live-count memo.
"""

from flashinfer.moe_ep.backends.mega.kernel.quant_stage import (
    forget_staged_tokens,
    fused_quant_stage,
    fused_quant_stage_supported,
    note_staged_tokens,
    staged_tokens,
)

__all__ = [
    "forget_staged_tokens",
    "fused_quant_stage",
    "fused_quant_stage_supported",
    "note_staged_tokens",
    "staged_tokens",
]
