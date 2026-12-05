# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The W4A16 batch-invariant MoE backend of the unified MoE layer (``BatchInvariantW4A16Config`` ->
``BatchInvariantW4A16Runner``): the classes ``moe.w4a16.<act>`` (MXFP4 expert weights x bf16 activations) on SM100 /
SM103 / SM107.

The class is the bf16 class on the decoded weights (:mod:`.spec_w4a16`), so the runner is the bf16 runner
(:class:`.runner.BatchInvariantMoeRunner`: bf16 activations, every routing input mode, every typed activation, the
expert-parallel shard as dropped slots, the unfinalized triple) with the MXFP4 weight view and the W4A16 op; its tactics
are the W4A16 swapped records (the token tile by the rows per expert first, :func:`.api_w4a16._swapped_default`). Its bits
are the bf16 backend's on ``MoEWeightsW4A16.dequantize()`` for every tactic.
"""

from __future__ import annotations

from typing import List

import torch

from ...batch_invariant.support import unsupported
from ..api import QuantFormat
from .runner import BatchInvariantMoeRunner
from .spec_w4a16 import CLASS, K_ALIGN


class BatchInvariantW4A16Runner(BatchInvariantMoeRunner):
    """The unified layer's runner for the batch-invariant W4A16 MoE classes."""

    backend_key = "batch_invariant_w4a16"
    supported_quant_variants = ((QuantFormat.MXFP4, QuantFormat.BF16),)

    CLASS = CLASS
    # H and I in whole 128-element decode stages (the hidden rows' rule of the pack and the intermediate size's)
    ROW_ALIGN = K_ALIGN
    ROW_RULE = "a positive multiple of 128 (whole 128-element decode stages of the MXFP4 weight)"
    TACTIC_TAG = "moe.w4a16-v2"  # v2: the W4A16 swapped records at every token count (the wide token tiles)
    N_WEIGHT_TENSORS = 4

    def _check_support_extra(self) -> None:
        """bf16 activations carry no scale, and the weight scales are the checkpoint's row-major bytes: the two flags
        that name other layouts are refused rather than ignored."""
        quant = self.config.quant
        if quant.per_token_scale:
            raise unsupported(
                self.CLASS,
                "QuantConfig(per_token_scale=True)",
                "no activation scale (bf16 activations)",
            )
        if quant.swizzled_scale_factors is True:
            raise unsupported(
                self.CLASS,
                "QuantConfig(swizzled_scale_factors=True)",
                "the row-major UE8M0 weight scales of prepare_weights / prepare_quantized_weights (the flag unset or False)",
            )

    def _weights_from_view(self, view):
        from .api_w4a16 import MoEWeightsW4A16

        return MoEWeightsW4A16.from_view(view)

    def _weight_tensors(self, w) -> List[torch.Tensor]:
        return [w.w1i, w.s1t, w.w2, w.s2t]

    def _weights_from_tensors(self, a, tensors: List[torch.Tensor]):
        from .api_w4a16 import MoEWeightsW4A16

        w1i, s1t, w2, s2t = tensors
        return MoEWeightsW4A16(w1i, s1t, w2, s2t, a.gated, a.act, a.params)

    def _ranked(self, T: int):
        """The W4A16 swapped records of both GEMMs: the default token tile for the rows per expert (of the global routing),
        then its neighbours (any record gives the same bits)."""
        from .blocks.swap_w4a16 import (
            W4A16_DEFAULT_TILES,
            default_token_tile,
            w4a16_knobs,
        )
        from .schedule import rows_per_expert

        cfg = self.config
        tiles = W4A16_DEFAULT_TILES
        rows = rows_per_expert(T, cfg.routing.top_k, cfg.routing.num_experts)
        first = tiles.index(default_token_tile(rows))
        order = sorted(range(len(tiles)), key=lambda i: abs(i - first))[:3]
        recs = [w4a16_knobs(tiles[i]) for i in order]
        return recs, recs

    def _launch(self, x, ids, wts, w, out, c1, c2, plan, inputs):
        from .api_w4a16 import fused_moe_w4a16

        if not self.config.finalize.do_finalize:
            _, im = fused_moe_w4a16(
                x,
                ids,
                wts,
                w,
                out=out,
                config1=c1,
                config2=c2,
                plan=plan,
                return_intermediates=True,
                finalize=False,
            )
            weights_dtype = getattr(inputs, "weights_dtype", torch.float32)
            return [im["y"], wts.to(weights_dtype), im["dest"].reshape(-1)]
        fused_moe_w4a16(
            x,
            ids,
            wts,
            w,
            out=out,
            config1=c1,
            config2=c2,
            plan=plan,
            w_round=getattr(inputs, "w_round", False),
        )
        return out
