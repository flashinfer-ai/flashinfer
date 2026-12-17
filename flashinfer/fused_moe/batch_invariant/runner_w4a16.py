# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The W4A16 batch-invariant MoE backend of the unified MoE layer (``BatchInvariantW4A16Config`` ->
``BatchInvariantW4A16Runner``): the classes ``moe.w4a16.<act>`` (MXFP4 expert weights x bf16 activations) on SM100 /
SM103 / SM107.

The class is the bf16 class on the decoded weights (:mod:`.spec_w4a16`), so the runner is the bf16 runner
(:class:`.runner.BatchInvariantBf16Runner`: bf16 activations, every routing input mode, every typed activation, the
expert-parallel shard as dropped slots, the unfinalized triple) with the MXFP4 weight view and the W4A16 op; its tactics
are the W4A16 swapped records (the token tile by the rows per expert first, :func:`.api_w4a16._swapped_default`). Its bits
are the bf16 backend's on ``MoEWeightsW4A16.dequantize()`` for every tactic.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch

from ...batch_invariant.support import LazyNames, unsupported
from ..api import QuantFormat
from .runner import BatchInvariantBf16Runner
from .spec_w4a16 import CLASS, K_ALIGN


def _load_names() -> Dict[str, Any]:
    from .api import keep_weights, kept_weights
    from .api_w4a16 import MoEWeightsW4A16, _fused_moe_w4a16_run, check_weights
    from .blocks.swap_w4a16 import (
        W4A16_DEFAULT_TILES,
        default_token_tile,
        w4a16_knobs,
    )
    from .schedule import rows_per_expert

    return dict(
        MoEWeightsW4A16=MoEWeightsW4A16,
        check_weights=check_weights,
        keep_weights=keep_weights,
        kept_weights=kept_weights,
        fused_moe_w4a16_run=_fused_moe_w4a16_run,
        W4A16_DEFAULT_TILES=W4A16_DEFAULT_TILES,
        default_token_tile=default_token_tile,
        w4a16_knobs=w4a16_knobs,
        rows_per_expert=rows_per_expert,
    )


_names = LazyNames(_load_names)


class BatchInvariantW4A16Runner(BatchInvariantBf16Runner):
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

    def _act_tensors(self, act) -> List[torch.Tensor]:
        """The bf16 rows, refused at a storage offset that is not a multiple of 16 bytes (the gather's vector loads), as
        ``fused_moe_w4a16`` refuses them (the mxfp8 and fp4 runners' rule)."""
        xs = super()._act_tensors(act)
        if xs[0].data_ptr() % 16:
            raise unsupported(
                self.CLASS,
                "hidden_states_q at a storage offset that is not a multiple of 16 bytes",
                "16-byte aligned rows (the gather's vector loads)",
            )
        return xs

    def _read_weights(self, view):
        w, ticket = _names.kept_weights(view, CLASS)
        if w is not None:
            return w, None
        w = _names.MoEWeightsW4A16.from_view(view)

        def pending() -> None:
            _names.check_weights(w)
            _names.keep_weights(view, ticket, CLASS, w)

        return w, pending

    def _weight_tensors(self, w) -> List[torch.Tensor]:
        return [w.w1i, w.s1t, w.w2, w.s2t]

    def _weights_from_tensors(self, a, tensors: List[torch.Tensor]):
        w1i, s1t, w2, s2t = tensors
        return _names.MoEWeightsW4A16(w1i, s1t, w2, s2t, a.gated, a.act, a.params)

    def _ranked(self, T: int, H: Optional[int] = None):
        """The W4A16 swapped records of both GEMMs: the default token tile for the rows per expert (of the global routing),
        then its neighbours (any record gives the same bits). ``H`` does not enter: the records follow the rows alone."""
        cfg = self.config
        tiles = _names.W4A16_DEFAULT_TILES
        rows = _names.rows_per_expert(T, cfg.routing.top_k, cfg.routing.num_experts)
        first = tiles.index(_names.default_token_tile(rows))
        order = sorted(range(len(tiles)), key=lambda i: abs(i - first))[:3]
        recs = [_names.w4a16_knobs(tiles[i]) for i in order]
        return recs, recs

    def _launch(self, x, ids, wts, w, out, c1, c2, plan, inputs):
        """The op on the validated pack (:meth:`.runner.BatchInvariantMoeRunnerBase._launch`'s, with the W4A16 op)."""
        T, H = x.shape
        k, E, I = ids.shape[1], w.num_experts, w.intermediate_size
        if not self.config.finalize.do_finalize:
            _, im = _names.fused_moe_w4a16_run(
                x, ids, wts, w, out, c1, c2, T, H, k, E, I,
                plan=plan, return_intermediates=True, finalize=False,
            )  # fmt: skip
            weights_dtype = getattr(inputs, "weights_dtype", torch.float32)
            return [im["y"], wts.to(weights_dtype), im["dest"].reshape(-1)]
        _names.fused_moe_w4a16_run(
            x, ids, wts, w, out, c1, c2, T, H, k, E, I,
            plan=plan, w_round=getattr(inputs, "w_round", False),
        )  # fmt: skip
        return out
