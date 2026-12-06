# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The DeepSeekFp8 x DeepSeekFp8 pair of the batch-invariant fp8-block MoE backend of the unified MoE layer
(``BatchInvariantFp8BlockConfig`` under ``QuantConfig(DeepSeekFp8, DeepSeekFp8)`` -> ``BatchInvariantFp8BlockRunner`` ->
``BatchInvariantDeepSeekFp8Runner``, the pair's runner): the DeepSeek-style block-scale classes ``moe.e4m3bs.<act>`` (128-wide
blocks) and ``moe.e4m3bs32.<act>`` (32-wide) on SM100 / SM103 / SM107.

The surface is TRTLLM-Gen's block-fp8 one under the DeepSeek pair: e4m3 activations with their fp32 block scales
(``hidden_states_scale [H / block, T]``, the one layout ``TrtllmFp8BlockConfig.prepare_activations`` hands them in, taken as
given and never transposed; rows and scales 16-byte aligned) or the raw bf16 rows with no scale (the class quantizes them: in
one launch with its permutation plan for a small pre-routed pack, else by the standalone quantizer launch), the weights prepared from the experts per block (or FlashInfer's DeepSeek weight
view taken as given), every routing input mode and every typed activation of the layer through the shared flow of
:class:`.runner.BatchInvariantMoeRunnerBase` (the pack, the fused route + plan launch, the launch). The class is the prepared
weights' block size, read off the view at the pack and off the packed weights at the launch (a property of the call,
never of the runner); the view names its pair (``quant``) and a view without it is declined by the layer's candidate
filter. The tactics handed to the autotuner are the ranked block-scale record pairs in the dispatcher's requantization
spelling; a tactic of either spelling replays (any tactic gives the same bits on every pack form); the combine is the slot-order fp32 fold (``do_finalize=True`` only); an
unsupported configuration raises :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError` instead of falling back.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch

from ...batch_invariant.support import LazyNames, unsupported
from ..api import MoEActivationPack, MoEWeightPack
from .runner import (
    _TACTIC_FIELDS,
    PICKS_MAX,
    _configs_from_tactic,
    _tactic,
    pick_generation,
)
from .runner_fp8_block import PAIR_DEEPSEEK_FP8, BatchInvariantFp8BlockRunner
from .spec_fp8bs import BLOCK as QBLOCK
from .spec_fp8bs import CLASS, CLASS_OF, MOE_FP8BS_ARCHS, VIEW_PAIR


def _load_names() -> Dict[str, Any]:
    from .api import keep_weights, kept_weights
    from .api_fp8bs import (
        MoEWeightsE4M3BS,
        _fused_moe_fp8bs_run,
        _gather_form,
        _quantize_rows,
        check_aligned,
        check_shape_fp8bs,
        check_weights,
        scale_mn_view,
    )
    from .blocks.epilogue_fp8bs import GEMM2_CHAIN
    from .schedule import TOP_K, active_experts, rows_per_expert, tuned_head
    from .schedule_fp8bs import (
        can_implement_grouped_fp8bs,
        can_implement_swapped_fp8bs,
        fused_quant_default,
        gemm1_chain,
        rank_grouped_fp8bs,
    )

    return dict(
        MoEWeightsE4M3BS=MoEWeightsE4M3BS,
        can_implement_grouped_fp8bs=can_implement_grouped_fp8bs,
        can_implement_swapped_fp8bs=can_implement_swapped_fp8bs,
        check_aligned=check_aligned,
        check_shape_fp8bs=check_shape_fp8bs,
        check_weights=check_weights,
        keep_weights=keep_weights,
        kept_weights=kept_weights,
        fused_moe_fp8bs_run=_fused_moe_fp8bs_run,
        gather_form=_gather_form,
        quantize_rows=_quantize_rows,
        scale_mn_view=scale_mn_view,
        GEMM2_CHAIN=GEMM2_CHAIN,
        TOP_K=TOP_K,
        active_experts=active_experts,
        rows_per_expert=rows_per_expert,
        tuned_head=tuned_head,
        fused_quant_default=fused_quant_default,
        gemm1_chain=gemm1_chain,
        rank_grouped_fp8bs=rank_grouped_fp8bs,
    )


_names = LazyNames(_load_names)

#: Positions of the packed inputs: the e4m3 activations, their block scales, the expert ids, the routing weights, the two
#: quantized weights with their block scales and the output.
_X, _SX, _IDS, _W, _W1, _W1SF, _W2, _W2SF, _OUT = range(9)


def _tactic_bs(c1, c2, fused: bool) -> tuple:
    """A pair of records (each with its swapped flag: the grouped or the swapped body) and the requantization spelling as a flat
    tuple of scalars (the autotuner's cache round-trips every knob the records carry; the swizzle and the grid are the class's
    constants)."""
    return _tactic(c1, c2) + (int(bool(fused)),)


def _configs_from_tactic_bs(t: tuple):
    """The two records and the requantization spelling of a tactic; a tuple of another length (another class's encoding in
    the autotuner's cache) or a spelling that is not 0 / 1 is refused."""
    n = 2 * _TACTIC_FIELDS
    if len(t) != n + 1:
        raise ValueError(
            f"{CLASS}: a tactic of {len(t)} scalars; the pair's tactics carry {n + 1} (two records and the requantization "
            "spelling)"
        )
    if t[n] not in (0, 1):
        raise ValueError(
            f"{CLASS}: a tactic whose requantization spelling is {t[n]!r}; the pair's tactics carry 0 or 1"
        )
    c1, c2 = _configs_from_tactic(tuple(t[:n]))
    return c1, c2, bool(t[n])


class BatchInvariantDeepSeekFp8Runner(BatchInvariantFp8BlockRunner):
    """The fp8-block backend's runner for the DeepSeekFp8 x DeepSeekFp8 pair: the batch-invariant block-scale fp8 MoE
    classes. The runner keeps no per-call state: the class of a call is its packed weights' block size (read off their scale
    shapes) and the requantization spelling travels with the records, so one runner serves packs of both block sizes in any
    order and from several threads. Its memos (the dispatcher's picks, the fitted tactics) hold functions of their keys."""

    supported_quant_variants = (PAIR_DEEPSEEK_FP8,)

    CLASS = CLASS
    ARCHS = MOE_FP8BS_ARCHS
    X_DTYPE = torch.float8_e4m3fn
    ROW_ALIGN = QBLOCK
    X_RULE = "an e4m3 [num_tokens, hidden_size] with its fp32 block scales (the DeepSeek pair)"
    ROW_RULE = f"a positive multiple of {QBLOCK} (whole smem stages of scale blocks of the intermediate and of both weights)"
    SCALE_RULE = (
        f"the fp32 block scales [hidden_size / {QBLOCK}, num_tokens] of the activations (/ 32 for the 32-wide class): the "
        "DeepSeek layout, taken as given"
    )
    TACTIC_TAG = (
        CLASS + "-v1"
    )  # the block's class joins the cache key with the inputs (`_input_cache_key_extras`)
    N_ACT_TENSORS = 2
    N_WEIGHT_TENSORS = 4

    def __init__(self, config, device) -> None:
        super().__init__(config, device)
        # a tactic's records and spelling fitted to a (hidden size, block): each entry a function of its key alone; the
        # picks (`_picks`) are keyed by (pick generation, token count, hidden size, block) likewise
        self._fits: Dict[tuple, tuple] = {}

    # ---- support ---------------------------------------------------------------------------------------------------
    def _check_support(self) -> None:
        # the pack's layout flag first (a rule of the configuration alone, before the device is consulted): the fp32 block
        # scales have one layout, so the flag names a layout the class does not take
        if self.config.quant.swizzled_scale_factors is True:
            raise unsupported(
                self.CLASS,
                "QuantConfig(swizzled_scale_factors=True)",
                "the [hidden_size / block, num_tokens] fp32 block scales of the DeepSeek pair (swizzled_scale_factors "
                "unset or False)",
            )
        super()._check_support()

    # ---- inputs ----------------------------------------------------------------------------------------------------
    def accepts(self, act: MoEActivationPack, weights: MoEWeightPack) -> bool:
        """The layer's candidate filter: the shared rule (a view under the backend's key, the input geometry) and the view
        naming this pair (``prepare_weights`` / ``from_trtllm_view`` write ``quant``); a view without the key or of another
        pair is declined, never read as this pair's (the runner driven directly refuses it in ``pack_inputs``, naming the
        key)."""
        if not super().accepts(act, weights):
            return False
        return weights.get_view(self.backend_key).get("quant") == VIEW_PAIR

    def _accepts_shape(self, act: MoEActivationPack) -> bool:
        x = act.hidden_states_q
        return (
            x.ndim == 2
            and x.shape[1] % QBLOCK == 0
            and (
                (x.dtype == torch.float8_e4m3fn and act.hidden_states_scale is not None)
                or (x.dtype == torch.bfloat16 and act.hidden_states_scale is None)
            )
        )

    def _act_tensors_of(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> Tuple[List[torch.Tensor], Any, Any]:
        # the class is the prepared weights' block size: the activation scales are checked against it
        w, pending = self._read_weights(weights.get_view(self.backend_key))
        return self._act_tensors(act, w.block), w, pending

    def _act_tensors(
        self, act: MoEActivationPack, block: int = QBLOCK
    ) -> List[torch.Tensor]:
        """The pair's activation pack at the weights' ``block``: the e4m3 rows and their fp32 block scales in the kernel's
        ``[H / block, T]`` layout (the DeepSeek layout, taken as given: a ``[T, H / block]`` or any other shape is refused,
        never transposed; a strided tensor of the layout is copied once, a placement; the empty pack takes any empty scale
        tensor), both 16-byte aligned, and the class's shape rule on the configuration at this hidden size; or the raw bf16
        rows with no scale (the class quantizes them, with its permutation plan in one launch where the plan is the op's own
        and small: the pack contract's raw-bf16 encoding of a DeepSeek fp8 backend that quantizes internally), packed with
        an empty scale."""
        check_aligned, check_shape_fp8bs, scale_mn_view = (
            _names.check_aligned,
            _names.check_shape_fp8bs,
            _names.scale_mn_view,
        )
        x = act.hidden_states_q
        if x.ndim != 2 or x.dtype not in (self.X_DTYPE, torch.bfloat16):
            raise unsupported(
                self.CLASS,
                f"hidden_states_q {x.dtype} of rank {x.ndim}",
                self.X_RULE + ", or the bf16 rows with no scale",
            )
        T, H = x.shape
        if H % QBLOCK:
            raise unsupported(self.CLASS, f"hidden size {H}", self.ROW_RULE)
        cfg = self.config
        check_shape_fp8bs(
            H,
            cfg.experts.intermediate_size,
            cfg.routing.num_experts,
            cfg.routing.top_k,
            block,
        )
        x = x.contiguous()
        if x.dtype == torch.bfloat16:
            if act.hidden_states_scale is not None:
                raise unsupported(
                    self.CLASS,
                    "bf16 hidden_states_q with a hidden_states_scale",
                    "bf16 rows with no scale (the class quantizes them), or the e4m3 pair",
                )
            check_aligned(block, x, None)
            return [x, x.new_empty(0, dtype=torch.float32)]
        if act.hidden_states_scale is None:
            raise unsupported(self.CLASS, "no hidden_states_scale", self.SCALE_RULE)
        sx = (
            scale_mn_view(
                act.hidden_states_scale,
                H // block,
                T,
                "hidden_states_scale",
                block,
            )
            .t()
            .contiguous()
        )
        check_aligned(block, x, sx)
        return [x, sx]

    # ---- the weight view -------------------------------------------------------------------------------------------
    def _read_weights(self, view):
        w, ticket = _names.kept_weights(view, CLASS)
        if w is not None:
            return w, None
        w = _names.MoEWeightsE4M3BS.from_view(view)

        def pending() -> None:
            _names.check_weights(w)
            _names.keep_weights(view, ticket, CLASS, w)

        return w, pending

    def _weight_tensors(self, w) -> List[torch.Tensor]:
        return [w.w1, w.w1_sf, w.w2, w.w2_sf]

    def _weights_from_tensors(self, a, tensors: List[torch.Tensor]):
        w1, w1_sf, w2, w2_sf = tensors
        MoEWeightsE4M3BS = _names.MoEWeightsE4M3BS
        return MoEWeightsE4M3BS(
            w1,
            w1_sf,
            w2,
            w2_sf,
            a.gated,
            a.act,
            a.params,
            MoEWeightsE4M3BS.block_of(w1, w1_sf),
        )

    @staticmethod
    def _block_of(inputs: List[torch.Tensor]) -> int:
        """The class of packed inputs: the block size their weight scales tile."""
        return _names.MoEWeightsE4M3BS.block_of(inputs[_W1], inputs[_W1SF])

    # ---- tactics ---------------------------------------------------------------------------------------------------
    def _ranked_bs(
        self, T: int, H: int, block: int, fused: Optional[bool] = None
    ) -> Tuple[list, list]:
        """The ranked records of both GEMMs over both record spaces at ``T`` tokens of hidden size ``H`` in the class of
        ``block`` for the requantization spelling ``fused`` (the default spelling's at this token count when None), memoised
        (`schedule_fp8bs.rank_grouped_fp8bs`)."""
        cfg = self.config
        E, k, I = (
            cfg.routing.num_experts,
            cfg.routing.top_k,
            cfg.experts.intermediate_size,
        )
        if fused is None:
            fused = self._fused_default(T, block)
        rows, n_act = _names.rows_per_expert(T, k, E), _names.active_experts(T, k, E)
        a = self._activation()
        sm_count, family = self._part if self._part is not None else (None, None)
        n1 = 2 * I if a.gated else I
        return (
            _names.rank_grouped_fp8bs(
                rows,
                n1,
                H,
                E,
                _names.gemm1_chain(a.act, a.params, a.gated, fused),
                sm_count,
                family,
                _names.TOP_K,
                n_active=n_act,
                block=block,
            ),
            _names.rank_grouped_fp8bs(
                rows,
                H,
                I,
                E,
                _names.GEMM2_CHAIN,
                sm_count,
                family,
                _names.TOP_K,
                n_active=n_act,
                block=block,
            ),
        )

    def _fused_default(self, T: int, block: int) -> bool:
        cfg = self.config
        return _names.fused_quant_default(
            T,
            cfg.routing.top_k,
            cfg.routing.num_experts,
            block,
            gated=self._activation().gated,
        )

    def _default(self, T: int, H: int, block: int = QBLOCK):
        """``(c1, c2, fused)``: the dispatcher's records and spelling at ``T`` tokens of hidden size ``H`` in the class of
        ``block``, memoised per (pick generation, token count, hidden size, block): a forward ranks nothing after the
        first at its shape and class, and a clear of the rankings retires the entries by their key."""
        key = (pick_generation(), T, H, block)
        p = self._picks.get(key)
        if p is None:
            fused = self._fused_default(T, block)
            r1, r2 = self._ranked_bs(T, H, block, fused)
            p = (r1[0], r2[0], fused)
            # no lock: an entry is a function of its key, so a clear racing another thread's read or insert only costs
            # that thread the recomputation
            if (
                pick_generation() == key[0]
            ):  # the rankings were not cleared while they were read
                if len(self._picks) >= PICKS_MAX:
                    self._picks.clear()
                self._picks[key] = p
        return p

    def _fit(self, tactic: tuple, T: int, H: int, block: int):
        """``(c1, c2, fused)`` of a tactic on a pack of the class of ``block``. The spelling and the records are placements,
        and the layer keys a winner by its token bucket and routing mode, so a winner tuned on a pack of the other block
        size replays here: with the standalone requantization where the class has no fused pass, and with the dispatcher's
        record where the class does not implement the tactic's."""
        key = (tactic, H, block)
        fit = self._fits.get(key)
        if fit is None:
            c1, c2, fused = _configs_from_tactic_bs(tactic)
            fused = fused and block == QBLOCK
            cfg, a = self.config, self._activation()
            E, I = cfg.routing.num_experts, cfg.experts.intermediate_size

            def implemented(c, N, K, chain) -> bool:
                accepts = (
                    _names.can_implement_swapped_fp8bs
                    if c.swap_ab
                    else _names.can_implement_grouped_fp8bs
                )
                return accepts(c, N, K, E, chain, None, block)

            n1 = 2 * I if a.gated else I
            fit = (
                c1
                if implemented(
                    c1, n1, H, _names.gemm1_chain(a.act, a.params, a.gated, fused)
                )
                else None,
                c2 if implemented(c2, H, I, _names.GEMM2_CHAIN) else None,
                fused,
            )
            # no lock: an entry is a function of its key, so a clear racing another thread's read or insert only costs
            # that thread the recomputation
            if len(self._fits) >= PICKS_MAX:
                self._fits.clear()
            self._fits[key] = fit
        c1, c2, fused = fit
        if c1 is None or c2 is None:
            r1, r2 = self._ranked_bs(T, H, block, fused)
            c1 = r1[0] if c1 is None else c1
            c2 = r2[0] if c2 is None else c2
        return c1, c2, fused

    def _tactics(self, T: int, H: int, block: int) -> List[Any]:
        """The tactics handed to the autotuner at ``T`` tokens of hidden size ``H`` in the class of ``block``: the ranked
        record pairs of both requantization spellings at the 128-wide class, the dispatcher's spelling first (the
        standalone pass alone at the 32-wide class), GEMM2's records those of its best-ranked compiled objects
        (``schedule.tuned_head``), the dispatcher's pick first. A record left out stays a tactic the runner replays
        (`_fit`): it is not handed to the autotuner."""
        default = self._fused_default(T, block)
        out: List[Any] = []
        for fused in (default, not default) if block == QBLOCK else (False,):
            r1, r2 = self._ranked_bs(T, H, block, fused)
            out += [
                _tactic_bs(c1, c2, fused) for c1 in r1 for c2 in _names.tuned_head(r2)
            ]
        return out

    def get_valid_tactics(self, inputs: List[torch.Tensor], profile) -> List[Any]:
        """The tactics of the packed inputs' token count, hidden size and class (:meth:`_tactics`)."""
        self._require_built()
        return self._tactics(
            int(inputs[_X].shape[0]), int(inputs[_X].shape[1]), self._block_of(inputs)
        )

    def _input_cache_key_extras(self, inputs: List[torch.Tensor]) -> tuple:
        # the class of these inputs: a winner is tuned and stored per block size
        return (CLASS_OF[self._block_of(inputs)] + "-v1",)

    # ---- launch ----------------------------------------------------------------------------------------------------
    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        """The op's launch on the packed inputs: the class, the records and the spelling are this call's own (the packed
        weights' block, the dispatcher's pick or the tactic fitted to that class). The pack validated every operand and the
        records are the class's, so the launch runs on them directly (one validation per call): the bf16 rows are
        quantized by the class first (with the plan in one launch when the plan is the op's)."""
        self._require_built()
        xq, sx, ids, out = inputs[_X], inputs[_SX], inputs[_IDS], inputs[_OUT]
        # the pack's checked weights object (a plain list: rebuilt from the packed tensors)
        w = getattr(inputs, "weights", None)
        if w is None:
            w = self._weights_from_tensors(self._activation(), inputs[_W1:_OUT])
        T, H = int(xq.shape[0]), int(xq.shape[1])
        if tactic == -1 or tactic is None:
            c1, c2, fused = self._default(T, H, w.block)
        else:
            c1, c2, fused = self._fit(tuple(tactic), T, H, w.block)
        if T == 0:
            return out  # the empty output: no plan, no quantizer, no kernel
        plan = tuple(inputs[_OUT + 1 :]) or None
        if xq.dtype == torch.bfloat16:
            xq, sx, plan = _names.quantize_rows(xq, ids, w, plan)
        _names.fused_moe_fp8bs_run(
            xq, sx, ids, inputs[_W], w, out, c1, c2, fused, _names.gather_form(c1, fused),
            T, H, ids.shape[1], w.num_experts, w.intermediate_size,
            # `pack_inputs` returns the base's list subclass, which carries the packed mode's flag (a plain list: False)
            plan=plan, w_round=getattr(inputs, "w_round", False),
        )  # fmt: skip
        return out


__all__ = ["BatchInvariantDeepSeekFp8Runner"]
