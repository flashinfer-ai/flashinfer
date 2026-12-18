# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The batch-invariant MoE backend of the unified MoE layer (``BatchInvariantBf16Config`` -> ``BatchInvariantMoeRunner``).

The runner serves the bf16 classes on SM100 / SM103 / SM107, one declared chain per typed activation of the layer:
``SwiGLU`` with the default parameters is ``moe.bf16.swiglu``; a ``SwiGLU`` with other ``alpha`` / ``beta`` / ``limit``,
``SwiGLUStep``, ``GeGLU``, ``GeGLUTanh``, ``SiTU`` and ``PowLU`` are the gated chains with their scalars as class parameters;
``ReLU2`` is ``moe.bf16.relu2`` and ``Identity``, ``GELU``, ``ReLU``, ``SiLU`` the other ungated chains (``spec.activation_of``).
It takes every routing input mode: ``FromLogits`` runs the class's own routing kernel
(the declared ``exp``, the strict selection order; the methods ``Default``, ``Renormalize``, ``RenormalizeNaive``,
``Sigmoid``, ``SigmoidRenorm``, ``TopK``, ``Llama4`` at ``top_k = 1``, ``TopKSigmoid`` and ``DeepSeekV3`` with or
without its expert groups; a configuration outside these terms is refused at the from-logits call, not at construction),
``PackedPrecomputed`` / ``UnpackedPrecomputed`` take the caller's expert ids and weights under any ``RoutingConfig`` (the
selection is the caller's); an expert-parallel shard (``ExpertConfig.local_expert_offset`` / ``local_num_experts``) computes the
slots of its local experts and drops the rest (the term ``+0`` in its tokens' folds): a placement of the class on the local
experts, the rank's partial of the dense output. The combine is the slot-order fp32 fold (never an atomic finalize:
``MoEFinalizeConfig.use_fused_finalize`` is ignored); with ``MoEFinalizeConfig(do_finalize=False)`` the combine is left to the caller and the forward returns the
layer's unfinalized triple ``[gemm2_output, expert_weights, expanded_idx_to_permuted_idx]`` -- the per-slot rows, the
weights and the positions exactly as the class's combine would fold them (a placement of the op: the rows are reproducible
intermediates). The tactics are the ranked grouped-GEMM records of the dispatcher (any tactic gives the same bits), and an
unsupported configuration raises :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError` instead of falling back.

The pack / plan / launch flow is :class:`BatchInvariantMoeRunnerBase`'s, shared with the fp8 per-tensor backend
(:mod:`.runner_fp8`): a class runner names its operand format (the activation dtype and 16-byte row alignment), its
weight view and the tensors it packs, the two GEMMs' chains, its support rules beyond the shared ones and the launch of
the fused op.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from ...autotuner import TuningConfig
from ...batch_invariant.support import (
    BatchInvariantUnsupportedError,
    LazyNames,
    check_device,
    unsupported,
)
from ...gemm.batch_invariant.generator import Knobs
from ...gemm.batch_invariant.heuristic import on_rank_cache_clear
from ..api import (
    GELU,
    GeGLU,
    GeGLUTanh,
    Identity,
    MoEActivationPack,
    MoEWeightPack,
    PowLU,
    QuantFormat,
    ReLU,
    ReLU2,
    RoutingInputMode,
    RoutingMethodType,
    SiLU,
    SiTU,
    SwiGLU,
    SwiGLUStep,
)
from ..runners import MoERunner, _validate_logits_inputs, _validate_prerouted_inputs

CLASS = "moe.bf16"
#: The compute capabilities the classes are stated for (the dense GEMM class's parts).
MOE_BF16_ARCHS: Tuple[Tuple[int, int], ...] = ((10, 0), (10, 3), (10, 7))
#: Positions of the packed inputs: the activations, the expert ids, the routing weights, the two weights and the output.
_X, _IDS, _W, _W1, _W2, _OUT = range(6)


def _load_api() -> Dict[str, Any]:
    from .api import (
        MoEWeights,
        _fused_moe_run,
        check_weights,
        keep_weights,
        kept_weights,
        route,
        route_plan,
    )
    from .blocks.epilogue import GroupedChain
    from .blocks.scheduler import MAX_E
    from .route_plan import ROUTE_PLAN_MAX_SLOTS, ROUTE_PLAN_MAX_TOKENS
    from .schedule import (
        TOP_K,
        active_experts,
        rank_grouped,
        rows_per_expert,
        tuned_head,
    )

    return dict(
        MoEWeights=MoEWeights,
        check_weights=check_weights,
        keep_weights=keep_weights,
        kept_weights=kept_weights,
        fused_moe_run=_fused_moe_run,
        route=route,
        route_plan=route_plan,
        GroupedChain=GroupedChain,
        MAX_E=MAX_E,
        ROUTE_PLAN_MAX_SLOTS=ROUTE_PLAN_MAX_SLOTS,
        ROUTE_PLAN_MAX_TOKENS=ROUTE_PLAN_MAX_TOKENS,
        TOP_K=TOP_K,
        active_experts=active_experts,
        rank_grouped=rank_grouped,
        rows_per_expert=rows_per_expert,
        tuned_head=tuned_head,
    )


_api = LazyNames(_load_api)

# the runners' memoised picks follow the dispatcher's rankings: a clear of the rank cache (a device's registered numbers)
# bumps the generation and every runner drops its memo at its next pick. The bump runs after every memo built on the
# rankings is cleared (the schedules register theirs later than this module): a thread that reads the new generation
# reads no ranking from before the clear
_PICK_GENERATION = [0]


def _bump_pick_generation() -> None:
    _PICK_GENERATION[0] += 1


on_rank_cache_clear(_bump_pick_generation, after=True)


def pick_generation() -> int:
    """The generation of the memoised picks (bumped whenever the rankings are cleared)."""
    return _PICK_GENERATION[0]


#: Entries a runner's memo of picks holds before it starts over: a serving process sees many token counts, and a memo
#: with an entry or more per count would grow with them.
PICKS_MAX = 256


def keep_pick(
    memo: Dict[tuple, tuple], key: tuple, value: tuple, gen: Optional[int] = None
) -> tuple:
    """``value`` kept under ``key`` in a runner's memo of picks (and returned); the memo starts over at ``PICKS_MAX``
    entries. ``gen``: the pick generation read before a value derived from the rankings was computed -- when the rankings
    were cleared since (another thread's ``clear_rank_cache()``), the value came from the old ones and is not kept."""
    if gen is not None and gen != _PICK_GENERATION[0]:
        return value
    if len(memo) >= PICKS_MAX:
        memo.clear()
    memo[key] = value
    return value


def _tactic(c1, c2) -> tuple:
    """A pair of records as a flat tuple of scalars (JSON round-trip safe for the autotuner's cache): the tile, the cluster,
    the CTA group, the raster and the swapped flag (the record's body: the grouped or the swapped one) per record."""
    return tuple(
        int(v) if isinstance(v, bool) else v
        for cfg in (c1, c2)
        for v in (
            cfg.mma_tiler_mn[0],
            cfg.mma_tiler_mn[1],
            cfg.cluster_shape_mn[0],
            cfg.cluster_shape_mn[1],
            cfg.use_2cta_instrs,
            cfg.raster_along,
            cfg.swap_ab,
        )
    )


_TACTIC_FIELDS = 7


def _configs_from_tactic(t: tuple):
    def one(v):
        return Knobs(
            (int(v[0]), int(v[1])),
            (int(v[2]), int(v[3])),
            bool(v[4]),
            True,
            str(v[5]),
            1,
            swap_ab=bool(v[6]),
        )

    return one(t[:_TACTIC_FIELDS]), one(t[_TACTIC_FIELDS : 2 * _TACTIC_FIELDS])


def routing_term(routing: Any, cls: str) -> Tuple[Optional[Any], bool]:
    """The routing term of a ``RoutingConfig`` for a class runner of this module: the method of ``METHOD_OF_FLASHINFER`` (``None``
    for a method this module has no term for: the pre-routed modes never consult it, the logits mode refuses it at the call)
    with DeepSeekV3's expert groups attached (``with_groups``: the group-limited selection is a term of that method, its shape
    rule here) and the Llama4 top-1 rule; the flag: expert groups given with another method (no meaning in this module; the
    logits mode refuses them at the call). ``cls``: the class name of the errors. Every class runner derives its term here."""
    from .spec import METHOD_OF_FLASHINFER, group_shape_error

    if routing.method not in METHOD_OF_FLASHINFER:
        # the pre-routed modes never consult the method; the logits mode does (pack_inputs raises there too)
        return None, False
    else:
        method = METHOD_OF_FLASHINFER[routing.method]
        grouped_other = False
        grouped = (routing.n_group or 0) > 1 or (routing.topk_group or 0) > 1
        if grouped and routing.method is RoutingMethodType.DeepSeekV3:
            # the group-limited selection: a term of the class with the groups as parameters (its shape rule here;
            # the pre-routed modes never consult it)
            n_group, topk_group = (
                int(routing.n_group or 0),
                int(routing.topk_group or 0),
            )
            E = routing.num_experts
            rule = group_shape_error(E, routing.top_k, n_group, topk_group)
            if rule is not None:
                raise unsupported(
                    cls,
                    f"n_group {n_group}, topk_group {topk_group} over {E} experts for top_k {routing.top_k}",
                    rule,
                )
            method = method.with_groups(n_group, topk_group)
        elif grouped:
            grouped_other = True
        if routing.method is RoutingMethodType.Llama4 and routing.top_k != 1:
            raise unsupported(
                cls,
                f"Llama4 routing with top_k {routing.top_k}",
                "top_k = 1 (the method is the top-1 of the logits with its sigmoid as the weight; TopKSigmoid for other k)",
            )
    return method, grouped_other


def _tensor_byte_span(t: torch.Tensor) -> Tuple[int, int]:
    """Return ``(start_byte, end_byte)`` spanned by non-empty ``t`` in storage."""
    elem = t.element_size()
    if t.is_contiguous():
        start = t.data_ptr()
        return start, start + t.numel() * elem
    min_off = 0
    max_off = 0
    for size, stride in zip(t.shape, t.stride(), strict=True):
        span = (size - 1) * stride
        if span < 0:
            min_off += span
        else:
            max_off += span
    base = t.data_ptr()
    return base + min_off * elem, base + (max_off + 1) * elem


def _iter_pack_input_tensors(act: MoEActivationPack):
    for val in (
        act.hidden_states_q,
        act.hidden_states_scale,
        act.topk_ids,
        act.topk_weights,
        act.per_token_scale,
        act.routing_logits,
        act.routing_bias,
    ):
        if isinstance(val, torch.Tensor):
            yield val
        elif isinstance(val, (tuple, list)):
            for sub in val:
                if isinstance(sub, torch.Tensor):
                    yield sub


def _resolve_output_buffer(
    act: MoEActivationPack,
    num_tokens: int,
    hidden_size: int,
    device: torch.device,
    do_finalize: bool,
    runner_name: str,
) -> torch.Tensor:
    """Validate and return ``act.output`` when ``do_finalize`` is True, else allocate."""
    out = act.output if do_finalize else None
    if out is None:
        return torch.empty(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
    if out.dtype != torch.bfloat16:
        raise ValueError(f"{runner_name}: act.output must be bfloat16, got {out.dtype}")
    if out.device != device:
        raise ValueError(
            f"{runner_name}: act.output must be on {device}, got {out.device}"
        )
    if tuple(out.shape) != (num_tokens, hidden_size):
        raise ValueError(
            f"{runner_name}: act.output must have shape ({num_tokens}, {hidden_size}), "
            f"got {tuple(out.shape)}"
        )
    if not out.is_contiguous():
        raise ValueError(f"{runner_name}: act.output must be contiguous")
    if num_tokens > 0:
        if out.data_ptr() % 16 != 0:
            raise ValueError(f"{runner_name}: act.output must be 16-byte aligned")
        out_start = out.data_ptr()
        out_end = out_start + out.numel() * out.element_size()
        for inp in _iter_pack_input_tensors(act):
            if inp.device == out.device and inp.numel() > 0:
                inp_start, inp_end = _tensor_byte_span(inp)
                if out_start < inp_end and inp_start < out_end:
                    raise ValueError(
                        f"{runner_name}: act.output must not overlap activation or routing inputs"
                    )
    return out


class _PackedInputs(list):
    """The packed inputs with the mode's weight dtype attached (the dtype the unfinalized form returns the weights in; the
    autotuner's profiling lists carry no attribute and read as fp32, the class's own weight dtype)."""

    weights_dtype: torch.dtype = torch.float32
    w_round: bool = False  # f32 weights of the packed mode: rounded to bf16 by the combine kernel, not on the host
    weights: Any = None  # the pack's checked weights object (a plain list: rebuilt from the packed tensors)


class BatchInvariantMoeRunnerBase(MoERunner):
    """The unified layer's runner flow of the batch-invariant MoE classes: the support rules, the pack (the activations,
    the routing or the caller's ids and weights, the weight view's tensors, the output, the fused route + plan at small
    token counts), the ranked tactics of the two GEMMs and the launch. A class runner sets the format hooks:

    * ``CLASS`` / ``ARCHS``: the class name of the errors and the parts it is stated for;
    * ``X_DTYPE`` / ``ROW_ALIGN`` / ``X_RULE`` / ``ROW_RULE`` / ``SCALE_RULE``: the activation dtype, the elements per
      16-byte row (the activations' and the intermediate's alignment) and the wording of their refusals;
    * ``TACTIC_TAG``: the class's tag in the autotuner's cache key; ``N_ACT_TENSORS`` / ``_act_tensors``: the activation
      tensors at the head of the pack (one, or a quantized pack with its scales) with their rules; ``N_WEIGHT_TENSORS``:
      the weight view's tensors in the pack (after the activations, the ids and the weights, before the output);
      ``_plan_form``: the fused route + plan launch's form (the block-scaled classes' padded or dual plan);
      ``_plan_in_kernel``: whether the class's GEMM1 builds the plan itself at this token count (the routing alone is
      launched from logits, no plan tensors are packed);
    * ``_check_experts`` / ``_check_support_extra``: the class's rules beyond the shared ones (the expert-parallel shard's
      range or its refusal, the finalize mode);
    * ``_weights_from_view`` / ``_weight_tensors`` / ``_weights_from_tensors``: the weight view as the kernels consume it;
    * ``_chain1`` / ``_chain2``: the two GEMMs' epilogue chains for the dispatcher; ``_launch``: the fused op.
    """

    supported_routing_modes = (
        RoutingInputMode.FromLogits,
        RoutingInputMode.PackedPrecomputed,
        RoutingInputMode.UnpackedPrecomputed,
    )
    supported_output_formats = (QuantFormat.BF16,)
    requires_max_tokens_ceiling = False
    # every typed activation of the layer: a declared chain of the classes each (``spec.activation_of``)
    supported_activation_classes = (
        SwiGLU,
        SwiGLUStep,
        GeGLU,
        GeGLUTanh,
        SiTU,
        PowLU,
        ReLU2,
        Identity,
        GELU,
        ReLU,
        SiLU,
    )

    CLASS: str = CLASS
    ARCHS: Tuple[Tuple[int, int], ...] = MOE_BF16_ARCHS
    X_DTYPE: torch.dtype = torch.bfloat16
    ROW_ALIGN: int = 8
    X_RULE: str = "a bf16 [num_tokens, hidden_size]"
    ROW_RULE: str = "a positive multiple of 8"
    SCALE_RULE: str = "no activation scale (bf16 activations)"
    TACTIC_TAG: str = "moe.bf16-v2"  # v2: the tactic carries the swapped flag
    N_ACT_TENSORS: int = 1
    N_WEIGHT_TENSORS: int = 2

    def __init__(self, config, device) -> None:
        super().__init__()
        self.config = config
        self.device = torch.device(device)
        if self.device.index is None and self.device.type == "cuda":
            self.device = torch.device("cuda", torch.cuda.current_device())
        # Exact shapes: the dispatcher's pick is a function of the token count, so a bucket's winner is not a valid
        # specialisation of another token count (every tactic computes the same bits; this is about the time).
        self.tuning_config = TuningConfig(use_cuda_graph=True)
        self._part: Optional[Tuple[int, str]] = None
        self._scale: Optional[torch.Tensor] = None
        # the routing term's state, set by _check_support (`_method` None: no from-logits class; a deferred refusal's
        # message, raised afresh at every from-logits call: no exception object, hence no traceback, is kept)
        self._method: Optional[Any] = None
        self._grouped_other: bool = False
        self._logits_refusal: Optional[Tuple[Any, ...]] = None
        # the activation's chain, a function of the configuration: derived once, at the support check
        self._act: Optional[Any] = None
        # the dispatcher's picks per shape key, taken at the pick generation `_picks_gen` (see `pick_generation`)
        self._picks: Dict[tuple, tuple] = {}
        self._picks_gen: int = -1

    # ---- support ---------------------------------------------------------------------------------------------------
    def _activation(self):
        """The chain of the layer's activation (``spec.ActSpec``: gating, chain name, binary32 parameters)."""
        a = self._act
        if a is None:
            from .spec import activation_of

            a = self._act = activation_of(self.config.activation)
        return a

    def _local_experts(self) -> Tuple[int, int]:
        """``(offset, count)`` of this shard's experts (every expert without expert parallelism)."""
        experts = self.config.experts
        n = experts.local_num_experts
        return int(experts.local_expert_offset), int(
            self.config.routing.num_experts if n is None else n
        )

    def _check_experts(self) -> None:
        """The class's rule on the expert range: the bf16 classes compute a shard's local experts (a range inside the
        experts); a class without the EP form refuses a shard."""
        cfg = self.config
        e_off, e_local = self._local_experts()
        if not (
            e_off >= 0 and e_local >= 1 and e_off + e_local <= cfg.routing.num_experts
        ):
            raise unsupported(
                self.CLASS,
                f"local experts [{e_off}, {e_off + e_local}) of {cfg.routing.num_experts}",
                "a local expert range inside [0, num_experts)",
            )

    def _check_support_extra(self) -> None:
        """The class's rules beyond the shared ones (none for the bf16 classes)."""

    def _check_support(self) -> None:
        MoERunner._check_support(self)
        cfg = self.config
        check_device(self.device, self.CLASS, self.ARCHS)
        try:
            self._activation()
        except ValueError as e:
            raise unsupported(
                self.CLASS,
                f"activation {cfg.activation!r}",
                "one of the layer's typed activations",
            ) from e
        experts = cfg.experts
        if experts.num_fused_shared_experts:
            raise unsupported(
                self.CLASS,
                "fused shared experts",
                "num_fused_shared_experts = 0 (a shared expert is one more routed slot)",
            )
        self._check_experts()
        if experts.intermediate_size % self.ROW_ALIGN or experts.intermediate_size <= 0:
            raise unsupported(
                self.CLASS,
                f"intermediate_size {experts.intermediate_size}",
                self.ROW_RULE,
            )
        routing = cfg.routing
        from .spec import MAX_TOP_K

        if not 1 <= routing.top_k <= min(routing.num_experts, MAX_TOP_K):
            raise unsupported(
                self.CLASS,
                f"top_k {routing.top_k}",
                f"1 <= top_k <= min(num_experts, {MAX_TOP_K})",
            )
        from .blocks.scheduler import MAX_E

        if not 1 <= routing.num_experts <= MAX_E:
            raise unsupported(
                self.CLASS,
                f"num_experts {routing.num_experts}",
                f"1 <= num_experts <= {MAX_E}",
            )
        self._routing_term(routing, self.CLASS)
        self._check_support_extra()

    def _routing_term(self, routing: Any, cls: str) -> None:
        """``_method`` / ``_grouped_other`` from :func:`routing_term`; a refusal (a group shape or a Llama4 top-k outside the
        term) is deferred to a from-logits call (``_logits_refusal``), since the pre-routed modes never consult the method:
        a layer that only ever receives pre-routed ids builds under any ``RoutingConfig``."""
        self._logits_refusal = None
        try:
            self._method, self._grouped_other = routing_term(routing, cls)
        except BatchInvariantUnsupportedError as e:
            self._method, self._grouped_other = None, False
            self._logits_refusal = tuple(e.args)

    def _build(self) -> None:
        from ...gemm.batch_invariant.api import part_of

        self._part = part_of(self.device)
        method = self._method
        if (
            method is not None
            and method.scaled
            and not torch.cuda.is_current_stream_capturing()
        ):
            # the routed scaling factor is a constant of the configuration: its tensor is built here, at the layer's
            # construction, so no forward (a first one under CUDA graph capture included) copies it to the device
            self._scale = self._scale_constant()

    def _scale_constant(self) -> torch.Tensor:
        """The routed scaling factor as a one-element fp32 tensor on the runner's device: a blocking host copy outside CUDA
        graph capture (complete before any stream reads it), a device fill (a node of that capture alone) inside one."""
        v = self.config.routing.routed_scaling_factor
        v = 1.0 if v is None else float(v)
        if torch.cuda.is_current_stream_capturing():
            return torch.full((1,), v, dtype=torch.float32, device=self.device)
        return torch.tensor([v], dtype=torch.float32).to(self.device)

    def _scale_tensor(self) -> torch.Tensor:
        """The scale tensor the route kernel reads as given: the one built at construction; a runner built inside a capture
        takes a fill per call until it runs outside one, which then keeps the constant."""
        if self._scale is not None:
            return self._scale
        s = self._scale_constant()
        if not torch.cuda.is_current_stream_capturing():
            self._scale = s
        return s

    # ---- the weight view (format hooks) -------------------------------------------------------------------------------
    def _read_weights(self, view) -> Tuple[Any, Optional[Callable[[], None]]]:
        """``(w, pending)``: the weight view as the kernels consume it (``MoEWeights`` / ``MoEWeightsE4M3``). A view that
        keeps what was built from it (``api._WeightView``) hands that object out, read and checked before (``pending``
        None), until it or one of its tensors changes. Otherwise ``w`` is read from the view and ``pending()`` checks its
        tensors against the bodies' operand rules and keeps it: the pack calls it after its own comparison of the weights
        with the configuration, whose refusal is the typed one (a view for another shape or activation is unsupported, not
        malformed), and before anything is launched."""
        w, ticket = _api.kept_weights(view, self.CLASS)
        if w is not None:
            return w, None
        w = _api.MoEWeights.from_view(view)

        def pending() -> None:
            _api.check_weights(w)
            _api.keep_weights(view, ticket, self.CLASS, w)

        return w, pending

    def _weights_from_view(self, view):
        """The weight view as the kernels consume it, its tensors checked against the bodies' operand rules (the pack's
        own path is :meth:`_read_weights`, which leaves the check until after the pack's typed refusals)."""
        w, pending = self._read_weights(view)
        if pending is not None:
            pending()
        return w

    def _weight_tensors(self, w) -> List[torch.Tensor]:
        """The view's tensors in the pack, in the order ``_weights_from_tensors`` rebuilds them."""
        return [w.w1i, w.w2]

    def _weights_from_tensors(self, a, tensors: List[torch.Tensor]):
        w1i, w2 = tensors
        return _api.MoEWeights(w1i, w2, a.gated, a.act, a.params)

    def _chain1(self, a):
        """GEMM1's epilogue chain of the layer's activation ``a`` (``spec.ActSpec``), for the dispatcher."""
        return _api.GroupedChain("glu" if a.gated else "act", a.act, "bf16", a.params)

    def _chain2(self):
        """GEMM2's epilogue chain, for the dispatcher."""
        return "plain"

    # ---- inputs ----------------------------------------------------------------------------------------------------
    def _accepts_shape(self, act: MoEActivationPack) -> bool:
        x = act.hidden_states_q
        return (
            x.ndim == 2 and x.dtype == self.X_DTYPE and x.shape[1] % self.ROW_ALIGN == 0
        )

    def _act_tensors(self, act: MoEActivationPack) -> List[torch.Tensor]:
        """The activation tensors at the head of the pack, validated: the class's ``[T, H]`` of ``X_DTYPE`` and no scale
        tensor (a quantized class with scales overrides this and ``N_ACT_TENSORS``)."""
        x = act.hidden_states_q
        if x.dtype != self.X_DTYPE or x.ndim != 2:
            raise unsupported(
                self.CLASS, f"hidden_states_q {x.dtype} of rank {x.ndim}", self.X_RULE
            )
        if act.hidden_states_scale is not None:
            raise unsupported(self.CLASS, "hidden_states_scale", self.SCALE_RULE)
        return [x.contiguous()]

    def _act_tensors_of(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> Tuple[List[torch.Tensor], Any, Optional[Callable[[], None]]]:
        """The pack's activation tensors for this weight pack, and the weights when the class read the view for them (else
        ``None``: the pack reads it) with their pending check (:meth:`_read_weights`); a class whose activation layout
        follows the prepared weights overrides this."""
        return self._act_tensors(act), None, None

    def _plan_form(self, T: int, H: int) -> dict:
        """The fused route + plan launch's form at this token count (``route_plan``'s ``align`` / ``dual`` / ``pad_align``):
        the dense plan by default."""
        return {}

    def _plan_in_kernel(self, T: int, H: int) -> bool:
        """Whether the class's first GEMM builds the permutation plan itself at this token count (its decode form): the
        routing kernel alone is launched from logits and no plan tensors are packed; the class's op takes the ids. False
        for the classes whose bodies read a plan."""
        return False

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        self._require_built()
        self._validate_pack_contract(act)
        cfg = self.config
        cls = self.CLASS
        plan: List[torch.Tensor] = []
        xs, w, pending = self._act_tensors_of(act, weights)
        x = xs[0]
        T = x.shape[0]
        k, E = cfg.routing.top_k, cfg.routing.num_experts
        e_off, e_local = self._local_experts()
        if w is None:
            w, pending = self._read_weights(weights.get_view(self.backend_key))
        if (
            x.shape[1] != w.hidden_size
            or w.num_experts != e_local
            or cfg.experts.intermediate_size != w.intermediate_size
        ):
            raise unsupported(
                cls,
                f"weights (E {w.num_experts}, I {w.intermediate_size}, H {w.hidden_size}) for hidden {x.shape[1]}, "
                f"local experts {e_local}, I {cfg.experts.intermediate_size}",
                "weights prepared for this configuration (the local experts of a shard)",
            )
        if x.shape[1] % self.ROW_ALIGN:
            raise unsupported(
                cls,
                f"hidden size {x.shape[1]}",
                f"a multiple of {self.ROW_ALIGN} (16-byte rows)",
            )
        a = self._activation()
        if (w.gated, w.act, w.params) != (a.gated, a.act, a.params):
            raise unsupported(
                cls,
                f"a weight view of the {'gated' if w.gated else 'ungated'} chain {w.act!r} with parameters "
                f"{w.params!r} under {type(cfg.activation).__name__} (the {'gated' if a.gated else 'ungated'} chain "
                f"{a.act!r} with parameters {a.params!r})",
                "a weight view prepared with this layer's activation "
                "(prepare_weights(..., activation=config.activation))",
            )
        if pending is not None:
            # a view read at this call: its tensors against the bodies' operand rules, after the typed refusals above
            pending()
        mode = act.routing_input_mode
        weights_dtype = torch.float32  # the class's weights from logits are fp32
        w_round = False
        if mode is RoutingInputMode.FromLogits:
            _validate_logits_inputs(act, T, E, type(self).__name__)
            # the group-limited selection is a term of the DeepSeekV3 method; with another method the groups have no
            # meaning in this module (with pre-routed ids the group structure never enters the computation)
            if self._grouped_other:
                raise unsupported(
                    cls,
                    f"expert groups (n_group / topk_group) with {cfg.routing.method!r} from logits",
                    "the groups with DeepSeekV3, or pre-routed ids",
                )
            if self._method is None:
                # the refusal deferred at construction (the pre-routed modes never consulted it), else no term
                if self._logits_refusal is not None:
                    raise BatchInvariantUnsupportedError(*self._logits_refusal)
                raise unsupported(
                    cls,
                    f"routing method {cfg.routing.method!r} from logits",
                    "Default, Renormalize, RenormalizeNaive, Sigmoid, SigmoidRenorm, TopK, Llama4, TopKSigmoid or DeepSeekV3",
                )
            bias = act.routing_bias
            if (bias is not None) != self._method.bias:
                raise unsupported(
                    cls,
                    "a routing bias" if bias is not None else "no routing bias",
                    "a bias exactly for the methods that select on sigmoid(l) + bias",
                )
            scale = self._scale_tensor() if self._method.scaled else None
            if (
                0 < T <= _api.ROUTE_PLAN_MAX_TOKENS
                and T * k <= _api.ROUTE_PLAN_MAX_SLOTS
                and cfg.routing.num_experts <= _api.MAX_E
                and not self._plan_in_kernel(T, x.shape[1])
            ):
                # routing and the permutation plan in one launch (a placement: the same bits and integers), in the form the
                # class's packing takes at this token count; a shard plans its local experts by their local ids. A class
                # whose first GEMM builds the plan itself at this token count launches the routing alone.
                ids, wts, *plan = _api.route_plan(
                    act.routing_logits,
                    k,
                    self._method,
                    bias,
                    scale,
                    local=None if (e_off, e_local) == (0, E) else (e_off, e_local),
                    **self._plan_form(T, x.shape[1]),
                )
                if e_off:
                    ids = ids - e_off
            else:
                ids, wts = _api.route(act.routing_logits, k, self._method, bias, scale)
                if e_off:
                    ids = ids - e_off
        else:
            _validate_prerouted_inputs(
                act,
                T,
                k,
                type(self).__name__,
                allowed_weights_dtypes=(torch.bfloat16, torch.float32),
                require_contiguous=True,
            )
            # a shard's local ids: the caller's global ids less the offset (an id outside the local range, like a
            # caller's dropped slot, is a dropped slot of the plan: never host-validated, the term +0 in the fold)
            ids = act.topk_ids.contiguous()
            if e_off:
                ids = ids - e_off
            wts = act.topk_weights
            if mode is RoutingInputMode.PackedPrecomputed:
                # the packed word carries the weight as bf16 (``(expert_id << 16) | bf16(weight)``): the rounded weights
                # are the class's inputs in this mode; f32 weights are rounded by the combine kernel itself (no host pass
                # over the slots), bf16 ones widen exactly
                weights_dtype = torch.bfloat16
                w_round = wts.dtype != torch.bfloat16
            else:
                weights_dtype = wts.dtype
            if wts.dtype != torch.float32:
                wts = wts.to(torch.float32)
            wts = wts.contiguous()
        out = _resolve_output_buffer(
            act,
            T,
            x.shape[1],
            x.device,
            self.config.finalize.do_finalize,
            type(self).__name__,
        )
        packed = _PackedInputs(xs + [ids, wts] + self._weight_tensors(w) + [out] + plan)
        packed.weights_dtype = weights_dtype
        packed.w_round = w_round
        packed.weights = w
        return packed

    # ---- tactics ---------------------------------------------------------------------------------------------------
    def _ranked(self, T: int, H: Optional[int] = None) -> Tuple[list, list]:
        """The dispatcher's ranked records of the two GEMMs at ``T`` tokens (``rank_grouped`` memoises its arguments, all
        scalars of the configuration and the part: a forward without a tactic pays the ranking once per token count).
        ``H``: the call's hidden size (a call passes its own; the runner's last one otherwise)."""
        cfg = self.config
        E, k, I = (
            cfg.routing.num_experts,
            cfg.routing.top_k,
            cfg.experts.intermediate_size,
        )
        E_local = self._local_experts()[1]
        H = self._hidden if H is None else H
        # the rows per expert follow the global routing; the groups are the shard's experts
        rows, n_act = _api.rows_per_expert(T, k, E), _api.active_experts(T, k, E_local)
        a = self._activation()
        sm_count, family = self._part if self._part is not None else (None, None)
        n1 = 2 * I if a.gated else I
        return (
            _api.rank_grouped(
                rows,
                n1,
                H,
                E_local,
                self._chain1(a),
                sm_count,
                family,
                _api.TOP_K,
                n_active=n_act,
            ),
            _api.rank_grouped(
                rows,
                H,
                I,
                E_local,
                self._chain2(),
                sm_count,
                family,
                _api.TOP_K,
                n_active=n_act,
            ),
        )

    def _tuned_records(self, T: int, H: Optional[int] = None) -> Tuple[list, list]:
        """The records of the two GEMMs the autotuner profiles at ``T`` tokens (the tactics are their product): GEMM1's
        ranked list and, of GEMM2's, the records of its best-ranked compiled objects (``schedule.tuned_head``). Each list
        starts with the dispatcher's pick; a record left out stays a tactic the runner replays."""
        r1, r2 = self._ranked(T, H)
        return r1, _api.tuned_head(r2)

    def get_valid_tactics(self, inputs: List[torch.Tensor], profile) -> List[Any]:
        self._require_built()
        self._hidden = H = int(inputs[_X].shape[1])
        r1, r2 = self._tuned_records(int(inputs[_X].shape[0]), H)
        return [_tactic(c1, c2) for c1 in r1 for c2 in r2]

    def _memo(self) -> Dict[tuple, tuple]:
        """The runner's memoised picks: a new memo when the rankings were cleared since the last one was taken (not the
        old one emptied: a pick another thread is still computing from the cleared rankings lands in the memo it took)."""
        gen = pick_generation()
        if self._picks_gen != gen:
            self._picks = {}
            self._picks_gen = gen
        return self._picks

    def _pick(self, T: int, H: Optional[int] = None) -> Tuple[Any, Any]:
        """The dispatcher's records of the two GEMMs at ``T`` tokens (a forward without a tactic), memoised per (token
        count, hidden size): a forward ranks nothing after the first at its shape. The key and the ranking take the one
        hidden size the call passes (another thread's forward may move the runner's in between)."""
        H = self._hidden if H is None else H
        memo = self._memo()
        key = (T, H)
        p = memo.get(key)
        if p is None:
            gen = pick_generation()  # before the rankings are read
            r1, r2 = self._ranked(T, H)
            p = keep_pick(memo, key, (r1[0], r2[0]), gen)
        return p

    def _accept_tactic(
        self, tactic: tuple, c1: Any, c2: Any, w: Any, H: Optional[int] = None
    ) -> None:
        """A given tactic's records against the class's record space at this shape, where the class's op refuses a record
        outside it (a hand-made tactic: a host error instead of an assertion or a compile); memoised per tactic and
        hidden size, so a replayed winner pays it once. The dispatcher's pick is never asked. The bf16 op takes its
        records as given: nothing to ask."""

    def _cache_key_extras(self) -> tuple:
        return MoERunner._cache_key_extras(self) + (self.TACTIC_TAG,)

    # ---- launch ----------------------------------------------------------------------------------------------------
    def _launch(self, x, ids, wts, w, out, c1, c2, plan, inputs):
        """The fused op on the packed inputs with the records ``c1`` / ``c2``; the layer's output (or its unfinalized
        triple). The pack validated every operand, so the op's launch runs on them directly (one validation per call)."""
        T, H = x.shape
        k, E, I = ids.shape[1], w.num_experts, w.intermediate_size
        if not self.config.finalize.do_finalize:
            # the layer's unfinalized triple: GEMM2's per-slot rows grouped by expert in expert order and, inside a group,
            # in token-slot order (rows past the valid ones -- a dropped slot's share -- are not written), the weights as the
            # combine would fold them (exactly widened to fp32 by the fold: the mode's dtype carries the same values) and the
            # row of every (token, slot) in the flat layout, -1 for a dropped slot; the class's slot-order fold over the
            # triple is the finalized output bit for bit (TRTLLM-Gen's rows are atomically placed and not reproducible)
            _, im = _api.fused_moe_run(
                x, ids, wts, w, out, c1, c2, T, H, k, E, I,
                plan=plan, return_intermediates=True, finalize=False,
            )  # fmt: skip
            weights_dtype = getattr(inputs, "weights_dtype", torch.float32)
            return [im["y"], wts.to(weights_dtype), im["dest"].reshape(-1)]
        _api.fused_moe_run(
            x, ids, wts, w, out, c1, c2, T, H, k, E, I,
            plan=plan, w_round=getattr(inputs, "w_round", False),
        )  # fmt: skip
        return out

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        self._require_built()
        na = self.N_ACT_TENSORS
        n = na + 2 + self.N_WEIGHT_TENSORS
        xs, ids, wts = inputs[:na], inputs[na], inputs[na + 1]
        tensors, out = inputs[na + 2 : n], inputs[n]
        plan = (
            tuple(inputs[n + 1 :]) or None
        )  # the plan's tensors, in the form the class packed them
        self._hidden = H = int(xs[0].shape[1])
        given = None
        if tactic == -1 or tactic is None:
            c1, c2 = self._pick(int(xs[0].shape[0]), H)
        else:
            given = tuple(tactic)
            c1, c2 = _configs_from_tactic(given)
        # the pack's checked weights object (a plain list: rebuilt from the packed tensors)
        w = getattr(inputs, "weights", None)
        if w is None:
            w = self._weights_from_tensors(self._activation(), tensors)
        if given is not None:
            self._accept_tactic(given, c1, c2, w, H)
        x = xs[0] if na == 1 else tuple(xs)
        return self._launch(x, ids, wts, w, out, c1, c2, plan, inputs)


class BatchInvariantMoeRunner(BatchInvariantMoeRunnerBase):
    """The unified layer's runner for the batch-invariant bf16 MoE classes."""

    backend_key = "batch_invariant_bf16"
    supported_quant_variants = ((QuantFormat.BF16, QuantFormat.BF16),)
    # An expert-parallel shard computes its local experts' slots: the other slots are dropped (the term +0 in the fold),
    # a placement of the within-rank class on the local experts.
    supports_expert_parallelism = True
