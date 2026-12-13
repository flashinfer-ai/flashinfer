# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The unified MoE API's SM80 runners (NVFP4 and MXFP4 below SM100) over
``w4a16_moe_sm80``; ``layer`` maps the ``Sm80*Config`` views of ``api`` to them.
"""

import torch
from .api import (
    GeGLU,
    GeGLUTanh,
    MoEActivationPack,
    MoEConfig,
    MoEWeightPack,
    PowLU,
    QuantFormat,
    RoutingInputMode,
    SiTU,
    SwiGLU,
    SwiGLUStep,
    _SM80_NVFP4_ARCHS,
)
from .w4a16_prepare_sm80 import W4A16_SM80_TACTICS, _w4a16_sm80_geometry
from ..autotuner import TuningConfig
from ..quantization.nvfp4_quantization_utils import NVFP44Over6Config
from ..utils import get_compute_capability
from typing import Any, Callable, ClassVar, List
from .runners import (
    MoERunner,
    TrtllmFp4RoutedRunner,
    _CUTILE_SEMANTIC_ACTIVATIONS,
    _CUTLASS_SEMANTIC_ACTIVATIONS,
    _validate_logits_inputs,
    _validate_prepared_activation_params,
    _validate_prerouted_inputs,
)


# ---------------------------------------------------------------------------
# SM80 to SM90 runners - NVFP4 weights on BF16 mma.sync
# ---------------------------------------------------------------------------


class Sm80Nvfp4Bf16Runner(MoERunner):
    """SM80 W4A16 over the view of :class:`Sm80Nvfp4Bf16Config`.

    Takes the activations of every NVFP4 x BF16 runner: the typed values,
    overridden per expert by the view's ``gemm1_alpha``, ``gemm1_beta`` and
    ``gemm1_clamp_limit``, in output units. Tactics are the
    ``(row tile, GEMM1 variant, GEMM2 variant)`` triples of
    ``W4A16_SM80_TACTICS``; -1 runs row tile 64.
    """

    backend_key = "sm80_nvfp4_bf16"
    # One packed-weight view serves W4A16 and W4A4.
    weight_view_aliases: ClassVar[tuple[str, ...]] = ("sm80_nvfp4",)
    weight_view_keys: ClassVar[tuple[str, ...]] = (backend_key, *weight_view_aliases)
    # Pre-routed ids and weights either way, as FrostLowLatencyRunner's
    supported_routing_modes: tuple[RoutingInputMode, ...] = (
        RoutingInputMode.PackedPrecomputed,
        RoutingInputMode.UnpackedPrecomputed,
    )
    supported_quant_variants: ClassVar[tuple[tuple[QuantFormat, QuantFormat], ...]] = (
        (QuantFormat.NVFP4, QuantFormat.BF16),
    )
    supported_activation_classes = _CUTLASS_SEMANTIC_ACTIVATIONS
    # A contiguous expert block, as B12xW4A16Runner's: the kernels skip the
    # other ranks' ids, so each rank returns its partial sum.
    supports_expert_parallelism = True
    _finalize_only: ClassVar[bool] = True

    def __init__(self, config: MoEConfig, device: torch.device):
        super().__init__()
        self.config = config
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self._typed: dict[int, torch.Tensor] = {}

    def _check_support(self) -> None:
        super()._check_support()
        major, minor = get_compute_capability(self.device)
        if major * 10 + minor not in _SM80_NVFP4_ARCHS:
            raise RuntimeError(f"{type(self).__name__} requires SM80 to SM90.")
        if self._finalize_only and not self.config.finalize.do_finalize:
            raise NotImplementedError(
                f"{type(self).__name__} requires do_finalize=True."
            )

    def _build(self) -> None:
        from .w4a16_moe_sm80 import _w4a16_moe_sm80, _w4a16_moe_sm80_module

        _w4a16_moe_sm80_module()
        self._run: Callable[..., Any] = _w4a16_moe_sm80
        # The typed values TRT-LLM's parameter tensors cannot default to, as [1]
        act = self.config.activation
        typed = {0: act.m, 2: act.limit} if isinstance(act, PowLU) else {}
        if isinstance(act, SiTU) and act.linear_scale is None:
            typed = {1: float("inf")}
        self._typed = {
            i: torch.full((1,), v, dtype=torch.float32, device=self.device)
            for i, v in typed.items()
            if v is not None
        }
        # NVFP4 x NVFP4's input scale when none is given or per token
        self._unit_scale = torch.ones(1, dtype=torch.float32, device=self.device)
        # Written before a call on any stream reads them
        torch.cuda.current_stream(self.device).synchronize()

    def get_valid_tactics(self, inputs: List[torch.Tensor], profile: Any) -> List[Any]:
        from .w4a16_moe_sm80 import _W4A16_SM80_PER_TOKEN_TACTICS

        self._require_built()
        per_token = len(inputs) > 12 and inputs[12] is not None
        return list(_W4A16_SM80_PER_TOKEN_TACTICS if per_token else W4A16_SM80_TACTICS)

    def tuning_config_for(self, inputs: List[torch.Tensor]) -> TuningConfig:
        from .w4a16_moe_sm80 import _w4a16_moe_sm80_tuning

        return _w4a16_moe_sm80_tuning(
            self.config.routing.num_experts,
            inputs[0].shape[0],
            self.config.execution.tune_max_num_tokens,
            inputs,
        )

    def _packed_weight_view(
        self, weights: MoEWeightPack, hidden_size: int
    ) -> dict[str, torch.Tensor]:
        key = next(
            (k for k in self.weight_view_keys if k in weights.native_views),
            self.backend_key,
        )
        view = weights.get_view(key)
        experts = self.config.experts
        rows = experts.local_num_experts or self.config.routing.num_experts
        rows += experts.num_fused_shared_experts
        inter = experts.intermediate_size
        gated = self.config.activation.is_gated
        # Packed weights of other sizes may take as many bytes, and gated packed weights reorder
        # FC1's rows: the view must name what it was prepared for, as prepare_weights does
        for name, want in (
            ("hidden_size", hidden_size),
            ("intermediate_size", inter),
            ("gated", gated),
        ):
            if view.get(name) != want:
                raise ValueError(
                    f"{self.backend_key}: the view's packed weights are for {name}="
                    f"{view.get(name)}, the layer's is {want}; prepare the view "
                    f"with the backend config's prepare_weights."
                )
        # A gated MXFP4 expert may scale its halves apart: [rows, 2], up then gate.
        halves = gated and self.config.quant.weight is QuantFormat.MXFP4
        bytes1 = _w4a16_sm80_geometry(inter * (1 + gated), hidden_size, gated)[3]
        bytes2 = _w4a16_sm80_geometry(hidden_size, inter, False)[3]
        expected = {
            "w1": (((rows, bytes1),), torch.uint8),
            "w1_global_scale": (((rows,), (rows, 2))[: 1 + halves], torch.float32),
            "w2": (((rows, bytes2),), torch.uint8),
            "w2_global_scale": (((rows,),), torch.float32),
        }
        for name, (shapes, dtype) in expected.items():
            t = view.get(name)
            if (
                t is None
                or (t.dtype, t.device) != (dtype, self.device)
                or tuple(t.shape) not in shapes
                or not t.is_contiguous()
            ):
                got = "nothing" if t is None else f"{t.dtype} {tuple(t.shape)}"
                raise ValueError(
                    f"{self.backend_key}: {name} must be contiguous {dtype} "
                    f"{' or '.join(map(str, shapes))} on {self.device}, got {got}."
                )
        return view

    def _scales(self, view: dict[str, torch.Tensor]) -> List[torch.Tensor]:
        """GEMM1 and GEMM2 alphas, then the input global scales for W4A4."""
        return [view["w1_global_scale"], view["w2_global_scale"]]

    def _act_params(self, view: dict[str, torch.Tensor]) -> List[Any]:
        """GEMM1's activation parameter tensors (alpha, beta, limit): the view's,
        else the typed values TRT-LLM's tensors cannot default to."""
        act, name = self.config.activation, type(self).__name__
        keys = ("gemm1_alpha", "gemm1_beta", "gemm1_clamp_limit")
        params = [view.get(k) for k in keys]
        # The parameters the activation reads, a bit each: none dropped silently
        reads = {
            SwiGLU: 7,
            SiTU: 7,
            SwiGLUStep: 4,
            PowLU: 5,
            GeGLU: 3,
            GeGLUTanh: 3,
        }.get(type(act), 0)
        stray = [
            k
            for i, k in enumerate(keys)
            if params[i] is not None and not reads >> i & 1
        ]
        if stray:
            raise ValueError(f"{name}: {type(act).__name__} does not read {stray}.")
        return [self._typed.get(i) if p is None else p for i, p in enumerate(params)]

    def _typed_scalars(self) -> tuple[float, float, float]:
        """GEMM1's activation scalars (alpha, beta, limit; inf: none) of the typed
        value."""
        act, inf = self.config.activation, float("inf")
        if isinstance(act, SwiGLU):
            return act.alpha, act.beta, act.limit
        if isinstance(act, SwiGLUStep):
            return 1.0, 0.0, act.limit
        if isinstance(act, SiTU):
            linear, clamp = act.linear_scale, act.clamp_limit
            return (
                act.gate_scale,
                inf if linear is None else linear,
                inf if clamp is None else clamp,
            )
        if isinstance(act, PowLU):
            return act.m, 0.0, inf if act.limit is None else act.limit
        return 1.0, 0.0, inf

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        self._require_built()
        self._validate_pack_contract(act)
        x = act.hidden_states_q
        if x.ndim != 2 or x.dtype is not torch.bfloat16 or not x.is_contiguous():
            raise TypeError(
                f"{type(self).__name__} requires contiguous 2D BF16 hidden states."
            )
        if x.device != self.device:
            raise ValueError(
                f"{type(self).__name__} requires hidden states on {self.device}."
            )
        if act.hidden_states_scale is not None:
            raise ValueError(
                f"{type(self).__name__} requires hidden_states_scale to be None."
            )
        unpacked = act.routing_input_mode is RoutingInputMode.UnpackedPrecomputed
        _validate_prerouted_inputs(
            act,
            x.shape[0],
            self.config.routing.top_k,
            type(self).__name__,  # the launcher takes BF16 weights with BF16 x
            allowed_weights_dtypes=(torch.bfloat16, torch.float32)
            if unpacked
            else (torch.float32,),
            require_contiguous=True,
        )
        view = self._packed_weight_view(weights, x.shape[1])
        alpha1, alpha2 = self._scales(view)
        ids, offset = act.topk_ids, self.config.experts.local_expert_offset
        ids = ids - offset if offset else ids
        inputs = [x, ids, act.topk_weights, view["w1"], alpha1, view["w2"]]
        # _w4a16_moe_sm80's slots, then the activation parameters
        inputs += [alpha2, x.new_empty(x.shape), *[None] * 5]
        return inputs + self._act_params(view)

    def forward(
        self,
        inputs: List[torch.Tensor],
        tactic: Any = -1,
        do_preparation: bool = False,
        **kwargs: Any,
    ) -> Any:
        self._require_built()
        if tactic != -1 and tuple(tactic) not in W4A16_SM80_TACTICS:
            raise ValueError(
                f"{type(self).__name__} takes -1 or a tactic of W4A16_SM80_TACTICS, "
                f"got {tactic}."
            )
        return self._launch(inputs, tactic)

    def _launch(self, inputs: List[Any], tactic: Any) -> Any:
        from .w4a16_moe_sm80 import _Sm80EpilogueExt

        act, inter = self.config.activation, self.config.experts.intermediate_size
        ext = _Sm80EpilogueExt(int(act.type), tuple(inputs[13:]), self._typed_scalars())
        return self._run(
            *inputs[:8], inter, act.is_gated, tactic, *inputs[8:13], ext=ext
        )


class Sm80Nvfp4Runner(Sm80Nvfp4Bf16Runner):
    """SM80 W4A4 over the view of :class:`Sm80Nvfp4Config`, with the NVFP4 x
    NVFP4 contract of :class:`TrtllmFp4RoutedRunner` below SM100 and the
    activations of every NVFP4 x NVFP4 runner.

    Takes TRT-LLM's NVFP4 hidden states (uint8 codes under linear E4M3 block
    scales; per token with ``per_token_scale``) or BF16 ones, which the
    routing prep quantizes to NVFP4 under ``"w1_input_global_scale"``. GEMM1
    quantizes its output under ``"w2_input_global_scale"`` (FP32 scalars, the
    quantization multiplier ``1 / input_scale``; default 1, unread per token).
    The SM80 kernels' routing prep divides the weights' global scales by them each
    call, so a CUDA graph reads a scale updated in place, as on SM100. The activation
    parameters are the view tensors in output units, as
    :class:`Sm80Nvfp4Bf16Runner` reads them. PowLU's ``m`` and ``limit``
    and SiTU's unclamped linear branch, beyond TRT-LLM, are the typed values
    unless the view gives them.
    """

    backend_key = "sm80_nvfp4"
    weight_view_aliases: ClassVar[tuple[str, ...]] = ("sm80_nvfp4_bf16",)
    weight_view_keys: ClassVar[tuple[str, ...]] = (backend_key, *weight_view_aliases)
    supported_routing_modes = TrtllmFp4RoutedRunner.supported_routing_modes
    supported_quant_variants: ClassVar[tuple[tuple[QuantFormat, QuantFormat], ...]] = (
        (QuantFormat.NVFP4, QuantFormat.NVFP4),
    )
    supports_expert_parallelism = True
    supports_fused_shared_experts = True
    supports_per_token_scale = True
    # Applied by the per-token quantizers, as on SM100.
    supports_nvfp4_4over6 = True
    _finalize_only = False

    def __init__(self, config: MoEConfig, device: torch.device):
        super().__init__(config, device)
        # MXFP4 activations take CuTileMxfp4Runner's contract.
        self._mx4 = config.quant.activation is QuantFormat.MXFP4
        if self._mx4:
            self.supported_routing_modes = (RoutingInputMode.PackedPrecomputed,)

    def _check_support(self) -> None:
        super()._check_support()
        quant, experts = self.config.quant, self.config.experts
        name = type(self).__name__
        if quant.swizzled_scale_factors is True:
            raise NotImplementedError(f"{name} takes linear scale factors.")
        if (
            isinstance(quant.nvfp4_4over6, NVFP44Over6Config)
            and not quant.per_token_scale
        ):
            raise NotImplementedError(
                f"{name} honors a pinned QuantConfig.nvfp4_4over6 only with "
                "per_token_scale=True, as TrtllmFp4RoutedRunner."
            )
        num_experts = self.config.routing.num_experts
        if self._mx4 and (
            experts.local_expert_offset
            or (experts.local_num_experts or num_experts) != num_experts
            or experts.num_fused_shared_experts
            or not self.config.finalize.do_finalize
        ):
            raise NotImplementedError(
                f"{name} runs MXFP4 activations as CuTileMxfp4Runner: no expert "
                "parallelism or fused shared experts, do_finalize=True."
            )

    def _input_scale(self, view: dict[str, torch.Tensor], key: str) -> torch.Tensor:
        scale = view.get(key)
        if scale is None:
            return self._unit_scale
        if (scale.numel(), scale.dtype, scale.device) != (
            1,
            torch.float32,
            self.device,
        ):
            raise ValueError(
                f"{self.backend_key}: {key} must be a one-element FP32 tensor on "
                f"{self.device}, got {scale.dtype} {tuple(scale.shape)}."
            )
        return scale.reshape(1)

    def _scales(self, view: dict[str, torch.Tensor]) -> List[Any]:
        """The weights' global scales, then GEMM2's input global scale and
        GEMM1's (MXFP4: the alphas, then None twice)."""
        g1, g2 = super()._scales(view)
        if self.config.quant.weight is QuantFormat.MXFP4:
            return [g1, g2, None, None]
        given = {} if self.config.quant.per_token_scale else view
        a1 = self._input_scale(given, "w1_input_global_scale")
        return [g1, g2, self._input_scale(given, "w2_input_global_scale"), a1]

    def pack_inputs(
        self, act: MoEActivationPack, weights: MoEWeightPack
    ) -> List[torch.Tensor]:
        """``[x, ids, weights, w1, output1_scale_gate_scalar, w2,
        output2_scale_scalar, out, hidden_states_scale, output1_scale_scalar,
        routing_bias, None, per_token_scale]`` in ``_w4a16_moe_sm80``'s tuning
        slots (from logits, the logits for the ids and weights), then the
        activation parameters and GEMM1's input global scale (MXFP4: None)."""
        self._require_built()
        self._validate_pack_contract(act)
        quant, routing = self.config.quant, self.config.routing
        name = type(self).__name__
        x, xs, pt = act.hidden_states_q, act.hidden_states_scale, act.per_token_scale
        if x.ndim != 2 or not x.is_contiguous() or (self._mx4 and not x.shape[0]):
            raise ValueError(
                f"{name} requires contiguous 2D hidden states (MXFP4: tokens, as "
                "CuTileMxfp4Runner)."
            )
        if x.device != self.device:
            raise ValueError(f"{name} requires hidden states on {self.device}.")
        tokens, hidden = x.shape[0], x.shape[1] * (2 if x.dtype == torch.uint8 else 1)
        # TRT-LLM's NVFP4 or MXFP8 codes and block scales; else BF16
        code = {
            QuantFormat.NVFP4: (torch.uint8, 16),
            QuantFormat.MXFP8: (torch.float8_e4m3fn, 32),
        }.get(quant.activation)
        if code and (
            x.dtype != torch.bfloat16 or quant.activation is QuantFormat.MXFP8
        ):
            if (
                x.dtype != code[0]
                or xs is None
                or xs.dtype not in (torch.uint8, torch.float8_e4m3fn)
                or tuple(xs.shape) != (tokens, hidden // code[1])
            ):
                raise ValueError(
                    f"{name}: {quant.activation.name} hidden states are {code[0]} "
                    "codes with uint8 or float8_e4m3fn block scales "
                    f"[num_tokens, hidden / {code[1]}]."
                )
            x, xs = x.view(torch.uint8), xs.view(torch.uint8)
        elif x.dtype != torch.bfloat16 or xs is not None or pt is not None:
            raise TypeError(
                f"{name} takes BF16 hidden states without scales (per token: "
                "NVFP4 codes)."
            )
        if quant.per_token_scale and pt is None:
            raise RuntimeError(
                "Per-token NVFP4 scale is configured but no activation scale is given."
            )
        mode = act.routing_input_mode
        if (
            self.config.experts.num_fused_shared_experts
            and mode is not RoutingInputMode.FromLogits
        ):
            raise NotImplementedError(
                "Dedicated fused shared experts require FromLogits routing; "
                "pre-routed callers must append shared ids and weights themselves."
            )
        if mode is RoutingInputMode.FromLogits:
            _validate_logits_inputs(act, tokens, routing.num_experts, name)
            ids = w = act.routing_logits  # routed at launch
            if quant.weight is QuantFormat.MXFP4 and ids.dtype != torch.bfloat16:
                raise TypeError(
                    f"{name}: MXFP4 FromLogits requires bfloat16 routing_logits, "
                    f"got {ids.dtype}."
                )
        else:
            # Packed weights in BF16, as TRT-LLM's; the others as given.
            raw = mode is RoutingInputMode.UnpackedPrecomputed or self._mx4
            allowed = (torch.float32,) if self._mx4 else (torch.bfloat16, torch.float32)
            _validate_prerouted_inputs(
                act,
                tokens,
                routing.top_k,
                name,
                allowed_weights_dtypes=allowed if raw else None,
                require_contiguous=raw,
            )
            ids, w = act.topk_ids.contiguous(), act.topk_weights
            w = w if raw else w.to(torch.bfloat16).contiguous()
        view = self._packed_weight_view(weights, hidden)
        if not self._mx4:
            _validate_prepared_activation_params(view, self.config.activation, name)
        s_gate, s2, s1, a1 = self._scales(view)
        if quant.activation is QuantFormat.NVFP4 and x.dtype == torch.bfloat16:
            xs = a1
        out = None
        if self.config.finalize.do_finalize:
            out = x.new_empty(tokens, hidden, dtype=torch.bfloat16)
        params = self._act_params(view)
        inputs: List[Any] = [x, ids, w, view["w1"], s_gate, view["w2"], s2, out]
        return inputs + [xs, s1, act.routing_bias, None, pt, *params, a1]

    def _launch(self, inputs: List[Any], tactic: Any) -> Any:
        from .w4a16_moe_sm80 import (
            _sm80_moe,
            _Sm80EpilogueExt,
            _trtllm_fp4_sm80_moe,
            _trtllm_routing_sm80,
        )

        cfg, act = self.config, self.config.activation
        x, ids, w, r1, s_gate, r2, s2, out, xs, s1, bias, _, pt, *params, a1 = inputs
        routing, experts = cfg.routing, cfg.experts
        finalize, inter = cfg.finalize.do_finalize, experts.intermediate_size
        tune_max = cfg.execution.tune_max_num_tokens
        if self._mx4:  # quantized here, GEMM1's output to MXFP4 by the SM80 kernels
            from ..quantization.fp4_quantization import mxfp4_quantize
            from ..tllm_enums import SfLayout

            ext = _Sm80EpilogueExt(
                int(act.type), tuple(params), self._typed_scalars(), x_fmt=3, fq=2
            )
            # mxfp4_quantize's CUDA backend copies x to the current device
            with torch.cuda.device(x.device):
                xq, xsf = mxfp4_quantize(x, sfLayout=SfLayout.layout_linear)
                mx = [xq, ids, w, r1, s_gate, r2, s2, out, xsf.view(x.shape[0], -1)]
                return _sm80_moe(mx, inter, act.is_gated, tune_max, tactic, ext=ext)
        slot_experts: List[torch.Tensor] = []
        if ids.is_floating_point():  # logits, routed as TRT-LLM's kernel does
            ids, w, *slot_experts = _trtllm_routing_sm80(
                ids,
                bias,
                int(routing.method),
                routing.top_k,
                routing.n_group,
                routing.topk_group,
                routing.routed_scaling_factor,
                True,
                cfg.execution.enable_pdl,
                experts.num_fused_shared_experts,
                bool(experts.local_expert_offset)
                or (experts.local_num_experts or routing.num_experts)
                != routing.num_experts
                or not finalize,
            )
        mxfp8 = cfg.quant.activation is QuantFormat.MXFP8
        a = dict(
            hidden_states=x.view(torch.float8_e4m3fn) if mxfp8 else x,
            hidden_states_scale=xs,
            per_token_scale=pt,
            output1_scale_scalar=s1,
            output1_scale_gate_scalar=s_gate,
            output2_scale_scalar=s2,
            activation_type=int(act.type),
            do_finalize=finalize,
            intermediate_size=inter,
            output=out,
            fc2_input_out=None,
            valid_hidden_size=None,
            valid_intermediate_size=None,
            local_expert_offset=experts.local_expert_offset,
            gemm1_weights_scale=r1,
            gemm2_weights_scale=r2,
            gemm1_alpha=params[0],
            gemm1_beta=params[1],
            gemm1_clamp_limit=params[2],
            gemm1_bias=None,
            gemm2_bias=None,
            tune_max_num_tokens=tune_max,
            nvfp4_4over6=cfg.quant.nvfp4_4over6,
            _out_limits=True,  # the view's limits, as the BF16 runner reads them
            _input_scales=None if a1 is None else (a1, s1),
        )
        slots = next(iter(slot_experts), None)
        res = _trtllm_fp4_sm80_moe(a, ids, w, slots, tactic=tactic)
        return res[0] if finalize else res


class Sm80Mxfp4Runner(Sm80Nvfp4Runner):
    """SM80 MXFP4 over the view of :class:`Sm80Mxfp4Config`: the MXFP4 x MXFP8
    and MXFP4 x BF16 contracts of :class:`TrtllmFp4RoutedRunner` and the MXFP4 x
    MXFP4 one of :class:`CuTileMxfp4Runner` below SM100 (BF16 hidden states
    quantized to MXFP4 before the GEMMs, GEMM1's output requantized to MXFP4),
    with the activations of every runner of each pair, their limits in output
    units. MXFP4 x MXFP4 may differ from cuTile in bits: E2M1 ties round to
    nearest even (cuTile's down) and GEMM1's output is requantized from BF16.
    """

    backend_key = "sm80_mxfp4"
    weight_view_aliases = ()
    weight_view_keys = (backend_key, *weight_view_aliases)
    supported_quant_variants = (
        (QuantFormat.MXFP4, QuantFormat.MXFP8),
        (QuantFormat.MXFP4, QuantFormat.BF16),
        (QuantFormat.MXFP4, QuantFormat.MXFP4),
    )
    supported_activation_classes_by_quant = {
        **dict.fromkeys(supported_quant_variants[:2], _CUTLASS_SEMANTIC_ACTIVATIONS),
        supported_quant_variants[2]: _CUTILE_SEMANTIC_ACTIVATIONS,
    }
    supports_per_token_scale = False
    supports_nvfp4_4over6 = False
