# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The fp8 per-tensor MoE classes ``moe.e4m3.<act>`` (W8A8): the weight view, the static input quantization, the grouped fp8
GEMMs (placements of the dense fp8 class) and the fused FFN on pre-routed tokens.

The routing, the deterministic permutation, the slot-order combine and the launch glue (the operand rules, the gather of the
permuted rows, the grid) are the bf16 classes' (:mod:`.api`); the kernels are the shared grouped and swapped bodies at the
fp8 chains (:mod:`.blocks.epilogue.Fp8Chain`). The scales follow
FlashInfer's per-tensor convention: the caller's ``hidden_states_scale_global`` and ``intermediate_scale_global`` are
multipliers (``q = cvt(mul(x, m))``), the expert weights are quantized here with one multiplier per expert and GEMM
(``448 / amax``, as :func:`flashinfer.fused_moe.prepare.prepare_trtllm_fp8_per_tensor_weights` forms it), and the class's
dequantization scales are the correctly rounded reciprocals of the multipliers, formed once here
(:mod:`.spec_fp8`). Experts that arrive quantized (:meth:`MoEWeightsE4M3.from_quantized`: a checkpoint's e4m3 bytes and
dequantization scales) keep their bytes and scales as given, and the multipliers are the reciprocals of the scales. Every
output bit is a function of the token's own e4m3 row, its ``k`` experts and routing weights, the
expert bytes and the scales: batch size and composition, row position, expert load and the grouped records never enter
the dataflow.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import torch

from ...batch_invariant.support import LazyNames, unsupported
from ...gemm.batch_invariant.generator import Knobs
from . import spec as S
from .api import (
    _check_fused_inputs,
    _check_grouped_chain,
    _check_grouped_operands,
    _check_weight_pair,
    _check_weight_tensor,
    _grouped_out,
    _indexed_device,
    _permute_plan_run,
    _prepared_fp32_scalar,
    _prepared_fp32_vec,
    _WeightView,
    check_plan,
    check_weight_base,
    combine_rows,
    gather_rows,
    interleave_fc1,
    interleave_w13_,
    launch_handle,
    launch_operands,
    swapped_pads,
)
from .blocks.epilogue import GEMM2_CHAIN, Fp8Chain
from .blocks.scheduler import MAX_E
from .reference_fp8 import dequant_scale, quantize_e4m3_static
from .spec_fp8 import E4M3_MAX

CLASS = "moe.e4m3"
ALIGN_E4M3 = 16  # e4m3 elements per 16-byte row: the TMA alignment of every operand
_OUT_DTYPE = {"bf16": torch.bfloat16, "f32": torch.float32, "e4m3": torch.float8_e4m3fn}


def _load_kernels() -> Dict[str, Any]:
    from .blocks import compile as bodies
    from .schedule import launch_tile_bound
    from .schedule_fp8 import default_configs_fp8

    # the kernel getters are read through their modules at the call: a getter replaced on its module is the one called
    return dict(
        bodies=bodies,
        launch_tile_bound=launch_tile_bound,
        default_configs_fp8=default_configs_fp8,
    )


_k = LazyNames(_load_kernels)


def weight_multipliers(w: torch.Tensor) -> torch.Tensor:
    """FlashInfer's per-expert E4M3 multipliers of ``w [E, N, K]``: ``448 / amax`` (1 for an all-zero expert), fp32; an
    expert whose amax is below ``448 / FLT_MAX`` takes the largest finite multiplier, so finite weights never quantize through
    an infinite multiplier."""
    amax = w.detach().to(torch.float32).abs().amax(dim=(-1, -2))
    if not bool(torch.isfinite(amax).all()):
        raise ValueError(f"{CLASS}: the expert weights must be finite")
    finite_floor = E4M3_MAX / torch.finfo(torch.float32).max
    return torch.where(
        amax > 0, E4M3_MAX / amax.clamp_min(finite_floor), torch.ones_like(amax)
    ).to(torch.float32)


def _scale_tensor(
    m, name: str, device: torch.device, kind: str = "multiplier"
) -> torch.Tensor:
    """A per-tensor multiplier (or, ``kind="dequantization scale"``, a dequantization scale) as a 1-element fp32 tensor on
    ``device``: one finite, positive, normal value (its reciprocal is a scale of the class, so a zero, subnormal, infinite or
    NaN value is refused here instead of reaching the kernels as an infinite or NaN scale)."""
    t = torch.as_tensor(m, dtype=torch.float32, device=device)
    if t.numel() != 1:
        raise ValueError(
            f"{CLASS}: {name} must be one fp32 value, got shape {tuple(t.shape)}"
        )
    v = float(t.reshape(-1)[0])
    tiny = torch.finfo(torch.float32).tiny
    if not (v >= tiny and v != float("inf")):
        raise ValueError(
            f"{CLASS}: {name} must be a finite positive normal fp32 {kind} (at least {tiny:.4g}), got {v}"
        )
    return t.reshape(1).contiguous()


def _expert_scales(s, name: str, E: int, device: torch.device) -> torch.Tensor:
    """Per-expert dequantization scales as a contiguous fp32 ``[E]`` on ``device``, the caller's values as given (a copy;
    one element broadcasts to the experts): every value finite, positive and normal. A ``[E, 2]`` pair of gate / up scales
    is refused: the class carries one scale per expert and GEMM."""
    if isinstance(s, torch.Tensor) and not s.is_floating_point():
        raise TypeError(
            f"{CLASS}: {name} must be floating dequantization scales, got {s.dtype}"
        )
    v = torch.as_tensor(s, dtype=torch.float32)
    if tuple(v.shape) not in ((), (1,), (E,)):
        hint = (
            ": the gate and up rows of an expert share one scale (requantize the two halves to one scale per "
            "expert first)"
            if tuple(v.shape) == (E, 2)
            else ""
        )
        raise ValueError(
            f"{CLASS}: {name} must have shape [{E}] (one dequantization scale per expert), got {tuple(v.shape)}{hint}"
        )
    v = v.reshape(-1).expand(E).to(device).clone(memory_format=torch.contiguous_format)
    tiny = torch.finfo(torch.float32).tiny
    if not bool(torch.isfinite(v).all()) or not bool((v >= tiny).all()):
        raise ValueError(
            f"{CLASS}: {name} must be finite positive normal fp32 dequantization scales (at least {tiny:.4g})"
        )
    return v


@dataclass
class MoEWeightsE4M3:
    """The W8A8 expert weights as the kernels consume them: ``w1q [E, 2I, H]`` e4m3 (gate / up interleaved; ``[E, I, H]`` as
    given for an ungated activation), ``w2q [E, H, I]`` e4m3; the dequantization scales ``s_w1 [E]``, ``s_w2 [E]``, ``s_x [1]``,
    ``s_inter [1]`` (fp32); the multipliers ``m_x``, ``m_inter``, ``m_w1``, ``m_w2`` as given / formed (``m_inter`` is GEMM1's
    requantization multiplier); the GEMM1 chain ``act`` with its ``params`` and gating."""

    w1q: torch.Tensor
    w2q: torch.Tensor
    s_w1: torch.Tensor
    s_w2: torch.Tensor
    s_x: torch.Tensor
    s_inter: torch.Tensor
    m_inter: torch.Tensor
    gated: bool = True
    act: str = "silu"
    params: Tuple[Optional[float], ...] = ()
    m_x: Optional[torch.Tensor] = None
    m_w1: Optional[torch.Tensor] = None
    m_w2: Optional[torch.Tensor] = None

    @staticmethod
    def prepare(
        fc1: torch.Tensor,
        fc2: torch.Tensor,
        hidden_states_scale_global,
        intermediate_scale_global,
        gated: bool = True,
        act: Optional[str] = None,
        params: Sequence[Optional[float]] = (),
        interleaved: bool = False,
    ) -> "MoEWeightsE4M3":
        """Quantize the bf16 experts ``fc1 [E, 2I, H]`` (rows ``[up, gate]``; ``[E, I, H]`` ungated) and ``fc2 [E, H, I]`` to e4m3
        with one multiplier per expert and GEMM (``cvt_e4m3(mul(w, 448 / amax))``), interleave the gate / up rows, and form the
        class's dequantization scales (``div(1, m)`` of every multiplier)."""
        act = act if act is not None else ("silu" if gated else "relu2")
        if act not in (S.ACTS if gated else S.UNGATED_ACTS):
            raise ValueError(f"no {'gated' if gated else 'ungated'} chain {act!r}")
        key: Tuple[Optional[float], ...] = S.params_key(params)
        if len(key) != len(S.ACT_PARAMS.get(act, ())):
            raise ValueError(
                f"chain {act!r} takes parameters {S.ACT_PARAMS.get(act, ())}, got {key!r}"
            )
        if (
            fc1.dtype != torch.bfloat16
            or fc2.dtype != torch.bfloat16
            or fc1.dim() != 3
            or fc2.dim() != 3
        ):
            raise TypeError(
                f"{CLASS}: the classes take bf16 expert weights fc1 [E, N1, H], fc2 [E, H, I]"
            )
        E, N1, H = fc1.shape
        I = N1 // 2 if gated else N1
        if tuple(fc2.shape) != (E, H, I):
            raise ValueError(
                f"fc2 {tuple(fc2.shape)} does not match fc1 {tuple(fc1.shape)} (gated={gated})"
            )
        check_shape_e4m3(H, I, E)
        dev = fc1.device
        w1i = fc1.contiguous() if (interleaved or not gated) else interleave_fc1(fc1)
        m_w1, m_w2 = weight_multipliers(w1i), weight_multipliers(fc2)
        # per expert: the vectorised rounding holds several fp32-sized temporaries, so a whole [E, N, K] at once would need
        # a multiple of the bf16 weights' memory
        w1q = torch.stack(
            [quantize_e4m3_static(w1i[e], m_w1[e]) for e in range(E)]
        ).contiguous()
        w2q = torch.stack(
            [quantize_e4m3_static(fc2[e], m_w2[e]) for e in range(E)]
        ).contiguous()
        m_x = _scale_tensor(
            hidden_states_scale_global, "hidden_states_scale_global", dev
        )
        m_inter = _scale_tensor(
            intermediate_scale_global, "intermediate_scale_global", dev
        )
        return MoEWeightsE4M3(
            w1q,
            w2q,
            dequant_scale(m_w1).contiguous(),
            dequant_scale(m_w2).contiguous(),
            dequant_scale(m_x).contiguous(),
            dequant_scale(m_inter).contiguous(),
            m_inter,
            gated,
            act,
            key,
            m_x,
            m_w1.contiguous(),
            m_w2.contiguous(),
        )

    @staticmethod
    def from_quantized(
        w1q: torch.Tensor,
        w1_scale,
        w2q: torch.Tensor,
        w2_scale,
        w1_input_scale,
        w2_input_scale,
        gated: bool = True,
        act: Optional[str] = None,
        params: Sequence[Optional[float]] = (),
        interleaved: bool = False,
        device: Optional[torch.device] = None,
        inplace: bool = False,
        prepared: bool = False,
        w1_input_scale_inv: Optional[torch.Tensor] = None,
        w2_input_scale_inv: Optional[torch.Tensor] = None,
    ) -> "MoEWeightsE4M3":
        """The view of experts that are already e4m3 (a checkpoint's bytes): ``w1q [E, 2I, H]`` (rows ``[up, gate]``;
        ``[E, I, H]`` ungated) and ``w2q [E, H, I]``, ``float8_e4m3fn``, kept byte for byte (the gate / up interleave is a
        row permutation); ``w1_scale`` / ``w2_scale`` ``[E]`` the per-expert dequantization scales (``w = q * scale``) and
        ``w1_input_scale`` / ``w2_input_scale`` the static dequantization scales of GEMM1's input and of the intermediate,
        all taken as given as the class's ``s_w1``, ``s_w2``, ``s_x``, ``s_inter``. The one constant the class needs that a
        checkpoint does not store, GEMM1's requantization multiplier, is ``m_inter = div(1, s_inter)`` (and ``m_x =
        div(1, s_x)``, the input quantization's multiplier). Nothing is quantized again and no scale is rounded again; the
        view on ``device`` (the weights' by default). ``inplace=True`` permutes ``w1q``'s rows in its own storage (one
        expert's temporary at a time; ``w1q`` contiguous on ``device``), so the view holds no second copy of the
        experts; a second call on the same ``w1q`` permutes it again. ``prepared=True`` builds the view directly over
        already-interleaved weights and caller-owned contiguous fp32 scale tensors with zero D2H sync and direct aliasing
        (no ``.clone()``; optional ``w1_input_scale_inv`` / ``w2_input_scale_inv`` alias ``m_x`` / ``m_inter`` directly)."""
        if prepared and inplace:
            raise ValueError(
                f"{CLASS}: prepared=True and inplace=True cannot be combined "
                "(prepared=True aliases w1 without mutating it)"
            )
        if not prepared and (
            w1_input_scale_inv is not None or w2_input_scale_inv is not None
        ):
            raise ValueError(
                f"{CLASS}: w1_input_scale_inv / w2_input_scale_inv require prepared=True"
            )
        act = act if act is not None else ("silu" if gated else "relu2")
        if act not in (S.ACTS if gated else S.UNGATED_ACTS):
            raise ValueError(f"no {'gated' if gated else 'ungated'} chain {act!r}")
        key: Tuple[Optional[float], ...] = S.params_key(params)
        if len(key) != len(S.ACT_PARAMS.get(act, ())):
            raise ValueError(
                f"chain {act!r} takes parameters {S.ACT_PARAMS.get(act, ())}, got {key!r}"
            )
        e4m3 = torch.float8_e4m3fn
        if w1q.dtype != e4m3 or w2q.dtype != e4m3 or w1q.dim() != 3 or w2q.dim() != 3:
            raise TypeError(
                f"{CLASS}: the pre-quantized experts are float8_e4m3fn w1 [E, N1, H] and w2 [E, H, I], got w1 "
                f"{w1q.dtype} {tuple(w1q.shape)}, w2 {w2q.dtype} {tuple(w2q.shape)} (bf16 experts: prepare)"
            )
        E, N1, H = w1q.shape
        I = N1 // 2 if gated else N1
        if tuple(w2q.shape) != (E, H, I) or (gated and N1 % 2):
            raise ValueError(
                f"fc2 {tuple(w2q.shape)} does not match fc1 {tuple(w1q.shape)} (gated={gated})"
            )
        check_shape_e4m3(H, I, E)
        dev = w1q.device if device is None else torch.device(device)
        if prepared:
            target = _indexed_device(dev)
            for name, w in (("w1", w1q), ("w2", w2q)):
                if w.device != target or not w.is_contiguous():
                    raise ValueError(
                        f"{CLASS}: prepared=True requires contiguous {name} on {target}, "
                        f"got {w.device}, contiguous={w.is_contiguous()}"
                    )
                check_weight_base(CLASS, name, w)
            s_w1 = _prepared_fp32_vec(w1_scale, CLASS, "w1_scale", E, target)
            s_w2 = _prepared_fp32_vec(w2_scale, CLASS, "w2_scale", E, target)
            s_x = _prepared_fp32_scalar(w1_input_scale, CLASS, "w1_input_scale", target)
            s_inter = _prepared_fp32_scalar(
                w2_input_scale, CLASS, "w2_input_scale", target
            )
            m_x = (
                _prepared_fp32_scalar(
                    w1_input_scale_inv, CLASS, "w1_input_scale_inv", target
                )
                if w1_input_scale_inv is not None
                else dequant_scale(s_x)
            )
            m_inter = (
                _prepared_fp32_scalar(
                    w2_input_scale_inv, CLASS, "w2_input_scale_inv", target
                )
                if w2_input_scale_inv is not None
                else dequant_scale(s_inter)
            )
            return MoEWeightsE4M3(
                w1q,
                w2q,
                s_w1,
                s_w2,
                s_x,
                s_inter,
                m_inter,
                gated,
                act,
                key,
                m_x,
            )
        s_w1 = _expert_scales(w1_scale, "w1_scale", E, dev)
        s_w2 = _expert_scales(w2_scale, "w2_scale", E, dev)
        kind = "dequantization scale"
        # copies: the view's scales never alias the caller's tensors (the expert bytes may: w2 is used in place)
        s_x = _scale_tensor(w1_input_scale, "w1_input_scale", dev, kind).clone()
        s_inter = _scale_tensor(w2_input_scale, "w2_input_scale", dev, kind).clone()
        # the multipliers: div.rn of the scales as given, normal too (a scale above 1 / FLT_MIN has none)
        m_x = _scale_tensor(dequant_scale(s_x), "1 / w1_input_scale", dev)
        m_inter = _scale_tensor(dequant_scale(s_inter), "1 / w2_input_scale", dev)
        # checked before any weight is moved: an off-device w1 is refused without a device copy of it
        if inplace and (w1q.device != _indexed_device(dev) or not w1q.is_contiguous()):
            raise ValueError(
                f"{CLASS}: inplace=True permutes w1 in its own storage: w1 must be contiguous on {dev}, got "
                f"{w1q.device}, contiguous={w1q.is_contiguous()}"
            )
        # the interleave on the bytes: a row permutation of the e4m3 codes, no conversion
        w1b = (w1q if inplace else w1q.to(dev)).view(torch.uint8)
        w2v = w2q.to(dev).contiguous()
        # w2 (and w1 used in place) keep the caller's storage: their base alignment is checked before w1 is written
        check_weight_base(CLASS, "w2", w2v)
        if inplace:
            check_weight_base(CLASS, "w1", w1b)
            if gated and not interleaved:
                interleave_w13_(w1b)
            w1i = w1b
        else:
            w1i = (
                w1b if (interleaved or not gated) else interleave_fc1(w1b)
            ).contiguous()
            check_weight_base(CLASS, "w1", w1i)
        return MoEWeightsE4M3(
            w1i.view(e4m3),
            w2v,
            s_w1,
            s_w2,
            s_x,
            s_inter,
            m_inter,
            gated,
            act,
            key,
            m_x,
        )

    @property
    def num_experts(self) -> int:
        return self.w1q.shape[0]

    @property
    def hidden_size(self) -> int:
        return self.w1q.shape[2]

    @property
    def intermediate_size(self) -> int:
        return self.w1q.shape[1] // 2 if self.gated else self.w1q.shape[1]

    @property
    def chain1(self) -> Fp8Chain:
        """GEMM1's chain: the gated or the ungated activation's fused e4m3 quantization, with the parameters."""
        return Fp8Chain(
            "glu" if self.gated else "act", self.act, "e4m3", self.params, True
        )

    def view(self) -> Dict[str, Any]:
        """The weight view a :class:`flashinfer.fused_moe.MoEWeightPack` stores for this backend."""
        return _WeightView(
            {
                "w1q": self.w1q,
                "w2q": self.w2q,
                "s_w1": self.s_w1,
                "s_w2": self.s_w2,
                "s_x": self.s_x,
                "s_inter": self.s_inter,
                "m_x": self.m_x,
                "m_inter": self.m_inter,
                "m_w1": self.m_w1,
                "m_w2": self.m_w2,
                "gated": self.gated,
                "act": self.act,
                "params": self.params,
            }
        )

    @staticmethod
    def from_view(view: Dict[str, Any]) -> "MoEWeightsE4M3":
        gated = bool(view.get("gated", True))
        return MoEWeightsE4M3(
            view["w1q"],
            view["w2q"],
            view["s_w1"],
            view["s_w2"],
            view["s_x"],
            view["s_inter"],
            view["m_inter"],
            gated,
            str(view.get("act", "silu" if gated else "relu2")),
            tuple(view.get("params", ())),
            view.get("m_x"),
            view.get("m_w1"),
            view.get("m_w2"),
        )


def check_weights(w: MoEWeightsE4M3, name: str = "fused_moe_fp8") -> None:
    """The weight view's tensors as the bodies read them: the grouped entry's rules on the weights and their scales (``s_w1``
    / ``s_w2`` one fp32 per expert, ``s_x`` / ``s_inter`` / ``m_inter`` one element). Checked where a view enters a call --
    the runner's pack, the public fused entry -- since the bodies run on validated operands."""
    e4m3 = torch.float8_e4m3fn
    first = _check_weight_tensor(name, "w1q", w.w1q, e4m3, "e4m3", ALIGN_E4M3, ALIGN_E4M3, ALIGN_E4M3)  # fmt: skip
    second = _check_weight_tensor(name, "w2q", w.w2q, e4m3, "e4m3", ALIGN_E4M3, ALIGN_E4M3, ALIGN_E4M3)  # fmt: skip
    _check_weight_pair(name, first, second, w.gated)
    E = first[0]
    if (
        w.s_w1.dtype != torch.float32
        or w.s_w2.dtype != torch.float32
        or w.s_w1.numel() != E
        or w.s_w2.numel() != E
        or w.s_x.numel() != 1
        or w.s_inter.numel() != 1
        or w.m_inter.numel() != 1
    ):
        raise ValueError(
            f"{name}: the weight view's scales are s_w1 [E] and s_w2 [E] fp32, s_x, s_inter and m_inter 1-element fp32"
        )


def check_shape_e4m3(H: int, I: int, E: int) -> None:
    """The class's shape rule: ``H`` and ``I`` positive multiples of 16 (16-byte e4m3 rows of the activations, of the
    intermediate and of both expert weights), ``1 <= E <= MAX_E`` (the group tables). Everything else about a shape is
    placement."""
    if H <= 0 or I <= 0 or H % ALIGN_E4M3 or I % ALIGN_E4M3:
        raise unsupported(
            CLASS,
            f"hidden size {H}, intermediate size {I}",
            f"positive multiples of {ALIGN_E4M3} (16-byte e4m3 rows)",
        )
    if not 1 <= E <= MAX_E:
        raise unsupported(CLASS, f"num_experts {E}", f"1 <= num_experts <= {MAX_E}")


@functools.lru_cache(maxsize=4096)
def _accepted(config: Knobs, N: int, K: int, E: int, chain: Fp8Chain) -> bool:
    """``blocks.compile.can_implement`` memoised on its arguments (a record's acceptance at a shape is static; the op asks at
    every launch)."""
    from .blocks.compile import can_implement

    return can_implement(config, N, K, E, chain)


def grouped_gemm_fp8(
    a: torch.Tensor,
    w: torch.Tensor,
    s_w: torch.Tensor,
    s_a: torch.Tensor,
    inv: torch.Tensor,
    counts: torch.Tensor,
    config: Knobs,
    chain: Fp8Chain = GEMM2_CHAIN,
    out: Optional[torch.Tensor] = None,
    Tk: Optional[int] = None,
) -> torch.Tensor:
    """``out[p] = chain(a[p] @ w[e(p)].T, alpha = mul(s_a, s_w[e(p)]))`` for the expert segments ``counts``: ``a [R >= Tk, K]`` e4m3
    row-major, ``w [E, N, K]`` e4m3 row-major, ``s_w [E]`` fp32 (any strides), ``s_a [1]`` fp32 (the A operand's dequantization scale), ``inv [1]``
    fp32 (the intermediate multiplier of the e4m3 chains; ignored by the others). The e4m3 chains return ``float8_e4m3fn
    [Tk, N / 2]`` (gated) or ``[Tk, N]``; the plain chain bf16 / fp32 ``[Tk, N]``. The record selects the body: a dense record runs
    the grouped body, a swapped record (``config.swap_ab``: 128 or 64 weight rows x 16 / 32 tokens, the weights on the MMA's M
    side, :mod:`.blocks.swap`) the swapped body on the same dense rows -- a placement, the same bits. ``Tk`` (default:
    the rows of ``out``, else of ``a``) is the expanded row count; ``a`` may carry more rows (the swapped body's last token box then
    stays inside the buffer instead of being zero-filled past it). The persistent grid is a launch argument."""
    R, K, E, N, Tk = _check_grouped_operands(
        "grouped_gemm_fp8",
        a,
        w,
        counts,
        Tk,
        out,
        torch.float8_e4m3fn,
        ALIGN_E4M3,
        "e4m3",
    )
    if (
        s_w.dtype != torch.float32
        or s_w.numel() != E
        or s_a.numel() != 1
        or inv.numel() != 1
    ):
        raise ValueError("grouped_gemm_fp8: s_w [E] fp32, s_a and inv 1-element fp32")
    n_out = _check_grouped_chain("grouped_gemm_fp8", N, chain)
    if not _accepted(config, N, K, E, chain):
        raise ValueError(
            f"grouped_gemm_fp8: the record {config.describe()} does not implement (N={N}, K={K}, E={E}, "
            f"{chain.describe()}); the shape's records are `all_valid_configs_fp8` / `all_valid_configs_swapped_fp8`"
        )
    out = _grouped_out(
        "grouped_gemm_fp8", out, Tk, n_out, _OUT_DTYPE[chain.out_fmt], a.device
    )
    out_k = out.view(torch.uint8) if chain.out_fmt == "e4m3" else out
    if Tk == 0:
        return out
    _grouped_fp8_launch(
        a, w.permute(1, 2, 0), out_k, counts, s_w, s_a, inv, config, chain, Tk, E, N
    )
    return out


def _body_kernel(config: Knobs, chain: Fp8Chain) -> Any:
    """The compiled body of an fp8-class record: the swapped body for a swapped record, the grouped body otherwise."""
    if config.swap_ab:
        return _k.bodies.get_compiled_swapped(config, chain)
    return _k.bodies.get_compiled_grouped(config, chain)


def _scale_vector(s: torch.Tensor) -> torch.Tensor:
    """The unit-stride fp32 vector the kernel reads (the prepared weights' scales already are one)."""
    if s.dtype == torch.float32 and s.dim() == 1 and s.is_contiguous():
        return s
    return s.reshape(-1).to(torch.float32).contiguous()


def _grouped_fp8_launch(
    a: torch.Tensor,
    w3: torch.Tensor,
    out_k: torch.Tensor,
    counts: torch.Tensor,
    s_w: torch.Tensor,
    s_a: torch.Tensor,
    inv: torch.Tensor,
    config: Knobs,
    chain: Fp8Chain,
    Tk: int,
    E: int,
    N: int,
) -> None:
    """The body of ``config`` on prepared operands (:func:`grouped_gemm_fp8`'s launch): ``a [R >= Tk, K]`` (the grouped body
    reads the output's rows, the swapped body's R is free), ``w3 (N, K, E)`` the weight's kernel view, ``out_k`` the output as
    the kernel stores it; the persistent grid is the handle's cluster count clipped to the launch's tile bound. The callers
    validated the operands."""
    if Tk == 0:
        return
    h = launch_handle(a.device, config, ("body", chain), _body_kernel, config, chain)
    if not config.swap_ab and Tk != a.shape[0]:
        a = a[:Tk]
    grid = min(h.clusters, _k.launch_tile_bound(config, Tk, E, N))
    scales = (_scale_vector(s_w), _scale_vector(s_a), _scale_vector(inv))
    if config.swap_ab:
        h.kernel(a.unsqueeze(-1), w3, out_k, counts, *scales, grid)
    else:
        h.kernel(a.unsqueeze(-1), w3, out_k, counts, *scales, grid, h.raster)


def fused_moe_fp8(
    xq: torch.Tensor,
    token_selected_experts: torch.Tensor,
    token_final_scales: torch.Tensor,
    w: MoEWeightsE4M3,
    out: Optional[torch.Tensor] = None,
    config1: Optional[Knobs] = None,
    config2: Optional[Knobs] = None,
    return_intermediates: bool = False,
    plan: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    w_round: bool = False,
):
    """The W8A8 MoE FFN for pre-routed tokens: ``xq [T, H]`` e4m3 (the caller's static quantization, ``x = q / m_x``),
    ``token_selected_experts [T, k]`` int32, ``token_final_scales [T, k]`` fp32; ``out[t] = sum_r w[t, r] * y_r`` with the class's
    chains and rounding (:mod:`.spec_fp8`), the ``k`` slots folded in slot order in fp32 and converted once. ``config1`` /
    ``config2``: the grouped records (any record of the space gives the same bits; the dispatcher's pick by default).
    ``w_round``: the f32 weights enter the fold as their bf16 rounding (the pre-routed packed-word convention), by the combine
    kernel. An id outside ``[0, E)`` is a dropped slot (the term ``+0``), as in the bf16 op."""
    check_weights(w)
    T, H, k, experts, scales, out = _check_fused_inputs(
        "fused_moe_fp8",
        xq,
        token_selected_experts,
        token_final_scales,
        out,
        w.hidden_size,
        torch.float8_e4m3fn,
        ALIGN_E4M3,
        "e4m3",
    )
    E, I = w.num_experts, w.intermediate_size
    check_shape_e4m3(H, I, E)
    if config1 is None or config2 is None:
        from ...gemm.batch_invariant.api import part_of

        sm_count, family = part_of(xq.device)
        c1, c2 = _k.default_configs_fp8(
            T, k, H, I, E, sm_count, family, gated=w.gated, chain1=w.chain1
        )
        config1, config2 = config1 or c1, config2 or c2
    check_records(config1, config2, w, H, I, E)
    if plan is not None:
        plan = check_plan("fused_moe_fp8", plan, T, k, E)
    return _fused_moe_fp8_run(
        xq, experts, scales, w, out, config1, config2, T, H, k, E, I,
        plan=plan, return_intermediates=return_intermediates, w_round=w_round,
    )  # fmt: skip


def check_records(
    config1: Knobs, config2: Knobs, w: MoEWeightsE4M3, H: int, I: int, E: int
) -> None:
    """The two GEMMs' records against the class's record space at the shape (the grouped entry's rule): a record outside
    it -- a caller's, or a hand-made tactic's -- is a host error before anything is compiled or launched."""
    for cfg, N, K, chain in (
        (config1, w.w1q.shape[1], H, w.chain1),
        (config2, H, I, GEMM2_CHAIN),
    ):
        if not _accepted(cfg, N, K, E, chain):
            raise ValueError(
                f"fused_moe_fp8: the record {cfg.describe()} does not implement (N={N}, K={K}, E={E}, "
                f"{chain.describe()}); the shape's records are `all_valid_configs_fp8` / `all_valid_configs_swapped_fp8`"
            )


def _weight_operands(w: MoEWeightsE4M3) -> tuple:
    """The fused launch's operands of the weights alone: the two weights' kernel views ``(N, K, E)`` and GEMM1's chain."""
    return w.w1q.permute(1, 2, 0), w.w2q.permute(1, 2, 0), w.chain1


def _fused_moe_fp8_run(
    xq: torch.Tensor,
    experts: torch.Tensor,
    scales: torch.Tensor,
    w: MoEWeightsE4M3,
    out: torch.Tensor,
    config1: Knobs,
    config2: Knobs,
    T: int,
    H: int,
    k: int,
    E: int,
    I: int,
    *,
    plan: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    return_intermediates: bool = False,
    w_round: bool = False,
):
    """:func:`fused_moe_fp8` on validated operands with the records chosen: the runner's launch (its pack proved every rule
    the public entry checks, so nothing is checked twice per call) and the public entry's body."""
    counts, dest, src = (
        plan if plan is not None else _permute_plan_run(experts.reshape(-1), T, k, E, 1, False, 128)
    )  # fmt: skip  # ``plan``: ``route_plan``'s outputs, the same integers
    Tk = T * k
    pad1, pad2 = swapped_pads(config1, config2)
    dev = xq.device
    x_buf, x_perm = gather_rows(xq, src, k, Tk, pad1, "e4m3")
    a_buf = torch.empty(Tk + pad2, I, dtype=torch.float8_e4m3fn, device=dev)
    a = a_buf[:Tk]
    w1_3, w2_3, chain1 = launch_operands(w, _weight_operands)
    _grouped_fp8_launch(
        x_buf, w1_3, a.view(torch.uint8), counts, w.s_w1, w.s_x, w.m_inter,
        config1, chain1, Tk, E, w.w1q.shape[1],
    )  # fmt: skip  # [Tk, I] e4m3
    y = torch.empty(Tk, H, dtype=torch.bfloat16, device=dev)
    _grouped_fp8_launch(
        a_buf, w2_3, y, counts, w.s_w2, w.s_inter, w.m_inter,
        config2, GEMM2_CHAIN, Tk, E, H,
    )  # fmt: skip  # [Tk, H] bf16
    combine_rows(y, dest, scales, out, k, w_round)
    if return_intermediates:
        return out, dict(
            counts=counts,
            dest=dest,
            src=src,
            x_perm=x_perm,
            a=a,
            y=y,
            config1=config1,
            config2=config2,
        )
    return out
