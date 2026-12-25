# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Public entry points of the multi-head latent MoE."""

import functools
import importlib
import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from ...api_logging import flashinfer_api
from ...trace.templates.multi_head_latent_moe import multi_head_latent_moe_trace
from . import _combine_cute, _route_cute

BACKENDS = ("auto", "sm90", "sm100", "sm120")
_ARCH_BACKENDS = {
    9: "sm90",
    10: "sm100",
    12: "sm120",
}  # compute capability major -> CuTe DSL backend


@dataclass(frozen=True)
class MultiHeadLatentMoEWeights:
    """Kernel-layout weights from :func:`prepare_weights`; ``experts`` holds the chosen backend's own expert layout."""

    backend: str
    router3: torch.Tensor
    experts: Tuple[torch.Tensor, ...]
    inter: int
    localized_experts: Optional[
        Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]
    ] = None


@functools.cache
def _load(backend: str):
    """The CuTe DSL backend modules (``_sm90``, ``_sm100``, ``_sm120``) are imported only when used."""
    return importlib.import_module(f"._{backend}", __package__)


def _supports(backend: str, dim: int, inter: int, experts: int, device) -> bool:
    try:
        return getattr(_load(backend), f"supports_{backend}")(
            dim, inter, experts, device
        )
    except ImportError:  # no nvidia-cutlass-dsl
        return False


def _device_backend(device) -> str:
    """The CuTe DSL backend of ``device``'s architecture; raises for any other GPU."""
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError(f"multi_head_latent_moe needs a CUDA device, got {device}")
    return _cuda_backend(
        device.index if device.index is not None else torch.cuda.current_device()
    )


@functools.cache
def _cuda_backend(device_index: int) -> str:
    major, minor = torch.cuda.get_device_capability(device_index)
    arch = _ARCH_BACKENDS.get(major)
    if arch is None:
        raise NotImplementedError(
            f"multi_head_latent_moe supports SM90, SM100 (B200 / B300) and SM120 / SM121 GPUs, got compute capability "
            f"{major}.{minor}"
        )
    return arch


def _resolve_backend(backend: str, dim: int, inter: int, experts: int, device) -> str:
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    arch = _device_backend(device)
    if backend not in ("auto", arch):
        raise ValueError(
            f"backend {backend!r} cannot run on {device} (its backend is {arch!r})"
        )
    if not _supports(arch, dim, inter, experts, device):
        raise ValueError(
            f"backend {arch!r} does not support D={dim}, I={inter}, E={experts} on {device}"
        )
    return arch


def prepare_weights(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    router_weight: torch.Tensor,
    backend: str = "auto",
    localize_experts: Optional[bool] = None,
) -> MultiHeadLatentMoEWeights:
    """Checkpoint layout -> kernel layout, once at load time.

    ``w_gate`` / ``w_up`` [H*E, D, I] and ``w_down`` [H*E, I, D] bf16 (``y = x @ W``), ``router_weight`` fp32 [H, E, D].
    ``backend``: ``"auto"`` (the CuTe DSL backend of this GPU) or its name (``"sm90"``, ``"sm100"``, ``"sm120"``); another
    architecture's backend or an unsupported shape (SM120: D = 256; SM100: D % 128 == 0, I % 128 == 0; SM90: see
    ``_sm90.supports_sm90``) raises ``ValueError``, an unsupported GPU ``NotImplementedError``.
    ``localize_experts``: on SM100, pin expert halves to locality domain 0 / 1 for the 2-GEMM path (``None`` enables
    automatically for non-fused SM100 shapes when CUDA 13.4 locality domains are available; ``False`` disables).
    """
    _, experts, dim = router_weight.shape
    inter = w_gate.shape[-1]
    backend = _resolve_backend(backend, dim, inter, experts, w_gate.device)
    backend_mod = _load(backend)
    prepared = getattr(backend_mod, f"prepare_{backend}_weights")(w_gate, w_up, w_down)
    expert_weights = prepared if isinstance(prepared, tuple) else (prepared,)
    localized_experts = None
    if backend == "sm100" and localize_experts is not False:
        want_localized = (
            localize_experts is True or not backend_mod.supports_fused_sm100(dim, inter)
        )
        if want_localized:
            from . import _sm100_locality

            localized_experts = _sm100_locality.prepare_localized_sm100_weights(
                expert_weights[0], expert_weights[1], strict=(localize_experts is True)
            )
            if localized_experts is not None and not backend_mod.supports_fused_sm100(
                dim, inter
            ):
                expert_weights = ()
    return MultiHeadLatentMoEWeights(
        backend,
        _route_cute.split_router_weight(router_weight),
        expert_weights,
        inter,
        localized_experts,
    )


def _check_weights(
    weights: MultiHeadLatentMoEWeights, heads: int, dim: int, device
) -> None:
    """Shape / dtype / layout / device checks of ``weights`` against x [T, H, D] on ``device``. A full check runs once per
    (weights object, H, D, device); later calls with the same key reuse it (the dataclass is frozen and its tensors are
    validated as contiguous, so their metadata cannot change without replacing the object)."""
    key = (heads, dim, device)
    if weights.__dict__.get("_checked") == key:
        return
    if dim < 64 or dim & (dim - 1):
        raise ValueError(f"head dim D={dim} must be a power of two >= 64")
    router3 = weights.router3
    if (
        router3.dtype != torch.bfloat16
        or router3.dim() != 4
        or router3.shape[0] != 3
        or router3.shape[1] != heads
        or router3.shape[3] != dim
    ):
        raise ValueError(
            f"router3 must be bf16 [3, H={heads}, E, D={dim}] from prepare_weights, got {tuple(router3.shape)}"
        )
    experts = router3.shape[2]
    groups, inter = heads * experts, weights.inter
    if weights.backend not in _ARCH_BACKENDS.values():
        raise ValueError(
            f"weights.backend must be one of {tuple(_ARCH_BACKENDS.values())}, got {weights.backend!r}"
        )
    arch = _device_backend(device)
    if weights.backend != arch:
        raise ValueError(
            f"weights were prepared for backend {weights.backend!r}, but {device} runs {arch!r}"
        )
    if weights.localized_experts is not None:
        if weights.backend != "sm100" or len(weights.localized_experts) != 2:
            raise ValueError(
                "localized_experts is only valid for SM100 with 2 locality-domain shards"
            )
        g0 = weights.localized_experts[0][0].shape[0]
        g1 = weights.localized_experts[1][0].shape[0]
        if g0 + g1 != groups or g0 < 1 or g1 < 1:
            raise ValueError(
                f"localized_experts group counts ({g0}, {g1}) must sum to {groups}"
            )
        for d, (w13_d, w2_d) in enumerate(weights.localized_experts):
            gd = g0 if d == 0 else g1
            expected = ((gd, 2 * inter, dim), (gd, dim, inter))
            got_d = (tuple(w13_d.shape), tuple(w2_d.shape))
            if (
                got_d != expected
                or w13_d.dtype != torch.bfloat16
                or w2_d.dtype != torch.bfloat16
            ):
                raise ValueError(
                    f"localized_experts[{d}] must be bf16 {expected}, got {got_d}"
                )
            for t in (w13_d, w2_d):
                if t.device != device or not t.is_contiguous():
                    raise ValueError(
                        f"localized_experts[{d}] must be contiguous on {device}"
                    )
    if weights.experts or weights.localized_experts is None:
        shapes = {  # see prepare_sm90_weights / prepare_sm100_weights / prepare_sm120_weights
            "sm90": ((groups, 2 * inter, dim), (groups, dim, inter)),
            "sm100": ((groups, 2 * inter, dim), (groups, dim, inter)),
            "sm120": ((groups, inter // 16, 12288),),
        }[weights.backend]
        got = tuple(tuple(w.shape) for w in weights.experts)
        if got != shapes or any(w.dtype != torch.bfloat16 for w in weights.experts):
            raise ValueError(
                f"expert weights must be bf16 {shapes} for backend {weights.backend!r}, got {got}"
            )
        for name, t in (
            ("router3", router3),
            *(("experts", w) for w in weights.experts),
        ):
            if t.device != device or not t.is_contiguous():
                raise ValueError(f"{name} must be a contiguous tensor on {device}")
    elif router3.device != device or not router3.is_contiguous():
        raise ValueError(f"router3 must be a contiguous tensor on {device}")
    object.__setattr__(weights, "_checked", key)


@flashinfer_api(trace=multi_head_latent_moe_trace)
def multi_head_latent_moe(
    x: torch.Tensor,
    weights: MultiHeadLatentMoEWeights,
    expert_bias: torch.Tensor,
    *,
    top_k: int,
    route_scale: float = 1.0,
    norm_eps: float = 1e-12,
    swiglu_alpha: float = 1.702,
    swiglu_limit: float = 7.0,
    return_routing: bool = False,
):
    """Run the routed experts of a MAGI-2 multi-head latent MoE layer.

    Each head is an independent latent MoE. The router computes sigmoid scores
    in float32 and breaks ties in favor of the lower expert index. Each expert
    applies ``g * sigmoid(swiglu_alpha * g) * (u + 1)`` to the clamped gate
    and up projections and stores its output in bfloat16. The final weighted
    sum accumulates in float32 in a fixed order and rounds once to bfloat16.
    The output is bitwise deterministic and batch invariant.

    Parameters
    ----------
    x : torch.Tensor
        Bfloat16 CUDA activations of shape ``(T, H, D)`` for T tokens, H local
        heads and D channels per head.
    weights : MultiHeadLatentMoEWeights
        Router and expert weights prepared for the device and head dimensions
        of ``x`` by :func:`flashinfer.fused_moe.prepare_multi_head_latent_moe_weights`.
    expert_bias : torch.Tensor
        Contiguous float32 tensor of shape ``(H, E)`` on the same device as
        ``x``, where E is the number of experts per head. The bias affects
        expert selection only. Routing weights use the unbiased scores.
    top_k : int
        Number of experts selected per token and head, from 1 to min(E, 32).
    route_scale : float, optional
        Finite multiplier applied to the normalized routing weights. Defaults to 1.0.
    norm_eps : float, optional
        Positive finite lower bound for the sum of selected scores used as the
        normalization denominator. Defaults to 1e-12.
    swiglu_alpha : float, optional
        Finite multiplier for the clamped gate in the SwiGLU sigmoid, evaluated
        with ``tanh.approx``. Defaults to 1.702.
    swiglu_limit : float, optional
        Positive upper bound on the gate and on the absolute value of the up
        projection. Positive infinity disables clamping. Defaults to 7.0.
    return_routing : bool, optional
        Include the selected expert indices and routing weights. Defaults to False.

    Returns
    -------
    torch.Tensor or tuple of torch.Tensor
        The bfloat16 output of shape ``(T, H, D)``. With ``return_routing=True``,
        returns ``(out, idx, probs)``, where ``idx`` (int32) and ``probs`` (float32)
        have shape ``(T, H, top_k)``. The routing weights include ``route_scale``.
    """
    if x.dim() != 3 or x.dtype != torch.bfloat16 or not x.is_cuda:
        raise ValueError("x must be a bf16 CUDA tensor [T, H, D]")
    tokens, heads, dim = x.shape
    device = x.device
    _check_weights(weights, heads, dim, device)
    experts = weights.router3.shape[2]
    if (
        expert_bias.dtype != torch.float32
        or expert_bias.shape != (heads, experts)
        or expert_bias.device != device
        or not expert_bias.is_contiguous()
    ):
        raise ValueError(
            f"expert_bias must be a contiguous fp32 [H={heads}, E={experts}] tensor on {device}, got "
            f"{expert_bias.dtype} {tuple(expert_bias.shape)} on {expert_bias.device}"
        )
    if not 1 <= top_k <= experts:
        raise ValueError(f"top_k={top_k} must be in [1, E={experts}]")
    if not swiglu_limit > 0:  # also NaN; +inf is allowed and disables the clamp
        raise ValueError(
            f"swiglu_limit must be > 0 (inf disables the clamp), got {swiglu_limit}"
        )
    if not math.isfinite(swiglu_alpha):
        raise ValueError(f"swiglu_alpha must be finite, got {swiglu_alpha}")
    if not math.isfinite(route_scale):
        raise ValueError(f"route_scale must be finite, got {route_scale}")
    if not (math.isfinite(norm_eps) and norm_eps > 0):
        raise ValueError(f"norm_eps must be finite and > 0, got {norm_eps}")
    backend = _load(weights.backend)
    # Both routing and expert gathers use 16-byte vector copies.
    x = x.contiguous()
    if x.data_ptr() % 16:
        x = x.clone()
    if (
        weights.backend == "sm100"
        and weights.localized_experts is not None
        and not (backend.USE_FUSED and backend.supports_fused_sm100(dim, weights.inter))
    ):
        from . import _sm100_locality

        out, idx, probs = _sm100_locality.run_localized_2gemm_sm100(
            x,
            weights.router3,
            expert_bias,
            weights.localized_experts,
            top_k=top_k,
            route_scale=route_scale,
            norm_eps=norm_eps,
            alpha=swiglu_alpha,
            limit=swiglu_limit,
        )
        if return_routing:
            return out, idx.view(tokens, heads, top_k), probs.view(tokens, heads, top_k)
        return out
    units = getattr(backend, "needs_units", None)
    units = units is not None and units(dim, weights.inter)
    need_work_cnt = getattr(backend, "needs_work_cnt", None)
    need_work_cnt = need_work_cnt is not None and need_work_cnt(dim, weights.inter)
    select_bm = getattr(backend, "select_block_m", None)
    bm = (
        select_bm(tokens, top_k, experts, dim, weights.inter)
        if select_bm is not None
        else backend.BLOCK_M
    )
    idx, probs, pos, blk_e, m_max, nvb, src, *plan_extra = _route_cute.route_plan(
        x,
        weights.router3,
        expert_bias,
        top_k,
        route_scale,
        bm,
        norm_eps,
        units,
        need_work_cnt,
    )
    x_rows = x.view(tokens * heads, dim)
    run_experts = getattr(backend, f"run_experts_{weights.backend}")
    extra = {}
    ei = 0
    if units:
        extra["units"] = plan_extra[ei]
        ei += 1
    if need_work_cnt:
        extra["work_cnt"] = plan_extra[ei]
    if select_bm is not None:
        extra["bm"] = bm
    y = run_experts(
        x_rows,
        src,
        blk_e,
        nvb,
        *weights.experts,
        m_max,
        swiglu_alpha,
        swiglu_limit,
        **extra,
    )
    out = torch.empty((tokens * heads, dim), dtype=torch.bfloat16, device=device)
    _combine_cute.combine(y, pos, probs, out)
    out = out.view(tokens, heads, dim)
    if return_routing:
        return out, idx.view(tokens, heads, top_k), probs.view(tokens, heads, top_k)
    return out
