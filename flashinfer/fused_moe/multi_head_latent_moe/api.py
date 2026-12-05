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


@dataclass(frozen=True)
class EPCombineTarget:
    """For expert parallelism within one node. Makes :func:`multi_head_latent_moe` store its result straight into
    the token owners' buffers instead of returning ``out``.

    ``x`` is then the rank-major EP-dispatched input [n * tokens_per_rank, local_heads, D] (tokens
    [q * tokens_per_rank, (q + 1) * tokens_per_rank) belong to rank q). Output row (token t, local head h) is stored at
    element ``((t % tokens_per_rank) * heads + head0 + h) * D`` of the bf16 buffer at device address ``bases[t //
    tokens_per_rank]`` (rank q's [tokens_per_rank, heads, D] output, the layout of an EP undispatch; ``head0`` = this
    rank's first head). ``bases`` int64 [n] on the op's device: peer-mapped addresses (e.g. symmetric memory), 16-byte
    aligned. Every output row is stored exactly once with the same arithmetic as the default path (bitwise identical).
    The op does NOT synchronise across ranks: the caller must make sure the owners' buffers are free before the call
    and signal the owners after it on the same stream (e.g. cuStreamWriteValue32, whose default memory barrier orders
    the combine kernel's NVLink stores before the flag), and the owners must wait for every writer's flag."""

    bases: torch.Tensor
    tokens_per_rank: int
    heads: int
    head0: int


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
) -> MultiHeadLatentMoEWeights:
    """Checkpoint layout -> kernel layout, once at load time.

    ``w_gate`` / ``w_up`` [H*E, D, I] and ``w_down`` [H*E, I, D] bf16 (``y = x @ W``), ``router_weight`` fp32 [H, E, D].
    ``backend``: ``"auto"`` (the CuTe DSL backend of this GPU) or its name (``"sm90"``, ``"sm100"``, ``"sm120"``); another
    architecture's backend or an unsupported shape (SM120: D = 256; SM100: D % 128 == 0, I % 128 == 0; SM90: see
    ``_sm90.supports_sm90``) raises ``ValueError``, an unsupported GPU ``NotImplementedError``.
    """
    _, experts, dim = router_weight.shape
    inter = w_gate.shape[-1]
    backend = _resolve_backend(backend, dim, inter, experts, w_gate.device)
    prepared = getattr(_load(backend), f"prepare_{backend}_weights")(
        w_gate, w_up, w_down
    )
    expert_weights = prepared if isinstance(prepared, tuple) else (prepared,)
    return MultiHeadLatentMoEWeights(
        backend, _route_cute.split_router_weight(router_weight), expert_weights, inter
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
    for name, t in (("router3", router3), *(("experts", w) for w in weights.experts)):
        if t.device != device or not t.is_contiguous():
            raise ValueError(f"{name} must be a contiguous tensor on {device}")
    object.__setattr__(weights, "_checked", key)


def _validate_moe_args(
    weights,
    expert_bias,
    heads,
    dim,
    device,
    top_k,
    route_scale,
    norm_eps,
    swiglu_alpha,
    swiglu_limit,
):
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


@flashinfer_api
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
    ep_combine: Optional[EPCombineTarget] = None,
):
    """Routed experts of a multi-head latent MoE layer (MAGI-2; one head is a plain latent MoE).

    ``x`` [T, H, D] bf16; ``weights`` from :func:`prepare_weights`; ``expert_bias`` fp32 [H, E] (steers the selection only).
    Per head: fp32 sigmoid router, top-k (ties to the lower expert index), weights
    ``score / max(sum(score), norm_eps) * route_scale``, clamped SwiGLU experts
    ``min(g, limit) * sigmoid(alpha * min(g, limit)) * (clamp(u, -limit, limit) + 1)``, fixed-order fp32 weighted sum, one
    bf16 rounding. Unweighted expert outputs (slot rows) are stored in bf16, the precision class of other BF16 MoE kernels;
    the SwiGLU sigmoid uses ``tanh.approx``. The output is bitwise deterministic and batch invariant.
    Returns ``out`` [T, H, D] bf16 (and ``idx`` int32, ``probs`` fp32 [T, H, K] if ``return_routing``).
    Pass an ``ep_combine`` target to store output in mapped owner buffers and return ``None`` for ``out``.
    :class:`MultiHeadLatentMoEEP` manages dispatch, mapped buffers and synchronization.
    """
    if x.dim() != 3 or x.dtype != torch.bfloat16 or not x.is_cuda:
        raise ValueError("x must be a bf16 CUDA tensor [T, H, D]")
    tokens, heads, dim = x.shape
    device = x.device
    _validate_moe_args(
        weights,
        expert_bias,
        heads,
        dim,
        device,
        top_k,
        route_scale,
        norm_eps,
        swiglu_alpha,
        swiglu_limit,
    )
    backend = _load(weights.backend)
    units = getattr(backend, "needs_units", None)
    units = units is not None and units(dim, weights.inter)
    idx, probs, pos, blk_e, m_max, nvb, src, *pair = _route_cute.route_plan(
        x,
        weights.router3,
        expert_bias,
        top_k,
        route_scale,
        backend.BLOCK_M,
        norm_eps,
        units,
    )
    x_rows = x.reshape(tokens * heads, dim).contiguous()
    run_experts = getattr(backend, f"run_experts_{weights.backend}")
    y = run_experts(
        x_rows,
        src,
        blk_e,
        nvb,
        *weights.experts,
        m_max,
        swiglu_alpha,
        swiglu_limit,
        **({"units": pair[0]} if units else {}),
    )
    if ep_combine is not None:
        _combine_cute.combine_to_owners(
            y,
            pos,
            probs,
            ep_combine.bases,
            local_heads=heads,
            heads=ep_combine.heads,
            head0=ep_combine.head0,
            tokens_per_rank=ep_combine.tokens_per_rank,
        )
        out = None
    else:
        out = torch.empty((tokens * heads, dim), dtype=torch.bfloat16, device=device)
        _combine_cute.combine(y, pos, probs, out)
        out = out.view(tokens, heads, dim)
    if return_routing:
        return out, idx.view(tokens, heads, top_k), probs.view(tokens, heads, top_k)
    return out
