# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only declarative static support table and validator for batch-invariant MoE backends.

Kept outside ``spec.py`` so ``flashinfer.batch_invariant.jit.module_sources``
(which walks relative imports starting from ``blocks/`` -> ``spec.py``) never
pulls host runner modules into the compiled kernel source closure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from .spec import MAX_E, MAX_TOP_K, MOE_ARCHS, activation_of

_EP_REFUSAL_SINGLE = (
    "the full expert set (the class's EP form is not part of this backend)"
)
_EP_REFUSAL_GROUP = (
    "the full expert set (the classes' EP form is not part of this backend)"
)
_MXFP8_SWIZZLE_REFUSAL = (
    "the token-major linear scale layout of the canonical MXFP8 pack "
    "(swizzled_scale_factors unset or False)"
)
_FP4_ROW_RULE = (
    "positive multiples of 32 (16-byte rows of the quantized activations and weights)"
)
_FP4_K_SPLIT_RULE = "unsplit expert weights (the dense class would K-split this shape)"
_MX_PER_TOKEN_REFUSAL = (
    "no per-token scale (the MX pairs' scales are the block scales alone)"
)


@dataclass(frozen=True)
class StaticSupportSpec:
    """Declarative CPU-only capability record for one batch-invariant MoE quant pair."""

    backend_key: str
    config_name: str
    cls: str
    quant_pair: Tuple[str, str]
    align: int
    row_rule: str
    archs: Tuple[int, ...] = MOE_ARCHS
    arch_granule: Tuple[Tuple[int, int], ...] = ()
    supports_ep: bool = False
    ep_rule: str = _EP_REFUSAL_SINGLE
    supports_unfinalized: bool = False
    supports_per_token_scale: bool = False
    per_token_scale_rule: Optional[str] = None
    supports_swizzled_scales: bool = True
    swizzled_scale_rule: Optional[str] = None
    intermediate_modes: Tuple[str, ...] = ()
    k_split_fmt: Optional[str] = None
    arch_k_split_fmt: Tuple[Tuple[int, str], ...] = ()
    k_split_rule: str = _FP4_K_SPLIT_RULE


STATIC_SUPPORT_SPECS: Tuple[StaticSupportSpec, ...] = (
    StaticSupportSpec(
        backend_key="batch_invariant_bf16",
        config_name="BatchInvariantBf16Config",
        cls="moe.bf16",
        quant_pair=("BF16", "BF16"),
        align=8,
        row_rule="a positive multiple of 8 (16-byte bf16 rows)",
        supports_ep=True,
        ep_rule="",
        supports_unfinalized=True,
    ),
    StaticSupportSpec(
        backend_key="batch_invariant_fp8_per_tensor",
        config_name="BatchInvariantFp8PerTensorConfig",
        cls="moe.e4m3",
        quant_pair=("FP8PerTensor", "FP8PerTensor"),
        align=16,
        row_rule="a positive multiple of 16 (16-byte e4m3 rows)",
    ),
    StaticSupportSpec(
        backend_key="batch_invariant_fp8_block",
        config_name="BatchInvariantFp8BlockConfig",
        cls="moe.mxfp8",
        quant_pair=("MXFP8", "MXFP8"),
        align=32,
        row_rule="a positive multiple of 32 (whole UE8M0 scale blocks)",
        ep_rule=_EP_REFUSAL_GROUP,
        supports_swizzled_scales=False,
        swizzled_scale_rule=_MXFP8_SWIZZLE_REFUSAL,
        k_split_fmt="mxfp8",
        k_split_rule=(
            "weight shapes the dense MXFP8 class folds in one chunk "
            "(the grouped class takes unsplit weights)"
        ),
    ),
    StaticSupportSpec(
        backend_key="batch_invariant_fp8_block",
        config_name="BatchInvariantFp8BlockConfig",
        cls="moe.e4m3bs",
        quant_pair=("DeepSeekFp8", "DeepSeekFp8"),
        align=128,
        row_rule=(
            "a positive multiple of 128 "
            "(whole smem stages of scale blocks of the intermediate and of both weights)"
        ),
        ep_rule=_EP_REFUSAL_GROUP,
        supports_swizzled_scales=False,
        swizzled_scale_rule=(
            "the [hidden_size / block, num_tokens] fp32 block scales of the DeepSeek pair "
            "(swizzled_scale_factors unset or False)"
        ),
    ),
    StaticSupportSpec(
        backend_key="batch_invariant_fp4",
        config_name="BatchInvariantFp4Config",
        cls="moe.nvfp4",
        quant_pair=("NVFP4", "NVFP4"),
        align=32,
        row_rule=_FP4_ROW_RULE,
        supports_per_token_scale=True,
        intermediate_modes=("per_token", "static"),
        k_split_fmt="nvfp4",
    ),
    StaticSupportSpec(
        backend_key="batch_invariant_fp4",
        config_name="BatchInvariantFp4Config",
        cls="moe.mxfp4",
        quant_pair=("MXFP4", "MXFP4"),
        align=32,
        row_rule=_FP4_ROW_RULE,
        per_token_scale_rule=_MX_PER_TOKEN_REFUSAL,
        intermediate_modes=("per_token",),
        k_split_fmt="mxfp4",
    ),
    StaticSupportSpec(
        backend_key="batch_invariant_fp4",
        config_name="BatchInvariantFp4Config",
        cls="moe.mxfp4w8a",
        quant_pair=("MXFP4", "MXFP8"),
        align=32,
        row_rule=_FP4_ROW_RULE,
        arch_granule=((100, 128), (103, 128)),
        per_token_scale_rule=_MX_PER_TOKEN_REFUSAL,
        supports_swizzled_scales=False,
        swizzled_scale_rule=_MXFP8_SWIZZLE_REFUSAL,
        intermediate_modes=("per_token",),
        k_split_fmt="mxfp4w8a",
        arch_k_split_fmt=((107, "mxfp4w8a_k64"),),
    ),
    StaticSupportSpec(
        backend_key="batch_invariant_w4a16",
        config_name="BatchInvariantW4A16Config",
        cls="moe.w4a16",
        quant_pair=("MXFP4", "BF16"),
        align=128,
        row_rule=(
            "a positive multiple of 128 "
            "(whole 128-element decode stages of the MXFP4 weight)"
        ),
        supports_ep=True,
        ep_rule="",
        supports_unfinalized=True,
        per_token_scale_rule="no activation scale (bf16 activations)",
        supports_swizzled_scales=False,
        swizzled_scale_rule=(
            "the row-major UE8M0 weight scales of prepare_weights / "
            "prepare_quantized_weights (the flag unset or False)"
        ),
    ),
)

_BACKEND_CLS: Dict[str, str] = {
    "batch_invariant_bf16": "moe.bf16",
    "batch_invariant_fp8_per_tensor": "moe.e4m3",
    "batch_invariant_fp8_block": "moe.fp8_block",
    "batch_invariant_fp4": "moe.fp4",
    "batch_invariant_w4a16": "moe.w4a16",
}


def _specs_for_backend(backend_key: str) -> Tuple[StaticSupportSpec, ...]:
    return tuple(s for s in STATIC_SUPPORT_SPECS if s.backend_key == backend_key)


def format_support_table() -> str:
    """Render :data:`STATIC_SUPPORT_SPECS` as a Markdown support matrix."""
    headers = (
        "Config",
        "Quantization",
        "Archs",
        "Align (H, I)",
        "EP",
        "Unfinalized",
        "Per-token scale",
        "Swizzled scales",
        "Intermediate",
        "Unsplit K check",
    )
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for s in STATIC_SUPPORT_SPECS:
        archs = ", ".join(f"SM{a}" for a in s.archs)
        align = str(s.align)
        if s.arch_granule:
            extra = ", ".join(f"SM{a}:{g}" for a, g in s.arch_granule)
            align = f"{align} ({extra})"
        inter = ", ".join(f"`{m}`" for m in s.intermediate_modes) or "-"
        k_check = "yes" if s.k_split_fmt else "no"
        row = (
            f"`{s.config_name}`",
            f"`{s.quant_pair[0]}×{s.quant_pair[1]}`",
            archs,
            align,
            "yes" if s.supports_ep else "no",
            "yes" if s.supports_unfinalized else "no",
            "yes" if s.supports_per_token_scale else "no",
            "yes" if s.supports_swizzled_scales else "no",
            inter,
            k_check,
        )
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _resolve_spec(
    backend_key: str,
    quant: Any,
    allowed_pairs: Optional[Tuple[Tuple[Any, Any], ...]] = None,
) -> StaticSupportSpec:
    specs = _specs_for_backend(backend_key)
    pair_key = (quant.weight.name, quant.activation.name)
    if allowed_pairs is not None:
        allowed_keys = tuple((w.name, a.name) for w, a in allowed_pairs)
        specs = tuple(s for s in specs if s.quant_pair in allowed_keys)
        if pair_key not in allowed_keys:
            cls = specs[0].cls if len(specs) == 1 else _BACKEND_CLS[backend_key]
            raise NotImplementedError(
                f"{cls} does not support weight={quant.weight.name}, "
                f"activation={quant.activation.name}."
            )
    for spec in specs:
        if spec.quant_pair == pair_key:
            return spec
    if backend_key == "batch_invariant_fp4":
        from .runner_fp4 import unsupported_pair

        raise unsupported_pair(quant)
    if backend_key == "batch_invariant_fp8_block":
        from .runner_fp8_block import unsupported_pair as fp8_block_unsupported_pair

        raise fp8_block_unsupported_pair(quant)
    raise NotImplementedError(
        f"{_BACKEND_CLS[backend_key]} does not support weight={quant.weight.name}, "
        f"activation={quant.activation.name}."
    )


def _validate_static_support(
    backend_key: str,
    arch: Optional[int],
    config: Optional[Any],
    *,
    intermediate: Optional[str],
    allowed_pairs: Optional[Tuple[Tuple[Any, Any], ...]],
) -> None:
    from ...batch_invariant.support import unsupported
    from ...gemm.batch_invariant.schedule import chunks_for
    from ..api import _UNSET, QuantFormat

    if backend_key not in _BACKEND_CLS:
        raise ValueError(f"Unknown batch-invariant MoE backend: {backend_key!r}")
    if config is None:
        if arch is not None:
            supported_archs = sorted(
                {a for s in _specs_for_backend(backend_key) for a in s.archs}
            )
            if arch not in supported_archs:
                raise unsupported(
                    _BACKEND_CLS[backend_key],
                    f"architecture sm_{arch}",
                    " / ".join(f"SM{a}" for a in supported_archs),
                )
        return

    quant = config.quant
    experts = config.experts
    routing = config.routing
    spec = _resolve_spec(backend_key, quant, allowed_pairs=allowed_pairs)
    cls = spec.cls

    if arch is not None and arch not in spec.archs:
        raise unsupported(
            cls,
            f"architecture sm_{arch}",
            " / ".join(f"SM{a}" for a in spec.archs),
        )

    if spec.intermediate_modes:
        if intermediate is None:
            cands = [c for c in config.backend if hasattr(c, "intermediate")]
            intermediate = cands[0].intermediate if cands else "per_token"
        if intermediate not in ("per_token", "static"):
            raise ValueError(
                "BatchInvariantFp4Config.intermediate must be 'per_token' or 'static', "
                f"got {intermediate!r}."
            )

    if not spec.supports_ep and (
        experts.local_expert_offset
        or experts.local_num_experts not in (None, 0, routing.num_experts)
    ):
        raise unsupported(
            cls,
            "expert-parallel shards (local_expert_offset / local_num_experts)",
            spec.ep_rule,
        )
    e_off = int(experts.local_expert_offset)
    e_local = int(
        routing.num_experts
        if experts.local_num_experts is None
        else experts.local_num_experts
    )
    if not (e_off >= 0 and e_local >= 1 and e_off + e_local <= routing.num_experts):
        raise unsupported(
            cls,
            f"local experts [{e_off}, {e_off + e_local}) of {routing.num_experts}",
            "a local expert range inside [0, num_experts)",
        )
    if quant.output != QuantFormat.BF16:
        raise NotImplementedError(
            f"{cls} does not support output={quant.output.name}; supported outputs are BF16."
        )
    if experts.num_fused_shared_experts:
        raise NotImplementedError(
            f"{cls} does not support fused shared experts "
            f"(num_fused_shared_experts={experts.num_fused_shared_experts})."
        )
    if quant.nvfp4_4over6 is not _UNSET:
        raise NotImplementedError(
            f"{cls} cannot honor an explicit QuantConfig.nvfp4_4over6={quant.nvfp4_4over6!r}."
        )
    if quant.per_token_scale and not spec.supports_per_token_scale:
        if spec.per_token_scale_rule is not None:
            raise unsupported(
                cls, "QuantConfig(per_token_scale=True)", spec.per_token_scale_rule
            )
        raise NotImplementedError(f"{cls} does not support per_token_scale=True.")
    if spec.intermediate_modes and intermediate not in spec.intermediate_modes:
        raise unsupported(
            cls,
            f"BatchInvariantFp4Config(intermediate={intermediate!r})",
            "the intermediate quantized per 32-element block by the class itself "
            "(the static class is the NVFP4 pair's)",
        )
    if not spec.supports_swizzled_scales and quant.swizzled_scale_factors is True:
        raise unsupported(
            cls,
            "QuantConfig(swizzled_scale_factors=True)",
            spec.swizzled_scale_rule or "",
        )
    try:
        act = activation_of(config.activation)
    except ValueError as e:
        raise unsupported(
            cls,
            f"activation {config.activation!r}",
            "one of the layer's typed activations",
        ) from e

    H = experts.hidden_size
    I = experts.intermediate_size
    E = routing.num_experts
    k = routing.top_k
    is_fp4 = spec.backend_key == "batch_invariant_fp4"

    if I <= 0 or I % spec.align:
        what = (
            f"hidden size {H} / intermediate size {I} (H={H}, I={I}, E={E}, k={k})"
            if is_fp4 and H is not None
            else f"intermediate size {I} (I={I}, E={E}, k={k})"
            if is_fp4
            else f"intermediate_size {I}"
        )
        raise unsupported(cls, what, spec.row_rule)
    if H is not None and (H <= 0 or H % spec.align):
        what = (
            f"hidden size {H} / intermediate size {I} (H={H}, I={I}, E={E}, k={k})"
            if is_fp4
            else f"hidden_size {H}"
        )
        raise unsupported(cls, what, spec.row_rule)

    gran = (
        dict(spec.arch_granule).get(arch, spec.align)
        if arch is not None
        else spec.align
    )
    if gran != spec.align and (I % gran or (H is not None and H % gran)):
        in_fmt = (
            dict(spec.arch_k_split_fmt).get(arch, spec.k_split_fmt)
            if arch is not None
            else spec.k_split_fmt
        )
        what = (
            f"hidden size {H} / intermediate size {I} on the {in_fmt} class "
            f"(H={H}, I={I}, E={E}, k={k})"
            if H is not None
            else f"intermediate size {I} on the {in_fmt} class (I={I}, E={E}, k={k})"
        )
        raise unsupported(
            cls,
            what,
            f"multiples of {gran} (the SM100 / SM103 instruction reads the e2m1 weight "
            f"through the TMA's unpacking format in {gran}-element runs)",
        )

    if not 1 <= E <= MAX_E:
        what = (
            f"{E} experts ("
            + (f"H={H}, " if H is not None else "")
            + f"I={I}, E={E}, k={k})"
            if is_fp4
            else f"num_experts {E}"
        )
        raise unsupported(cls, what, f"1 <= num_experts <= {MAX_E}")
    if not 1 <= k <= min(E, MAX_TOP_K):
        what = (
            f"top_k {k} ("
            + (f"H={H}, " if H is not None else "")
            + f"I={I}, E={E}, k={k})"
            if is_fp4
            else f"top_k {k}"
        )
        raise unsupported(cls, what, f"1 <= top_k <= min(num_experts, {MAX_TOP_K})")

    if (
        H is not None
        and spec.k_split_fmt is not None
        and not (spec.arch_k_split_fmt and arch is None)
    ):
        n1 = 2 * I if act.gated else I
        fmt = (
            dict(spec.arch_k_split_fmt).get(arch, spec.k_split_fmt)
            if arch is not None
            else spec.k_split_fmt
        )
        if chunks_for(n1, H, fmt) != 1 or chunks_for(H, I, fmt) != 1:
            what = (
                f"the expert weight shapes (H={H}, I={I}, E={E}, k={k})"
                if is_fp4
                else f"expert weights (N1 = {n1}, H = {H}) / (H = {H}, I = {I})"
            )
            raise unsupported(cls, what, spec.k_split_rule)

    if not spec.supports_unfinalized and not config.finalize.do_finalize:
        raise unsupported(
            cls,
            "do_finalize=False",
            "do_finalize=True (the slot-order combine is part of the class)",
        )


def check_static_support(
    backend_key: str,
    arch: Optional[int],
    config: Optional[Any] = None,
    *,
    intermediate: Optional[str] = None,
    allowed_pairs: Optional[Tuple[Tuple[Any, Any], ...]] = None,
    raise_on_unsupported: bool = True,
) -> bool:
    """Validate all CPU-only static constraints of a batch-invariant MoE backend.

    Checks architecture (when ``arch is not None``) and every configuration rule
    declared in :data:`STATIC_SUPPORT_SPECS`. Shared by ``BatchInvariant*Config.supported``
    and each backend runner's ``_check_support`` so static rules have a single source
    of truth.

    Returns ``True`` when supported. When unsupported, raises
    ``BatchInvariantUnsupportedError``, ``NotImplementedError``, or ``ValueError``
    if ``raise_on_unsupported=True`` (default), otherwise returns ``False``.
    """
    from ...batch_invariant.support import BatchInvariantUnsupportedError

    try:
        _validate_static_support(
            backend_key,
            arch,
            config,
            intermediate=intermediate,
            allowed_pairs=allowed_pairs,
        )
    except (BatchInvariantUnsupportedError, NotImplementedError, ValueError):
        if raise_on_unsupported:
            raise
        return False
    return True
