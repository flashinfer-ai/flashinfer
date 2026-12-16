# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only static support checks for the batch-invariant MoE backends.

Kept outside ``spec.py`` so ``flashinfer.batch_invariant.jit.module_sources``
(which walks relative imports starting from ``blocks/`` -> ``spec.py``) never
pulls host runner modules into the compiled kernel source closure.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from .spec import MAX_E, MAX_TOP_K, MOE_ARCHS, activation_of

_STATIC_SPECS: Dict[str, Dict[str, Any]] = {
    "bf16": {
        "cls": "moe.bf16",
        "align": 8,
        "row_rule": "a positive multiple of 8 (16-byte bf16 rows)",
        "ep": True,
        "unfinalized": True,
        "ep_msg": "",
    },
    "fp8_per_tensor": {
        "cls": "moe.e4m3",
        "align": 16,
        "row_rule": "a positive multiple of 16 (16-byte e4m3 rows)",
        "ep": False,
        "unfinalized": False,
        "ep_msg": "the full expert set (the class's EP form is not part of this backend)",
    },
    "w4a16": {
        "cls": "moe.w4a16",
        "align": 128,
        "row_rule": "a positive multiple of 128 (whole 128-element decode stages of the MXFP4 weight)",
        "ep": True,
        "unfinalized": True,
        "ep_msg": "",
    },
}


def _check_static_fp4(
    arch: Optional[int],
    config: Any,
    intermediate: Optional[str],
) -> None:
    from ...batch_invariant.support import unsupported
    from ...gemm.batch_invariant.schedule import chunks_for
    from ..api import _UNSET, QuantFormat
    from .pair_fp4 import MXFP4, MXFP4W8A, NVFP4
    from .runner_fp4 import unsupported_pair

    pairs = {
        (QuantFormat.NVFP4, QuantFormat.NVFP4): NVFP4,
        (QuantFormat.MXFP4, QuantFormat.MXFP4): MXFP4,
        (QuantFormat.MXFP4, QuantFormat.MXFP8): MXFP4W8A,
    }
    quant = config.quant
    pair = pairs.get(quant.pair)
    if pair is None:
        raise unsupported_pair(quant)
    cls = pair.cls
    if intermediate is None:
        cands = [c for c in config.backend if hasattr(c, "intermediate")]
        intermediate = cands[0].intermediate if cands else "per_token"
    if intermediate not in ("per_token", "static"):
        raise ValueError(
            f"BatchInvariantFp4Config.intermediate must be 'per_token' or 'static', got {intermediate!r}."
        )
    experts, routing = config.experts, config.routing
    if experts.local_expert_offset or (
        experts.local_num_experts not in (None, 0, routing.num_experts)
    ):
        raise unsupported(
            cls,
            "expert-parallel shards (local_expert_offset / local_num_experts)",
            "the full expert set (the class's EP form is not part of this backend)",
        )
    e_local = (
        routing.num_experts
        if experts.local_num_experts is None
        else experts.local_num_experts
    )
    if not (
        experts.local_expert_offset >= 0
        and e_local >= 1
        and experts.local_expert_offset + e_local <= routing.num_experts
    ):
        raise unsupported(
            cls,
            f"local experts [{experts.local_expert_offset}, {experts.local_expert_offset + e_local}) of {routing.num_experts}",
            "a local expert range inside [0, num_experts)",
        )
    if quant.output != QuantFormat.BF16:
        raise NotImplementedError(
            f"{cls} does not support output={quant.output.name}; supported outputs are BF16."
        )
    if experts.num_fused_shared_experts:
        raise NotImplementedError(
            f"{cls} does not support fused shared experts (num_fused_shared_experts={experts.num_fused_shared_experts})."
        )
    if quant.nvfp4_4over6 is not _UNSET:
        raise NotImplementedError(
            f"{cls} cannot honor an explicit QuantConfig.nvfp4_4over6={quant.nvfp4_4over6!r}."
        )
    if not pair.scaled:
        if quant.per_token_scale:
            raise unsupported(
                cls,
                "QuantConfig(per_token_scale=True)",
                "no per-token scale (the MX pairs' scales are the block scales alone)",
            )
        if intermediate != "per_token":
            raise unsupported(
                cls,
                f"BatchInvariantFp4Config(intermediate={intermediate!r})",
                "the intermediate quantized per 32-element block by the class itself (the static class is the NVFP4 pair's)",
            )
    if pair.mixed and quant.swizzled_scale_factors is True:
        raise unsupported(
            cls,
            "QuantConfig(swizzled_scale_factors=True)",
            "the token-major linear scale layout of the canonical MXFP8 pack (swizzled_scale_factors unset or False)",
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
    align = 32
    in_fmt: Optional[str] = None
    if pair.mixed and arch is not None:
        in_fmt = "mxfp4w8a_k64" if arch == 107 else "mxfp4w8a"
    gran = 128 if in_fmt == "mxfp4w8a" else align

    def _bad(what: str, limit: str) -> None:
        raise unsupported(
            cls,
            f"{what} ("
            + (f"H={H}, " if H is not None else "")
            + f"I={I}, E={E}, k={k})",
            limit,
        )

    if I <= 0 or I % align or (H is not None and (H <= 0 or H % align)):
        _bad(
            f"hidden size {H} / intermediate size {I}"
            if H is not None
            else f"intermediate size {I}",
            f"positive multiples of {align} (16-byte rows of the quantized activations and weights)",
        )
    if gran != align and (I % gran or (H is not None and H % gran)):
        _bad(
            f"hidden size {H} / intermediate size {I} on the {in_fmt} class"
            if H is not None
            else f"intermediate size {I} on the {in_fmt} class",
            f"multiples of {gran} (the SM100 / SM103 instruction reads the e2m1 weight through the TMA's unpacking format in "
            f"{gran}-element runs)",
        )
    if not 1 <= E <= MAX_E:
        _bad(f"{E} experts", f"1 <= num_experts <= {MAX_E}")
    if not 1 <= k <= min(E, MAX_TOP_K):
        _bad(f"top_k {k}", f"1 <= top_k <= min(num_experts, {MAX_TOP_K})")
    if H is not None and not (pair.mixed and arch is None):
        n1 = 2 * I if act.gated else I
        fmt = in_fmt if in_fmt is not None else pair.name
        if chunks_for(n1, H, fmt) != 1 or chunks_for(H, I, fmt) != 1:
            _bad(
                "the expert weight shapes",
                "unsplit expert weights (the dense class would K-split this shape)",
            )
    if not config.finalize.do_finalize:
        raise unsupported(
            cls,
            "do_finalize=False",
            "do_finalize=True (the slot-order combine is part of the class)",
        )


def check_static_support(
    backend: str,
    arch: Optional[int],
    config: Optional[Any] = None,
    *,
    intermediate: Optional[str] = None,
) -> None:
    """Validate all CPU-only static constraints of a batch-invariant MoE backend.

    Checks architecture (when ``arch is not None``) and every configuration rule
    that does not depend on a live CUDA device or CuTe-DSL runtime. Called by
    both ``BatchInvariant*Config.supported`` and each backend runner's
    ``_check_support`` so static rules have a single source of truth.

    Raises ``BatchInvariantUnsupportedError``, ``NotImplementedError``, or
    ``ValueError`` when unsupported.
    """
    from ...batch_invariant.support import unsupported
    from ...gemm.batch_invariant.schedule import chunks_for
    from ..api import _UNSET, QuantFormat

    cls_by_backend = {
        "bf16": "moe.bf16",
        "fp8_per_tensor": "moe.e4m3",
        "fp8_block": "moe.fp8_block",
        "fp4": "moe.fp4",
        "w4a16": "moe.w4a16",
    }
    if backend not in cls_by_backend:
        raise ValueError(f"Unknown batch-invariant MoE backend: {backend!r}")
    if arch is not None and arch not in MOE_ARCHS:
        raise unsupported(
            cls_by_backend[backend],
            f"architecture sm_{arch}",
            "SM100 / SM103 / SM107",
        )
    if config is None:
        return
    if backend == "fp4":
        _check_static_fp4(arch, config, intermediate)
        return

    quant = config.quant
    experts = config.experts
    routing = config.routing

    if backend == "fp8_block":
        pair_mxfp8 = (QuantFormat.MXFP8, QuantFormat.MXFP8)
        pair_ds = (QuantFormat.DeepSeekFp8, QuantFormat.DeepSeekFp8)
        if quant.pair == pair_mxfp8:
            cls = "moe.mxfp8"
            align = 32
            row_rule = "a positive multiple of 32 (whole UE8M0 scale blocks)"
            swizzle_rule = "the token-major linear scale layout of the canonical MXFP8 pack (swizzled_scale_factors unset or False)"
            check_k_split = True
        elif quant.pair == pair_ds:
            cls = "moe.e4m3bs"
            align = 128
            row_rule = "a positive multiple of 128 (whole smem stages of scale blocks of the intermediate and of both weights)"
            swizzle_rule = "the [hidden_size / block, num_tokens] fp32 block scales of the DeepSeek pair (swizzled_scale_factors unset or False)"
            check_k_split = False
        else:
            from .runner_fp8_block import unsupported_pair

            raise unsupported_pair(quant)
        ep_allowed = False
        unfinalized_allowed = False
        ep_msg = (
            "the full expert set (the classes' EP form is not part of this backend)"
        )
        if quant.swizzled_scale_factors is True:
            raise unsupported(
                cls, "QuantConfig(swizzled_scale_factors=True)", swizzle_rule
            )
    else:
        spec = _STATIC_SPECS[backend]
        cls = spec["cls"]
        align = spec["align"]
        row_rule = spec["row_rule"]
        ep_allowed = spec["ep"]
        unfinalized_allowed = spec["unfinalized"]
        ep_msg = spec["ep_msg"]
        check_k_split = False
        expected_pair = {
            "bf16": (QuantFormat.BF16, QuantFormat.BF16),
            "fp8_per_tensor": (QuantFormat.FP8PerTensor, QuantFormat.FP8PerTensor),
            "w4a16": (QuantFormat.MXFP4, QuantFormat.BF16),
        }[backend]
        if quant.pair != expected_pair:
            raise NotImplementedError(
                f"{cls} does not support weight={quant.weight.name}, activation={quant.activation.name}."
            )

    if not ep_allowed and (
        experts.local_expert_offset
        or experts.local_num_experts not in (None, 0, routing.num_experts)
    ):
        raise unsupported(
            cls,
            "expert-parallel shards (local_expert_offset / local_num_experts)",
            ep_msg,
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
            f"{cls} does not support fused shared experts (num_fused_shared_experts={experts.num_fused_shared_experts})."
        )
    if quant.nvfp4_4over6 is not _UNSET:
        raise NotImplementedError(
            f"{cls} cannot honor an explicit QuantConfig.nvfp4_4over6={quant.nvfp4_4over6!r}."
        )
    if quant.per_token_scale:
        if backend == "w4a16":
            raise unsupported(
                cls,
                "QuantConfig(per_token_scale=True)",
                "no activation scale (bf16 activations)",
            )
        raise NotImplementedError(f"{cls} does not support per_token_scale=True.")
    if backend == "w4a16" and quant.swizzled_scale_factors is True:
        raise unsupported(
            cls,
            "QuantConfig(swizzled_scale_factors=True)",
            "the row-major UE8M0 weight scales of prepare_weights / prepare_quantized_weights (the flag unset or False)",
        )
    try:
        act = activation_of(config.activation)
    except ValueError as e:
        raise unsupported(
            cls,
            f"activation {config.activation!r}",
            "one of the layer's typed activations",
        ) from e
    if experts.intermediate_size <= 0 or experts.intermediate_size % align:
        raise unsupported(
            cls, f"intermediate_size {experts.intermediate_size}", row_rule
        )
    H = experts.hidden_size
    if H is not None:
        if H <= 0 or H % align:
            raise unsupported(cls, f"hidden_size {H}", row_rule)
        if check_k_split:
            n1 = (
                2 * experts.intermediate_size
                if act.gated
                else experts.intermediate_size
            )
            if (
                chunks_for(n1, H, "mxfp8") != 1
                or chunks_for(H, experts.intermediate_size, "mxfp8") != 1
            ):
                raise unsupported(
                    cls,
                    f"expert weights (N1 = {n1}, H = {H}) / (H = {H}, I = {experts.intermediate_size})",
                    "weight shapes the dense MXFP8 class folds in one chunk (the grouped class takes unsplit weights)",
                )
    if not 1 <= routing.top_k <= min(routing.num_experts, MAX_TOP_K):
        raise unsupported(
            cls,
            f"top_k {routing.top_k}",
            f"1 <= top_k <= min(num_experts, {MAX_TOP_K})",
        )
    if not 1 <= routing.num_experts <= MAX_E:
        raise unsupported(
            cls,
            f"num_experts {routing.num_experts}",
            f"1 <= num_experts <= {MAX_E}",
        )
    if not unfinalized_allowed and not config.finalize.do_finalize:
        raise unsupported(
            cls,
            "do_finalize=False",
            "do_finalize=True (the slot-order combine is part of the class)",
        )


def is_statically_supported(
    backend: str,
    arch: int,
    config: Optional[Any] = None,
    *,
    intermediate: Optional[str] = None,
    raise_on_unsupported: bool = False,
) -> bool:
    """Return ``True`` if ``(arch, config)`` is statically supported on CPU.

    When ``raise_on_unsupported=True``, re-raises the underlying refusal error
    (``BatchInvariantUnsupportedError``, ``NotImplementedError``, or ``ValueError``)
    instead of returning ``False``.
    """
    from ...batch_invariant.support import BatchInvariantUnsupportedError

    try:
        check_static_support(backend, arch, config, intermediate=intermediate)
    except (BatchInvariantUnsupportedError, NotImplementedError, ValueError):
        if raise_on_unsupported:
            raise
        return False
    return True
