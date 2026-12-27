# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Batch-invariant mode: deterministic, batch-invariant kernels behind ``batch_invariant=True``.

The package holds the engine of the batch-invariant kernels (the canonical reduction plan, the floating-point interface
``fp_interface`` in its symbolic and device backends, the term language and its fingerprints) and the Lean project that
proves the engine's reduction orders; each kernel class lives next to its FlashInfer operator (``flashinfer/gemm/batch_invariant``, ``flashinfer/norm/batch_invariant``) or, for the
operators without a package of their own, in a subpackage here (``quantization``, ``sampling``, ``gdn``, ``kda``, ``mla``). ``README.md``
next to this file is the contract: the guarantee (R1-R4), the flag semantics, the tests and how to check the proofs.
"""

from __future__ import annotations

import functools
from typing import Callable, Dict, NamedTuple, Optional, Sequence, Union

import torch

from .support import (
    BatchInvariantUnsupportedError,
    check_device,
    is_supported_device,
)


class ClassInfo(NamedTuple):
    """A consistency class behind a FlashInfer API: its name, the fixed dimensions its fingerprint takes, the
    function computing the fingerprint from them, the optional dimensions (flags of the specification with a
    default, such as a bias) the function also accepts, a note the missing-dimension error carries (what the
    fixed dimensions select, where a caller could expect a default), and the waivers: pairs ``(flag, dim)`` of an optional
    flag that, when set, names a class in which the fixed dimension ``dim`` is not a dimension (it is then not required,
    and the function does not read it)."""

    name: str
    dims: tuple
    fingerprint: Callable[..., str]
    optional: tuple = ()
    note: str = ""
    waived: tuple = ()


def _dist_version(name: str) -> str:
    from importlib import metadata

    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "none"


def _cudnn_gemm_receipt(
    op: str, cls: str, tag: str, N: Optional[int], K: int, arch
) -> str:
    """The receipt of cuDNN's batch-invariant GEMM plan, which serves these classes:
    ``gemm-cudnn-<tag>-sm<cc>-<digest>``. The digest covers the class, its numerical note and engine, the architecture,
    the formats, the weight shape, the cuDNN-FE version and the CuTe DSL version it compiles with; M and the plan cuDNN
    picks do not enter it (they do not change the bits), nor does N where ``N`` is None (a class without a split
    variant, whose bits never depend on it). The rule of the cuDNN attention class's receipt. Requires the
    BATCH_INVARIANT note and, for a class of :data:`.support.CUDNN_FRONTEND_MIN_VERSION_CLASSES` (``mm_tf32``,
    ``bmm_fp8``, ``gemm_fp8_nt_groupwise``), ``nvidia-cudnn-frontend >= 1.36``, as the operators do."""
    import hashlib

    from .support import (
        CUDNN_FRONTEND_MIN_VERSION_CLASSES,
        CUDNN_FRONTEND_REQUIREMENT,
        require_cudnn_frontend,
        unsupported,
    )

    versioned = cls in CUDNN_FRONTEND_MIN_VERSION_CLASSES
    try:
        import cudnn
    except ImportError:
        cudnn = None
    if not hasattr(getattr(cudnn, "numerical_note", None), "BATCH_INVARIANT"):
        raise unsupported(
            cls,
            "a missing cuDNN-FE (or one without the BATCH_INVARIANT note)",
            CUDNN_FRONTEND_REQUIREMENT
            if versioned
            else "nvidia-cudnn-frontend >= 1.34",
        )
    if versioned:
        require_cudnn_frontend(cls, cudnn)
    family = _cudnn_family(arch, op)
    ident = "|".join(
        (
            cls,
            "BATCH_INVARIANT",
            "batch_invariant_gemm",
            family,
            tag,
            *(() if N is None else (f"N={int(N)}",)),
            f"K={int(K)}",
            f"cudnn-frontend {cudnn.__version__}",
            f"nvidia-cutlass-dsl {_dist_version('nvidia-cutlass-dsl')}",
        )
    )
    digest = hashlib.sha256(ident.encode()).hexdigest()[:16]
    return f"gemm-cudnn-{tag}-{family.replace('_', '')}-{digest}"


def _mm_bf16_fingerprint(N: int, K: int, bias: bool = False, arch=None) -> str:
    tag = "bf16-bias" if bias else "bf16"
    return _cudnn_gemm_receipt("mm_bf16", "gemm.bf16", tag, N, K, arch)


def _fp8_fmt(dtype: Union[torch.dtype, str]) -> str:
    """The fp8 class of an input dtype: ``torch.float8_e4m3fn`` / ``"e4m3"`` -> ``"e4m3"``, likewise e5m2."""
    names = {
        torch.float8_e4m3fn: "e4m3",
        torch.float8_e5m2: "e5m2",
        "e4m3": "e4m3",
        "e5m2": "e5m2",
    }
    if dtype not in names:
        raise ValueError(
            f"fingerprint('bmm_fp8') takes dtype torch.float8_e4m3fn or torch.float8_e5m2 (or 'e4m3' / 'e5m2'), not {dtype!r}"
        )
    return names[dtype]


def _out_fmt(dtype: Union[torch.dtype, str], op: str = "bmm_fp8") -> str:
    names = {
        torch.bfloat16: "bf16",
        torch.float16: "f16",
        "bf16": "bf16",
        "f16": "f16",
        "fp16": "f16",
    }
    if dtype not in names:
        raise ValueError(
            f"fingerprint({op!r}) takes out_dtype torch.bfloat16 or torch.float16 (or 'bf16' / 'f16'), not {dtype!r}"
        )
    return names[dtype]


def _bmm_fp8_fingerprint(
    N: int,
    K: int,
    dtype: Union[torch.dtype, str],
    out_dtype: Union[torch.dtype, str],
    arch=None,
) -> str:
    tag = f"{_fp8_fmt(dtype)}-{_out_fmt(out_dtype)}"
    return _cudnn_gemm_receipt("bmm_fp8", "gemm.fp8", tag, N, K, arch)


def _gemm_fp8_nt_groupwise_fingerprint(
    K: int, out_dtype: Union[torch.dtype, str], arch=None
) -> str:
    if K <= 0 or K % 128:
        raise ValueError(
            f"fingerprint('gemm_fp8_nt_groupwise'): K {K} must be a positive multiple of 128"
        )
    tag = f"e4m3-kblock128-{_out_fmt(out_dtype, 'gemm_fp8_nt_groupwise')}"
    return _cudnn_gemm_receipt(
        "gemm_fp8_nt_groupwise", "gemm.e4m3.kblock128", tag, None, K, arch
    )


def _mm_tf32_fingerprint(
    N: int, K: int, out_dtype: Union[torch.dtype, str] = torch.float32, arch=None
) -> str:
    names = {
        torch.float32: "f32",
        torch.bfloat16: "bf16",
        "f32": "f32",
        "fp32": "f32",
        "bf16": "bf16",
    }
    if out_dtype not in names:
        raise ValueError(
            "fingerprint('mm_tf32') takes out_dtype torch.float32 or torch.bfloat16 (or 'f32' / 'bf16'), "
            f"not {out_dtype!r}"
        )
    if N <= 0 or K <= 0 or N % 8 or K % 8:
        raise ValueError(
            f"fingerprint('mm_tf32'): N {N} and K {K} must be positive multiples of 8"
        )
    return _cudnn_gemm_receipt(
        "mm_tf32", "gemm.tf32", f"tf32-{names[out_dtype]}", N, K, arch
    )


def _attention_kv_fmt(kv_dtype: Union[torch.dtype, str, None]) -> str:
    """The attention class of a KV cache dtype: bf16 (the default class), ``torch.float8_e4m3fn`` / ``"e4m3"`` and
    ``torch.float8_e5m2`` / ``"e5m2"`` (the fp8-KV classes), ``torch.uint8`` / ``"nvfp4"``, and ``"e4m3th"`` / ``"e5m2th"`` (the
    per-(token, head)-scale classes, also reached with an fp8 dtype and ``use_token_head_sf=True``)."""
    names = {
        None: "bf16",
        torch.bfloat16: "bf16",
        "bf16": "bf16",
        torch.float8_e4m3fn: "e4m3",
        torch.float8_e5m2: "e5m2",
        "e4m3": "e4m3",
        "e5m2": "e5m2",
        torch.uint8: "nvfp4",  # FlashInfer's NVFP4 paged KV cache: packed e2m1 nibbles with e4m3 block scales
        "nvfp4": "nvfp4",
        "e4m3th": "e4m3th",  # the per-(token, head)-scale classes by name (or an fp8 dtype with use_token_head_sf=True)
        "e5m2th": "e5m2th",
    }
    if hasattr(torch, "float4_e2m1fn_x2"):
        names[torch.float4_e2m1fn_x2] = "nvfp4"
    if kv_dtype not in names:
        raise ValueError(
            "fingerprint(<attention wrapper>) takes kv_dtype torch.bfloat16 (the default), torch.float8_e4m3fn, "
            f"torch.float8_e5m2 or torch.uint8 (NVFP4) (or 'bf16' / 'e4m3' / 'e5m2' / 'nvfp4'), not {kv_dtype!r}"
        )
    return names[kv_dtype]


def _attention_fingerprint(
    head_dim: int,
    causal: Optional[bool] = None,
    custom_mask: bool = False,
    lse_base: Optional[str] = None,
    sinks: bool = False,
    kv_dtype: Union[torch.dtype, str, None] = None,
    use_token_head_sf: bool = False,
    device=None,
    dtype=None,
    window_left: int = -1,
    page_size: Optional[int] = None,
    ragged: bool = False,
) -> str:
    """The attention class at ``head_dim`` under a mask mode and a KV cache format; ``causal=None`` is the causal class (the
    decode wrapper's ``is_causal=None``), never a truth value. ``custom_mask=True`` names the explicit-key-set class a
    ``plan()`` with a custom mask runs (the mask is data of that class: its values never enter the identifier); the mask
    replaces the position-derived keys, so ``causal`` is not read with it, as ``plan()`` does not read it. ``lse_base`` /
    ``sinks`` name the class's LSE and sink members: the causal and the non-causal class have both, for every cache format
    with a receipt each, the explicit-key-set class the LSE member alone. The explicit-key-set class is a bf16-KV class:
    ``custom_mask=True`` with a low-bit ``kv_dtype`` (or ``use_token_head_sf``) names no class and raises."""
    # ``device`` selects the class as the wrappers' ``batch_invariant=True`` delegate does (``routes_to_cudnn``): a device of
    # an architecture FlashInfer's class does not serve names cuDNN's class (``attention.cudnn``). Without it the receipt is
    # FlashInfer's class, independent of the machine: a caller that may run on such an architecture passes its device.
    # ``dtype`` is the Q / K / V / O dtype, which only cuDNN's class takes other than bf16
    # on SM100 / SM103 a windowed layer (``window_left >= 0``) at head_dim 256 and an NVFP4 or per-(token, KV head) fp8
    # KV cache at head_dim 256, and a per-tensor fp8 one with pages of fewer than 8 tokens (``page_size``
    # of the layer's paged cache, required for such a layer), run FlashInfer's class (``auto_keeps_flashinfer_class``)
    from ..attention.batch_invariant import cudnn as cudnn_class
    from ..attention.batch_invariant.wrappers import (
        _low_bit_kv_fmt,
        auto_class_needs_page_size,
        auto_keeps_flashinfer_class,
        routes_to_cudnn,
    )
    from .support import compute_capability

    if (
        page_size is None
        and device is not None
        and routes_to_cudnn("auto", device)
        and auto_class_needs_page_size(
            compute_capability(torch.device(device)),
            head_dim,
            _low_bit_kv_fmt(kv_dtype, use_token_head_sf),
            custom_mask,
            window_left,
        )
    ):
        raise ValueError(
            "fingerprint(<attention wrapper>): page_size (the layer's paged-cache page size) is required for this layer "
            "(head_dim 256, per-tensor fp8 KV on SM100 / SM103 with device=): the class follows it"
        )
    if (
        device is not None
        and routes_to_cudnn("auto", device)
        and not auto_keeps_flashinfer_class(
            compute_capability(torch.device(device)),
            head_dim,
            _low_bit_kv_fmt(kv_dtype, use_token_head_sf),
            custom_mask,
            window_left,
            page_size,
        )
    ):
        return cudnn_class.fingerprint(
            head_dim,
            causal=causal,
            custom_mask=custom_mask,
            lse_base=lse_base,
            sinks=sinks,
            kv_dtype=kv_dtype,
            use_token_head_sf=use_token_head_sf,
            dtype=dtype,
            device=device,
            ragged=ragged,
        )
    if dtype is not None and dtype not in (torch.bfloat16, "bf16", "bfloat16"):
        raise ValueError(
            f"fingerprint(<attention wrapper>): FlashInfer's attention classes are bf16; dtype {dtype!r} names no class"
        )
    from ..attention.batch_invariant.spec import (
        MASK_KEY_SET,
        TH_KV_FMTS,
        lse_fingerprint,
        mask_fingerprint,
        sink_fingerprint,
        spec_fingerprint,
    )

    if not isinstance(sinks, bool):
        raise ValueError(
            f"sinks names the sink member of the class: True or False, got {sinks!r}"
        )
    kv_fmt = _attention_kv_fmt(kv_dtype)
    if kv_fmt in TH_KV_FMTS:
        use_token_head_sf = True
    elif use_token_head_sf:
        if kv_fmt + "th" not in TH_KV_FMTS:
            raise ValueError(
                "fingerprint(<attention wrapper>, use_token_head_sf=True) takes kv_dtype torch.float8_e4m3fn or "
                f"torch.float8_e5m2 (the per-(token, head)-scale classes are fp8 classes), not {kv_dtype!r}"
            )
        kv_fmt += "th"
    if custom_mask:
        if kv_fmt != "bf16":
            raise ValueError(
                "the explicit-key-set class (custom_mask=True) is a bf16-KV class: it has no receipt for kv_dtype "
                f"{kv_dtype!r}"
                + (" with use_token_head_sf" if use_token_head_sf else "")
            )
        if sinks:
            raise ValueError(
                "the explicit-key-set class (custom_mask=True) has no sink member"
            )
        if lse_base is not None:
            return lse_fingerprint(head_dim, lse_base, mask_mode=MASK_KEY_SET)
        return mask_fingerprint(head_dim)
    causal = True if causal is None else bool(causal)
    if lse_base is not None:
        return lse_fingerprint(head_dim, lse_base, sinks, causal=causal, kv_fmt=kv_fmt)
    if sinks:
        return sink_fingerprint(head_dim, causal=causal, kv_fmt=kv_fmt)
    return spec_fingerprint(head_dim, causal=causal, kv_fmt=kv_fmt)


#: The prefill wrappers' ``plan()`` defaults to ``causal=False``, which runs the non-causal class: their receipt has no
#: default mode.
_PREFILL_CAUSAL_NOTE = (
    "`causal` selects one of the two attention classes -- causal=True the causal class, causal=False the non-causal "
    "class -- and the wrapper's plan() defaults to causal=False (a plan with a custom mask runs a third class, named by "
    "custom_mask=True, which does not read `causal`)"
)


def _attention_ranges_fingerprint(head_dim: int, lse_base: Optional[str] = None) -> str:
    """The ranged attention class at ``head_dim`` (the causal keys united with one bidirectional key range per query token);
    ``lse_base`` names its LSE member. The class has no sink member."""
    from ..attention.batch_invariant.spec import (
        MASK_KEY_RANGES,
        lse_fingerprint,
        spec_fingerprint,
    )

    if lse_base is not None:
        return lse_fingerprint(head_dim, lse_base, mask_mode=MASK_KEY_RANGES)
    return spec_fingerprint(head_dim, mask_mode=MASK_KEY_RANGES)


def _mx_family(arch, op: str = "mm_mxfp8") -> str:
    """The architecture family behind ``arch``: a family name (``"sm_100"`` / ``"sm_103"`` / ``"sm_107"``), a compute
    capability such as ``(10, 7)``, a ``torch.device``, or None for the current CUDA device.
    """
    from ..gemm.batch_invariant.heuristic import PART_TABLE, family_of

    if arch is None:
        if not torch.cuda.is_available():
            raise ValueError(
                f"fingerprint({op!r}) needs arch= (an architecture family 'sm_100' / 'sm_103' / 'sm_107', a compute "
                "capability or a device) when no CUDA device is available: the class is the architecture's"
            )
        arch = torch.device("cuda", torch.cuda.current_device())
    if isinstance(arch, torch.device):
        from .support import compute_capability

        # The capability cache needs a concrete key when the current GPU changes.
        if arch.type == "cuda" and arch.index is None:
            arch = torch.device("cuda", torch.cuda.current_device())
        return family_of(compute_capability(arch))
    if isinstance(arch, str):
        if arch not in PART_TABLE:
            raise ValueError(
                f"fingerprint({op!r}) takes arch as one of {sorted(PART_TABLE)}, a compute capability or a device, not {arch!r}"
            )
        return arch
    return family_of(tuple(arch))


#: The ops whose cuDNN class also runs on SM90 (``arch="sm_90"``): bmm_fp8's per-tensor class, with a K-major weight.
_CUDNN_SM90_OPS = frozenset({"bmm_fp8"})


def _cudnn_family(arch, op: str) -> str:
    """:func:`_mx_family`, and ``"sm_90"`` for an op of :data:`_CUDNN_SM90_OPS` on SM90 (``"sm_90"``, ``(9, 0)``, an
    SM90 device, or None on an SM90 current device)."""
    if op in _CUDNN_SM90_OPS:
        cc = arch
        if cc is None and torch.cuda.is_available():
            cc = torch.device("cuda", torch.cuda.current_device())
        if isinstance(cc, torch.device) and cc.type == "cuda":
            from .support import compute_capability

            if cc.index is None:
                cc = torch.device("cuda", torch.cuda.current_device())
            cc = compute_capability(cc)
        if cc == "sm_90" or (isinstance(cc, (tuple, list)) and tuple(cc) == (9, 0)):
            return "sm_90"
    return _mx_family(arch, op)


def _mm_mxfp8_fingerprint(
    N: int, K: int, out_dtype: Union[torch.dtype, str], arch=None
) -> str:
    tag = f"mxfp8-{_out_fmt(out_dtype, 'mm_mxfp8')}"
    return _cudnn_gemm_receipt("mm_mxfp8", "gemm.mxfp8", tag, N, K, arch)


def _mm_fp4_fingerprint(
    N: int,
    K: int,
    out_dtype: Union[torch.dtype, str],
    use_nvfp4: bool = True,
    arch=None,
) -> str:
    fmt = "nvfp4" if use_nvfp4 else "mxfp4"
    tag = f"{fmt}-{_out_fmt(out_dtype, 'mm_fp4')}"
    return _cudnn_gemm_receipt("mm_fp4", "gemm.fp4", tag, N, K, arch)


def _mm_mxfp4w8a_fingerprint(
    N: int, K: int, out_dtype: Union[torch.dtype, str], arch=None
) -> str:
    from ..gemm.batch_invariant.schedule import mx_class_for
    from ..gemm.batch_invariant.spec import k_granule

    family = _mx_family(arch, "mm_mxfp8_mxfp4")
    fmt = mx_class_for("mxfp4w8a", family)
    if N <= 0 or K <= 0:
        raise ValueError(
            f"fingerprint('mm_mxfp8_mxfp4'): N {N} and K {K} must be positive"
        )
    gran = k_granule(fmt)
    if K % gran:  # the operator's contract: the class exists for these weights only
        raise ValueError(
            f"fingerprint('mm_mxfp8_mxfp4'): K {K} must be a multiple of {gran} for the {fmt} class"
        )
    if N % 8:
        raise ValueError(
            f"fingerprint('mm_mxfp8_mxfp4'): N {N} must be a multiple of 8"
        )
    tag = f"mxfp4w8a-{_out_fmt(out_dtype, 'mm_mxfp8_mxfp4')}"
    return _cudnn_gemm_receipt("mm_mxfp8_mxfp4", "gemm.mxfp4w8a", tag, N, K, family)


def _rmsnorm_fingerprint(hidden: int, dtype: Union[torch.dtype, str], arch=None) -> str:
    """The receipt of cuDNN's batch-invariant RMSNorm plan: ``rmsnorm-cudnn-<dtype>-sm<cc>-<digest>``. The digest covers
    the cuDNN-FE class of the row (``rmsnorm.bi.v1[<dtype>,H=,V=,L=]``: the hidden size and the input dtype fix the
    granule ``V`` and the lane count ``L`` of the sum of squares), its numerical note and engine, the architecture, the
    cuDNN-FE version and the CuTe DSL version it compiles with, as for the cuDNN GEMMs' receipts. The rows, the weight
    dtype (widened exactly) and the output dtype (the class's FP32 result rounded once) do not enter it."""
    import hashlib

    from ..norm.batch_invariant.api import CLASS, DTYPES
    from ..norm.batch_invariant.cudnn_rmsnorm import ENGINE, class_name, frontend

    names = {
        **{dt: dt for dt in DTYPES},
        **{tag: dt for dt, tag in DTYPES.items()},
        "f16": torch.float16,
        "f32": torch.float32,
    }
    if dtype not in names:
        raise ValueError(
            "fingerprint('rmsnorm') takes dtype torch.bfloat16, torch.float16 or torch.float32 (or 'bf16' / 'fp16' / "
            f"'fp32'), not {dtype!r}"
        )
    dtype = names[dtype]
    if int(hidden) <= 0:
        raise ValueError(f"fingerprint('rmsnorm'): hidden {hidden} must be positive")
    family = _mx_family(arch, "rmsnorm")
    ident = "|".join(
        (
            CLASS,
            class_name(int(hidden), dtype),
            "BATCH_INVARIANT",
            ENGINE,
            family,
            f"cudnn-frontend {frontend().__version__}",
            f"nvidia-cutlass-dsl {_dist_version('nvidia-cutlass-dsl')}",
        )
    )
    digest = hashlib.sha256(ident.encode()).hexdigest()[:16]
    return f"rmsnorm-cudnn-{DTYPES[dtype]}-{family.replace('_', '')}-{digest}"


def _moe_class_terms(
    op: str,
    top_k: int,
    num_experts: int,
    method: object,
    act: object,
    params: Sequence[Optional[float]],
    gated: Optional[bool],
    n_group: Optional[int],
    topk_group: Optional[int],
):
    """The MoE classes' shared dimensions resolved to the specification's terms: ``(routing method, chain name, parameters,
    gating)`` for the bf16 and the fp8 per-tensor fingerprints. ``method`` is a :class:`flashinfer.RoutingMethodType` (or
    its name) among the ones the classes implement, with ``n_group`` / ``topk_group`` for ``DeepSeekV3``'s group-limited
    selection (``RoutingConfig``'s values; the groups are a parameter of the routing term), or the classes' own method name
    (``spec.METHODS``; a grouped one as ``<method>_g<n>x<t>``, the same class as the enum form with the groups) or a
    ``spec.RoutingMethod``; ``act`` an ``ActivationConfig`` of the layer (its scalars are the class's parameters),
    ``"swiglu"`` / ``"relu2"`` (the default gated / ungated chains), or a chain name of ``spec.ACTS`` / ``spec.UNGATED_ACTS``
    with ``params`` (and ``gated`` for the names in both tables). The receipt names a class some layer can build: the
    runners' bounds, group rule and Llama4 top-1 rule apply here as ``ValueError``.
    """
    # absolute on purpose: the JIT cache keys follow relative imports, and the MoE specification is not part of the GEMM
    # modules' closures
    from flashinfer.fused_moe.batch_invariant import spec
    from flashinfer.fused_moe.batch_invariant.blocks.scheduler import MAX_E
    from flashinfer.tllm_enums import RoutingMethodType

    if not 1 <= num_experts <= MAX_E:
        raise ValueError(
            f"fingerprint({op!r}): num_experts {num_experts} must lie in [1, {MAX_E}]"
        )
    if not 1 <= top_k <= min(num_experts, spec.MAX_TOP_K):
        raise ValueError(
            f"fingerprint({op!r}): top_k {top_k} must lie in [1, min(num_experts, {spec.MAX_TOP_K})]"
        )
    if isinstance(method, str) and method in RoutingMethodType.__members__:
        method = RoutingMethodType[method]
    if isinstance(method, RoutingMethodType):
        if method not in spec.METHOD_OF_FLASHINFER:
            raise ValueError(
                f"the batch-invariant MoE classes do not implement routing method {method!r}"
            )
        rm = spec.METHOD_OF_FLASHINFER[method]
        if method is RoutingMethodType.Llama4 and top_k != 1:
            # the runner's rule (`runner.routing_term`): the method is the top-1 of the logits with its sigmoid as the weight
            raise ValueError(
                f"fingerprint({op!r}): Llama4 routing takes top_k = 1 (the top-1 of the logits with its sigmoid as the "
                f"weight; TopKSigmoid for top_k {top_k})"
            )
    elif isinstance(method, str):
        rm = spec.method_named(method)
    elif isinstance(method, spec.RoutingMethod):
        rm = method
    else:
        raise TypeError(
            f"method must be a RoutingMethodType, its name or a RoutingMethod, got {method!r}"
        )
    if (n_group or 0) > 1 or (topk_group or 0) > 1:
        n_group, topk_group = int(n_group or 0), int(topk_group or 0)
        if rm.grouped and (rm.n_group, rm.topk_group) != (n_group, topk_group):
            raise ValueError(
                f"method {rm.name!r} carries the groups {rm.n_group} x {rm.topk_group}; n_group / topk_group give "
                f"{n_group} x {topk_group}"
            )
        if not rm.grouped and rm != spec.SIGMOID_BIAS_RENORM_SCALED:
            raise ValueError(
                "expert groups (n_group / topk_group) are a parameter of the DeepSeekV3 routing term"
            )
        if not 1 <= topk_group <= n_group:
            raise ValueError(
                f"n_group {n_group}, topk_group {topk_group} over {num_experts} experts for top_k {top_k}: "
                + str(spec.group_shape_error(num_experts, top_k, n_group, topk_group))
            )
        rm = rm.with_groups(n_group, topk_group)
    # the runner's group rule (the groups a term of DeepSeekV3 alone, the shape rule), as a ValueError here
    rule = spec.group_rule_error(rm, num_experts, top_k)
    if rule is not None:
        raise ValueError(
            f"n_group {rm.n_group}, topk_group {rm.topk_group} over {num_experts} experts for top_k {top_k}: {rule}"
        )
    if not isinstance(act, str):
        a = spec.activation_of(act)
        name, params, gated = a.act, a.params, a.gated
    elif act == "swiglu":
        name, gated = "silu", True
    elif act == "relu2":
        name, gated = "relu2", False
    elif act in spec.ACTS or act in spec.UNGATED_ACTS:
        name = act
        if gated is None:
            gated = act in spec.ACTS
    else:
        raise ValueError(f"no MoE chain named {act!r}")
    return rm, name, params, gated


def _moe_bf16_fingerprint(
    H: int,
    I: int,
    top_k: int,
    num_experts: int,
    method: object = "Renormalize",
    act: object = "swiglu",
    params: Sequence[Optional[float]] = (),
    gated: Optional[bool] = None,
    n_group: Optional[int] = None,
    topk_group: Optional[int] = None,
) -> str:
    """The bf16 MoE classes behind ``MoELayer`` with ``BatchInvariantBf16Config``: the dimensions of
    :func:`_moe_class_terms` (the routing method with ``DeepSeekV3``'s groups, the activation with its scalars and gating)."""
    from flashinfer.fused_moe.batch_invariant import spec

    rm, name, params, gated = _moe_class_terms(
        "fused_moe", top_k, num_experts, method, act, params, gated, n_group, topk_group
    )
    return spec.spec_fingerprint(
        H, I, top_k, num_experts, rm, "bf16", name, params, gated
    )


def _moe_w4a16_fingerprint(
    H: int,
    I: int,
    top_k: int,
    num_experts: int,
    method: object = "Renormalize",
    act: object = "swiglu",
    params: Sequence[Optional[float]] = (),
    gated: Optional[bool] = None,
    n_group: Optional[int] = None,
    topk_group: Optional[int] = None,
) -> str:
    """The W4A16 MoE classes behind ``MoELayer`` with ``BatchInvariantW4A16Config`` (MXFP4 expert weights x bf16
    activations): the bf16 classes on the exactly decoded weights, so the dimensions of :func:`_moe_class_terms` under the
    same bounds and no architecture dimension (the chains are exact and the fold is the bf16 class's ``mma16``), ``H`` and
    ``I`` multiples of 128 (whole 128-element decode stages)."""
    from flashinfer.fused_moe.batch_invariant.spec_w4a16 import K_ALIGN
    from flashinfer.fused_moe.batch_invariant.spec_w4a16 import spec_fingerprint_w4a16

    for dim, value in (("H", H), ("I", I)):
        if value <= 0 or value % K_ALIGN:
            raise ValueError(
                f"fingerprint('fused_moe_w4a16'): {dim} {value} must be a positive multiple of {K_ALIGN} "
                "(whole 128-element decode stages of the MXFP4 weight)"
            )
    rm, name, params, gated = _moe_class_terms(
        "fused_moe_w4a16",
        top_k,
        num_experts,
        method,
        act,
        params,
        gated,
        n_group,
        topk_group,
    )
    return spec_fingerprint_w4a16(H, I, top_k, num_experts, rm, name, params, gated)


def _moe_fp8_fingerprint(
    H: int,
    I: int,
    top_k: int,
    num_experts: int,
    method: object = "Renormalize",
    act: object = "swiglu",
    params: Sequence[Optional[float]] = (),
    gated: Optional[bool] = None,
    n_group: Optional[int] = None,
    topk_group: Optional[int] = None,
) -> str:
    """The fp8 per-tensor MoE classes behind ``MoELayer`` with ``BatchInvariantFp8PerTensorConfig``: the dimensions of
    :func:`_moe_class_terms` (the routing method with ``DeepSeekV3``'s groups, the activation with its scalars and gating)
    under the same bounds; the scales' values are inputs, not dimensions."""
    from flashinfer.fused_moe.batch_invariant.api_fp8 import ALIGN_E4M3
    from flashinfer.fused_moe.batch_invariant.spec_fp8 import spec_fingerprint_fp8

    for dim, value in (("H", H), ("I", I)):
        if value <= 0 or value % ALIGN_E4M3:
            raise ValueError(
                f"fingerprint('fused_moe_fp8'): {dim} {value} must be a positive multiple of {ALIGN_E4M3} "
                "(the class's e4m3 row alignment)"
            )
    rm, name, params, gated = _moe_class_terms(
        "fused_moe_fp8",
        top_k,
        num_experts,
        method,
        act,
        params,
        gated,
        n_group,
        topk_group,
    )
    return spec_fingerprint_fp8(H, I, top_k, num_experts, rm, name, params, gated)


def _moe_nvfp4_fingerprint(
    H: int,
    I: int,
    top_k: int,
    num_experts: int,
    method: object = "Renormalize",
    act: object = "swiglu",
    params: Sequence[Optional[float]] = (),
    gated: Optional[bool] = None,
    arch=None,
    intermediate: str = "per_token",
    n_group: Optional[int] = None,
    topk_group: Optional[int] = None,
) -> str:
    """The NVFP4 (W4A4) MoE classes behind ``MoELayer`` with ``BatchInvariantFp4Config`` (the NVFP4 x NVFP4 pair): the
    dimensions of :func:`_moe_class_terms` (the routing method with ``DeepSeekV3``'s groups, the activation with its scalars
    and gating) under the same bounds; ``arch`` (an architecture family, a compute capability or a device; the current CUDA
    device by default) selects the instruction class of each expert weight shape (the sm_107 K = 128 step on SM107 for the
    unsplit shapes, the K = 64 step elsewhere): the architecture family is a dimension of the class (SM100 and SM103 are one
    family); ``intermediate`` the
    intermediate's quantization class (``per_token`` / ``static``)."""
    from flashinfer.fused_moe.batch_invariant.api_fp4 import (
        ALIGN_FP4,
        NVFP4,
        check_shape_fp4,
        expert_classes,
    )
    from flashinfer.fused_moe.batch_invariant.spec_nvfp4 import spec_fingerprint_nvfp4

    for dim, value in (("H", H), ("I", I)):
        if value <= 0 or value % ALIGN_FP4:
            raise ValueError(
                f"fingerprint('fused_moe_nvfp4'): {dim} {value} must be a positive multiple of {ALIGN_FP4} "
                "(the class's packed fp4 row alignment: whole scale-factor column groups)"
            )
    rm, name, params, gated = _moe_class_terms(
        "fused_moe_nvfp4",
        top_k,
        num_experts,
        method,
        act,
        params,
        gated,
        n_group,
        topk_group,
    )
    # the class's complete shape rule (the layer's): a shape the runner refuses has no fingerprint
    check_shape_fp4(NVFP4, H, I, num_experts, top_k, bool(gated))
    family = _mx_family(arch, "fused_moe_nvfp4")
    return spec_fingerprint_nvfp4(
        H,
        I,
        top_k,
        num_experts,
        rm,
        name,
        params,
        gated,
        expert_classes(H, I, family, bool(gated)),
        intermediate=intermediate,
    )


def _moe_fp8bs_fingerprint(
    H: int,
    I: int,
    top_k: int,
    num_experts: int,
    method: object = "Renormalize",
    act: object = "swiglu",
    params: Sequence[Optional[float]] = (),
    gated: Optional[bool] = None,
    deepseek_fp8_block_size: int = 128,
    n_group: Optional[int] = None,
    topk_group: Optional[int] = None,
) -> str:
    """The block-scale fp8 MoE classes behind ``MoELayer`` with ``BatchInvariantFp8BlockConfig`` under
    ``QuantConfig(DeepSeekFp8, DeepSeekFp8)``: the dimensions of :func:`_moe_class_terms` (the routing method with
    ``DeepSeekV3``'s groups, the activation with its scalars and gating) under the class's complete shape rule (the
    layer's: a shape the runner refuses has no receipt) and the scale block size (``deepseek_fp8_block_size``: 128 for
    ``moe.e4m3bs.<act>``, 32 for ``moe.e4m3bs32.<act>``, a dimension of the class); the block scales, like the operands,
    are inputs, and the fp8 instruction folds the same 32 elements on every part, so there is no architecture dimension."""
    from flashinfer.fused_moe.batch_invariant.api_fp8bs import check_shape_fp8bs
    from flashinfer.fused_moe.batch_invariant.spec_fp8bs import (
        BLOCK,
        check_block,
        spec_fingerprint_fp8bs,
    )

    for dim, value in (("H", H), ("I", I)):
        if value <= 0 or value % BLOCK:
            raise ValueError(
                f"fingerprint('fused_moe_fp8bs'): {dim} {value} must be a positive multiple of {BLOCK} "
                "(whole scale blocks of every operand)"
            )
    rm, name, params, gated = _moe_class_terms(
        "fused_moe_fp8bs",
        top_k,
        num_experts,
        method,
        act,
        params,
        gated,
        n_group,
        topk_group,
    )
    block = check_block(deepseek_fp8_block_size)
    check_shape_fp8bs(H, I, num_experts, top_k, block)
    return spec_fingerprint_fp8bs(
        H, I, top_k, num_experts, rm, name, params, gated, block=block
    )


def _moe_mxfp4_fingerprint(
    H: int,
    I: int,
    top_k: int,
    num_experts: int,
    method: object = "Renormalize",
    act: object = "swiglu",
    params: Sequence[Optional[float]] = (),
    gated: Optional[bool] = None,
    arch=None,
    n_group: Optional[int] = None,
    topk_group: Optional[int] = None,
) -> str:
    """The MXFP4 MoE classes behind ``MoELayer`` with ``BatchInvariantFp4Config`` (the MXFP4 x MXFP4 pair: UE8M0 block scales
    on both operands, no global or per-token scale): the dimensions of :func:`_moe_class_terms` under the same bounds;
    ``arch`` (an architecture family, a compute capability or a device; the current CUDA device by default) selects the
    instruction class of the expert GEMMs (the sm_107 K = 128 step on SM107, the K = 64 step elsewhere): the architecture is
    a dimension of the class."""
    from flashinfer.fused_moe.batch_invariant.api_fp4 import (
        ALIGN_FP4,
        MXFP4,
        check_shape_fp4,
    )
    from flashinfer.fused_moe.batch_invariant.spec_mxfp4 import (
        expert_classes_mx,
        spec_fingerprint_mxfp4,
    )

    for dim, value in (("H", H), ("I", I)):
        if value <= 0 or value % ALIGN_FP4:
            raise ValueError(
                f"fingerprint('fused_moe_mxfp4'): {dim} {value} must be a positive multiple of {ALIGN_FP4} "
                "(the class's packed fp4 row alignment: whole scale blocks)"
            )
    rm, name, params, gated = _moe_class_terms(
        "fused_moe_mxfp4",
        top_k,
        num_experts,
        method,
        act,
        params,
        gated,
        n_group,
        topk_group,
    )
    # the class's complete shape rule (the layer's): a shape the runner refuses has no fingerprint
    check_shape_fp4(MXFP4, H, I, num_experts, top_k, bool(gated))
    family = _mx_family(arch, "fused_moe_mxfp4")
    return spec_fingerprint_mxfp4(
        H, I, top_k, num_experts, rm, name, params, gated, expert_classes_mx(family)
    )


def _moe_mxfp4w8a_fingerprint(
    H: int,
    I: int,
    top_k: int,
    num_experts: int,
    method: object = "Renormalize",
    act: object = "swiglu",
    params: Sequence[Optional[float]] = (),
    gated: Optional[bool] = None,
    arch=None,
    n_group: Optional[int] = None,
    topk_group: Optional[int] = None,
) -> str:
    """The mixed MXFP4-weight x MXFP8-activation MoE classes behind ``MoELayer`` with ``BatchInvariantFp4Config`` (the
    MXFP4 x MXFP8 pair): the dimensions of :func:`_moe_class_terms` under the same bounds plus the architecture (the
    instruction class of the dense mixed GEMM: the SM107 step folds 64 elements, the SM100 / SM103 one 32 and reads the
    e2m1 weight in 128-element runs, so H and I are multiples of 128 there; ``arch`` as for ``mm_mxfp8_mxfp4``, the current
    device by default)."""
    from flashinfer.fused_moe.batch_invariant.api_fp4 import MXFP4W8A, check_shape_fp4
    from flashinfer.fused_moe.batch_invariant.spec_mxfp4w8a import (
        BLOCK,
        granule_of,
        spec_fingerprint_mxfp4w8a,
    )

    from ..gemm.batch_invariant.schedule import mx_class_for

    fmt = mx_class_for("mxfp4w8a", _mx_family(arch, "fused_moe_mxfp4w8a"))
    gran = granule_of(fmt)
    for dim, value in (("H", H), ("I", I)):
        if value <= 0 or value % gran:
            raise ValueError(
                f"fingerprint('fused_moe_mxfp4w8a'): {dim} {value} must be a positive multiple of {gran} on the {fmt} "
                f"class (whole UE8M0 scale blocks of {BLOCK}; whole 128-element runs of the e2m1 weight on SM100 / SM103)"
            )
    rm, name, params, gated = _moe_class_terms(
        "fused_moe_mxfp4w8a",
        top_k,
        num_experts,
        method,
        act,
        params,
        gated,
        n_group,
        topk_group,
    )
    # the class's complete shape rule at the part's class (the layer's): a shape the runner refuses has no fingerprint
    check_shape_fp4(MXFP4W8A, H, I, num_experts, top_k, bool(gated), fmt)
    return spec_fingerprint_mxfp4w8a(
        H, I, top_k, num_experts, rm, name, params, gated, fmt
    )


def _megamoe_bf16_fingerprint(
    hidden: int,
    intermediate: int,
    top_k: int,
    num_experts: int,
    apply_routing_weights_before_fc2: bool = True,
    gate_up_clamp: float | None = None,
    arch=None,
    **numerical_kwargs,
) -> str:
    from ..moe_ep.batch_invariant.spec import spec_fingerprint

    return spec_fingerprint(
        hidden,
        intermediate,
        top_k,
        num_experts,
        apply_routing_weights_before_fc2=apply_routing_weights_before_fc2,
        gate_up_clamp=gate_up_clamp,
        arch=_mx_family(arch, "megamoe_bf16"),
        **numerical_kwargs,
    )


def _moe_mxfp8_fingerprint(
    H: int,
    I: int,
    top_k: int,
    num_experts: int,
    method: object = "Renormalize",
    act: object = "swiglu",
    params: Sequence[Optional[float]] = (),
    gated: Optional[bool] = None,
    n_group: Optional[int] = None,
    topk_group: Optional[int] = None,
    arch=None,
) -> str:
    """The MXFP8 x MXFP8 MoE classes behind ``MoELayer`` with ``BatchInvariantFp8BlockConfig`` under
    ``QuantConfig(MXFP8, MXFP8)``: the dimensions of :func:`_moe_class_terms` (the routing method with ``DeepSeekV3``'s
    groups, the activation with its scalars and gating) under the class's complete shape rule (the layer's: a shape the
    runner refuses has no receipt) plus the architecture (the instruction class of the dense MXFP8 GEMM: the SM107 step
    folds 64 elements, the SM100 / SM103 one 32; ``arch`` as for ``mm_mxfp8``, the current device by default)."""
    from flashinfer.fused_moe.batch_invariant.api_mxfp8 import check_shape_mxfp8
    from flashinfer.fused_moe.batch_invariant.spec_mxfp8 import (
        BLOCK,
        spec_fingerprint_mxfp8,
    )

    from ..gemm.batch_invariant.schedule import mx_class_for

    for dim, value in (("H", H), ("I", I)):
        if value <= 0 or value % BLOCK:
            raise ValueError(
                f"fingerprint('fused_moe_mxfp8'): {dim} {value} must be a positive multiple of {BLOCK} "
                "(whole UE8M0 scale blocks: the class's e4m3 row alignment)"
            )
    rm, name, params, gated = _moe_class_terms(
        "fused_moe_mxfp8",
        top_k,
        num_experts,
        method,
        act,
        params,
        gated,
        n_group,
        topk_group,
    )
    check_shape_mxfp8(H, I, num_experts, top_k, gated=gated)
    fmt = mx_class_for("mxfp8", _mx_family(arch, "fused_moe_mxfp8"))
    return spec_fingerprint_mxfp8(
        H, I, top_k, num_experts, rm, name, params, gated, fmt
    )


def _megamoe_nvfp4_fingerprint(
    hidden: int,
    intermediate: int,
    top_k: int,
    num_experts: int,
    implementation: str = "legacy",
    apply_routing_weights_before_fc2: bool = True,
    gate_up_clamp: float | None = None,
    input_norm_const: float = 1.0,
    has_fc1_alpha: bool = True,
    has_fc2_alpha: bool = True,
    has_fc1_norm_const: bool = True,
    arch=None,
    **numerical_kwargs,
) -> str:
    from ..moe_ep.batch_invariant.nvfp4_spec import spec_fingerprint

    return spec_fingerprint(
        hidden,
        intermediate,
        top_k,
        num_experts,
        arch=_mx_family(arch, "megamoe_nvfp4"),
        implementation=implementation,
        apply_routing_weights_before_fc2=apply_routing_weights_before_fc2,
        gate_up_clamp=gate_up_clamp,
        input_norm_const=input_norm_const,
        has_fc1_alpha=has_fc1_alpha,
        has_fc2_alpha=has_fc2_alpha,
        has_fc1_norm_const=has_fc1_norm_const,
        **numerical_kwargs,
    )


def _megamoe_mxfp4_fingerprint(
    hidden: int,
    intermediate: int,
    top_k: int,
    num_experts: int,
    quant_kind: str = "mxfp4_mxfp8",
    implementation: str = "standard",
    apply_routing_weights_before_fc2: bool = True,
    gate_up_clamp: float | None = None,
    arch=None,
    **numerical_kwargs,
) -> str:
    from ..moe_ep.batch_invariant.mxfp4_spec import spec_fingerprint

    return spec_fingerprint(
        hidden,
        intermediate,
        top_k,
        num_experts,
        arch=_mx_family(arch, "megamoe_mxfp4"),
        quant_kind=quant_kind,
        implementation=implementation,
        apply_routing_weights_before_fc2=apply_routing_weights_before_fc2,
        gate_up_clamp=gate_up_clamp,
        **numerical_kwargs,
    )


def _megamoe_mxfp8_fingerprint(
    hidden,
    intermediate,
    top_k,
    num_experts,
    quant_kind="mxfp8_e4m3",
    implementation="standard",
    apply_routing_weights_before_fc2=True,
    gate_up_clamp=None,
    arch=None,
    **numerical_kwargs,
):
    from ..moe_ep.batch_invariant.mxfp8_spec import spec_fingerprint

    return spec_fingerprint(
        hidden,
        intermediate,
        top_k,
        num_experts,
        arch=_mx_family(arch, "megamoe_mxfp8"),
        quant_kind=quant_kind,
        implementation=implementation,
        apply_routing_weights_before_fc2=apply_routing_weights_before_fc2,
        gate_up_clamp=gate_up_clamp,
        **numerical_kwargs,
    )


_MEGAMOE_NUMERICAL_DIMS = (
    "activation",
    "swiglu_alpha",
    "swiglu_beta",
    "situ_beta",
    "situ_linear_beta",
    "per_token_scale",
    "combine_dtype",
    "output_mode",
)


def _megamoe_a16_handler(kind):
    def compute(
        hidden,
        intermediate,
        top_k,
        num_experts,
        *,
        apply_routing_weights_before_fc2=kind != "w4a16",
        gate_up_clamp=None,
        arch=None,
        activation="swiglu",
        swiglu_alpha=None,
        swiglu_beta=None,
        situ_beta=None,
        situ_linear_beta=None,
        handoff_norm=False,
        output_mode="finalized",
    ):
        from ..moe_ep.batch_invariant.a16_spec import spec_fingerprint

        return spec_fingerprint(
            hidden,
            intermediate,
            top_k,
            num_experts,
            kind=kind,
            apply_routing_weights_before_fc2=apply_routing_weights_before_fc2,
            gate_up_clamp=gate_up_clamp,
            arch=_mx_family(arch, "megamoe_" + kind),
            activation=activation,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            handoff_norm=handoff_norm,
            output_mode=output_mode,
        )

    return compute


#: The FlashInfer APIs with a batch-invariant class, by API name.
CLASSES: Dict[str, ClassInfo] = {
    # the unified MoE layer with `BatchInvariantBf16Config`: the routing method and the activation (gated SwiGLU / ungated
    # ReLU^2) are dimensions of the class; the hidden and intermediate sizes fix the two GEMM classes
    "fused_moe": ClassInfo(
        "moe.bf16",
        ("H", "I", "top_k", "num_experts"),
        _moe_bf16_fingerprint,
        ("method", "act", "params", "gated", "n_group", "topk_group"),
    ),
    # the unified MoE layer with `BatchInvariantW4A16Config` (MXFP4 weights x bf16 activations): the bf16 classes on the
    # exactly decoded weights, the bf16 classes' dimensions (no architecture dimension: exact chains, the bf16 fold)
    "fused_moe_w4a16": ClassInfo(
        "moe.w4a16",
        ("H", "I", "top_k", "num_experts"),
        _moe_w4a16_fingerprint,
        ("method", "act", "params", "gated", "n_group", "topk_group"),
    ),
    "megamoe_bf16": ClassInfo(
        "megamoe.bf16",
        ("hidden", "intermediate", "top_k", "num_experts"),
        _megamoe_bf16_fingerprint,
        ("apply_routing_weights_before_fc2", "gate_up_clamp", "arch")
        + _MEGAMOE_NUMERICAL_DIMS,
    ),
    "megamoe_nvfp4": ClassInfo(
        "megamoe.nvfp4",
        ("hidden", "intermediate", "top_k", "num_experts"),
        _megamoe_nvfp4_fingerprint,
        (
            "implementation",
            "apply_routing_weights_before_fc2",
            "gate_up_clamp",
            "input_norm_const",
            "has_fc1_alpha",
            "has_fc2_alpha",
            "has_fc1_norm_const",
            "arch",
        )
        + _MEGAMOE_NUMERICAL_DIMS,
    ),
    "megamoe_mxfp4": ClassInfo(
        "megamoe.mxfp4",
        ("hidden", "intermediate", "top_k", "num_experts"),
        _megamoe_mxfp4_fingerprint,
        (
            "quant_kind",
            "implementation",
            "apply_routing_weights_before_fc2",
            "gate_up_clamp",
            "arch",
        )
        + _MEGAMOE_NUMERICAL_DIMS,
    ),
    "megamoe_mxfp8": ClassInfo(
        "megamoe.mxfp8",
        ("hidden", "intermediate", "top_k", "num_experts"),
        _megamoe_mxfp8_fingerprint,
        (
            "quant_kind",
            "implementation",
            "apply_routing_weights_before_fc2",
            "gate_up_clamp",
            "arch",
        )
        + _MEGAMOE_NUMERICAL_DIMS,
    ),
    **{
        "megamoe_" + kind: ClassInfo(
            "megamoe.a16",
            ("hidden", "intermediate", "top_k", "num_experts"),
            _megamoe_a16_handler(kind),
            (
                "apply_routing_weights_before_fc2",
                "gate_up_clamp",
                "arch",
                "activation",
                "swiglu_alpha",
                "swiglu_beta",
                "situ_beta",
                "situ_linear_beta",
                "handoff_norm",
                "output_mode",
            ),
        )
        for kind in ("w4a16", "w8a16_e4m3", "w8a16_e5m2")
    },
    # mm_bf16, mm_tf32, bmm_fp8, gemm_fp8_nt_groupwise, mm_mxfp8, mm_fp4 and mm_mxfp8_mxfp4 run cuDNN's batch-invariant
    # plan: their receipt is cuDNN's (`_cudnn_gemm_receipt`), named per architecture (`arch` defaults to the current CUDA
    # device's)
    "mm_bf16": ClassInfo(
        "gemm.bf16", ("N", "K"), _mm_bf16_fingerprint, ("bias", "arch")
    ),
    # the fp32-weight class (an lm_head or router weight read as TF32): the weight shape fixes its chunk rule; the
    # activation dtype is not a dimension (a bf16 activation gives the bits of its fp32 copy); the output dtype (fp32, the
    # default, or bf16) is the final conversion
    "mm_tf32": ClassInfo(
        "gemm.tf32", ("N", "K"), _mm_tf32_fingerprint, ("out_dtype", "arch")
    ),
    # the fp8 input dtype is a dimension (e4m3 and e5m2 are two classes of one API); the output dtype (bf16 / fp16) is
    # the chain's conversion; the batch is not a dimension; `arch` may also be "sm_90", whose bits are SM90's own
    "bmm_fp8": ClassInfo(
        "gemm.fp8",
        ("N", "K", "dtype", "out_dtype"),
        _bmm_fp8_fingerprint,
        ("arch",),
    ),
    # the block-scale fp8 class (DeepSeek-style 1x128 / 128x128 fp32 scales applied once per 128-element K block): K and the
    # output dtype are its dimensions (N enters neither the fold nor a chunk rule: the class has no split variant)
    "gemm_fp8_nt_groupwise": ClassInfo(
        "gemm.e4m3.kblock128",
        ("K", "out_dtype"),
        _gemm_fp8_nt_groupwise_fingerprint,
        ("arch",),
    ),
    # the architecture is a dimension of the MXFP8 class: the sm_107 instruction folds 64 elements per step, the sm_100 /
    # sm_103 one 32 (gemm.mxfp8.*64 vs gemm.mxfp8.*); `arch` defaults to the current CUDA device's
    "mm_mxfp8": ClassInfo(
        "gemm.mxfp8", ("N", "K", "out_dtype"), _mm_mxfp8_fingerprint, ("arch",)
    ),
    # the 4-bit classes: `use_nvfp4` picks NVFP4 (e4m3 scales per 16, gemm.nvfp4.*) or MXFP4 (UE8M0 per 32, gemm.mxfp4.*);
    # the architecture is a dimension as for mm_mxfp8 (the sm_107 instruction folds 128 elements per step: on SM107 the
    # MXFP4 class is gemm.mxfp4.*128, the NVFP4 class gemm.nvfp4.*128 for the weight shapes its chunk rule leaves unsplit
    # and gemm.nvfp4.* otherwise); the caller's alpha is the chain's `mul.rn`, its value an input
    "mm_fp4": ClassInfo(
        "gemm.fp4",
        ("N", "K", "out_dtype"),
        _mm_fp4_fingerprint,
        ("use_nvfp4", "arch"),
    ),
    # the mixed MX classes (e2m1 weights x e4m3 activations, UE8M0 scales per 32 on both) behind `mm_mxfp8_mxfp4`, the
    # pair's only dense kernel in FlashInfer (both values of its `batch_invariant` flag run the class); the architecture is
    # a dimension as for mm_mxfp8 (gemm.mxfp4w8a.*64 on SM107, gemm.mxfp4w8a.* elsewhere)
    "mm_mxfp8_mxfp4": ClassInfo(
        "gemm.mxfp4w8a",
        ("N", "K", "out_dtype"),
        _mm_mxfp4w8a_fingerprint,
        ("arch",),
    ),
    # rmsnorm(batch_invariant=True) runs cuDNN's batch-invariant RMSNorm plan: the hidden size and the input dtype are
    # the class's dimensions (cuDNN-FE names the class of a row by them); the receipt is cuDNN's, named per architecture
    # as for the cuDNN GEMMs (`arch` defaults to the current CUDA device's)
    "rmsnorm": ClassInfo(
        "rmsnorm", ("hidden", "dtype"), _rmsnorm_fingerprint, ("arch",)
    ),
    # the three attention wrappers compute one class per head dim and mask mode: under the causal class a token's output depends
    # on its KV position, its head and the window alone, under the non-causal class (`causal=False`) on its request's key count
    # and its head alone; prefill and decode (and the paged and ragged KV layouts) are one class per mode. The mode is a fixed
    # dimension of the prefill wrappers' receipt (their plan() defaults to the non-causal class) and optional for the decode
    # wrapper, whose default (a single token per request, or `is_causal=None`) is the causal class. `lse_base` names the
    # class's LSE member (`return_lse=True`), a receipt of its own per head dim, mode and base; `sinks=True` names the sink
    # member (a call with attention sinks), with its own output and LSE receipts in each mode. The KV cache dtype is an optional
    # dimension: bf16 (the default) names the bf16 class, torch.float8_e4m3fn / torch.float8_e5m2 the fp8-KV classes
    # (attention.e4m3kv / attention.e5m2kv: exactly widened fp8 leaves, the key scale inside the log2 constant, one mul by the
    # value scale before the conversion) and torch.uint8 the NVFP4-KV class (attention.nvfp4kv: e2m1 values times their e4m3
    # block scales as exact bf16 leaves, the same chain); `use_token_head_sf=True` with an fp8 kv_dtype names the
    # per-(token, head)-scale classes (attention.e4m3kv_th / attention.e5m2kv_th: exactly widened fp8 leaves, each key's score
    # multiplied by its key scale before the softmax step and each key's probability by its value scale before the bf16
    # rounding of the PV operand, under the bf16 class's constant and epilogue)
    # -- each format under either mask mode, with the LSE and sink members of its own
    "BatchDecodeWithPagedKVCacheWrapper": ClassInfo(
        "attention.bf16",
        ("head_dim",),
        _attention_fingerprint,
        (
            "causal",
            "lse_base",
            "sinks",
            "kv_dtype",
            "use_token_head_sf",
            "device",
            "dtype",
            "window_left",
            "page_size",
        ),
    ),
    # a prefill plan with a custom mask runs the explicit-key-set class (`custom_mask=True`): a token's output depends on its own
    # mask row (ANDed with the window), its head and its request's keys alone; `causal` is not a dimension of that class (the
    # plan does not read it with a mask), so the receipt does not require it then. The decode wrapper takes no mask
    "BatchPrefillWithPagedKVCacheWrapper": ClassInfo(
        "attention.bf16",
        ("head_dim", "causal"),
        _attention_fingerprint,
        (
            "custom_mask",
            "lse_base",
            "sinks",
            "kv_dtype",
            "use_token_head_sf",
            "device",
            "dtype",
            "window_left",
            "page_size",
        ),
        note=_PREFILL_CAUSAL_NOTE,
        waived=(("custom_mask", "causal"),),
    ),
    "BatchPrefillWithRaggedKVCacheWrapper": ClassInfo(
        "attention.bf16",
        ("head_dim", "causal"),
        functools.partial(_attention_fingerprint, ragged=True),
        (
            "custom_mask",
            "lse_base",
            "sinks",
            "kv_dtype",
            "use_token_head_sf",
            "device",
            "dtype",
            "window_left",
            "page_size",
        ),
        note=_PREFILL_CAUSAL_NOTE,
        waived=(("custom_mask", "causal"),),
    ),
    # the ranged class: the same dataflow over the causal keys united with one bidirectional key range per query token (its
    # own receipt: what a row may see is part of the class; a row without a range has the causal class's term and bits). The
    # wrapper has one mask mode, so its receipt takes no `causal`
    "BatchPrefillWithCausalBidirectionalRangesWrapper": ClassInfo(
        "attention.bf16", ("head_dim",), _attention_ranges_fingerprint, ("lse_base",)
    ),
    # the unified MoE layer with `BatchInvariantFp8PerTensorConfig`: the same dimensions as `fused_moe`; the static per-tensor
    # scales are inputs of the class (their values never enter the identifier)
    "fused_moe_fp8": ClassInfo(
        "moe.e4m3",
        ("H", "I", "top_k", "num_experts"),
        _moe_fp8_fingerprint,
        ("method", "act", "params", "gated", "n_group", "topk_group"),
    ),
    # the unified MoE layer with `BatchInvariantFp4Config` (the NVFP4 x NVFP4 pair: NVFP4 experts, per-token NVFP4
    # activations): the dimensions of the bf16 MoE classes plus the architecture (the instruction class of each expert
    # weight shape)
    "fused_moe_nvfp4": ClassInfo(
        "moe.nvfp4",
        ("H", "I", "top_k", "num_experts"),
        _moe_nvfp4_fingerprint,
        (
            "method",
            "act",
            "params",
            "gated",
            "arch",
            "intermediate",
            "n_group",
            "topk_group",
        ),
    ),
    # the unified MoE layer with `BatchInvariantFp8BlockConfig` under `QuantConfig(DeepSeekFp8, DeepSeekFp8)`: the same
    # dimensions as `fused_moe` for the DeepSeek-style block-scale classes `moe.e4m3bs.<act>` (the block scales are inputs of
    # the class: their values never enter the identifier), the scale block size a dimension
    "fused_moe_fp8bs": ClassInfo(
        "moe.e4m3bs",
        ("H", "I", "top_k", "num_experts"),
        _moe_fp8bs_fingerprint,
        (
            "method",
            "act",
            "params",
            "gated",
            "deepseek_fp8_block_size",
            "n_group",
            "topk_group",
        ),
    ),
    # the unified MoE layer with `BatchInvariantFp8BlockConfig` under `QuantConfig(MXFP8, MXFP8)` (the fp8-block backend
    # groups the fp8 formats with block scales under one key, the pair selecting the classes): the bf16 classes' dimensions
    # plus the architecture (the instruction class of the dense MXFP8 GEMM, as for mm_mxfp8)
    "fused_moe_mxfp8": ClassInfo(
        "moe.mxfp8",
        ("H", "I", "top_k", "num_experts"),
        _moe_mxfp8_fingerprint,
        ("method", "act", "params", "gated", "arch", "n_group", "topk_group"),
    ),
    # the MXFP4 x MXFP4 pair of the same backend (UE8M0 block scales on both operands: no global or per-token scale, no
    # static-intermediate class)
    "fused_moe_mxfp4": ClassInfo(
        "moe.mxfp4",
        ("H", "I", "top_k", "num_experts"),
        _moe_mxfp4_fingerprint,
        ("method", "act", "params", "gated", "arch", "n_group", "topk_group"),
    ),
    # the unified MoE layer with `BatchInvariantFp4Config` (the MXFP4 x MXFP8 pair): the bf16 classes' dimensions plus the
    # architecture (the instruction class of the dense mixed MXFP4 x MXFP8 GEMM, as for mm_mxfp8_mxfp4)
    "fused_moe_mxfp4w8a": ClassInfo(
        "moe.mxfp4w8a",
        ("H", "I", "top_k", "num_experts"),
        _moe_mxfp4w8a_fingerprint,
        ("method", "act", "params", "gated", "arch", "n_group", "topk_group"),
    ),
}


def fingerprint(op: str, **dims) -> str:
    """The receipt of a batch-invariant output: the fingerprint of the consistency class the FlashInfer API ``op``
    computes under ``batch_invariant=True`` for the fixed dimensions ``dims``.

    The guarantee is scoped to ``(fingerprint, FlashInfer version, architecture)``: two outputs with the same
    fingerprint, the same inputs and the same environment are the same bits, whatever the batch, the configuration
    the dispatcher picked or the API path. A fingerprint change is a release-note item.

    ``megamoe_bf16`` describes the SM100 / SM103 / SM107 BF16 MegaMoE chain with precomputed routing: two
    padded K16 MMA folds, NaN-propagating clamps, the pinned approximate SwiGLU, the BF16 handoff and
    combine wire, and the ordered slot fold. Its dimensions are ``hidden``, ``intermediate``, ``top_k``
    and ``num_experts``; routing-weight placement, the FP32 clamp and ``arch`` are optional. The batch,
    capacity, packing and scheduling are not dimensions. The environment scope additionally fixes EP
    topology, expert placement and the compiler stack. SM107 requires native ``sm_107a`` compilation
    and has its own architecture receipt. This is distinct from the regular MoE class.

    ``megamoe_nvfp4`` takes the same four dimensions and isolates ``legacy``,
    ``standard`` and ``genphase`` implementations and every architecture. Its
    arithmetic uses E2M1 values/E4M3 block16 scales, K64 or K128 block-scaled
    MMA, FP32 dequantization, SwiGLU, block16 intermediate requantization,
    BF16 combine storage and ordered slot reduction. ``input_norm_const`` and
    optional per-expert scale presence are additional dimensions. Public Mega
    APIs materialize all three omitted scale tensors as ones, so their presence
    defaults to True here. Scale values remain runtime inputs. The receipt's
    main boundary is packed NVFP4 plus scales; separate components describe
    the BF16 staging recipe. Prequantized calls supply that boundary directly.

    ``megamoe_mxfp4`` uses UE8M0 block32 scales and takes ``quant_kind``
    (``mxfp4_mxfp8`` for E2M1 weights/E4M3 activations, or Rubin-only ``mxfp4``
    for E2M1 operands), ``implementation`` (``standard`` or ``genphase``),
    routing-weight placement, clamp and architecture. Global scales are absent.
    Input staging's normal-scale floor and FC1's paired amax/soft-mask recipe
    remain separate components. UE8M0 conversion uses RP rounding and the
    actual BF16 roundtrip; byte zero represents 2^-127. Packed/scaled operands
    are the main boundary, as for the NVFP4 class.

    ``megamoe_mxfp8`` describes E4M3 or E5M2 operands with UE8M0 block32
    scales. ``quant_kind`` selects ``mxfp8_e4m3`` or ``mxfp8_e5m2``;
    implementation and architecture remain separate classes. Legacy supports
    early routing weights and preserves its sigmoid-first association,
    NaN-propagating amax and explicit normalization-by-one operations. Next
    implementations use paired amax and the soft-mask recipe. All BI input
    staging uses the normal-scale floor. Packed/scaled operands are the main
    boundary; input staging is a separate component.

    The seven cuDNN GEMMs return ``gemm-cudnn-<tag>-sm<cc>-<digest>``. Their receipts cover the weight shape
    ``N, K``, the class and formats, the architecture, and the cuDNN Frontend and CuTe DSL versions. The batch size,
    row count, scale values and selected execution plan do not enter the digest. The optional ``arch`` defaults to
    the current CUDA device. Pass an architecture name (``"sm_100"``, ``"sm_103"`` or ``"sm_107"``; ``"sm_90"`` for
    ``bmm_fp8``), a compute capability or a ``torch.device`` to select it explicitly. The receipts of ``mm_tf32``,
    ``bmm_fp8`` and ``gemm_fp8_nt_groupwise`` require ``nvidia-cudnn-frontend >= 1.36``, as those operators do.

    * ``mm_bf16`` accepts ``bias=True`` for the biased epilogue.
    * ``mm_tf32`` (the fp32-weight class ``gemm.tf32``) accepts ``out_dtype`` (fp32, the default, or bf16); the
      activation dtype is not a dimension (a bf16 activation gives the bits of its fp32 copy).
    * ``bmm_fp8`` requires the input ``dtype`` (``torch.float8_e4m3fn`` or ``torch.float8_e5m2``) and ``out_dtype``
      (bf16 / fp16).
    * ``mm_mxfp8``, ``mm_fp4`` and ``mm_mxfp8_mxfp4`` require ``out_dtype`` (bf16 / fp16). For ``mm_fp4``,
      ``use_nvfp4=True`` (the default) selects NVFP4 and ``False`` selects MXFP4.
    * ``gemm_fp8_nt_groupwise`` takes ``K`` and ``out_dtype`` (bf16 / fp16), not ``N``: the block-scale class
      ``gemm.e4m3.kblock128`` (e4m3 operands, fp32 scales per 1x128 block of A and per 128x128 block of B) scales each
      128-element K block's fp32 product before adding it to the sum, in block order, and has no split variant, so N
      changes no bit.

    ``rmsnorm`` returns ``rmsnorm-cudnn-<dtype>-sm<cc>-<digest>`` under the same rule. It requires the ``hidden`` size and
    the input ``dtype`` (``torch.bfloat16``, ``torch.float16`` or ``torch.float32``), which name the cuDNN Frontend's
    class of a row; the row count and the weight and output dtypes do not enter the digest. ``arch`` is as above.

    ``chunk_gated_delta_rule`` takes no dimension: the class ``gdn.bf16.c64`` is the native SM100 / SM103 / SM107 chunked GDN
    prefill kernel without context parallelism (64-token chunks, fp32 state, log-domain gates and the Q / K l2-norm)
    and the decode step kernel that computes its rows; the head counts, the batch, the slot and the position are not
    dimensions of the per-head term, and the receipt digests the kernel sources that are the term.

    ``recurrent_kda`` takes no dimension: the class ``kda.bf16.c16`` is the native SM100 / SM103 / SM107 chunked KDA prefill
    kernel on its pinned route (16-token chunks, fp32 state, the fused gate and Q / K normalization) and the decode
    step kernel that computes its rows from the open chunk's cached rows; the head count, the batch, the slot and the position are
    not dimensions of the per-head term, and the receipt digests the kernel sources that are the term.

    The attention wrappers take ``head_dim`` and the mask mode ``causal``: the tile and chunk grid, the online-softmax step
    and the chunk merge are functions of the head dim alone; the batch, the sequence lengths, the page size, the KV layout
    and the configuration do not enter a class's arithmetic (the page size can select the class, below), and ``BatchPrefillWithPagedKVCacheWrapper``,
    ``BatchDecodeWithPagedKVCacheWrapper`` and ``BatchPrefillWithRaggedKVCacheWrapper`` share the fingerprint of a mode
    (their outputs for one token are the same bits). ``causal=True`` names the causal class, ``causal=False`` the non-causal
    class (prefill with ``causal=False``, decode with ``q_len_per_req > 1`` and ``is_causal=False``): every token sees its
    request's whole key range, so the same token has a different term and a different fingerprint
    (``attn-bf16-d<D>-nc-*``). For the two prefill wrappers ``causal`` is a fixed dimension, to be given as the value passed
    to ``plan()``: their ``plan()`` defaults to ``causal=False``, the non-causal class, so a receipt without the mode would
    name a class the default plan does not run, and an omitted or ``None`` ``causal`` raises. For the decode wrapper it is
    optional: omitted or ``None`` is the causal class, as ``is_causal=None`` is in its ``plan()``, and a single-token decode
    step is the causal class whatever ``is_causal`` says. The sliding window (``window_left``) is a per-call input of the
    causal class, like the KV position: the receipt is the digest of the class's no-window sample row and covers windowed
    calls too. The two prefill wrappers also take ``custom_mask=True``: a ``plan()`` with ``custom_mask`` /
    ``packed_custom_mask`` runs the explicit-key-set class (``attn-bf16-d<D>-mask-*``), in which a token's visible keys are
    its own mask row (ANDed with the window) instead of a range of its position or request. The mask replaces the
    position-derived keys, so ``causal`` is neither required nor read with ``custom_mask=True`` (as ``plan()`` does not read it
    with a mask). The mask is data of that class, like the KV position of the causal one: one receipt covers every mask; a mask
    row whose visible keys (after the window) are a causal range gives the causal class's bits, and a row that sees every
    key of its request (an all-ones mask row with no window cutting it) the non-causal class's. With ``device`` on SM100 /
    SM103, where ``backend="auto"`` runs cuDNN's class, ``window_left >= 0`` (a windowed layer) and a low-bit ``kv_dtype``
    other than per-tensor fp8, both at head_dim 256, name FlashInfer's class, which every plan of such a layer runs; so
    does a per-tensor fp8 cache at head_dim 256 when the layer's paged cache has pages of fewer than 8 tokens. For such a
    per-tensor fp8 layer (no window, a cuDNN-FE whose D256 row takes fp8) the page size selects the class, so
    ``fingerprint(..., device=..., page_size=...)`` and the ragged wrapper's ``plan(kv_page_size=...)`` take the layer's
    page size and raise ``ValueError`` without it. FlashInfer's class takes bf16 queries and outputs only.
    ``BatchPrefillWithCausalBidirectionalRangesWrapper`` takes ``head_dim`` alone (it has one mask mode) and names the ranged
    class (``attn-bf16-d<D>-br-*``): the same tiles, chunks, softmax step and merge over the causal keys united with the token's
    bidirectional key range. The ranges and the two windows are per-call inputs like the KV position; a token without a
    range has the causal class's term, so its bits are those of the three wrappers above, and a token whose range is its
    request's whole key range has the non-causal class's.

    >>> fingerprint("BatchPrefillWithPagedKVCacheWrapper", head_dim=128, custom_mask=True)  # doctest: +SKIP
    'attn-bf16-d128-mask-...'

    The optional ``lse_base`` (``"log2"`` or ``"ln"``) names the LSE member the wrappers return with
    ``return_lse=True`` -- ``add.rn(mul.rn(m, c), lg2.approx.ftz(l))`` of the row's final maximum and sum, times
    ``fp32(ln 2)`` in base e -- with its own receipt per head dim, mode and base; the receipt without it is the attention
    output's and does not depend on whether the LSE is requested. The optional ``sinks=True`` names the sink member, the
    class of a call with attention sinks (one more merge per row, of its final state with a virtual key of the head's sink
    logit: ``attn-bf16-d<D>-sink-...``, and with ``lse_base`` the LSE that includes the sink); the sink values are per-call
    inputs, and the receipts without ``sinks`` are those of calls without sinks. The LSE member exists under all four mask
    modes (``custom_mask=True`` and the ranges wrapper take ``lse_base`` too); the sink member exists under the causal and the
    non-causal mode only (``custom_mask=True`` with ``sinks=True`` raises, and the ranges wrapper takes no ``sinks``).
    The mode precedes the members in the name (``attn-bf16-d<D>-nc-lse-<base>-...``, ``attn-bf16-d<D>-nc-sink-...``,
    ``attn-bf16-d<D>-nc-sink-lse-<base>-...``).
    The optional ``kv_dtype`` names the KV cache format: ``torch.bfloat16`` (the default) is the bf16 class,
    ``torch.float8_e4m3fn`` / ``torch.float8_e5m2`` the fp8-KV classes (``attn-e4m3kv-d...`` / ``attn-e5m2kv-d...``: the fp8
    keys and values widened to bf16 exactly at every leaf, the per-tensor ``k_scale`` inside the one binary32 constant ``c =
    fp32(sm_scale * k_scale * log2 e)``, and one ``mul.rn`` by ``v_scale`` before the single rounding) and ``torch.uint8``
    the NVFP4-KV class (``attn-nvfp4kv-d...``: the e2m1 values times their e4m3 block scales as exact bf16 leaves, the same
    chain); the scales' values, like the cache, are inputs. The optional ``use_token_head_sf=True`` with an fp8 ``kv_dtype``
    names the per-(token, head)-scale classes (``attn-e4m3kv_th-d...`` / ``attn-e5m2kv_th-d...``, the wrappers'
    ``plan(use_token_head_sf=True)``): the K and V leaves are the fp8 values widened exactly, the score of key ``j`` is
    ``mul.rn(s_j, k_sf[j, kv_head])`` before the tile step, and the PV operand of key ``j`` is ``cvt.rn.bf16(mul.rn(p_j,
    v_sf[j, kv_head]))`` while the row sum adds the unscaled ``p_j``; ``c`` and the epilogue are the bf16 class's. The scale
    tensors' values, like the cache, are inputs. Every KV cache format has both mask modes: ``causal=False`` with a
    ``kv_dtype`` names that format's non-causal class (``attn-e4m3kv-d<D>-nc-*`` and so on).
    The LSE and sink members exist for every KV cache format: ``lse_base`` / ``sinks=True`` together with a ``kv_dtype``
    name that format's members (``attn-<kv>-d<D>-[nc-][sink-]lse-<base>-...``, ``attn-<kv>-d<D>-[nc-]sink-...``). The LSE is
    that of the scaled scores (the key scale is inside ``c``, or per key in the token-head-scale classes) and no value
    scale enters it; the sink is a key of zero value, so the value scale multiplies the output after the sink's normaliser.

    ``trtllm_batch_decode_with_kv_cache_mla`` and ``trtllm_prefill_with_kv_cache_mla`` (sparse MLA on SM100 / SM103 /
    SM107) take the Q / KV ``dtype`` (``torch.float8_e4m3fn`` or ``torch.bfloat16``) and ``head_dim`` (576 for RoPE rows,
    512 for NoPE rows): the classes ``mla.sparse.<dtype>.d<head_dim>`` are a two-CTA sparse MLA kernel on one pinned
    schedule whose sources the classes own (``flashinfer/batch_invariant/mla/kernel``), and the receipt digests that
    schedule, those sources and the installed ``nvidia-cutlass-dsl`` version. The head count, the list width, the batch
    and the call shape (prefill, chunk, decode, multi-token) are not dimensions.

    >>> fingerprint("mm_bf16", N=4096, K=4096, arch="sm_100")  # doctest: +SKIP
    'gemm-cudnn-bf16-sm100-...'
    >>> fingerprint("mm_bf16", N=4096, K=4096, bias=True, arch="sm_100")  # doctest: +SKIP
    'gemm-cudnn-bf16-bias-sm100-...'
    >>> fingerprint("BatchPrefillWithPagedKVCacheWrapper", head_dim=128, causal=True)  # doctest: +SKIP
    'attn-bf16-d128-...'
    >>> fingerprint("BatchPrefillWithPagedKVCacheWrapper", head_dim=128, causal=False)  # doctest: +SKIP
    'attn-bf16-d128-nc-...'
    >>> fingerprint("BatchDecodeWithPagedKVCacheWrapper", head_dim=128)  # doctest: +SKIP
    'attn-bf16-d128-...'
    >>> fingerprint("bmm_fp8", N=4096, K=4096, dtype=torch.float8_e4m3fn, out_dtype=torch.bfloat16, arch="sm_100")  # doctest: +SKIP
    'gemm-cudnn-e4m3-bf16-sm100-...'
    >>> fingerprint("gemm_fp8_nt_groupwise", K=7168, out_dtype=torch.bfloat16, arch="sm_100")  # doctest: +SKIP
    'gemm-cudnn-e4m3-kblock128-bf16-sm100-...'
    >>> fingerprint("mm_tf32", N=4096, K=7168, arch="sm_100")  # doctest: +SKIP
    'gemm-cudnn-tf32-f32-sm100-...'
    >>> fingerprint("mm_mxfp8", N=4096, K=4096, out_dtype=torch.bfloat16, arch="sm_107")  # doctest: +SKIP
    'gemm-cudnn-mxfp8-bf16-sm107-...'
    >>> fingerprint("mm_fp4", N=4096, K=4096, out_dtype=torch.bfloat16, arch="sm_100")  # doctest: +SKIP
    'gemm-cudnn-nvfp4-bf16-sm100-...'
    >>> fingerprint("mm_mxfp8_mxfp4", N=4096, K=4096, out_dtype=torch.bfloat16, arch="sm_100")  # doctest: +SKIP
    'gemm-cudnn-mxfp4w8a-bf16-sm100-...'
    >>> fingerprint("rmsnorm", hidden=4096, dtype=torch.bfloat16, arch="sm_100")  # doctest: +SKIP
    'rmsnorm-cudnn-bf16-sm100-...'
    >>> fingerprint("BatchDecodeWithPagedKVCacheWrapper", head_dim=128, kv_dtype=torch.float8_e4m3fn)  # doctest: +SKIP
    'attn-e4m3kv-d128-...'
    >>> fingerprint("BatchDecodeWithPagedKVCacheWrapper", head_dim=128, kv_dtype=torch.float8_e4m3fn, use_token_head_sf=True)  # doctest: +SKIP
    'attn-e4m3kv_th-d128-...'
    >>> fingerprint("recurrent_kda")  # doctest: +SKIP
    'kda-bf16-c16-engine-...'
    >>> fingerprint("fused_moe_fp8", H=2048, I=768, top_k=8, num_experts=128)  # doctest: +SKIP
    'moe-...'
    >>> fingerprint("BatchPrefillWithPagedKVCacheWrapper", head_dim=128, lse_base="ln")  # doctest: +SKIP
    'attn-bf16-d128-lse-ln-...'
    >>> fingerprint("BatchDecodeWithPagedKVCacheWrapper", head_dim=64, sinks=True)  # doctest: +SKIP
    'attn-bf16-d64-sink-...'

    ``fused_moe_fp8`` takes the dimensions of ``fused_moe`` for the fp8 per-tensor classes ``moe.e4m3.<act>`` behind
    ``BatchInvariantFp8PerTensorConfig``: the fp8 GEMM folds at ``K = H`` and ``K = I``, the fused e4m3 quantization of the
    activation on the alpha-scaled accumulators and GEMM2's scaled chain are the specification; the static per-tensor
    scales, like the operands, are inputs.
    >>> fingerprint("chunk_gated_delta_rule")  # doctest: +SKIP
    'gdn-bf16-c64-...'
    """
    info = CLASSES.get(op)
    if info is None:
        raise ValueError(
            f"no batch-invariant class behind {op!r}; the APIs with one are {sorted(CLASSES)}"
        )
    unknown = sorted(set(dims) - set(info.dims) - set(info.optional))
    if unknown:
        raise TypeError(
            f"fingerprint({op!r}) takes the fixed dimensions {list(info.dims)} and the optional {list(info.optional)}, not {unknown}"
        )
    # a fixed dimension has no default: one passed as None is as missing as one left out
    waived = {d for flag, d in info.waived if dims.get(flag)}
    missing = [d for d in info.dims if dims.get(d) is None and d not in waived]
    if missing:
        raise TypeError(
            f"fingerprint({op!r}) needs the fixed dimensions {missing}"
            + (f": {info.note}" if info.note else "")
        )
    return info.fingerprint(**dims)


def class_name(op: str) -> str:
    """The consistency class (family) name behind the API ``op`` (``"gemm.bf16"``; ``"gemm.tf32"`` behind ``mm_tf32``;
    ``"gemm.fp8"`` for the two fp8 classes
    ``gemm.e4m3`` / ``gemm.e5m2`` behind ``bmm_fp8``; ``"gemm.e4m3.kblock128"`` behind ``gemm_fp8_nt_groupwise``;
    ``"gemm.mxfp8"`` for the two MXFP8 classes behind ``mm_mxfp8``;
    ``"gemm.fp4"`` for the NVFP4 and MXFP4 classes behind ``mm_fp4``; ``"gemm.mxfp4w8a"`` for the mixed MX classes behind
    ``mm_mxfp8_mxfp4``)."""
    info = CLASSES.get(op)
    if info is None:
        raise ValueError(
            f"no batch-invariant class behind {op!r}; the APIs with one are {sorted(CLASSES)}"
        )
    return info.name


#: The attention wrappers that accept ``use_cuda_graph=True`` together with ``batch_invariant=True`` (class names of
#: :mod:`flashinfer`): the wrapper is built over persistent ``paged_kv_*`` buffers, ``run()`` is captured once and a
#: ``plan()`` (for the decode wrapper also :func:`flashinfer.decode.fast_decode_plan`) before every replay refreshes what the
#: captured launch follows, within the shape fixed at construction and at the first plan (the batch size and
#: ``q_len_per_req`` of the decode wrapper; the request slots and the row capacity of the prefill wrapper) -- the contract
#: stated in each wrapper's docstring. A wrapper that is not listed refuses the flag. Engines test membership here; how a
#: listed wrapper holds its buffers (``bind_graph_buffers`` and the like) is private and may change.
ATTENTION_CUDA_GRAPH_WRAPPERS = (
    "BatchDecodeWithPagedKVCacheWrapper",
    "BatchPrefillWithPagedKVCacheWrapper",
)

#: The wrappers among ``ATTENTION_CUDA_GRAPH_WRAPPERS`` that also take custom masks under ``use_cuda_graph=True`` with
#: ``batch_invariant=True``: built with ``custom_mask_buf`` / ``mask_indptr_buf``, every ``plan(custom_mask=...)`` before a
#: replay brings the batch's mask (the tree-verify step of speculative decoding). A wrapper that is not listed refuses a
#: mask buffer, or a mask, in that mode. Engines test membership here.
ATTENTION_CUDA_GRAPH_CUSTOM_MASK_WRAPPERS = ("BatchPrefillWithPagedKVCacheWrapper",)


def set_attention_class(mode: Optional[str]) -> Optional[str]:
    """Select the class of ``backend="auto", batch_invariant=True`` attention for wrappers built and receipts named from here
    on: ``"flashinfer"`` keeps FlashInfer's own class on every architecture (e.g. for mixed-length masked prefill under
    ``use_cuda_graph=True``, which cuDNN's class declines), ``"auto"`` the routing rule. Precedence: a value set here
    overrides the ``FLASHINFER_BI_ATTENTION_CLASS`` environment variable; ``None`` clears it, so the variable applies
    again (``"auto"`` when unset). One process-wide policy, read when a wrapper is built (no per-plan choice), so every
    wrapper of a layer and ``fingerprint()`` name one class. Returns the previous value set here."""
    from ..attention.batch_invariant.wrappers import set_attention_class as _set

    return _set(mode)


__all__ = [
    "ATTENTION_CUDA_GRAPH_CUSTOM_MASK_WRAPPERS",
    "ATTENTION_CUDA_GRAPH_WRAPPERS",
    "CLASSES",
    "ClassInfo",
    "BatchInvariantUnsupportedError",
    "check_device",
    "class_name",
    "fingerprint",
    "is_supported_device",
    "set_attention_class",
]

# The quantization, sampling, GDN and KDA classes register themselves here (their modules keep the mode's registry generic).
from .gdn.classes import register as _register_gdn  # noqa: E402
from .kda.classes import register as _register_kda  # noqa: E402
from .quantization.classes import register as _register_quantization  # noqa: E402
from .sampling.classes import register as _register_sampling  # noqa: E402

from .mla.classes import register as _register_mla  # noqa: E402

_register_quantization(CLASSES, ClassInfo)
_register_sampling(CLASSES, ClassInfo)
_register_gdn(CLASSES, ClassInfo)
_register_kda(CLASSES, ClassInfo)
_register_mla(CLASSES, ClassInfo)
