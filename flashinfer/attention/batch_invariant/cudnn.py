# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The cuDNN batch-invariant attention class behind ``backend="auto", batch_invariant=True`` on the paged decode, paged
prefill and ragged prefill wrappers wherever cuDNN-FE provides it: SM90, SM120, SM121, where FlashInfer's own class has no kernel, and
SM100 / SM103 / SM107 (``wrappers.AUTO_CUDNN_ARCHS``; FlashInfer's class remains the delegate there on a cuDNN-FE without the class,
and for the bidirectional-ranges wrapper, and plans windowed layers at
head_dim 256, NVFP4 / per-(token, KV head) fp8 KV caches at head_dim 256 and per-tensor fp8 ones whose layer has pages below 8 tokens
on it: ``wrappers.auto_keeps_flashinfer_class``).

cuDNN-FE runs the class through its graph API with the ``BATCH_INVARIANT`` numerical note (``pygraph.sdpa``; FROST engines
``sdpa_fwd_sm90_bi`` on SM90, ``sdpa_fwd_sm100_bi`` / ``sdpa_fwd_sm100_bi_swap`` on SM100 / SM103, ``sdpa_fwd_sm107_bi`` on
SM107, ``sdpa_fwd_sm120_bi`` on SM120 / SM121). The guarantee is the mode's:
a token's output and LSE bits depend on its own Q, K, V, position, head, window and sink alone -- not on the batch around it,
its padding, the SM count, the plan or the graph capacities -- and every wrapper computes the same bits for the same token,
so prefill, chunked prefill, ragged prefill, decode and multi-token decode agree. It is cuDNN's class, not FlashInfer's: its
bits differ from ``attention.bf16`` and match a cuDNN-FE training forward with the same note. cuDNN declines a graph outside
its class (``cudnnGraphNotSupportedError``); that surfaces as :class:`BatchInvariantUnsupportedError` and nothing falls back,
since a fallback would mix two classes in one model.

Supported: fp16 / bf16 queries and output of one dtype over a KV cache of that dtype; causal (bottom-right) with an optional
left window, or non-causal; LSE (base 2 or e, ``NH`` / ``HN``, on prefill); sinks; the page sizes cuDNN-FE's engine takes (a multiple of 8 that
divides the 64-row (SM90) or 128-row KV tile or is a multiple of it, and 1, 2 or 4 on SM90 / SM10x); ``NHD`` / ``HND``; GQA. Head dims are
cuDNN's: 64 and 128 everywhere, 256 on SM90 and SM10x; SM120 and SM121 serve
64 and 128 without custom masks, over fp16 / bf16 KV caches. On SM90 / SM10x at head dims 64 and 128, also low-bit KV
caches that cuDNN widens exactly into its 16-bit MMA: fp8 (e4m3 / e5m2) with per-tensor ``k_scale`` / ``v_scale``; NVFP4
(``kv_data_type=torch.uint8``, paged wrappers) with the per-tensor scales and the ``kv_cache_sf`` e4m3 block scales, V scales
linear or ``plan(v_sf_swizzled=True)``; fp8 with ``plan(use_token_head_sf=True)`` and ``kv_cache_sf`` float32 per-(token, KV
head) scales (paged wrappers). ``k_scale`` multiplies the score scale and ``v_scale`` the output before its one rounding, both
inside the kernel. Not supported: a custom mask over a low-bit cache, ranges, soft cap. Eager ``run()`` after ``plan()`` may be
captured into a CUDA graph once the same batch geometry has run eagerly (the first run of a geometry builds the cuDNN graph)."""

from __future__ import annotations

import contextlib
import functools
import math
from collections import OrderedDict
from typing import Optional

import torch

from ...batch_invariant.support import compute_capability, unsupported
from . import engine, neutral

CLASS = "attention.cudnn"
ARCHS = ((9, 0), (10, 0), (10, 3), (10, 7), (12, 0), (12, 1))
# cuDNN-FE's batch-invariant row per architecture that needs a recent cuDNN-FE (SM90's ships in every supported one)
_BI_ROWS = {
    (10, 0): "sdpa_fwd_sm100_bi",
    (10, 3): "sdpa_fwd_sm100_bi",
    (10, 7): "sdpa_fwd_sm107_bi",
    (12, 0): "sdpa_fwd_sm120_bi",
    (12, 1): "sdpa_fwd_sm120_bi",
}
# every row's capabilities, for the feature probes; SM90's is not an availability gate
_ROW_NAMES = {(9, 0): "sdpa_fwd_sm90_bi", **_BI_ROWS}
_SM100_SM103 = ((10, 0), (10, 3))
# key_mask and D256; each also gated by its row's probe (an older cuDNN-FE's SM107 row lacks both)
_SM10X = _SM100_SM103 + ((10, 7),)
# low-bit KV caches, each format gated by its probe (SM90: cuDNN-FE #3355 / #3365 / #3366)
_LOW_BIT_ARCHS = ((9, 0),) + _SM10X
# rows serving fp16 / bf16 at D64 / D128 only
_HALF_ONLY_ARCHS = ((12, 0), (12, 1))
# the D256 batch-invariant rows; SM90's ships in every supported cuDNN-FE
_D256_ROWS = {
    (10, 0): "sdpa_fwd_sm100_bi_lookahead",
    (10, 3): "sdpa_fwd_sm100_bi_lookahead",
    (10, 7): "sdpa_fwd_sm107_bi_lookahead",
}
_ARCH_NAMES = "SM90, SM100, SM103, SM107, SM120 or SM121"
_LOG2E = 1.4426950408889634
# the class's head dims; per-architecture limits (e.g. D256 prefill on SM100) are the graph's to decline
_HEAD_DIMS = (64, 128, 256)
_PAD_DENSE_BATCH = True


def _f32(x: float) -> float:
    """The scale the kernel applies: FlashInfer's wrappers pass ``sm_scale`` as fp32."""
    return float(torch.tensor(float(x), dtype=torch.float32))


_GRAPHS_KEPT = 64


def _read_back(*xs):
    """Flat host int64 copies of the tensors (None stays None); the CUDA ones cross in one transfer."""
    flat = [None if x is None else x.reshape(-1) for x in xs]
    cuda = [i for i, x in enumerate(flat) if x is not None and x.is_cuda]
    if len(cuda) == 1:
        flat[cuda[0]] = flat[cuda[0]].cpu()
    elif cuda:
        both = torch.cat([flat[i] for i in cuda]).cpu()
        for i, part in zip(
            cuda, both.split([flat[i].numel() for i in cuda]), strict=True
        ):
            flat[i] = part
    return [None if x is None else x.to(torch.int64) for x in flat]


_DTYPES = (torch.float16, torch.bfloat16)
# low-bit KV caches: cuDNN's class widens the stored values exactly into its half KV ring
_FP8_KV = (torch.float8_e4m3fn, torch.float8_e5m2)
_NVFP4_KV = (torch.uint8,) + (
    (torch.float4_e2m1fn_x2,) if hasattr(torch, "float4_e2m1fn_x2") else ()
)
_FP8_HEAD_DIMS = (64, 128)
# the right bound of a masked plan's window band: past any KV position, so the band cuts only on the left; below 2^30, the
# band arithmetic's limit, and fixed, so one graph serves every plan
_MASKED_BAND_RIGHT = 1 << 29
# kv_fmt of a plan: "half" (the dtype of Q), "fp8", "nvfp4" or "th" (fp8 with per-(token, KV head) scales)
_SCALED_FMTS = ("nvfp4", "th")  # formats with kv_cache_sf tensors


def _cudnn():
    try:
        import cudnn  # noqa: PLC0415 -- optional dependency, imported on first use
    except Exception:  # noqa: BLE001 -- any import failure means the class is unavailable
        return None
    if not hasattr(getattr(cudnn, "numerical_note", None), "BATCH_INVARIANT"):
        return None
    return cudnn


def available(device: torch.device) -> bool:
    """Whether ``backend="auto"`` may route to this class on ``device``: cuDNN-FE with the note and its FROST runtime are
    installed and the architecture is one cuDNN's class serves."""
    cc = compute_capability(device)
    if _cudnn() is None or cc not in ARCHS:
        return False
    if cc in _BI_ROWS and _bi_capabilities(cc) is None:
        return False
    from ...cudnn.utils import cudnn_frontend_frost_runtime_available

    return cudnn_frontend_frost_runtime_available()


# graph signatures whose split launch cuDNN-FE refused below the declared batch (a plan that runs exactly its declared
# batch); they stage the padded batch instead
_SPLIT_REFUSED: set = set()


def _key_mask_words(custom_mask, packed, q_lens, kv_lens, Bc, Sq, Skv, dev):
    """cuDNN-FE's key_mask from FlashInfer's custom mask: int32 words (Bc, 1, Sq, W), W = ceil(Skv / 128) * 4; row (b, s)
    sees key k iff bit k % 32 of word k // 32 is set. ``custom_mask`` is the flat concatenation of each request's
    (q_len, kv_len) mask (any nonzero entry is visible), ``packed`` its ``segment_packbits(..., bitorder="little")`` form
    (each request's bits padded to whole bytes). Padded requests, rows past q_len and keys past kv_len stay zero."""
    W = -(-Skv // 128) * 4
    B = q_lens.numel()
    words = torch.zeros(Bc * Sq, W, dtype=torch.int32, device=dev)
    bits_per_req = q_lens * kv_lens
    if packed is not None:
        base = (
            torch.cumsum(
                torch.cat([bits_per_req.new_zeros(1), (bits_per_req + 7) // 8]), 0
            )[:-1]
            * 8
        )
        src = packed.view(torch.uint8).flatten()
    else:
        base = torch.cumsum(torch.cat([bits_per_req.new_zeros(1), bits_per_req]), 0)[
            :-1
        ]
        src = custom_mask.flatten()
    end = int(base[-1] + bits_per_req[-1]) if B else 0
    have = src.numel() * (8 if packed is not None else 1)
    if have < end:
        raise unsupported(
            CLASS,
            f"a custom mask of {have} bits for {end} (q_len x kv_len per request)",
            "the concatenated (q_len, kv_len) mask of every request",
        )
    if end == 0:
        return words.view(Bc, 1, Sq, W)
    # live rows only, in blocks that bound the (rows, W * 32) temporaries
    req = torch.repeat_interleave(torch.arange(B), q_lens)
    row = torch.arange(req.numel()) - (torch.cumsum(q_lens, 0) - q_lens)[req]
    dst = (req * Sq + row).to(dev, non_blocking=True)
    row_base = (base[req] + row * kv_lens[req]).to(dev, non_blocking=True)
    row_kv = kv_lens[req].to(dev, non_blocking=True)
    src = src.to(dev, non_blocking=True)
    src = src.to(torch.int64) if packed is not None else src.ne(0).to(torch.int64)
    last = max(src.numel() - 1, 0)
    k = torch.arange(W * 32, device=dev, dtype=torch.int64)
    shifts = torch.arange(32, device=dev, dtype=torch.int64)
    step = max(1, (1 << 22) // (W * 32))
    for i in range(0, req.numel(), step):
        visible = k[None, :] < row_kv[i : i + step, None]
        idx = torch.where(visible, row_base[i : i + step, None] + k[None, :], 0)
        if packed is not None:
            bit = (src[(idx >> 3).clamp(max=last)] >> (idx & 7)) & 1
        else:
            bit = src[idx.clamp(max=last)]
        bit = torch.where(visible, bit, 0)
        w = (bit.view(-1, W, 32) << shifts).sum(-1)
        words[dst[i : i + step]] = torch.where(w >= 2**31, w - 2**32, w).to(torch.int32)
    return words.view(Bc, 1, Sq, W)


@functools.lru_cache(maxsize=None)
def _bi_capabilities(cc=(10, 0)):
    """The ``Capabilities`` of cuDNN-FE's batch-invariant row on SM10x architecture ``cc``, or None. The probes below read
    features from it rather than from a version, so they hold whichever release first carries each one."""
    if _cudnn() is None or tuple(cc) not in _ROW_NAMES:
        return None
    try:
        from cudnn.sdpa.fwd.engines import ENGINE_SPECS  # noqa: PLC0415
    except Exception:  # noqa: BLE001 -- an FE without the module has no such row
        return None
    name = _ROW_NAMES[tuple(cc)]
    return next((e.capabilities for e in ENGINE_SPECS if e.name == name), None)


def sm100_fp8_kv(cc=(10, 0)) -> bool:
    """Whether the batch-invariant row of ``cc`` serves an fp8 KV cache with in-kernel per-tensor ``descale_k`` /
    ``descale_v`` (cuDNN-FE #3209 and #3251; SM90: #3355; SM107: #3336)."""
    caps = _bi_capabilities(tuple(cc))
    return bool(
        caps is not None
        and getattr(caps, "mixed_fp8_kv_d_shapes", None)
        and "tensor" in getattr(caps, "kv_descales", ())
    )


def sm100_fp8_kv_d256(cc=(10, 0)) -> bool:
    """Whether the batch-invariant class of ``cc`` serves an fp8 KV cache with per-tensor scales at head_dim 256 (its
    D256 lookahead row takes FP8 K / V: cuDNN-FE #3466; SM10x)."""
    if not sm100_fp8_kv(cc):
        return False
    caps = _d256_capabilities(cc)
    return caps is not None and (256, 256) in getattr(caps, "mixed_fp8_kv_d_shapes", ())


def _d256_capabilities(cc):
    name = _D256_ROWS.get(tuple(cc))
    if name is None:
        return None
    try:
        from cudnn.sdpa.fwd.engines import ENGINE_SPECS  # noqa: PLC0415
    except Exception:  # noqa: BLE001 -- an FE without the module has no such row
        return None
    return next((e.capabilities for e in ENGINE_SPECS if e.name == name), None)


def serves_d256(cc) -> bool:
    """Whether the installed cuDNN-FE's class on ``cc`` serves head_dim 256 (SM107: its D256 lookahead row)."""
    cc = tuple(cc)
    if cc in _HALF_ONLY_ARCHS:
        return False
    return (
        cc not in _D256_ROWS or cc in _SM100_SM103 or _d256_capabilities(cc) is not None
    )


def sm100_nvfp4_kv(cc=(10, 0)) -> bool:
    """Whether the batch-invariant row of ``cc`` serves an NVFP4 KV cache (cuDNN-FE #3251; SM90: #3366)."""
    caps = _bi_capabilities(tuple(cc))
    return bool(
        sm100_fp8_kv(cc)
        and caps is not None
        and getattr(caps, "nvfp4_kv_d_shapes", None)
    )


def sm100_token_head_kv(cc=(10, 0)) -> bool:
    """Whether the batch-invariant row of ``cc`` serves an fp8 KV cache with per-(token, KV head) scales (cuDNN-FE
    #3252; SM90: #3365)."""
    caps = _bi_capabilities(tuple(cc))
    return bool(sm100_fp8_kv(cc) and "token_head" in getattr(caps, "kv_descales", ()))


def sm100_ragged_token_head_kv(cc=(10, 0), head_dim=128) -> bool:
    """Whether the batch-invariant row of ``cc`` for ``head_dim`` serves per-(token, KV head) scales over ragged K / V,
    each scale tensor sharing its K / V tensor's ragged offsets (cuDNN-FE #3457 on SM100 / SM103; rows listing
    ``ragged_kv_descales``, SM90 included, after it; head_dim 256: the D256 row's own list, cuDNN-FE #4012)."""
    if not sm100_token_head_kv(cc):
        return False
    binder = getattr(getattr(_cudnn(), "_pybind_module", None), "_SdpaThdBinder", None)
    if not getattr(binder, "supports_ragged_kv_scale_th", False):
        return False
    if int(head_dim) == 256:
        caps = _d256_capabilities(tuple(cc))
        return "token_head" in getattr(caps, "ragged_kv_descales", ())
    caps = _bi_capabilities(tuple(cc))
    if hasattr(caps, "ragged_kv_descales"):
        return "token_head" in caps.ragged_kv_descales
    # A cuDNN-FE from before the capability: #3457 served SM100 / SM103 only.
    return tuple(cc) in _SM100_SM103


def sm100_ragged_nvfp4_kv(cc=(10, 0), head_dim=128) -> bool:
    """Whether the batch-invariant row of ``cc`` for ``head_dim`` serves an NVFP4 KV cache over ragged K / V, the block
    scales sharing their K / V tensor's ragged offsets (cuDNN-FE #4012: rows listing ``"block"`` in
    ``ragged_kv_descales`` with a native binder that binds it)."""
    if not sm100_nvfp4_kv(cc):
        return False
    binder = getattr(getattr(_cudnn(), "_pybind_module", None), "_SdpaThdBinder", None)
    if not getattr(binder, "supports_ragged_nvfp4_kv", False):
        return False
    caps = (
        _d256_capabilities(tuple(cc))
        if int(head_dim) == 256
        else _bi_capabilities(tuple(cc))
    )
    return "block" in getattr(caps, "ragged_kv_descales", ())


def sm100_key_mask(cc=(10, 0)) -> bool:
    """Whether the installed cuDNN-FE's batch-invariant row of ``cc`` takes the per-row ``key_mask`` input (cuDNN-FE
    #3212; SM100 / SM103, then SM107). A feature probe: an older cuDNN-FE accepts the ``key_mask`` keyword and ignores it, so no
    call-time error guards it."""
    caps = _bi_capabilities(tuple(cc))
    return bool(getattr(caps, "key_mask", False))


def sm100_key_mask_thd(cc=(10, 0), head_dim=128) -> bool:
    """Whether the installed cuDNN-FE's batch-invariant row of ``cc`` for ``head_dim`` takes ``key_mask`` over THD
    (ragged) queries, i.e. a custom mask over requests of different query lengths or over ragged K / V (cuDNN-FE #3413;
    at head_dim 256 the D256 lookahead row's own capability: SM100 / SM103, not SM107)."""
    if not sm100_key_mask(cc):
        return False
    binder = getattr(getattr(_cudnn(), "_pybind_module", None), "_SdpaThdBinder", None)
    caps = _bi_capabilities(tuple(cc))
    if int(head_dim) == 256:
        caps = _d256_capabilities(tuple(cc))
    return bool(
        getattr(binder, "supports_key_mask_thd", False)
        and getattr(caps, "key_mask_thd", False)
    )


def _low_bit_probe(fmt):
    """The probe of the installed row that serves low-bit KV format ``fmt``, and the cuDNN-FE PRs that added it."""
    return {
        "fp8": (sm100_fp8_kv, "#3209 and #3251"),
        "nvfp4": (sm100_nvfp4_kv, "#3251"),
        "th": (sm100_token_head_kv, "#3252"),
    }[fmt]


def fingerprint(
    head_dim: int,
    causal: Optional[bool] = None,
    custom_mask: bool = False,
    lse_base: Optional[str] = None,
    sinks: bool = False,
    kv_dtype=None,
    use_token_head_sf: bool = False,
    dtype=None,
    device=None,
    ragged: bool = False,
) -> str:
    """The receipt of cuDNN's class: ``attn-cudnn-<dtype>-d<D>[-kv-<fmt>][-nc | -mask][-sink][-lse-<base>]-sm<cc>-<digest>``. The digest covers
    the class, its numerical note and engine family, the architecture, the head dim, the dtype, the mask mode, the members
    and the cuDNN-FE version; the batch, the lengths, the page size, the KV layout and the plan cuDNN picks do not enter it
    (they do not change the bits). ``causal=None`` is the causal class. ``dtype``: the Q / K / V / O dtype (bf16 by
    default). ``kv_dtype``: a low-bit KV cache names its member (D64 / D128 on SM90 / SM10x, per-tensor fp8 also D256 on SM10x): fp8 (e4m3 / e5m2, ``-kv-e4m3``
    / ``-kv-e5m2``), or NVFP4 (``torch.uint8`` or ``"nvfp4"``, ``-kv-nvfp4``); ``use_token_head_sf=True`` with an fp8
    ``kv_dtype`` names the per-(token, KV head) scale member (``-kv-e4m3th`` / ``-kv-e5m2th``). Scale values and the V
    block-scale layout are inputs and do not enter it. ``device``: the device whose architecture is named (the current CUDA
    device by default)."""
    import hashlib

    from ...utils import canonicalize_torch_dtype

    cudnn = _cudnn()
    if cudnn is None:
        raise unsupported(
            CLASS,
            "a missing cuDNN-FE (or one without the BATCH_INVARIANT note)",
            "nvidia-cudnn-frontend >= 1.36",
        )
    dt = torch.bfloat16 if dtype is None else canonicalize_torch_dtype(dtype)
    if dt not in _DTYPES:
        raise unsupported(CLASS, f"dtype {dt}", "fp16 or bf16")
    kv_dt = dt
    if isinstance(kv_dtype, str) and kv_dtype in ("e4m3th", "e5m2th"):
        kv_dtype, use_token_head_sf = kv_dtype[:4], True
    if kv_dtype is not None:
        kv_dt = {
            "e4m3": torch.float8_e4m3fn,
            "e5m2": torch.float8_e5m2,
            "nvfp4": torch.uint8,
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
        }.get(kv_dtype) or canonicalize_torch_dtype(kv_dtype)
    if kv_dt != dt and kv_dt not in _FP8_KV + _NVFP4_KV:
        raise unsupported(
            CLASS,
            f"kv_dtype {kv_dtype} with dtype {dt}",
            "K / V of the fp16 or bf16 dtype of Q and O, or an fp8 (e4m3 / e5m2) or NVFP4 KV cache",
        )
    if use_token_head_sf and kv_dt not in _FP8_KV:
        raise unsupported(
            CLASS,
            f"use_token_head_sf with kv_dtype {kv_dt}",
            "per-(token, KV head) scales over an fp8 (e4m3 / e5m2) KV cache",
        )
    if lse_base not in (None, "log2", "ln"):
        raise ValueError(f"lse_base {lse_base!r}: 'log2' or 'ln'")
    D = int(head_dim)
    if D not in _HEAD_DIMS:
        raise unsupported(CLASS, f"head_dim {D}", "head dims 64, 128 or 256")
    if device is None:
        if not torch.cuda.is_available():
            raise unsupported(
                CLASS, "no CUDA device to name the architecture of", "a CUDA device"
            )
        device = torch.device("cuda", torch.cuda.current_device())
    major, minor = compute_capability(torch.device(device))
    if (major, minor) not in ARCHS:
        raise unsupported(CLASS, f"compute capability {major}.{minor}", _ARCH_NAMES)
    if D not in (64, 128) and not serves_d256((major, minor)):
        raise unsupported(
            CLASS,
            f"head_dim {D} on SM{major}{minor}",
            f"head dims 64 or 128 on SM{major}{minor}",
        )
    if (
        custom_mask
        and D == 256
        and ragged
        and not sm100_key_mask_thd((major, minor), D)
    ):
        raise unsupported(
            CLASS,
            "a custom mask at head_dim 256 on the ragged wrapper",
            "head_dim 256 masks on the paged prefill wrapper",
        )
    if custom_mask and ((major, minor) not in _SM10X or kv_dt != dt):
        raise unsupported(
            CLASS,
            f"a custom mask on SM{major}{minor} with kv_dtype {kv_dt}",
            "a custom mask (cuDNN-FE's key_mask) on SM10x over an fp16 / bf16 KV cache",
        )
    per_tensor_fp8 = (
        kv_dt in (torch.float8_e4m3fn, torch.float8_e5m2) and not use_token_head_sf
    )
    if kv_dt != dt and (
        (
            D not in _FP8_HEAD_DIMS
            and not (D == 256 and per_tensor_fp8 and sm100_fp8_kv_d256((major, minor)))
        )
        or (major, minor) not in _LOW_BIT_ARCHS
    ):
        raise unsupported(
            CLASS,
            f"a low-bit KV cache at head_dim {D} on SM{major}{minor}",
            "a low-bit KV cache at head dims 64 or 128 on SM90 / SM10x (per-tensor fp8 also 256 on SM10x)",
        )
    if (
        kv_dt != dt
    ):  # the receipt names only a member plan() serves with the installed cuDNN-FE
        fmt = "nvfp4" if kv_dt in _NVFP4_KV else "th" if use_token_head_sf else "fp8"
        probe, pr = _low_bit_probe(fmt)
        if not probe((major, minor)):
            raise unsupported(
                CLASS,
                f"a {fmt} KV cache on SM{major}{minor} with cuDNN-FE {getattr(_cudnn(), '__version__', 'unknown')}",
                f"nvidia-cudnn-frontend whose batch-invariant SDPA serves it (cuDNN-FE {pr})",
            )
    name = "bf16" if dt == torch.bfloat16 else "fp16"
    kv_tag = {
        torch.float8_e4m3fn: "-kv-e4m3",
        torch.float8_e5m2: "-kv-e5m2",
        **dict.fromkeys(_NVFP4_KV, "-kv-nvfp4"),
    }.get(kv_dt, "")
    tag = (
        f"d{D}"
        + kv_tag
        + ("th" if use_token_head_sf else "")
        + ("-mask" if custom_mask else "" if causal is None or causal else "-nc")
        + ("-sink" if sinks else "")
    )
    tag += f"-lse-{lse_base}" if lse_base else ""
    arch = f"sm{major}{minor}"
    ident = "|".join(
        (
            CLASS,
            "BATCH_INVARIANT",
            "sdpa_fwd_*_bi",
            arch,
            name,
            tag,
            f"cudnn-frontend {cudnn.__version__}",
        )
    )
    return (
        f"attn-cudnn-{name}-{tag}-{arch}-"
        + hashlib.sha256(ident.encode()).hexdigest()[:16]
    )


def _class_reasons(message: str) -> str:
    """The class's own engines' reasons from cuDNN's decline message (it lists every engine)."""
    reasons = []
    for part in message.split("; "):
        at = part.find("sdpa_fwd_")
        if at >= 0 and "_bi" in part[at:].split(":")[0]:
            reasons.append(part[at:].rstrip(")"))
    return "; ".join(reasons) or message


def _pow2(n: int) -> int:
    return 1 << max(int(n) - 1, 0).bit_length()


class CudnnBatchInvariantAttention:
    """One instance per wrapper, with the interface of :class:`BatchInvariantAttention` that the wrappers call."""

    CLASS = CLASS
    graph = False
    _planned = None

    def __init__(
        self,
        float_workspace_buffer,
        kv_layout,
        kind,
        backend,
        jit_args,
        use_cuda_graph=False,
    ):
        if kind not in ("decode", "prefill", "ragged"):
            raise unsupported(
                CLASS,
                f"the {kind} wrapper",
                "the paged decode, paged prefill and ragged prefill wrappers",
            )
        if use_cuda_graph and kind == "ragged":
            raise unsupported(
                CLASS,
                "use_cuda_graph=True with batch_invariant=True on the ragged prefill wrapper",
                "the paged decode and prefill wrappers take use_cuda_graph=True",
            )
        if jit_args is not None:
            raise unsupported(CLASS, "jit_args", "no JIT customisation")
        if kv_layout not in ("NHD", "HND"):
            raise unsupported(CLASS, f"kv_layout {kv_layout!r}", '"NHD" or "HND"')
        self.device = float_workspace_buffer.device
        if self.device.type != "cuda":
            raise unsupported(
                CLASS, f"a workspace on {self.device}", "a CUDA device workspace"
            )
        if _cudnn() is None:
            raise unsupported(
                CLASS,
                "a missing cuDNN-FE (or one without the BATCH_INVARIANT note)",
                "nvidia-cudnn-frontend >= 1.36",
            )
        cc = compute_capability(self.device)
        if cc not in ARCHS:
            raise unsupported(
                CLASS,
                f"compute capability {cc[0]}.{cc[1]}",
                _ARCH_NAMES,
            )
        if cc in _BI_ROWS and _bi_capabilities(cc) is None:
            raise unsupported(
                CLASS,
                f"SM{cc[0]}{cc[1]} with cuDNN-FE {getattr(_cudnn(), '__version__', 'unknown')}",
                "nvidia-cudnn-frontend whose batch-invariant SDPA serves this architecture (SM107: cuDNN-FE #3030; SM120 / SM121: #3337)",
            )
        self.cc = cc
        self.kind = kind
        self.kv_layout = kv_layout
        self.workspace = float_workspace_buffer
        self._own_ws: Optional[torch.Tensor] = None
        self._graphs: "OrderedDict[tuple, tuple]" = OrderedDict()
        self._staging: dict = {}
        self._total_q = 0
        self._planned = None
        # use_cuda_graph=True: the capacities of the caller's buffers, then (first plan) the fixed geometry and the device
        # tables every later plan rewrites in place, so a captured run() follows the plan made before each replay
        self.graph = bool(use_cuda_graph)
        self._caps: Optional[dict] = None
        self._fixed: Optional[dict] = None

    # ------------------------------------------------------------------ the wrappers' bookkeeping calls
    def reset_workspace(self, float_workspace_buffer: torch.Tensor) -> None:
        if float_workspace_buffer.device != self.device:
            raise unsupported(
                CLASS,
                f"a float workspace buffer on {float_workspace_buffer.device}",
                f"the wrapper's device {self.device}",
            )
        if self.graph and self._fixed is not None:
            raise unsupported(
                CLASS,
                "a new float workspace buffer after the first plan() of a use_cuda_graph=True wrapper",
                "the workspace of the capture (the captured launch keeps its address)",
            )
        self.workspace = float_workspace_buffer

    def bind_graph_buffers(
        self,
        paged_kv_indptr_buffer: torch.Tensor,
        paged_kv_indices_buffer: torch.Tensor,
        paged_kv_last_page_len_buffer: torch.Tensor,
        qo_indptr_buffer: Optional[torch.Tensor] = None,
        max_total_num_rows: Optional[int] = None,
        custom_mask_buffer: Optional[torch.Tensor] = None,
        mask_indptr_buffer: Optional[torch.Tensor] = None,
    ) -> None:
        """``use_cuda_graph=True``: the wrapper's buffers fix the request slots and the page capacity (the width of the
        page table the captured launch reads). The captured launch reads the delegate's own tables, which every
        ``plan()`` rewrites in place; the caller's buffers are not read."""
        assert self.graph
        # a wrapper built with custom_mask_buf plans with a mask every time; the delegate keeps its own key_mask words
        self._graph_masked = custom_mask_buffer is not None
        self._caps = {
            "slots": int(paged_kv_indptr_buffer.numel()) - 1,
            "pages": int(paged_kv_indices_buffer.numel()),
            "rows": None if max_total_num_rows is None else int(max_total_num_rows),
        }

    def refuse(self, **args) -> None:
        from .wrappers import BatchInvariantAttention

        for name, value in args.items():
            if value is None or (isinstance(value, (int, bool)) and not value):
                continue
            raise unsupported(
                CLASS,
                name if isinstance(value, torch.Tensor) else f"{name}={value}",
                BatchInvariantAttention._PLAN_ARGS_OUTSIDE_THE_CLASS.get(
                    name, "the class's own inputs"
                ),
            )

    def check_dtype_args(self, **dtypes) -> None:
        for name, value in dtypes.items():
            self._dtype(value, name)

    def workspace_bytes(
        self,
        qo_indptr,
        kv_indptr,
        kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        window_left=-1,
        q_len_per_req=1,
        *,
        causal=True,
        masked=False,
        packed=False,
        kv_data_type=None,
    ) -> int:
        """Refuses what ``plan()`` refuses. cuDNN sizes its workspace per graph at the first ``run()``; a smaller float
        workspace is supplemented internally, so the size is 0. A low-bit cache is sized with a bf16 query (the call names
        no query dtype)."""
        kv_dt = (
            None if kv_data_type is None else self._dtype(kv_data_type, "kv_data_type")
        )
        self.plan(
            qo_indptr=qo_indptr,
            kv_indptr=kv_indptr,
            kv_indices=None,
            kv_last_page_len=kv_last_page_len,
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            head_dim_qk=head_dim,
            head_dim_vo=None,
            page_size=page_size,
            causal=causal,
            window_left=window_left,
            logits_soft_cap=None,
            pos_encoding_mode=None,
            q_data_type=None if kv_dt in _FP8_KV + _NVFP4_KV else kv_dt,
            kv_data_type=kv_dt,
            o_data_type=None,
            sm_scale=None,
            q_len_per_req=q_len_per_req,
            custom_mask=True if masked else None,
            sizing=True,
        )
        return 0

    @staticmethod
    def _dtype(x, name: str) -> torch.dtype:
        from ...utils import canonicalize_torch_dtype

        try:
            return torch.bfloat16 if x is None else canonicalize_torch_dtype(x)
        except (AttributeError, TypeError, ValueError):
            raise unsupported(CLASS, f"{name} {x!r}", "a torch dtype") from None

    # ------------------------------------------------------------------ plan
    def _check_low_bit(self, kv_fmt, D, masked, v_sf_swizzled, page_size) -> None:
        """Plan-time declines of a low-bit KV cache: SM90 / SM10x at D64 / D128 (per-tensor fp8 also D256 on SM10x), a cuDNN-FE whose batch-invariant row
        carries the format, no custom mask, and paged K / V for the formats with scale tensors."""
        name = {
            "fp8": "an fp8 KV cache",
            "nvfp4": "an NVFP4 KV cache",
            "th": "an fp8 KV cache with per-(token, KV head) scales",
        }[kv_fmt]
        if self.cc not in _LOW_BIT_ARCHS:
            raise unsupported(
                CLASS,
                f"{name} on this architecture",
                "SM90 / SM100 / SM103 / SM107",
            )
        if D not in _FP8_HEAD_DIMS and not (
            D == 256 and kv_fmt == "fp8" and sm100_fp8_kv_d256(self.cc)
        ):
            raise unsupported(
                CLASS,
                f"head_dim {D} with {name}",
                "head dims 64 or 128 (per-tensor fp8 also 256 on SM10x)",
            )
        if self.cc == (9, 0) and self.kind != "ragged" and int(page_size) < 8:
            raise unsupported(
                CLASS,
                f"{name} at page_size {page_size} on SM90",
                "pages of at least 8 tokens (SM90 widens whole TMA boxes per page)",
            )
        probe, pr = _low_bit_probe(kv_fmt)
        if not probe(self.cc):
            raise unsupported(
                CLASS,
                f"{name} with cuDNN-FE {getattr(_cudnn(), '__version__', 'unknown')}",
                f"nvidia-cudnn-frontend whose batch-invariant SDPA serves it (cuDNN-FE {pr})",
            )
        if masked:
            raise unsupported(
                CLASS,
                f"a custom mask over {name}",
                "a custom mask over an fp16 / bf16 KV cache (cuDNN-FE's key_mask)",
            )
        ragged_probe = {
            "th": sm100_ragged_token_head_kv,
            "nvfp4": sm100_ragged_nvfp4_kv,
        }.get(kv_fmt)
        if (
            ragged_probe is not None
            and self.kind == "ragged"
            and not ragged_probe(self.cc, D)
        ):
            raise unsupported(
                CLASS,
                f"{name} on the ragged wrapper with cuDNN-FE {getattr(_cudnn(), '__version__', 'unknown')}",
                "the paged wrappers, or nvidia-cudnn-frontend whose row serves it over ragged K / V (per-(token, KV head) "
                "scales: cuDNN-FE #3457; NVFP4: #4012)",
            )
        if v_sf_swizzled and kv_fmt != "nvfp4":
            raise unsupported(
                CLASS,
                f"v_sf_swizzled=True with {name}",
                "the V block-scale layout of an NVFP4 cache",
            )
        if v_sf_swizzled and int(page_size) % 4:
            raise unsupported(
                CLASS,
                f"v_sf_swizzled=True with page_size {page_size}",
                "a page size that is a multiple of 4 (the swizzle permutes groups of 4 tokens)",
            )

    def plan(
        self,
        *,
        qo_indptr,
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim_qk,
        head_dim_vo,
        page_size,
        causal,
        window_left,
        logits_soft_cap,
        pos_encoding_mode,
        q_data_type,
        kv_data_type,
        o_data_type,
        sm_scale,
        q_len_per_req=1,
        custom_mask=None,
        packed_custom_mask=None,
        use_fp16_qk_reduction=False,
        fixed_split_size=None,
        disable_split_kv=False,
        use_token_head_sf=False,
        rope_scale=None,
        rope_theta=None,
        seq_lens=None,
        seq_lens_q=None,
        block_tables=None,
        v_sf_swizzled=False,
        keep_format=False,
        has_sinks=None,
        sizing=False,
        kv_indptr_host=None,
        fast=False,
        **_ignored,
    ) -> None:
        """``sizing``: validate the batch as ``plan()`` would, without page indices, and keep the current plan.
        ``keep_format``: the fast replan's, which keeps ``use_token_head_sf`` / ``v_sf_swizzled`` of the last plan."""
        if keep_format and self._planned is not None:
            use_token_head_sf = self._planned["kv_fmt"] == "th"
            v_sf_swizzled = self._planned["v_sf_swizzled"]
        D = int(head_dim_qk)
        if head_dim_vo is not None and int(head_dim_vo) != D:
            raise unsupported(
                CLASS,
                f"head_dim_vo {head_dim_vo} with head_dim_qk {D}",
                "equal query and value head dims",
            )
        if D not in _HEAD_DIMS:
            raise unsupported(CLASS, f"head_dim {D}", "head dims 64, 128 or 256")
        if D == 256 and not serves_d256(self.cc):
            sm = f"SM{self.cc[0]}{self.cc[1]}"
            raise unsupported(
                CLASS, f"head_dim 256 on {sm}", f"head dims 64 or 128 on {sm}"
            )
        Hq, Hkv = int(num_qo_heads), int(num_kv_heads)
        if Hkv <= 0 or Hq <= 0 or Hq % Hkv:
            raise unsupported(
                CLASS,
                f"{Hq} query heads over {Hkv} KV heads",
                "num_qo_heads a positive multiple of num_kv_heads",
            )
        dt = self._dtype(q_data_type, "q_data_type")
        kv_dt = (
            dt if kv_data_type is None else self._dtype(kv_data_type, "kv_data_type")
        )
        for name, x in (("kv_data_type", kv_dt), ("o_data_type", o_data_type)):
            if x is None or (name == "kv_data_type" and x in _FP8_KV + _NVFP4_KV):
                continue
            if self._dtype(x, name) != dt:
                raise unsupported(
                    CLASS,
                    f"{name} {self._dtype(x, name)} with q_data_type {dt}",
                    "fp16 or bf16 Q and O of one dtype, over a KV cache of that dtype, fp8 (e4m3 / e5m2) or NVFP4 (uint8)",
                )
        if dt not in _DTYPES:
            raise unsupported(
                CLASS,
                f"q_data_type {dt}",
                "fp16 or bf16 queries (an fp8 query is not in the class)",
            )
        if use_token_head_sf and kv_dt not in _FP8_KV:
            raise unsupported(
                CLASS,
                f"use_token_head_sf with kv_data_type {kv_dt}",
                "per-(token, KV head) scales over an fp8 (e4m3 / e5m2) KV cache",
            )
        kv_fmt = (
            "half"
            if kv_dt == dt
            else "nvfp4"
            if kv_dt in _NVFP4_KV
            else "th"
            if use_token_head_sf
            else "fp8"
        )
        masked = custom_mask is not None or packed_custom_mask is not None
        if kv_fmt != "half":
            self._check_low_bit(kv_fmt, D, masked, bool(v_sf_swizzled), page_size)
        elif v_sf_swizzled:
            raise unsupported(
                CLASS,
                "v_sf_swizzled=True without an NVFP4 KV cache",
                "the V block-scale layout of an NVFP4 cache (kv_data_type uint8)",
            )
        if kv_fmt in _SCALED_FMTS and self.kind == "ragged" and self.kv_layout == "HND":
            raise unsupported(
                CLASS,
                'a KV cache with scale tensors on the ragged wrapper with kv_layout "HND"',
                'token-major ragged K / V ("NHD") for NVFP4 and per-(token, KV head) scales',
            )
        if masked and self.cc not in _SM10X:
            raise unsupported(
                CLASS,
                "a custom mask on this architecture",
                "SM100 / SM103 / SM107 (cuDNN-FE's key_mask)",
            )
        if masked and not sm100_key_mask(self.cc):
            raise unsupported(
                CLASS,
                f"a custom mask with cuDNN-FE {getattr(_cudnn(), '__version__', 'unknown')}",
                "nvidia-cudnn-frontend with the batch-invariant key_mask (cuDNN-FE #3212)",
            )
        if (
            masked
            and D == 256
            and self.kind == "ragged"
            and not sm100_key_mask_thd(self.cc, D)
        ):
            raise unsupported(
                CLASS,
                f"a custom mask at head_dim 256 on the ragged wrapper with cuDNN-FE {getattr(_cudnn(), '__version__', 'unknown')}",
                "head_dim 256 masks on the paged prefill wrapper, or on SM100 / SM103 nvidia-cudnn-frontend whose D256 row takes key_mask over THD queries",
            )
        if (
            self.graph
            and not sizing
            and masked != getattr(self, "_graph_masked", False)
        ):
            raise unsupported(
                CLASS,
                "a plan "
                + ("with" if masked else "without")
                + " a custom mask on a use_cuda_graph=True wrapper built "
                + ("without" if masked else "with")
                + " custom_mask_buf",
                "a mask in every plan of a wrapper built with custom_mask_buf, and in none otherwise",
            )
        if logits_soft_cap is not None and logits_soft_cap > 0:
            raise unsupported(
                CLASS, f"logits_soft_cap {logits_soft_cap}", "no logits soft cap"
            )
        if (
            pos_encoding_mode not in ("NONE", 0, None)
            or rope_scale is not None
            or rope_theta is not None
        ):
            raise unsupported(
                CLASS,
                f"pos_encoding_mode {pos_encoding_mode!r}",
                'pos_encoding_mode "NONE" (apply RoPE beforehand)',
            )
        if use_fp16_qk_reduction:
            raise unsupported(
                CLASS,
                "use_fp16_qk_reduction",
                "the fp32 score accumulation of the class",
            )
        neutral.check_split_request(CLASS, fixed_split_size, disable_split_kv)
        window_left = -1 if window_left is None else int(window_left)
        if window_left < -1:
            raise unsupported(
                CLASS,
                f"window_left {window_left}",
                "window_left >= 0, or -1 for no window",
            )
        if causal is None:  # fast_decode_plan keeps the mode of the wrapper's last plan
            causal = True if self._planned is None else self._planned["causal"]
        # a custom mask replaces the causal mask: it names every visible key, prefix included
        causal = bool(causal) and not masked
        if not causal and not masked and window_left >= 0:
            raise unsupported(
                CLASS,
                f"window_left {window_left} with causal=False",
                "the whole key range under the non-causal class",
            )
        scale = 1.0 / math.sqrt(D) if sm_scale is None else float(sm_scale)
        if not (_f32(scale) > 0 and math.isfinite(_f32(_f32(scale) * _LOG2E))):
            raise unsupported(
                CLASS, f"sm_scale {sm_scale}", "a positive finite sm_scale"
            )

        # host metadata only, before anything is planned or written: one-dimensional page-table metadata (a host
        # kv_indptr_host override too, of kv_indptr's length) and non-negative KV offsets
        for name, t in (
            ("qo_indptr", qo_indptr),
            ("kv_indptr", kv_indptr),
            ("kv_indptr_host", kv_indptr_host),
            ("kv_indices", kv_indices),
            ("kv_last_page_len", kv_last_page_len),
        ):
            if isinstance(t, torch.Tensor) and t.dim() != 1:
                raise unsupported(
                    CLASS,
                    f"{name} of shape {tuple(t.shape)}",
                    "one-dimensional page-table metadata",
                )
        if kv_indptr_host is not None and kv_indptr_host.numel() != kv_indptr.numel():
            raise unsupported(
                CLASS,
                f"kv_indptr_host of {kv_indptr_host.numel()} entries with a kv_indptr of {kv_indptr.numel()}",
                "a host copy of kv_indptr",
            )
        kv_host = (kv_indptr_host if kv_indptr_host is not None else kv_indptr).to(
            "cpu", torch.int64
        )
        if kv_host.numel() and int(kv_host.min()) < 0:
            raise unsupported(
                CLASS,
                f"a negative kv_indptr entry ({int(kv_host.min())})",
                "non-negative KV offsets",
            )
        B = kv_host.numel() - 1
        max_page = -1
        if self.kind == "decode":
            if q_len_per_req < 1:
                raise unsupported(
                    CLASS,
                    f"q_len_per_req {q_len_per_req}",
                    "at least one query token per request",
                )
            qo_host = torch.arange(B + 1, dtype=torch.int64) * int(q_len_per_req)
        else:
            if qo_indptr is None:
                raise unsupported(
                    CLASS, "a plan without qo_indptr", "the packed query offsets"
                )
            qo_host = qo_indptr.to("cpu").to(torch.int64)
        if qo_host.numel() != B + 1 or (
            B >= 0 and qo_host.numel() and int(qo_host[0]) != 0
        ):
            raise unsupported(
                CLASS,
                f"qo_indptr of {qo_host.numel()} entries over {B} KV requests",
                "one KV range per request, rows from 0",
            )
        spans = kv_host[1:] - kv_host[:-1]
        q_lens = qo_host[1:] - qo_host[:-1]
        if bool((q_lens < 0).any()) or bool((spans < 0).any()):
            raise unsupported(
                CLASS, "a decreasing qo_indptr / kv_indptr", "non-decreasing offsets"
            )
        page = 1
        if self.kind == "ragged":
            if block_tables is not None:
                raise unsupported(
                    CLASS, "block_tables on the ragged wrapper", "kv_indptr"
                )
            kv_lens = spans.clone()
        else:
            if (kv_indices is None and not sizing) or kv_last_page_len is None:
                raise unsupported(
                    CLASS,
                    "a paged plan without kv_indices / kv_last_page_len",
                    "the paged KV CSR triple",
                )
            if not sizing and (
                int(kv_host[0]) < 0 or kv_indices.numel() < int(kv_host[-1])
            ):  # host metadata only: every plan, trusted or not
                raise unsupported(
                    CLASS,
                    f"kv_indptr up to {int(kv_host[-1])} over {kv_indices.numel()} page indices",
                    "kv_indptr within kv_indices",
                )
            page = int(page_size)
            # every device scalar the plan checks crosses in one readback
            mismatches = lo_hi = None
            if (
                block_tables is not None and not sizing
            ):  # serving engines restate the CSR triple; accepted when it agrees
                neutral.check_block_table_shape(CLASS, block_tables, spans)
                mismatches = torch.as_tensor(
                    neutral.block_table_mismatches(
                        block_tables, kv_indices, kv_host, spans
                    )
                ).reshape(1)
            if fast and page == 1 and kv_last_page_len.device.type != "cpu":
                # a fast replan reads nothing back from the device: with one-key pages a request's key count is its page
                # count (as FlashInfer's class counts it); last-page lengths given on the host are read below
                last = torch.ones(B, dtype=torch.int64)
            else:
                last = kv_last_page_len
            # a captured wrapper's later plans trust the page ids (prefill, and the fast decode replan); a full decode
            # replan reads them back, since a replay reads them without a run() in between
            if (
                not sizing
                and int(kv_host[-1])
                and not (
                    self.graph
                    and self._fixed is not None
                    and (keep_format or self.kind != "decode")
                )
            ):
                lo_hi = torch.stack(torch.aminmax(kv_indices[: int(kv_host[-1])]))
            mismatches, last, lo_hi = _read_back(mismatches, last, lo_hi)
            if mismatches is not None and int(mismatches[0]):
                raise neutral.block_table_mismatch_error(CLASS, int(mismatches[0]))
            if last.numel() != B or bool(((last < 0) | (last > page)).any()):
                raise unsupported(
                    CLASS,
                    "kv_last_page_len outside 0..page_size or of the wrong length",
                    "one last-page length per request",
                )
            kv_lens = torch.where(spans > 0, (spans - 1) * page + last, 0)
            if lo_hi is not None:
                if int(lo_hi[0]) < 0:
                    raise unsupported(
                        CLASS,
                        "a negative page index in kv_indices",
                        "page indices >= 0",
                    )
                max_page = int(lo_hi[1])
        null = (kv_lens == 0) & (q_lens > 0)
        if self.kind != "decode":
            if causal and bool((q_lens > kv_lens).any()):
                i = int(torch.nonzero(q_lens > kv_lens)[0])
                raise unsupported(
                    CLASS,
                    f"request {i} with {int(q_lens[i])} query tokens over {int(kv_lens[i])} keys",
                    "kv_len >= q_len per request (the causal class)",
                )
            if bool(null.any()):
                raise unsupported(
                    CLASS,
                    f"request {int(torch.nonzero(null)[0])} with query tokens over no key",
                    "a key per request with query tokens",
                )
        elif causal and bool(((q_lens > kv_lens) & ~null).any()):
            raise unsupported(
                CLASS,
                "a decode request with fewer keys than query tokens",
                "kv_len >= q_len_per_req",
            )
        if seq_lens is not None:
            neutral.check_lengths(
                CLASS,
                "seq_lens",
                seq_lens,
                kv_lens.tolist(),
                "the page table" if self.kind != "ragged" else "kv_indptr",
            )
        if seq_lens_q is not None:
            neutral.check_lengths(
                CLASS, "seq_lens_q", seq_lens_q, q_lens.tolist(), "qo_indptr"
            )
        if sizing:
            return

        if self.graph:
            self._plan_graph(
                dict(
                    dt=dt,
                    kv_dt=kv_dt,
                    kv_fmt=kv_fmt,
                    v_sf_swizzled=bool(v_sf_swizzled),
                    D=D,
                    Hq=Hq,
                    Hkv=Hkv,
                    page=page,
                    causal=causal,
                    window=window_left,
                    scale=scale,
                    has_sinks=has_sinks,
                    masked=masked,
                ),
                B,
                q_lens,
                kv_lens,
                kv_host,
                qo_host,
                null,
                kv_indices,
                max_page,
                (custom_mask, packed_custom_mask) if masked else None,
            )
            return
        # Capacities are powers of two so that a serving loop reuses a handful of cuDNN graphs; padded slots have no rows.
        # The class's bits do not depend on them.
        dev = self.device
        run_q = torch.where(null, 0, q_lens)
        # Equal query lengths (decode, multi-token decode, uniform prefill) run dense-Q: the class's KV-split placements
        # serve dense queries, and every layout of the class stores the same bits.
        dense = B > 0 and int(q_lens.min()) == int(q_lens.max()) > 0
        if masked and not dense and not sm100_key_mask_thd(self.cc, D):
            raise unsupported(
                CLASS,
                f"a custom mask over requests of different query lengths at head_dim {D} with cuDNN-FE {getattr(_cudnn(), '__version__', 'unknown')}",
                "a custom mask over requests of one query length, or nvidia-cudnn-frontend with key_mask over THD queries at this head dim (cuDNN-FE #3413; head_dim 256: SM100 / SM103) (or flashinfer.batch_invariant.set_attention_class('flashinfer') for FlashInfer's class)",
            )
        if self.kind == "ragged":  # Q and K / V must be all dense or all ragged
            dense = (
                dense
                and int(kv_host[0]) == 0
                and int(kv_lens.min()) == int(kv_lens.max())
            )
        if dense:
            # decode: the batch is padded to a power of two (slots without rows, keys or pages; run() stages q / out through
            # padded buffers) so that a serving loop reuses one cuDNN graph per bucket instead of building one per batch size
            Bc = _pow2(B) if self.kind == "decode" and _PAD_DENSE_BATCH else B
            Sq = int(q_lens[0])
        else:
            Bc, Sq = _pow2(max(B, 1)), _pow2(max(int(q_lens.max()) if B else 1, 1))
        # with cuDNN-FE binding a smaller batch, one graph serves a decode bucket (its full batch too) with no staging;
        # the SM90 and SM12x members keep a fixed graph geometry and decline shape overrides
        override = (
            dense
            and self.kind == "decode"
            and _PAD_DENSE_BATCH
            and compute_capability(self.device)[0] == 10
            and kv_fmt
            not in _SCALED_FMTS  # cuDNN-FE binds scale tensors at the declared geometry only
        )
        seq_q = torch.zeros(Bc, dtype=torch.int32)
        seq_kv = torch.zeros(Bc, dtype=torch.int32)
        seq_q[:B], seq_kv[:B] = run_q.to(torch.int32), kv_lens.to(torch.int32)
        q_off = torch.full((Bc + 1,), int(qo_host[-1]), dtype=torch.int64)
        q_off[: B + 1] = qo_host
        meta = {
            "seq_q": seq_q.view(-1, 1, 1, 1),
            "seq_kv": seq_kv.view(-1, 1, 1, 1),
            "q_off": q_off.view(-1, 1, 1, 1),
        }
        if self.kind == "ragged":
            kv_off = torch.full((Bc + 1,), int(kv_host[-1]), dtype=torch.int64)
            kv_off[: B + 1] = kv_host
            meta["kv_off"] = kv_off.view(-1, 1, 1, 1)
            Skv = (
                int(kv_lens[0])
                if dense
                else _pow2(max(int(kv_lens.max()) if B else 1, 1))
            )
            table = None
        else:
            Pmax = _pow2(max(int(spans.max()) if B else 1, 1))
            Skv = Pmax * page
            # table[i, j] = kv_indices[kv_indptr[i] + j] for the request's pages; past a request's pages the entry is a
            # neighbouring page id, never read (seq_kv bounds the keys). One gather from the device's kv_indices.
            j = torch.arange(Pmax, dtype=torch.int64)
            src = (kv_host[:-1, None] + j[None, :]).clamp_(
                max=max(int(kv_host[-1]) - 1, 0)
            )
            table = (src, Bc, Pmax)
        on_dev = {k: v.to(dev, non_blocking=True) for k, v in meta.items()}
        if table is not None:
            src, Bc_, Pmax = table
            t = torch.zeros(Bc_, Pmax, dtype=torch.int32, device=dev)
            if (
                B and int(kv_host[-1]) > 0
            ):  # an all-empty batch references no page: the table stays zero
                t[:B] = kv_indices[src.to(kv_indices.device, non_blocking=True)]
            on_dev["table"] = t.view(Bc_, 1, Pmax, 1)
        if masked:
            on_dev["key_mask"] = _key_mask_words(
                custom_mask, packed_custom_mask, q_lens, kv_lens, Bc, Sq, Skv, dev
            )
        null_rows = None
        if bool(null.any()):
            null_rows = torch.cat(
                [
                    torch.arange(int(qo_host[i]), int(qo_host[i + 1]))
                    for i in torch.nonzero(null).flatten().tolist()
                ]
            ).to(dev)
        self._planned = {
            "dt": dt,
            "kv_dt": kv_dt,
            "kv_fmt": kv_fmt,
            "v_sf_swizzled": bool(v_sf_swizzled),
            "D": D,
            "Hq": Hq,
            "Hkv": Hkv,
            "page": page,
            "causal": causal,
            "window": window_left,
            "scale": scale,
            "has_sinks": has_sinks,
            "Bc": Bc,
            "Sq": Sq,
            "dense": dense,
            "masked": masked,
            "override": override,
            "Skv": Skv,
            "dev": on_dev,
            "null_rows": null_rows,
            "total_q": int(qo_host[-1]),
            "max_page": max_page,
            "kv_total": int(kv_host[-1]),
            "graph": False,
        }
        self._total_q = int(qo_host[-1])

    def _plan_graph(
        self,
        fixed,
        B,
        q_lens,
        kv_lens,
        kv_host,
        qo_host,
        null,
        kv_indices,
        max_page,
        mask=None,
    ) -> None:
        """``plan()`` of a ``use_cuda_graph=True`` wrapper: the first plan fixes the geometry (decode: dense-Q over the
        batch and ``q_len_per_req``; prefill: THD over the slots and the row capacity; both: a page table as wide as the
        page-index buffer) and allocates the device tables; every plan rewrites them in place with stream-ordered
        copies, so a captured ``run()`` computes the batch of the last plan before the replay."""
        caps = self._caps
        if caps is None:
            raise unsupported(
                CLASS,
                "use_cuda_graph=True without the wrapper's page-table buffers",
                "the paged_kv_*_buffer tensors of the wrapper",
            )
        dev = self.device
        total = int(qo_host[-1])
        if caps["slots"] != B:
            raise unsupported(
                CLASS,
                f"a plan of {B} requests on a use_cuda_graph=True wrapper of {caps['slots']} slots",
                "the wrapper's fixed batch size",
            )
        if int(kv_host[-1]) > caps["pages"]:
            raise unsupported(
                CLASS,
                f"{int(kv_host[-1])} pages over a page-index buffer of {caps['pages']}",
                "the capacity of paged_kv_indices_buffer",
            )
        if self.kind == "decode" or mask is not None:
            # a masked prefill runs dense-Q (cuDNN-FE's key_mask): one query length per request, fixed at the first plan
            if B and int(q_lens.min()) != int(q_lens.max()):
                raise unsupported(
                    CLASS,
                    "a custom mask over requests of different query lengths on a use_cuda_graph=True wrapper",
                    "a custom mask over requests of one query length (the captured launch is dense-Q) (or flashinfer.batch_invariant.set_attention_class('flashinfer') for FlashInfer's class)",
                )
            fixed["Sq"] = int(q_lens[0]) if B else 1
        # Everything that can fail is checked and built before the first copy into the captured tables, and a first plan
        # fixes the geometry only once it succeeds: a refused plan leaves what the captured launch reads as it was.
        f = self._fixed
        first = f is None
        if first:
            Pmax = max(caps["pages"], 1)
            if self.kind == "decode" or mask is not None:
                Bc, Sq, rows, dense = B, fixed["Sq"], B * fixed["Sq"], True
            else:
                rows = caps["rows"] if caps["rows"] is not None else total
                Bc, Sq, dense = B, _pow2(max(rows, 1)), False
            i32 = dict(dtype=torch.int32, device=dev)
            g = {
                "seq_q": torch.zeros(Bc, 1, 1, 1, **i32),
                "seq_kv": torch.zeros(Bc, 1, 1, 1, **i32),
                "q_off": torch.zeros(Bc + 1, 1, 1, 1, dtype=torch.int64, device=dev),
                "table": torch.zeros(Bc, 1, Pmax, 1, **i32),
            }
            if mask is not None:
                g["key_mask"] = torch.zeros(
                    Bc, 1, Sq, -(-Pmax * fixed["page"] // 128) * 4, **i32
                )
            f = dict(
                fixed,
                Bc=Bc,
                Sq=Sq,
                Skv=Pmax * fixed["page"],
                dense=dense,
                rows=rows,
                Pmax=Pmax,
                dev=g,
                cols=torch.arange(Pmax, device=dev),
                null_mask=torch.zeros(rows, dtype=torch.bool, device=dev),
                row_valid=torch.zeros(rows, dtype=torch.bool, device=dev),
                max_page=max_page,
            )
        for name in fixed:
            if fixed[name] != f[name]:
                raise unsupported(
                    CLASS,
                    f"{name} {fixed[name]} after a first plan with {f[name]} on a use_cuda_graph=True wrapper",
                    "the geometry of the wrapper's first plan (the captured launch is that plan's)",
                )
        if total > f["rows"]:
            raise unsupported(
                CLASS,
                f"{total} query rows over a capacity of {f['rows']}",
                "max_total_num_rows (or the first plan's rows) of the use_cuda_graph=True wrapper",
            )
        if total > f.get("run_rows", total):
            # a captured run() binds q / out / LSE of its own row count: a replay cannot reach rows past them
            raise unsupported(
                CLASS,
                f"{total} query rows after a run() over {f['run_rows']} rows on a use_cuda_graph=True wrapper",
                "at most the rows of the q / out the wrapper's runs (its capture) were given; capture at full capacity",
            )
        pool = f.get("pool")
        if self.kind == "decode" and pool is not None and max_page >= pool:
            raise unsupported(
                CLASS,
                f"page index {max_page} over the {pool}-page pool of the wrapper's runs",
                "page indices within the page pool the captured launch reads",
            )
        g = f["dev"]
        nb = dict(non_blocking=True)
        key_words = (
            _key_mask_words(
                mask[0], mask[1], q_lens, kv_lens, f["Bc"], f["Sq"], f["Skv"], dev
            )
            if mask is not None
            else None
        )
        spans = kv_host[1:] - kv_host[:-1]
        n = int(kv_host[-1])
        new_table = None
        if n and B:
            start = kv_host[:-1].to(dev, **nb)
            width = spans.to(dev, **nb)
            src = (start[:, None] + f["cols"][None, :]).clamp_(0, n - 1)
            idx = kv_indices.to(dev)[:n]
            new_table = torch.where(
                f["cols"][None, :] < width[:, None], idx[src], 0
            ).to(torch.int32)
        rows_null = torch.zeros(f["rows"], dtype=torch.bool)
        for i in torch.nonzero(null).flatten().tolist():
            rows_null[int(qo_host[i]) : int(qo_host[i + 1])] = True
        # publish. The captured tables may be inference tensors (built under torch.inference_mode()); under inference mode
        # every in-place write is legal, so a replan on either side cannot stop after a partial publish
        with torch.inference_mode():
            g["seq_q"].view(-1).copy_(
                torch.where(null, 0, q_lens).to(torch.int32), **nb
            )
            g["seq_kv"].view(-1).copy_(kv_lens.to(torch.int32), **nb)
            g["q_off"].view(-1).copy_(qo_host, **nb)
            table = g["table"].view(B, f["Pmax"])
            if new_table is None:
                table.zero_()
            else:
                table.copy_(new_table)
            if key_words is not None:
                g["key_mask"].copy_(key_words)
            f["null_mask"].copy_(rows_null, **nb)
            f["row_valid"].copy_(torch.arange(f["rows"]) < total, **nb)
        if first:
            self._fixed = f
        self._planned = dict(
            {k: f[k] for k in fixed},
            Bc=f["Bc"],
            Sq=f["Sq"],
            dense=f["dense"],
            masked=f["masked"],
            Skv=f["Skv"],
            dev=g,
            null_rows=None,
            total_q=total,
            max_page=f["max_page"] if max_page < 0 else max_page,
            kv_total=n,
            graph=True,
            rows=f["rows"],
            # decode: every captured launch masks the rows of padded slots, whichever plan precedes the replay
            null_mask=f["null_mask"] if self.kind == "decode" else None,
            row_valid=f["row_valid"],
        )
        self._total_q = total

    # ------------------------------------------------------------------ forward() overrides
    def validate_forward_options(
        self,
        *,
        sm_scale=None,
        pos_encoding_mode=None,
        logits_soft_cap=None,
        rope_scale=None,
        rope_theta=None,
        window_left=None,
        causal=None,
        use_fp16_qk_reduction=False,
    ) -> None:
        p = self._planned
        if p is None:
            raise RuntimeError("plan() must be called before forward()")
        given = 1.0 / math.sqrt(p["D"]) if sm_scale is None else sm_scale
        if _f32(given) != _f32(p["scale"]):
            raise unsupported(
                CLASS,
                f"sm_scale {sm_scale} at forward() after planning {p['scale']}",
                "the planned sm_scale",
            )
        if logits_soft_cap is not None and logits_soft_cap > 0:
            raise unsupported(
                CLASS, f"logits_soft_cap {logits_soft_cap}", "no logits soft cap"
            )
        if (
            pos_encoding_mode not in ("NONE", 0, None)
            or rope_scale is not None
            or rope_theta is not None
        ):
            raise unsupported(CLASS, "fused RoPE", "no fused RoPE")
        if causal is not None and bool(causal) != p["causal"]:
            raise unsupported(
                CLASS,
                f"causal={bool(causal)} at forward() after planning causal={p['causal']}",
                "the planned mask mode",
            )
        if window_left is not None and int(window_left) != p["window"]:
            raise unsupported(
                CLASS, f"window_left {window_left} at forward()", "the planned window"
            )
        if use_fp16_qk_reduction:
            raise unsupported(
                CLASS,
                "use_fp16_qk_reduction",
                "the fp32 score accumulation of the class",
            )

    # ------------------------------------------------------------------ run
    def run(
        self,
        q,
        k,
        v,
        *,
        out,
        return_lse,
        lse,
        window_left,
        scales=(),
        sinks=None,
        kv_cache_sf=None,
        skip_softmax_threshold_scale_factor=None,
        enable_pdl=None,
        use_fp16_softmax=None,
        uses_spcompress=None,
        lse_base="log2",
        lse_layout="NH",
    ):
        p = self._planned
        if p is None:
            raise RuntimeError("plan() must be called before run()")
        mismatch = engine.sinks_declaration_mismatch(p["has_sinks"], sinks)
        if mismatch is not None:
            raise unsupported(
                CLASS, mismatch, "the same sinks choice at every run() of the plan"
            )
        if (
            use_fp16_softmax
            or uses_spcompress
            or skip_softmax_threshold_scale_factor is not None
        ):
            raise unsupported(
                CLASS,
                "a reduced-precision or skipped softmax",
                "the fp32 softmax of the class",
            )
        fmt = p["kv_fmt"]
        if fmt in _SCALED_FMTS:
            if not isinstance(kv_cache_sf, (tuple, list)) or len(kv_cache_sf) != 2:
                raise unsupported(
                    CLASS,
                    "a plan for "
                    + ("an NVFP4 cache" if fmt == "nvfp4" else "use_token_head_sf")
                    + " without kv_cache_sf=(k_sf, v_sf)",
                    "the cache's scale tensors at every run()",
                )
        elif kv_cache_sf is not None:
            raise unsupported(
                CLASS,
                "kv_cache_sf on a plan without scale tensors",
                "use_token_head_sf=True, or an NVFP4 cache (kv_data_type uint8)",
            )
        per_tensor = fmt in ("fp8", "nvfp4")
        neutral.check_unit_scales(
            CLASS, scales, free=("k_scale", "v_scale") if per_tensor else ()
        )
        k_scale, v_scale = self._kv_scales(scales) if per_tensor else (1.0, 1.0)
        if window_left is not None and int(window_left) != p["window"]:
            raise unsupported(
                CLASS,
                f"window_left {window_left} at run() after planning {p['window']}",
                "the planned window",
            )
        if return_lse and (
            lse_base not in ("log2", "ln") or lse_layout not in ("NH", "HN")
        ):
            raise unsupported(
                CLASS,
                f"lse_base {lse_base!r} / lse_layout {lse_layout!r}",
                'lse_base "log2" or "ln", lse_layout "NH" or "HN"',
            )
        if self.graph:
            # the LSE mode, the sinks and the per-tensor scales select the captured graph or are values captured with it
            # (cuDNN-FE descales): a replay cannot follow a change, so the wrapper's first successful run() fixes them
            asked = (
                bool(return_lse),
                (lse_base, lse_layout) if return_lse else None,
                sinks is not None,
                (k_scale, v_scale) if per_tensor else None,
            )
            frozen = None if self._fixed is None else self._fixed.get("run")
            if frozen is not None and asked != frozen:
                raise unsupported(
                    CLASS,
                    "run() of a use_cuda_graph=True wrapper with (return_lse, LSE base and layout, sinks given, "
                    f"(k_scale, v_scale)) = {asked} after {frozen}",
                    "the LSE mode, the presence of sinks and the per-tensor scales of the wrapper's first run() (build "
                    "another wrapper for other values)",
                )
        Hq, _Hkv, D, dt, T = p["Hq"], p["Hkv"], p["D"], p["dt"], p["total_q"]
        q_source = q
        q = q.reshape(-1, Hq, D) if q.dim() != 3 else q
        if not q.is_contiguous():
            q = q.contiguous()  # the graph's Q layout is packed (T, H, D)
        # a captured prefill run() is on the q / out of the capture: the plan's rows are their first qo_indptr[-1] rows
        thd_graph = p["graph"] and not p["dense"]
        if thd_graph and q.dim() == 3 and T <= q.shape[0] <= p["rows"]:
            T = q.shape[0]
        kv_dt = p["kv_dt"]
        if (
            q.shape != (T, Hq, D)
            or q.dtype != dt
            or k.dtype != kv_dt
            or v.dtype != kv_dt
        ):
            raise unsupported(
                CLASS,
                f"q {tuple(q.shape)} {q.dtype}, K / V {k.dtype} / {v.dtype}",
                f"q ({T}, {Hq}, {D}) of dtype {dt} and K / V of the planned dtype {kv_dt}",
            )
        if sinks is not None:
            err = engine.check_sinks(sinks, Hq, q.device)
            if err is not None:
                raise unsupported(
                    CLASS,
                    f"sinks {err}",
                    f"a contiguous fp32 ({Hq},) tensor on {q.device}",
                )
        if self.kind == "ragged" and self.kv_layout == "HND" and k.dim() == 3:
            # head-major ragged K / V ([Hkv, tokens, D]) are copied token-major: the graph declares ragged offsets over tokens.
            # The outputs are checked against the caller's K / V here; the checks below see the copies.
            for name, t in (("out", out), ("lse", lse if return_lse else None)):
                if t is not None and engine._overlaps_any(t, (k, v)):
                    raise unsupported(
                        CLASS,
                        f"an {name} buffer that shares bytes with K / V",
                        "output buffers disjoint from the operands",
                    )
            k, v = (x.transpose(0, 1).contiguous() for x in (k, v))
        self._check_kv(p, k, v)
        sf = tuple(kv_cache_sf) if fmt in _SCALED_FMTS else ()
        if sf and engine.scales_overlap_storage(
            tuple(x for x in (self.workspace, self._own_ws) if x is not None), *sf
        ):
            raise unsupported(
                CLASS,
                "kv_cache_sf that aliases the float workspace buffer",
                "scale tensors disjoint from the workspace (a split-KV launch stores its partials there while CTAs read "
                "the scales)",
            )
        if fmt == "nvfp4":
            err = engine.check_block_scales(*sf, k, v, D)
            if err is not None:
                raise unsupported(
                    CLASS,
                    f"NVFP4 block scales {err}",
                    "e4m3 block scales of the cache's geometry, D / 16 per row",
                )
        if out is None:
            out = torch.empty(T, Hq, D, dtype=dt, device=q.device)
        elif (
            out.numel() != T * Hq * D
            or out.dtype != dt
            or out.device != q.device
            or not out.is_contiguous()
        ):
            raise unsupported(
                CLASS,
                f"out {tuple(out.shape)} {out.dtype} on {out.device}",
                f"a contiguous {dt} ({T}, {Hq}, {D}) output on {q.device}",
            )
        elif engine._output_overlaps_kv(out, k, v) or engine._overlaps_any(
            out, (q, q_source, self.workspace, *sf, *p["dev"].values())
        ):
            raise unsupported(
                CLASS,
                "an output that shares bytes with Q, the KV cache, its scales, the workspace or the page table",
                "an output byte span disjoint from them (CTAs store rows while others still read them)",
            )
        if fmt == "th":
            try:
                engine.check_token_head_scales(*sf, k, v, out)
            except ValueError as e:
                raise unsupported(
                    CLASS,
                    f"per-(token, KV head) scales: {e}",
                    "float32 scales of the cache's shape minus the head dim",
                ) from None
        if return_lse and lse is not None:
            shape = (T, Hq) if lse_layout == "NH" else (Hq, T)
            err = engine.check_lse_buffer(
                lse,
                q,
                out,
                k,
                v,
                shape,
                q_source=q_source,
                storage=(self.workspace, *sf),
                tables=tuple(p["dev"].values()),
            )
            if err is not None:
                raise unsupported(
                    CLASS,
                    f"an LSE buffer {err}",
                    f"a contiguous fp32 {shape} buffer disjoint from the operands",
                )
        if sinks is not None and engine._overlaps_any(
            sinks,
            (out, self.workspace) + ((lse,) if return_lse and lse is not None else ()),
        ):
            raise unsupported(
                CLASS,
                "sinks that share bytes with the output, the LSE buffer or the workspace",
                "sinks disjoint from every buffer the run writes",
            )
        out3 = out.view(T, Hq, D)
        stats = (
            torch.empty(T, Hq, dtype=torch.float32, device=q.device)
            if return_lse
            else None
        )
        if thd_graph and stats is not None:
            stats.zero_()  # rows past the plan's stay zero in the transposed (HN) copy
        if T:
            self._execute(p, q, k, v, out3, stats, sinks, (k_scale, v_scale), sf)
        mask = p.get("null_mask")
        rows = p["null_rows"]
        fill = None
        if stats is not None and (mask is not None or rows is not None):
            fill = (
                sinks.view(1, Hq)
                if sinks is not None
                else torch.full((1, Hq), float("-inf"), device=q.device)
            )
        if mask is not None and stats is not None:
            stats = torch.where(mask[:, None], fill, stats)
        if rows is not None and stats is not None:
            # a decode request without keys: the LSE of the sink alone (natural log here) or -inf
            stats.index_copy_(0, rows, fill.expand(rows.numel(), Hq).contiguous())
        result = None
        if return_lse:
            if lse_base == "log2":
                stats.mul_(_LOG2E)
            result = stats if lse_layout == "NH" else stats.t().contiguous()
        # the caller's out / lse may be inference tensors; under inference mode each write is legal on either side
        writes = (
            mask is not None or rows is not None or (return_lse and lse is not None)
        )
        with (
            torch.inference_mode()
            if writes and not torch.is_inference_mode_enabled()
            else contextlib.nullcontext()
        ):
            if mask is not None:
                # use_cuda_graph=True decode: one launch for every plan masks the rows of padded slots
                out3.masked_fill_(mask[:, None, None], 0)
            if rows is not None:
                out3.index_fill_(0, rows, 0)
            if return_lse and lse is not None:
                if (
                    thd_graph and lse_layout == "NH"
                ):  # no row beyond the plan's is written
                    lse.copy_(torch.where(p["row_valid"][:T, None], result, lse))
                else:
                    lse.copy_(result.view(lse.shape))
        # committed only once the run completed: a refused or failed run() leaves the wrapper's bounds alone
        if self.graph and self._fixed is not None:
            if self.kind != "ragged":
                # the smallest pool of the wrapper's completed runs bounds a full decode replan
                self._fixed["pool"] = min(
                    self._fixed.get("pool", k.shape[0]), k.shape[0], v.shape[0]
                )
            self._fixed.setdefault("run", asked)
            if thd_graph:
                self._fixed["run_rows"] = min(self._fixed.get("run_rows", T), T)
        if not return_lse:
            return out
        if lse is not None:
            result = lse
        return out, result

    @staticmethod
    def _kv_scales(scales) -> tuple:
        """The per-tensor ``(k_scale, v_scale)`` of an fp8 or NVFP4 cache as host numbers (1.0 when None): cuDNN-FE's
        pass-by-value ``descale_k`` / ``descale_v``, read at every execute (no graph per value), positive and finite."""
        names = neutral.SCALE_NAMES
        got = [
            neutral.resolve_scale(
                CLASS,
                names[i],
                scales[i] if len(scales) > i else None,
                "per-tensor fp8 KV scales",
            )
            for i in (1, 2)
        ]
        k_scale, v_scale = (1.0 if x is None else float(x) for x in got)
        if not (k_scale > 0 and math.isfinite(k_scale)):
            raise unsupported(CLASS, f"k_scale {k_scale}", "a positive finite k_scale")
        if not (v_scale > 0 and math.isfinite(v_scale)):
            raise unsupported(CLASS, f"v_scale {v_scale}", "a positive finite v_scale")
        return k_scale, v_scale

    def _check_kv(self, p, k: torch.Tensor, v: torch.Tensor) -> None:
        """The caches' shapes against the plan; page indices past the pool are refused (the pool size is a run input)."""
        Hkv, D = p["Hkv"], p["D"]
        W = engine.cache_width(D, p["kv_fmt"])
        for x in (k, v):
            if self.kind == "ragged":
                ok = (
                    x.dim() == 3
                    and x.shape[1:] == (Hkv, W)
                    and x.shape[0] >= p["kv_total"]
                    and x.stride(2)
                    == 1  # cuDNN-FE declares the ragged channel stride 1
                )
                want = f"({p['kv_total']}+, {Hkv}, {W}) ragged K / V with unit channel stride"
            else:
                heads, page = (2, 1) if self.kv_layout == "NHD" else (1, 2)
                ok = (
                    x.dim() == 4
                    and x.shape[heads] == Hkv
                    and x.shape[page] == p["page"]
                    and x.shape[3] == W
                    and (p["kv_fmt"] != "nvfp4" or x.stride(3) == 1)
                    and x.shape[0] > p["max_page"]
                )
                want = f"a {self.kv_layout} page pool of page size {p['page']}, {Hkv} heads, rows of {W} and more than {p['max_page']} pages"
            if not ok or x.device != self.device:
                raise unsupported(
                    CLASS, f"a K / V cache {tuple(x.shape)} on {x.device}", want
                )

    # ------------------------------------------------------------------ the cuDNN graph
    def _kv_view(self, x: torch.Tensor, fp4: bool = False, unit: bool = False):
        """``(dim, stride)`` of a K / V operand: ``[pages, Hkv, page, D]`` (paged) or ``[tokens, Hkv, D]`` (ragged).
        ``fp4``: packed e2m1 bytes, declared in elements. ``unit``: per-(token, KV head) scales (the cache's shape minus
        the head dim), declared with a head dim of 1."""
        dims, strides = list(x.shape), list(x.stride())
        if unit:
            dims, strides = dims + [1], strides + [1]
        if fp4:
            dims[-1] *= 2
            strides = [2 * s for s in strides[:-1]] + [1]
        if (
            self.kind != "ragged" and self.kv_layout == "NHD"
        ):  # [pages, page, H, D] -> [pages, H, page, D]
            dims[1], dims[2] = dims[2], dims[1]
            strides[1], strides[2] = strides[2], strides[1]
        return tuple(dims), tuple(strides)

    @staticmethod
    def _band(p, cudnn) -> dict:
        """The window as cuDNN-FE's diagonal band. Unmasked: the bottom-right causal mask and a left bound. With a custom
        mask the graph is non-causal (the key_mask names the keys), so the window is a bottom-right band whose right bound
        lies past every key: a query at KV position ``i`` sees keys ``[i - window_left, ...]`` ANDed with its mask row."""
        if p["window"] < 0:
            return {}
        band = {"diagonal_band_left_bound": p["window"] + 1}
        if p.get(
            "masked", False
        ):  # planned non-causal: no use_causal_mask_bottom_right
            band["diagonal_alignment"] = cudnn.diagonal_alignment.BOTTOM_RIGHT
            band["diagonal_band_right_bound"] = _MASKED_BAND_RIGHT
        return band

    def _execute(
        self, p, q, k, v, out, stats, sinks, descales=(1.0, 1.0), sf=()
    ) -> None:
        from ...cudnn.utils import get_cudnn_attention_handle

        args = (q, k, v, out, stats, sinks, descales, sf)
        cudnn = _cudnn()
        handle = get_cudnn_attention_handle(cudnn, device=q.device)
        fmt = p["kv_fmt"]
        kd, ks = self._kv_view(k, fp4=fmt == "nvfp4")
        vd, vs = self._kv_view(v, fp4=fmt == "nvfp4")
        sf_views = tuple(self._kv_view(x, unit=fmt == "th") for x in sf)
        if descales[0] != p.get("_descale_ok", 1.0):
            # plan() checked sm_scale alone; a per-tensor k_scale folds into it
            scale = p["scale"]
            if not (
                _f32(_f32(scale) * descales[0]) > 0
                and math.isfinite(_f32(_f32(scale) * descales[0] * _LOG2E))
            ):
                raise unsupported(
                    CLASS,
                    f"sm_scale {p['scale']} with k_scale {descales[0]}",
                    "a positive finite sm_scale * k_scale in binary32",
                )
            p["_descale_ok"] = descales[0]
        prefix = p.get("_key_prefix")
        if prefix is None:
            prefix = p["_key_prefix"] = (
                p["dt"],
                p["kv_dt"],
                fmt,
                p["v_sf_swizzled"],
                p["D"],
                p["Hq"],
                p["Hkv"],
                p["page"],
                p["causal"],
                p["window"],
                p["scale"],
                p["dense"],
                p.get("masked", False),
                p["Bc"],
                p["Sq"],
                p["Skv"],
            )
        if self.kind == "ragged":
            # the graph declares ragged K / V (and their scales) by strides alone: the token count is not a graph input
            kv_key: tuple = (ks, vs, tuple(st for _d, st in sf_views))
        else:
            kv_key = (kd, ks, vd, vs, sf_views)
        base = (
            *prefix,
            q.stride(),
            out.stride(),
            *kv_key,
            stats is not None,
            sinks is not None,
        )
        override = p.get("override", False) and base not in _SPLIT_REFUSED
        key = (*base, override)
        entry = self._graphs.get(key)
        if entry is None and torch.cuda.is_current_stream_capturing():
            raise unsupported(
                CLASS,
                "a first run() of this geometry inside a CUDA-graph capture",
                "an eager run() before the capture (cuDNN builds and compiles its graph there)",
            )
        if entry is None:
            entry = self._build(
                cudnn,
                handle,
                {**p, "override": override},
                q,
                out,
                kd,
                ks,
                vd,
                vs,
                stats is not None,
                sinks is not None,
                sf_views,
            )
            self._graphs[key] = entry
            if len(self._graphs) > _GRAPHS_KEPT:
                self._graphs.popitem(last=False)
        else:
            self._graphs.move_to_end(key)
        g, nodes, ws_bytes = entry
        dev = p["dev"]
        if self.kind != "ragged" and self.kv_layout == "NHD":
            k, v = (
                k.transpose(1, 2),
                v.transpose(1, 2),
            )  # the pool as the graph declares it, [pages, Hkv, page, D]
        staged = None
        overrides = None
        if p["dense"]:
            # dense Q / O / Stats are (B, H, S, D) operands of the graph's batch. A batch padded to its power of two binds
            # the caller's rows with shape overrides where cuDNN-FE runs a smaller batch, otherwise it runs through
            # staging buffers whose padded rows (no query rows, keys or pages) the class never reads into a token
            Bc, Sq, Hq = p["Bc"], p["Sq"], p["Hq"]
            if q.shape[0] != Bc * Sq and not override:
                staged = (out, stats)
                q, out, stats = self._stage(q, stats is not None, Bc * Sq)
            Br = q.shape[0] // Sq
            q = q.view(Br, Sq, Hq, -1).transpose(1, 2)
            out = out.view(Br, Sq, Hq, -1).transpose(1, 2)
            if stats is not None:
                stats = stats.view(Br, Sq, Hq, 1).transpose(1, 2)
            if override:
                roles = [x for x in (q, out, stats) if x is not None]
                names = ("q", "o", "stats")[: len(roles)]
                overrides = dict(
                    override_uids=[nodes[n].get_uid() for n in names],
                    override_shapes=[list(x.shape) for x in roles],
                    override_strides=[list(x.stride()) for x in roles],
                )
        vp = {
            nodes["q"]: q,
            nodes["k"]: k,
            nodes["v"]: v,
            nodes["o"]: out,
            nodes["seq_q"]: dev["seq_q"],
            nodes["seq_kv"]: dev["seq_kv"],
        }
        if "key_mask" in nodes:
            vp[nodes["key_mask"]] = dev["key_mask"]
        for name in ("q_off", "o_off", "st_off"):
            if name in nodes and (name != "st_off" or stats is not None):
                vp[nodes[name]] = dev["q_off"]
        if self.kind == "ragged":
            if not p["dense"]:
                vp[nodes["k_off"]] = dev["kv_off"]
                vp[nodes["v_off"]] = dev["kv_off"]
        else:
            vp[nodes["k_table"]] = dev["table"]
            vp[nodes["v_table"]] = dev["table"]
        if stats is not None:
            vp[nodes["stats"]] = stats
        if sinks is not None:
            vp[nodes["sink"]] = sinks.view(1, -1, 1, 1)
        if fmt in ("fp8", "nvfp4"):
            for name, value in zip(("descale_k", "descale_v"), descales, strict=True):
                vp[nodes[name]] = torch.full((1, 1, 1, 1), value, dtype=torch.float32)
        for name, x in zip(("sf_k", "sf_v"), sf, strict=False):
            if fmt == "th":
                x = x.unsqueeze(-1)
            elif x.dtype == torch.uint8:
                x = x.view(torch.float8_e4m3fn)
            if self.kv_layout == "NHD":
                x = x.transpose(1, 2)
            vp[nodes[name]] = x
        try:
            g.execute(vp, self._workspace(ws_bytes), handle=handle, **(overrides or {}))
        except (ValueError, RuntimeError) as e:
            # refused at bind time, before any launch: this graph stages the padded batch from now on (the same bits)
            if overrides is None or "split launch" not in str(e):
                raise
            _SPLIT_REFUSED.add(base)
            self._graphs.pop(key, None)
            return self._execute(p, *args)
        if staged is not None:
            rows = staged[0].shape[0]
            with (
                torch.inference_mode()
            ):  # the caller's out / lse may be inference tensors
                staged[0].copy_(
                    out.transpose(1, 2).reshape(-1, *staged[0].shape[1:])[:rows]
                )
                if staged[1] is not None:
                    staged[1].copy_(
                        stats.transpose(1, 2).reshape(-1, staged[1].shape[1])[:rows]
                    )

    def _stage(self, q: torch.Tensor, with_stats: bool, rows: int):
        """Padded copies of q (zero rows past the batch) and padded O / Stats outputs, kept per shape."""
        key = (rows, *q.shape[1:], q.dtype, with_stats)
        buf = self._staging.get(key)
        if buf is None:
            buf = (
                torch.zeros(rows, *q.shape[1:], dtype=q.dtype, device=q.device),
                torch.empty(rows, *q.shape[1:], dtype=q.dtype, device=q.device),
                torch.empty(rows, q.shape[1], dtype=torch.float32, device=q.device)
                if with_stats
                else None,
            )
            self._staging[key] = buf
        with torch.inference_mode():  # the buffers may be inference tensors
            buf[0][: q.shape[0]].copy_(q)
        return buf

    def _workspace(self, nbytes: int) -> torch.Tensor:
        if self.workspace.numel() * self.workspace.element_size() >= nbytes:
            return self.workspace
        if self._own_ws is None or self._own_ws.numel() < nbytes:
            self._own_ws = torch.empty(nbytes, dtype=torch.uint8, device=self.device)
        return self._own_ws

    def _build(
        self, cudnn, handle, p, q, out, kd, ks, vd, vs, with_stats, with_sinks, sf_views
    ):
        types = {
            torch.bfloat16: cudnn.data_type.BFLOAT16,
            torch.float16: cudnn.data_type.HALF,
            torch.float8_e4m3fn: cudnn.data_type.FP8_E4M3,
            torch.float8_e5m2: cudnn.data_type.FP8_E5M2,
            **dict.fromkeys(_NVFP4_KV, cudnn.data_type.FP4_E2M1),
        }
        io, kv_io = types[p["dt"]], types[p["kv_dt"]]
        g = cudnn.pygraph(
            io_data_type=io,
            intermediate_data_type=cudnn.data_type.FLOAT,
            compute_data_type=cudnn.data_type.FLOAT,
            handle=handle,
            is_override_shape_enabled=p.get("override", False),
        )
        Bc, Sq, Skv, Hq, Hkv, D = p["Bc"], p["Sq"], p["Skv"], p["Hq"], p["Hkv"], p["D"]
        dev = p["dev"]
        nodes = {}

        def ragged(x, offsets, name, rows_per_token):
            if p["dense"] and name in ("q_off", "o_off", "st_off"):
                return
            node = g.tensor_like(offsets)
            x.set_ragged_offset(node).set_ragged_offset_multiplier(rows_per_token)
            nodes[name] = node

        qt, qh = q.stride(0), q.stride(1)
        nodes["q"] = g.tensor(
            dim=[Bc, Hq, Sq, D], stride=[Sq * qt, qh, qt, 1], data_type=io
        )
        ragged(nodes["q"], dev["q_off"], "q_off", qt)
        paging = {}
        if self.kind == "ragged":
            for name, (_dims, strides) in (("k", (kd, ks)), ("v", (vd, vs))):
                t, h = strides[0], strides[1]
                nodes[name] = g.tensor(
                    dim=[Bc, Hkv, Skv, D], stride=[Skv * t, h, t, 1], data_type=kv_io
                )
                if not p["dense"]:
                    ragged(nodes[name], dev["kv_off"], name + "_off", t)
        else:
            for name, (dims, strides) in (("k", (kd, ks)), ("v", (vd, vs))):
                nodes[name] = g.tensor(
                    dim=list(dims), stride=list(strides), data_type=kv_io
                )
                nodes[name + "_table"] = g.tensor_like(dev["table"])
            paging = dict(
                paged_attention_k_table=nodes["k_table"],
                paged_attention_v_table=nodes["v_table"],
                paged_attention_max_seq_len_kv=Skv,
            )
        nodes["seq_q"] = g.tensor_like(dev["seq_q"])
        nodes["seq_kv"] = g.tensor_like(dev["seq_kv"])
        if with_sinks:
            nodes["sink"] = g.tensor(
                dim=[1, Hq, 1, 1], stride=[Hq, 1, 1, 1], data_type=cudnn.data_type.FLOAT
            )
        if p.get("masked", False):
            nodes["key_mask"] = g.tensor_like(dev["key_mask"])
            paging["key_mask"] = nodes["key_mask"]
        fmt = p["kv_fmt"]
        if fmt in ("fp8", "nvfp4"):
            # per-tensor k_scale / v_scale, read at every execute
            for name in ("descale_k", "descale_v"):
                nodes[name] = paging[name] = g.tensor(
                    dim=[1, 1, 1, 1],
                    stride=[1, 1, 1, 1],
                    data_type=cudnn.data_type.FLOAT,
                    is_pass_by_value=True,
                )
        sf_type = cudnn.data_type.FP8_E4M3 if fmt == "nvfp4" else cudnn.data_type.FLOAT
        sf_args = (
            ("block_descale_k", "block_descale_v")
            if fmt == "nvfp4"
            else ("descale_k", "descale_v")
        )
        for name, arg, (dims, strides) in zip(
            ("sf_k", "sf_v"), sf_args, sf_views, strict=False
        ):
            if self.kind == "ragged":
                # [tokens, Hkv, 1] per-key or [tokens, Hkv, D / 16] block scales declared like K / V, on K / V's own offset
                # tensor in the same token units
                t, h = strides[0], strides[1]
                nodes[name] = paging[arg] = g.tensor(
                    dim=[Bc, Hkv, Skv, dims[-1]],
                    stride=[Skv * t, h, t, 1],
                    data_type=sf_type,
                )
                if not p["dense"]:
                    nodes[name].set_ragged_offset(
                        nodes[name[-1] + "_off"]
                    ).set_ragged_offset_multiplier(t)
                continue
            nodes[name] = paging[arg] = g.tensor(
                dim=list(dims), stride=list(strides), data_type=sf_type
            )
        if fmt == "nvfp4" and p["v_sf_swizzled"]:
            paging["block_descale_v_layout"] = "token_swizzle_4"
        o, st = g.sdpa(
            q=nodes["q"],
            k=nodes["k"],
            v=nodes["v"],
            generate_stats=with_stats,
            attn_scale=p["scale"],
            use_causal_mask_bottom_right=p["causal"],
            use_padding_mask=True,
            seq_len_q=nodes["seq_q"],
            seq_len_kv=nodes["seq_kv"],
            sink_token=nodes.get("sink"),
            **self._band(p, cudnn),
            **paging,
        )
        ot, oh = out.stride(0), out.stride(1)
        o.set_output(True).set_dim([Bc, Hq, Sq, D]).set_stride([Sq * ot, oh, ot, 1])
        ragged(o, dev["q_off"], "o_off", ot)
        nodes["o"] = o
        if with_stats:
            st.set_output(True).set_dim([Bc, Hq, Sq, 1]).set_stride(
                [Sq * Hq, 1, Hq, 1]
            ).set_data_type(cudnn.data_type.FLOAT)
            ragged(st, dev["q_off"], "st_off", Hq)
            nodes["stats"] = st
        g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
        try:
            g.validate()
            g.build_operation_graph()
            g.create_execution_plans([cudnn.heur_mode.A])
            g.check_support()
            g.build_plans()
        except cudnn.cudnnGraphNotSupportedError as e:
            raise unsupported(
                CLASS,
                f"this graph ({_class_reasons(str(e))})",
                "the graphs cuDNN's batch-invariant class serves",
            ) from None
        return g, nodes, g.get_workspace_size()
