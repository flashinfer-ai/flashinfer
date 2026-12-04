# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""FlashInfer-shaped entry points for the RL-ready paged attention (classes ``attn.bf16.d64`` / ``d128`` / ``d256``:
one class per head dim, ``spec.HEAD_DIMS``).

* ``attention_paged(q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, kv_last_page_len, ...)``: the
  single-call form (prefill or decode: a request with ``q_len == 1`` is a decode step; positions are
  bottom-right causal, ``window_left`` as FlashInfer's);
* ``BatchPrefillWithPagedKVCacheWrapper`` / ``BatchDecodeWithPagedKVCacheWrapper``: FlashInfer's
  plan / run call shapes on top of it.

Q is ``(total_q, Hq, D)`` bf16, K/V caches ``(num_pages, page, Hkv, D)`` (NHD) or ``(num_pages, Hkv, page, D)``
(HND) bf16, metadata int32 on the device; the output is ``(total_q, Hq, D)`` bf16 and, with ``return_lse``, the LSE member
``(total_q, Hq)`` fp32 (``spec.lse_term``; base 2, or base e with ``lse_base="ln"``). ``sinks``, an fp32 ``(Hq,)`` tensor of
per-head sink logits, selects the sink member (``spec.sink_merge``: one more merge per row, after its last chunk). The planner runs on
host copies of the indptr arrays (as FlashInfer's ``plan`` does) and a plan runs with the index offsets it was
built from: the descriptor table carries every request's query offset, KV length and page-table range, so
``run_attention`` launches the plan's own ``kv_indptr`` and rejects a differing one (``kv_indices`` is read at
run time). ``run`` launches the kernel and, for split units, the fixup.
"""

from __future__ import annotations

import contextlib
import functools
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .plan import (
    ArrayPlan,
    COUNT_FIELDS,
    DESC_FIELDS,
    F_KEY_LO,
    F_QTOK0,
    F_REQ,
    F_VIS,
    GRID_SEARCH_ARCHES,
    GROUP_FIELDS,
    RANGE_ROW_TOKENS,
    N_FIXUP_GROUPS,
    N_GROUPS,
    N_UNITS,
    N_WALK,
    build_array_plan,
    build_plan,
    keys_are_data,
    kv_lengths,
    lone_units_array,
    pair_units_array,
    snake_order,
    ws_row,
)
from .spec import (
    FLT_MAX,
    FLT_MIN,
    HEAD_DIMS,
    KV_FMTS,
    LN2,
    LOG2E,
    LSE_BASES,
    MASK_CAUSAL,
    MASK_KEY_RANGES,
    MASK_KEY_SET,
    MASK_NON_CAUSAL,
    TH_KV_FMTS,
    TILE_KEYS,
    mask_mode_of_causal,
    scale_log2,
)
from ...batch_invariant.fp_interface.term import to_f32

LSE_MODES = {"log2": 1, "ln": 2}  # the kernels' ``lse_mode`` (0: no LSE store)

#: The KV cache dtypes of the attention classes: bf16 (the bf16 class) and the two fp8 formats (the fp8-KV classes).
KV_FORMAT_OF_DTYPE = {
    torch.bfloat16: "bf16",
    torch.float8_e4m3fn: "e4m3",
    torch.float8_e5m2: "e5m2",
    torch.uint8: "nvfp4",  # FlashInfer's NVFP4 paged KV cache: two e2m1 nibbles per byte, e4m3 block scales in kv_cache_sf
}
if hasattr(torch, "float4_e2m1fn_x2"):
    KV_FORMAT_OF_DTYPE[torch.float4_e2m1fn_x2] = "nvfp4"
SF_BLOCK = 16  # NVFP4 elements per block scale
_DUMMY: dict = {}  # per device: the one-element byte tensor the non-NVFP4 kernels receive in the block-scale slots


def _dummy(device) -> torch.Tensor:
    """The placeholder of the block-scale slots, one per device, kept for the process. Inside a CUDA-graph capture an
    uncached tensor is returned instead (it would come from the graph's private pool)."""
    t = _DUMMY.get(device)
    if t is None:
        if (
            torch.device(device).type == "cuda"
            and torch.cuda.is_current_stream_capturing()
        ):
            return torch.empty(1, dtype=torch.uint8, device=device)
        t = _DUMMY[device] = torch.zeros(1, dtype=torch.uint8, device=device)
    return t


def cache_width(D: int, kv_fmt: str) -> int:
    """The last dimension of a K / V cache tensor of head dim ``D`` in the class's format: ``D`` elements, or ``D / 2`` packed
    bytes for NVFP4."""
    return D // 2 if kv_fmt == "nvfp4" else D


def kv_format(dtype: torch.dtype, token_head_sf: bool = False) -> str:
    """The class's KV format of a cache dtype (``token_head_sf``: the token-head-scale class of an fp8 dtype); ``ValueError``
    for any other dtype."""
    fmt = KV_FORMAT_OF_DTYPE.get(dtype)
    if fmt is None:
        raise ValueError(
            f"a KV cache of dtype {dtype}: the classes take bf16, float8_e4m3fn, float8_e5m2 or uint8 (NVFP4) caches"
        )
    if token_head_sf:
        if fmt + "th" not in TH_KV_FMTS:
            raise ValueError(
                f"per-(token, head) scales with a KV cache of dtype {dtype}: the token-head-scale classes take float8_e4m3fn "
                "or float8_e5m2 caches"
            )
        fmt += "th"
    return fmt


def check_token_head_scales(
    k_sf, v_sf, k_cache: torch.Tensor, v_cache: torch.Tensor, out: torch.Tensor
) -> None:
    """The token-head-scale classes' scale tensors: binary32, on the cache's device, of the cache's shape minus the head dim
    (any strides: a view into a wider slot tensor is read as it is), 4-byte aligned, and disjoint from the output's bytes;
    ``ValueError`` otherwise. The values are inputs of the class and are not inspected."""
    for name, sf, cache in (("k_sf", k_sf, k_cache), ("v_sf", v_sf, v_cache)):
        if not isinstance(sf, torch.Tensor):
            raise ValueError(
                f"{name} of type {type(sf).__name__}: the per-(token, head) scales are float32 tensors"
            )
        if sf.dtype != torch.float32:
            raise ValueError(
                f"{name} of dtype {sf.dtype}: the per-(token, head) scales are float32"
            )
        if sf.device != cache.device:
            raise ValueError(
                f"{name} on {sf.device}: the scales live on the cache's device {cache.device}"
            )
        if tuple(sf.shape) != tuple(cache.shape[:-1]):
            raise ValueError(
                f"{name} of shape {tuple(sf.shape)} for a cache of shape {tuple(cache.shape)}: one scale per (token, KV head), "
                f"the cache's shape minus the head dim {tuple(cache.shape[:-1])}"
            )
        if sf.data_ptr() % 4:
            raise ValueError(
                f"{name} must be 4-byte aligned (the kernels load binary32 scales)"
            )
    if _output_overlaps_kv(out, k_sf, v_sf):
        raise ValueError(
            "out must not alias the per-(token, head) scales: CTAs store output rows while others still read scales"
        )


def check_block_scales(
    k_sf, v_sf, k_cache: torch.Tensor, v_cache: torch.Tensor, D: int
) -> Optional[str]:
    """What is wrong with the NVFP4-KV class's block scales (``None`` when the kernels can read them): e4m3 bytes
    (``float8_e4m3fn`` or ``uint8`` storage) on the cache's device, of the cache's leading dimensions with ``D / 16``
    unit-stride scales per row."""
    for name, sf, cache in (("k_sf", k_sf, k_cache), ("v_sf", v_sf, v_cache)):
        if not isinstance(sf, torch.Tensor):
            return f"{name} of type {type(sf).__name__}"
        if sf.dtype not in (torch.float8_e4m3fn, torch.uint8):
            return f"{name} of dtype {sf.dtype} (the block scales are e4m3: float8_e4m3fn or uint8 bytes)"
        if sf.device != cache.device:
            return f"{name} on {sf.device} (the cache is on {cache.device})"
        if (
            sf.dim() != cache.dim()
            or tuple(sf.shape[:-1]) != tuple(cache.shape[:-1])
            or sf.shape[-1] != D // SF_BLOCK
            or sf.stride(-1) != 1
        ):
            return (
                f"{name} of shape {tuple(sf.shape)} (strides {tuple(sf.stride())}) for a cache of shape "
                f"{tuple(cache.shape)} (the block scales take the cache's leading dimensions and {D // SF_BLOCK} unit-stride "
                "scales per row)"
            )
    return None


def scales_overlap_storage(storage, *scales) -> bool:
    """Whether a scale tensor (any strides) shares bytes with one of the tensors a launch writes besides the output
    (``plan_storage``)."""
    return any(
        s is not None and o.device == s.device and _output_overlaps_kv(o, s, s)
        for o in storage
        for s in scales
    )


PAGE_SIZES = (
    1,
    2,
    4,
    8,
    16,
    32,
    64,
    128,
)  # every power of two up to 128 (page size is a placement / layout input, never a class parameter)
MAX_GROUP = 128  # GQA group g = Hq / Hkv: 1 .. 128 (a Q tile holds (128 // g) g rows)


def check_supported(D: int, Hq: int, Hkv: int, page: int) -> None:
    """The (D, g, page) combinations the FMHA body implements; anything else raises here (never a silent fallback that could
    change bits: the class term is the same for every supported page size and group, both are placement inputs)."""
    if D not in HEAD_DIMS:
        raise ValueError(f"head_dim {D} is not a class (supported: {HEAD_DIMS})")
    if Hkv <= 0 or Hq % Hkv != 0 or not 1 <= Hq // Hkv <= MAX_GROUP:
        raise ValueError(
            f"num_qo_heads / num_kv_heads = {Hq} / {Hkv}: the GQA group must be an integer in 1..{MAX_GROUP}"
        )
    if page not in PAGE_SIZES:
        raise ValueError(f"page_size {page}: supported page sizes are {PAGE_SIZES}")


def check_sm_scale_operand(sm_scale: float) -> float:
    """``sm_scale`` as a positive finite number; ``ValueError`` otherwise. What a per-tensor low-bit-KV class can check of it
    before its key scale is known (``check_sm_scale`` checks the constant the two form)."""
    s = float(sm_scale)
    if not (math.isfinite(s) and s > 0.0):
        raise ValueError(
            f"sm_scale {sm_scale}: the class takes a positive finite scale"
        )
    return s


def check_sm_scale(sm_scale: float, k_scale: Optional[float] = None) -> float:
    """``scale_log2(sm_scale)`` for a positive, finite ``sm_scale`` whose log2 scale is a binary32 number; ``ValueError`` otherwise
    (the kernel forms every exp2 argument with this constant). That is the bf16 class's rule (``k_scale`` None).

    With ``k_scale`` (a low-bit-KV class; 1.0 for a token-head-scale class): ``scale_log2(sm_scale, k_scale)``, whose
    ``c = fp32(sm_scale * k_scale * log2 e)`` must be a normal binary32 number. The key scale itself must be a binary32
    number (the scale of a serving engine's fp32 scale tensor): one beyond the binary32 range, or one that rounds to zero
    in binary32, is refused even when ``sm_scale`` brings the product back into range."""
    s = check_sm_scale_operand(sm_scale)
    if k_scale is None:
        try:
            c = scale_log2(s)
        except OverflowError:
            raise ValueError(
                f"sm_scale {sm_scale}: sm_scale * log2(e) is outside the binary32 range"
            ) from None
        if c == 0.0:
            raise ValueError(
                f"sm_scale {sm_scale}: sm_scale * log2(e) rounds to zero in binary32"
            )
        return c
    ks = float(k_scale)
    if not (math.isfinite(ks) and 0.0 < ks <= FLT_MAX) or to_f32(ks) == 0.0:
        raise ValueError(
            f"k_scale {k_scale}: the class takes a positive finite key scale within the binary32 range (nonzero in binary32)"
        )
    try:
        c = scale_log2(s, ks)
    except OverflowError:
        raise ValueError(
            f"sm_scale {sm_scale}, k_scale {k_scale}: sm_scale * k_scale * log2(e) is outside the binary32 range"
        ) from None
    if not FLT_MIN <= c <= FLT_MAX:
        raise ValueError(
            f"sm_scale {sm_scale}, k_scale {k_scale}: sm_scale * k_scale * log2(e) is zero, subnormal or not finite in binary32"
        )
    return c


def check_v_scale(v_scale: float) -> float:
    """The low-bit-KV classes' per-tensor value scale as the binary32 value the epilogue multiplies by (rounded once from the
    caller's double); ``ValueError`` unless it is finite and nonzero in binary32 (a scale that rounds to zero would make every
    output a zero)."""
    v = float(v_scale)
    if not (math.isfinite(v) and abs(v) <= FLT_MAX):
        raise ValueError(f"v_scale {v_scale}: the class takes a finite value scale")
    vs = to_f32(v)
    if vs == 0.0:
        raise ValueError(
            f"v_scale {v_scale}: the value scale is zero in binary32 (the class takes a nonzero value scale)"
        )
    return vs


def valid_kv_slots(D: int = 128) -> tuple:
    """The ring depths of the FMHA body at head dim ``D``: ``2 .. 512 / D`` (``blocks.operands.max_kv_slots``: 128 KB of K/V in
    flight at every D), i.e. 2..8 at D = 64, 2..4 at D = 128, {2} at D = 256."""
    from .blocks.operands import max_kv_slots

    return tuple(range(2, max_kv_slots(D) + 1))


#: Tokens per group of the swizzled V block-scale layout of a paged NVFP4 cache (``blocks.convert.sf_swizzle_coord``).
V_SF_SWIZZLE_TOKENS = 4


def check_v_sf_layout(v_sf_swizzled, kv_fmt: str, ragged: bool, page: int) -> None:
    """The layout of an NVFP4 cache's V block scales, which the caller states because the bytes cannot tell: ``False`` is the
    linear layout (the scale of block ``s`` of the token at page offset ``t`` at ``v_sf[page, t, head, s]``: what
    ``flashinfer.page.nvfp4_quantize_append_paged_kv_cache`` writes for K and for V), ``True`` the 4-token swizzle trtllm-gen
    reads V block scales in (what a serving engine's cache writer stores for that backend; the K block scales are linear in both).
    ``ValueError`` for anything that is not a bool and for a swizzled layout the configuration cannot express: a cache that is
    not NVFP4, the ragged pool (no pages), or a page that is not a multiple of four tokens (the swizzle permutes the scales
    inside groups of four tokens of a page)."""
    if not isinstance(v_sf_swizzled, bool):
        raise ValueError(
            f"v_sf_swizzled={v_sf_swizzled!r}: the V block-scale layout is stated as a bool (False: linear, True: the 4-token swizzle)"
        )
    if not v_sf_swizzled:
        return
    if kv_fmt != "nvfp4":
        raise ValueError(
            f"v_sf_swizzled=True with a {kv_fmt} KV cache: only a packed NVFP4 cache has V block scales"
        )
    if ragged:
        raise ValueError(
            "v_sf_swizzled=True with a ragged KV pool: the swizzle is a layout of the pages of a paged cache (ragged V block "
            "scales are linear)"
        )
    if page % V_SF_SWIZZLE_TOKENS:
        raise ValueError(
            f"v_sf_swizzled=True with page_size {page}: the swizzle permutes the block scales inside groups of "
            f"{V_SF_SWIZZLE_TOKENS} tokens of a page, so the page size is a multiple of {V_SF_SWIZZLE_TOKENS}"
        )


HW_ROW_MAX_MAX_D = 128  # the hardware row maximum serves the one-stage TMEM plan (D <= 128); the two-stage plan at D = 256 streams
# its exponentials off the slice copies and gains nothing from it


def _resolve_device(device: torch.device) -> torch.device:
    """Resolve the current CUDA device before it becomes a cache key."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


def device_sm_count(device: torch.device) -> int:
    """The device's SM count (a launch parameter: it steers the unit kinds and the grid, never the bits); cached per device."""
    return _device_sm_count(_resolve_device(device))


@functools.cache
def _device_sm_count(device: torch.device) -> int:
    return int(torch.cuda.get_device_properties(device).multi_processor_count)


def planner_grid_search(device: torch.device) -> bool:
    """Whether the planner may shrink a fused walk's launch grid on ``device``: only on the parts the launch-grid model was fitted on
    (``plan.GRID_SEARCH_ARCHES``); elsewhere the fused walk keeps the full grid and the model decides only fuse-or-split."""
    return _planner_grid_search(_resolve_device(device))


@functools.cache
def _planner_grid_search(device: torch.device) -> bool:
    from ...utils import get_compute_capability

    if device.type != "cuda":
        return False
    major, minor = get_compute_capability(device)
    return (int(major), int(minor)) in GRID_SEARCH_ARCHES


def hw_row_max_enabled(device=None, D: int = 128) -> bool:
    """Whether the row body on ``device`` at head dim ``D`` takes a tile's row maximum from the TMEM load itself (``tcgen05.ld.red``:
    each 32-column piece's maximum in an extra register, the pieces joined by ``max.f32``) instead of the register tree: the parts
    that have the instruction (sm_103 / sm_107) at ``D <= HW_ROW_MAX_MAX_D``. Either way the same value -- the maximum is exact and
    order-free -- so the choice is a placement; the kernel's identity carries it (tests select the tree kernel by patching this
    function)."""
    if D > HW_ROW_MAX_MAX_D:
        return False
    if device is None:
        if not torch.cuda.is_available():
            return False
        device = torch.device("cuda", torch.cuda.current_device())
    return _part_has_hw_row_max(_resolve_device(device))


@functools.cache
def _part_has_hw_row_max(device: torch.device) -> bool:
    from ...utils import get_compute_capability

    if device.type != "cuda":
        return False
    major, minor = get_compute_capability(device)
    return int(major) == 10 and int(minor) >= 3


@dataclass(frozen=True)
class AttnConfig:
    """A configuration of the kernel: every member of the space computes the class (R3)."""

    kv_slots: int = 4  # smem ring depth (K or V tiles): 2..4
    split_policy: str = "auto"  # "auto" | "split" | "fused": the planner's unit kind
    grid: int = 0  # persistent CTAs (0 = min(units, SMs)); a launch parameter (I10)
    softmax_wgs: int = (
        1  # softmax warpgroups (1 or 2): all work on every tile, splitting its keys
    )
    merge: str = "auto"  # where a split group's chunk fold runs: "auto" (in-kernel for groups of <= 32 rows, the fixup kernel
    # otherwise), "fixup" (always the kernel), "inkernel" (always the last arriver): plan.py, same bits
    small: str = "swap"  # the placement of a batch whose units all have <= SWAPS_MAX_ROWS (8) live rows (decode at g <= 8): "swap" = the
    # Swaps-AB kernel (``swaps``: keys on the MMA M dimension, the rows on N = 8 / 16 / 32, two
    # softmax warpgroups on alternate tiles; the default: measured faster than "rep" at every D), "rep" = the row body's
    # replicated-row placement;
    # mixed batches take the row body either way (same bits)
    q2: bool = False  # with softmax_wgs = 2: the paired placement -- two Q tiles per unit, warpgroup k owns Q tile k (whole rows), one
    # K / V stream for both; D = 64 and D = 128 (blocks/operands.py: both tiles' S and O_c in TMEM, O_m in smem; at D = 128 P over S,
    # which fits 328 KB parts only)

    def describe(self) -> str:
        return (
            f"s{self.kv_slots}_w{self.softmax_wgs}_{self.split_policy}"
            + (f"_g{self.grid}" if self.grid else "")
            + ({"auto": "", "fixup": "_fx", "inkernel": "_ik"}[self.merge])
            + ("_sw" if self.small == "swap" else "")
            + ("_q2" if self.q2 else "")
        )

    def well_formed(self, D: int = 128, lowbit: bool = False) -> bool:
        """The body's static knob constraints at head dim ``D`` (mirror of ``BIK.Attn.ConfigOKD``: ``2 <= kv_slots``,
        ``kv_slots * D <= 512``, ``small <= 1``). ``lowbit`` (the fp8-KV classes, ``BIK.Attn.ConfigOKLowbit``): one softmax
        warpgroup (the conversion stage takes the second one's registers), no pairing, and the row body's replicated-row placement
        for small units (the Swaps-AB body has no conversion stage)."""
        ok = (
            self.kv_slots in valid_kv_slots(D)
            and self.split_policy in ("auto", "split", "fused")
            and self.softmax_wgs in (1, 2)
            and self.grid >= 0
            and self.merge in ("auto", "fixup", "inkernel")
            and self.small in ("rep", "swap")
            and (not self.q2 or (self.softmax_wgs == 2 and D in (64, 128)))
        )
        if lowbit:
            ok = ok and self.softmax_wgs == 1 and not self.q2 and self.small == "rep"
        return ok

    def lean(self) -> str:
        """The record ``BIK.Attn.Config`` (kvSlots, policy, softmaxWgs, merge, small) of ``lean/BIKernels/Attention.lean``."""
        return (
            f"⟨{self.kv_slots}, {dict(auto=0, split=1, fused=2)[self.split_policy]}, {self.softmax_wgs}, "
            f"{dict(auto=0, fixup=1, inkernel=2)[self.merge]}, {dict(rep=0, swap=1)[self.small]}⟩"
        )


def all_valid_configs(D: int = 128, lowbit: bool = False) -> list:
    """The enumerated space at head dim ``D`` (R3 is claimed over it): ring ``valid_kv_slots(D)`` x unit kind x softmax warpgroups x
    merge placement x small-unit placement = 252 / 108 / 36 points at D = 64 / 128 / 256. The fp8-KV classes' space (``lowbit``):
    one softmax warpgroup and the replicated-row placement, 63 / 27 / 9 points."""
    assert D in HEAD_DIMS, D
    return [
        AttnConfig(s, p, 0, w, merge=m, small=sm)
        for sm in (("rep",) if lowbit else ("rep", "swap"))
        for m in ("auto", "fixup", "inkernel")
        for w in ((1,) if lowbit else (1, 2))
        for s in valid_kv_slots(D)
        for p in ("auto", "split", "fused")
    ]


SWAPS_MAX_ROWS = 8  # units of at most this many live rows take the Swaps-AB kernel under small = "swap": the 8-row
# (n_pad = 8) kernel beats the row body; the 16-row kernel (24/2 heads, g = 12) measured slower than
# the row body at every D (its per-row chains and register spills), so 9-32-row units keep the row
# body's replicated placement (the 16 / 32-row kernels stay built and IR-pinned as retired placements)
SWAPS_DIMS = (64, 128, 256)  # head dims the Swaps-AB kernel implements


GATHER_PAGE_MAX = {
    64: 2,
    128: 4,
    256: 4,
}  # per head dim: paged pools of at most this many keys per page take the gather body (measured faster than the Swaps
# body's boxes there; at D = 64 the boxes of 4-key pages are as fast)
GATHER_MIN_UNITS_PER_SM = 0  # under "auto": the fused unit count per SM from which the gather body is selected (0: every batch)
DECODE_BODY_ENV = "FLASHINFER_BI_DECODE_BODY"
DECODE_BODIES = ("auto", "gather", "swaps")
_decode_body: Optional[str] = None


def set_decode_body(mode: Optional[str]) -> Optional[str]:
    """Force the body of the Swaps-path batches planned from here on: ``"gather"`` (the gather body wherever it is implemented),
    ``"swaps"`` (never), ``"auto"`` (the selection rule) or ``None`` (the ``FLASHINFER_BI_DECODE_BODY`` environment variable,
    ``"auto"`` when unset). Read at plan time; a fixed launch keeps the body of its first plan. Returns the previous override.
    A placement: every body computes the class."""
    global _decode_body
    if mode is not None and mode not in DECODE_BODIES:
        raise ValueError(f"decode body {mode!r}: one of {DECODE_BODIES} or None")
    previous, _decode_body = _decode_body, mode
    return previous


@contextlib.contextmanager
def decode_body(mode: Optional[str]):
    """``set_decode_body(mode)`` for the plans made inside the ``with`` block. The override is the process-wide one: blocks
    that overlap in several threads are not isolated from each other."""
    previous = set_decode_body(mode)
    try:
        yield
    finally:
        set_decode_body(previous)


def decode_body_mode() -> str:
    mode = _decode_body or os.environ.get(DECODE_BODY_ENV, "") or "auto"
    if mode not in DECODE_BODIES:
        raise ValueError(f"{DECODE_BODY_ENV}={mode!r}: one of {DECODE_BODIES}")
    return mode


def gather_body_implemented(
    D: int, page: int, ragged: bool, rows_max: int, config: "AttnConfig"
) -> bool:
    """Whether the gather body exists for a batch: a paged pool of small pages (where the TMA boxes of a tile, not the softmax,
    pace a unit) at a head dim it is selected at (``GATHER_PAGE_MAX``), and units the Swaps path takes (at most
    ``SWAPS_MAX_ROWS`` live rows)."""
    return (
        not ragged
        and page <= GATHER_PAGE_MAX.get(D, 0)
        and config.small == "swap"
        and 1 <= rows_max <= SWAPS_MAX_ROWS
    )


def gather_body_selected(
    D: int,
    page: int,
    ragged: bool,
    rows_max: int,
    fused_units: int,
    sm_count: int,
    config: "AttnConfig",
) -> bool:
    """The body of a Swaps-path batch, decided at plan time from its geometry alone (``fused_units``: its unit count with every
    unit fused): the gather body where it is implemented and, under ``"auto"``, the batch has ``GATHER_MIN_UNITS_PER_SM`` units
    per SM (measured faster than the Swaps body's boxes from one unit up, so the threshold is zero)."""
    mode = decode_body_mode()
    if mode == "swaps" or not gather_body_implemented(
        D, page, ragged, rows_max, config
    ):
        return False
    return mode == "gather" or fused_units >= GATHER_MIN_UNITS_PER_SM * sm_count


Q2_MIN_UNITS_PER_SM = {
    64: 4,
    128: 4,
}  # the paired placement halves the unit count: below this many units per SM the lost parallelism outweighs the overlap of the two
# softmax warpgroups, so smaller batches take the one-warpgroup body with the default ring (a placement rule: same bits); per head dim
Q2_DEFAULT_DIMS = (
    64,
)  # head dims whose prefill / ragged default is the paired placement (from Q2_DEFAULT_MIN_GROUP); at D = 128 the placement is implemented (328 KB parts) but measured
# slower than the one-warpgroup body on SM107, so it stays an explicit configuration (AttnConfig(q2=True))
Q2_DEFAULT_MIN_GROUP = {
    64: 4,
}  # the wrappers take the paired placement for prefill and ragged batches whose GQA group reaches this (per head dim); smaller groups take
# the one-warpgroup body, measured as fast or faster there (single-group units pair rarely); an explicit AttnConfig(q2=True) runs the
# placement anywhere it is implemented (same bits)
Q2_RING = {
    64: {True: 4, False: 3},
    128: {True: 3, False: 0},
}  # the paired placement's ring depth per head dim, keyed by "a 328 KB part" (SM107) vs a 228 KB part (SM100 / SM103): the two Q
# tiles and the smem O_m leave room for 4 / 3 slots at D = 64; at D = 128 (two 32 KB Q tiles, a 128 KB O_m, the replicated
# placement's payload dropped) 3 slots on the larger part, which alone fits the placement (0: not available)


def pair_units(desc: list, grid: int = 0) -> list:
    """The paired placement's unit table: rows ``2 u`` (Q tile A) and ``2 u + 1`` (Q tile B) of pair ``u``. Two units pair when they share the
    request, the KV head, the chunk range and the kind (``F_MODE``): consecutive Q tiles of one (request, head, chunk range) in token order; an
    odd one out pairs with an empty B (no rows, empty tile range, no group). Pairs are ordered longest first, in waves of ``grid`` pairs
    of alternating direction (``plan.snake_order``, as ``build_plan`` orders its units; ``grid`` 0 keeps the descending order). A
    placement: every unit's descriptor is unchanged, only its CTA and warpgroup move."""
    from .plan import (
        F_CHUNK_HI,
        F_CHUNK_LO,
        F_GROUP,
        F_KVHEAD,
        F_MODE,
        F_QTOK0,
        F_REQ,
        F_ROWS,
        F_TILE_HI,
        F_TILE_LO,
    )

    buckets: Dict[tuple, List[list]] = {}
    for d in desc:
        buckets.setdefault(
            (d[F_REQ], d[F_KVHEAD], d[F_CHUNK_LO], d[F_CHUNK_HI], d[F_MODE]), []
        ).append(d)
    pairs = []
    for key in buckets:
        units = sorted(buckets[key], key=lambda d: d[F_QTOK0])
        for i in range(0, len(units), 2):
            a = units[i]
            if i + 1 < len(units):
                b = units[i + 1]
            else:
                b = list(a)
                b[F_ROWS] = 0
                b[F_TILE_LO] = b[F_TILE_HI] = a[F_TILE_LO]
                b[F_GROUP] = -1
            pairs.append((a, b))
    pairs.sort(
        key=lambda ab: (
            -max(
                ab[0][F_TILE_HI] - ab[0][F_TILE_LO], ab[1][F_TILE_HI] - ab[1][F_TILE_LO]
            )
        )
    )
    pairs = snake_order(pairs, min(len(pairs), grid))
    return [row for ab in pairs for row in ab]


def swaps_n_pad(plan) -> int:
    """The Swaps-AB kernel's B-operand width for a plan whose units all have <= SWAPS_MAX_ROWS live rows (0 when some unit is wider: the row body)."""
    from .swaps.operands import n_pad_for

    rows = max((d[2] for d in plan.desc), default=0)
    return n_pad_for(rows) if 1 <= rows <= SWAPS_MAX_ROWS else 0


DEFAULT_RING = {
    64: 4,
    128: 4,
    256: 2,
}  # ring depth per head dim: D = 64 and 128 keep 4 (the D = 64 ring-8 candidate of the
# page-16 search was a noise-selected maximum: a same-GPU interleaved A/B found no difference beyond
# the noise), D = 256 has only 2


DEFAULT_RING_LOWBIT = {
    64: 4,
    128: 2,
    256: 2,
}  # the low-bit-KV kernels: the shared memory a deeper ring would take goes to whole-slot stages of raw cache bytes
# (blocks.operands.RAW_STAGING), which keep as many tiles in flight at half the bytes or less


def default_config(D: int = 128, *, kv_fmt: str = "bf16"):
    """The default placement of the class at head dim ``D``: the ring depth of ``DEFAULT_RING`` (4 / 4 / 2 at D = 64 / 128 / 256;
    ``DEFAULT_RING_LOWBIT`` for the low-bit-KV kernels), one softmax warpgroup, the planner's unit kind and fold placement
    (``plan.build_plan``: per head dim). The low-bit-KV classes (every ``kv_fmt`` but ``"bf16"``) take the row body for small
    units too (``small="rep"``: the Swaps-AB body has no
    conversion stage)."""
    assert kv_fmt in KV_FMTS, kv_fmt
    lowbit = kv_fmt != "bf16"
    return AttnConfig(
        (DEFAULT_RING_LOWBIT if lowbit else DEFAULT_RING)[D],
        "auto",
        0,
        1,
        small="rep" if lowbit else "swap",
    )


def _kv_view(
    cache: torch.Tensor, kv_layout: str, Hkv: int, page: int, D: int
) -> torch.Tensor:
    """(D, page, Hkv, num_pages) view of an NHD / HND pool (runtime strides; no copy)."""
    if kv_layout == "NHD":
        return cache.permute(3, 1, 2, 0)
    return cache.permute(3, 2, 1, 0)


def _sf_view(sf: torch.Tensor, kv_layout: str, ragged: bool) -> torch.Tensor:
    """The per-(token, head) scales -- the cache's shape minus the head dim -- as the kernel's ``(page, Hkv, num_pages)``
    tensor (the ragged pool: ``(total_kv, Hkv, 1)``), with the scale tensor's own strides (no copy)."""
    if ragged:
        return (sf if kv_layout == "NHD" else sf.transpose(0, 1)).unsqueeze(-1)
    return sf.permute(1, 2, 0) if kv_layout == "NHD" else sf.permute(2, 1, 0)


def _kv_view_ragged(kv: torch.Tensor, kv_layout: str, Hkv: int, D: int) -> torch.Tensor:
    """The packed K / V of every request -- ``(total_kv, Hkv, D)`` (NHD) or ``(Hkv, total_kv, D)`` (HND) -- as the kernel's
    ``(D, page, Hkv, num_pages)`` pool with ONE page of ``total_kv`` tokens (no copy; the size-1 page dimension gets a 16-byte
    multiple stride, which the kernel's operand contract declares)."""
    if kv_layout == "NHD":
        total = kv.shape[0]
        base = kv.permute(2, 0, 1)
    else:
        total = kv.shape[1]
        base = kv.permute(2, 1, 0)
    return base.as_strided(
        (D, total, Hkv, 1),
        (base.stride(0), base.stride(1), base.stride(2), max(8, total * Hkv * D)),
        base.storage_offset(),
    )


KEY_WORD_BITS = 32  # keys per int32 of a row's key-set words
KEY_TABLE_ROW = (
    DESC_FIELDS  # int32 per table row: a request's words start at a table row
)


def plan_kv_lens(
    kv_indptr: torch.Tensor, kv_last_page_len: torch.Tensor, page: int
) -> List[int]:
    """The planner's KV length per request (``plan.kv_lengths``) from host or device metadata."""
    from .plan import kv_lengths

    return kv_lengths(kv_indptr.cpu().tolist(), kv_last_page_len.cpu().tolist(), page)


@dataclass
class RowVisibility:
    """The row-visibility blocks of a batch, the data behind the unit rows of the descriptor table under a mask mode whose keys
    are data (``plan.F_VIS``): ``words`` (int32, flat) holds one block per request, every block starting at a multiple of
    ``KEY_TABLE_ROW`` words -- ``row_start[b]`` table rows from the start of ``words`` for request ``b`` -- and ``rows`` is the
    total in table rows. What a block holds is the mode's layout (``plan.F_VIS``); a row's data sits at an offset that depends on
    its request's lengths and its token index alone."""

    words: torch.Tensor
    row_start: List[int]
    rows: int


def append_row_visibility(
    desc: torch.Tensor, vis: RowVisibility, has_units: bool = True
) -> torch.Tensor:
    """The kernels' descriptor argument under a mask mode whose keys are data: the unit rows ``desc`` followed by the requests'
    row-visibility blocks (one int32 tensor of plan constants; ``DESC_FIELDS`` int32 per table row), with every unit's ``F_VIS`` set
    to the table row at which its request's block starts. One layout rule for every such mode."""
    n_rows = desc.shape[0]
    if n_rows + vis.rows >= 2**31:
        raise ValueError(
            "the row-visibility data of this batch exceeds the descriptor table's int32 row index"
        )
    if has_units:
        starts = torch.tensor(vis.row_start, dtype=torch.int64, device=desc.device)
        desc[:, F_VIS] = (n_rows + starts[desc[:, F_REQ].long()]).to(torch.int32)
    return torch.cat(
        [desc.reshape(-1), vis.words.to(device=desc.device, dtype=torch.int32)]
    ).reshape(-1, DESC_FIELDS)


def _host_ranges(ranges: Optional[torch.Tensor], total_q: int):
    """The ranged class's per-token ranges as a host int32 array of pairs ``(a, b)`` (the keys ``[a, b)``; ``a == b``: none), one
    per packed query token; ``None`` for the other mask modes."""
    if ranges is None:
        return None
    if ranges.dim() != 2 or ranges.shape[1] != 2 or ranges.shape[0] != total_q:
        raise ValueError(
            f"ranges of shape {tuple(ranges.shape)}: one (a, b) pair per packed query token is ({total_q}, 2)"
        )
    if ranges.is_floating_point() or ranges.is_complex() or ranges.dtype == torch.bool:
        raise ValueError(
            f"ranges of dtype {ranges.dtype}: the (a, b) pairs are integer key indices"
        )
    host = ranges.to("cpu").to(torch.int64)
    if bool(
        ((host[:, 0] < 0) | (host[:, 0] > host[:, 1]) | (host[:, 1] >= 2**31)).any()
    ):
        raise ValueError("ranges must satisfy 0 <= a <= b < 2^31 per token")
    return host.to(torch.int32).contiguous().numpy()


def pack_key_ranges(ranges, qo_indptr: List[int]) -> RowVisibility:
    """The ``key_ranges`` mode's row-visibility blocks from the host ranges of ``_host_ranges`` (one ``(a, b)`` pair per packed
    query token): per request its tokens' pairs in token order, ``RANGE_ROW_TOKENS`` pairs per table row, every request from a
    table row (zero-padded). A token's pair sits at an offset given by its request's block and its token index alone."""
    import numpy as np

    qo = np.asarray(qo_indptr, dtype=np.int64)
    q_lens = np.maximum(qo[1:] - qo[:-1], 0)
    blk_rows = -(-q_lens // RANGE_ROW_TOKENS)
    row_start = np.concatenate(([0], np.cumsum(blk_rows)))
    rows = int(row_start[-1])
    words = np.zeros((rows * RANGE_ROW_TOKENS, 2), dtype=np.int32)
    total_q = int(q_lens.sum())
    if total_q:
        slot = np.repeat(
            row_start[:-1] * RANGE_ROW_TOKENS - qo[:-1], q_lens
        ) + np.arange(qo[0], qo[0] + total_q)
        words[slot] = ranges[qo[0] : qo[0] + total_q]
    return RowVisibility(
        torch.from_numpy(words.reshape(-1)), row_start[:-1].tolist(), rows
    )


@dataclass
class KeySets(RowVisibility):
    """The key sets of a batch in the kernels' layout (the ``key_set`` mode's row-visibility blocks): ``words`` holds, per request
    with query tokens, its rows in token order, each row ``ceil(kv_len / 128) * 4`` int32 -- bit ``k % 32`` of word ``k // 32`` is
    key ``k`` of the row, bits past ``kv_len`` zero. ``q_lens`` / ``kv_lens`` are what the words were packed for (``check``). ``tile_first`` / ``tile_last``: per query
    token of the batch (packed order), the first and the last 128-key tile holding a visible key of the token (``first > last``
    for a token without one) -- the summary the planner trims a row block's tile range with (``None``: every block walks its
    request's whole key range; the same bits either way). ``key_first``: per query token its first visible key (``kv_len`` for a
    token without one), the summary the planner gives a row block's units their ``plan.F_KEY_LO`` with: the V rows below it are
    zeroed (``None``: 0, no row zeroed; the same bits either way when the pool holds finite values there)."""

    q_lens: List[int] = field(default_factory=list)
    kv_lens: List[int] = field(default_factory=list)
    tile_first: Optional[List[int]] = None
    tile_last: Optional[List[int]] = None
    key_first: Optional[List[int]] = None

    def check(self, qo_indptr: List[int], kv_lens: List[int]) -> None:
        q_lens = [qo_indptr[i + 1] - qo_indptr[i] for i in range(len(qo_indptr) - 1)]
        if q_lens != self.q_lens or [
            kl for ql, kl in zip(q_lens, kv_lens, strict=True) if ql
        ] != [kl for ql, kl in zip(self.q_lens, self.kv_lens, strict=True) if ql]:
            raise ValueError(
                "the key sets were packed for other query / KV lengths than the plan's"
            )


def pack_key_sets(
    q_lens: List[int],
    kv_lens: List[int],
    custom_mask: Optional[torch.Tensor] = None,
    packed_custom_mask: Optional[torch.Tensor] = None,
    window_left: int = -1,
) -> KeySets:
    """The rows' key sets from FlashInfer's custom-mask inputs, with the regular wrappers' semantics: ``custom_mask`` is the flat
    concatenation of every request's ``(q_len, kv_len)`` mask, row-major, nonzero = visible, key index absolute in the request, one
    mask for all heads; ``packed_custom_mask`` (which wins when both are given) is the same bits packed little-endian with every
    request's bits starting at a byte (``flashinfer.quantization.segment_packbits(..., bitorder="little")``; for one request,
    ``packbits(..., bitorder="little")``). The mask replaces the causal mask; ``window_left >= 0`` is ANDed in as the regular
    kernels do: token ``i`` keeps key ``k`` only when ``k >= kv_len - q_len + i - window_left``. Integer work on the masks'
    device, one request at a time: a row's words are a function of that row's mask bits, its request's lengths and the window."""
    assert len(q_lens) == len(kv_lens)
    src = packed_custom_mask if packed_custom_mask is not None else custom_mask
    assert src is not None
    src = src.reshape(-1)
    bits_per_req = [ql * kl for ql, kl in zip(q_lens, kv_lens, strict=True)]
    if packed_custom_mask is not None:
        want = sum((n + 7) // 8 for n in bits_per_req)
        if src.dtype != torch.uint8 or src.numel() != want:
            raise ValueError(
                f"packed_custom_mask: {src.numel()} {src.dtype} elements; the batch's masks pack into {want} uint8 "
                "(every request's q_len * kv_len bits from a byte boundary, little-endian)"
            )
    elif src.numel() != sum(bits_per_req):
        raise ValueError(
            f"custom_mask: {src.numel()} elements; the batch's masks have sum(q_len * kv_len) = {sum(bits_per_req)}"
        )
    dev = src.device
    weights = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8, device=dev)
    shifts = torch.arange(8, dtype=torch.uint8, device=dev)
    parts: List[torch.Tensor] = []
    spans: List[torch.Tensor] = []

    def no_key_spans(ql: int) -> torch.Tensor:
        # the summary has one entry per packed query token: a request without keys has no words, and its tokens the
        # span of a token without a visible key (first > last)
        return torch.tensor(
            [[0] * ql, [-1] * ql, [0] * ql], dtype=torch.int64, device=dev
        )

    row_start: List[int] = []
    rows = 0
    off = 0
    for ql, kl, nbits in zip(q_lens, kv_lens, bits_per_req, strict=True):
        row_start.append(rows)
        if packed_custom_mask is not None:
            nbytes = (nbits + 7) // 8
            seg = src[off : off + nbytes]
            off += nbytes
            if nbits == 0:
                spans.append(no_key_spans(ql))
                continue
            bits = ((seg[:, None] >> shifts) & 1).reshape(-1)[:nbits].to(torch.bool)
        else:
            seg = src[off : off + nbits]
            off += nbits
            if nbits == 0:
                spans.append(no_key_spans(ql))
                continue
            bits = seg.to(torch.bool)
        bits = bits.reshape(ql, kl)
        if window_left >= 0:
            pos = (kl - ql) + torch.arange(ql, device=dev)[:, None]
            bits = bits & (torch.arange(kl, device=dev)[None, :] >= pos - window_left)
        row_bits = (
            -(-kl // TILE_KEYS) * TILE_KEYS
        )  # whole tiles: the kernel reads a row's bits tile by tile
        padded = torch.zeros(ql, row_bits, dtype=torch.uint8, device=dev)
        padded[:, :kl] = bits
        packed = (padded.view(ql, row_bits // 8, 8) * weights).sum(
            -1, dtype=torch.uint8
        )
        # the planner's summary: the first and the last tile with a visible key per token (first > last without one), and
        # the first visible key (argmax gives the first maximal key; 0 for a token without one, set to kv_len below)
        n_tiles = row_bits // TILE_KEYS
        tile_any = padded.view(ql, n_tiles, TILE_KEYS).amax(-1) > 0
        idx = torch.arange(n_tiles, device=dev)
        spans.append(
            torch.stack(
                [
                    torch.where(tile_any, idx, n_tiles).amin(-1),
                    torch.where(tile_any, idx, -1).amax(-1),
                    padded.argmax(-1),
                ]
            )
        )
        n_words = ql * (row_bits // KEY_WORD_BITS)
        seg_rows = -(-n_words // KEY_TABLE_ROW)
        words = torch.zeros(seg_rows * KEY_TABLE_ROW, dtype=torch.int32, device=dev)
        words.view(torch.uint8)[: n_words * 4] = packed.reshape(-1)
        parts.append(words)
        rows += seg_rows
    if not parts:
        parts.append(torch.zeros(0, dtype=torch.int32, device=dev))
    # one readback for the whole batch; a token without a visible key (first > last) gets kv_len as its first key
    summary = (
        torch.cat(spans, dim=1).cpu().numpy() if spans else np.zeros((3, 0), np.int64)
    )
    summary[2] = np.where(
        summary[0] > summary[1],
        np.repeat(np.asarray(kv_lens, np.int64), q_lens),
        summary[2],
    )
    first, last, key_first = summary.tolist()
    return KeySets(
        torch.cat(parts),
        row_start,
        rows,
        list(q_lens),
        list(kv_lens),
        first,
        last,
        key_first,
    )


KEY_ROW_BYTES = 4 * KEY_TABLE_ROW  # bytes per table row of the key-set words
# eight key bytes (0 / 1, one per key, as a little-endian int64) times this constant hold their eight bits, key 0 lowest, in
# the top byte: byte i sits at bit 8 i, the constant's bit 56 - 7 j moves it to bit 8 i + 56 - 7 j, which is bit 56 + i for
# j == i and, for every other pair, a distinct bit below 56 or past 63 -- so no two terms meet and nothing carries
_KEY_BYTE_PACK = 0x0102040810204080


def key_set_layout(q_lens, kv_lens) -> tuple:
    """Where the key-set words of a batch sit (``KeySets``' layout, a function of the lengths alone): per request the int32
    words of one row (``4 * ceil(kv_len / 128)``), its table rows (``ceil(q_len * words / 16)``; none without query tokens
    or keys), the table row its block starts at, and the batch's total in table rows."""
    q = np.asarray(q_lens, dtype=np.int64)
    k = np.asarray(kv_lens, dtype=np.int64)
    words = (TILE_KEYS // KEY_WORD_BITS) * -(-k // TILE_KEYS)
    rows = -(-(q * words) // KEY_TABLE_ROW)
    return words, rows, np.cumsum(rows) - rows, int(rows.sum())


_NO_KEY = 1 << 62  # above every key: a row tile without a visible key


def _unit_first_keys(
    bits: torch.Tensor,
    q_lens,
    kv_lens,
    words: np.ndarray,
    rows: np.ndarray,
    unit_tiles: np.ndarray,
    tokens_per_tile: int,
    non_blocking: bool,
) -> torch.Tensor:
    """``prepare_key_words``' ``key_lo``, from ``bits``, the batch's byte-per-key block before the pack (one byte per key, a
    row's 128-key tiles in order, a request's rows in token order from its table row, zero elsewhere). Every 128 bytes of the
    block are one 128-key tile of one row (rows are whole tiles, a request starts at a multiple of 512 bytes), so one pass
    gives each such row tile its first visible key; a min per Q tile follows, starting from the request's ``kv_len`` (what a
    Q tile without a visible key keeps, as in ``build_plan``) -- a Q tile's rows are a run of row tiles that starts at its first
    row (a request's padding, zero, joins the run of its last Q tile). The runs are functions of the lengths, sent with the
    units' Q tiles in one copy from page-locked memory: queued work, nothing read back."""
    dev = bits.device
    q = np.asarray(q_lens, dtype=np.int64)
    k = np.asarray(kv_lens, dtype=np.int64)
    tiles = words // (TILE_KEYS // KEY_WORD_BITS)  # 128-key tiles per row
    n_qt = -(-q // tokens_per_tile)  # Q tiles per request
    total = int(n_qt.sum())
    req = np.repeat(np.arange(q.size), n_qt)
    tok0 = (np.arange(total) - (np.cumsum(n_qt) - n_qt)[req]) * tokens_per_tile
    # per Q tile: the row tile its run starts at (row tiles per table row: 8 * KEY_ROW_BYTES / TILE_KEYS) and its tiles per row
    start = (8 * KEY_ROW_BYTES // TILE_KEYS * (np.cumsum(rows) - rows))[req]
    start += tok0 * tiles[req]
    host = torch.from_numpy(
        np.concatenate(
            [
                start[1:],
                np.stack([start, tiles[req]], axis=1).reshape(-1),
                k[req],
                np.asarray(unit_tiles, dtype=np.int64),
            ]
        )
    )
    if dev.type == "cuda":
        host = host.pin_memory()
    later, runs, lo, unit = host.to(dev, non_blocking=non_blocking).split(
        [total - 1, 2 * total, total, len(unit_tiles)]
    )
    n = bits.numel() // TILE_KEYS
    i = torch.arange(n, device=dev)
    run = torch.searchsorted(later, i, right=True)  # the Q tile of every row tile
    run_start, run_tiles = runs.view(total, 2).index_select(0, run).unbind(1)
    t = i.sub_(run_start).remainder_(run_tiles)  # the row tile's index in its row
    # every row tile's first visible key (max gives the first maximal byte), _NO_KEY for a tile without one
    has, key = bits.view(n, TILE_KEYS).max(-1)
    key.add_(t, alpha=TILE_KEYS).masked_fill_(has == 0, _NO_KEY)
    return lo.scatter_reduce_(0, run, key, "amin").index_select(0, unit)


def prepare_key_words(
    custom_mask: torch.Tensor,
    q_lens,
    kv_lens,
    device: torch.device,
    window_left: int = -1,
    scratch: Optional[torch.Tensor] = None,
    non_blocking: bool = True,
    *,
    unit_tiles: Optional[np.ndarray] = None,
    tokens_per_tile: int = 0,
) -> tuple:
    """``pack_key_sets``' words of a flat ``custom_mask`` in the layout of ``key_set_layout``, packed on ``device`` into a
    scratch that no launch reads, with work that is queued and never read back: one strided copy per request into a zeroed
    byte-per-key block (the padding and the masked keys stay zero; the window is ANDed in as ``pack_key_sets`` does), then
    the eight key bytes of every output byte packed in place. Returns ``(scratch, packed, key_lo)``: the scratch used
    (``scratch`` when it is on ``device`` and holds ``512 * rows`` bytes, else a new one), the words as an int64 tensor of
    one byte value per element (``None`` for a batch without words), ready for one copy into the table a launch reads
    (``pack_key_words``), and ``key_lo`` (below). Everything that can fail -- the scratch allocation, the mask's transfer --
    happens here, before that table is touched. The caller has checked the mask's element count against the lengths; a
    host mask is moved with ``non_blocking`` (a page-locked host mask is then read when the copy runs, as with every
    non-blocking plan input).
    ``unit_tiles`` (with ``tokens_per_tile``, the query tokens of a Q tile): per row of the unit table a fixed launch is
    about to read, the Q tile of its rows, as an index into the batch's Q tiles in the planner's order (request, first token;
    ``ceil(q_len / tokens_per_tile)`` per request). ``key_lo`` is then, per such row, int64 on ``device``, that Q tile's
    first visible key -- the smallest first visible key of its tokens, ``kv_len`` for a tile without one: the eager plan's
    ``plan.F_KEY_LO`` (``build_plan``'s ``key_first``) --, taken from the byte-per-key block before the pack overwrites it
    (``_unit_first_keys``); ``None`` without ``unit_tiles`` or words."""
    words, rows, row_start, need_rows = key_set_layout(q_lens, kv_lens)
    n_bytes = KEY_ROW_BYTES * need_rows
    dev = torch.device(device)
    if scratch is None or scratch.numel() < 8 * n_bytes or scratch.device != dev:
        scratch = torch.empty(max(8 * n_bytes, 8), dtype=torch.uint8, device=dev)
    if n_bytes == 0:
        return scratch, None, None
    bits = scratch[: 8 * n_bytes]
    bits.zero_()
    mask = custom_mask.reshape(-1)
    if mask.device != dev:
        mask = mask.to(dev, non_blocking=non_blocking)
    if mask.dtype != torch.bool:
        mask = mask != 0
    off = 0
    for b, (ql, kl) in enumerate(zip(q_lens, kv_lens, strict=True)):
        ql, kl = int(ql), int(kl)
        n = ql * kl
        if n == 0:
            continue
        row_bits = KEY_WORD_BITS * int(words[b])
        start = 8 * KEY_ROW_BYTES * int(row_start[b])
        dst = bits[start : start + ql * row_bits].view(ql, row_bits)[:, :kl]
        dst.copy_(mask[off : off + n].view(ql, kl))
        off += n
        if window_left >= 0:
            pos = (kl - ql) + torch.arange(ql, device=dev)[:, None]
            dst.mul_(torch.arange(kl, device=dev)[None, :] >= pos - window_left)
    key_lo = None
    if unit_tiles is not None:
        assert tokens_per_tile > 0, tokens_per_tile
        key_lo = _unit_first_keys(
            bits,
            q_lens,
            kv_lens,
            words,
            rows,
            unit_tiles,
            tokens_per_tile,
            non_blocking,
        )
    packed = bits.view(torch.int64)
    packed.mul_(_KEY_BYTE_PACK)
    packed.bitwise_right_shift_(56)
    packed.bitwise_and_(255)
    return scratch, packed, key_lo


def pack_key_words(
    custom_mask: torch.Tensor,
    q_lens,
    kv_lens,
    out: torch.Tensor,
    window_left: int = -1,
    scratch: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``prepare_key_words`` and the copy of its words into ``out`` (uint8, at least ``64 * rows`` bytes, on the device the
    words are packed on); returns the scratch used."""
    scratch, packed, _ = prepare_key_words(
        custom_mask, q_lens, kv_lens, out.device, window_left, scratch
    )
    if packed is not None:
        out[: packed.numel()].copy_(packed)
    return scratch


class KeyTableTooSmall(ValueError):
    """The caller's mask buffer cannot hold this batch's key bits behind the wrapper's unit rows; ``needed`` is the byte
    count of the batch-invariant layout."""

    def __init__(self, needed: int, given: int):
        super().__init__(
            f"The custom mask of this batch needs {needed} bytes of custom_mask_buf in the batch-invariant layout (each "
            f"row's key bits padded to 128 keys, each request to 64 bytes, from a 64-byte boundary); the buffer holds "
            f"{given}."
        )
        self.needed = needed


class WorkspaceTooSmall(RuntimeError):
    """The caller's workspace cannot hold the split-KV partials of this batch; ``needed`` is the byte count."""

    def __init__(self, needed: int, given: int):
        super().__init__(
            f"workspace of {given} bytes; the split partials of this batch need {needed}"
        )
        self.needed = needed


FIXUP_BLOCKS_PER_SM = 8  # the fixup launch of a prefill wrapper's fixed launch: about this many blocks per SM
GRAPH_UNIT_WAVES = 32  # the unit capacity of a fixed launch is at least this many units per SM: room for the split kind of
# the batches that leave the machine underfilled (the planner splits those into one unit per 512-key chunk), bounded so
# that the tables stay small; a plan beyond it keeps its units fused


def plan_counts(plan, walk: int) -> List[int]:
    """The counts table of a plan under a fixed launch (``plan.COUNT_FIELDS`` int32): what its kernels read at entry in place
    of launch arguments; ``walk`` CTAs of the launch grid walk the units."""
    counts = [0] * COUNT_FIELDS
    counts[N_UNITS] = plan.num_units if plan.num_launch is None else plan.num_launch
    counts[N_GROUPS] = plan.num_groups
    counts[N_FIXUP_GROUPS] = plan.num_fixup_groups
    counts[N_WALK] = walk
    return counts


class FixedLaunch:
    """The launch of a decode wrapper under ``use_cuda_graph=True``: everything a captured ``run()`` bakes into the graph is
    fixed here, once, from the frozen query geometry (batch size, query tokens per request, heads, head dim, page size) and the
    SM count -- the kernel (the Swaps body or the row body, by the live rows per unit), the launch grid (one CTA per SM; a
    plan's own grid is the count of them that walk units, read from the counts table), the fixup launch and the addresses of
    the tables the kernels read. ``fill`` writes a new plan into those tables, so a replay follows the last plan. Capacities: ``unit_cap`` units (the fused plan's count, which depends on the query geometry alone, or
    ``GRAPH_UNIT_WAVES`` units per SM if that is more), ``group_cap`` split groups (one per fused unit at most) and
    ``fixup_cap`` of them for the fixup kernel (each costs at least one unit of the budget); the partials take the whole float
    workspace. ``unit_cap`` overrides the unit capacity (never below the fused plan's count). The planner keeps every plan
    within them by fusing (``plan.budget_unit_kinds``): a placement, as is all of this.

    ``kv_fmt``: the KV cache format of the launch's kernels (``spec.KV_FMTS``), one for the wrapper's lifetime like the mask
    mode. A low-bit-KV launch is the row body's for every geometry (its configuration is ``default_config(D, kv_fmt)``: no
    Swaps body, no pairing), with the conversion stage inside the kernel: the grid, the tables and the capacities are those of
    a bf16 launch on the row body."""

    def __init__(
        self,
        batch: int,
        q_len_per_req: Optional[int],
        Hq: int,
        Hkv: int,
        D: int,
        page: int,
        config: "AttnConfig",
        workspace: torch.Tensor,
        device: torch.device,
        sm_count: Optional[int] = None,
        unit_cap: Optional[int] = None,
        max_rows: Optional[int] = None,
        kv_indptr: Optional[torch.Tensor] = None,
        *,
        mask_mode: str,
        key_buffer: Optional[torch.Tensor] = None,
        kv_fmt: str = "bf16",
    ):
        from .blocks.operands import om_scratch_blocks
        from .fixup import MAX_GRID_Y, THREADS, wide_vec
        from .swaps.operands import n_pad_for

        check_supported(D, Hq, Hkv, page)
        decode = q_len_per_req is not None
        assert kv_fmt in KV_FMTS, kv_fmt
        assert config.well_formed(D, lowbit=kv_fmt != "bf16") and not (
            decode and config.q2
        ), (config, kv_fmt)
        self.kv_fmt = kv_fmt
        assert decode or max_rows is not None
        device = torch.device(device)
        sm = sm_count if sm_count is not None else device_sm_count(device)
        g = Hq // Hkv
        tpt = 128 // g
        self.batch = int(batch)
        self.q_len_per_req = int(q_len_per_req) if decode else None
        # the packed query rows a plan may hold; a decode wrapper's requests without keys are null requests
        self.max_rows = self.batch * self.q_len_per_req if decode else int(max_rows)
        self.null_requests = decode
        # the mask mode of the launch's kernels (the body, the fixup): one for the wrapper's lifetime, with no default here
        assert mask_mode in (MASK_CAUSAL, MASK_NON_CAUSAL, MASK_KEY_SET), (
            f"a fixed launch runs the causal, the non-causal and the key_set mode, not {mask_mode!r}"
        )
        assert (mask_mode == MASK_KEY_SET) == (key_buffer is not None), (
            "the key_set mode's launch is built over the caller's mask buffer, the other modes' without one"
        )
        assert mask_mode != MASK_KEY_SET or not decode, (
            "the decode wrapper has no mask argument"
        )
        assert mask_mode != MASK_KEY_SET or kv_fmt == "bf16", (
            "the key_set mode's kernels are bf16-KV kernels"
        )
        self.mask_mode = mask_mode
        self.heads, self.D, self.page, self.config = (
            (int(Hq), int(Hkv)),
            D,
            page,
            config,
        )
        self.sm_count = sm
        if decode:
            # every plan has the same Q tiles
            fused_units = self.batch * Hkv * -(-self.q_len_per_req // tpt)
            self.rows_max = min(tpt, self.q_len_per_req) * g
        else:
            # the Q tiles of any split of max_rows tokens over the request slots: every request rounds up at most once
            tiles = -(-self.max_rows // tpt) + self.batch - 1 if self.max_rows else 0
            fused_units = Hkv * tiles
            self.rows_max = min(tpt, self.max_rows) * g
        self.unit_cap = max(
            1, fused_units, GRAPH_UNIT_WAVES * sm if unit_cap is None else unit_cap
        )
        self.group_cap = max(1, fused_units)
        swaps = decode and config.small == "swap" and D in SWAPS_DIMS
        # the body is one for the wrapper's lifetime: the Swaps body when every unit of every plan has at most
        # SWAPS_MAX_ROWS live rows (a decode geometry), the row body otherwise -- and always for prefill, whose plans differ
        self.n_pad = (
            n_pad_for(self.rows_max)
            if swaps and 1 <= self.rows_max <= SWAPS_MAX_ROWS
            else 0
        )
        # the body of the Swaps path: one for the wrapper's lifetime, like the kernel
        self.body = "row"
        if self.n_pad:
            self.body = (
                "gather"
                if gather_body_selected(
                    D, page, False, self.rows_max, fused_units, sm, config
                )
                else "swaps"
            )
        self.grid = max(1, min(config.grid or sm, self.unit_cap))
        rows_per_block = THREADS // (D // wide_vec(D))
        # a fixup group is one tile split into at least two units, and the tiles a plan holds vary (a decode slot without
        # keys, a prefill slot without rows): at most one group per tile and at most half the unit capacity
        self.fixup_cap = min(fused_units, self.unit_cap // 2)
        if decode:
            self.fixup_grid_y = min(self.fixup_cap, MAX_GRID_Y)
        else:
            # the launch is bounded too (the blocks stride over the groups beyond grid.y): a prefill group has up to 128 rows
            row_blocks = max(1, -(-self.rows_max // rows_per_block))
            self.fixup_grid_y = min(
                self.fixup_cap, max(1, FIXUP_BLOCKS_PER_SM * sm // row_blocks)
            )
        # the split partials: the whole workspace, as rows of ws_row(D) fp32
        floats = workspace.numel() * workspace.element_size() // 4
        self.row_budget = floats // ws_row(D)
        if self.row_budget:
            self.ws = (
                workspace.view(torch.uint8)
                .reshape(-1)[: floats * 4]
                .view(torch.float32)
            )
        else:
            self.ws = torch.empty(ws_row(D), dtype=torch.float32, device=device)
        scr = 1
        if not self.n_pad and om_scratch_blocks(D):
            scr = self.grid * om_scratch_blocks(D) * 128 * D
        self.scratch = torch.empty(scr, dtype=torch.float32, device=device)
        # one int32 block: counts | descriptors | groups | fixup groups, refreshed from a page-locked staging block
        self._sections = (
            COUNT_FIELDS,
            self.unit_cap * DESC_FIELDS * (2 if config.q2 else 1),
            self.group_cap * GROUP_FIELDS,
            max(1, self.fixup_cap) * GROUP_FIELDS,
        )
        self.table = torch.zeros(sum(self._sections), dtype=torch.int32, device=device)
        self.counts, desc, groups, fixup_groups = self._views(self.table)
        self.desc = desc.view(-1, DESC_FIELDS)
        # the key_set mode: the masks' key bits live in the caller's mask buffer, whose size is the capacity -- a table of
        # ``key_rows_cap`` rows of 16 int32 that the kernels read in the sink operand's place (``blocks/compile.py``), a
        # request's block ``F_VIS`` rows from its start, in the eager plan's layout (``KeySets``)
        self.key_table: Optional[torch.Tensor] = None
        self.key_words: Optional[torch.Tensor] = None
        self.key_rows_cap = 0
        self._key_scratch: Optional[torch.Tensor] = None
        if key_buffer is not None:
            skip = -key_buffer.data_ptr() % KEY_ROW_BYTES
            rows = max(0, key_buffer.numel() - skip) // KEY_ROW_BYTES
            if rows == 0:
                raise KeyTableTooSmall(KEY_ROW_BYTES, key_buffer.numel())
            self.key_words = key_buffer[skip : skip + rows * KEY_ROW_BYTES]
            self.key_table = self.key_words.view(torch.int32).view(rows, DESC_FIELDS)
            self.key_rows_cap = rows
        self.groups = groups.view(self.group_cap, GROUP_FIELDS)
        self.fixup_groups = fixup_groups.view(-1, GROUP_FIELDS)
        self.fold_counters = torch.zeros(
            self.group_cap, dtype=torch.int32, device=device
        )
        self.lse_unused = torch.empty(1, dtype=torch.float32, device=device)
        # the kv_indptr every plan of the launch runs with (the row body reads it; the Swaps body takes the page ranges from
        # the descriptors): the caller's persistent buffer, which the caller refreshes, or the launch's own, refreshed by
        # plan_attention
        self.owns_kv_indptr = kv_indptr is None
        self.kv_indptr = (
            torch.zeros(self.batch + 1, dtype=torch.int32, device=device)
            if kv_indptr is None
            else kv_indptr
        )
        assert (
            self.kv_indptr.dtype == torch.int32
            and self.kv_indptr.numel() == self.batch + 1
            and self.kv_indptr.is_contiguous()
        )
        # two staging blocks in turn: a block is rewritten only after the copy that last read it has run
        self._stage = [
            torch.zeros(sum(self._sections), dtype=torch.int32, pin_memory=True)
            for _ in range(2)
        ]
        self._stage_views = [
            np.split(block.numpy(), np.cumsum(self._sections)[:-1])
            for block in self._stage
        ]
        self._staged = [[0, 0, 0], [0, 0, 0]]  # live ints per section of each block
        self._on_device = [0, 0, 0]  # live ints per section of the device tables
        # the plan in the tables: the next one of the same shape rewrites its KV lengths
        self.last_plan: Optional[ArrayPlan] = None
        self._copied: List[Optional[torch.cuda.Event]] = [None, None]
        self._turn = 0

    @property
    def causal(self) -> bool:
        """The callers' spelling of the launch's mode: ``False`` exactly for the non-causal class."""
        return self.mask_mode != MASK_NON_CAUSAL

    def _views(self, block: torch.Tensor) -> tuple:
        return torch.split(block, self._sections)

    def matches(self, batch, Hq, Hkv, D, page) -> bool:
        return (self.batch, self.heads, self.D, self.page) == (
            int(batch),
            (int(Hq), int(Hkv)),
            int(D),
            int(page),
        )

    def launch_units(self, plan) -> tuple:
        """The unit table ``fill`` writes for ``plan`` (a ``plan.ArrayPlan``) and the CTAs that walk it: the plan's units, or
        under the paired placement the pair table -- real pairs when the batch has the units for it (the eager rule,
        ``Q2_MIN_UNITS_PER_SM``), else every unit alone in its pair --, built once and kept on the plan."""
        units = plan.desc_array
        walk = self.config.grid or plan.grid or min(plan.num_units, self.sm_count)
        if self.config.q2 and plan.launch_array is None:
            if plan.num_units >= Q2_MIN_UNITS_PER_SM[self.D] * self.sm_count:
                plan.launch_array = pair_units_array(units, self.sm_count)
                walk = self.config.grid or min(
                    plan.launch_array.shape[0] // 2, self.sm_count
                )
            else:
                plan.launch_array = lone_units_array(units)
            plan.num_launch, plan.walk = plan.launch_array.shape[0] // 2, walk
        if self.config.q2:
            units, walk = plan.launch_array, plan.walk
        return units, walk

    def fill(self, plan, non_blocking: bool = True) -> None:
        """Write ``plan``'s tables (a ``plan.ArrayPlan``) over the fixed ones; beyond the plan's counts the device tables hold
        null units and groups. Under the paired placement the unit table is the pair table (``launch_units``), so the kernel
        is the paired one for every plan."""
        assert (
            plan.num_units <= self.unit_cap
            and plan.num_groups <= self.group_cap
            and plan.num_fixup_groups <= self.fixup_cap
            and plan.ws_rows <= self.row_budget
        ), "the plan exceeds the fixed launch's capacity"
        units, walk = self.launch_units(plan)
        i = self._turn
        self._turn = 1 - i
        ev = self._copied[i]
        if ev is not None and not ev.query():
            ev.synchronize()
        count = plan.num_units if plan.num_launch is None else plan.num_launch
        walk = max(1, min(walk, self.grid))
        # the row body walks its units on the whole launch grid: its plans have no grid of their own
        assert self.n_pad or walk == max(1, min(count, self.grid)), (walk, self.grid)
        counts, *sections = self._stage_views[i]
        counts[:] = plan_counts(plan, walk)
        extents = []
        for k, (section, rows) in enumerate(
            zip(
                sections,
                (units, plan.groups_array, plan.fixup_array),
                strict=True,
            )
        ):
            live = rows.size
            section[:live] = rows.reshape(-1)
            if self._staged[i][k] > live:
                section[live : self._staged[i][k]] = 0
            self._staged[i][k] = live
            # what the device copy must cover: the plan's entries and the entries of the last plan they do not overwrite
            extents.append(max(live, self._on_device[k]))
            self._on_device[k] = live
        with torch.cuda.device(self.table.device):
            # the counts and the descriptors are adjacent: one copy; the group tables only when they hold entries
            spans = (
                (0, COUNT_FIELDS + extents[0]),
                (COUNT_FIELDS + self._sections[1], extents[1]),
                (COUNT_FIELDS + self._sections[1] + self._sections[2], extents[2]),
            )
            for start, n in spans:
                if n:
                    self.table[start : start + n].copy_(
                        self._stage[i][start : start + n], non_blocking=non_blocking
                    )
            if ev is None:
                ev = self._copied[i] = torch.cuda.Event()
            ev.record()


_UNUSED_OPERAND: Dict[torch.device, torch.Tensor] = {}


def unused_operand(device: torch.device) -> torch.Tensor:
    """The one-element fp32 tensor a launch passes for the LSE operand it does not write (``lse_mode`` 0: every LSE store is
    under ``lse_mode > 0``) and the sink operand it does not read (a kernel without the sink step has no sink load): one per
    device, kept for the process. Inside a CUDA-graph capture an uncached tensor is returned instead (it would come from
    the graph's private pool)."""
    device = _resolve_device(device)
    t = _UNUSED_OPERAND.get(device)
    if t is None:
        t = torch.empty(1, dtype=torch.float32, device=device)
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return t
        t = _UNUSED_OPERAND.setdefault(device, t)
    return t


class _Planned:
    def __init__(
        self,
        plan,
        desc: torch.Tensor,
        groups: torch.Tensor,
        ws: torch.Tensor,
        scratch: Optional[torch.Tensor] = None,
        fixup_groups: Optional[torch.Tensor] = None,
        fold_counters: Optional[torch.Tensor] = None,
        counts: Optional[torch.Tensor] = None,
        fixed: Optional[FixedLaunch] = None,
    ):
        self.plan, self.desc, self.groups, self.ws = plan, desc, groups, ws
        self.counts = counts  # the counts table of a fixed launch (plan.COUNT_FIELDS)
        self.fixed = fixed  # the fixed launch this plan was written into (a wrapper under use_cuda_graph)
        self.scratch = scratch  # the per-CTA O_m scratch (D = 256)
        # the caller's workspace tensor the partials live in (set by plan_attention)
        self.workspace: Optional[torch.Tensor] = None
        # the packed rows of the requests without keys of a decode plan (None: no such request)
        self.null_rows: Optional[torch.Tensor] = None
        self.ragged = False  # the packed-token KV layout (set by plan_attention)
        # the unit body the plan was made for: "gather", "swaps" or "row" (set by plan_attention; a fixed launch's is its own)
        self.body: str = fixed.body if fixed is not None else "row"
        # what the descriptor table was built for; run_attention refuses anything else (the table holds one unit per KV head
        # and per Q tile, the configuration decides pairing and the unit body)
        self.heads: Optional[tuple] = None  # (Hq, Hkv)
        self.total_q: Optional[int] = None
        self.window_left: Optional[int] = None
        self.config: Optional[AttnConfig] = None
        self.page: Optional[int] = None
        self.kv_fmt: str = (
            "bf16"  # the KV cache format the plan's configuration was checked for
        )
        # the plan's kv_indptr (int32 on the device): the page-table offsets the descriptor table holds; the kernels run with it
        self.kv_indptr: Optional[torch.Tensor] = None
        # what a row sees (spec.MASK_MODES): the mode the table was built for, a class dimension (the kernels are compiled per
        # mode); under a mode whose keys are data the table continues with the requests' row-visibility blocks
        self.mask_mode = MASK_CAUSAL
        self.fixup_groups = (
            fixup_groups if fixup_groups is not None else groups
        )  # the groups the fixup kernel folds (the FMHA body folds the others in-kernel)
        self.n_fixup_groups = plan.num_fixup_groups
        self.fold_counters = fold_counters  # the FMHA body's per-group arrival counters (in-kernel fold); zero between launches
        # the kernels' LSE / sink operand of a launch without LSE / sinks; this reference keeps it alive for a captured graph
        # (a fixed launch holds its own for the wrapper's lifetime)
        self.lse_unused = (
            fixed.lse_unused if fixed is not None else unused_operand(desc.device)
        )
        # the plan's sinks declaration (set by plan_attention)
        self.has_sinks: Optional[bool] = None

    @property
    def causal(self) -> bool:
        """The callers' spelling of the mode: ``False`` exactly for a plan of the non-causal class."""
        return self.mask_mode != MASK_NON_CAUSAL


def plan_attention(
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_last_page_len: torch.Tensor,
    Hq: int,
    Hkv: int,
    D: int,
    page: int,
    window_left: int = -1,
    config: Optional[AttnConfig] = None,
    workspace: Optional[torch.Tensor] = None,
    device=None,
    sm_count: Optional[int] = None,
    ragged: bool = False,
    *,
    kv_fmt: str = "bf16",
    causal: bool = True,
    key_sets: Optional[KeySets] = None,
    ranges: Optional[torch.Tensor] = None,
    fixed: Optional[FixedLaunch] = None,
    non_blocking: bool = True,
    has_sinks: Optional[bool] = None,
    null_requests: bool = False,
    key_mask: Optional[torch.Tensor] = None,
) -> _Planned:
    """What a row sees (the plan's ``mask_mode``) follows from the visibility data given: ``ranges`` selects the ``key_ranges``
    mode (the ranged class), ``key_sets`` the ``key_set`` mode (the explicit-key-set class), neither the causal mode or, with
    ``causal=False``, the non-causal mode; the plan is
    built for that data (a snapshot: the kernels read the plan's copy, appended to the descriptor table as the requests'
    row-visibility blocks) and its batches take the row body.
    ``ranges``: an integer ``(total_q, 2)`` tensor with one key range ``(a, b)`` per packed query token (the keys ``[a, b)`` of
    the token's request, ``0 <= a <= b <= kv_len``; ``a == b``: none, the causal row).
    ``sm_count`` (default: the device's) only steers the ``auto`` unit-kind choice (I10: a launch
    parameter, never a quantity that reaches the bits). ``ragged``: the K / V are packed along the token dimension (``kv_indptr``
    holds token offsets, ``kv_last_page_len`` is ignored): planned as page size 1, run through the ragged producer. ``kv_fmt``
    (keyword-only): the KV cache format the run will bring (``spec.KV_FMTS``): the plan is the same, the configuration must be
    well formed for it. The modes whose keys are data (``ranges``, ``key_sets``, ``key_mask``) are planned for the bf16 cache alone.
    ``causal`` (read without visibility data alone): ``False`` selects the ``non_causal`` mode, a class dimension (every token
    sees its request's whole key range; no window). A plan with ``ranges`` or ``key_sets`` states its rows' keys itself and does
    not read it.
    ``key_sets``: the explicit-key-set class (``pack_key_sets``) -- every row's visible keys as data; a row block walks the
    tiles between its rows' first and last visible key (``KeySets.tile_first`` / ``tile_last``) and ``window_left`` is not read
    (``pack_key_sets`` folds the window into the sets).
    ``has_sinks``: declares whether every ``run_attention`` of this plan is given ``sinks`` (``True`` / ``False``: a run that
    departs from it raises); ``None`` leaves the choice to each run. The declaration is the same in both mask modes and for
    every cache format.
    ``fixed``: the plan is held to that launch's capacities and written into its tables (``FixedLaunch``; a request without keys
    gets no unit); ``workspace`` and ``sm_count`` are the launch's, and the plan runs with the launch's ``kv_indptr`` buffer.
    The launch was built for one cache format (``FixedLaunch(kv_fmt=)``), which ``kv_fmt`` must restate.
    ``key_mask`` (with a ``fixed`` launch of the ``key_set`` mode): the batch's flat custom mask (``pack_key_sets``' input).
    Its key bits are packed on its device into the launch's key table (``pack_key_words``) and every row block spans its
    request's whole key range, so nothing of the mask is read back to the host; ``window_left`` is folded into the bits. Every
    unit's ``plan.F_KEY_LO`` (its Q tile's first visible key, the eager plan's) is computed on the device from the same bits."""
    if fixed is not None:
        batch = qo_indptr.numel() - 1
        q_lens = np.diff(qo_indptr.cpu().numpy().astype(np.int64, copy=False))
        assert (
            not ragged
            and fixed.matches(batch, Hq, Hkv, D, page)
            and int(q_lens.sum()) <= fixed.max_rows
            and (
                fixed.q_len_per_req is None
                or bool((q_lens == fixed.q_len_per_req).all())
            )
        ), "the fixed launch was built for another query geometry"
        assert key_sets is None and ranges is None, (
            "a fixed launch takes the custom mask itself (key_mask), and no key ranges"
        )
        mask_mode = (
            MASK_KEY_SET if key_mask is not None else mask_mode_of_causal(bool(causal))
        )
        if mask_mode == MASK_NON_CAUSAL and window_left >= 0:
            raise ValueError(
                "window_left is not a parameter of the non-causal class (the whole key range is visible)"
            )
        if has_sinks and mask_mode == MASK_KEY_SET:
            raise ValueError(
                "has_sinks with the key_set mode: the classes whose keys are data have no sink member"
            )
        if kv_fmt != "bf16" and mask_mode == MASK_KEY_SET:
            raise ValueError(
                f"a {kv_fmt} KV cache with the key_set mode: the classes whose keys are data are bf16-KV classes"
            )
        assert fixed.mask_mode == mask_mode, (
            "the fixed launch's kernels were chosen for another mask mode"
        )
        assert fixed.kv_fmt == kv_fmt, (
            "the fixed launch's kernels were chosen for another KV cache format"
        )
        from dataclasses import replace

        # the unit kind and the fold placement are the planner's inputs and may differ from plan to plan; the kernel's are fixed
        config = config or fixed.config
        assert (
            replace(
                config,
                split_policy=fixed.config.split_policy,
                merge=fixed.config.merge,
            )
            == fixed.config
        ), (config, fixed.config)
        kv_host = kv_indptr.cpu().numpy().astype(np.int64, copy=False)
        spans = np.diff(kv_host)
        last = kv_last_page_len.cpu().numpy().astype(np.int64, copy=False)
        # a request without pages has no keys, whatever its last-page entry
        kv_lens = np.where(spans > 0, (spans - 1) * page + last, 0)
        vis_rows = None
        if key_mask is not None:
            # the words' layout and the capacity are functions of the lengths: checked before anything is written
            assert fixed.key_table is not None and fixed.key_words is not None
            want = int((q_lens * kv_lens).sum())
            if key_mask.numel() != want:
                raise ValueError(
                    f"custom_mask: {key_mask.numel()} elements; the batch's masks have sum(q_len * kv_len) = {want}"
                )
            _, _, row_start, need_rows = key_set_layout(q_lens, kv_lens)
            if need_rows > fixed.key_rows_cap:
                raise KeyTableTooSmall(
                    KEY_ROW_BYTES * need_rows, KEY_ROW_BYTES * fixed.key_rows_cap
                )
            vis_rows = row_start
        fixed_plan = build_array_plan(
            q_lens,
            kv_lens,
            Hq,
            Hkv,
            D,
            window_left,
            config.split_policy,
            fixed.sm_count,
            merge=config.merge,
            small_swap=fixed.n_pad > 0,
            swap_max_rows=SWAPS_MAX_ROWS,
            grid=config.grid,
            grid_search=planner_grid_search(fixed.table.device),
            unit_budget=fixed.unit_cap,
            row_budget=fixed.row_budget,
            null_requests=fixed.null_requests,
            previous=fixed.last_plan,
            kv_indptr=kv_host,
            mask_mode=mask_mode,
            vis_rows=vis_rows,
        )
        # a replan is one transaction on what the captured launch reads: everything that can fail is done first, off to the
        # side -- the plan on the host, the key bits and the units' first visible keys in a scratch --, and only then are the
        # unit tables and the key bits written, by plain copies; a plan that fails before that leaves the last plan's replay
        # as it was
        packed = key_lo = None
        if key_mask is not None:
            # every unit row's plan.F_KEY_LO (build_array_plan writes 0: the host reads nothing of the mask) is its Q tile's
            # first visible key, the eager plan's bound below which the row body zeroes V; computed on the device from the
            # byte-per-key block of the pack, then copied over the 0 of the unit table fill() writes
            units, _ = fixed.launch_units(fixed_plan)
            tpt = fixed_plan.tokens_per_tile
            n_qt = -(-q_lens // tpt)
            fixed._key_scratch, packed, key_lo = prepare_key_words(
                key_mask,
                q_lens.tolist(),
                kv_lens.tolist(),
                fixed.table.device,
                window_left,
                fixed._key_scratch,
                non_blocking,
                unit_tiles=(np.cumsum(n_qt) - n_qt)[units[:, F_REQ]]
                + units[:, F_QTOK0] // tpt,
                tokens_per_tile=tpt,
            )
        fixed.fill(fixed_plan, non_blocking)
        if packed is not None:
            fixed.key_words[: packed.numel()].copy_(packed)
        if key_lo is not None:
            fixed.desc[: key_lo.numel(), F_KEY_LO].copy_(key_lo)
        fixed.last_plan = fixed_plan
        if fixed.owns_kv_indptr:
            fixed.kv_indptr.copy_(kv_indptr.to(torch.int32), non_blocking=non_blocking)
        planned = _Planned(
            fixed_plan,
            fixed.desc,
            fixed.groups,
            fixed.ws,
            fixed.scratch,
            fixed.fixup_groups,
            fixed.fold_counters,
            fixed.counts,
            fixed,
        )
        planned.heads = (int(Hq), int(Hkv))
        planned.total_q = int(qo_indptr[-1]) if qo_indptr.numel() else 0
        planned.window_left = int(window_left)
        planned.config = config
        planned.page = int(page)
        planned.has_sinks = None if has_sinks is None else bool(has_sinks)
        planned.mask_mode = mask_mode
        planned.kv_fmt = kv_fmt
        planned.kv_indptr = fixed.kv_indptr
        planned.workspace = workspace
        return planned
    if key_mask is not None:
        raise ValueError(
            "key_mask is the custom mask of a fixed launch; a plan without one takes key_sets=pack_key_sets(...)"
        )
    if ragged:
        page = 1
        kv_last_page_len = torch.ones(max(0, kv_indptr.numel() - 1), dtype=torch.int32)
    check_supported(D, Hq, Hkv, page)
    assert kv_fmt in KV_FMTS, kv_fmt
    config = config or default_config(D=D, kv_fmt=kv_fmt)
    assert config.well_formed(D, lowbit=kv_fmt != "bf16"), (config, D, kv_fmt)
    device = torch.device(device or qo_indptr.device)
    sm = (
        sm_count
        if sm_count is not None
        else (device_sm_count(device) if device.type == "cuda" else 204)
    )
    if key_sets is not None and ranges is not None:
        raise ValueError(
            "a plan takes key sets or key ranges, not both (one mask mode per plan)"
        )
    qo_host = qo_indptr.cpu().tolist()
    kv_host = kv_indptr.cpu().tolist()
    kv_last_host = kv_last_page_len.cpu().tolist()
    kv_lens = kv_lengths(kv_host, kv_last_host, page)
    host_ranges = _host_ranges(ranges, qo_host[-1] if qo_host else 0)
    mask_mode = mask_mode_of_causal(bool(causal))
    vis: Optional[RowVisibility] = None
    if host_ranges is not None:
        mask_mode = MASK_KEY_RANGES
        vis = pack_key_ranges(host_ranges, qo_host)
    elif key_sets is not None:
        mask_mode = MASK_KEY_SET
        vis = key_sets
        key_sets.check(qo_host, kv_lens)
    if mask_mode == MASK_NON_CAUSAL and window_left >= 0:
        raise ValueError(
            "window_left is not a parameter of the non-causal class (the whole key range is visible)"
        )
    if has_sinks and keys_are_data(mask_mode):
        raise ValueError(
            f"has_sinks with the {mask_mode} mode: the classes whose keys are data have no sink member"
        )
    if kv_fmt != "bf16" and keys_are_data(mask_mode):
        raise ValueError(
            f"a {kv_fmt} KV cache with the {mask_mode} mode: the classes whose keys are data are bf16-KV classes"
        )
    # a batch whose keys are data takes the row body (the Swaps-AB kernel implements the causal and the non-causal mode alone)
    small_swap = (
        config.small == "swap" and D in SWAPS_DIMS and not keys_are_data(mask_mode)
    )
    # the Swaps path's body, from the batch's geometry: its widest unit and its unit count with every unit fused (the
    # planner's units: a request whose pages hold no key has none). A batch whose keys are data never takes the Swaps path,
    # so neither of its bodies
    g = Hq // Hkv
    tpt = 128 // g
    q_lens = [
        qo_host[b + 1] - qo_host[b]
        for b in range(len(qo_host) - 1)
        if kv_host[b + 1] > kv_host[b] or not null_requests
    ]
    gather = small_swap and gather_body_selected(
        D,
        page,
        ragged,
        g * min(tpt, max(q_lens, default=0)),
        Hkv
        * sum(
            -(-(qo_host[b + 1] - qo_host[b]) // tpt)
            for b in range(len(qo_host) - 1)
            if kv_lens[b] > 0 or not null_requests
        ),
        sm,
        config,
    )
    plan = build_plan(
        qo_host,
        kv_host,
        kv_last_host,
        Hq,
        Hkv,
        D,
        page,
        window_left,
        config.split_policy,
        sm,
        merge=config.merge,
        small_swap=small_swap,
        swap_max_rows=SWAPS_MAX_ROWS,
        grid=config.grid,
        grid_search=planner_grid_search(device),
        mask_mode=mask_mode,
        key_tiles=(key_sets.tile_first, key_sets.tile_last)
        if key_sets is not None and key_sets.tile_first is not None
        else None,
        key_first=key_sets.key_first
        if key_sets is not None and key_sets.tile_first is not None
        else None,
        ranges=host_ranges,
        null_requests=null_requests,
    )  # Swaps batches at D = 256 take the
    # D = 128 rules (TMEM merges)
    desc = torch.tensor(
        plan.desc if plan.desc else [[0] * DESC_FIELDS],
        dtype=torch.int32,
        device=device,
    )
    if (
        config.q2
        and len(plan.desc) >= Q2_MIN_UNITS_PER_SM[D] * sm
        and not (small_swap and swaps_n_pad(plan))
    ):
        paired = pair_units(plan.desc, sm)
        plan.num_launch = len(paired) // 2
        desc = torch.tensor(paired, dtype=torch.int32, device=device)
    if vis is not None:
        desc = append_row_visibility(desc, vis, bool(plan.desc))
    groups = torch.tensor(
        plan.groups if plan.groups else [[0] * GROUP_FIELDS],
        dtype=torch.int32,
        device=device,
    )
    fx = getattr(plan, "fixup_groups", plan.groups)
    fixup_groups = torch.tensor(
        fx if fx else [[0] * GROUP_FIELDS], dtype=torch.int32, device=device
    )
    need = max(1, plan.ws_rows) * ws_row(D)
    if (
        workspace is None or plan.ws_rows == 0
    ):  # no split group: no partials; a one-row placeholder
        ws = torch.empty(need, dtype=torch.float32, device=device)
    else:
        if workspace.numel() * workspace.element_size() < need * 4:
            raise WorkspaceTooSmall(
                need * 4, workspace.numel() * workspace.element_size()
            )
        ws = workspace.view(torch.uint8).reshape(-1)[: need * 4].view(torch.float32)
    # the per-CTA O_m scratch of fused multi-chunk units when O_m is not in TMEM (D = 256: blocks/operands.om_scratch_blocks); one 128 x D fp32
    # block per CTA in the row-interleaved layout of operands.OM_VEC, touched once per chunk end, L2-resident (26 MB at 204 CTAs x D = 256)
    from .blocks.operands import om_scratch_blocks

    multi = any(d[6] == 0 and d[5] - d[4] > 1 for d in plan.desc)
    scr = 1
    if om_scratch_blocks(D) and multi:
        n_cta = max(1, min(plan.num_units, max(sm, config.grid)))
        scr = n_cta * om_scratch_blocks(D) * 128 * D
    # the in-kernel fold's arrival counters: one per group, zero at every launch (the last arriver resets its group's counter)
    planned = _Planned(
        plan,
        desc,
        groups,
        ws,
        torch.empty(scr, dtype=torch.float32, device=device),
        fixup_groups,
        torch.zeros(max(1, len(plan.groups)), dtype=torch.int32, device=device),
    )
    planned.ragged = ragged
    planned.kv_fmt = kv_fmt
    if small_swap and swaps_n_pad(plan):
        planned.body = "gather" if gather else "swaps"
    planned.workspace = workspace
    planned.heads = (int(Hq), int(Hkv))
    planned.total_q = int(qo_indptr[-1]) if qo_indptr.numel() else 0
    planned.window_left = int(window_left)
    planned.config = config
    planned.page = int(page)
    planned.has_sinks = None if has_sinks is None else bool(has_sinks)
    planned.kv_indptr = kv_indptr.to(
        device=device, dtype=torch.int32, copy=True
    ).contiguous()
    planned.mask_mode = mask_mode
    if null_requests:
        # the packed rows of the requests without keys: they have no unit, and run_attention fills them (null_row_values)
        # by the planner's own key counts: a request whose pages hold no key (a last-page length of zero) is one too
        qo = qo_indptr.cpu().tolist()
        kv_lens = kv_lengths(
            kv_indptr.cpu().tolist(),
            None if kv_last_page_len is None else kv_last_page_len.cpu().tolist(),
            page,
        )
        rows = [
            r
            for b in range(len(qo) - 1)
            if kv_lens[b] == 0
            for r in range(qo[b], qo[b + 1])
        ]
        if rows:
            planned.null_rows = torch.tensor(rows, dtype=torch.int64, device=device)
    return planned


def null_row_values(sinks: Optional[torch.Tensor], lse_mode: int) -> tuple:
    """The output element and the LSE of a row without keys, per head (``(Hq,)`` fp32 tensors, or the scalars ``+0`` and
    ``-inf`` without sinks): what the class's steps give on the fold's init state ``(m, l, O) = (-inf, +0, +0)``, computed
    here with binary32 operations since such a row has no unit. Without sinks the epilogue is never reached and the row
    is ``+0`` with the LSE of the init state, ``-inf`` (``spec.lse_term``). With sinks it is the sink step on that state
    (``spec.sink_merge``, ``c > 0``): ``s2 = mul(sink, LOG2E)``, ``m' = fmax(-inf, s2)``, ``a = EX2(add(-inf, -m'))``,
    ``b = EX2(add(s2, -m'))``, ``l' = fma(+0, a, b)``, the LSE ``add(m', LG2(l'))`` (times ``LN2`` in base e) and the output
    ``add(mul(+0, mul(a, div(1, l'))), +0)``. For a finite ``s2`` that is ``a = +0``, ``b = EX2(+0) = 1``, ``l' = 1``: the
    output ``+0`` and the LSE the sink alone, ``add(s2, +0)``. Where ``s2`` is infinite or NaN, ``b`` or ``a`` is the
    ``EX2`` of a NaN and the output and the LSE are NaN, as on a row with keys. Both cases are ``z = add(s2, -s2)`` (``+0``,
    or NaN) for the output and ``add(s2, z)`` for the LSE, which is what is evaluated: ``EX2`` and ``LG2`` enter at
    ``-inf``, ``+0``, ``1`` and NaN only, where they are exact. The values are those of every cache format: the key scales
    multiply scores a row without keys does not have, and a per-tensor value scale (finite and nonzero) multiplies the ``+0``
    (or NaN) sum before the ``add(., +0)``, which gives ``+0`` (or NaN) again."""
    if sinks is None:
        return 0.0, float("-inf")
    s2 = sinks * LOG2E
    z = s2 - s2
    if not lse_mode:
        return z, None
    lse = s2 + z
    return z, lse * LN2 if lse_mode == LSE_MODES["ln"] else lse


def workspace_bytes(
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_last_page_len: Optional[torch.Tensor],
    Hq: int,
    Hkv: int,
    D: int,
    page: int,
    window_left: int = -1,
    config: Optional[AttnConfig] = None,
    device=None,
    ragged: bool = False,
    *,
    mask_mode: str = MASK_CAUSAL,
    ranges: Optional[torch.Tensor] = None,
    null_requests: bool = False,
    kv_fmt: str = "bf16",
) -> int:
    """The float workspace bytes ``plan_attention`` needs for this batch's split-KV partials (0 when the plan has no split
    group); the planner runs on the host, nothing is allocated. ``mask_mode`` (keyword-only): what a row sees -- ``"key_set"``
    plans the explicit-key-set class's geometry (every request's whole key range), ``"key_ranges"`` the ranged class's for the
    per-token ``ranges``, as ``plan_attention`` takes them. ``kv_fmt``: the cache format the batch will be planned for
    (its default configuration decides the unit kinds)."""
    if ragged:
        page = 1
        kv_last_page_len = torch.ones(max(0, kv_indptr.numel() - 1), dtype=torch.int32)
    assert kv_last_page_len is not None
    check_supported(D, Hq, Hkv, page)
    config = config or default_config(D=D, kv_fmt=kv_fmt)
    device = torch.device(device or qo_indptr.device)
    sm = device_sm_count(device) if device.type == "cuda" else 204
    qo_list = qo_indptr.cpu().tolist()
    host_ranges = _host_ranges(ranges, qo_list[-1] if qo_list else 0)
    if (host_ranges is not None) != (mask_mode == MASK_KEY_RANGES):
        raise ValueError(
            "the key_ranges mode is sized with the tokens' ranges, the other modes without"
        )
    plan = build_plan(
        qo_list,
        kv_indptr.cpu().tolist(),
        kv_last_page_len.cpu().tolist(),
        Hq,
        Hkv,
        D,
        page,
        window_left,
        config.split_policy,
        sm,
        merge=config.merge,
        small_swap=config.small == "swap"
        and D in SWAPS_DIMS
        and not keys_are_data(mask_mode),
        swap_max_rows=SWAPS_MAX_ROWS,
        grid_search=planner_grid_search(device),
        mask_mode=mask_mode,
        ranges=host_ranges,
        null_requests=null_requests,
    )
    return plan.ws_rows * ws_row(D) * 4


def plan_storage(planned: _Planned) -> tuple:
    """The tensors a launch of the plan writes besides the output and the LSE buffer: the split-KV partials, the per-CTA
    scratch and the caller's workspace tensor the partials live in. The caller's tensor counts whole, whatever prefix
    this plan uses, so whether a buffer inside it is refused does not depend on the batch."""
    return tuple(
        t for t in (planned.workspace, planned.ws, planned.scratch) if t is not None
    )


def plan_tables(planned: _Planned) -> tuple:
    """The plan's own tensors a launch reads: the descriptor and group tables, the ``kv_indptr`` snapshot, the arrival
    counters and, under a fixed launch, the counts table."""
    return tuple(
        t
        for t in (
            planned.desc,
            planned.groups,
            planned.fixup_groups,
            planned.fold_counters,
            planned.kv_indptr,
            planned.counts,
            # the key_set mode under a fixed launch: the key bits in the caller's mask buffer
            getattr(getattr(planned, "fixed", None), "key_table", None),
        )
        if t is not None
    )


def _overlaps_any(t: torch.Tensor, others) -> bool:
    """Whether the contiguous ``t`` shares bytes with one of ``others`` (addresses compare on one device only)."""
    return any(o.device == t.device and _output_overlaps_kv(t, o, o) for o in others)


def check_lse_buffer(
    lse: torch.Tensor,
    q: torch.Tensor,
    out: Optional[torch.Tensor],
    k: torch.Tensor,
    v: torch.Tensor,
    shape: tuple,
    q_source: Optional[torch.Tensor] = None,
    storage=(),
    tables=(),
) -> Optional[str]:
    """What is wrong with a caller's LSE buffer (``None`` when it can be written): a contiguous fp32 tensor of ``shape`` on
    the queries' device whose bytes are disjoint from the output, the queries and the K / V caches (CTAs store LSE rows
    while others still read their operands). ``q_source``: the caller's query tensor where ``q`` is a packed or reshaped
    copy of it; the buffer must not share bytes with it either, since the store would change the caller's queries.
    ``storage``: the plan's ``plan_storage``; an LSE row stored there would be read back as a split-KV partial.
    ``tables``: the page-table tensors and the plan's ``plan_tables``; an LSE row stored there would be read as page
    ids or descriptors."""
    if lse.dtype != torch.float32:
        return f"of dtype {lse.dtype}"
    if tuple(lse.shape) != tuple(shape):
        return f"of shape {tuple(lse.shape)}"
    if lse.device != q.device:
        return f"on {lse.device}"
    if not lse.is_contiguous():
        return "that is not contiguous"
    if _output_overlaps_kv(lse, k, v):
        return "that shares bytes with the KV cache"
    if _output_overlaps_kv(lse, q, q if out is None else out):
        return "that shares bytes with the queries or the output"
    if q_source is not None and _output_overlaps_kv(lse, q_source, q_source):
        return "that shares bytes with the queries or the output"
    if _overlaps_any(lse, storage):
        return "that shares bytes with the plan's workspace"
    if _overlaps_any(lse, tables):
        return "that shares bytes with the page table or the plan's tables"
    return None


def sinks_declaration_mismatch(has_sinks: Optional[bool], sinks) -> Optional[str]:
    """How a run departs from its plan's ``has_sinks`` declaration (``None``: it does not, or nothing was declared)."""
    if has_sinks is None or has_sinks == (sinks is not None):
        return None
    if has_sinks:
        return "a run without sinks over a plan declared with has_sinks=True"
    return "a run with sinks over a plan declared with has_sinks=False"


def check_sinks(sinks: torch.Tensor, Hq: int, device, written=()) -> Optional[str]:
    """What is wrong with a caller's ``sinks`` (``None`` when the kernels can read it): a contiguous fp32 ``(Hq,)`` tensor
    on the queries' device, read in place at every launch (so a captured graph replays with the tensor's current values),
    whose bytes none of the ``written`` tensors (the output, the LSE buffer, the plan's ``plan_storage``) share."""
    if not isinstance(sinks, torch.Tensor):
        return f"of type {type(sinks).__name__}"
    if sinks.dtype != torch.float32:
        return f"of dtype {sinks.dtype}"
    if tuple(sinks.shape) != (Hq,):
        return f"of shape {tuple(sinks.shape)}"
    if sinks.device != device:
        return f"on {sinks.device}"
    if not sinks.is_contiguous():
        return "that is not contiguous"
    if _overlaps_any(sinks, [w for w in written if w is not None]):
        return (
            "that shares bytes with the output, the LSE buffer or the plan's workspace"
        )
    return None


def _output_overlaps_kv(out: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    """Conservative byte-span overlap for a contiguous output and nonnegative-strided caches.

    Disjoint slices of one allocation are safe. Strided cache spans include any holes,
    so interleaved views can still be refused even when their live elements are disjoint.
    """
    if not out.numel():
        return False
    out_start = out.data_ptr()
    out_end = out_start + out.numel() * out.element_size()
    for cache in (k, v):
        if not cache.numel():
            continue
        start = cache.data_ptr()
        if start >= out_end:
            continue
        extent = (
            cache.numel()
            if cache.is_contiguous()
            else 1
            + sum((n - 1) * s for n, s in zip(cache.shape, cache.stride(), strict=True))
        )
        if out_start < start + extent * cache.element_size():
            return True
    return False


def plan_kv_indptr(planned: _Planned, kv_indptr: torch.Tensor) -> torch.Tensor:
    """The ``kv_indptr`` a plan runs with. The descriptor table holds every request's page-table offset and page count
    (``plan.F_KVPTR0`` / ``F_NPAGES``; under key ranges / key sets fields 14 / 15 hold ``F_VIS`` / ``F_KEY_LO`` instead) next to
    its query offset and KV length, so the kernels take the plan's own snapshot
    (``plan_attention`` records it); ``kv_indptr`` must be the array the plan was built from. The same storage is accepted as is;
    another tensor is compared on the device and rejected when it differs, except under CUDA graph capture (no device read), where
    the snapshot runs as planned. A moved page table needs a new plan; ``kv_indices`` is read at run time."""
    snap = planned.kv_indptr
    assert snap is not None, "plan_attention records the plan's kv_indptr"
    if planned.fixed is not None:
        # a fixed launch runs with its own kv_indptr buffer, refreshed at every plan: the tables in it are the last plan's
        return snap
    if kv_indptr is snap or (
        kv_indptr.device == snap.device
        and kv_indptr.dtype == snap.dtype
        and kv_indptr.data_ptr() == snap.data_ptr()
        and kv_indptr.numel() == snap.numel()
        and kv_indptr.is_contiguous()
    ):
        return snap
    if kv_indptr.numel() != snap.numel():
        raise ValueError(
            f"kv_indptr of {kv_indptr.numel()} entries at run_attention over a plan built from {snap.numel()}: the descriptor "
            "table holds the planned requests' page-table ranges; plan again"
        )
    if snap.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return snap
    if not torch.equal(kv_indptr.to(device=snap.device, dtype=snap.dtype), snap):
        raise ValueError(
            "kv_indptr at run_attention differs from the plan's: the descriptor table holds the requests' page-table offsets and "
            "page counts, so a plan runs with the kv_indptr it was built from; plan again for a changed page table (kv_indices "
            "may change between runs, kv_indptr may not)"
        )
    return snap


def run_attention(
    planned: _Planned,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    sm_scale: float,
    window_left: int = -1,
    kv_layout: str = "NHD",
    out: Optional[torch.Tensor] = None,
    config: Optional[AttnConfig] = None,
    ragged: bool = False,
    lse: Optional[torch.Tensor] = None,
    return_lse: bool = False,
    lse_base: str = "log2",
    sinks: Optional[torch.Tensor] = None,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
    kv_cache_sf: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    v_sf_swizzled: bool = False,
):
    """Launch a plan from ``plan_attention``. ``kv_indptr`` must be the array the plan was built from (``plan_kv_indptr``: the plan
    runs with its own snapshot; a differing array is rejected, except under CUDA graph capture, where no device compare is possible
    and the snapshot runs uncompared); ``kv_indices`` is read at run time. ``return_lse``: also return the LSE member
    ``(total_q, Hq)`` fp32 in ``lse_base`` (``"log2"`` | ``"ln"``), written to ``lse`` when given; the output bits are the same
    with and without it. ``sinks``: the fp32 ``(Hq,)`` per-head sink logits of the sink member (``None``: the class without
    sinks). Both members exist for every cache format: the LSE of a low-bit-KV class is that of its scaled scores (the key
    scale is inside ``c``, or per key in the token-head-scale classes) and no value scale enters it.

    ``k_scale`` / ``v_scale``: the low-bit-KV classes' per-tensor scales (Python floats; 1.0 when None), refused for a bf16 cache
    (the bf16 class has no scale in its chain); the token-head-scale classes, whose scales are per key, take them at None or 1.0.
    ``kv_cache_sf``: the NVFP4-KV class's ``(k_sf, v_sf)`` block scales (e4m3 or uint8 bytes of the cache's geometry with
    ``D / 16`` per row), or the token-head-scale classes' ``(k_sf, v_sf)`` float32 scales (the cache's shape minus the head dim,
    any strides) when the plan was built for them (``plan_attention(kv_fmt="e4m3th" | "e5m2th")``); required by those classes and
    refused by the others. ``v_sf_swizzled``: ``v_sf`` of a paged NVFP4 cache is stored in the 4-token swizzle
    (``check_v_sf_layout``) instead of the linear layout."""
    total_q, Hq, D = q.shape
    th = planned.kv_fmt in TH_KV_FMTS
    kv_fmt = kv_format(k_cache.dtype, th)
    fp4 = kv_fmt == "nvfp4"
    check_v_sf_layout(
        v_sf_swizzled,
        kv_fmt,
        ragged,
        1 if ragged else k_cache.shape[1 if kv_layout == "NHD" else 2],
    )
    if th:
        if (
            not isinstance(kv_cache_sf, (tuple, list))
            or len(kv_cache_sf) != 2
            or v_cache.dtype != k_cache.dtype
        ):
            raise ValueError(
                "the token-head-scale classes need kv_cache_sf=(k_sf, v_sf): float32 scales of the cache's shape minus the "
                "head dim, over K and V caches of one fp8 dtype"
            )
        if k_scale not in (None, 1.0) or v_scale not in (None, 1.0):
            raise ValueError(
                "k_scale / v_scale other than None or 1.0 with per-(token, head) scales: the token-head-scale classes have no "
                "per-tensor scale in their chain"
            )
        k_scale = v_scale = None
        k_sf, v_sf = kv_cache_sf
    elif fp4:
        if not isinstance(kv_cache_sf, (tuple, list)) or len(kv_cache_sf) != 2:
            raise ValueError(
                "an NVFP4 KV cache needs kv_cache_sf=(k_sf, v_sf): the e4m3 block scales, one per 16 elements of the head dim"
            )
        # the storage dtypes are checked before the byte views: another dtype of a matching byte width is not this cache
        if KV_FORMAT_OF_DTYPE.get(v_cache.dtype) != "nvfp4":
            raise ValueError(
                f"K and V caches of different formats ({k_cache.dtype}, {v_cache.dtype}): an NVFP4 cache is packed bytes "
                "(uint8) for both"
            )
        bad = check_block_scales(*kv_cache_sf, k_cache, v_cache, D)
        if bad is not None:
            raise ValueError(f"kv_cache_sf: {bad}")
        k_cache, v_cache = k_cache.view(torch.uint8), v_cache.view(torch.uint8)
        k_sf, v_sf = (t.view(torch.uint8) for t in kv_cache_sf)
    elif kv_cache_sf is not None:
        raise ValueError(
            "kv_cache_sf with a bf16 or fp8 KV cache: the NVFP4-KV class takes block scales, the token-head-scale classes "
            'per-(token, head) scales (plan with kv_fmt="e4m3th" / "e5m2th")'
        )
    else:
        k_sf = v_sf = None
    if v_cache.dtype != k_cache.dtype:
        raise ValueError(
            f"K and V caches of different dtypes ({k_cache.dtype}, {v_cache.dtype}): one class per cache format"
        )
    if kv_fmt == "bf16" and (k_scale is not None or v_scale is not None):
        raise ValueError(
            "k_scale / v_scale with a bf16 KV cache: the bf16 class has no scale in its chain (the fp8-KV classes take them)"
        )
    if planned.kv_fmt != kv_fmt:
        raise ValueError(
            f"a {kv_fmt} KV cache at run_attention over a plan built for a {planned.kv_fmt} cache (plan with kv_fmt=)"
        )
    if config is None:
        config = planned.config or default_config(D=D, kv_fmt=kv_fmt)
    elif planned.config is not None and config != planned.config:
        raise ValueError(
            f"run_attention with {config.describe()} over a plan built for {planned.config.describe()}: the descriptor table is "
            "specific to the configuration (pairing, unit body); plan with the same configuration"
        )
    assert bool(getattr(planned, "ragged", False)) == bool(ragged), (
        "plan_attention and run_attention must agree on ragged"
    )
    if planned.window_left is not None and int(window_left) != planned.window_left:
        raise ValueError(
            f"window_left {window_left} at run_attention over a plan built for window_left {planned.window_left}"
        )
    if not planned.causal and int(window_left) >= 0:
        raise ValueError(
            "window_left is not a parameter of the non-causal class (the whole key range is visible)"
        )
    if sinks is not None and keys_are_data(planned.mask_mode):
        raise ValueError(
            f"sinks over a plan of the {planned.mask_mode} mode: the classes whose keys are data have no sink member"
        )
    W = cache_width(D, kv_fmt)  # the cache row: D elements, or D / 2 packed bytes
    mismatch = sinks_declaration_mismatch(planned.has_sinks, sinks)
    if mismatch is not None:
        raise ValueError(
            f"{mismatch}: make the same sinks choice at every run of the plan, or plan again with another has_sinks"
        )
    if ragged:
        # Packed K / V: (total_kv, Hkv, W) under NHD, (Hkv, total_kv, W) under HND.
        Hkv = k_cache.shape[1] if kv_layout == "NHD" else k_cache.shape[0]
        for cache in (k_cache, v_cache):
            assert (
                cache.shape[1:] == (Hkv, W)
                if kv_layout == "NHD"
                else cache.shape[0] == Hkv and cache.shape[2] == W
            ), cache.shape
    else:
        page = k_cache.shape[1] if kv_layout == "NHD" else k_cache.shape[2]
        if planned.page is not None and int(page) != planned.page:
            raise ValueError(
                f"a KV cache of page size {page} at run_attention over a plan built for page size {planned.page}"
            )
        Hkv = k_cache.shape[2] if kv_layout == "NHD" else k_cache.shape[1]
        for cache in (k_cache, v_cache):
            assert cache.shape[1:] == (
                (page, Hkv, W) if kv_layout == "NHD" else (Hkv, page, W)
            ), cache.shape
    if planned.total_q is not None and (
        int(total_q) < planned.total_q
        if planned.fixed is not None
        else int(total_q) != planned.total_q
    ):
        raise ValueError(
            f"{total_q} query rows at run_attention over a plan built for {planned.total_q} (the units write the planned rows)"
        )
    if planned.heads is not None and (int(Hq), int(Hkv)) != planned.heads:
        raise ValueError(
            f"{Hq} query heads over {Hkv} KV heads at run_attention over a plan built for {planned.heads[0]} over "
            f"{planned.heads[1]} (one unit per KV head: the table does not cover other head counts)"
        )
    assert q.dtype == torch.bfloat16
    assert q.is_contiguous(), "Q must be a packed (total_q, Hq, D) tensor"
    if k_cache.stride(-1) != 1 or v_cache.stride(-1) != 1:
        raise ValueError(
            "the K / V caches must have a unit stride along the head dim (the kernels are compiled for it)"
        )
    for name, t in (("q", q), ("k_cache", k_cache), ("v_cache", v_cache)):
        if t.data_ptr() % 16:
            raise ValueError(
                f"{name} must be 16-byte aligned (the TMA descriptors' requirement); its base address is not"
            )
    elems16 = 16 // k_cache.element_size()  # elements per 16 bytes (8 bf16, 16 fp8)
    for name, t in (("k_cache", k_cache), ("v_cache", v_cache)):
        if any(st % elems16 for st in t.stride()[:-1]):
            raise ValueError(
                f"{name} outer strides must be multiples of {elems16} elements (16 bytes: the TMA descriptors' and the 16-byte "
                f"loads' requirement); got {tuple(t.stride())}"
            )
    supplied_out = out is not None
    if out is None:
        out = torch.empty_like(q)
    assert out.shape == q.shape and out.dtype == torch.bfloat16 and out.is_contiguous()
    if out.data_ptr() % 16:
        raise ValueError(
            "out must be 16-byte aligned (the TMA descriptors' requirement)"
        )
    if supplied_out and _output_overlaps_kv(out, k_cache, v_cache):
        raise ValueError(
            "out must not alias the K / V cache: CTAs store output rows while others still read pages"
        )
    if th:
        check_token_head_scales(k_sf, v_sf, k_cache, v_cache, out)
    if fp4 and supplied_out and _output_overlaps_kv(out, k_sf, v_sf):
        raise ValueError(
            "out must not alias the NVFP4 block scales: CTAs store output rows while others still read scales"
        )
    storage = plan_storage(planned)
    if scales_overlap_storage(storage, k_sf, v_sf):
        raise ValueError(
            "kv_cache_sf must not alias the plan's workspace: the launch stores its split-KV partials there while CTAs read "
            "the scales"
        )
    if supplied_out and _overlaps_any(out, storage):
        raise ValueError(
            "out must not alias the plan's workspace: output rows and split-KV partials are stored by the same launch"
        )
    if supplied_out and _overlaps_any(out, (kv_indices, *plan_tables(planned))):
        raise ValueError(
            "out must not alias the plan's tables, the page indices or a fixed launch's key table: CTAs store output rows "
            "while others still read them"
        )
    c = check_sm_scale(
        sm_scale, None if kv_fmt == "bf16" else (1.0 if k_scale is None else k_scale)
    )
    vs = check_v_scale(1.0 if v_scale is None else v_scale)
    lse_mode = 0
    if return_lse:
        if lse_base not in LSE_BASES:
            raise ValueError(f"lse_base must be one of {LSE_BASES}, got {lse_base!r}")
        lse_mode = LSE_MODES[lse_base]
        if lse is None:
            lse = torch.empty(total_q, Hq, dtype=torch.float32, device=q.device)
        else:
            bad = check_lse_buffer(
                lse,
                q,
                out,
                k_cache,
                v_cache,
                (total_q, Hq),
                storage=storage,
                # the scale tensors of a low-bit cache are operands the kernels read, like the page table
                tables=(
                    kv_indptr,
                    kv_indices,
                    *plan_tables(planned),
                    *(s for s in (k_sf, v_sf) if s is not None),
                ),
            )
            if bad is not None:
                raise ValueError(
                    f"lse must be a contiguous fp32 ({total_q}, {Hq}) tensor on {q.device} that aliases no operand; got one {bad}"
                )
    if not return_lse:
        lse = None  # a buffer passed without return_lse is neither written nor returned
    if sinks is not None:
        bad = check_sinks(sinks, Hq, q.device, (out, lse, *storage))
        if bad is not None:
            raise ValueError(
                f"sinks must be a contiguous fp32 ({Hq},) tensor on {q.device} that aliases no output and no workspace; got one {bad}"
            )
    _run_attention_validated(
        planned,
        q,
        k_cache,
        v_cache,
        plan_kv_indptr(planned, kv_indptr),
        kv_indices,
        c,
        window_left,
        kv_layout,
        out,
        config,
        ragged,
        kv_fmt=kv_fmt,
        vs=vs,
        k_sf=k_sf,
        v_sf=v_sf,
        v_sf_swizzled=v_sf_swizzled,
        lse=lse,
        lse_mode=lse_mode,
        sinks=sinks,
    )
    return (out, lse) if return_lse else out


def _run_attention_validated(
    planned: _Planned,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    c: float,
    window_left: int,
    kv_layout: str,
    out: torch.Tensor,
    config: AttnConfig,
    ragged: bool,
    enable_pdl: Optional[bool] = None,
    lse: Optional[torch.Tensor] = None,
    lse_mode: int = 0,
    sinks: Optional[torch.Tensor] = None,
    *,
    kv_fmt: str = "bf16",
    vs: float = 1.0,
    k_sf: Optional[torch.Tensor] = None,
    v_sf: Optional[torch.Tensor] = None,
    v_sf_swizzled: bool = False,
) -> torch.Tensor:
    """Launch after the public engine or wrapper has checked inputs; ``kv_indptr`` is the plan's snapshot (``plan_kv_indptr``), ``c``
    is the binary32 log2 scale (the key scale inside it for the per-tensor-scale classes), ``vs`` the binary32 value scale (1.0
    for the bf16 and the token-head-scale classes, whose kernels ignore it), ``kv_fmt`` the cache format (``spec.KV_FMTS``): the fp8 caches reach the kernels as byte tensors of the
    cache's geometry, the NVFP4 caches as their packed bytes with the block scales ``k_sf`` / ``v_sf`` (bytes, ``D / 16`` per
    row; ``v_sf_swizzled``: ``v_sf`` in the 4-token swizzle of a paged cache, ``check_v_sf_layout``), the token-head-scale
    classes' fp8 caches with their float32 scales ``k_sf`` / ``v_sf`` (the cache's shape minus the head dim), which the softmax
    applies per key. ``enable_pdl``: launch the attention kernel as a programmatic dependent of the preceding kernel (None: the
    device's default, ``device_support_pdl``).
    ``lse_mode`` 1 / 2 stores the base-2 / base-e LSE member of every row into ``lse`` (contiguous fp32, ``total_q * Hq``
    elements); every kernel takes it as a run-time argument, so the launch and the output bits are those of ``lse_mode`` 0.
    ``sinks`` (validated fp32 ``(Hq,)``) selects the kernels compiled for the sink member (their own names): the fold that
    completes a row takes the sink step. Without it the kernels, the launch and every bit are those of the class without
    sinks. Both hold for every cache format; ``vs`` multiplies the output alone, never the LSE."""
    from .blocks.compile import get_compiled_attention
    from .fixup import MAX_GRID_Y, get_fixup
    from .spec import TILE_KEYS

    total_q, Hq, D = q.shape
    lowbit = kv_fmt != "bf16"
    fp4 = kv_fmt == "nvfp4"
    th = kv_fmt in TH_KV_FMTS
    # the Swaps and gather bodies have no conversion stage: a low-bit plan is the row body's
    assert not lowbit or planned.body == "row", (kv_fmt, planned.body)
    if lowbit:
        k_cache = k_cache.view(torch.uint8)
        v_cache = v_cache.view(torch.uint8)
    W = cache_width(D, kv_fmt)
    if fp4:
        assert k_sf is not None and v_sf is not None
        k_sf, v_sf = k_sf.view(torch.uint8), v_sf.view(torch.uint8)
    elif th:
        assert k_sf is not None and v_sf is not None
        k_sf = _sf_view(k_sf, kv_layout, ragged)
        v_sf = _sf_view(v_sf, kv_layout, ragged)
    else:
        k_sf = v_sf = _dummy(q.device)
    if ragged:
        page = TILE_KEYS
        Hkv = k_cache.shape[1] if kv_layout == "NHD" else k_cache.shape[0]
        kv_k = _kv_view_ragged(k_cache, kv_layout, Hkv, W)
        kv_v = _kv_view_ragged(v_cache, kv_layout, Hkv, W)
        if fp4:
            k_sf = _kv_view_ragged(k_sf, kv_layout, Hkv, D // SF_BLOCK)
            v_sf = _kv_view_ragged(v_sf, kv_layout, Hkv, D // SF_BLOCK)
    else:
        page = k_cache.shape[1] if kv_layout == "NHD" else k_cache.shape[2]
        Hkv = k_cache.shape[2] if kv_layout == "NHD" else k_cache.shape[1]
        kv_k = _kv_view(k_cache, kv_layout, Hkv, page, W)
        kv_v = _kv_view(v_cache, kv_layout, Hkv, page, W)
        if fp4:
            k_sf = _kv_view(k_sf, kv_layout, Hkv, page, D // SF_BLOCK)
            v_sf = _kv_view(v_sf, kv_layout, Hkv, page, D // SF_BLOCK)
    g = Hq // Hkv
    plan = planned.plan
    fixed = planned.fixed
    # the in-place fills below run under inference mode: legal for the caller's buffers whichever side of it made them
    if fixed is not None and fixed.null_requests:
        # a request without keys has no unit: its rows hold what the class gives on the init state (null_row_values: zeros
        # and an LSE of -inf, or of the sink alone), written here ahead of the kernels. The launch is the same for every
        # plan, so the captured graph fills every row whatever the batch and the kernels rewrite the rows with keys
        with torch.inference_mode():
            o_null, lse_null = null_row_values(sinks, lse_mode)
            if sinks is None:
                out.zero_()
                if lse_mode:
                    lse.fill_(lse_null)
            else:
                out.copy_(o_null.to(out.dtype)[None, :, None].expand_as(out))
                if lse_mode:
                    lse.copy_(lse_null.expand_as(lse))
    elif planned.null_rows is not None:
        # an eager plan with requests without keys: only their rows are filled, and a plan without any pays nothing
        with torch.inference_mode():
            o_null, lse_null = null_row_values(sinks, lse_mode)
            if sinks is None:
                out.index_fill_(0, planned.null_rows, o_null)
                if lse_mode:
                    lse.index_fill_(0, planned.null_rows, lse_null)
            else:
                out[planned.null_rows] = o_null.to(out.dtype)[:, None]
                if lse_mode:
                    lse[planned.null_rows] = lse_null
    if total_q == 0 or (fixed is None and plan.num_units == 0):
        return out  # nothing to compute: no TMA descriptor over an empty query extent
    assert plan.g == g
    q_view = q.permute(2, 1, 0)  # (D, Hq, total_q)
    o_view = out.view(total_q * Hq, D)
    lse_view = lse.view(-1) if lse_mode else planned.lse_unused
    with_sinks = sinks is not None
    sink_view = sinks if with_sinks else planned.lse_unused
    if keys_are_data(planned.mask_mode):
        # these classes have no sink member: their kernels take the row-visibility table in the sinks' place -- the
        # descriptor table of an eager plan (the blocks follow the unit rows), a fixed launch's key table
        assert not with_sinks
        row_body_sink = fixed.key_table if fixed is not None else planned.desc
    else:
        row_body_sink = sink_view
    # the TVM-FFI object takes torch tensors (views with their strides) and Python scalars
    sm = device_sm_count(q.device)
    grid = (
        config.grid
        if config.grid
        else (getattr(plan, "grid", 0) or min(plan.num_units, sm))
    )  # the planner's grid (Swaps batches: plan.swaps_unit_kinds) unless the configuration fixes one
    grid = max(1, min(grid, plan.num_units))
    assert planned.fold_counters is not None and planned.scratch is not None, (
        "plan_attention must be called with the same (FMHA) config"
    )
    mask_mode = (
        planned.mask_mode
    )  # a compile-time constant of every kernel (the causal bodies are untouched)
    # a fixed launch's kernels read their counts from the plan's table; the others take them as arguments and are handed
    # an int32 tensor they never read
    counts = planned.counts if fixed is not None else planned.fold_counters
    is_fixed = fixed is not None
    if (
        fixed is not None
    ):  # the kernel and the grid of the fixed launch, whatever the plan
        grid, n_pad = fixed.grid, fixed.n_pad
    else:
        # a mode whose keys are data: the row body alone implements it (small units take its replicated rows); a low-bit
        # cache: the row body with the conversion stage
        n_pad = (
            swaps_n_pad(plan)
            if (
                config.small == "swap"
                and D in SWAPS_DIMS
                and not keys_are_data(mask_mode)
                and not lowbit
            )
            else 0
        )
    if n_pad:  # every unit has <= 32 live rows: the Swaps-AB kernel (same descriptors, same bits)
        from .swaps.compile import get_compiled_swaps

        from .swaps.operands import arch_smem_cap

        from ...utils import device_support_pdl

        pdl = device_support_pdl(q.device) if enable_pdl is None else bool(enable_pdl)
        # the ring depth follows the execution device's shared memory: part of the kernel's identity, in-process and on disk
        kernel = get_compiled_swaps(
            D,
            g,
            page,
            n_pad,
            ragged,
            arch_smem_cap(q.device),
            pdl,
            mask_mode=mask_mode,
            sinks=with_sinks,
            fixed=is_fixed,
            gather=planned.body == "gather",
        )
        kernel(
            q_view,
            kv_k,
            kv_v,
            o_view,
            lse_view,
            sink_view,
            planned.ws,
            planned.groups,
            planned.fold_counters,
            planned.desc,
            kv_indices,
            float(c),
            float(-c),
            int(window_left),
            int(plan.num_units),
            counts,
            int(grid),
            int(lse_mode),
        )
    else:
        from .blocks.operands import arch_smem_cap as row_arch_smem_cap

        # the smem plan is sized for the execution device's shared memory: part of the kernel's identity, in-process and on disk
        cap = row_arch_smem_cap(q.device)
        n_launch = getattr(plan, "num_launch", None) if config.q2 else None
        # the row maximum's placement: part of the kernel's identity. The token-head-scale classes take the maximum of the SCALED
        # scores, which the softmax forms in registers: the TMEM load's own maximum is not theirs
        hwm = hw_row_max_enabled(q.device, D) and not th
        if (
            config.q2 and n_launch is None
        ):  # too few units to pair: the one-warpgroup body with its default ring (same bits)
            kernel = get_compiled_attention(
                D,
                g,
                page,
                DEFAULT_RING[D],
                1,
                False,
                ragged,
                hwm,
                cap,
                kv_fmt=kv_fmt,
                v_sf_swizzled=v_sf_swizzled,
                mask_mode=mask_mode,
                sinks=with_sinks,
                fixed=is_fixed,
            )
        else:
            kernel = get_compiled_attention(
                D,
                g,
                page,
                config.kv_slots,
                config.softmax_wgs,
                config.q2,
                ragged,
                hwm,
                cap,
                kv_fmt=kv_fmt,
                v_sf_swizzled=v_sf_swizzled,
                mask_mode=mask_mode,
                sinks=with_sinks,
                fixed=is_fixed,
            )
        if (
            n_launch is not None and fixed is None
        ):  # the paired placement walks pairs of units
            grid = max(
                1, min(config.grid if config.grid else min(n_launch, sm), n_launch)
            )
        if (
            planned.scratch.numel() > 1 and fixed is None
        ):  # O_m in the per-CTA global scratch: om_scratch_blocks(D) blocks per CTA
            from .blocks.operands import om_scratch_blocks

            grid = max(
                1,
                min(grid, planned.scratch.numel() // (om_scratch_blocks(D) * 128 * D)),
            )
        kernel(
            q_view,
            kv_k,
            kv_v,
            k_sf,
            v_sf,
            o_view,
            lse_view,
            row_body_sink,
            planned.ws,
            planned.scratch,
            planned.groups,
            planned.fold_counters,
            planned.desc,
            kv_indptr,
            kv_indices,
            float(c),
            float(-c),
            float(vs),
            int(window_left),
            int(n_launch if n_launch is not None else plan.num_units),
            counts,
            int(grid),
            int(lse_mode),
        )
    fx = [] if fixed is not None else plan.fixup_groups
    if fixed is not None:
        # always launched when a plan of this geometry can hold a fixup group, over the capacity's grid: the blocks beyond
        # the plan's groups fold nothing
        if fixed.fixup_cap:
            get_fixup(
                D,
                g,
                scaled=lowbit and not th,
                mask_mode=mask_mode,
                sinks=with_sinks,
                fixed=True,
            )(
                planned.ws,
                o_view,
                lse_view,
                sink_view,
                planned.fixup_groups,
                float(c),
                float(-c),
                float(vs),
                int(window_left),
                int(Hq),
                0,
                counts,
                int(fixed.fixup_grid_y),
                int(fixed.rows_max),
                int(lse_mode),
            )
    elif fx:
        max_rows = max(gr[1] for gr in fx)
        get_fixup(
            D, g, scaled=lowbit and not th, mask_mode=mask_mode, sinks=with_sinks
        )(
            planned.ws,
            o_view,
            lse_view,
            sink_view,
            planned.fixup_groups,
            float(c),
            float(-c),
            float(vs),
            int(window_left),
            int(Hq),
            int(len(fx)),
            counts,
            int(min(len(fx), MAX_GRID_Y)),
            int(max_rows),
            int(lse_mode),
        )
    return out


def attention_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_page_len: torch.Tensor,
    sm_scale: Optional[float] = None,
    window_left: int = -1,
    kv_layout: str = "NHD",
    out: Optional[torch.Tensor] = None,
    config: Optional[AttnConfig] = None,
    workspace: Optional[torch.Tensor] = None,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
    kv_cache_sf: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    v_sf_swizzled: bool = False,
    use_token_head_sf: bool = False,
    *,
    causal: bool = True,
    lse: Optional[torch.Tensor] = None,
    return_lse: bool = False,
    lse_base: str = "log2",
    sinks: Optional[torch.Tensor] = None,
):
    """Single-call paged attention (prefill and decode alike; causal, bottom-right aligned, or with ``causal=False`` the
    non-causal class: every token sees its request's whole key range); ``(out, lse)`` with ``return_lse``; ``sinks`` as in
    ``run_attention``. Both members exist in either mask mode and for every cache format. An fp8 cache runs the fp8-KV class of
    its dtype with the per-tensor ``k_scale`` / ``v_scale``, or with ``use_token_head_sf`` the token-head-scale class with the
    float32 ``kv_cache_sf=(k_sf, v_sf)``; a uint8 (NVFP4) cache the NVFP4-KV class with its ``kv_cache_sf``."""
    total_q, Hq, D = q.shape
    page = k_cache.shape[1] if kv_layout == "NHD" else k_cache.shape[2]
    Hkv = k_cache.shape[2] if kv_layout == "NHD" else k_cache.shape[1]
    sm_scale = float(sm_scale) if sm_scale is not None else 1.0 / math.sqrt(D)
    planned = plan_attention(
        qo_indptr,
        kv_indptr,
        kv_last_page_len,
        Hq,
        Hkv,
        D,
        page,
        window_left,
        config,
        workspace,
        q.device,
        kv_fmt=kv_format(k_cache.dtype, use_token_head_sf),
        causal=causal,
    )
    return run_attention(
        planned,
        q,
        k_cache,
        v_cache,
        kv_indptr,
        kv_indices,
        sm_scale,
        window_left,
        kv_layout,
        out,
        config,
        lse=lse,
        return_lse=return_lse,
        lse_base=lse_base,
        sinks=sinks,
        k_scale=k_scale,
        v_scale=v_scale,
        kv_cache_sf=kv_cache_sf,
        v_sf_swizzled=v_sf_swizzled,
    )
