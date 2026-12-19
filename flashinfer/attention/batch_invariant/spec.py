# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Canonical dataflow of paged-KV attention: the classes ``attn.bf16.d<D>`` (causal), ``attn.bf16.d<D>.nc`` (non-causal),
``attn.bf16.d<D>.br`` (causal with a bidirectional key range per row) and ``attn.bf16.d<D>.mask`` (an explicit key set per row).

One dataflow, four ways of saying which keys a row sees (``MASK_MODES``). The mask mode is a class dimension, not a per-call
input. A row has a set of visible keys of its request; the tiles, the chunks, the online softmax and the merge are stated over
that set alone (``RowSpec.visible``): a key outside it is an absent leaf, a tile or a chunk without a visible key is dropped, and a
row without one outputs ``+0`` (``output_elem_or_zero``). The term of a row is a function of its own visible set, so two rows with
the same set have the same term whatever mode stated it (the receipts differ: a receipt names what a row MAY see):

* causal: the keys ``[lo, p + 1)`` of the row's position ``p`` (bottom-right aligned, ``lo`` from the optional sliding window);
* non-causal: every key of the row's request, ``[0, kv_len)`` (no window) -- the causal row at the request's last position;
* key ranges: the causal keys united with one key range ``[a, b)`` of the request -- a row with an empty range is the causal row,
  a row whose range is ``[0, kv_len)`` is the non-causal row;
* key set: the set is data (a custom attention mask) -- a row whose set is a causal range is the causal row, one whose set is
  every key of the request is the non-causal row, and one whose set is ``causal ∪ [a, b)`` is the key-range row
  (``RowSpec.as_key_set``).

The class is stated for finite bf16 operands: a non-finite Q / K / V value, or scaled scores outside the binary32 range, give
the NaN that fp32 softmax arithmetic gives (bit for bit, like every other value) and are not guarded against.

Everything numeric lives here once, parameterised by an ``fp`` backend (``TermAlgebra`` for the
symbolic spec and the Lean coupling, ``CuteF32`` inside the kernel). Per logical row ``(p, h)`` with visible keys ``[lo, L)``:

* the score of key ``k`` is the GEMM's ``kfold`` over ``D`` (opaque ``MMA16`` K-steps, ascending);
* a KV **tile** (``T`` keys at an absolute multiple of ``T``) is one step of a ``fold`` on the state
  ``(m, l, O[d])``: the tile's row maximum and row sum are the engine's ``pairwise`` reductions over
  the key digit (``rowmax_reduction``, ``rowsum_reduction``), the rescale ``alpha`` and the
  probabilities are ``EX2`` of ``.rn`` terms (``tile_step``), and ``O`` advances by the opaque PV MMA
  fold from ``mul(O, alpha)`` (``pv_fold``);
* a **chunk** (``C`` keys at an absolute multiple of ``C``) is the tile fold from the init state; the
  chunks are folded in index order with ``merge`` from the same init state (the first present chunk
  is merged with it; absent chunks are dropped);
* the epilogue is ``cvt_bf16(add(mul(O, div(1, l)), +0))``;
* the LSE member (``lse_term``), a second output of the same row state: ``lse2 = add(mul(m, c), LG2(l))`` in base 2 and
  ``mul(lse2, LN2)`` in base e, with ``LG2 = lg2.approx.ftz.f32`` (opaque, like ``EX2``). It reads the ``(m, l)`` that
  normalise the output and has its own fingerprints (``lse_fingerprint``); the output terms do not contain it;
* attention sinks (``sink_merge``), the member of a call that passes ``sinks``: one more merge after the last chunk merge
  and before the epilogue, of the row state with a virtual key of head ``h`` whose logit is ``sinks[h]`` (natural-log units
  of the scaled score; ``sm_scale`` is not applied to it) and whose value is zero. In base-2 units, with ``LOG2E = fp32(log2 e)``:
  ``ms = mul(m, c)``, ``s2 = mul(sink, LOG2E)``, ``m' = fmax(ms, s2)``, ``nm = mul(m', -1)`` (exact),
  ``a = EX2(add(ms, nm))``, ``b = EX2(add(s2, nm))``, ``l' = fma(l, a, b)``; the epilogue is
  ``cvt_bf16(add(mul(O, mul(a, div(1, l'))), +0))`` and the LSE member ``add(m', LG2(l'))`` (``m'`` is already scaled).
  The step is taken once per row whatever the tiling, the unit kind and the kernel body; a row without sinks does not
  take it (the terms above, unchanged), so the sink member has its own fingerprints (``sink_fingerprint``).
  ``sink = -inf`` gives ``b = +0``, ``a = 1`` and the bits of the row without sinks; a finite sink so large that ``a``
  underflows gives ``+0`` outputs, as long as its base-2 value ``s2`` is finite; a ``+inf`` or NaN sink gives NaN
  (``b = EX2(add(+inf, -inf))``), like any non-finite operand. The step works on ``s2``, so a finite sink whose ``s2``
  overflows binary32 (a magnitude above about ``FLT_MAX / log2 e``, ``2.36e38``) is the sink of that infinity: NaN above,
  the bits of the row without sinks below.

Both members read a row's final ``(m, l)`` and nothing else, so they exist in both mask modes: under the non-causal class
every query row of a request folds the same keys ``[0, kv_len)``, its LSE depends on the request's key count, its head and its
own query alone, and the sink joins that key set. The members of the two classes are different terms with their own
fingerprints (``attn-bf16-d<D>-nc-lse-<base>-...``, ``attn-bf16-d<D>-nc-sink-...``, ``attn-bf16-d<D>-nc-sink-lse-<base>-...``).

Tile and chunk boundaries are absolute, ``T`` and ``C`` are functions of ``D`` only, so decode at
position ``p`` and prefill of the token at position ``p`` build the same term (R4), and nothing in
the term depends on the batch, the page table or the configuration (R2, R3).

The fp8-KV classes ``attn.e4m3kv.d<D>`` / ``attn.e5m2kv.d<D>`` (``KV_FMTS``) are the same dataflow over an fp8 K / V cache
with the two per-tensor scales of FlashInfer's ``k_scale`` / ``v_scale``: every K and V leaf is the cache's fp8 value
widened to bf16 exactly (``kv_widen``: every e4m3 / e5m2 value is a bf16 value, so the widening is a bit movement, not a
rounding step), ``c = fp32(sm_scale * k_scale * log2(e))`` is formed once on the host in double precision and rounded once
to binary32 (``scale_log2``: the key scale enters the chain through the one constant every exponent argument is formed
with, as the GEMM's fp8 chain takes its scale through one ``mul.rn``), and the epilogue multiplies by the value scale once
before the single rounding: ``cvt_bf16(add(mul(mul(O, div(1, l)), v_scale), +0))``. Different leaves and a different
chain: different classes and fingerprints; the bf16 class is unchanged.

The NVFP4-KV class ``attn.nvfp4kv.d<D>`` takes the cache as e2m1 nibbles with one e4m3 block scale per 16 elements along the
head dim (FlashInfer's NVFP4 paged KV cache and its ``kv_cache_sf``) and the same two per-tensor scales: every K and V leaf is
``dq4(values, block_scale)`` -- the e2m1 values times their block scale, a product of at most six significant bits within the
bf16 range, so the leaf is an exact bf16 value and no rounding step enters the term -- and the chain is the fp8-KV classes'
(the key scale inside ``c``, one ``mul.rn`` by the value scale before the rounding). The layout the block scales are stored in
(linear, or the V scales of a paged cache in the 4-token swizzle: ``engine.check_v_sf_layout``) is an address of a leaf, not a
part of it: one class and one fingerprint for both.

The token-head-scale classes ``attn.e4m3kv_th.d<D>`` / ``attn.e5m2kv_th.d<D>`` (``TH_KV_FMTS``) take an fp8 cache with one
binary32 scale per (token, KV head) for K and one for V (FlashInfer's ``use_token_head_sf`` layout). K and V stay exact: every
K and V leaf is the fp8 value widened to bf16 exactly, as in the fp8-KV classes, and each scale enters ONCE PER KEY, outside
the element-wise path:

* the score of key ``k`` is ``s'_k = mul(s_k, ks_k)`` (``scaled_score``): the fold over the exactly widened key, then one
  ``mul.rn`` by the key's scale in binary32. The tile step is the bf16 class's over the scaled scores -- the row maximum,
  ``alpha``, the probabilities and the row sum -- with ``c = fp32(sm_scale * log2(e))`` (no scale folded into it);
* the PV operand of key ``k`` is ``P'_k = cvt_bf16(mul(p_k, vs_k))`` (``scaled_prob``): the probability times the key's value
  scale in binary32, then the single rounding to bf16 that forms the operand. A masked key's operand is ``+0`` whatever its
  scale. The row sum ``l`` adds the UNSCALED ``p_k``, so the normaliser is the bf16 class's;
* the epilogue is the bf16 class's, ``cvt_bf16(add(mul(O, div(1, l)), +0))``: no scale after the fold.

The scale of the scores is applied before the mask (a masked key has no score term at all) and before the maximum, so the
form costs one multiply per key and feeds the unchanged step; folding the scale into a per-key constant ``c_k`` instead
would need the scaled score for the maximum anyway. With every scale equal to 1 the two multiplies are identities and the
class's output is the fp8-KV class's with ``k_scale = v_scale = 1``.

The scales are inputs of the class like the cache bytes, and the two multiplies apply to every value: a zero key scale gives
a zero score, a negative one flips the score's sign; a zero value scale removes the key's contribution to ``O`` (not to
``l``), a negative one flips it; products below the binary32 or bf16 normal range round to subnormals or to zero by the
operation that forms them. The class is stated, like the bf16 class, for finite operands: finite scales on visible keys,
scaled scores whose products with ``c`` are binary32 numbers, and operands ``P'`` that stay finite in bf16 (``|p_k vs_k|``
below ``(2 - 2^-8) * 2^127``; every ``|vs_k|`` up to the largest bf16 qualifies since ``p_k <= 1``). A non-finite scale on a
visible key, or an overflow, gives the NaN / infinity the arithmetic gives and is not guarded against; the scales of masked
keys never enter the term.

Two floors of the term bound what value scales can express, and both are the term's, not a kernel's: ``EX2`` returns ``+0``
below ``2^-126``, so a key whose scaled score is more than ``126 / c`` below the row's maximum has the operand ``+0`` and
adds nothing however large its value scale; and an operand below the bf16 normal range (``|p_k vs_k| < 2^-126``) keeps
at most its subnormal bits. A row whose value scales span more than the weights' ``2^126`` is therefore not the exact sum
of its keys' scaled values; within those floors every key's contribution carries the bf16 rounding of its operand.

The low-bit-KV classes are stated, like the bf16 class, for finite cache values: the non-finite fp8 codes (the e4m3 NaN, the
e5m2 infinities and NaNs; an e4m3 NaN block scale) are widened like any code -- a NaN stays a NaN, an infinity an infinity --
and then give what fp32 softmax arithmetic gives for a non-finite operand; nothing on the device checks for them. The scales
are checked on the host (``engine.check_sm_scale`` / ``engine.check_v_scale``): ``c`` a normal binary32 number, the key scale
a positive binary32 number, the value scale finite and nonzero in binary32.

The LSE member and the sink member exist in every low-bit-KV class, in both mask modes, because both read the row's final
``(m, l)`` and the scales of these classes are already where those two need them:

* the per-tensor key scale is inside ``c``, so ``lse2 = add(mul(m, c), LG2(l))`` is the LSE of the scaled scores
  ``sm_scale * k_scale * (q . K)`` and the sink step's ``ms = mul(m, c)`` is the row maximum in the units of the sink logit;
  the token-head-scale classes' ``m`` and ``l`` are formed from the scaled scores ``mul(s_k, ks_k)``, with the same result;
* the value scales never enter ``(m, l)``: the per-tensor value scale multiplies the normalised output once, after the
  normaliser -- ``div(1, l)``, or with sinks ``mul(a, div(1, l'))`` (``output_elem_sink``) -- and the token-head value scales
  multiply the PV operands while ``l`` adds the unscaled probabilities. The LSE is therefore independent of every value scale,
  and the sink (a key of zero value) adds to the denominator alone.

The members' terms differ from the bf16 class's by the leaves and the scales, so they have their own fingerprints
(``lse_fingerprint`` / ``sink_fingerprint`` with ``kv_fmt``: ``attn-<kv>-d<D>-[nc-][sink-]lse-<base>-...``,
``attn-<kv>-d<D>-[nc-]sink-...``).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

from ...batch_invariant import canon
from ...batch_invariant.fp_interface.term import to_f32
from ...batch_invariant.canon import Digit, Reduction
from ...gemm.batch_invariant.spec import MMA_OP as _GEMM_MMA_OP
from ...gemm.batch_invariant.spec import reduction as gemm_kfold
from ...batch_invariant.fp_interface.term import Term, TermAlgebra

# ----------------------------------------------------------------------------- the class constants

TILE_KEYS = 128  # T: keys per KV tile (the N extent of one QK^T MMA tile)
MMA_K = 16  # bf16 K extent of one tcgen05.mma step (shared with the GEMM)
FLT_MAX = 3.4028234663852886e38  # the largest binary32 number
FLT_MIN = 1.1754943508222875e-38  # the smallest normal binary32 number
MMA_OP = _GEMM_MMA_OP  # "mma_bf16_k16": the same opaque instruction family as the GEMM
HEAD_DIMS = (
    64,
    128,
    256,
)  # the classes attn.bf16.d64 / d128 / d256 (one class per (D, C(D)))
NEG_INF = float("-inf")
LN2 = to_f32(math.log(2.0))  # fp32(ln 2): the constant of the base-e LSE member
LOG2E = to_f32(
    1.0 / math.log(2.0)
)  # fp32(log2 e): a sink logit in the fold's base-2 units
LSE_BASES = ("log2", "ln")
KV_FMTS = (
    "bf16",
    "e4m3",
    "e5m2",
    "nvfp4",
    "e4m3th",
    "e5m2th",
)  # the K / V cache formats: the bf16 class, the two fp8-KV classes, the NVFP4-KV class, the two token-head-scale classes
LOWBIT_KV_FMTS = ("e4m3", "e5m2", "nvfp4", "e4m3th", "e5m2th")
FP8_KV_FMTS = ("e4m3", "e5m2")
TH_KV_FMTS = {
    "e4m3th": "e4m3",
    "e5m2th": "e5m2",
}  # the token-head-scale classes and the fp8 format of their cache
SF_BLOCK = (
    16  # NVFP4: elements per e4m3 block scale along the head dim (one MMA K-step)
)

# what a row sees (``mask_mode``): the declared values of the one mode switch every signature of the kernels, the planner and the
# fold takes by keyword. A mode names where a row's visible keys come from; the tiles, the chunks, the tile step and the merge are
# the same dataflow under every mode
MASK_CAUSAL = "causal"  # the keys [max(0, p - window_left), p] of the row's position
MASK_NON_CAUSAL = "non_causal"  # every key [0, kv_len) of the row's request (no window)
MASK_KEY_RANGES = "key_ranges"  # the causal keys united with one key range [a, b) per row (data: bidirectional ranges)
MASK_KEY_SET = "key_set"  # an explicit key set per row (data: a custom mask)
MASK_MODES = (MASK_CAUSAL, MASK_NON_CAUSAL, MASK_KEY_RANGES, MASK_KEY_SET)


def check_mask_mode(mask_mode: str) -> str:
    if mask_mode not in MASK_MODES:
        raise ValueError(f"mask_mode {mask_mode!r}: one of {MASK_MODES}")
    return mask_mode


def mask_mode_of_causal(causal: bool) -> str:
    """The mode a ``causal`` flag names: the two modes whose visible keys follow from the request metadata alone. The callers'
    ``causal`` / ``is_causal`` argument is mapped here once; below the wrappers every signature takes ``mask_mode``."""
    return MASK_CAUSAL if causal else MASK_NON_CAUSAL


CHUNK_LEN = 512  # C: keys per chunk (4 tiles) -- a class constant (another C would be a different class)
CHUNK_LEN_OF = {
    64: CHUNK_LEN,
    128: CHUNK_LEN,
    256: CHUNK_LEN,
}  # C(D): the chunk length per head dim (a class parameter per D; all 512)


def chunk_len(D: int, L: Optional[int] = None) -> int:
    """The chunk length of the class: a function of the head dim ONLY (I5). ``L``, the token's own
    kv length ``p + 1``, is accepted so that a KV-length bucket rule can be introduced later as a
    *new class* without changing call sites; the rule ignores it. Never a function of the
    batch, the request's total length, the SM count or the configuration.

    ``C = 512`` (rather than ``1024``): a B = 1 decode step has ``Hkv x ceil(L / C)``
    work units, so halving ``C`` doubles its parallelism at the cost of one more chunk merge per 1024 keys
    (prefill) and twice the split workspace. Every output bit of the class changes with ``C``
    (``RLK.Attn.output_depends_on_C``); the fingerprint records it. ``C`` is a class parameter PER HEAD DIM
    (``CHUNK_LEN_OF``): D = 64 and D = 256 take the same 512 (the D = 256 body's merged chunk state
    lives in a per-CTA global scratch because TMEM holds no second 256-column accumulator, which made a longer
    C a candidate there; the common constant was kept)."""
    assert D in HEAD_DIMS, D
    return CHUNK_LEN_OF[D]


def tiles_per_chunk(D: int) -> int:
    return chunk_len(D) // TILE_KEYS


def d_steps(D: int) -> int:
    return D // MMA_K


def kv_tag(kv_fmt: str) -> str:
    """The class tag of a KV format: ``bf16``, ``e4m3kv``, ``e5m2kv``, ``nvfp4kv``, ``e4m3kv_th``, ``e5m2kv_th``."""
    assert kv_fmt in KV_FMTS, kv_fmt
    if kv_fmt == "bf16":
        return "bf16"
    if kv_fmt in TH_KV_FMTS:
        return f"{TH_KV_FMTS[kv_fmt]}kv_th"
    return f"{kv_fmt}kv"


def class_name(kv_fmt: str = "bf16") -> str:
    """The class family behind a KV format: ``attention.bf16``, ``attention.e4m3kv``, ``attention.e5m2kv``,
    ``attention.nvfp4kv``, ``attention.e4m3kv_th``, ``attention.e5m2kv_th``."""
    return f"attention.{kv_tag(kv_fmt)}"


def scale_log2(sm_scale: float, k_scale: float = 1.0) -> float:
    """``c = fp32(sm_scale * k_scale * log2(e))``: formed on the host in double precision and rounded ONCE to
    binary32; the kernel and the CPU model receive exactly this value (and ``-c``). ``k_scale`` is the fp8-KV classes'
    per-tensor key scale (1.0 for the bf16 class: the product is then ``sm_scale * log2(e)`` exactly as before). ``OverflowError``
    when the product is not a binary32 number (``struct.pack`` returns ``inf`` for it on some CPython versions and raises on others)."""
    c = float(sm_scale) * float(k_scale) * (1.0 / math.log(2.0))
    if not abs(c) <= FLT_MAX:
        raise OverflowError(
            f"sm_scale {sm_scale}: sm_scale * log2(e) is outside the binary32 range"
        )
    return to_f32(c)


# ----------------------------------------------------------------------------- the row and its tiles


@dataclass(frozen=True)
class RowSpec:
    """One logical row and its visible keys, stated in one of the four modes (``mask_mode``): the causal keys
    ``[lo_causal, p + 1)`` of the query position ``p`` (0-based, absolute in the KV sequence; ``lo_causal = max(0, p -
    window_left)``); every key ``[0, kv_len)`` of the request (``causal=False``: the position only names the row and a window is not
    a parameter of that class); the causal keys united with the bidirectional range ``brange = (a, b)`` (the keys ``[a, b)``;
    ``a >= b``: no range, the causal row); or the explicit set ``keys`` over the request's ``kv_len`` keys. ``[lo, L)`` is the hull
    of the keys the row may see; ``row`` names the row (query token and head) in the leaf terms."""

    p: int
    window_left: int = -1
    row: int = 0  # the row's identity in the leaf terms (query token / head index)
    causal: bool = True
    kv_len: Optional[int] = (
        None  # the request's key count (non-causal: the visible range is [0, kv_len); with ``keys``: the set's universe)
    )
    keys: Optional[FrozenSet[int]] = (
        None  # the key-set mode: the row's visible keys; ``p`` and ``window_left`` are then unused
    )
    brange: Optional[Tuple[int, int]] = (
        None  # the key-ranges mode: the bidirectional range [a, b) next to the causal keys
    )

    def __post_init__(self) -> None:
        assert self.keys is None or self.brange is None, (
            "a row states its keys as a set or as causal keys with a range, not both"
        )
        if not self.causal:
            assert self.keys is None and self.brange is None, (
                "a non-causal row sees every key of its request: it takes no key set and no range"
            )
            assert self.kv_len is not None and self.kv_len >= 1, (
                "a non-causal row needs the request's kv_len (at least one key)"
            )
            assert self.window_left < 0, (
                "window_left is not a parameter of the non-causal class"
            )
        if self.keys is not None:
            assert self.kv_len is not None and self.kv_len >= 1, (
                "a row with an explicit key set needs the request's kv_len (at least one key)"
            )
            assert all(0 <= k < self.kv_len for k in self.keys), (
                "the key set is a subset of [0, kv_len)"
            )

    @property
    def mask_mode(self) -> str:
        """The mode that states this row's keys (``MASK_MODES``)."""
        if self.keys is not None:
            return MASK_KEY_SET
        if self.brange is not None:
            return MASK_KEY_RANGES
        return MASK_CAUSAL if self.causal else MASK_NON_CAUSAL

    @property
    def range_keys(self) -> Optional[Tuple[int, int]]:
        """The row's range ``(a, b)`` when it holds a key, else ``None``."""
        if self.brange is None:
            return None
        a, b = self.brange
        assert a >= 0, self.brange
        return (a, b) if a < b else None

    @property
    def lo_causal(self) -> int:
        return 0 if self.window_left < 0 else max(0, self.p - self.window_left)

    @property
    def L(self) -> int:
        """One past the last key the row may see (the hull's end; the request's ``kv_len`` for a non-causal row and a key set)."""
        if not self.causal or self.keys is not None:
            assert self.kv_len is not None
            return self.kv_len
        r = self.range_keys
        return self.p + 1 if r is None else max(self.p + 1, r[1])

    @property
    def lo(self) -> int:
        """The first key the row may see (the hull's start)."""
        if not self.causal or self.keys is not None:
            return 0
        r = self.range_keys
        return self.lo_causal if r is None else min(self.lo_causal, r[0])

    def visible(self, k: int) -> bool:
        """THE visibility predicate: every mode's rows enter the dataflow through it alone."""
        if self.keys is not None:
            return k in self.keys
        if not self.causal:
            return 0 <= k < self.L
        r = self.range_keys
        return self.lo_causal <= k <= self.p or (r is not None and r[0] <= k < r[1])

    def key_set(self) -> FrozenSet[int]:
        """The row's visible keys as a set."""
        return frozenset(k for k in range(self.lo, self.L) if self.visible(k))

    def as_key_set(self, kv_len: Optional[int] = None) -> "RowSpec":
        """The key-set row with this row's visible set (over ``kv_len`` keys; the hull's end by default): the same term, since the
        dataflow reads ``visible`` alone."""
        return RowSpec(
            p=self.p,
            window_left=self.window_left,
            row=self.row,
            kv_len=self.L if kv_len is None else kv_len,
            keys=self.key_set(),
        )


def visible_keys(row: RowSpec, t: int, T: int = TILE_KEYS) -> List[int]:
    """The visible absolute keys of tile ``t`` for ``row`` (empty = the tile is absent)."""
    a, b = max(row.lo, t * T), min(row.L, (t + 1) * T)
    return [k for k in range(a, b) if row.visible(k)]


def present_chunks(row: RowSpec, D: int) -> List[int]:
    C = chunk_len(D, row.L)
    return [
        j
        for j in range(row.lo // C, -(-row.L // C))
        if any(
            row.visible(k) for k in range(max(row.lo, j * C), min(row.L, (j + 1) * C))
        )
    ]


# ----------------------------------------------------------------------------- the engine reductions


def rowmax_reduction(T: int, leaf: Callable[[Any, int], Any]) -> Reduction:
    """``fmax`` over the keys of one tile. ``leaf(fp, k)`` returns the score term/value of key
    ``k`` (0 .. T-1 inside the tile) or ``None`` when the key is masked."""
    key = Digit(
        "key",
        T,
        "pairwise",
        combine=lambda fp, a, b: fp.fmaxc(a, b),
        identity_note="fmax(v, -inf) == v for every non-NaN v: -inf is a global identity of the join "
        "(max.f32 is the join of the total order -inf < .. < -0 < +0 < .. < inf on sm_107)",
    )
    return Reduction(
        f"attn.rowmax[T={T}]", (key,), lambda fp, idx: leaf(fp, idx["key"])
    )


def rowsum_reduction(T: int, leaf: Callable[[Any, int], Any]) -> Reduction:
    """``add`` over the keys of one tile. ``leaf(fp, k)`` returns the probability term/value
    ``p_k`` or ``None`` when the key is masked."""
    key = Digit(
        "key",
        T,
        "pairwise",
        combine=lambda fp, a, b: fp.add(a, b),
        identity_note="add(v, +0) == v for v != -0; every leaf is ex2(.) >= +0 and no partial sum is -0",
    )
    return Reduction(
        f"attn.rowsum[T={T}]", (key,), lambda fp, idx: leaf(fp, idx["key"])
    )


def reduce_keys(
    red: Reduction,
    fp,
    placement: Optional[canon.Placement] = None,
    peers: Optional[canon.Peers] = None,
    loader: Optional[Callable[[tuple], Any]] = None,
):
    """The tile's key reduction: the canonical term when no placement is given (spec, CPU model),
    or the engine's plan executed with the caller's loader and peers (the kernel)."""
    if placement is None:
        return red.canonical(fp)
    p = canon.plan(red, placement)
    assert loader is not None and peers is not None
    state, start = canon.init_state(p, fp, loader)
    return canon.run(p, state, start, peers, fp)


# ----------------------------------------------------------------------------- the arithmetic (written once)


@dataclass(frozen=True)
class State:
    """The online-softmax state of one row for one output element ``d``: running maximum ``m``
    (unscaled), running sum ``l``, accumulator ``O[d]``. ``m = -inf, l = +0, O = +0`` is the init."""

    m: Any
    l: Any
    o: Any


def init_state(fp) -> State:
    return State(fp.const(NEG_INF), fp.const(0.0), fp.const(0.0))


def kv_widen(fp, kv_fmt: str, leaf):
    """A K / V leaf of the fp8-KV classes: the cache's ``kv_fmt`` value widened to bf16 exactly (a bit movement: every e4m3
    / e5m2 value is a bf16 value). The bf16 class's leaves are the cache values themselves."""
    assert kv_fmt in FP8_KV_FMTS, kv_fmt
    return fp.op("kv_widen", kv_fmt, leaf)


def kv_dq4(fp, leaf, sf_leaf):
    """A K / V leaf of the NVFP4-KV class: the e2m1 values of the slice times their e4m3 block scales, exact in bf16 (at most
    six significant bits, within the bf16 exponent range), so the dequantization is a leaf, not a rounding step."""
    return fp.op("kv_dq4", leaf, sf_leaf)


def leaf_fmt(kv_fmt: str) -> str:
    """The format of the class's K / V leaves: the token-head-scale classes read their fp8 cache as the fp8-KV classes do."""
    return TH_KV_FMTS.get(kv_fmt, kv_fmt)


def scaled_score(fp, score, k: int):
    """The token-head-scale classes' score of key ``k``: ``mul(s_k, ks_k)``, one ``mul.rn`` of the fold over the exactly
    widened key by the key's binary32 scale. The tile step takes these scores (maximum, ``alpha``, probabilities, row sum)."""
    return fp.mul(score, fp.op("sfk_tok", k))


def scaled_prob(fp, prob, k: int):
    """The token-head-scale classes' PV operand of key ``k``: ``cvt_bf16(mul(p_k, vs_k))``, the probability times the key's
    binary32 value scale, then the operand's single rounding to bf16. The row sum keeps the unscaled ``p_k``."""
    return fp.cvt_out(fp.mul(prob, fp.op("sfv_tok", k)), "bf16")


def k_leaf(fp, t: int, k: int, kv_fmt: str):
    """The K (B) slice of score step ``t`` of key ``k`` in the class's format."""
    leaf = fp.op("b_cols", t, k)
    if kv_fmt in FP8_KV_FMTS:
        return kv_widen(fp, kv_fmt, leaf)
    assert kv_fmt == "nvfp4", kv_fmt
    return kv_dq4(fp, leaf, fp.op("sfb_cols", t, k))  # step t = block t of the head dim


def score_term(fp, row: RowSpec, k: int, D: int, kv_fmt: str = "bf16"):
    """``s_k``: the GEMM's K-fold over ``D`` (``D/16`` opaque ``MMA16`` steps from +0) for A row
    ``row.row`` and B column ``k``: the same reduction object as ``gemm.bf16.kfold[K=D]``. For the fp8-KV classes the B
    (key) slice of every step is the widened fp8 key (``kv_widen``): the same fold over different leaves."""
    if kv_fmt == "bf16":
        return gemm_kfold(D, row.row, k).canonical(fp)

    def leaf(fp_, idx):
        t = idx["kstep"]
        return fp_.op(
            "ab_kslice", fp_.op("a_rows", row.row, t), k_leaf(fp_, t, k, kv_fmt)
        )

    kstep = Digit(
        "kstep",
        d_steps(D),
        "fold",
        init=lambda fp_: fp_.const(0.0),
        step=lambda fp_, acc, tile: fp_.op(MMA_OP, acc, tile),
        identity_note="the same opaque bf16 K-step as gemm.bf16.kfold over exactly dequantized low-bit keys (no padded step: "
        "D is a multiple of 16)",
    )
    return Reduction(f"attn.{kv_tag(kv_fmt)}.score[K={D}]", (kstep,), leaf).canonical(
        fp
    )


def alpha_term(fp, m_old, m_new, c, nc):
    """``alpha = EX2(add(mul(m_old, c), mul(m_new, nc)))``: the rescale from the two ROUNDED products
    (``nc = -c`` exactly, so this is ``ms_old - ms_new``); an unchanged maximum gives ``add = +0`` and
    ``alpha = 1.0`` exactly, ``m_old = -inf`` gives ``EX2(-inf) = +0``."""
    return fp.ex2(fp.add(fp.mul(m_old, c), fp.mul(m_new, nc)))


def prob_term(fp, s, m_new, c, nc):
    """``p_k = EX2(fma(s_k, c, mul(m_new, nc)))``."""
    return fp.ex2(fp.fma(s, c, fp.mul(m_new, nc)))


def tile_stats(
    fp,
    m,
    l,
    scores: Sequence[Any],
    c,
    nc,
    placement=None,
    peers=None,
    loader_max=None,
    loader_sum=None,
):
    """The statistics part of one tile step for one row: ``scores[k]`` is the score of key ``k``
    of the tile or ``None`` when masked (at least one present). Returns
    ``(m_new, alpha, probs, l_new)`` with ``probs[k] = +0`` for masked keys."""
    T = len(scores)
    m_t = reduce_keys(
        rowmax_reduction(T, lambda fp_, k: scores[k]), fp, placement, peers, loader_max
    )
    m_new = fp.fmaxc(m, m_t)
    alpha = alpha_term(fp, m, m_new, c, nc)
    nms = fp.mul(m_new, nc)
    probs = [None if s is None else fp.ex2(fp.fma(s, c, nms)) for s in scores]
    r_t = reduce_keys(
        rowsum_reduction(T, lambda fp_, k: probs[k]), fp, placement, peers, loader_sum
    )
    l_new = fp.fma(l, alpha, r_t)
    return m_new, alpha, [fp.const(0.0) if q is None else q for q in probs], l_new


def pv_fold(fp, o_scaled, probs_bf16: Sequence[Any], v_slice: Callable[[int], Any]):
    """``O' = MMA16-fold over the tile's key-steps from ``o_scaled = mul(O, alpha)``: step ``j`` takes
    the bf16 P slice of keys ``16j .. 16j+15`` (masked keys carry ``+0``) and ``v_slice(j)``."""
    acc = o_scaled
    for j in range(len(probs_bf16) // MMA_K):
        p_slice = fp.op("p_slice", *probs_bf16[j * MMA_K : (j + 1) * MMA_K])
        acc = fp.op(MMA_OP, acc, fp.op("pv_kslice", p_slice, v_slice(j)))
    return acc


def v_leaf(fp, vt: int, d: int, kv_fmt: str = "bf16"):
    """The V slice of PV step ``vt`` for output column ``d``: the cache's bf16 values, the fp8 values widened exactly, the
    NVFP4 values times the keys' block scales of block ``d // 16``."""
    leaf = fp.op("v_slice", vt, d)
    if kv_fmt == "bf16":
        return leaf
    if kv_fmt in FP8_KV_FMTS:
        return kv_widen(fp, kv_fmt, leaf)
    return kv_dq4(fp, leaf, fp.op("sfv", vt, d // SF_BLOCK))


def tile_step(
    fp, st: State, tile: Dict[str, Any], c, nc, D: int, d: int, kv_fmt: str = "bf16"
) -> State:
    """One tile of the per-chunk fold (the ``tile`` digit's step). ``tile`` = ``{"t": abs tile index,
    "keys": visible absolute keys, "row": RowSpec}``."""
    row, t, keys, T = tile["row"], tile["t"], tile["keys"], tile["T"]
    th = kv_fmt in TH_KV_FMTS
    fmt = leaf_fmt(kv_fmt)
    scores = [
        score_term(fp, row, t * T + k, D, fmt) if (t * T + k) in keys else None
        for k in range(T)
    ]
    if th:
        scores = [
            None if s is None else scaled_score(fp, s, t * T + k)
            for k, s in enumerate(scores)
        ]
    m_new, alpha, probs, l_new = tile_stats(fp, st.m, st.l, scores, c, nc)
    if th:
        # a masked key's operand is +0 (its scale is not read); the row sum above took the unscaled probabilities
        probs_bf16 = [
            fp.cvt_out(q, "bf16") if s is None else scaled_prob(fp, q, t * T + k)
            for k, (q, s) in enumerate(zip(probs, scores, strict=True))
        ]
    else:
        probs_bf16 = [fp.cvt_out(q, "bf16") for q in probs]
    o_new = pv_fold(
        fp,
        fp.mul(st.o, alpha),
        probs_bf16,
        lambda j: v_leaf(fp, t * (T // MMA_K) + j, d, fmt),
    )
    return State(m_new, l_new, o_new)


def merge(fp, a: State, b: State, c, nc) -> State:
    """The ``chunk`` digit's step: merge the running state ``a`` with the finished chunk ``b``."""
    m = fp.fmaxc(a.m, b.m)
    nms = fp.mul(m, nc)
    a1 = fp.ex2(fp.add(fp.mul(a.m, c), nms))
    a2 = fp.ex2(fp.add(fp.mul(b.m, c), nms))
    return State(m, fp.fma(b.l, a2, fp.mul(a.l, a1)), fp.fma(b.o, a2, fp.mul(a.o, a1)))


def output_elem(fp, st: State, out_fmt: str = "bf16", v_scale=None):
    """``cvt(add(mul(O, div(1, l)), +0))``: a correctly rounded reciprocal, one multiply, and an
    ``add +0`` that makes the sign of an exact-zero accumulator unobservable. The fp8-KV classes multiply the normalised
    row by the per-tensor value scale once before the ``add`` and the single rounding: ``cvt(add(mul(mul(O, inv), v_scale), +0))``
    (``v_scale`` the binary32 value of the caller's ``v_scale``, a ``sym`` leaf of the term)."""
    inv = fp.div(fp.const(1.0), st.l)
    o = fp.mul(st.o, inv)
    if v_scale is not None:
        o = fp.mul(o, v_scale)
    return fp.cvt_out(fp.add(o, fp.const(0.0)), out_fmt)


def output_elem_or_zero(fp, st: Optional[State], out_fmt: str = "bf16", v_scale=None):
    """The output element of the explicit-key-set class: ``output_elem`` of the row's state, or ``cvt(+0)`` for a row without a
    visible key (``st`` is ``None``: no chunk is present, so there is no state to normalise). The rule is declared, not derived:
    the init state's ``mul(+0, div(1, +0))`` would be a NaN. The kernels take it from the row's own ``l`` (``l == +0`` exactly
    when no key of the row is visible: every present tile adds the probability of its maximum, ``ex2`` of a rounding
    residual), replacing the reciprocal by ``+0``."""
    if st is None:
        return fp.cvt_out(fp.const(0.0), out_fmt)
    return output_elem(fp, st, out_fmt, v_scale)


@dataclass(frozen=True)
class SinkState:
    """A row's statistics after the sink merge: the maximum ``m`` over the keys and the sink in scaled base-2 units, the
    sum ``l`` relative to it, and ``a``, the rescale of the keys' accumulator to it."""

    m: Any
    l: Any
    a: Any


def sink_merge(fp, st: State, sink, c) -> SinkState:
    """The sink step on the row's final ``(m, l)``: the merge with a virtual key of logit ``sink`` (natural-log units,
    never divided by the scale) and zero value. ``m' = fmax(mul(m, c), mul(sink, LOG2E))``; the two exponentials are of the
    exact differences to ``m'`` (one of them ``EX2(+0) = 1``); ``l' = fma(l, a, b)``. Where ``mul(sink, LOG2E)`` is ``+inf``
    (a ``+inf`` sink, or a finite one whose base-2 value overflows binary32) ``b`` is ``EX2(add(+inf, -inf))``, a NaN,
    and so are ``l'``, the output and the LSE."""
    ms = fp.mul(st.m, c)
    s2 = fp.mul(sink, fp.const(LOG2E))
    m = fp.fmaxc(ms, s2)
    nm = fp.mul(m, fp.const(-1.0))
    a = fp.ex2(fp.add(ms, nm))
    b = fp.ex2(fp.add(s2, nm))
    return SinkState(m, fp.fma(st.l, a, b), a)


def sink_normaliser(fp, sk: SinkState):
    """``mul(a, div(1, l'))``: the row's normaliser under sinks, in the place of the epilogue's ``div(1, l)``."""
    return fp.mul(sk.a, fp.div(fp.const(1.0), sk.l))


def output_elem_sink(fp, st: State, sink, c, out_fmt: str = "bf16", v_scale=None):
    """The epilogue of a row with sinks: ``cvt(add(mul(O, mul(a, div(1, l'))), +0))``; for the per-tensor-scale low-bit
    classes ``cvt(add(mul(mul(O, mul(a, div(1, l'))), v_scale), +0))``, the value scale after the sink's normaliser as after
    ``div(1, l)`` in ``output_elem`` (the sink has no value, so the scale multiplies the keys' sum alone)."""
    inv = sink_normaliser(fp, sink_merge(fp, st, sink, c))
    o = fp.mul(st.o, inv)
    if v_scale is not None:
        o = fp.mul(o, v_scale)
    return fp.cvt_out(fp.add(o, fp.const(0.0)), out_fmt)


def lg2(fp, x):
    """``LG2(x) = lg2.approx.ftz.f32``: ``fp.lg2`` on the backends that name it, the opaque ``op`` on the term algebra
    (printed ``(op:lg2 x)``)."""
    if hasattr(fp, "lg2"):
        return fp.lg2(x)
    return fp.op("lg2", x)


def lse_term(fp, st: State, c, base: str = "log2"):
    """The LSE member from the row's final statistics: ``lse2 = add(mul(m, c), LG2(l))`` (``m`` is in raw score units,
    ``c = fp32(sm_scale * log2 e)``) for ``base="log2"``, ``mul(lse2, LN2)`` for ``base="ln"``. At the init state
    ``(-inf, +0)`` both are ``-inf`` (``mul(-inf, c) = -inf`` for the class's ``c > 0``, ``LG2(+0) = -inf``)."""
    assert base in LSE_BASES, base
    lse2 = fp.add(fp.mul(st.m, c), lg2(fp, st.l))
    return lse2 if base == "log2" else fp.mul(lse2, fp.const(LN2))


def lse_term_sink(fp, sk: SinkState, base: str = "log2"):
    """The LSE member of a row with sinks, the sink included: ``lse2 = add(m', LG2(l'))`` on the merged statistics (``m'``
    is in scaled base-2 units already), ``mul(lse2, LN2)`` for ``base="ln"``."""
    assert base in LSE_BASES, base
    lse2 = fp.add(sk.m, lg2(fp, sk.l))
    return lse2 if base == "log2" else fp.mul(lse2, fp.const(LN2))


def lse_term_or_empty(fp, st: Optional[State], c, base: str = "log2"):
    """The LSE member of a row whose keys are data: ``lse_term`` of the row's state, or ``-inf`` for a row without a visible key
    (``st`` is ``None``). The value is the one ``lse_term`` has at the init state ``(-inf, +0)``, which is what the kernels hold
    for such a row; it is declared next to ``output_elem_or_zero`` because the row has no state to read."""
    if st is None:
        return fp.const(NEG_INF)
    return lse_term(fp, st, c, base)


# ----------------------------------------------------------------------------- the reduction object


def attention_reduction(
    row: RowSpec,
    D: int,
    d: int,
    c,
    nc,
    T: int = TILE_KEYS,
    C: Optional[int] = None,
    kv_fmt: str = "bf16",
) -> Reduction:
    """The per-row dataflow as an engine ``Reduction`` with two ``fold`` digits: ``tile`` (radix
    ``C/T``, the online softmax inside a chunk) and ``chunk`` (radix = chunks of the prefix, the
    merge). Leaves are tile descriptors; absent tiles (no visible key) are ``None`` and dropped, an
    all-absent chunk folds to ``None`` and is dropped by the chunk fold. ``T`` and ``C`` may be
    shrunk for the Lean cases; the class uses the module constants."""
    C = chunk_len(D, row.L) if C is None else C
    assert C % T == 0
    n_chunks = max(1, -(-row.L // C))

    def leaf(fp, idx):
        t = idx["chunk"] * (C // T) + idx["tile"]
        keys = visible_keys(row, t, T)
        return {"t": t, "keys": keys, "row": row, "T": T} if keys else None

    tile = Digit(
        "tile",
        C // T,
        "fold",
        init=init_state,
        step=lambda fp, st, tl: tile_step(fp, st, tl, c, nc, D, d, kv_fmt),
        identity_note="absent tiles are dropped; a kernel's null step (P row = 0, alpha = 1) is exact on (m, l) "
        "and exact on O up to the sign of an exact zero, which the epilogue's add(+0) erases",
    )
    chunk = Digit(
        "chunk",
        n_chunks,
        "fold",
        init=init_state,
        step=lambda fp, a, b: merge(fp, a, b, c, nc),
        identity_note="absent chunks are dropped (never merged)",
    )
    return Reduction(f"attn.{kv_tag(kv_fmt)}.d{D}[T={T},C={C}]", (tile, chunk), leaf)


def fold_placement(red: Reduction) -> canon.Placement:
    """Both folds are register-level: one thread (the softmax thread of the row) folds tiles, one
    merge agent (the correction warp or the fixup thread) folds chunks."""
    return canon.Placement.make({d.name: [(d.radix, "reg")] for d in red.digits})


def verify_plan(red: Reduction, fp) -> Any:
    """``canon.verify`` for a state-valued reduction (``State`` compares field-wise; terms by identity)."""
    p = canon.plan(red, fold_placement(red))
    ref = red.canonical(fp)
    got = canon.trace(p, fp)
    bad = [u for u, v in got.items() if not (v is ref or v == ref)]
    assert not bad, f"{red.name}: {len(bad)} units differ under {p.describe()}"
    return ref


# ----------------------------------------------------------------------------- symbolic spec + fingerprint


class AttentionSpec:
    """Symbolic view: ``output(row, d)`` is the term of one output element, ``lse(row, base)`` the LSE member;
    ``sinks=True`` gives the terms of a call with attention sinks (the row's sink is the leaf ``sink``)."""

    def __init__(
        self,
        D: int = 128,
        alg: Optional[TermAlgebra] = None,
        T: int = TILE_KEYS,
        C: Optional[int] = None,
        out_fmt: str = "bf16",
        kv_fmt: str = "bf16",
    ):
        assert kv_fmt in KV_FMTS, kv_fmt
        self.D, self.T, self.out_fmt, self.kv_fmt = D, T, out_fmt, kv_fmt
        self.C = chunk_len(D) if C is None else C
        self.alg = alg or TermAlgebra()
        self.c, self.nc = self.alg.sym("c"), self.alg.sym("nc")
        self.sink = self.alg.sym("sink")
        # the per-tensor-scale classes' value scale: a runtime scalar the epilogue multiplies by once (the key scale is inside
        # c); the bf16 and the token-head-scale classes have none (the latter's scales enter per key, inside the tile step)
        self.v_scale = (
            None
            if kv_fmt == "bf16" or kv_fmt in TH_KV_FMTS
            else self.alg.sym("v_scale")
        )

    def reduction(self, row: RowSpec, d: int) -> Reduction:
        return attention_reduction(
            row, self.D, d, self.c, self.nc, self.T, self.C, self.kv_fmt
        )

    def state(self, row: RowSpec, d: int) -> State:
        return self.reduction(row, d).canonical(self.alg)

    def output(self, row: RowSpec, d: int, sinks: bool = False) -> Term:
        st = self.state(row, d)
        if sinks:
            assert row.mask_mode in (MASK_CAUSAL, MASK_NON_CAUSAL), (
                "the classes whose rows' keys are data have no sink member"
            )
            return output_elem_sink(
                self.alg, st, self.sink, self.c, self.out_fmt, self.v_scale
            )
        # one epilogue for every mode: a row without a visible key (possible under the key-set mode alone) is +0
        return output_elem_or_zero(self.alg, st, self.out_fmt, self.v_scale)

    def lse(self, row: RowSpec, base: str = "log2", sinks: bool = False) -> Term:
        st = self.state(row, 0)
        if sinks:
            assert row.mask_mode in (MASK_CAUSAL, MASK_NON_CAUSAL), (
                "the classes whose rows' keys are data have no sink member"
            )
            return lse_term_sink(
                self.alg, sink_merge(self.alg, st, self.sink, self.c), base
            )
        return lse_term_or_empty(self.alg, st, self.c, base)


_FINGERPRINTS: Dict[tuple, str] = {}
# the recorded fingerprint of the published class (D = 128, no window) at C = 512 (with C = 1024 it was
# attn-bf16-d128-3384db6839e66672). ``tests/attention/test_batch_invariant_attention.py`` pins the three head dims' fingerprints.
FINGERPRINT_D128 = "attn-bf16-d128-027b0379515b82e2"
# the D = 64 and D = 256 classes: the same term with D as a parameter (D/16 MMA K-steps per
# score, a D-wide PV accumulator), C(D) = 512 for both; pinned by the same test
FINGERPRINT_D64 = "attn-bf16-d64-9a05233ec9351b0d"
FINGERPRINT_D256 = "attn-bf16-d256-b8cb59dab4eb6c0f"
FINGERPRINTS = {64: FINGERPRINT_D64, 128: FINGERPRINT_D128, 256: FINGERPRINT_D256}
# the explicit-key-set class per head dim (``mask_fingerprint``); pinned by the same test
MASK_FINGERPRINTS = {
    64: "attn-bf16-d64-mask-a6c0fb6237f4f1da",
    128: "attn-bf16-d128-mask-79713bfb8fb3c998",
    256: "attn-bf16-d256-mask-f94e81a34c536168",
}


# the receipts' infix per mask mode (the causal receipts have none)
FINGERPRINT_INFIX = {
    MASK_CAUSAL: "",
    MASK_NON_CAUSAL: "nc-",
    MASK_KEY_RANGES: "br-",
    MASK_KEY_SET: "mask-",
}


def sample_key_set(T: int = TILE_KEYS, C: int = CHUNK_LEN) -> FrozenSet[int]:
    """The declared key set the explicit-key-set class's fingerprint is sampled on, over ``kv_len = C + T // 2 + 1`` keys: key ``k``
    is visible unless ``k % 3 == 1`` or ``k`` lies in tile 1 -- masked leaves inside every other tile, a tile without a visible key
    inside a chunk, the chunk merge with the init state and a partial last tile are all in the sample row's term."""
    return frozenset(
        k for k in range(C + T // 2 + 1) if k % 3 != 1 and not T <= k < 2 * T
    )


def ranged_sample_row(T: int, C: int) -> RowSpec:
    """The ranged class's sample row: a windowed causal part in the third chunk and a range that starts inside the first tile and ends
    inside the second chunk, so the row has a masked head and tail of a tile on both parts, a chunk of which only the first tile is
    present, tiles and chunk-interior keys absent between the two parts, and three merged chunks."""
    return RowSpec(p=2 * C + T // 2, window_left=T // 4, brange=(T // 2, C + T // 4))


def spec_fingerprint(
    D: int = 128,
    window_left: int = -1,
    causal: Optional[bool] = None,
    kv_fmt: str = "bf16",
    *,
    mask_mode: Optional[str] = None,
) -> str:
    """Identifier of the class: hashes the terms of output elements 0 and 1 of a row whose visible keys
    span one full chunk plus one tile (so the tile fold, the chunk merge with the init state, the
    masking of the last tile and the epilogue are all inside), together with ``D``, ``T``, ``C`` and the mask mode. The window is a
    per-call input of the causal class (like the KV position), not a class dimension: the public receipt
    (``flashinfer.batch_invariant.fingerprint``) is the digest of the no-window sample row; ``window_left`` here only selects
    another sample row.

    The mask mode IS a class dimension with one receipt per value, stated once: as ``causal`` (``True`` / omitted: the causal
    class; ``False``: the non-causal class) or as ``mask_mode`` (keyword-only, any of ``MASK_MODES``):

    * ``"non_causal"`` (``attn-bf16-d<D>-nc-*``): a token sees ``[0, kv_len)`` of its request where the causal class gives it
      ``[0, p + 1)``, so the same token has a different term under the two classes; the sample row's term is the same dataflow
      over the same visible keys in both modes, and the mode enters the digest explicitly.
    * ``"key_ranges"`` (``attn-bf16-d<D>-br-*``): rows take a bidirectional key range next to the causal keys. The receipt digests
      ``ranged_sample_row`` and records the mode; a row without a range has the causal class's term under it, so the two receipts
      name the same bits for such rows and differ as identifiers of what a row may see.
    * ``"key_set"`` (``attn-bf16-d<D>-mask-*``): rows take an explicit key set. The receipt digests the row with the declared
      set ``sample_key_set`` and a row without a visible key. The set is DATA of the class, like the KV position of the causal
      class: one receipt covers every mask and the mask's values never enter it. The class contains the other three as functions:
      a row whose set is a causal range, every key of its request, or a causal range united with a key range, has that row's
      term.

    ``kv_fmt`` names the KV cache format, the other class dimension: the fp8-KV classes (``attn-e4m3kv-d<D>-...`` /
    ``attn-e5m2kv-d<D>-...``) hash their widened leaves and scaled epilogue, the token-head-scale classes
    (``attn-e4m3kv_th-d<D>-...`` / ``attn-e5m2kv_th-d<D>-...``) their scaled scores and scaled PV operands, each with its own
    non-causal digest (``attn-<kv>-d<D>-nc-...``); the bf16 class's digests are the ones recorded before the low-bit classes
    existed. The two modes whose keys are data are stated for the bf16 cache alone."""
    assert kv_fmt in KV_FMTS, kv_fmt
    if causal is not None and not isinstance(causal, bool):
        raise TypeError(
            f"causal {causal!r}: True or False (a mode name goes to the keyword `mask_mode`)"
        )
    if mask_mode is None:
        mask_mode = mask_mode_of_causal(causal is None or causal)
    elif causal is not None:
        raise ValueError("state the mask mode once: `causal` or `mask_mode`")
    check_mask_mode(mask_mode)
    if kv_fmt != "bf16" and mask_mode in (MASK_KEY_RANGES, MASK_KEY_SET):
        raise ValueError(
            f"the {mask_mode} class is a bf16-KV class: it has no {kv_fmt} receipt"
        )
    if mask_mode == MASK_NON_CAUSAL:
        if window_left >= 0:
            raise ValueError("window_left is not a parameter of the non-causal class")
    elif mask_mode != MASK_CAUSAL and window_left != -1:
        raise ValueError(f"the {mask_mode} class's receipt has one sample")
    key = (D, window_left, kv_fmt, mask_mode)
    if key not in _FINGERPRINTS:
        from ...batch_invariant.fp_interface.term import fingerprint

        spec = AttentionSpec(D, kv_fmt=kv_fmt)
        parts = [f"D={D}", f"T={spec.T}", f"C={spec.C}"]
        if mask_mode == MASK_KEY_SET:
            kv_len = spec.C + spec.T // 2 + 1
            row = RowSpec(p=0, kv_len=kv_len, keys=sample_key_set(spec.T, spec.C))
            empty = RowSpec(p=0, kv_len=kv_len, keys=frozenset())
            parts += [
                "mask=explicit",
                fingerprint(spec.output(row, 0)),
                fingerprint(spec.output(row, 1)),
                fingerprint(spec.output(empty, 0)),
            ]
        else:
            L = spec.C + spec.T // 2 + 1
            if mask_mode == MASK_KEY_RANGES:
                row = ranged_sample_row(spec.T, spec.C)
                parts.append("mask=causal+ranges")
            elif mask_mode == MASK_NON_CAUSAL:
                row = RowSpec(p=0, causal=False, kv_len=L)
                parts.append("mask=noncausal")
            else:
                row = RowSpec(p=L - 1, window_left=window_left)
            parts.append(f"win={window_left}")
            if kv_fmt != "bf16":
                parts.append(f"kv={kv_fmt}")
            parts += [
                fingerprint(spec.output(row, 0)),
                fingerprint(spec.output(row, 1)),
            ]
        _FINGERPRINTS[key] = (
            f"attn-{kv_tag(kv_fmt)}-d{D}-"
            + FINGERPRINT_INFIX[mask_mode]
            + hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]
        )
    return _FINGERPRINTS[key]


def mask_fingerprint(D: int = 128) -> str:
    """The explicit-key-set class's identifier at head dim ``D``: ``spec_fingerprint(D, mask_mode="key_set")``."""
    return spec_fingerprint(D, mask_mode=MASK_KEY_SET)


_LSE_FINGERPRINTS: Dict[tuple, str] = {}
# the recorded fingerprints of the LSE member per (head dim, base); pinned by tests/attention/test_batch_invariant_attention.py
LSE_FINGERPRINTS = {
    (64, "log2"): "attn-bf16-d64-lse-log2-a8c548ec287e23bd",
    (64, "ln"): "attn-bf16-d64-lse-ln-d94f46b73185b273",
    (128, "log2"): "attn-bf16-d128-lse-log2-c9084818e797cacf",
    (128, "ln"): "attn-bf16-d128-lse-ln-8e4f2608bce73f6c",
    (256, "log2"): "attn-bf16-d256-lse-log2-ad95fa9071f86c5c",
    (256, "ln"): "attn-bf16-d256-lse-ln-54b51dc083581fce",
}


# the recorded fingerprints of the sink member (a call with ``sinks``): its output per head dim, its LSE per (head dim, base)
SINK_FINGERPRINTS = {
    64: "attn-bf16-d64-sink-a239bf124352c39c",
    128: "attn-bf16-d128-sink-08ebe33f73cbe897",
    256: "attn-bf16-d256-sink-97a726a039ac102d",
}
SINK_LSE_FINGERPRINTS = {
    (64, "log2"): "attn-bf16-d64-sink-lse-log2-ce5540cea8c9060a",
    (64, "ln"): "attn-bf16-d64-sink-lse-ln-411e595f84dacdf6",
    (128, "log2"): "attn-bf16-d128-sink-lse-log2-d06a4faff7897362",
    (128, "ln"): "attn-bf16-d128-sink-lse-ln-911ada9a2df50aef",
    (256, "log2"): "attn-bf16-d256-sink-lse-log2-fcdaa847d25ab16a",
    (256, "ln"): "attn-bf16-d256-sink-lse-ln-8bd8ede7bafb8ca0",
}
# the recorded fingerprints of the non-causal class and of its members: the mode precedes the member in the name
NC_FINGERPRINTS = {
    64: "attn-bf16-d64-nc-5c64fc377eb66759",
    128: "attn-bf16-d128-nc-421e018610a7f93c",
    256: "attn-bf16-d256-nc-603c24eeb8691c0a",
}
NC_LSE_FINGERPRINTS = {
    (64, "log2"): "attn-bf16-d64-nc-lse-log2-f287f9e1fd18384f",
    (64, "ln"): "attn-bf16-d64-nc-lse-ln-f1552997d639d2ce",
    (128, "log2"): "attn-bf16-d128-nc-lse-log2-66ad5536ca59cb76",
    (128, "ln"): "attn-bf16-d128-nc-lse-ln-8953d00478ded858",
    (256, "log2"): "attn-bf16-d256-nc-lse-log2-9bfafd1d8cbeb36d",
    (256, "ln"): "attn-bf16-d256-nc-lse-ln-67f2e98028fae0ef",
}
NC_SINK_FINGERPRINTS = {
    64: "attn-bf16-d64-nc-sink-e2b883b827085097",
    128: "attn-bf16-d128-nc-sink-f380a0e936c103f3",
    256: "attn-bf16-d256-nc-sink-f0a0bf2c7f86e1b7",
}
NC_SINK_LSE_FINGERPRINTS = {
    (64, "log2"): "attn-bf16-d64-nc-sink-lse-log2-e973b28b732c6827",
    (64, "ln"): "attn-bf16-d64-nc-sink-lse-ln-2a3b2f4f2e221fe6",
    (128, "log2"): "attn-bf16-d128-nc-sink-lse-log2-760246bf1153b0c1",
    (128, "ln"): "attn-bf16-d128-nc-sink-lse-ln-43249ae085aa93a0",
    (256, "log2"): "attn-bf16-d256-nc-sink-lse-log2-edc47c7137f23613",
    (256, "ln"): "attn-bf16-d256-nc-sink-lse-ln-5e999137d1b8c7e3",
}

# the recorded fingerprints of the LSE member of the explicit-key-set class and of the ranged class per (head dim, base); neither
# class has a sink member
MASK_LSE_FINGERPRINTS = {
    (64, "log2"): "attn-bf16-d64-mask-lse-log2-c87b6ffb9c91b6ec",
    (64, "ln"): "attn-bf16-d64-mask-lse-ln-3008e7b599f918a1",
    (128, "log2"): "attn-bf16-d128-mask-lse-log2-d2105362a942c5fd",
    (128, "ln"): "attn-bf16-d128-mask-lse-ln-8098dcee9ddd7d23",
    (256, "log2"): "attn-bf16-d256-mask-lse-log2-80810fd604616597",
    (256, "ln"): "attn-bf16-d256-mask-lse-ln-3f4e87d655a96af4",
}
RANGE_LSE_FINGERPRINTS = {
    (64, "log2"): "attn-bf16-d64-br-lse-log2-421635827f86b657",
    (64, "ln"): "attn-bf16-d64-br-lse-ln-8e841667fa64dc59",
    (128, "log2"): "attn-bf16-d128-br-lse-log2-b57b316e51fe4e4d",
    (128, "ln"): "attn-bf16-d128-br-lse-ln-adcfd39f873f2c32",
    (256, "log2"): "attn-bf16-d256-br-lse-log2-e1629e8a431f2663",
    (256, "ln"): "attn-bf16-d256-br-lse-ln-56e8615aea76a271",
}


def _sample_row(spec: "AttentionSpec", causal: bool) -> RowSpec:
    """``spec_fingerprint``'s no-window sample row (one full chunk plus one tile of visible keys) under a mask mode."""
    L = spec.C + spec.T // 2 + 1
    return RowSpec(p=L - 1) if causal else RowSpec(p=0, causal=False, kv_len=L)


def lse_fingerprint(
    D: int = 128,
    base: str = "log2",
    sinks: bool = False,
    *,
    causal: bool = True,
    mask_mode: Optional[str] = None,
    kv_fmt: str = "bf16",
) -> str:
    """Identifier of the LSE member of the class at head dim ``D`` in ``base`` (``"log2"`` | ``"ln"``): hashes the LSE term of
    ``spec_fingerprint``'s sample row together with ``D``, ``T``, ``C``, the mask mode and the base. A receipt of its own: the
    class fingerprints (``spec_fingerprint``) hash the output terms alone and do not move with it. ``sinks``: the LSE of the sink
    member (the sink included), ``attn-bf16-d<D>-sink-lse-<base>-...``. ``causal=False``: the member of the non-causal class
    (``attn-bf16-d<D>-nc-lse-<base>-...``, ``attn-bf16-d<D>-nc-sink-lse-<base>-...``; the class dimension precedes the
    members in the name). ``mask_mode`` (keyword-only; states the mode in the place of ``causal``): the LSE member of the ranged
    class (``"key_ranges"``, ``attn-bf16-d<D>-br-lse-<base>-...``, the LSE term of ``ranged_sample_row``) and of the
    explicit-key-set class (``"key_set"``, ``attn-bf16-d<D>-mask-lse-<base>-...``, the LSE terms of the ``sample_key_set`` row and
    of a row without a visible key, whose LSE is ``-inf``). Neither of the two has a sink member, and both are
    stated for the bf16 cache alone. ``kv_fmt``: the member of a low-bit-KV class
    (``attn-<kv>-d<D>-[nc-][sink-]lse-<base>-...``): the same LSE term over that class's leaves and scores; the bf16 class's
    digests are unchanged."""
    assert kv_fmt in KV_FMTS, kv_fmt
    if base not in LSE_BASES:
        raise ValueError(f"lse_base must be one of {LSE_BASES}, got {base!r}")
    if mask_mode is None:
        mask_mode = mask_mode_of_causal(bool(causal))
    elif not causal:
        raise ValueError("state the mask mode once: `causal` or `mask_mode`")
    check_mask_mode(mask_mode)
    if kv_fmt != "bf16" and mask_mode in (MASK_KEY_RANGES, MASK_KEY_SET):
        raise ValueError(
            f"the {mask_mode} class is a bf16-KV class: it has no {kv_fmt} receipt"
        )
    data_mode = mask_mode in (MASK_KEY_RANGES, MASK_KEY_SET)
    if sinks and data_mode:
        raise ValueError(f"the {mask_mode} class has no sink member")
    key = (D, base, bool(sinks), mask_mode, kv_fmt)
    if key not in _LSE_FINGERPRINTS:
        from ...batch_invariant.fp_interface.term import fingerprint

        spec = AttentionSpec(D, kv_fmt=kv_fmt)
        parts = [f"D={D}", f"T={spec.T}", f"C={spec.C}", f"base={base}"]
        if mask_mode == MASK_KEY_SET:
            kv_len = spec.C + spec.T // 2 + 1
            row = RowSpec(p=0, kv_len=kv_len, keys=sample_key_set(spec.T, spec.C))
            empty = RowSpec(p=0, kv_len=kv_len, keys=frozenset())
            parts.insert(3, "mask=explicit")
            parts += [
                fingerprint(spec.lse(row, base)),
                fingerprint(spec.lse(empty, base)),
            ]
        elif mask_mode == MASK_KEY_RANGES:
            parts.insert(3, "mask=causal+ranges")
            parts.append(fingerprint(spec.lse(ranged_sample_row(spec.T, spec.C), base)))
        else:
            row = _sample_row(spec, mask_mode == MASK_CAUSAL)
            if kv_fmt != "bf16":
                parts.append(f"kv={kv_fmt}")
            parts.append(fingerprint(spec.lse(row, base, sinks=bool(sinks))))
            if sinks:
                parts.insert(3, "sinks")
            if mask_mode == MASK_NON_CAUSAL:
                parts.insert(3, "mask=noncausal")
        _LSE_FINGERPRINTS[key] = (
            f"attn-{kv_tag(kv_fmt)}-d{D}-{FINGERPRINT_INFIX[mask_mode]}{'sink-' if sinks else ''}lse-{base}-"
            + hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]
        )
    return _LSE_FINGERPRINTS[key]


def sink_fingerprint(D: int = 128, *, causal: bool = True, kv_fmt: str = "bf16") -> str:
    """Identifier of the sink member of the class at head dim ``D`` (a call with ``sinks``): hashes the output terms of
    ``spec_fingerprint``'s sample row with the sink step, together with ``D``, ``T``, ``C`` and the mask mode. The sink values
    are per-call inputs, like the scale; the fingerprints of the class without sinks do not move with it. ``causal=False``:
    the member of the non-causal class, ``attn-bf16-d<D>-nc-sink-...``. ``kv_fmt``: the sink member of a low-bit-KV class
    (``attn-<kv>-d<D>-[nc-]sink-...``): that class's leaves and scales with the sink step before its epilogue; the bf16
    class's digests are unchanged."""
    assert kv_fmt in KV_FMTS, kv_fmt
    key = (D, "sink", kv_fmt, bool(causal))
    if key not in _FINGERPRINTS:
        from ...batch_invariant.fp_interface.term import fingerprint

        spec = AttentionSpec(D, kv_fmt=kv_fmt)
        row = _sample_row(spec, bool(causal))
        parts = [
            f"D={D}",
            f"T={spec.T}",
            f"C={spec.C}",
            "sinks",
        ]
        if kv_fmt != "bf16":
            parts.append(f"kv={kv_fmt}")
        parts += [
            fingerprint(spec.output(row, 0, sinks=True)),
            fingerprint(spec.output(row, 1, sinks=True)),
        ]
        if not causal:
            parts.insert(3, "mask=noncausal")
        _FINGERPRINTS[key] = (
            f"attn-{kv_tag(kv_fmt)}-d{D}-{'' if causal else 'nc-'}sink-"
            + hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]
        )
    return _FINGERPRINTS[key]
