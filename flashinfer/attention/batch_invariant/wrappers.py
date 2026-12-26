# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The delegate behind ``batch_invariant=True`` on ``BatchDecodeWithPagedKVCacheWrapper``, ``BatchPrefillWithPagedKVCacheWrapper`` and
``BatchPrefillWithRaggedKVCacheWrapper``: the wrappers' ``plan`` / ``run`` hand their arguments here, the class's typed checks raise
:class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError` for everything the class does not cover (nothing falls back), and the
engine (``engine.plan_attention`` / ``engine.run_attention``) runs the kernels. One class per head dim, mask mode and KV cache format:
under the causal class a token's output bits depend on its KV position, its head and the window alone; under the non-causal class
(``causal=False`` on the prefill wrappers, ``is_causal=False`` with ``q_len_per_req > 1`` on the decode wrapper) on its request's key
count and its head alone; for the low-bit KV classes also on their scales (below). The three wrappers compute the same bits for the
same token of the same class.
Chunked prefill: under the causal class a request cut into chunks (each later chunk over the keys cached so far) reproduces the
one-shot bits; under the non-causal class only query chunks planned over the request's full key set do -- a chunk run while the
KV is still growing is that chunk's view of the keys present at the time, and a different ``kv_len`` is a different term.

The fp8-KV classes take ``plan(kv_data_type=torch.float8_e4m3fn | torch.float8_e5m2)`` with bf16 queries and output, and at
``run()`` the caches of that dtype with FlashInfer's ``k_scale`` / ``v_scale`` (Python numbers, or 1-element tensors: a device
tensor is read back once per tensor version, ``neutral.resolve_scale``) in the chain the specification states (``spec.py``): ``c = fp32(sm_scale * k_scale * log2 e)`` and one
``mul.rn`` by ``v_scale`` before the output rounding. The NVFP4-KV class ``attention.nvfp4kv`` takes ``plan(kv_data_type=torch.uint8)``
(FlashInfer's packed NVFP4 cache, ``head_dim // 2`` bytes per row) and at ``run()`` the ``kv_cache_sf`` block scales in the wrappers'
forms (a ``(k_sf, v_sf)`` tuple, or the single 5-D tensor of the paged wrappers; e4m3 bytes, ``head_dim // 16`` per row) with the
same two per-tensor scales. The K block scales are linear; the V block scales are in the layout ``plan(v_sf_swizzled=)``
states -- ``False`` (the default): linear, what ``nvfp4_quantize_append_paged_kv_cache`` writes; ``True``: the 4-token swizzle
trtllm-gen reads, which serving engines write for it. The layout cannot be detected from the tensors: a cache read in the
other layout gives wrong values with no error, so the caller must state it.

The token-head-scale classes ``attention.e4m3kv_th`` / ``attention.e5m2kv_th`` take ``plan(kv_data_type=<fp8>,
use_token_head_sf=True)`` and at ``run()`` ``kv_cache_sf=(k_sf, v_sf)``: float32 tensors of the cache's shape minus the head dim,
one scale per (token, KV head), with any strides (e.g. views into an inline slot tensor). K and V stay the exactly widened fp8
values and each scale enters once per key (``spec.py``): the score of key ``j`` is ``mul.rn(S_j, k_sf_j)`` before the softmax
step, and the PV operand of key ``j`` is ``cvt.rn.bf16(mul.rn(p_j, v_sf_j))`` while the normaliser adds the unscaled ``p_j``; no
scale enters ``c`` or the epilogue. The scale values are inputs and are not inspected: zero, negative, tiny and huge scales
follow the two multiplies; the classes are stated for finite scales on visible keys (a non-finite one gives what the
arithmetic gives, as a non-finite K / V does), and the scales of masked keys -- past a request's length, outside the window,
junk pages -- reach no output.

Unit scales (``neutral.py``): the query and the output are unscaled bf16 in every class, so ``q_scale`` / ``o_scale`` are accepted
at ``None`` or exactly ``1.0`` (what a serving engine passes on every call) and refused at any other value; ``k_scale`` /
``v_scale`` follow the same rule for a bf16 KV cache and for the token-head-scale classes (whose scales are the per-key
tensors: a unit per-tensor scale multiplies nothing), and are operands of the per-tensor low-bit KV classes. Every scale is
a Python number or a one-element floating-point tensor; a device tensor is read back once per tensor version, not per
``run()``, and a ``run()`` captured into a CUDA graph must have seen it before the capture (``neutral.resolve_scale``).

``run(..., return_lse=True)`` also returns the class's LSE member (``spec.lse_term``): fp32, ``(total_q, num_qo_heads)``, base 2,
or -- on the prefill wrappers -- base e (``lse_base="ln"``, the declared in-kernel multiply by ``fp32(ln 2)``) and the
``(num_qo_heads, total_q)`` layout (``lse_layout="HN"``, a copy of the same bits). It reads the ``(m, l)`` that normalise the
output: the output bits are the same with and without it, and its receipt is its own
(``fingerprint(<wrapper>, head_dim=..., causal=..., lse_base=...)``).

``sinks`` (``run(..., sinks=)`` on the paged wrappers, the ``_sinks`` attribute of the ragged one), an fp32 ``(num_qo_heads,)``
tensor of per-head sink logits, selects the class's sink member (``spec.sink_merge``): head ``h``'s rows get one virtual key
of logit ``sinks[h]`` (natural-log units of the scaled score, ``sm_scale`` not applied) and zero value, merged once after the
row's last chunk; the LSE includes it. A call without sinks is the class without the step, bit for bit; the member's receipts
are ``fingerprint(<wrapper>, head_dim=..., causal=..., sinks=True[, lse_base=...])``. The tensor is read in place at every launch.
A run with sinks and a run without are two members with different bits, so ``plan(..., has_sinks=True | False)`` declares
which one the plan's runs are: a ``run()`` that departs from the declaration raises (``None``, the default, leaves the
choice to each run). The check is made in Python at ``run()``, so capturing ``run()`` into a CUDA graph is unaffected.
The values are not checked. A ``+inf`` or NaN sink gives NaN on its head's rows and a ``-inf`` sink the bits of the run
without sinks (``spec.sink_merge``); the step works on the base-2 value ``mul(sinks[h], LOG2E)``, so a finite sink above
about ``2.36e38`` (the value overflows to ``+inf``) gives NaN as well, and one below about ``-2.36e38`` (``-inf``) the
bits of the run without sinks.

Both members exist in both mask modes: they read a row's final ``(m, l)``, which the non-causal class forms over the request's
whole key range. Under ``causal=False`` (``is_causal=False`` with ``q_len_per_req > 1`` on the decode wrapper) every query row of
a request has the same visible keys, so a row's LSE depends on its request's key count, its head and its own query alone, and
the sink joins that key set; a window stays refused, ``has_sinks`` and the buffer checks are the same, and the receipts take the
mode (``fingerprint(<wrapper>, head_dim=..., causal=False, lse_base=... | sinks=True)``: ``attn-bf16-d<D>-nc-lse-<base>-...``,
``attn-bf16-d<D>-nc-sink-...``, ``attn-bf16-d<D>-nc-sink-lse-<base>-...``). No row of either class is empty (``plan()``
requires ``kv_len >= q_len`` under the causal class and a key for every request with query tokens under the non-causal one),
so no stored LSE is that of an empty row.

Custom masks (``custom_mask`` / ``packed_custom_mask`` on the two prefill wrappers' ``plan()``) run the explicit-key-set class
(``attention.bf16.mask``): a token's output bits depend on its own mask row (ANDed with the window), its head and its request's
keys alone. The semantics are the regular wrappers': the mask replaces the position-derived keys (``causal`` is not read with
one: ``causal=False`` without a mask is the non-causal class, with a mask the explicit-key-set class), ``window_left`` is ANDed
in, a row without a visible key outputs zeros. The masks are snapshotted at ``plan()``.

What the two classes whose rows' keys are data (custom masks, ranges) compose with: the LSE member is returned as for the other
classes -- a row's final ``(m, l)`` over its own visible set, with the receipts ``attn-bf16-d<D>-mask-lse-<base>-...`` and
``attn-bf16-d<D>-br-lse-<base>-...``; a row of a custom mask without a visible key stores ``+0`` and the LSE ``-inf``
(``spec.output_elem_or_zero``, ``spec.lse_term_or_empty``), and a ranged row always has its causal keys. Sinks are refused with
either (``has_sinks=True`` at ``plan()``, ``sinks`` at ``run()``): the two classes have no sink member. The neutral arguments
of the serving call shapes are accepted as everywhere else. ``use_cuda_graph=True`` is refused on the ranges wrapper.

Custom masks under ``use_cuda_graph=True`` (the paged prefill wrapper built with ``custom_mask_buf`` / ``mask_indptr_buf``; the
tree-verify step of speculative decoding): the mask buffer selects the explicit-key-set class for the wrapper's lifetime, so
every ``plan()`` brings a ``custom_mask`` (a plan without one raises, as does a mask on a wrapper built without the buffer: the
captured kernels are those of one mask mode) and ``causal`` is not read, at ``plan()`` or at ``forward()``. A plan packs the
flat mask's key bits on the mask's device into the caller's buffer, in the layout of the eager plan's key sets
(``engine.prepare_key_words``; ``window_left`` ANDed in), and the captured row body reads them there: queued work and no readback,
so a replan with host ``qo_indptr`` / ``paged_kv_indptr`` / ``paged_kv_last_page_len`` reads nothing back from the device,
whether the mask is on the device or on the host. (Like every plan of a fixed launch it stages its tables in two page-locked
blocks used in turn and waits for a block's last copy before rewriting it: three replans queued with no replay between them
can wait on the host for the first one's copy -- a wait, never a stale read.) A replan is one transaction on what the captured
launch reads: the plan and the key bits are prepared off to the side first, and a plan that fails leaves the last plan's replay
as it was. The mask buffer may not share bytes with the wrapper's page-table buffers or workspace, nor with ``out`` / ``lse``.
For the same reason the planner takes no summary of the mask: every row block spans its request's whole key range and a tile
without a visible key of a row is that row's null step -- the eager plan's bits, with more null steps where an eager plan
would have trimmed leading or trailing tiles (a mask with a window folded into it; not the verify mask, whose rows all see
the prefix). Each row block's first visible key, below which the row body zeroes V (a NaN left in a freed page there would
otherwise reach the output through a masked key's +0 weight), is computed on the device from the packed mask and written into
the unit table after its copy: the eager plan's bound, with no readback. The capacity is the buffer's size in that layout --
per request ``q_len`` rows of ``16 * ceil(kv_len / 128)`` bytes, rounded up to 64 bytes, from a 64-byte boundary of the
buffer; beyond it ``plan()`` raises ``ValueError`` --, the
buffer's content after a plan is that layout (not ``segment_packbits`` output) and ``mask_indptr_buf`` is accepted and not
written. Wrappers may share one mask buffer as they may share a workspace: a replay must follow its own wrapper's plan.
``packed_custom_mask`` is refused under ``use_cuda_graph=True``. A replay has the bits of an eager masked call on the same
batch; ``flashinfer.batch_invariant.ATTENTION_CUDA_GRAPH_CUSTOM_MASK_WRAPPERS`` names the wrapper for engines to test.

``BatchPrefillWithCausalBidirectionalRangesWrapper`` takes the delegate of kind ``"ranges"``: the ranged class, whose rows also see
a key range of their request (``run_ranges``). The ranges arrive at ``run()``, so ``plan()`` checks and keeps the batch metadata
and the unit table is built at the first ``run()`` that brings a given range tensor and window pair (one host readback of the
ranges per call; the tables are kept, so the layers of one forward pass plan once). That wrapper plans with ``causal=False`` by
contract (it owns its mask): the kind, not the flag, selects the ranged class, never the non-causal one.
That readback makes its ``run()`` an eager call: capturing it in a CUDA graph raises.

The LSE member and the sink member exist for every low-bit-KV class as well, in both mask modes and on the three wrappers,
with the same arguments and checks. Both read a row's final ``(m, l)``: the per-tensor key scale is inside ``c`` (and the
token-head key scales inside the scores), so the LSE is that of the scaled scores and the sink logit is compared with the
scaled row maximum; no value scale enters ``(m, l)``, so the LSE does not depend on ``v_scale`` or on the per-key value scales,
and a sink (a key of zero value) adds to the denominator alone -- the per-tensor value scale multiplies the output once after
the sink's normaliser. The receipts take the cache format
(``fingerprint(<wrapper>, head_dim=..., causal=..., kv_dtype=..., lse_base=... | sinks=True)``:
``attn-<kv>-d<D>-[nc-][sink-]lse-<base>-...``, ``attn-<kv>-d<D>-[nc-]sink-...``). An ``lse`` buffer must also be disjoint from
the scale tensors (``kv_cache_sf``), and the scale tensors from the output and from the float workspace buffer (a launch
stores output rows and split-KV partials while other CTAs still read scales): an overlap raises.

A low-bit KV cache is refused with a custom mask and on the ranges wrapper (``plan()``): the classes whose rows' keys are
data are bf16-KV classes, with or without per-(token, head) scales, eager and under ``use_cuda_graph=True``.

CUDA graphs: capture ``run()`` after ``plan()``; a replay reproduces the planned batch (the descriptor table and the launch grid are
the plan's), and a new ``plan()`` needs a new capture -- unless the wrapper is the decode wrapper built with
``use_cuda_graph=True``, whose contract is the regular wrappers': the batch size and ``q_len_per_req`` are fixed for the wrapper's
lifetime, as are the mask mode, the head counts, the head dim, the page size, the window, ``sm_scale`` and, from the first ``run()``, whether
the LSE and sinks are asked for; ``plan()`` (or ``flashinfer.decode.fast_decode_plan``) before every replay refreshes the KV
lengths and the page table, which a captured ``run()`` then follows. The launch of such a wrapper is fixed at its first plan
(``engine.FixedLaunch``: the kernel, the grid, the tables' addresses and capacities); every plan is written into the same
tables and held to their capacity by fusing units, a placement like every other planner choice, so a replay's bits are those of
an eager call on the same batch.

Both mask modes run under ``use_cuda_graph=True``: the mode of the first plan selects the captured kernels (the non-causal
body and fixup of a fixed launch) and a later plan with the other mode raises. ``flashinfer.decode.fast_decode_plan`` has no
mask-mode argument: a multi-token replan through it keeps the mode of the wrapper's last plan, with or without CUDA graphs.

A decode request without pages (a padded slot) is a null request under either mask mode, in eager and graph mode alike: it has no unit, and its rows
hold what the class's steps give on the init state (``engine.null_row_values``): zeros and an LSE of ``-inf``, or with sinks
zeros and the LSE of the sink alone. An eager ``run()`` fills those rows only, and a plan without such a request pays nothing;
a captured launch fills every row ahead of its kernels, since it is the same launch for every plan. A request with fewer keys
than query tokens is refused.

A plan's table copies are stream-ordered work of the stream ``plan()`` is called on (non-blocking unless ``non_blocking=False``):
a replay on that stream follows them by itself; a replay on another stream must wait for it (``wait_stream``), and the next
plan for the replay, as with the other backends' metadata copies. Wrappers may share one float workspace: it holds only the
split-KV partials of the launch that is running.

The paged prefill wrapper takes ``use_cuda_graph=True`` the same way, with the regular wrapper's contract: the number of request
slots is fixed and the total query rows stay within a capacity (``max_total_num_rows``, or the first plan's rows); every plan
may give every slot another query length (zero: a slot without rows, the padding of a captured batch) and another KV length. Its
fixed launch is sized for any split of the row capacity over the slots; its kernel is the row body for every plan -- with the
paired placement's kernel where that is the wrapper's default, a batch too small to pair running every unit alone in its pair
-- since the batch can no longer choose the body. ``run()`` is captured on the caller's ``q`` / ``out`` (/ ``lse``) of the
capture, which are the tensors of every replay: a plan's rows are their first ``qo_indptr[-1]`` rows, and no row beyond is
written (with ``lse_layout="HN"`` the transposed copy covers the whole buffer: its columns beyond the plan are zeros). A request with fewer keys than query tokens is
refused as in eager mode, with no key at all too (the error names the slot). A full ``plan()`` range-checks the page indices
and compares ``block_tables``; this wrapper's plans after the first, and ``fast_decode_plan`` on the decode wrapper, do not
(a check is a device readback, and those plans run before every replay): the caller's page table is trusted there, as on the
regular wrappers' fast path. The ragged prefill wrapper refuses ``use_cuda_graph=True``.

Memory of a ``use_cuda_graph=True`` wrapper, kept for its lifetime besides the caller's buffers (``engine.FixedLaunch``): one
int32 table of ``8 + 16 U (32 U under the paired placement) + 10 G + 10 F`` entries on the device and two page-locked host
copies of it (the staging blocks of the non-blocking replans), ``G`` int32 arrival counters, and at head dim 256 a per-CTA
scratch of ``128 x 256`` fp32 for every CTA of the launch grid (one CTA per SM). ``U`` is the unit capacity, the larger of the
fused plan's units and ``engine.GRAPH_UNIT_WAVES`` units per SM; the fused units are ``batch x Hkv x ceil(q_len_per_req / tpt)``
for decode and ``Hkv x (ceil(max_rows / tpt) + slots - 1)`` for prefill (``tpt = 128 // (Hq / Hkv)`` tokens per Q tile);
``G`` is the fused units and ``F`` at most ``G`` (prefill: at most ``U / 2``). The tables therefore grow with the row
capacity and the slot count, the scratch with neither. The public wrappers allocate their own integer workspace on top
(device and page-locked host, for the other backends' planners), which this class does not use.

Inference mode: the fixed launch's tables and the page-table buffers are written in place at every plan, under
``torch.inference_mode()`` whatever the caller's mode, so a wrapper may be built, planned, captured and replanned on either
side of it (and under ``torch.no_grad()``).

A plan's execution state (the split-KV partials in the workspace, the arrival counters) is single-use per launch: two ``run()``
calls of one plan must be stream-ordered, as with every FlashInfer wrapper's workspace; the counters reset themselves at every
launch, so sequential reuse on one stream needs nothing more.

Call shapes of serving engines: an engine passes one argument list on every ``plan()`` / ``run()``, with neutral values where
a feature is off. The arguments the class does not consume are accepted at the values that ask for nothing (``neutral.py``
states the rule of each: unit ``q_scale`` / ``k_scale`` / ``v_scale`` / ``o_scale``, ``seq_lens`` / ``seq_lens_q`` /
``block_tables`` that restate the CSR metadata, ``fixed_split_size``, ``disable_split_kv``) and refused at every other value;
none of them changes an output bit. The rules are the same for every KV cache format; ``k_scale`` / ``v_scale`` are operands
of the per-tensor low-bit KV classes and unit-only for the others (above).

The low-bit KV classes under ``use_cuda_graph=True`` (the paged decode and prefill wrappers; the ragged wrapper refuses the
flag for every class): every class runs on the fixed launch, with the same contract and capacities. The kernels of a low-bit
cache are the row body's for every geometry (their fixed-launch variants read the unit and group counts from the counts
table like the bf16 ones; the conversion stage walks the same units), so a replay's bits are those of an eager call of the
same class on the same batch. Frozen with the mask mode at the first plan: the KV cache dtype, ``use_token_head_sf`` and
``v_sf_swizzled`` (they select the captured kernels; ``fast_decode_plan``, which has no argument for the last two, keeps
them). Scales:

* the NVFP4 block scales and the token-head scale tensors of ``kv_cache_sf`` are operands the captured kernels read in
  place, like the cache: the tensors of the capture are those of every replay, and a replay reads their current contents;
* the per-tensor ``k_scale`` / ``v_scale`` reach the kernels as launch constants (the key scale inside the softmax constant
  ``c``, the value scale as the epilogue's multiplier), which a captured graph holds. They are frozen at the wrapper's first
  ``run()``: a later ``run()`` with another value raises, since a replay could not follow it. A device-tensor scale is read
  once per tensor version and never inside a capture (``neutral.resolve_scale``: a tensor the wrapper has not seen before
  the capture raises there); writing a new value into the tensor after the capture does not reach a replay.
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, Optional, Tuple

import torch

from ...batch_invariant.support import check_device, compute_capability, unsupported
from . import engine, neutral
from .spec import (
    HEAD_DIMS,
    LSE_BASES,
    MASK_CAUSAL,
    MASK_KEY_RANGES,
    MASK_KEY_SET,
    MASK_NON_CAUSAL,
    TH_KV_FMTS,
    mask_mode_of_causal,
    scale_log2,
)
from .spec import class_name as _class_name

CLASS = "attention.bf16"
#: unit tables a ranged delegate keeps per plan() (one per distinct range tensor and window pair; the oldest is dropped first)
RANGE_PLANS_KEPT = 8
#: The KV cache dtypes of the attention classes: bf16 (the bf16 class), the two fp8 formats (the fp8-KV classes).
KV_DTYPES = {
    torch.bfloat16: "bf16",
    torch.float8_e4m3fn: "e4m3",
    torch.float8_e5m2: "e5m2",
    torch.uint8: "nvfp4",  # FlashInfer's packed NVFP4 KV cache (block scales in kv_cache_sf)
}
if hasattr(torch, "float4_e2m1fn_x2"):
    KV_DTYPES[torch.float4_e2m1fn_x2] = "nvfp4"
_SF_BLOCK = 16
#: The compute capabilities the class is stated and tested for: SM100 (B200), SM103 (B300), SM107 (Rubin).
ATTENTION_ARCHS = ((10, 0), (10, 3), (10, 7))
#: Architectures where ``backend="auto"`` takes cuDNN's class even though FlashInfer's class serves them. A custom mask over
#: requests of different query lengths in a use_cuda_graph=True wrapper has no cuDNN path on any of them, nor one at
#: head_dim 256 on SM107; such a deployment selects FlashInfer's class process-wide with ``set_attention_class("flashinfer")``.
#: The bidirectional-ranges wrapper has no cuDNN counterpart and keeps FlashInfer's class on every architecture, so on these
#: architectures a ranged row with an empty range is no longer bit-identical to the causal row of the other wrappers.
AUTO_CUDNN_ARCHS = ((10, 0), (10, 3), (10, 7))
_MAX_PAGE = 128


#: The name of the family in a typed error raised before the KV cache format (hence the class) of a plan is known.
FAMILY = "attention"


def _per_tensor(kv_fmt: str) -> bool:
    """Whether the format's class takes the per-tensor ``k_scale`` / ``v_scale`` as operands (a low-bit class without
    per-(token, head) scales)."""
    return kv_fmt != "bf16" and kv_fmt not in TH_KV_FMTS


def _plan_scale_log2(sm_scale: float) -> float:
    """``scale_log2(sm_scale)``, or ``inf`` beyond the binary32 range: a per-tensor low-bit class may plan such a scale,
    since it forms its constant with ``k_scale`` at ``run()``."""
    try:
        return scale_log2(sm_scale)
    except OverflowError:
        return math.inf


def _dtype(x, name: str, cls: str) -> torch.dtype:
    """A ``plan()`` dtype argument (a ``torch.dtype``, a torch dtype name, or None for bf16); anything that does not name a torch
    dtype raises the typed error of ``cls``."""
    from ...utils import canonicalize_torch_dtype

    if x is None:
        return torch.bfloat16
    try:
        dt = canonicalize_torch_dtype(x)
    except (AttributeError, TypeError):
        dt = None
    if not isinstance(dt, torch.dtype):
        raise unsupported(
            cls, f"{name} {x!r}", "a torch.dtype or the name of one (e.g. torch.uint8)"
        )
    return dt


class BatchInvariantAttention:
    """One instance per wrapper: ``kind`` is ``"decode"`` (paged KV, one or more query tokens per request), ``"prefill"`` (paged
    KV), ``"ragged"`` (the K / V of every request packed along the token dimension) or ``"ranges"`` (paged KV prefill of the
    ranged class: causal plus one bidirectional key range per query token)."""

    CLASS = CLASS

    # an instance outside use_cuda_graph=True, whatever built it: the graph-mode state of __init__ at its defaults
    graph: bool = False
    _causal: bool = True
    _kv_buffers: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
    _fixed: Optional[engine.FixedLaunch] = None
    _frozen_plan: Optional[tuple] = None
    _frozen_run: Optional[tuple] = None
    _has_sinks: Optional[bool] = None
    _qo_buffer: Optional[torch.Tensor] = None
    _max_rows: Optional[int] = None
    _mask_buffer: Optional[torch.Tensor] = None
    _mask_indptr_buffer: Optional[torch.Tensor] = None
    _masked: bool = False
    _frozen_scales: Optional[Tuple[float, float]] = None

    def __init__(
        self,
        float_workspace_buffer: torch.Tensor,
        kv_layout: str,
        kind: str,
        backend: str,
        jit_args,
        use_cuda_graph: bool = False,
    ) -> None:
        assert kind in ("decode", "prefill", "ragged", "ranges"), kind
        if use_cuda_graph and kind == "ranges":
            raise unsupported(
                CLASS,
                "use_cuda_graph=True with batch_invariant=True on the bidirectional-ranges wrapper",
                "an eager run() (it reads the range tensor back to the host to build the work units)",
            )
        if use_cuda_graph and kind == "ragged":
            raise unsupported(
                CLASS,
                "use_cuda_graph=True with batch_invariant=True on the ragged prefill wrapper",
                "capturing run() after plan(): a replay reproduces the planned batch, a new plan() needs a new capture "
                "(the paged decode and prefill wrappers take use_cuda_graph=True)",
            )
        if backend != "auto":
            raise unsupported(
                CLASS,
                f'backend="{backend}" with batch_invariant=True',
                'backend="auto" (the mode selects its own kernels)',
            )
        if jit_args is not None:
            raise unsupported(
                CLASS,
                "jit_args with batch_invariant=True",
                "no JIT customisation (the class has one dataflow)",
            )
        if kv_layout not in ("NHD", "HND"):
            raise unsupported(CLASS, f"kv_layout {kv_layout!r}", '"NHD" or "HND"')
        check_device(float_workspace_buffer.device, CLASS, ATTENTION_ARCHS)
        self.kind = kind
        self.kv_layout = kv_layout
        self.device = float_workspace_buffer.device
        self.workspace = float_workspace_buffer
        self.reset_workspace(float_workspace_buffer)
        self._planned: Optional[engine._Planned] = None
        self._config: Optional[engine.AttnConfig] = None
        self._kv_indptr: Optional[torch.Tensor] = None
        self._kv_indices: Optional[torch.Tensor] = None
        self._sm_scale: Optional[float] = None
        self._scale_log2 = 0.0
        self._window_left = -1
        self._causal = True  # the planned class is not the non-causal one (the ``causal`` of a plan without a mask)
        self._total_q = 0
        self._heads: Tuple[int, int, int] = (0, 0, 0)
        self._page = 1
        self._max_page = -1  # the largest page index the plan references (paged kinds)
        self._total_kv = 0  # the planned packed token count (ragged)
        self._masked = False  # the current plan runs the explicit-key-set class
        # kind "ranges": the planned batch's host metadata and the unit tables built from it per (ranges, windows)
        self._range_meta: Optional[dict] = None
        self._range_plans: Dict[tuple, engine._Planned] = {}
        self._kv_fmt = "bf16"  # the planned KV cache format (spec.KV_FMTS): the class the plan belongs to
        self._kv_dtype = torch.bfloat16
        self._v_sf_swizzled = False  # the planned layout of an NVFP4 cache's V block scales (engine.check_v_sf_layout)
        # use_cuda_graph=True (decode): the caller's persistent page-table buffers, the fixed launch of the first plan and
        # what the first run() asked for
        self.graph = bool(use_cuda_graph)
        self._kv_buffers = None
        self._fixed = None
        self._frozen_plan = None
        self._frozen_run = None
        # the softmax constant and the value scale of the first run() of a per-tensor low-bit KV plan (launch constants of
        # the captured kernels)
        self._frozen_scales = None
        self._has_sinks = (
            None  # the sinks declaration of a use_cuda_graph=True wrapper's plans
        )
        self._qo_buffer = None
        self._max_rows = None  # the packed query rows a plan may hold (prefill)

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
        """The wrappers' page-table buffers under ``use_cuda_graph=True`` (``paged_kv_*_buffer`` on the decode wrapper,
        ``*_buf`` on the prefill wrapper, with its ``qo_indptr_buf`` and ``max_total_num_rows``): ``plan()`` refreshes them
        and the captured kernels read the KV offsets and page indices in place, so they are int32 tensors on the wrapper's
        device. ``custom_mask_buffer`` / ``mask_indptr_buffer`` (the prefill wrapper's ``custom_mask_buf`` /
        ``mask_indptr_buf``): a wrapper built with the mask buffer runs custom masks for its lifetime -- every ``plan()``
        brings one, and the captured kernels read the wrapper's work-unit rows and the masks' key bits from that buffer
        (a contiguous uint8 tensor on the device, whose size is the capacity); the indptr buffer is accepted and not
        written (a request's bits are found through its units)."""
        assert self.graph
        if custom_mask_buffer is not None:
            if self.kind != "prefill":
                raise unsupported(
                    CLASS,
                    f"custom_mask_buf on the {self.kind} wrapper",
                    "custom masks on the paged prefill wrapper",
                )
            t = custom_mask_buffer
            if (
                not isinstance(t, torch.Tensor)
                or t.dtype != torch.uint8
                or t.device != self.device
                or t.dim() != 1
                or not t.is_contiguous()
            ):
                raise unsupported(
                    CLASS,
                    "custom_mask_buf of "
                    + (
                        f"dtype {t.dtype}, shape {tuple(t.shape)} on {t.device}"
                        if isinstance(t, torch.Tensor)
                        else f"type {type(t).__name__}"
                    ),
                    f"a contiguous one-dimensional uint8 buffer on {self.device}",
                )
            # every plan writes the key bits there and the page table into the other buffers, and the captured kernels read
            # both: a mask buffer that shares bytes with one of them, or with the workspace the launch stores its partials
            # in, would be overwritten between the plan and the replay (disjoint slices of one allocation are fine, as is
            # one mask buffer shared by several wrappers)
            for name, other in (
                ("paged_kv_indptr_buf", paged_kv_indptr_buffer),
                ("paged_kv_indices_buf", paged_kv_indices_buffer),
                ("paged_kv_last_page_len_buf", paged_kv_last_page_len_buffer),
                ("qo_indptr_buf", qo_indptr_buffer),
                ("mask_indptr_buf", mask_indptr_buffer),
                ("the float workspace buffer", self.workspace),
            ):
                if isinstance(other, torch.Tensor) and engine._overlaps_any(
                    t, (other,)
                ):
                    raise unsupported(
                        CLASS,
                        f"custom_mask_buf that shares bytes with {name}",
                        "a mask buffer whose byte span is disjoint from the wrapper's other buffers",
                    )
        self._mask_buffer = custom_mask_buffer
        self._mask_indptr_buffer = mask_indptr_buffer
        self._qo_buffer = qo_indptr_buffer
        self._max_rows = max_total_num_rows
        for name, t in (
            ("the KV indptr buffer", paged_kv_indptr_buffer),
            ("the KV page-index buffer", paged_kv_indices_buffer),
            ("the KV last-page-length buffer", paged_kv_last_page_len_buffer),
            ("the query indptr buffer", qo_indptr_buffer),
        ):
            if t is None:
                continue
            if (
                t.dtype != torch.int32
                or t.device != self.device
                or t.dim() != 1
                or not t.is_contiguous()
            ):
                raise unsupported(
                    CLASS,
                    f"{name} of dtype {t.dtype}, shape {tuple(t.shape)} on {t.device}",
                    f"a contiguous one-dimensional int32 buffer on {self.device}",
                )
        self._kv_buffers = (
            paged_kv_indptr_buffer,
            paged_kv_indices_buffer,
            paged_kv_last_page_len_buffer,
        )

    def reset_workspace(self, float_workspace_buffer: torch.Tensor) -> None:
        """The wrappers' ``reset_workspace_buffer``: the next ``plan()`` sizes its split-KV partials in this buffer (the current plan
        keeps the buffer it was built in)."""
        if float_workspace_buffer.device != self.device:
            raise unsupported(
                CLASS,
                f"a float workspace buffer on {float_workspace_buffer.device}",
                f"a workspace on the wrapper's device {self.device}",
            )
        if getattr(self, "_fixed", None) is not None:
            raise unsupported(
                CLASS,
                "a new float workspace buffer after the first plan() of a use_cuda_graph=True wrapper",
                "the workspace the fixed launch was built in (a captured graph holds its address)",
            )
        if float_workspace_buffer.data_ptr() % 16:
            raise unsupported(
                CLASS,
                "a float workspace buffer that is not 16-byte aligned",
                "a 16-byte-aligned workspace",
            )
        if self._mask_buffer is not None and engine._overlaps_any(
            self._mask_buffer, (float_workspace_buffer,)
        ):
            # the rule of bind_graph_buffers, for a workspace given later: a launch stores its partials there
            raise unsupported(
                CLASS,
                "a float workspace buffer that shares bytes with custom_mask_buf",
                "a workspace whose byte span is disjoint from the mask buffer",
            )
        self.workspace = float_workspace_buffer
        # the ranged unit tables are built lazily: the ones built in the old buffer are not reused
        self._range_plans = {}

    #: The wrappers' ``plan()`` arguments the class does not take, with what the class takes instead: any of them set is refused
    #: by ``refuse()``. ``seq_lens`` / ``seq_lens_q`` / ``block_tables`` go to ``plan()`` instead, which accepts them when they
    #: restate what the CSR metadata already says (``neutral.py``).
    _PLAN_ARGS_OUTSIDE_THE_CLASS = {
        "window_right": "window_right 0 (the causal mask)",
        "seq_lens": "the KV lengths of the page table (indptr / last_page_len) or of kv_indptr",
        "seq_lens_q": "the query lengths of qo_indptr",
        "block_tables": "the paged KV CSR triple",
        "prefix_len_ptr": "the causal mask with an optional sliding window (no multi-item scoring)",
        "token_pos_in_items_ptr": "the causal mask with an optional sliding window (no multi-item scoring)",
        "token_pos_in_items_len": "the causal mask with an optional sliding window (no multi-item scoring)",
        "max_item_len_ptr": "the causal mask with an optional sliding window (no multi-item scoring)",
        "v_indptr": "the offsets of kv_indptr for V",
        "o_indptr": "the offsets of qo_indptr for the output",
        "rope_scale": "no fused RoPE (apply RoPE to q / k beforehand)",
        "rope_theta": "no fused RoPE (apply RoPE to q / k beforehand)",
        "positional_arguments": "keyword arguments after the KV cache",
    }

    def refuse(self, **args) -> None:
        """The wrappers call this with the ``plan()`` arguments the class does not take (``name=value``): a value that is set
        (not ``None``, not ``0`` / ``False``) raises the class's typed error before anything is planned."""
        for name, value in args.items():
            if value is None or (isinstance(value, (int, bool)) and not value):
                continue
            raise unsupported(
                CLASS,
                name if isinstance(value, torch.Tensor) else f"{name}={value}",
                self._PLAN_ARGS_OUTSIDE_THE_CLASS.get(name, "the class's own inputs"),
            )

    def check_dtype_args(self, **dtypes) -> None:
        """The wrappers call this with their ``plan()`` dtype arguments (``name=value``) before they canonicalize them: a value that
        names no torch dtype (a string such as ``"nvfp4"``) raises the typed error instead of the lookup's ``AttributeError``."""
        for name, value in dtypes.items():
            _dtype(value, name, FAMILY)

    def workspace_bytes(
        self,
        qo_indptr: Optional[torch.Tensor],
        kv_indptr: torch.Tensor,
        kv_last_page_len: Optional[torch.Tensor],
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        window_left: int = -1,
        q_len_per_req: int = 1,
        *,
        causal: bool = True,
        masked: bool = False,
        packed: bool = False,
        kv_data_type=None,
    ) -> int:
        """The wrappers' ``workspace_size``: the float workspace bytes the split-KV plan of this batch needs (0 when every unit is
        fused; a smaller buffer makes ``plan()`` fall back to fused units, which cost parallelism, never bits). ``causal`` and
        ``masked`` (keyword-only) say what a row of the plan will see, as ``plan()`` decides it (``_check_mask_mode``):
        ``masked`` for a plan with a custom mask (the explicit-key-set class spans every request's whole key range; ``causal``
        is not read), else ``causal`` selects the causal or the non-causal class. Kind ``"ranges"`` (always the ``key_ranges``
        mode): the ranges arrive at ``run()``, so the size is that of the batch whose every token's range is its request's whole
        key range -- an upper bound for any ranges (the unit count does not depend on them and every split group's chunks are at
        most these).
        ``kv_data_type``: the KV cache dtype the batch will be planned with (``None``: bf16); the low-bit classes plan with
        their own default configuration."""
        D = self._check_head_dim(head_dim)
        self._check_heads(num_qo_heads, num_kv_heads)
        page_size = self._check_page_size(page_size)
        if packed and self.graph:
            # the size of a plan that plan() refuses is refused as well
            raise unsupported(
                CLASS,
                "packed_custom_mask on a use_cuda_graph=True wrapper",
                "the unpacked custom_mask (its bits are packed on the device at every plan)",
            )
        mask_mode, window_left = self._check_mask_mode(causal, window_left, masked)
        qo_host, kv_host = self._host_offsets(qo_indptr, kv_indptr, q_len_per_req)
        last_host = None
        if self.kind != "ragged":
            if kv_last_page_len is None:
                raise unsupported(
                    CLASS,
                    "a paged plan without kv_last_page_len",
                    "the paged KV CSR triple",
                )
            last_host = self._host_last_page_len(
                kv_last_page_len, kv_host.numel() - 1, page_size
            )
        q_lens, kv_lens = self._check_requests(
            qo_host,
            kv_host,
            last_host,
            page_size,
            mask_mode,
            self.kind == "decode",
        )
        ranges = None
        if mask_mode == MASK_KEY_RANGES:
            hi = torch.repeat_interleave(
                torch.tensor(kv_lens, dtype=torch.int64, device="cpu"),
                torch.tensor(q_lens, dtype=torch.int64, device="cpu"),
            )
            ranges = torch.stack((torch.zeros_like(hi), hi), dim=1)
        # every low-bit format plans with the same configuration; a dtype the classes do not take is plan()'s to refuse
        kv_fmt = KV_DTYPES.get(_dtype(kv_data_type, "kv_data_type", FAMILY), "bf16")
        return engine.workspace_bytes(
            qo_host,
            kv_host,
            last_host,
            num_qo_heads,
            num_kv_heads,
            D,
            page_size,
            window_left,
            engine.default_config(D=D, kv_fmt=kv_fmt),
            self.device,
            ragged=self.kind == "ragged",
            mask_mode=mask_mode,
            ranges=ranges,
            null_requests=self.kind == "decode",
        )

    # ------------------------------------------------------------------ the checks plan() and workspace_bytes() share
    @staticmethod
    def _check_head_dim(head_dim: int) -> int:
        D = int(head_dim)
        if D not in HEAD_DIMS:
            raise unsupported(CLASS, f"head_dim {D}", f"head dims {list(HEAD_DIMS)}")
        return D

    @staticmethod
    def _check_heads(num_qo_heads: int, num_kv_heads: int) -> None:
        if (
            num_kv_heads <= 0
            or num_qo_heads < num_kv_heads
            or num_qo_heads % num_kv_heads
        ):
            raise unsupported(
                CLASS,
                f"{num_qo_heads} query heads over {num_kv_heads} KV heads",
                "num_qo_heads a positive multiple of num_kv_heads",
            )
        g = num_qo_heads // num_kv_heads
        if g > 128:
            raise unsupported(
                CLASS, f"a GQA group of {g}", "at most 128 query heads per KV head"
            )

    def _check_page_size(self, page_size: int) -> int:
        """The planner's page size: 1 for the ragged layout, else the caller's (a power of two up to ``_MAX_PAGE``)."""
        if self.kind == "ragged":
            page_size = 1
        if page_size < 1 or page_size > _MAX_PAGE or page_size & (page_size - 1):
            raise unsupported(
                CLASS, f"page_size {page_size}", f"a power of two up to {_MAX_PAGE}"
            )
        return page_size

    def _check_mask_mode(
        self, causal: bool, window_left: Optional[int], masked: bool = False
    ) -> Tuple[str, int]:
        """The plan's mask mode (``spec.MASK_MODES``) and the window as the planner takes them -- THE mapping of the wrappers'
        arguments onto the mode: the ranges wrapper always runs the ``key_ranges`` mode (it passes ``causal=False`` by contract
        and that flag is not read), a custom mask selects the ``key_set`` mode whatever ``causal`` says (the mask replaces the
        position-derived keys), and without either ``causal`` selects the causal or the non-causal mode. A window belongs to
        every mode but the non-causal one."""
        if window_left is None:
            window_left = -1
        window_left = int(window_left)
        if window_left < -1:
            raise unsupported(
                CLASS,
                f"window_left {window_left}",
                "window_left >= 0, or -1 for no window",
            )
        if self.kind == "ranges":
            return MASK_KEY_RANGES, window_left
        if masked:
            return MASK_KEY_SET, window_left
        if not causal and window_left >= 0:
            # a symmetric window over a non-causal row would be a further class; the non-causal class sees every key
            raise unsupported(
                CLASS,
                f"window_left {window_left} with causal=False",
                "the whole key range under the non-causal class (a window belongs to the causal class)",
            )
        return mask_mode_of_causal(bool(causal)), window_left

    def _host_offsets(
        self,
        qo_indptr: Optional[torch.Tensor],
        kv_indptr: torch.Tensor,
        q_len_per_req: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The query and KV offsets on the host as int64 (decode: ``q_len_per_req`` query tokens per request), checked for
        the planner: one KV range per request, non-negative offsets below 2^31, query rows from row 0."""
        if self.kind == "decode":
            if q_len_per_req < 1:
                raise unsupported(
                    CLASS,
                    f"q_len_per_req {q_len_per_req}",
                    "at least one query token per request",
                )
            batch = int(kv_indptr.numel()) - 1
            qo_indptr = torch.arange(
                0, batch + 1, dtype=torch.int32, device="cpu"
            ) * int(q_len_per_req)
        else:
            if qo_indptr is None:
                raise unsupported(
                    CLASS, "a plan without qo_indptr", "the packed query offsets"
                )
        kv_host = kv_indptr.to("cpu", non_blocking=False).to(torch.int64)
        qo_host = qo_indptr.to("cpu", non_blocking=False).to(torch.int64)
        if bool((kv_host < 0).any()):
            raise unsupported(
                CLASS,
                f"a negative kv_indptr entry ({int(kv_host.min())})",
                "non-negative KV offsets",
            )
        if qo_host.numel() != kv_host.numel():
            raise unsupported(
                CLASS,
                f"{qo_host.numel() - 1} query requests over {kv_host.numel() - 1} KV requests",
                "one KV range per request",
            )
        if qo_host.numel() and int(qo_host[0]) != 0:
            raise unsupported(
                CLASS,
                f"qo_indptr starting at {int(qo_host[0])}",
                "qo_indptr[0] == 0 (the packed query rows start at row 0)",
            )
        if kv_host.numel() and int(kv_host[-1]) >= 2**31:
            raise unsupported(
                CLASS,
                f"kv_indptr[-1] = {int(kv_host[-1])}",
                "page-table offsets below 2^31 (the kernels read them as int32)",
            )
        return qo_host, kv_host

    @staticmethod
    def _host_last_page_len(
        kv_last_page_len: torch.Tensor, n_requests: int, page_size: int
    ) -> torch.Tensor:
        last_host = kv_last_page_len.to("cpu", non_blocking=False).to(torch.int64)
        if last_host.numel() != n_requests:
            raise unsupported(
                CLASS,
                f"kv_last_page_len of {last_host.numel()} entries for {n_requests} requests",
                "one last-page length per request",
            )
        if bool(((last_host < 0) | (last_host > page_size)).any()):
            raise unsupported(
                CLASS,
                "a kv_last_page_len outside 0..page_size",
                f"last-page lengths in 0..{page_size}",
            )
        return last_host

    @staticmethod
    def _check_requests(
        qo_host: torch.Tensor,
        kv_host: torch.Tensor,
        last_host: Optional[torch.Tensor],
        page_size: int,
        mask_mode: str,
        null_requests: bool = False,
    ) -> Tuple[list, list]:
        """Every request's query and key counts against the planned class (``last_host`` is ``None`` for the ragged layout,
        whose ``kv_host`` holds token offsets): the causal and the ranged class need ``kv_len >= q_len`` (bottom-right
        positions), the non-causal and the explicit-key-set class a key for every request with query tokens. Returns the
        requests' ``(q_lens, kv_lens)``."""
        positional = mask_mode in (MASK_CAUSAL, MASK_KEY_RANGES)
        kv_spans = kv_host[1:] - kv_host[:-1]  # tokens (ragged) or pages
        if last_host is None:
            kv_lens = kv_spans.tolist()
        else:
            # a request without pages has no keys, whatever its last-page entry (the planner's rule)
            kv_lens = torch.where(
                kv_spans > 0, (kv_spans - 1) * page_size + last_host, 0
            ).tolist()
        q_lens = (qo_host[1:] - qo_host[:-1]).tolist()
        for i, (ql, kl) in enumerate(zip(q_lens, kv_lens, strict=True)):
            if ql < 0 or kl < 0:
                raise unsupported(
                    CLASS,
                    f"request {i} with a decreasing qo_indptr / kv_indptr",
                    "non-decreasing offsets",
                )
            if null_requests and kl == 0:
                continue  # a decode request without keys: a null request in either mask mode (it gets no unit)
            if positional and ql > kl:
                raise unsupported(
                    CLASS,
                    f"request {i} with {ql} query tokens over {kl} keys",
                    "kv_len >= q_len per request (the causal class)",
                )
            if not positional and ql > 0 and kl == 0:
                raise unsupported(
                    CLASS,
                    f"request {i} with {ql} query tokens over no key",
                    "at least one key per request with query tokens "
                    + (
                        "(a custom mask selects among the request's keys)"
                        if mask_mode == MASK_KEY_SET
                        else "(a non-causal row sees its request's keys)"
                    ),
                )
        return q_lens, kv_lens

    # ------------------------------------------------------------------ plan
    def plan(
        self,
        *,
        qo_indptr: Optional[torch.Tensor],
        kv_indptr: torch.Tensor,
        kv_indices: Optional[torch.Tensor],
        kv_last_page_len: Optional[torch.Tensor],
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim_qk: int,
        head_dim_vo: Optional[int],
        page_size: int,
        causal: bool,
        window_left: int,
        logits_soft_cap: Optional[float],
        pos_encoding_mode: str,
        q_data_type,
        kv_data_type,
        o_data_type,
        sm_scale: Optional[float],
        q_len_per_req: int = 1,
        non_blocking: bool = True,
        custom_mask: Optional[torch.Tensor] = None,
        packed_custom_mask: Optional[torch.Tensor] = None,
        use_fp16_qk_reduction: bool = False,
        fixed_split_size: Optional[int] = None,
        disable_split_kv: bool = False,
        use_token_head_sf: bool = False,
        rope_scale: Optional[float] = None,
        rope_theta: Optional[float] = None,
        seq_lens: Optional[torch.Tensor] = None,
        seq_lens_q: Optional[torch.Tensor] = None,
        block_tables: Optional[torch.Tensor] = None,
        kv_indptr_host: Optional[torch.Tensor] = None,
        fast: bool = False,
        keep_format: bool = False,
        v_sf_swizzled: bool = False,
        has_sinks: Optional[bool] = None,
        layer_page_size: Optional[int] = None,
    ) -> None:
        """The wrappers' ``plan`` arguments; every input outside the class raises before any work. ``has_sinks`` declares
        whether every ``run()`` of this plan is given sinks (``True`` / ``False``: a run that departs from it raises);
        ``None`` leaves the choice to each run.

        ``v_sf_swizzled`` (the NVFP4-KV class on the paged wrappers) states the layout of the V block scales ``run()`` will be
        given, which the bytes cannot tell: ``False`` is the linear layout ``nvfp4_quantize_append_paged_kv_cache`` writes,
        ``True`` the 4-token swizzle trtllm-gen reads (``engine.check_v_sf_layout``). The K block scales are linear either way.
        The layout is an address of the same scale bytes: the class, its terms and its fingerprint do not depend on it.
        ``keep_format``: a replan that cannot restate ``use_token_head_sf`` / ``v_sf_swizzled``
        (``flashinfer.decode.fast_decode_plan`` has neither argument) keeps those of the wrapper's last plan, as it keeps the
        mask mode, and the two arguments are not read; the KV cache dtype is an argument of that function and is restated.
        The wrappers' own ``plan()`` never sets it: there the two arguments are bools and anything else raises.

        Arguments the class does not consume, at the values serving engines pass on every call (``neutral.py``):
        ``fixed_split_size`` of ``None`` / ``-1`` or any positive size is accepted and not used (the chunk length is a class
        constant, which is what a fixed split asks for); ``disable_split_kv`` selects nothing (split and fused units compute
        the same bits, so the plan is the default plan); ``seq_lens`` / ``seq_lens_q`` must equal the KV / query lengths of the CSR metadata and
        ``block_tables`` must list the pages of the CSR triple -- host tensors are compared on the host, and the block-table
        comparison shares the one readback of the page-index bounds.

        ``fast`` (``flashinfer.decode.fast_decode_plan``): the replan of a ``use_cuda_graph=True`` wrapper. The page indices
        are not range-checked, and what the replan reads from the device depends on where the other metadata is.
        ``kv_indptr`` on the device is copied to the host at every page size unless ``kv_indptr_host``, its host copy, is
        given. ``kv_last_page_len`` on the device is copied to the host from page size 2 up, with or without
        ``kv_indptr_host``, and is not read at page size 1 (a request's key count is its page count, as that function
        assumes); ``kv_last_page_len`` on the host is read at every page size. The replan is free of device readbacks with
        ``kv_indptr_host`` given and either page size 1 or ``kv_last_page_len`` on the host."""
        D = self._check_head_dim(head_dim_qk)
        if head_dim_vo is not None and int(head_dim_vo) != D:
            raise unsupported(
                CLASS,
                f"head_dim_vo {head_dim_vo} with head_dim_qk {D}",
                "equal query and value head dims",
            )
        self._check_heads(num_qo_heads, num_kv_heads)
        g = num_qo_heads // num_kv_heads
        # the KV cache format selects the class; until it is known the typed errors name the family
        kv_dtype = _dtype(kv_data_type, "kv_data_type", FAMILY)
        if kv_dtype not in KV_DTYPES:
            raise unsupported(
                FAMILY,
                f"kv_data_type {kv_dtype}",
                "a bf16, float8_e4m3fn, float8_e5m2 or uint8 (packed NVFP4) KV cache",
            )
        kv_fmt = KV_DTYPES[kv_dtype]
        if kv_fmt == "nvfp4":
            kv_dtype = torch.uint8  # the packed cache's storage dtype (a float4_e2m1fn_x2 cache is viewed as its bytes)
        cls = _class_name(kv_fmt)
        for name, dt in (
            ("q_data_type", q_data_type),
            ("o_data_type", o_data_type),
        ):
            if _dtype(dt, name, cls) != torch.bfloat16:
                raise unsupported(
                    cls,
                    f"{name} {_dtype(dt, name, cls)}",
                    "bf16 queries and output (the KV cache may be bf16, float8_e4m3fn, float8_e5m2 or packed NVFP4)",
                )
        page_size = self._check_page_size(page_size)
        masked = custom_mask is not None or packed_custom_mask is not None
        if masked and self.kind in ("decode", "ranges"):
            raise unsupported(
                CLASS,
                f"a custom mask on the {self.kind} wrapper",
                "the causal mask with an optional sliding window, or the non-causal class"
                if self.kind == "decode"
                else "the causal keys and the bidirectional ranges of run()",
            )
        if self.kind == "ranges" and window_left not in (None, -1):
            raise unsupported(
                CLASS,
                f"window_left {window_left} at plan()",
                "the windows of run(causal_window_left=..., range_window_left=...)",
            )
        if keep_format:
            use_token_head_sf = self._kv_fmt in TH_KV_FMTS
            v_sf_swizzled = self._v_sf_swizzled
        try:
            engine.check_v_sf_layout(
                v_sf_swizzled, kv_fmt, self.kind == "ragged", page_size
            )
        except ValueError as e:
            raise unsupported(
                cls,
                f"v_sf_swizzled={v_sf_swizzled!r}",
                "False (linear V block scales, the layout nvfp4_quantize_append_paged_kv_cache writes) for every class, or "
                "True (the 4-token swizzle of trtllm-gen) for a packed NVFP4 cache on the paged wrappers with a page size "
                f"that is a multiple of {engine.V_SF_SWIZZLE_TOKENS} ({e})",
            ) from None
        if logits_soft_cap is not None and logits_soft_cap > 0:
            raise unsupported(
                CLASS, f"logits_soft_cap {logits_soft_cap}", "no logits soft cap"
            )
        if pos_encoding_mode not in ("NONE", 0, None):
            raise unsupported(
                CLASS,
                f"pos_encoding_mode {pos_encoding_mode!r}",
                'pos_encoding_mode "NONE" (apply RoPE to q / k beforehand)',
            )
        if rope_scale is not None or rope_theta is not None:
            raise unsupported(CLASS, "rope_scale / rope_theta", "no fused RoPE")
        if use_fp16_qk_reduction:
            raise unsupported(
                CLASS,
                "use_fp16_qk_reduction",
                "the fp32 score accumulation of the class",
            )
        neutral.check_split_request(CLASS, fixed_split_size, disable_split_kv)
        if use_token_head_sf:
            if kv_fmt + "th" not in TH_KV_FMTS:
                raise unsupported(
                    cls,
                    f"use_token_head_sf with kv_data_type {kv_dtype}",
                    "per-(token, head) scales over a float8_e4m3fn or float8_e5m2 KV cache",
                )
            kv_fmt += "th"
            cls = _class_name(kv_fmt)
        if causal is None:
            # a replan that does not restate the mask mode (``fast_decode_plan`` has no such argument): the last plan's stays
            causal = self._causal
        mask_mode, window_left = self._check_mask_mode(causal, window_left, masked)
        if kv_fmt != "bf16" and mask_mode in (MASK_KEY_RANGES, MASK_KEY_SET):
            raise unsupported(
                cls,
                (
                    "bidirectional ranges"
                    if mask_mode == MASK_KEY_RANGES
                    else "a custom mask"
                )
                + f" with a {kv_dtype} KV cache"
                + (" and per-(token, head) scales" if kv_fmt in TH_KV_FMTS else ""),
                "a bf16 KV cache with a custom mask or bidirectional ranges (the classes whose rows' keys are data are "
                "bf16-KV classes), or this cache under the causal or the non-causal class",
            )
        if has_sinks and mask_mode in (MASK_KEY_RANGES, MASK_KEY_SET):
            raise unsupported(
                CLASS,
                "has_sinks=True with "
                + (
                    "bidirectional ranges" if self.kind == "ranges" else "a custom mask"
                ),
                "no sinks (the classes whose rows' keys are data have no sink member)",
            )
        if sm_scale is not None:
            try:
                if _per_tensor(kv_fmt):
                    # the class's constant is formed with k_scale: run() checks it, when the scale is known
                    engine.check_sm_scale_operand(sm_scale)
                else:
                    engine.check_sm_scale(sm_scale, None if kv_fmt == "bf16" else 1.0)
            except (ValueError, TypeError):
                raise unsupported(
                    CLASS,
                    f"sm_scale {sm_scale}",
                    "a positive finite sm_scale whose log2 scale is a nonzero binary32 number",
                ) from None
        if self.kind == "decode":
            if q_len_per_req < 1:
                raise unsupported(
                    CLASS,
                    f"q_len_per_req {q_len_per_req}",
                    "at least one query token per request",
                )
            batch = int(kv_indptr.numel()) - 1
            if self.graph:
                # the regular wrappers' frozen shape, with their errors
                if self._kv_buffers is None:
                    raise RuntimeError(
                        "use_cuda_graph=True needs the wrapper's paged_kv_*_buffer tensors"
                    )
                fixed_batch = self._kv_buffers[2].numel()
                if batch != fixed_batch:
                    raise ValueError(
                        "The batch size should be fixed in cudagraph mode, the runtime batch size {} "
                        " mismatches the batch size set during initialization {}".format(
                            batch, fixed_batch
                        )
                    )
                if kv_indices is not None and kv_indices.numel() > (
                    self._kv_buffers[1].numel()
                ):
                    raise ValueError(
                        "The size of indices should be less than or equal to the allocated buffer"
                    )
                if self._fixed is not None and (
                    self._fixed.q_len_per_req != int(q_len_per_req)
                ):
                    raise ValueError(
                        "q_len_per_req is part of the frozen cudagraph shape: "
                        f"this wrapper was planned with {self._fixed.q_len_per_req}, got "
                        f"{q_len_per_req}. Use a separate wrapper per q_len_per_req."
                    )
            qo_indptr = torch.arange(
                0, batch + 1, dtype=torch.int32, device="cpu"
            ) * int(q_len_per_req)
        else:
            if qo_indptr is None:
                raise unsupported(
                    CLASS, "a plan without qo_indptr", "the packed query offsets"
                )
            if self.graph:
                # the regular wrapper's frozen shape, with its errors
                if self._kv_buffers is None:
                    raise RuntimeError(
                        "use_cuda_graph=True needs the wrapper's page-table buffers"
                    )
                batch = int(qo_indptr.numel()) - 1
                fixed_batch = self._kv_buffers[2].numel()
                if batch != fixed_batch:
                    raise ValueError(
                        "The batch size should be fixed during the lifecycle of the wrapper in "
                        "cuda graph mode, the runtime batch size {} mismatches the batch size {} "
                        " set during initialization.".format(batch, fixed_batch)
                    )
                if kv_indices is not None and kv_indices.numel() > (
                    self._kv_buffers[1].numel()
                ):
                    raise ValueError(
                        "The length of paged_kv_indices exceeds the allocated buffer size."
                    )
        # the page-table metadata is one-dimensional, as on the regular wrappers: refused here, before anything is planned
        # or written (a use_cuda_graph=True plan copies these into its buffers after its tables are published)
        for name, t in (
            ("qo_indptr", qo_indptr),
            ("kv_indptr", kv_indptr),
            ("kv_indptr_host", kv_indptr_host),
            ("kv_indices", kv_indices),
            ("kv_last_page_len", kv_last_page_len),
        ):
            if t is not None and t.dim() != 1:
                raise unsupported(
                    CLASS,
                    f"{name} of shape {tuple(t.shape)}",
                    "one-dimensional page-table metadata",
                )
        if kv_indptr_host is not None and kv_indptr_host.numel() != kv_indptr.numel():
            raise unsupported(
                CLASS,
                f"kv_indptr_host of {kv_indptr_host.numel()} entries with a kv_indptr of {kv_indptr.numel()}",
                "a host kv_indptr override of kv_indptr's length",
            )
        kv_indptr_host = (
            (kv_indptr if kv_indptr_host is None else kv_indptr_host)
            .to("cpu", non_blocking=False)
            .to(torch.int64)
        )
        qo_host = qo_indptr.to("cpu", non_blocking=False).to(torch.int64)
        if bool((kv_indptr_host < 0).any()):
            raise unsupported(
                CLASS,
                f"a negative kv_indptr entry ({int(kv_indptr_host.min())})",
                "non-negative KV offsets",
            )
        if qo_host.numel() != kv_indptr_host.numel():
            raise unsupported(
                CLASS,
                f"{qo_host.numel() - 1} query requests over {kv_indptr_host.numel() - 1} KV requests",
                "one KV range per request",
            )
        kv_spans = kv_indptr_host[1:] - kv_indptr_host[:-1]  # tokens (ragged) or pages
        if (
            self.graph
            and self.kind == "prefill"
            and self._max_rows is not None
            and qo_host.numel()
            and int(qo_host[-1]) > self._max_rows
        ):
            raise ValueError(
                "The total number of rows in qo_indptr {} in cuda graph mode cannot "
                "exceed the number of rows set during initialization {}.".format(
                    int(qo_host[-1]), self._max_rows
                )
            )
        if qo_host.numel() and int(qo_host[0]) != 0:
            raise unsupported(
                CLASS,
                f"qo_indptr starting at {int(qo_host[0])}",
                "qo_indptr[0] == 0 (the packed query rows start at row 0)",
            )
        if kv_indptr_host.numel() and int(kv_indptr_host[-1]) >= 2**31:
            raise unsupported(
                CLASS,
                f"kv_indptr[-1] = {int(kv_indptr_host[-1])}",
                "page-table offsets below 2^31 (the kernels read them as int32)",
            )
        last_host = None
        max_page = -1
        kv_lens_alt = None  # paged kinds: the lengths `flashinfer.page.get_seq_lens` states (they differ on pageless requests)
        if self.kind == "ragged":
            if block_tables is not None:
                raise unsupported(
                    CLASS,
                    "block_tables on the ragged wrapper",
                    self._PLAN_ARGS_OUTSIDE_THE_CLASS["block_tables"],
                )
            kv_lens = kv_spans.tolist()
        else:
            if kv_last_page_len is None or kv_indices is None:
                raise unsupported(
                    CLASS,
                    "a paged plan without kv_indices / kv_last_page_len",
                    "the paged KV CSR triple",
                )
            if fast and page_size == 1 and kv_last_page_len.device.type != "cpu":
                # a fast replan reads nothing back from the device: with one-key pages a request's key count is its page
                # count (a request without keys has no page); last-page lengths given on the host are read below
                last_host = torch.ones(kv_spans.numel(), dtype=torch.int64)
            else:
                last_host = kv_last_page_len.to("cpu", non_blocking=False).to(
                    torch.int64
                )
            if last_host.numel() != kv_spans.numel():
                raise unsupported(
                    CLASS,
                    f"kv_last_page_len of {last_host.numel()} entries for {kv_spans.numel()} requests",
                    "one last-page length per request",
                )
            if bool(((last_host < 0) | (last_host > page_size)).any()):
                raise unsupported(
                    CLASS,
                    "a kv_last_page_len outside 0..page_size",
                    f"last-page lengths in 0..{page_size}",
                )
            n_pages = int(kv_indptr_host[-1]) if kv_indptr_host.numel() else 0
            if kv_indices.numel() < n_pages:
                raise unsupported(
                    CLASS,
                    f"kv_indices of {kv_indices.numel()} entries for kv_indptr[-1] = {n_pages}",
                    "one page index per referenced page",
                )
            if block_tables is not None:
                neutral.check_block_table_shape(CLASS, block_tables, kv_spans)
            # a prefill wrapper under use_cuda_graph checks the page indices at its first plan only: later plans run before
            # every replay and a range check is a device readback
            unchecked = fast or (
                self.graph and self.kind == "prefill" and self._fixed is not None
            )
            if n_pages and not unchecked:
                used = kv_indices[:n_pages]
                bounds = torch.aminmax(used)
                scalars = [bounds.min, bounds.max]
                if block_tables is not None and not bool((kv_spans < 0).any()):
                    scalars.append(
                        neutral.block_table_mismatches(
                            block_tables, kv_indices, kv_indptr_host, kv_spans
                        )
                    )
                # Only these scalars cross from CUDA; one readback waits for all of them.
                on = next((s.device for s in scalars if s.is_cuda), None)
                if on is not None:
                    values = (
                        torch.stack([s.to(on, torch.int64) for s in scalars])
                        .to("cpu", non_blocking=False)
                        .tolist()
                    )
                else:
                    values = [int(s) for s in scalars]
                lo, hi = values[:2]
                if lo < 0:
                    raise unsupported(
                        CLASS, "a negative page index", "page indices in 0..num_pages-1"
                    )
                if len(values) > 2 and values[2]:
                    raise neutral.block_table_mismatch_error(CLASS, values[2])
                max_page = hi  # checked against the cache at run()
            # a request without pages has no keys, whatever its last-page entry (the planner's rule)
            kv_lens = torch.where(
                kv_spans > 0, (kv_spans - 1) * page_size + last_host, 0
            ).tolist()
            if seq_lens is not None:
                kv_lens_alt = torch.where(
                    kv_spans > 0, (kv_spans - 1) * page_size + last_host, last_host
                ).tolist()
        q_lens = (qo_host[1:] - qo_host[:-1]).tolist()
        # the causal and the ranged class place rows bottom-right; the other two need a key per request with query tokens
        positional = mask_mode in (MASK_CAUSAL, MASK_KEY_RANGES)
        for i, (ql, kl) in enumerate(zip(q_lens, kv_lens, strict=True)):
            if ql < 0 or kl < 0:
                raise unsupported(
                    CLASS,
                    f"request {i} with a decreasing qo_indptr / kv_indptr",
                    "non-decreasing offsets",
                )
            # a decode request without keys is a null request in either mask mode: no unit, its rows filled at run()
            if self.kind == "decode" and kl == 0:
                continue
            if positional and ql > kl:
                raise unsupported(
                    CLASS,
                    f"request {i} with {ql} query tokens over {kl} keys",
                    "kv_len >= q_len per request (the causal class)",
                )
            if not positional and ql > 0 and kl == 0:
                raise unsupported(
                    CLASS,
                    f"request {i} with {ql} query tokens over no key",
                    "at least one key per request with query tokens "
                    + (
                        "(a custom mask selects among the request's keys)"
                        if mask_mode == MASK_KEY_SET
                        else "(a non-causal row sees its request's keys)"
                    ),
                )
        if seq_lens is not None:
            neutral.check_lengths(
                CLASS,
                "seq_lens",
                seq_lens,
                kv_lens,
                "kv_indptr" if self.kind == "ragged" else "the page table",
                kv_lens_alt,
            )
        if seq_lens_q is not None:
            if self.kind == "decode":
                raise unsupported(
                    CLASS,
                    "seq_lens_q on the decode wrapper",
                    "q_len_per_req query tokens per request",
                )
            neutral.check_lengths(CLASS, "seq_lens_q", seq_lens_q, q_lens, "qo_indptr")
        key_sets = None
        if masked:
            for name, t in (
                ("custom_mask", custom_mask),
                ("packed_custom_mask", packed_custom_mask),
            ):
                if t is not None and not isinstance(t, torch.Tensor):
                    raise unsupported(
                        CLASS, f"{name} of type {type(t).__name__}", "a torch.Tensor"
                    )
        if self.graph and self.kind == "prefill":
            self._check_graph_mask(custom_mask, packed_custom_mask, q_lens, kv_lens)
        elif masked:
            # the rows' key sets in the kernels' layout, from a snapshot of the caller's mask (a later in-place change cannot reach
            # the plan); the window is ANDed into the sets here
            try:
                key_sets = engine.pack_key_sets(
                    q_lens,
                    kv_lens,
                    custom_mask if packed_custom_mask is None else None,
                    packed_custom_mask,
                    window_left,
                )
            except ValueError as e:
                raise unsupported(
                    CLASS,
                    str(e),
                    "a custom_mask of sum(q_len * kv_len) elements, or its segment_packbits(bitorder='little') bytes",
                ) from None
        config = engine.default_config(D=D, kv_fmt=kv_fmt)
        if (
            D in engine.Q2_DEFAULT_DIMS
            and self.kind != "decode"
            and g >= engine.Q2_DEFAULT_MIN_GROUP[D]
            and kv_fmt == "bf16"
        ):
            from dataclasses import replace

            from .swaps.operands import arch_smem_cap

            # the paired placement (two Q tiles per CTA, one per softmax warpgroup): same bits, faster prefill (paged and ragged) from GQA
            # group engine.Q2_DEFAULT_MIN_GROUP up (smaller groups keep the one-warpgroup body). Its two Q tiles and the
            # smem O_m leave room for a 4-slot K / V ring on 328 KB parts (SM107) and a 3-slot ring on 228 KB parts (SM100 / SM103) at
            # D = 64; at D = 128 the placement fits the 328 KB parts only (engine.Q2_RING)
            slots = engine.Q2_RING[D][arch_smem_cap(self.device) >= (300 << 10)]
            if slots:
                config = replace(config, softmax_wgs=2, q2=True, kv_slots=slots)
        if self.graph:
            # the fixed launch's tables and the page-table buffers are written in place. Under inference mode the writes are legal
            # for tensors created inside it (a wrapper built or first planned under torch.inference_mode()) and outside it alike,
            # so a wrapper may be built, planned and replanned on either side
            with torch.inference_mode():
                self._plan_fixed(
                    config,
                    qo_host,
                    kv_indptr_host,
                    last_host,
                    kv_indptr,
                    kv_indices,
                    kv_last_page_len,
                    num_qo_heads,
                    num_kv_heads,
                    D,
                    page_size,
                    int(window_left),
                    float(sm_scale) if sm_scale is not None else 1.0 / math.sqrt(D),
                    int(q_len_per_req),
                    non_blocking,
                    max_page,
                    fast,
                    qo_indptr,
                    has_sinks,
                    mask_mode=mask_mode,
                    key_mask=custom_mask if masked else None,
                    kv_fmt=kv_fmt,
                    kv_dtype=kv_dtype,
                    v_sf_swizzled=v_sf_swizzled,
                    cls=cls,
                )
            self._masked = masked
            return
        range_meta = None
        planned = None
        if self.kind == "ranges":
            # the unit table needs the ranges, which arrive at run(): keep what it is built from, as host snapshots -- the
            # conversions above return the caller's own tensors for CPU int64 metadata, and a caller may reuse its arrays
            # in place between plan() and run()
            qo_host, kv_indptr_host = qo_host.clone(), kv_indptr_host.clone()
            last_host = last_host.clone() if last_host is not None else None
            q_len_t = qo_host[1:] - qo_host[:-1]
            # host tensors whatever the process's default device
            kv_len_t = torch.tensor(kv_lens, dtype=torch.int64, device="cpu")
            first = kv_len_t - q_len_t  # the position of a request's first query token
            tok = torch.arange(int(qo_host[-1]) if qo_host.numel() else 0, device="cpu")
            range_meta = {
                "qo": qo_host,
                "kv": kv_indptr_host,
                "last": last_host,
                "pos": tok
                - torch.repeat_interleave(qo_host[:-1], q_len_t)
                + torch.repeat_interleave(first, q_len_t),
                "kv_len": torch.repeat_interleave(kv_len_t, q_len_t),
            }
        else:
            planned, config = self._plan_units(
                qo_host,
                kv_indptr_host,
                last_host,
                num_qo_heads,
                num_kv_heads,
                D,
                page_size,
                window_left,
                config,
                causal=mask_mode != MASK_NON_CAUSAL,
                key_sets=key_sets,
                has_sinks=has_sinks,
                kv_fmt=kv_fmt,
            )
        # the kernels read the page table on the device as int32 (CPU metadata, as the other wrappers accept, is staged here) from
        # snapshots: kv_indptr's is the plan's own (engine.plan_attention: the descriptor table holds its offsets; kind "ranges"
        # builds its plans at run()), kv_indices' is taken here; a later in-place change by the caller cannot reach a plan built
        # from the old values, and the plan is published only once everything it runs with exists
        kv_indices_dev = (
            kv_indices.to(
                device=self.device,
                dtype=torch.int32,
                non_blocking=non_blocking,
                copy=True,
            ).contiguous()
            if kv_indices is not None
            else torch.zeros(1, dtype=torch.int32, device=self.device)
        )
        self._planned = planned
        self._range_meta = range_meta
        self._range_plans = {}
        self._config = config
        self._kv_indptr = planned.kv_indptr if planned is not None else None
        self._kv_indices = kv_indices_dev
        self._max_page = max_page
        self._total_kv = int(kv_indptr_host[-1]) if kv_indptr_host.numel() else 0
        self._sm_scale = float(sm_scale) if sm_scale is not None else 1.0 / math.sqrt(D)
        self._scale_log2 = _plan_scale_log2(self._sm_scale)
        self._window_left = int(window_left)
        self._causal = mask_mode != MASK_NON_CAUSAL
        self._total_q = int(qo_host[-1].item()) if qo_host.numel() else 0
        self._heads = (num_qo_heads, num_kv_heads, D)
        self._page = page_size
        self._masked = masked
        self._kv_fmt = kv_fmt
        self._kv_dtype = kv_dtype
        self._v_sf_swizzled = v_sf_swizzled
        self.CLASS = cls  # the planned class names the typed errors from here on

    def _check_graph_mask(
        self,
        custom_mask: Optional[torch.Tensor],
        packed_custom_mask: Optional[torch.Tensor],
        q_lens: list,
        kv_lens: list,
    ) -> None:
        """A paged prefill plan under ``use_cuda_graph=True`` against the wrapper's mask buffer: the buffer decides, for the
        wrapper's lifetime, whether its plans bring a custom mask (the captured kernels are those of one mask mode)."""
        masked = custom_mask is not None or packed_custom_mask is not None
        if not masked:
            if self._mask_buffer is not None:
                raise unsupported(
                    CLASS,
                    "a plan() without a custom mask on a use_cuda_graph=True wrapper built with custom_mask_buf",
                    "a custom mask at every plan (the buffer selects the explicit-key-set class for the wrapper's lifetime), "
                    "or a wrapper built without custom_mask_buf",
                )
            return
        # the regular wrapper's two errors, by their text, as the class's typed error (a ``ValueError`` too)
        for name, buf in (
            ("custom_mask_buf", self._mask_buffer),
            ("mask_indptr_buf", self._mask_indptr_buffer),
        ):
            if buf is None:
                raise unsupported(
                    CLASS,
                    f"a custom mask on a use_cuda_graph=True wrapper built without {name} ({name} must be initialized "
                    "with a torch.Tensor in cuda graph mode if we use custom mask in attention computation)",
                    "a wrapper built with custom_mask_buf and mask_indptr_buf",
                )
        if packed_custom_mask is not None:
            raise unsupported(
                CLASS,
                "packed_custom_mask on a use_cuda_graph=True wrapper",
                "the unpacked custom_mask (its bits are packed on the device at every plan)",
            )
        assert custom_mask is not None
        if custom_mask.device != self.device and custom_mask.device.type != "cpu":
            raise unsupported(
                CLASS,
                f"a custom_mask on {custom_mask.device}",
                f"a mask on the wrapper's device {self.device} or on the CPU",
            )
        want = sum(ql * kl for ql, kl in zip(q_lens, kv_lens, strict=True))
        if custom_mask.numel() != want:
            raise unsupported(
                CLASS,
                f"custom_mask: {custom_mask.numel()} elements; the batch's masks have sum(q_len * kv_len) = {want}",
                "a custom_mask of sum(q_len * kv_len) elements",
            )

    def _plan_units(
        self,
        qo_host: torch.Tensor,
        kv_indptr_host: torch.Tensor,
        last_host: Optional[torch.Tensor],
        num_qo_heads: int,
        num_kv_heads: int,
        D: int,
        page_size: int,
        window_left: int,
        config: engine.AttnConfig,
        *,
        causal: bool = True,
        key_sets: Optional[engine.KeySets] = None,
        ranges: Optional[torch.Tensor] = None,
        has_sinks: Optional[bool] = None,
        kv_fmt: str = "bf16",
    ) -> Tuple[engine._Planned, engine.AttnConfig]:
        """The engine's plan in the wrapper's workspace, and the configuration it was built with. ``key_sets`` (the ``key_set``
        mode) or ``ranges`` (the ``key_ranges`` mode) select what a row sees; neither: the causal mode, or with
        ``causal=False`` the non-causal mode (``engine.plan_attention``). ``kv_fmt``: the planned KV cache format."""
        # the visibility data of the two modes whose keys are data; the other two plans state nothing here
        visibility: Dict[str, Any] = {
            name: data
            for name, data in (("key_sets", key_sets), ("ranges", ranges))
            if data is not None
        }
        # the bf16 class's plan reaches the engine with the bf16 class's arguments; a low-bit class adds its cache format
        fmt_kw: Dict[str, Any] = {} if kv_fmt == "bf16" else {"kv_fmt": kv_fmt}
        try:
            planned = engine.plan_attention(
                qo_host,
                kv_indptr_host,
                last_host,
                num_qo_heads,
                num_kv_heads,
                D,
                page_size,
                window_left,
                config,
                self.workspace,
                self.device,
                ragged=self.kind == "ragged",
                causal=causal,
                has_sinks=has_sinks,
                null_requests=self.kind == "decode",
                **visibility,
                **fmt_kw,
            )
        except engine.WorkspaceTooSmall:
            # the planner's split units need more partials space than the caller's workspace holds: plan fused units instead (every unit
            # keeps all its chunks in one CTA; the same bits, R3 -- the split kind only buys parallelism), which needs no partials at all
            from dataclasses import replace

            config = replace(config, split_policy="fused")
            try:
                planned = engine.plan_attention(
                    qo_host,
                    kv_indptr_host,
                    last_host,
                    num_qo_heads,
                    num_kv_heads,
                    D,
                    page_size,
                    window_left,
                    config,
                    self.workspace,
                    self.device,
                    ragged=self.kind == "ragged",
                    causal=causal,
                    has_sinks=has_sinks,
                    null_requests=self.kind == "decode",
                    **visibility,
                    **fmt_kw,
                )
            except engine.WorkspaceTooSmall as e:
                raise unsupported(
                    CLASS,
                    f"a float workspace buffer of {self.workspace.numel() * self.workspace.element_size()} bytes",
                    f"at least {e.needed} bytes for this batch's split-KV partials",
                ) from None
        return planned, config

    def _plan_fixed(
        self,
        config: engine.AttnConfig,
        qo_host: torch.Tensor,
        kv_indptr_host: torch.Tensor,
        last_host: torch.Tensor,
        kv_indptr: torch.Tensor,
        kv_indices: torch.Tensor,
        kv_last_page_len: torch.Tensor,
        Hq: int,
        Hkv: int,
        D: int,
        page: int,
        window_left: int,
        sm_scale: float,
        q_len_per_req: int,
        non_blocking: bool,
        max_page: int,
        fast: bool,
        qo_indptr: Optional[torch.Tensor] = None,
        has_sinks: Optional[bool] = None,
        *,
        mask_mode: str,
        key_mask: Optional[torch.Tensor] = None,
        kv_fmt: str = "bf16",
        kv_dtype: torch.dtype = torch.bfloat16,
        v_sf_swizzled: bool = False,
        cls: str = CLASS,
    ) -> None:
        """The plan of a ``use_cuda_graph=True`` wrapper: the first builds the fixed launch, every one is written into its
        tables and the wrapper's page-table buffers (``engine.FixedLaunch``), after the frozen options are checked. A prefill
        wrapper's kernel knobs (the paired placement, the ring) are those of the first plan; its row capacity is
        ``max_total_num_rows`` or, without it, the first plan's row count. ``kv_fmt`` (with its cache dtype and the planned
        class's name ``cls``) and ``v_sf_swizzled`` select the captured kernels like the mask mode and are frozen with it."""
        assert self._kv_buffers is not None
        indptr_buf, indices_buf, last_buf = self._kv_buffers
        c = _plan_scale_log2(sm_scale)
        # the mask mode is frozen with the rest: it selects the captured kernels (the body and the fixup of that class), as do
        # the KV cache format and the layout of an NVFP4 cache's V block scales
        frozen = (
            Hq,
            Hkv,
            D,
            page,
            window_left,
            # a per-tensor class forms its constant with k_scale at run(): its plan is identified by sm_scale itself
            sm_scale if _per_tensor(kv_fmt) else c,
            mask_mode,
            kv_fmt,
            bool(v_sf_swizzled),
        )
        if self._frozen_plan is not None and frozen != self._frozen_plan:
            names = (
                "num_qo_heads",
                "num_kv_heads",
                "head_dim",
                "page_size",
                "window_left",
                "sm_scale (its binary32 log2 scale)",
                "causal (the mask mode)",
                "kv_data_type / use_token_head_sf (the KV cache format)",
                "v_sf_swizzled",
            )
            changed = ", ".join(
                f"{n} {new} after {old}"
                for n, new, old in zip(names, frozen, self._frozen_plan, strict=True)
                if new != old
            )
            raise unsupported(
                cls,
                f"a plan() of a use_cuda_graph=True wrapper with {changed}",
                "the options of the wrapper's first plan (a captured graph holds them); only the KV lengths and the page "
                "table may change",
            )
        # the sinks declaration selects the captured kernels: the first one given is the wrapper's, and a plan without one
        # (a fast replan has no such argument) keeps it
        if has_sinks is not None:
            if self._has_sinks is not None and bool(has_sinks) != self._has_sinks:
                raise unsupported(
                    cls,
                    f"a plan() of a use_cuda_graph=True wrapper with has_sinks={has_sinks} after has_sinks={self._has_sinks}",
                    "the sinks declaration of the wrapper's first plan (a captured graph holds the kernels it selects)",
                )
            if self._frozen_run is not None and self._frozen_run[2] != bool(has_sinks):
                raise unsupported(
                    cls,
                    f"has_sinks={has_sinks} on a use_cuda_graph=True wrapper whose first run() was "
                    + ("with" if self._frozen_run[2] else "without")
                    + " sinks",
                    "the presence of sinks of the wrapper's first run()",
                )
        total_q = int(qo_host[-1].item()) if qo_host.numel() else 0
        # the launch and the row capacity of a first plan become the wrapper's only once that plan has succeeded
        fixed, max_rows = self._fixed, self._max_rows
        if fixed is None:
            decode = self.kind == "decode"
            if not decode and max_rows is None:
                max_rows = total_q
            fixed = engine.FixedLaunch(
                qo_host.numel() - 1,
                q_len_per_req if decode else None,
                Hq,
                Hkv,
                D,
                page,
                config,
                self.workspace,
                self.device,
                max_rows=None if decode else max_rows,
                kv_indptr=indptr_buf,
                mask_mode=mask_mode,
                key_buffer=self._mask_buffer if key_mask is not None else None,
                kv_fmt=kv_fmt,
            )
        else:
            from dataclasses import replace

            # the kernel is the first plan's; the unit kind is this plan's
            config = replace(fixed.config, split_policy=config.split_policy)
        fmt_kw: Dict[str, Any] = {} if kv_fmt == "bf16" else {"kv_fmt": kv_fmt}
        planned = engine.plan_attention(
            qo_host,
            kv_indptr_host,
            last_host,
            Hq,
            Hkv,
            D,
            page,
            window_left,
            config,
            causal=mask_mode != MASK_NON_CAUSAL,
            fixed=fixed,
            non_blocking=non_blocking,
            has_sinks=self._has_sinks if has_sinks is None else bool(has_sinks),
            key_mask=key_mask,
            **fmt_kw,
        )
        # the captured kernels read the page table from the wrapper's buffers: refreshed here unless the caller's tensors are
        # those buffers
        for buf, src in (
            (indptr_buf, kv_indptr),
            (indices_buf, kv_indices),
            (last_buf, None if fast else kv_last_page_len),
            (self._qo_buffer, qo_indptr),
        ):
            if buf is None:
                continue
            if src is None or (
                src.device == buf.device and src.data_ptr() == buf.data_ptr()
            ):
                continue
            buf[: src.numel()].copy_(src, non_blocking=non_blocking)
        if has_sinks is not None:
            self._has_sinks = bool(has_sinks)
        self._fixed, self._max_rows = fixed, max_rows
        self._planned = planned
        self._config = config
        self._kv_indptr = indptr_buf
        self._kv_indices = indices_buf
        self._max_page = max_page
        self._total_kv = int(kv_indptr_host[-1]) if kv_indptr_host.numel() else 0
        self._sm_scale = sm_scale
        self._scale_log2 = c
        self._window_left = window_left
        self._causal = mask_mode != MASK_NON_CAUSAL
        self._total_q = total_q
        self._heads = (Hq, Hkv, D)
        self._page = page
        self._kv_fmt = kv_fmt
        self._kv_dtype = kv_dtype
        self._v_sf_swizzled = v_sf_swizzled
        self.CLASS = cls  # the planned class names the typed errors from here on
        self._frozen_plan = frozen

    def validate_forward_options(
        self,
        *,
        sm_scale: Optional[float] = None,
        pos_encoding_mode=None,
        logits_soft_cap: Optional[float] = None,
        rope_scale: Optional[float] = None,
        rope_theta: Optional[float] = None,
        window_left: Optional[int] = None,
        causal: Optional[bool] = None,
        use_fp16_qk_reduction: bool = False,
    ) -> None:
        """Check deprecated ``forward()`` overrides without changing the wrapper or its plan."""
        if self._planned is None:
            raise RuntimeError("plan() must be called before forward()")
        effective_scale = (
            sm_scale if sm_scale is not None else 1.0 / math.sqrt(self._heads[2])
        )
        try:
            if _per_tensor(self._kv_fmt):
                c = _plan_scale_log2(engine.check_sm_scale_operand(effective_scale))
            else:
                c = engine.check_sm_scale(
                    effective_scale, None if self._kv_fmt == "bf16" else 1.0
                )
        except ValueError:
            raise unsupported(
                CLASS,
                f"sm_scale {sm_scale}",
                "a positive finite sm_scale whose log2 scale is a nonzero binary32 number",
            ) from None
        # The kernel consumes a binary32 log2 scale, not the caller's Python float; a per-tensor class forms it with
        # k_scale at run(), from the planned sm_scale itself.
        if (
            effective_scale != self._sm_scale
            if _per_tensor(self._kv_fmt)
            else c != self._scale_log2
        ):
            raise unsupported(
                CLASS,
                f"sm_scale {effective_scale} at forward() after planning {self._sm_scale}",
                "the planned binary32 log2 scale",
            )
        if logits_soft_cap is not None and logits_soft_cap > 0:
            raise unsupported(
                CLASS, f"logits_soft_cap {logits_soft_cap}", "no logits soft cap"
            )
        if pos_encoding_mode not in ("NONE", 0, None):
            raise unsupported(
                CLASS,
                f"pos_encoding_mode {pos_encoding_mode!r}",
                'pos_encoding_mode "NONE" (apply RoPE to q / k beforehand)',
            )
        self.refuse(rope_scale=rope_scale, rope_theta=rope_theta)
        # a custom mask replaces the position-derived keys: ``causal`` is not read with one, at plan() or here
        if causal is not None and not self._masked and bool(causal) != self._causal:
            raise unsupported(
                CLASS,
                f"causal={bool(causal)} at forward() after planning causal={self._causal}",
                "the planned mask mode (the causal and the non-causal class are two classes)",
            )
        if use_fp16_qk_reduction:
            raise unsupported(
                CLASS,
                "use_fp16_qk_reduction",
                "the fp32 score accumulation of the class",
            )
        if window_left is not None and int(window_left) != self._window_left:
            raise unsupported(
                CLASS,
                f"window_left {window_left} at forward() after planning {self._window_left}",
                "the planned window",
            )

    # ------------------------------------------------------------------ run
    def run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        out: Optional[torch.Tensor],
        return_lse: bool,
        lse: Optional[torch.Tensor],
        window_left: Optional[int],
        scales: Tuple = (),
        sinks=None,
        kv_cache_sf=None,
        skip_softmax_threshold_scale_factor=None,
        enable_pdl: Optional[bool] = None,
        use_fp16_softmax: Optional[bool] = None,
        uses_spcompress: Optional[bool] = None,
        lse_base: str = "log2",
        lse_layout: str = "NH",
    ):
        """Validate changing run-time inputs once, then launch with the fixed plan. ``return_lse``: ``(out, lse)`` with the LSE
        member in ``lse_base`` (``"log2"`` | ``"ln"``) and ``lse_layout`` (``"NH"`` | ``"HN"``), written to ``lse`` when given (as
        on the other backends, an ``lse`` buffer without ``return_lse`` is not used). ``sinks``: the fp32 ``(num_qo_heads,)``
        per-head sink logits of the sink member. ``scales`` are the wrappers' ``q_scale`` / ``k_scale`` / ``v_scale``
        (/ ``o_scale``), in that order: ``None`` or exactly ``1.0`` (the unscaled class); ``kv_cache_sf`` of ``None``
        likewise asks for nothing."""
        if self._planned is None:
            raise RuntimeError("plan() must be called before run()")
        k_scale, v_scale = self._refuse_run_options(
            has_sinks=self._planned.has_sinks,
            return_lse=return_lse,
            lse_base=lse_base,
            lse_layout=lse_layout,
            scales=scales,
            sinks=sinks,
            kv_cache_sf=kv_cache_sf,
            skip_softmax_threshold_scale_factor=skip_softmax_threshold_scale_factor,
            use_fp16_softmax=use_fp16_softmax,
            uses_spcompress=uses_spcompress,
        )
        if window_left is not None and int(window_left) != self._window_left:
            raise unsupported(
                CLASS,
                f"window_left {window_left} at run() after planning {self._window_left}",
                "the planned window",
            )
        return self._launch(
            self._planned,
            q,
            k,
            v,
            out=out,
            return_lse=return_lse,
            lse=lse,
            lse_base=lse_base,
            lse_layout=lse_layout,
            sinks=sinks,
            window_left=self._window_left,
            kv_indptr=self._kv_indptr,
            config=self._config,
            enable_pdl=enable_pdl,
            kv_cache_sf=kv_cache_sf,
            k_scale=k_scale,
            v_scale=v_scale,
        )

    def _refuse_run_options(
        self,
        *,
        has_sinks: Optional[bool],
        return_lse: bool,
        lse_base: str = "log2",
        lse_layout: str = "NH",
        scales: Tuple = (),
        sinks=None,
        kv_cache_sf=None,
        skip_softmax_threshold_scale_factor=None,
        use_fp16_softmax: Optional[bool] = None,
        uses_spcompress: Optional[bool] = None,
    ) -> Tuple[float, float]:
        """The ``run()`` options outside the class: any of them set raises the typed error. ``has_sinks``: the plan's sinks
        declaration. Returns the per-tensor ``(k_scale, v_scale)`` of ``scales`` as numbers (1.0 for a class without them)."""
        cls = self.CLASS
        if sinks is not None and (self.kind == "ranges" or self._masked):
            raise unsupported(
                CLASS,
                "sinks with "
                + (
                    "bidirectional ranges" if self.kind == "ranges" else "a custom mask"
                ),
                "no sinks (the classes whose rows' keys are data have no sink member)",
            )
        mismatch = engine.sinks_declaration_mismatch(has_sinks, sinks)
        if mismatch is not None:
            raise unsupported(
                cls,
                mismatch,
                "the same sinks choice at every run() of the plan (a new plan() changes the declaration)",
            )
        if use_fp16_softmax or uses_spcompress:
            raise unsupported(
                CLASS,
                "use_fp16_softmax / uses_spcompress",
                "the fp32 softmax of the class",
            )
        if return_lse:
            if lse_base not in LSE_BASES:
                raise unsupported(
                    cls, f"lse_base {lse_base!r}", 'lse_base "log2" or "ln"'
                )
            if lse_layout not in ("NH", "HN"):
                raise unsupported(
                    cls, f"lse_layout {lse_layout!r}", 'lse_layout "NH" or "HN"'
                )
        lowbit = self._kv_fmt != "bf16"
        th = self._kv_fmt in TH_KV_FMTS
        # the query and the output are unscaled bf16 for every class, K / V for a bf16 cache: a scale of None or exactly 1.0 is
        # that operand (serving engines pass 1.0 on every call), any other value is refused; the per-tensor low-bit KV classes
        # take the K / V scales as operands; the token-head-scale classes have their scales per key, so a per-tensor K / V
        # scale is unit-only there too
        neutral.check_unit_scales(
            cls, scales, free=("k_scale", "v_scale") if lowbit and not th else ()
        )
        k_scale = self._scalar(scales[1] if len(scales) > 1 else None, "k_scale", cls)
        v_scale = self._scalar(scales[2] if len(scales) > 2 else None, "v_scale", cls)
        fp4 = self._kv_fmt == "nvfp4"
        if kv_cache_sf is not None and not (fp4 or th):
            raise unsupported(
                cls,
                "kv_cache_sf on a plan without scale tensors",
                "a bf16 KV cache, an fp8 KV cache with the per-tensor k_scale / v_scale, an fp8 KV cache planned with "
                "use_token_head_sf=True, or an NVFP4 cache (kv_data_type uint8)",
            )
        if th and (not isinstance(kv_cache_sf, (tuple, list)) or len(kv_cache_sf) != 2):
            raise unsupported(
                cls,
                "a use_token_head_sf plan without kv_cache_sf=(k_sf, v_sf)",
                "the (k_sf, v_sf) tuple of float32 per-(token, head) scales with the cache",
            )
        if fp4 and kv_cache_sf is None:
            raise unsupported(
                cls,
                "an NVFP4 KV cache without kv_cache_sf",
                "the (k_sf, v_sf) e4m3 block scales (one per 16 elements of the head dim) with the cache",
            )
        if skip_softmax_threshold_scale_factor is not None:
            raise unsupported(
                CLASS, "skip_softmax_threshold_scale_factor", "the full softmax"
            )
        return k_scale, v_scale

    def _launch(
        self,
        planned: engine._Planned,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        out: Optional[torch.Tensor],
        return_lse: bool,
        lse: Optional[torch.Tensor],
        lse_base: str,
        lse_layout: str,
        sinks,
        window_left: int,
        kv_indptr: torch.Tensor,
        config: engine.AttnConfig,
        enable_pdl: Optional[bool],
        kv_cache_sf=None,
        k_scale: float = 1.0,
        v_scale: float = 1.0,
    ):
        """Check ``run()``'s tensors against ``planned`` and launch it: ``out``, or ``(out, lse)`` with ``return_lse``.
        ``kv_cache_sf`` and the per-tensor ``k_scale`` / ``v_scale`` are the planned low-bit class's (``_refuse_run_options``
        has checked which of them the class takes)."""
        cls = self.CLASS
        lowbit = self._kv_fmt != "bf16"
        th = self._kv_fmt in TH_KV_FMTS
        fp4 = self._kv_fmt == "nvfp4"
        Hq, Hkv, D = self._heads
        # the caller's tensor: the kernels may run on a reshaped or packed copy of it
        q_source = q
        if q.dim() == 4:
            q = q.reshape(-1, q.shape[-2], q.shape[-1])
        if q.dim() != 3 or q.shape[1] != Hq or q.shape[2] != D:
            raise unsupported(
                CLASS, f"q of shape {tuple(q.shape)}", f"(total_q, {Hq}, {D})"
            )
        if self.graph and self.kind == "prefill":
            # the captured launch is built over the caller's q / out of the capture: the plan's rows are its first rows
            if q.shape[0] < self._total_q:
                raise unsupported(
                    CLASS,
                    f"{q.shape[0]} query rows",
                    f"at least the planned {self._total_q}",
                )
        elif q.shape[0] != self._total_q:
            raise unsupported(
                CLASS, f"{q.shape[0]} query rows", f"the planned {self._total_q}"
            )
        if fp4:  # a float4_e2m1fn_x2 cache is the same bytes
            k, v = (
                t.view(torch.uint8) if KV_DTYPES.get(t.dtype) == "nvfp4" else t
                for t in (k, v)
            )
        if (
            q.dtype != torch.bfloat16
            or k.dtype != self._kv_dtype
            or v.dtype != self._kv_dtype
        ):
            raise unsupported(
                cls,
                f"dtypes ({q.dtype}, {k.dtype}, {v.dtype})",
                f"bf16 q and the planned {self._kv_dtype} k and v",
            )
        W = D // 2 if fp4 else D  # the cache row: D elements, or D / 2 packed bytes
        if (
            q.device != self.device
            or k.device != self.device
            or v.device != self.device
        ):
            raise unsupported(
                CLASS,
                f"q / k / v on ({q.device}, {k.device}, {v.device})",
                f"tensors on the wrapper's device {self.device}",
            )
        # the planned page size and head count are what the descriptor table and the KV lengths were built for: a cache of
        # another geometry would be read as live keys with no error from the kernel
        nhd = self.kv_layout == "NHD"
        for name, t in (("k", k), ("v", v)):
            if self.kind == "ragged":
                ok = t.dim() == 3 and (
                    tuple(t.shape[1:]) == (Hkv, W)
                    if nhd
                    else (t.shape[0] == Hkv and t.shape[2] == W)
                )
                want = f"(total_kv, {Hkv}, {W})" if nhd else f"({Hkv}, total_kv, {W})"
                if ok and (t.shape[0] if nhd else t.shape[1]) < self._total_kv:
                    ok = False
                    want += f" with at least the planned {self._total_kv} tokens"
            else:
                inner = (self._page, Hkv, W) if nhd else (Hkv, self._page, W)
                ok = t.dim() == 4 and tuple(t.shape[1:]) == inner
                want = f"(num_pages, {', '.join(map(str, inner))})"
                if ok and t.shape[0] <= self._max_page:
                    ok = False
                    want += f" with more than {self._max_page} pages (the largest planned page index)"
            if ok and t.stride(-1) != 1:
                ok = False
                want += " with a unit stride along the head dim (the kernels are compiled for it)"
            if ok and (
                t.data_ptr() % 16
                or any(s % (16 // t.element_size()) for s in t.stride()[:-1])
            ):
                ok = False
                want += " 16-byte aligned (base address and outer strides: the TMA descriptors and the 16-byte loads)"
            if not ok:
                raise unsupported(
                    CLASS,
                    f"{name} of shape {tuple(t.shape)} (strides {tuple(t.stride())}) at run()",
                    f"the planned {self.kv_layout} geometry {want}",
                )
        if not q.is_contiguous():
            q = q.contiguous()
        if q.data_ptr() % 16:
            raise unsupported(
                CLASS,
                "a q whose base address is not 16-byte aligned",
                "a 16-byte-aligned q (the TMA descriptor's requirement)",
            )
        storage = engine.plan_storage(planned)
        if out is None:
            out = torch.empty_like(q)
        elif (
            out.shape != q.shape
            or out.dtype != torch.bfloat16
            or out.device != self.device
            or not out.is_contiguous()
            or out.data_ptr() % 16
        ):
            raise unsupported(
                CLASS,
                f"out {tuple(out.shape)} {out.dtype} on {out.device}",
                f"a contiguous bf16 ({q.shape[0]}, {Hq}, {D}) output on {self.device}",
            )
        elif engine._output_overlaps_kv(out, k, v):
            raise unsupported(
                cls,
                "an output that aliases the KV cache",
                "an output byte span disjoint from the KV caches (CTAs store rows while others still read pages)",
            )
        elif engine._overlaps_any(out, storage):
            raise unsupported(
                cls,
                "an output that aliases the float workspace buffer",
                "an output byte span disjoint from the workspace (the launch stores its split-KV partials there)",
            )
        elif engine._overlaps_any(
            out, (self._kv_indices, *engine.plan_tables(planned))
        ):
            raise unsupported(
                CLASS,
                "an output that aliases the plan's tables, the page-index table or the custom mask buffer",
                "an output byte span disjoint from them (CTAs store rows while others still read the tables and the key bits)",
            )
        k_sf = v_sf = None
        if fp4:
            k_sf, v_sf = self._block_scales(kv_cache_sf, k, v, D, cls)
            if engine._output_overlaps_kv(out, k_sf, v_sf):
                raise unsupported(
                    cls,
                    "an output that aliases the NVFP4 block scales",
                    "an output byte span disjoint from kv_cache_sf (CTAs store rows while others still read scales)",
                )
        if th:
            k_sf, v_sf = kv_cache_sf
            try:
                engine.check_token_head_scales(k_sf, v_sf, k, v, out)
            except ValueError as e:
                raise unsupported(
                    cls,
                    f"kv_cache_sf of this form ({e})",
                    "float32 (k_sf, v_sf) on the wrapper's device, each of its cache's shape minus the head dim, disjoint "
                    "from out",
                ) from None
        if engine.scales_overlap_storage(storage, k_sf, v_sf):
            raise unsupported(
                cls,
                "kv_cache_sf that aliases the float workspace buffer",
                "scale tensors disjoint from the workspace (the launch stores its split-KV partials there while CTAs read "
                "the scales)",
            )
        c, vs = self._scale_log2, 1.0
        if lowbit and not th:
            # the fp8-KV chain: the key scale inside the one log2 constant (formed in double, rounded once), the value scale as the
            # epilogue's binary32 multiplier
            try:
                c = engine.check_sm_scale(self._sm_scale, k_scale)
                vs = engine.check_v_scale(v_scale)
            except ValueError as e:
                raise unsupported(
                    cls,
                    f"k_scale {k_scale} / v_scale {v_scale}",
                    "a positive k_scale within the binary32 range whose log2 scale with sm_scale is a normal binary32 number, "
                    f"and a finite v_scale that is nonzero in binary32 ({e})",
                ) from None
        lse_nh = None
        if return_lse:
            nh_shape = (q.shape[0], Hq)
            if lse is not None:
                shape = nh_shape if lse_layout == "NH" else nh_shape[::-1]
                # the page table a run reads is the plan's own copy (plan() snapshots kv_indptr and kv_indices)
                # and the scale tensors of a low-bit cache are operands the kernels read
                tables = (
                    self._kv_indices,
                    *engine.plan_tables(planned),
                    *(s for s in (k_sf, v_sf) if s is not None),
                )
                bad = engine.check_lse_buffer(
                    lse,
                    q,
                    out,
                    k,
                    v,
                    shape,
                    q_source=q_source,
                    storage=storage,
                    tables=tables,
                )
                if bad is not None:
                    raise unsupported(
                        cls,
                        f"an lse buffer {bad}",
                        f"a contiguous fp32 {shape} buffer on {self.device} that aliases neither q, out, the KV cache nor the float workspace buffer",
                    )
            # the kernels write the (total_q, Hq) rows; the HN layout is a copy of them
            lse_nh = (
                lse
                if lse is not None and lse_layout == "NH"
                else torch.empty(nh_shape, dtype=torch.float32, device=self.device)
            )
        if self.graph:
            asked = (
                bool(return_lse),
                (lse_base, lse_layout) if return_lse else None,
                sinks is not None,
            )
            if self._frozen_run is not None and asked != self._frozen_run:
                raise unsupported(
                    CLASS,
                    f"run() of a use_cuda_graph=True wrapper with (return_lse, LSE base and layout, sinks given) = {asked} after "
                    f"{self._frozen_run}",
                    "the LSE mode and the presence of sinks of the wrapper's first run() (they select the captured kernels)",
                )
            if (
                lowbit
                and not th
                and self._frozen_scales is not None
                and (c, vs) != self._frozen_scales
            ):
                # the kernels take the softmax constant (the key scale inside it) and the value scale as launch arguments: a
                # captured graph holds the values of its capture, and a replay cannot follow another scale
                raise unsupported(
                    cls,
                    f"run() of a use_cuda_graph=True wrapper with k_scale {k_scale} / v_scale {v_scale} (the softmax "
                    f"constant and the value scale {(c, vs)}) after a first run() with {self._frozen_scales}",
                    "the k_scale / v_scale of the wrapper's first run(): they are launch constants of the captured kernels, "
                    "which a replay cannot change (build another wrapper for a cache with other per-tensor scales)",
                )
        if sinks is not None:
            # the HN layout's copy writes the caller's buffer after the launch
            written = (out, lse_nh, lse if return_lse else None, *storage)
            bad = engine.check_sinks(sinks, Hq, self.device, written)
            if bad is not None:
                raise unsupported(
                    cls,
                    f"sinks {bad}",
                    f"a contiguous fp32 ({Hq},) tensor of per-head sink logits on {self.device} that aliases neither out, lse nor the float workspace buffer",
                )
        # the bf16 class's launch reaches the engine with the bf16 class's arguments; a low-bit class adds its cache format,
        # its value scale and its scale tensors
        lowbit_kw = (
            dict(
                kv_fmt=self._kv_fmt,
                vs=vs,
                k_sf=k_sf,
                v_sf=v_sf,
                v_sf_swizzled=self._v_sf_swizzled,
            )
            if lowbit
            else {}
        )
        if self.graph and self._frozen_run is None:
            # frozen once every check has passed: a refused first run() leaves the wrapper as it was
            self._frozen_run = asked
        if self.graph and return_lse and lse_layout == "HN":
            # the captured copy below covers the caller's whole buffer, whatever the plan: the rows no kernel writes are
            # zeroed here at every replay, so the columns beyond the plan are zeros instead of an earlier plan's rows
            with torch.inference_mode():
                lse_nh.zero_()
        engine._run_attention_validated(
            planned,
            q,
            k,
            v,
            kv_indptr,
            self._kv_indices,
            c,
            window_left,
            self.kv_layout,
            out,
            config,
            ragged=self.kind == "ragged",
            enable_pdl=enable_pdl,
            lse=lse_nh,
            lse_mode=engine.LSE_MODES[lse_base] if return_lse else 0,
            sinks=sinks,
            **lowbit_kw,
        )
        if (
            self.graph
            and lowbit
            and not th
            and self._frozen_scales is None
            and q.shape[0]
        ):
            # the launch constants of the kernels a capture holds: frozen by the first launch that was issued (an empty
            # query issues none)
            self._frozen_scales = (c, vs)
        if not return_lse:
            return out
        if lse_layout == "NH":
            return out, lse_nh
        if lse is None:
            lse = torch.empty(nh_shape[::-1], dtype=torch.float32, device=self.device)
        with torch.inference_mode():  # the caller's buffer may be an inference tensor
            lse.copy_(lse_nh.t())
        return out, lse

    # ------------------------------------------------------------------ run (the ranged class)
    def _class_ranges(self, host: torch.Tensor, range_window: int) -> torch.Tensor:
        """The wrapper's range rows -- inclusive ``[start, end]`` per query token, ``(-1, -1)`` for none, the range part kept
        while ``pos - key < range_window`` when ``range_window > 0`` -- as the class's ranges: the keys ``[a, b)`` of the request
        (``0 <= a <= b <= kv_len``), ``(0, 0)`` for a token without one."""
        assert self._range_meta is not None
        pos, kv_len = self._range_meta["pos"], self._range_meta["kv_len"]
        host = host.to(torch.int64)
        a = host[:, 0].clamp(min=0)
        b = torch.minimum(host[:, 1] + 1, kv_len)
        if range_window > 0:
            a = torch.maximum(a, pos - range_window + 1)
        none = a >= b
        return torch.stack((a.masked_fill(none, 0), b.masked_fill(none, 0)), dim=1)

    def run_ranges(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        bidirectional_ranges: torch.Tensor,
        *,
        causal_window_left: int,
        range_window_left: int,
        out: Optional[torch.Tensor],
        return_lse: bool,
        lse: Optional[torch.Tensor],
        scales: Tuple = (),
        kv_cache_sf=None,
        enable_pdl: Optional[bool] = None,
        lse_base: str = "log2",
        lse_layout: str = "NH",
    ):
        """``BatchPrefillWithCausalBidirectionalRangesWrapper.run``: token ``i`` sees its causal keys (bounded by
        ``causal_window_left`` as FlashInfer's ``window_left``; negative: unbounded) and the keys of its range row. The unit
        table of a range tensor and window pair is built at its first call and kept for later calls: the ``RANGE_PLANS_KEPT``
        most recent pairs, until the next ``plan()`` or a new workspace buffer.
        ``return_lse``: ``(out, lse)`` with the ranged class's LSE member, as ``run()`` returns it."""
        if self.kind != "ranges" or self._range_meta is None:
            raise RuntimeError("plan() must be called before run()")
        if torch.cuda.is_current_stream_capturing():
            raise unsupported(
                CLASS,
                "capturing run() of the ranges wrapper in a CUDA graph",
                "an eager run() (it reads the range tensor back to the host to build the work units)",
            )
        k_scale, v_scale = self._refuse_run_options(
            has_sinks=None,
            return_lse=return_lse,
            lse_base=lse_base,
            lse_layout=lse_layout,
            scales=scales,
            kv_cache_sf=kv_cache_sf,
        )
        causal_window = -1 if int(causal_window_left) < 0 else int(causal_window_left)
        range_window = max(int(range_window_left), 0)
        if (
            bidirectional_ranges.dim() != 2
            or tuple(bidirectional_ranges.shape) != (self._total_q, 2)
            or bidirectional_ranges.dtype != torch.int32
        ):
            raise unsupported(
                CLASS,
                f"bidirectional_ranges {tuple(bidirectional_ranges.shape)} {bidirectional_ranges.dtype}",
                f"an int32 ({self._total_q}, 2) tensor: one [start, end] row per planned query token",
            )
        host = bidirectional_ranges.to("cpu", non_blocking=False)
        key = (causal_window, range_window, host.numpy().tobytes())
        planned = self._range_plans.get(key)
        if planned is None:
            Hq, Hkv, D = self._heads
            meta = self._range_meta
            assert self._config is not None
            planned, _ = self._plan_units(
                meta["qo"],
                meta["kv"],
                meta["last"],
                Hq,
                Hkv,
                D,
                self._page,
                causal_window,
                self._config,
                ranges=self._class_ranges(host, range_window),
            )
            while len(self._range_plans) >= RANGE_PLANS_KEPT:
                self._range_plans.pop(next(iter(self._range_plans)))
            self._range_plans[key] = planned
        return self._launch(
            planned,
            q,
            k,
            v,
            out=out,
            return_lse=return_lse,
            lse=lse,
            lse_base=lse_base,
            lse_layout=lse_layout,
            sinks=None,
            window_left=causal_window,
            kv_indptr=planned.kv_indptr,
            config=planned.config,
            enable_pdl=enable_pdl,
            kv_cache_sf=kv_cache_sf,
            k_scale=k_scale,
            v_scale=v_scale,
        )

    def _block_scales(self, kv_cache_sf, k, v, D: int, cls: str):
        """The NVFP4-KV class's ``kv_cache_sf`` in the wrappers' forms -- a ``(k_sf, v_sf)`` tuple of tensors of the cache's
        leading dimensions with ``D / 16`` scales per row, or one packed tensor with K and V scales on dim 1 (4-D for ragged,
        5-D for paged) -- as two byte tensors (e4m3 or uint8 storage)."""
        from ...utils import _unpack_paged_kv_cache

        try:
            if self.kind == "ragged" and isinstance(kv_cache_sf, torch.Tensor):
                if kv_cache_sf.ndim != 4 or kv_cache_sf.size(1) != 2:
                    raise ValueError(
                        "expected a 4-D ragged scale tensor with K and V on dim 1"
                    )
                kv_cache_sf = kv_cache_sf.unbind(dim=1)
            if isinstance(kv_cache_sf, (tuple, list)) and len(kv_cache_sf) != 2:
                raise ValueError("two scale tensors")
            if self.kind == "ragged":
                k_sf, v_sf = kv_cache_sf
            else:
                k_sf, v_sf = _unpack_paged_kv_cache(
                    tuple(kv_cache_sf)
                    if isinstance(kv_cache_sf, list)
                    else kv_cache_sf,
                    self.kv_layout,
                )
        except (ValueError, KeyError, TypeError) as e:
            raise unsupported(
                cls,
                f"kv_cache_sf of this form ({e})",
                "a (k_sf, v_sf) tuple of block-scale tensors or a packed scale tensor with K and V on dim 1",
            ) from None
        out = []
        for name, sf, cache in (("k_sf", k_sf, k), ("v_sf", v_sf, v)):
            if not isinstance(sf, torch.Tensor) or sf.dtype not in (
                torch.float8_e4m3fn,
                torch.uint8,
            ):
                raise unsupported(
                    cls,
                    f"{name} of dtype {getattr(sf, 'dtype', type(sf).__name__)}",
                    "e4m3 (float8_e4m3fn or uint8 bytes) block scales",
                )
            if (
                sf.device != self.device
                or sf.dim() != cache.dim()
                or tuple(sf.shape[:-1]) != tuple(cache.shape[:-1])
                or sf.shape[-1] != D // _SF_BLOCK
                or sf.stride(-1) != 1
            ):
                raise unsupported(
                    cls,
                    f"{name} of shape {tuple(sf.shape)} (strides {tuple(sf.stride())}) on {sf.device} for a cache of shape "
                    f"{tuple(cache.shape)}",
                    f"the cache's leading dimensions with {D // _SF_BLOCK} unit-stride block scales per row, on the wrapper's device",
                )
            out.append(sf.view(torch.uint8))
        return out[0], out[1]

    @staticmethod
    def _scalar(x, name: str, cls: str) -> float:
        """A per-tensor scale as FlashInfer's wrappers take it: None (1.0), a Python number, or a 1-element floating-point tensor
        (a device tensor is read back once per tensor version and must be known before a CUDA-graph capture:
        ``neutral.resolve_scale``)."""
        return neutral.scale_value(x, name, cls)


ATTENTION_CLASS_ENV = "FLASHINFER_BI_ATTENTION_CLASS"
ATTENTION_CLASSES = ("auto", "flashinfer")
_attention_class: Optional[str] = None


def set_attention_class(mode: Optional[str]) -> Optional[str]:
    """Select the attention class of ``backend="auto", batch_invariant=True`` for the wrappers built and the receipts named
    from here on: ``"flashinfer"`` (FlashInfer's own class on every architecture; it refuses the ones it has no kernel for)
    or ``"auto"`` (the routing rule, ``routes_to_cudnn``). Precedence: a value set here overrides the
    ``FLASHINFER_BI_ATTENTION_CLASS`` environment variable; ``None`` clears it, so the variable applies again (``"auto"``
    when unset). One process-wide policy, read when a wrapper is built (a wrapper keeps that class; there is no per-plan
    choice): set it before building a layer's prefill, verify and decode wrappers so they and ``fingerprint()`` name one
    class. Returns the previous value set here."""
    global _attention_class
    if mode is not None and mode not in ATTENTION_CLASSES:
        raise ValueError(
            f"attention class {mode!r}: one of {ATTENTION_CLASSES} or None"
        )
    previous, _attention_class = _attention_class, mode
    return previous


def attention_class_mode() -> str:
    """The policy in force: ``set_attention_class``'s value, else ``FLASHINFER_BI_ATTENTION_CLASS``, else ``"auto"``."""
    mode = _attention_class or os.environ.get(ATTENTION_CLASS_ENV, "") or "auto"
    if mode not in ATTENTION_CLASSES:
        raise ValueError(f"{ATTENTION_CLASS_ENV}={mode!r}: one of {ATTENTION_CLASSES}")
    return mode


def routes_to_cudnn(backend: Optional[str], device) -> bool:
    """Whether the decode / paged prefill / ragged prefill wrappers' ``batch_invariant=True`` delegate on ``device`` is
    cuDNN's class: ``backend="auto"`` (also ``None``) on an architecture FlashInfer's class does not serve
    (``ATTENTION_ARCHS``) or one in ``AUTO_CUDNN_ARCHS``, where cuDNN-FE provides one. FlashInfer's class stays the
    delegate there when the installed cuDNN-FE has no class for the architecture, and everywhere under
    ``set_attention_class("flashinfer")``. The mode takes no other backend.
    ``fingerprint()`` names the class by the same rule; moving an architecture between the classes changes its receipt
    (a release-note item)."""
    from . import cudnn as cudnn_class

    device = torch.device(device)
    if backend not in ("auto", None) or device.type != "cuda":
        return False
    if attention_class_mode() == "flashinfer":
        return False
    cc = compute_capability(device)
    return (
        cc not in ATTENTION_ARCHS or cc in AUTO_CUDNN_ARCHS
    ) and cudnn_class.available(device)


def _low_bit_kv_fmt(kv_dtype, use_token_head_sf: bool = False) -> Optional[str]:
    """The low-bit KV format (``spec.KV_FMTS``) of a KV dtype as plan() or fingerprint() takes it, or None for an fp16 /
    bf16 cache or a dtype neither class takes (the delegate raises the typed error for those)."""
    if isinstance(kv_dtype, str) and kv_dtype in TH_KV_FMTS:
        return kv_dtype
    if isinstance(kv_dtype, str) and kv_dtype in ("e4m3", "e5m2", "nvfp4"):
        fmt = kv_dtype
    else:
        try:
            from ...utils import canonicalize_torch_dtype

            fmt = KV_DTYPES.get(canonicalize_torch_dtype(kv_dtype))
        except (AttributeError, TypeError, ValueError):
            return None
    if fmt in (None, "bf16"):
        return None
    if use_token_head_sf and fmt + "th" in TH_KV_FMTS:
        fmt += "th"
    return fmt


def auto_keeps_flashinfer_class(
    cc,
    head_dim,
    kv_fmt: Optional[str],
    masked: bool,
    window_left,
    page_size: Optional[int] = None,
) -> bool:
    """Whether ``backend="auto"`` on an ``AUTO_CUDNN_ARCHS`` architecture plans a layer on FlashInfer's class instead of
    cuDNN's: a windowed layer (``window_left >= 0``) at head_dim 256, where cuDNN's class does not yet serve a window with a
    custom mask, so every plan of the layer, its masked verify plans included, stays on FlashInfer's class; and a low-bit
    KV cache (``kv_fmt``, ``_low_bit_kv_fmt``) at head_dim 256 other than per-tensor fp8 (NVFP4, per-(token, KV head)
    fp8), or per-tensor fp8 on a cuDNN-FE whose D256 row does not take it, or whose layer's paged cache has pages of fewer
    than 8 tokens (``page_size``: the paged wrappers' own, the ragged wrapper's ``kv_page_size``, which
    ``auto_class_needs_page_size`` makes required for such a layer). The rule reads facts fixed per layer (window, KV
    format, head dim, page size), never the batch or the mask, so a layer's prefill, chunked prefill, verify and decode
    plans all run one class."""
    from . import cudnn as cudnn_class

    cc = tuple(cc)
    if cc not in AUTO_CUDNN_ARCHS or cc not in ATTENTION_ARCHS or int(head_dim) != 256:
        return False
    if window_left is not None and int(window_left) >= 0:
        return True
    if kv_fmt is None:
        return False
    return not (
        kv_fmt in ("e4m3", "e5m2")
        and cudnn_class.sm100_fp8_kv_d256(cc)
        and page_size is not None
        and int(page_size) >= 8
    )


def auto_class_needs_page_size(
    cc, head_dim, kv_fmt: Optional[str], masked: bool, window_left
) -> bool:
    """Whether the class ``backend="auto"`` runs for this layer depends on its paged cache's page size, which a ragged plan
    and ``fingerprint()`` must then be given: no default could match the layer's paged plans."""
    return auto_keeps_flashinfer_class(
        cc, head_dim, kv_fmt, masked, window_left, None
    ) != auto_keeps_flashinfer_class(cc, head_dim, kv_fmt, masked, window_left, 8)


class AutoBatchInvariantAttention:
    """The ``backend="auto"`` delegate on an ``AUTO_CUDNN_ARCHS`` architecture: cuDNN's class, and FlashInfer's class for the
    layer configurations ``auto_keeps_flashinfer_class`` names. Each ``plan()`` selects the class; ``delegate`` is the one the
    last plan selected. A ``use_cuda_graph=True`` wrapper keeps the class of its first plan (a captured launch belongs to
    one delegate)."""

    def __init__(
        self,
        float_workspace_buffer: torch.Tensor,
        kv_layout: str,
        kind: str,
        backend: str,
        jit_args,
        use_cuda_graph: bool = False,
    ) -> None:
        from . import cudnn as cudnn_class

        self._args = (float_workspace_buffer, kv_layout, kind, backend, jit_args)
        self._graph = bool(use_cuda_graph)
        self._cc = compute_capability(float_workspace_buffer.device)
        self._workspace = float_workspace_buffer
        self._bound: Optional[tuple] = None
        self._cudnn = cudnn_class.CudnnBatchInvariantAttention(
            *self._args, use_cuda_graph
        )
        self._flashinfer: Optional[BatchInvariantAttention] = None
        self._planned = False
        self._last_th = False
        self.delegate: Any = self._cudnn

    def _flashinfer_class(self) -> "BatchInvariantAttention":
        if self._flashinfer is None:
            d = BatchInvariantAttention(*self._args, use_cuda_graph=self._graph)
            if d.workspace is not self._workspace:
                d.reset_workspace(self._workspace)
            if self._bound is not None:
                d.bind_graph_buffers(*self._bound[0], **self._bound[1])
            self._flashinfer = d
        return self._flashinfer

    def _keeps_flashinfer(
        self, head_dim, kv_data_type, use_token_head_sf, masked, window_left, page_size
    ) -> bool:
        return auto_keeps_flashinfer_class(
            self._cc,
            head_dim,
            _low_bit_kv_fmt(kv_data_type, use_token_head_sf),
            masked,
            window_left,
            page_size,
        )

    def plan(self, **kw) -> None:
        masked = (
            kw.get("custom_mask") is not None
            or kw.get("packed_custom_mask") is not None
        )
        fast = bool(kw.get("keep_format")) and self._planned
        # fast_decode_plan keeps the last plan's KV format but names no scale mode: the rule reads the last plan's
        th = self._last_th if fast else kw.get("use_token_head_sf", False)
        if (
            self._args[2] == "ragged"
            and kw.get("layer_page_size") is None
            and auto_class_needs_page_size(
                self._cc,
                kw["head_dim_qk"],
                _low_bit_kv_fmt(kw.get("kv_data_type"), th),
                masked,
                kw.get("window_left", -1),
            )
        ):
            raise ValueError(
                "kv_page_size is required by batch_invariant=True for this layer (head_dim 256, per-tensor fp8 KV on "
                "SM100 / SM103): the class it runs follows the page size of the layer's paged cache"
            )
        keep = self._keeps_flashinfer(
            kw["head_dim_qk"],
            kw.get("kv_data_type"),
            th,
            masked,
            kw.get("window_left", -1),
            kw.get("layer_page_size")
            if self._args[2] == "ragged"
            else kw.get("page_size"),
        )
        if fast and keep != isinstance(self.delegate, BatchInvariantAttention):
            raise unsupported(
                FAMILY,
                "a fast replan (fast_decode_plan) whose window, head dim, KV format or page size moves the layer to "
                + ("FlashInfer's" if keep else "cuDNN's")
                + " batch-invariant class",
                "plan() for a layer configuration of another class",
            )
        delegate: Any = self._flashinfer_class() if keep else self._cudnn
        if self._graph and self._planned and delegate is not self.delegate:
            raise unsupported(
                FAMILY,
                "a plan() of a use_cuda_graph=True wrapper on another batch-invariant class than its first plan() "
                f"({'FlashInfer' if keep else 'cuDNN'}'s, for this window, KV format, head dim and page size)",
                "one window declaration, KV format and head dim per use_cuda_graph=True wrapper",
            )
        # the active delegate changes only once its plan succeeds: a refused plan leaves the last good plan in force
        delegate.plan(**kw)
        self.delegate = delegate
        self._planned = True
        if not fast:
            self._last_th = bool(kw.get("use_token_head_sf", False))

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
        # the workspace query names no use_token_head_sf, and on the ragged wrapper no layer page size: size for every class
        # a plan of these arguments may select
        pages = (None, 8) if self._args[2] == "ragged" else (page_size,)
        keeps = {
            self._keeps_flashinfer(head_dim, kv_data_type, th, masked, window_left, p)
            for th in (False, True)
            for p in pages
        }
        # a page size FlashInfer's class cannot plan leaves cuDNN's the only class a plan may select
        if len(keeps) > 1 and self._args[2] != "ragged":
            p = int(page_size)
            if p > _MAX_PAGE or (p & (p - 1)):
                keeps.discard(True)
        return max(
            (self._flashinfer_class() if keep else self._cudnn).workspace_bytes(
                qo_indptr,
                kv_indptr,
                kv_last_page_len,
                num_qo_heads,
                num_kv_heads,
                head_dim,
                page_size,
                window_left,
                q_len_per_req,
                causal=causal,
                masked=masked,
                packed=packed,
                kv_data_type=kv_data_type,
            )
            for keep in keeps
        )

    def reset_workspace(self, float_workspace_buffer: torch.Tensor) -> None:
        self.delegate.reset_workspace(float_workspace_buffer)
        for d in (self._cudnn, self._flashinfer):
            if d is not None and d is not self.delegate:
                d.reset_workspace(float_workspace_buffer)
        self._workspace = float_workspace_buffer

    def bind_graph_buffers(self, *args, **kwargs) -> None:
        self._bound = (args, kwargs)
        for d in (self._cudnn, self._flashinfer):
            if d is not None:
                d.bind_graph_buffers(*args, **kwargs)

    def refuse(self, **args) -> None:
        self.delegate.refuse(**args)

    def check_dtype_args(self, **dtypes) -> None:
        self.delegate.check_dtype_args(**dtypes)

    def validate_forward_options(self, *args, **kwargs):
        return self.delegate.validate_forward_options(*args, **kwargs)

    def run(self, *args, **kwargs):
        return self.delegate.run(*args, **kwargs)

    @property
    def _total_q(self) -> int:
        return self.delegate._total_q


def make_batch_invariant_attention(
    float_workspace_buffer: torch.Tensor,
    kv_layout: str,
    kind: str,
    backend: str,
    jit_args,
    use_cuda_graph: bool = False,
):
    """The wrappers' ``batch_invariant=True`` delegate: ``backend="auto"`` selects cuDNN's class (``cudnn.py``) where
    ``routes_to_cudnn`` says so and FlashInfer's class otherwise (and for the ranges wrapper); any other backend reaches
    FlashInfer's class, which refuses it. On ``AUTO_CUDNN_ARCHS`` the delegate is ``AutoBatchInvariantAttention``, which
    plans the layer configurations cuDNN's class does not serve on FlashInfer's class (``auto_keeps_flashinfer_class``). The
    choice depends on the backend argument, the device and facts fixed per layer, never on the batch or the mask."""
    from . import cudnn as cudnn_class

    if kind != "ranges" and routes_to_cudnn(backend, float_workspace_buffer.device):
        cc = compute_capability(float_workspace_buffer.device)
        if cc in AUTO_CUDNN_ARCHS and cc in ATTENTION_ARCHS:
            return AutoBatchInvariantAttention(
                float_workspace_buffer,
                kv_layout,
                kind,
                backend,
                jit_args,
                use_cuda_graph,
            )
        return cudnn_class.CudnnBatchInvariantAttention(
            float_workspace_buffer, kv_layout, kind, backend, jit_args, use_cuda_graph
        )
    return BatchInvariantAttention(
        float_workspace_buffer,
        kv_layout,
        kind,
        backend,
        jit_args,
        use_cuda_graph=use_cuda_graph,
    )
