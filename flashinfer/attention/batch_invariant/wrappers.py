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

The LSE member and the sink member exist for every low-bit-KV class as well, in both mask modes and on the three wrappers,
with the same arguments and checks. Both read a row's final ``(m, l)``: the per-tensor key scale is inside ``c`` (and the
token-head key scales inside the scores), so the LSE is that of the scaled scores and the sink logit is compared with the
scaled row maximum; no value scale enters ``(m, l)``, so the LSE does not depend on ``v_scale`` or on the per-key value scales,
and a sink (a key of zero value) adds to the denominator alone -- the per-tensor value scale multiplies the output once after
the sink's normaliser. The receipts take the cache format
(``fingerprint(<wrapper>, head_dim=..., causal=..., kv_dtype=..., lse_base=... | sinks=True)``:
``attn-<kv>-d<D>-[nc-][sink-]lse-<base>-...``, ``attn-<kv>-d<D>-[nc-]sink-...``). An ``lse`` buffer must also be disjoint from
the scale tensors (``kv_cache_sf``).

CUDA graphs: capture ``run()`` after ``plan()``; a replay reproduces the planned batch (the descriptor table and the launch grid are
the plan's), and a new ``plan()`` needs a new capture. The wrappers' ``use_cuda_graph=True`` contract (``plan()`` refreshes the
metadata a captured graph reads) is not offered: there is no device-side planner, so it raises.

A plan's execution state (the split-KV partials in the workspace, the arrival counters) is single-use per launch: two ``run()``
calls of one plan must be stream-ordered, as with every FlashInfer wrapper's workspace; the counters reset themselves at every
launch, so sequential reuse on one stream needs nothing more.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

from ...batch_invariant.support import check_device, unsupported
from . import engine, neutral
from .spec import HEAD_DIMS, LSE_BASES, TH_KV_FMTS, scale_log2
from .spec import class_name as _class_name

CLASS = "attention.bf16"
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
_MAX_PAGE = 128


#: The name of the family in a typed error raised before the KV cache format (hence the class) of a plan is known.
FAMILY = "attention"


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
    KV) or ``"ragged"`` (the K / V of every request packed along the token dimension)."""

    CLASS = CLASS

    def __init__(
        self,
        float_workspace_buffer: torch.Tensor,
        kv_layout: str,
        kind: str,
        backend: str,
        jit_args,
        use_cuda_graph: bool = False,
    ) -> None:
        assert kind in ("decode", "prefill", "ragged"), kind
        if use_cuda_graph:
            raise unsupported(
                CLASS,
                "use_cuda_graph=True with batch_invariant=True",
                "capturing run() after plan(): a replay reproduces the planned batch, a new plan() needs a new capture",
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
        self._causal = True  # the planned class's mask mode
        self._total_q = 0
        self._heads: Tuple[int, int, int] = (0, 0, 0)
        self._page = 1
        self._max_page = -1  # the largest page index the plan references (paged kinds)
        self._total_kv = 0  # the planned packed token count (ragged)
        self._kv_fmt = "bf16"  # the planned KV cache format (spec.KV_FMTS): the class the plan belongs to
        self._kv_dtype = torch.bfloat16
        self._v_sf_swizzled = False  # the planned layout of an NVFP4 cache's V block scales (engine.check_v_sf_layout)

    def reset_workspace(self, float_workspace_buffer: torch.Tensor) -> None:
        """The wrappers' ``reset_workspace_buffer``: the next ``plan()`` sizes its split-KV partials in this buffer (the current plan
        keeps the buffer it was built in)."""
        if float_workspace_buffer.device != self.device:
            raise unsupported(
                CLASS,
                f"a float workspace buffer on {float_workspace_buffer.device}",
                f"a workspace on the wrapper's device {self.device}",
            )
        if float_workspace_buffer.data_ptr() % 16:
            raise unsupported(
                CLASS,
                "a float workspace buffer that is not 16-byte aligned",
                "a 16-byte-aligned workspace",
            )
        self.workspace = float_workspace_buffer

    #: The wrappers' ``plan()`` arguments the class does not take, with what the class takes instead: any of them set is refused.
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
    ) -> int:
        """The wrappers' ``workspace_size``: the float workspace bytes the split-KV plan of this batch needs (0 when every unit is
        fused; a smaller buffer makes ``plan()`` fall back to fused units, which cost parallelism, never bits)."""
        D = self._check_head_dim(head_dim)
        self._check_heads(num_qo_heads, num_kv_heads)
        page_size = self._check_page_size(page_size)
        causal, window_left = self._check_mask_mode(causal, window_left)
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
        self._check_requests(qo_host, kv_host, last_host, page_size, causal)
        return engine.workspace_bytes(
            qo_host,
            kv_host,
            last_host,
            num_qo_heads,
            num_kv_heads,
            D,
            page_size,
            window_left,
            engine.default_config(D=D),
            self.device,
            ragged=self.kind == "ragged",
            causal=causal,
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

    @staticmethod
    def _check_mask_mode(causal: bool, window_left: Optional[int]) -> Tuple[bool, int]:
        """The mask mode and the window as the planner takes them: a window belongs to the causal class alone."""
        causal = bool(causal)
        if window_left is None:
            window_left = -1
        window_left = int(window_left)
        if window_left < -1:
            raise unsupported(
                CLASS,
                f"window_left {window_left}",
                "window_left >= 0, or -1 for no window",
            )
        if not causal and window_left >= 0:
            # a symmetric window over a non-causal row would be a further class; the non-causal class sees every key
            raise unsupported(
                CLASS,
                f"window_left {window_left} with causal=False",
                "the whole key range under the non-causal class (a window belongs to the causal class)",
            )
        return causal, window_left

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
        causal: bool,
    ) -> None:
        """Every request's query and key counts against the planned class (``last_host`` is ``None`` for the ragged layout,
        whose ``kv_host`` holds token offsets): the causal class needs ``kv_len >= q_len``, the non-causal class a key for
        every request with query tokens."""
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
            if causal and ql > kl:
                raise unsupported(
                    CLASS,
                    f"request {i} with {ql} query tokens over {kl} keys",
                    "kv_len >= q_len per request (the causal class)",
                )
            if not causal and ql > 0 and kl == 0:
                raise unsupported(
                    CLASS,
                    f"request {i} with {ql} query tokens over no key",
                    "at least one key per request with query tokens (a non-causal row sees its request's keys)",
                )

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
        v_sf_swizzled: bool = False,
        has_sinks: Optional[bool] = None,
    ) -> None:
        """The wrappers' ``plan`` arguments; every input outside the class raises before any work. ``has_sinks`` declares
        whether every ``run()`` of this plan is given sinks (``True`` / ``False``: a run that departs from it raises);
        ``None`` leaves the choice to each run.

        ``v_sf_swizzled`` (the NVFP4-KV class on the paged wrappers) states the layout of the V block scales ``run()`` will be
        given, which the bytes cannot tell: ``False`` is the linear layout ``nvfp4_quantize_append_paged_kv_cache`` writes,
        ``True`` the 4-token swizzle trtllm-gen reads (``engine.check_v_sf_layout``). The K block scales are linear either way.
        The layout is an address of the same scale bytes: the class, its terms and its fingerprint do not depend on it."""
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
        if custom_mask is not None or packed_custom_mask is not None:
            raise unsupported(
                CLASS,
                "a custom mask",
                "the causal mask with an optional sliding window",
            )
        if use_fp16_qk_reduction:
            raise unsupported(
                CLASS,
                "use_fp16_qk_reduction",
                "the fp32 score accumulation of the class",
            )
        if fixed_split_size is not None or disable_split_kv:
            raise unsupported(
                CLASS,
                "fixed_split_size / disable_split_kv",
                "the class's own split rule (a function of the SM count only)",
            )
        if use_token_head_sf:
            if kv_fmt + "th" not in TH_KV_FMTS:
                raise unsupported(
                    cls,
                    f"use_token_head_sf with kv_data_type {kv_dtype}",
                    "per-(token, head) scales over a float8_e4m3fn or float8_e5m2 KV cache",
                )
            kv_fmt += "th"
            cls = _class_name(kv_fmt)
        causal, window_left = self._check_mask_mode(causal, window_left)
        if sm_scale is not None:
            try:
                engine.check_sm_scale(sm_scale)
            except (ValueError, TypeError):
                raise unsupported(
                    CLASS,
                    f"sm_scale {sm_scale}",
                    "a positive finite sm_scale whose log2 scale is a normal binary32 number",
                ) from None
        qo_host, kv_indptr_host = self._host_offsets(
            qo_indptr, kv_indptr, q_len_per_req
        )
        last_host = None
        max_page = -1
        if self.kind != "ragged":
            if kv_last_page_len is None or kv_indices is None:
                raise unsupported(
                    CLASS,
                    "a paged plan without kv_indices / kv_last_page_len",
                    "the paged KV CSR triple",
                )
            last_host = self._host_last_page_len(
                kv_last_page_len, kv_indptr_host.numel() - 1, page_size
            )
            n_pages = int(kv_indptr_host[-1]) if kv_indptr_host.numel() else 0
            if kv_indices.numel() < n_pages:
                raise unsupported(
                    CLASS,
                    f"kv_indices of {kv_indices.numel()} entries for kv_indptr[-1] = {n_pages}",
                    "one page index per referenced page",
                )
            if n_pages:
                used = kv_indices[:n_pages]
                bounds = torch.aminmax(used)
                # Only two scalars cross from CUDA; one readback waits for both bounds.
                if used.is_cuda:
                    lo, hi = torch.stack(bounds).to("cpu", non_blocking=False).tolist()
                else:
                    lo, hi = int(bounds.min), int(bounds.max)
                if lo < 0:
                    raise unsupported(
                        CLASS, "a negative page index", "page indices in 0..num_pages-1"
                    )
                max_page = hi  # checked against the cache at run()
        self._check_requests(qo_host, kv_indptr_host, last_host, page_size, causal)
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
                kv_fmt=kv_fmt,
                causal=causal,
                has_sinks=has_sinks,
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
                    kv_fmt=kv_fmt,
                    causal=causal,
                    has_sinks=has_sinks,
                )
            except engine.WorkspaceTooSmall as e:
                raise unsupported(
                    CLASS,
                    f"a float workspace buffer of {self.workspace.numel() * self.workspace.element_size()} bytes",
                    f"at least {e.needed} bytes for this batch's split-KV partials",
                ) from None
        # the kernels read the page table on the device as int32 (CPU metadata, as the other wrappers accept, is staged here) from
        # snapshots: kv_indptr's is the plan's own (engine.plan_attention: the descriptor table holds its offsets), kv_indices' is
        # taken here; a later in-place change by the caller cannot reach a plan built from the old values, and the plan is published
        # only once everything it runs with exists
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
        self._config = config
        self._kv_indptr = planned.kv_indptr
        self._kv_indices = kv_indices_dev
        self._max_page = max_page
        self._total_kv = int(kv_indptr_host[-1]) if kv_indptr_host.numel() else 0
        self._sm_scale = float(sm_scale) if sm_scale is not None else 1.0 / math.sqrt(D)
        self._scale_log2 = scale_log2(self._sm_scale)
        self._window_left = int(window_left)
        self._causal = causal
        self._total_q = int(qo_host[-1].item()) if qo_host.numel() else 0
        self._heads = (num_qo_heads, num_kv_heads, D)
        self._page = page_size
        self._kv_fmt = kv_fmt
        self._kv_dtype = kv_dtype
        self._v_sf_swizzled = v_sf_swizzled
        self.CLASS = cls  # the planned class names the typed errors from here on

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
            c = engine.check_sm_scale(effective_scale)
        except ValueError:
            raise unsupported(
                CLASS,
                f"sm_scale {sm_scale}",
                "a positive finite sm_scale whose log2 scale is a normal binary32 number",
            ) from None
        # The kernel consumes a binary32 log2 scale, not the caller's Python float.
        if c != self._scale_log2:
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
        if causal is not None and bool(causal) != self._causal:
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
        per-head sink logits of the sink member."""
        if self._planned is None:
            raise RuntimeError("plan() must be called before run()")
        cls = self.CLASS
        mismatch = engine.sinks_declaration_mismatch(self._planned.has_sinks, sinks)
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
        if window_left is not None and int(window_left) != self._window_left:
            raise unsupported(
                CLASS,
                f"window_left {window_left} at run() after planning {self._window_left}",
                "the planned window",
            )
        Hq, Hkv, D = self._heads
        # the caller's tensor: the kernels may run on a reshaped or packed copy of it
        q_source = q
        if q.dim() == 4:
            q = q.reshape(-1, q.shape[-2], q.shape[-1])
        if q.dim() != 3 or q.shape[1] != Hq or q.shape[2] != D:
            raise unsupported(
                CLASS, f"q of shape {tuple(q.shape)}", f"(total_q, {Hq}, {D})"
            )
        if q.shape[0] != self._total_q:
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
        storage = engine.plan_storage(self._planned)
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
        k_sf = v_sf = None
        if fp4:
            k_sf, v_sf = self._block_scales(kv_cache_sf, k, v, D, cls)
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
                    *engine.plan_tables(self._planned),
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
        engine._run_attention_validated(
            self._planned,
            q,
            k,
            v,
            self._kv_indptr,
            self._kv_indices,
            c,
            self._window_left,
            self.kv_layout,
            out,
            self._config,
            ragged=self.kind == "ragged",
            kv_fmt=self._kv_fmt,
            vs=vs,
            k_sf=k_sf,
            v_sf=v_sf,
            enable_pdl=enable_pdl,
            v_sf_swizzled=self._v_sf_swizzled,
            lse=lse_nh,
            lse_mode=engine.LSE_MODES[lse_base] if return_lse else 0,
            sinks=sinks,
        )
        if not return_lse:
            return out
        if lse_layout == "NH":
            return out, lse_nh
        if lse is None:
            lse = torch.empty(nh_shape[::-1], dtype=torch.float32, device=self.device)
        lse.copy_(lse_nh.t())
        return out, lse

    def _block_scales(self, kv_cache_sf, k, v, D: int, cls: str):
        """The NVFP4-KV class's ``kv_cache_sf`` in the wrappers' forms -- a ``(k_sf, v_sf)`` tuple of tensors of the cache's
        leading dimensions with ``D / 16`` scales per row, or (paged kinds) one 5-D tensor with K and V scales on dim 1 -- as two
        byte tensors (e4m3 or uint8 storage); anything else raises."""
        from ...utils import _unpack_paged_kv_cache

        try:
            if isinstance(kv_cache_sf, torch.Tensor) and self.kind == "ragged":
                raise ValueError("the ragged wrapper takes a (k_sf, v_sf) tuple")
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
                "a (k_sf, v_sf) tuple of block-scale tensors (or the paged wrappers' single 5-D tensor)",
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
