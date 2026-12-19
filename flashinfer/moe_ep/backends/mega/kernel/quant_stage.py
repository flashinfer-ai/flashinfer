# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Fused BF16 quantization and routing staging.

One FlashInfer-owned staging launch replaces the multi-kernel torch staging path
(fp32 upcast + ~a dozen elementwise/reduce launches + per-tensor copies) that
`stage_mega_moe_inputs` used per forward: the kernel reads the bf16 row once,
quantizes it in smem (NVFP4 per-16 E4M3 scales or MXFP4/MXFP8 per-32 E8M0), and
repacks routing to the workspace's integer-ID/fp32 layout.

Compiled stagers are cached by geometry, quantization mode and tensor types
and layouts. Launch bindings are cached by data pointers, token count, scales
and stream. Compilation must happen during warmup, before graph capture.

NVFP4 uses the offline (calibrated constant) scale mode; the online amax mode
exists in the kernel but is not wired here.

This module belongs to no kernel provider. The CuTe DSL and DeepGEMM backends
on Blackwell and the Rubin backends share its compile cache and live-count memo.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Optional

import torch

_QUANT_TYPES = ("nvfp4", "mxfp4", "mxfp8_e4m3", "mxfp8_e5m2")
_MAX_FUSED_TAIL_ELEMENTS_PER_THREAD = 16


@dataclasses.dataclass
class _CompiledStager:
    dp: Any
    compiled: Any = None
    launch_key: Optional[tuple] = None
    launch_args: Optional[tuple] = None
    launch_kwargs: Optional[dict] = None


# Explicit dict rather than functools.cache: a miss must run the capture
# guard (a hit must not), and the entry is a mutable launch-args cache, not
# a pure function value.
_STAGERS: dict[tuple, _CompiledStager] = {}

# topk_idx_out.data_ptr() -> num_tokens staged by the last fused call into
# that buffer (tail-fill memoization; see the fill logic below).
_LAST_STAGED_N: dict[int, int] = {}

# Buffers that have ever been staged inside a CUDA graph capture: replays
# bypass host code, so the memo is permanently untrustworthy for them.
_GRAPH_CAPTURED_BUFFERS: set[int] = set()


def _ensure_not_capturing(what: str) -> None:
    """Raise if ``what`` would run while the current stream captures a CUDA graph.

    Building or compiling a stager is host-side work, and running it during a
    capture corrupts the graph. Callers reach this only on a cache miss, so a
    warmed stager stays legal inside a capture.
    """
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"{what} requires host-side compile/alloc/free and cannot run "
            "during CUDA graph capture. Run one eager forward on ALL EP ranks "
            "first (e.g. MoEEpMegaLayer.warmup()) so compile, workspace "
            "allocation, and autotune complete before capture."
        )


def _to_cute(tensor: torch.Tensor, assumed_align: int = 16):
    import cutlass.torch as cutlass_torch

    cute_tensor = cutlass_torch.from_dlpack(tensor, assumed_align=assumed_align)
    leading_dim = cutlass_torch.get_leading_dim(tensor)
    return cute_tensor.mark_layout_dynamic(leading_dim=leading_dim)


def note_staged_tokens(topk_idx_out: torch.Tensor, num_tokens: int) -> None:
    """Record a non-fused staging into ``topk_idx_out`` (tail-fill memo).

    The torch fallback paths stage live rows and re-mask the full tail; they
    must update the memo so a later fused call cannot skip a fill over rows
    the fallback left live. Unknown buffers default to "assume fully live"
    (prev_n = capacity), which is always safe. Captured writers also disable
    tail memoization because replays update routes without updating the memo.
    """
    ptr = topk_idx_out.data_ptr()
    if topk_idx_out.is_cuda and torch.cuda.is_current_stream_capturing():
        _GRAPH_CAPTURED_BUFFERS.add(ptr)
    _LAST_STAGED_N[ptr] = num_tokens


def staged_tokens(topk_idx_out: torch.Tensor) -> Optional[int]:
    """Live-token count of the last staging into this buffer, if known."""
    return _LAST_STAGED_N.get(topk_idx_out.data_ptr())


def forget_staged_tokens(topk_idx_out: torch.Tensor) -> None:
    """Evict a buffer from the staging memos at workspace teardown.

    The symmetric heap (and the caching allocator) reuse freed addresses, so
    a later workspace can land on this pointer and would otherwise inherit a
    stale live-count or graph-captured mark from the destroyed buffer.
    """
    ptr = topk_idx_out.data_ptr()
    _LAST_STAGED_N.pop(ptr, None)
    _GRAPH_CAPTURED_BUFFERS.discard(ptr)


def fused_quant_stage_supported(
    hidden_states: torch.Tensor, quant_type: str = "nvfp4"
) -> bool:
    """True when the fused kernel can take this activation tensor.

    The DSL launcher requires 16-byte-aligned data pointers; torch allocations
    satisfy this, but sliced/offset views may not — callers fall back to their
    torch staging path in that case.

    The fused kernel also stages the SF plane at its exact unpadded width, so
    ``hidden // sf_vec`` must be a multiple of 4 (the buffer's round-up-to-4
    SF padding must be zero): hidden % 64 for nvfp4 (sf_vec 16), hidden % 128
    for mxfp8 (sf_vec 32). 128-misaligned mxfp8 shapes (gpt-oss: 2880) fall
    back to torch staging rather than failing.
    """
    sf_align = 64 if quant_type == "nvfp4" else 128
    return hidden_states.data_ptr() % 16 == 0 and hidden_states.shape[1] % sf_align == 0


def fused_quant_stage(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    x_out: torch.Tensor,
    x_sf_out: torch.Tensor,
    topk_idx_out: torch.Tensor,
    topk_weights_out: torch.Tensor,
    *,
    quant_type: str,
    norm_const: Optional[float] = None,
    scale_multiplier: Optional[float] = None,
    mxfp8_normal_scales: bool = False,
    num_experts: Optional[int] = None,
    fuse_tail_mask: bool = False,
    zero_masked_scores: bool = True,
    batch_invariant: bool = False,
    batch_invariant_quant_kind: Optional[str] = None,
    eplb_tables: Optional[tuple[torch.Tensor, ...]] = None,
) -> None:
    """Quantize + stage one batch into the mega symm-buffer views.

    ``hidden_states`` is the live ``(n, hidden)`` bf16 batch; the ``*_out``
    tensors are the full-capacity buffer views (``x``/``x_sf``/``topk_idx``/
    ``topk_weights`` of a mega symm buffer, or plain CUDA tensors with the
    same dtypes). Rows ``[:n]`` are staged and the ``topk_idx`` capacity tail
    is re-masked to ``-1``, matching the torch staging path's contract.

    ``norm_const`` is the NVFP4 offline per-tensor scale (required for
    ``quant_type="nvfp4"``, rejected otherwise).
    ``scale_multiplier`` optionally supplies the rounded ``norm_const / 6``
    factor used by the caller's NVFP4 quantization contract.
    ``mxfp8_normal_scales`` clamps MXFP8 scales to the normal FP32 range,
    matching the block-scaled Torch quantizer; other callers retain the full E8M0 range.
    MXFP4 always uses normal FP32 scales.
    ``num_experts`` optionally checks route bounds, uniqueness and finite
    unmasked scores in the same kernel, before narrowing IDs to int32.
    ``fuse_tail_mask`` additionally masks all trailing routing rows in that
    launch when the live CTAs have enough parallelism. Large tails retain a
    separate fill. It requires NVFP4 or normal-scale MXFP4/MXFP8 with int32 routes.
    ``zero_masked_scores=False`` preserves scores for consumers that exclude
    masked routes before arithmetic.
    ``eplb_tables`` binds the replica map, replica counts, expert load, record
    flag and unpadded row limit. The publisher updates these buffers in place.
    """
    if quant_type not in _QUANT_TYPES:
        raise ValueError(
            f"quant_type must be one of {_QUANT_TYPES}, got {quant_type!r}"
        )
    is_nvfp4 = quant_type == "nvfp4"
    if eplb_tables is not None and (
        num_experts is not None or batch_invariant or topk_idx_out.dtype != torch.int32
    ):
        raise ValueError(
            "EPLB fusion requires trusted staging with int32 output routes "
            "and batch invariance disabled"
        )
    if batch_invariant:
        if batch_invariant_quant_kind is not None and (
            batch_invariant_quant_kind not in ("mxfp8_e4m3", "mxfp8_e5m2")
            or quant_type != batch_invariant_quant_kind
        ):
            raise ValueError(
                "batch_invariant_quant_kind must match the MXFP8 data type"
            )
        if quant_type == "nvfp4":
            # The BI recipe rounds each multiplication separately. A host-folded
            # norm/6 constant can differ even when norm has the same FP32 bits.
            scale_multiplier = None
        elif quant_type not in ("mxfp4", "mxfp8_e4m3", "mxfp8_e5m2") or not (
            quant_type == "mxfp4" or mxfp8_normal_scales
        ):
            raise ValueError(
                "batch_invariant fused staging requires NVFP4 or normal-scale "
                "MXFP4/MXFP8"
            )
        if quant_type == "mxfp8_e5m2" and batch_invariant_quant_kind is None:
            raise ValueError("batch_invariant E5M2 requires its MXFP8 numerical recipe")
    normal_scales = mxfp8_normal_scales or quant_type == "mxfp4"
    if is_nvfp4 and mxfp8_normal_scales:
        raise ValueError("mxfp8_normal_scales is only supported for MXFP8")
    if is_nvfp4 and norm_const is None:
        raise ValueError("nvfp4 staging requires an offline norm_const")
    if not is_nvfp4 and norm_const is not None:
        raise ValueError(
            f"{quant_type} staging is self-scaled; norm_const must be None"
        )
    if not is_nvfp4 and scale_multiplier is not None:
        raise ValueError("scale_multiplier is only supported for NVFP4")

    num_tokens, hidden = hidden_states.shape
    capacity = x_out.shape[0]
    if fuse_tail_mask and (
        not (is_nvfp4 or normal_scales)
        or topk_idx_out.dtype != torch.int32
        or topk_idx_out.shape[0] != capacity
    ):
        raise ValueError(
            "fused tail masking requires NVFP4 or normal-scale MXFP4/MXFP8 "
            "and full-capacity int32 routes"
        )
    if num_tokens == 0:
        # Nothing to quantize, but the staging contract still applies: rows a
        # previous batch left routed must be re-masked and the live-count memo
        # must record 0, or staged_tokens()/compute(output=None) would keep
        # reporting the previous batch.
        _mask_tail_and_note(topk_idx_out, num_tokens, capacity)
        return
    sf_vec = 16 if is_nvfp4 else 32
    # hidden // sf_vec must be a multiple of 4 so the buffer's round-up-to-4
    # SF padding is zero and the full-width view is the exact block count —
    # hidden % 64 (nvfp4) / % 128 (mxfp8). Callers gate on
    # fused_quant_stage_supported() and fall back to torch staging otherwise.
    if hidden % (4 * sf_vec) != 0:
        raise ValueError(
            f"hidden_size must be a multiple of {4 * sf_vec} for the fused "
            f"{quant_type} stage (got {hidden}); use the torch staging path."
        )
    if topk_weights.shape != topk_ids.shape:
        raise ValueError("topk_weights and topk_ids must have the same shape.")
    topk = topk_ids.shape[1]
    if num_experts is not None and (
        num_experts <= 0 or topk > 32 or topk_idx_out.dtype != torch.int32
    ):
        raise ValueError(
            "fused route checks require positive num_experts and int32 top-k <= 32"
        )
    n_blocks = hidden // sf_vec
    if x_sf_out.shape[1] != n_blocks:
        raise ValueError(
            f"x_sf trailing dim ({x_sf_out.shape[1]}) must be {n_blocks} "
            f"for hidden={hidden}, {quant_type}."
        )

    # Current workspaces use int32 routes, while legacy ones use int64.
    # A compiled stager is specialized on these tensor types and layouts.
    tensor_signature = tuple(
        (t.dtype, t.device, tuple(t.stride()))
        for t in (
            hidden_states,
            topk_ids,
            topk_weights,
            x_out,
            x_sf_out,
            topk_idx_out,
            topk_weights_out,
        )
        + (eplb_tables or ())
    )
    key = (
        topk,
        hidden,
        quant_type,
        tensor_signature,
        scale_multiplier is not None,
        mxfp8_normal_scales,
        num_experts,
        fuse_tail_mask,
        zero_masked_scores,
        batch_invariant,
        batch_invariant_quant_kind,
        eplb_tables is not None,
    )
    stager = _STAGERS.get(key)
    if stager is None:
        _ensure_not_capturing("fused staging construction")
        from flashinfer.moe_ep.backends.mega.kernel.bf16_staging import (
            Bf16Stager,
            _int32_routing_stager_class,
        )

        stager_class = (
            _int32_routing_stager_class(
                normal_scales,
                num_experts,
                fuse_tail_mask,
                zero_masked_scores,
                eplb_tables is not None,
            )
            if topk_idx_out.dtype == torch.int32
            or normal_scales
            or not zero_masked_scores
            else Bf16Stager
        )
        stager = _CompiledStager(
            dp=stager_class(topk=topk, hidden=hidden, quant_type=quant_type)
        )
        stager.dp.batch_invariant = batch_invariant
        stager.dp.batch_invariant_quant_kind = batch_invariant_quant_kind
        _STAGERS[key] = stager

    import cuda.bindings.driver as cuda_driver

    stream = torch.cuda.current_stream().cuda_stream
    launch_key = (
        hidden_states.data_ptr(),
        topk_ids.data_ptr(),
        topk_weights.data_ptr(),
        x_out.data_ptr(),
        x_sf_out.data_ptr(),
        topk_idx_out.data_ptr(),
        topk_weights_out.data_ptr(),
        num_tokens,
        capacity if fuse_tail_mask else None,
        norm_const,
        scale_multiplier,
        stream,
        *((t.data_ptr(), t.shape) for t in eplb_tables or ()),
    )
    if stager.compiled is None or stager.launch_key != launch_key:
        import cutlass

        args = (
            _to_cute(hidden_states, 16),
            _to_cute(topk_ids, 4),
            _to_cute(topk_weights, 4),
            tuple(
                _to_cute(t.reshape(1) if t.ndim == 0 else t, min(4, t.element_size()))
                for t in eplb_tables
            )
            if eplb_tables is not None
            else None,
            _to_cute(x_out[:num_tokens], 16),
            _to_cute(x_sf_out[:num_tokens], 4),
            _to_cute(topk_idx_out if fuse_tail_mask else topk_idx_out[:num_tokens], 4),
            _to_cute(topk_weights_out[:num_tokens], 4),
            cuda_driver.CUstream(stream),
        )
        kwargs = {"offline_norm_const": cutlass.Float32(norm_const)} if is_nvfp4 else {}
        if scale_multiplier is not None:
            kwargs["offline_scale_multiplier"] = cutlass.Float32(scale_multiplier)
        if stager.compiled is None:
            _ensure_not_capturing("fused staging cute.compile")
            import cutlass.cute as cute

            # CuTe otherwise drops cf.assert in release builds. Route checks
            # are part of the input contract, including during graph replay.
            compile_options = (
                {"options": "--enable-assertions"} if num_experts is not None else {}
            )
            stager.compiled = cute.compile(
                stager.dp, *args, **kwargs, **compile_options
            )
        stager.launch_args = args
        stager.launch_kwargs = kwargs
        stager.launch_key = launch_key

    stager.compiled(*stager.launch_args, **stager.launch_kwargs)

    if fuse_tail_mask and (capacity - num_tokens) * topk <= (
        num_tokens * stager.dp._threads_per_cta * _MAX_FUSED_TAIL_ELEMENTS_PER_THREAD
    ):
        note_staged_tokens(topk_idx_out, num_tokens)
    else:
        _mask_tail_and_note(topk_idx_out, num_tokens, capacity)


def _mask_tail_and_note(
    topk_idx_out: torch.Tensor, num_tokens: int, capacity: int
) -> None:
    # Parity with the torch stager: rows beyond this batch must stay masked
    # (-1) so they cannot dispatch as live tokens. The buffer starts fully
    # masked and staging only overwrites [:n], so eagerly a fill is needed
    # ONLY for the [n, prev_n) rows a previous LARGER batch left routed —
    # memoized per buffer so same-or-growing batches skip the launch (all
    # layers share one buffer in an engine, so at most the first layer of a
    # shrinking step pays it).
    #
    # Under CUDA graphs the memo is USELESS AND DANGEROUS: graphs replay
    # device ops without host logic, and engines capture one graph per batch
    # size — a small-size graph replayed after a larger one must mask
    # everything the larger graph staged, and an EAGER call after any replay
    # cannot trust a host count the replays never updated. So every captured
    # graph bakes the full conservative fill, and a buffer that has ever been
    # captured permanently loses the memo optimization (eager fills fully).
    ptr = topk_idx_out.data_ptr()
    if torch.cuda.is_current_stream_capturing():
        _GRAPH_CAPTURED_BUFFERS.add(ptr)
    if ptr in _GRAPH_CAPTURED_BUFFERS:
        if num_tokens < capacity:
            topk_idx_out[num_tokens:capacity].fill_(-1)
    else:
        prev_n = _LAST_STAGED_N.get(ptr, capacity)
        if num_tokens < prev_n:
            topk_idx_out[num_tokens:prev_n].fill_(-1)
    # The memo always records the ACTUAL live count of this staging: it also
    # backs staged_tokens() / compute(output=None) view slicing, which must
    # see the real n even for captured buffers (each captured graph's view is
    # fixed at its own capture-time batch size).
    _LAST_STAGED_N[ptr] = num_tokens
