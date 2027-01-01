"""
Copyright (c) 2025 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

"""
Kimi Delta Attention - Public Facade
====================================

This phase-neutral facade preserves the top-level recurrent KDA entry point.
Eligible ordinary multi-token prefill calls use ``flashinfer.kda_prefill``;
decode and speculative decode retain the backend exposed by
``flashinfer.kda_decode``.
"""

import functools
import math
from typing import Literal, Optional, Sequence, Union

import torch

from . import kda_decode as _kda_decode
from . import kda_prefill as _kda_prefill
from . import kda_prefill_cute as _kda_prefill_cute
from . import kda_prefill_cute_small_bh as _kda_prefill_cute_small_bh
from .api_logging import flashinfer_api, flashinfer_experimental_api
from .cute_dsl.availability import is_cute_dsl_available
from .kda_host_offsets import accepts_cu_seqlens_host
from .trace.templates.kda import recurrent_kda_trace
from .utils import get_compute_capability


@functools.cache
def _cudnn_kda_prefill_available() -> bool:
    """Probe optional packages once; per-call eligibility stays with native KDA."""
    from .cudnn.linear_attention import _linear_attention_auto_available

    return _linear_attention_auto_available()


def _select_kda_prefill_backend(q, initial_state, cu_seqlens, *, allow_cudnn=True):
    """Choose a backend for single-sequence BF16 prefill on SM100/SM103.

    The policy covers head dimension 128, 1K-64K tokens, and up to 96 local
    heads. Few heads means 1-16, moderate means 17-64, and wide means 65-96.
    K means 1024 tokens. The caller checks backend eligibility.

    With FP32 state, few heads use cute-dsl below 4K and cuDNN from 4K.
    Moderate heads use persistent below 4K and cuDNN from 4K, except that
    SM103 keeps persistent from 8K to below 16K. Wide heads use persistent.
    Moderate and wide FP32 cases require a head count divisible by eight.

    With BF16 state, few heads use small-bh until cuDNN takes over at 4K
    for up to eight heads, or 8K for 9-16 heads. Moderate heads use small-bh.
    Wide heads use cuDNN.

    When cuDNN is disallowed, use the corresponding native backend:
    cute-dsl or persistent for FP32, and small-bh or Cake for BF16.
    Return None outside this region to retain the existing policy.
    """
    if not (
        q.is_cuda
        and q.dtype == torch.bfloat16
        and len(q.shape) == 4
        and q.shape[0] == 1
        and q.shape[-1] == 128
        and 1 <= q.shape[2] <= 96
        and 1024 <= q.shape[1] <= 65536
        and cu_seqlens is not None
        and cu_seqlens.numel() == 2
        and initial_state is not None
        and initial_state.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and not initial_state.requires_grad
        and (not initial_state.is_inference() or torch.is_inference_mode_enabled())
    ):
        return None
    cc = get_compute_capability(q.device)
    if cc not in ((10, 0), (10, 3)):
        return None
    tokens, heads = q.shape[1:3]
    if initial_state.dtype == torch.float16:
        # Cake, small-bh, and persistent KDA do not support FP16 state; route
        # FP16 state directly to the CuTe-DSL BT=16 kernel (with FP32 internal
        # recurrence / TMEM accumulation).
        return "cute-dsl"
    if initial_state.dtype == torch.float32:
        if heads <= 16:
            return "cudnn" if allow_cudnn and tokens >= 4096 else "cute-dsl"
        if heads % 8:
            return None
        # PTX beats cuDNN by >10% in the SM103 8K bucket. Keep PTX explicit:
        # its bounded-state contract is narrower than the native auto contract.
        ptx_region = cc == (10, 3) and 8192 <= tokens < 16384
        if allow_cudnn and heads <= 64 and tokens >= 4096 and not ptx_region:
            return "cudnn"
        return "cute-dsl-persistent"
    if heads <= 16:
        threshold = 4096 if heads <= 8 else 8192
        return "cudnn" if allow_cudnn and tokens >= threshold else "small-bh"
    if heads <= 64:
        return "small-bh"
    return "cudnn" if allow_cudnn else "cake"


def _prefer_cudnn_kda_prefill(q, initial_state, cu_seqlens) -> bool:
    return _select_kda_prefill_backend(q, initial_state, cu_seqlens) == "cudnn"


def _try_cudnn_kda_prefill(
    *,
    q,
    k,
    v,
    g,
    beta,
    A_log,
    dt_bias,
    scale,
    initial_state,
    output_final_state,
    lower_bound,
    cu_seqlens,
    output,
):
    """Substitute an eligible native prefill without changing its math or aliases."""
    from .cudnn import cudnn_recurrent_kda
    from .cudnn.linear_attention import _try_cudnn_auto

    # Keep native alias checks before either cuDNN execution or cached fallback.
    _kda_prefill._check_output_does_not_overlap_inputs(
        output, q=q, k=k, v=v, g=g, beta=beta, initial_state=initial_state
    )
    if scale is not None:
        scale = float(scale)
        if not math.isfinite(scale):
            raise ValueError(f"scale must be finite, got {scale}")
    # FE graph attributes are scalar values, not tensor-layout cache entries.
    lower_bound = float(lower_bound) if lower_bound is not None else None
    return _try_cudnn_auto(
        cudnn_recurrent_kda,
        q,
        k,
        v,
        g,
        beta,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        lower_bound=lower_bound,
        cu_seqlens=cu_seqlens,
        beta_is_logit=True,
        output=output,
    )


@flashinfer_api(trace=recurrent_kda_trace)
@accepts_cu_seqlens_host
def recurrent_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    use_gate_in_kernel: bool = False,
    lower_bound: Optional[float] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    ssm_state_indices: Optional[torch.Tensor] = None,
    num_spec_tokens: Optional[int] = None,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    output: Optional[torch.Tensor] = None,
    initial_state_source: Optional[torch.Tensor] = None,
    initial_state_indices: Optional[torch.Tensor] = None,
    beta_is_logit: bool = False,
    seq_order: Optional[torch.Tensor] = None,
    prefill_workspace: Optional[_kda_prefill.RecurrentKDAPrefillWorkspace] = None,
    state_checkpoints: Optional[torch.Tensor] = None,
    checkpoint_cu_starts: Optional[torch.Tensor] = None,
    checkpoint_every_n_tokens: int = 0,
    checkpoint_state_indices: Optional[torch.Tensor] = None,
    *,
    disable_state_update: bool = False,
    correction_cache: Optional[torch.Tensor] = None,
    kg_cache: Optional[torch.Tensor] = None,
    cu_seqlens_host: Optional[Union[torch.Tensor, Sequence[int]]] = None,
    verify_parents: Optional[torch.Tensor] = None,
    backend: Literal[
        "auto",
        "cute-dsl",
        "cute-dsl-persistent",
        "tirx",
        "ptx",
        "cake",
        "small-bh",
        "cudnn",
    ] = "auto",
    batch_invariant: bool = False,
    ssm_state_indices_host: Optional[Union[Sequence[int], torch.Tensor]] = None,
) -> (
    tuple[torch.Tensor, Optional[torch.Tensor]]
    | tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]
):
    r"""Recurrent KDA (Kimi Delta Attention) decode and prefill kernel.

    This is the public API layer for the CuTe DSL implementation in
    ``flashinfer.kda_kernels.recurrent_kda``. It supports single-token decode,
    fused speculative decode, GQA, optional cu_seqlens packing, and the same
    gate modes as the backend implementation. On SM120a, eligible ordinary
    multi-token prefill uses the architecture-specific CuTe DSL backend. On
    SM100a (B200/GB200) and SM103a (B300/GB300), the FlashKDA-compatible subset
    can use either the frozen Cake schedules or the source-level CuTe DSL BT=16
    kernel. The Cake backend includes a generated two-stage BT=16
    prepare/chain portfolio with device- and shape-specific S7/S8/S9 pipeline
    selection. ``backend="auto"`` selects between CuTe DSL and cuDNN for supported
    plain prefill contracts, keeps Cake as the feature-complete fallback, and
    raises ``ValueError`` for a plain prefill that no backend supports; use
    ``backend="cake"`` to select and benchmark the generated portfolio
    explicitly, and ``backend="cudnn"`` to run cuDNN's fused SM100 engine.
    Automatic cuDNN selection preserves the native route's Q/K normalization
    formula and requires cuDNN frontend 1.31 GA and CuTe DSL 4.7 or newer.
    Automatic cuDNN selection may ignore a valid ``seq_order`` scheduling hint.
    Passing ``prefill_workspace`` retains the native provider, including captured
    calls that use a native workspace.
    Compatible equal-head D128 unbounded-softplus T=1 decode calls use their
    frozen Cake specialization automatically. The Cake path accepts any
    positive runtime head count, so Kimi-Linear tensor parallelism maps global
    H32 to per-rank H32/H16/H8/H4 without an adapter. Other decode and
    speculative-decode calls retain the CuTe DSL backend.

    Args:
        q (torch.Tensor):
            Query of shape ``[B, T, H, K]``, or
            ``[1, total_tokens, H, K]`` when using ``cu_seqlens``. Must be
            bfloat16. ``T=1`` selects decode; eligible ``T>1`` calls may select
            the frozen prefill backend. Ordinary prefill with ``"auto"``,
            ``"cake"`` or ``"small-bh"`` packs strided Q/K; ``"auto"`` can
            select CuTe prefill with supported token-strided V. Explicit
            ``"cute-dsl"`` and ``"cute-dsl-persistent"`` read Q/K/V views
            directly when head/features are contiguous, base pointers and
            token pitches are 16-byte aligned, and fixed batches flatten
            without a copy. Ordinary ``"cute-dsl"`` packs unsupported Q/K
            layouts; persistent CuTe requires the supported layout. V is never
            packed automatically and must meet the selected backend's layout
            requirements. cuDNN retains its supported strides. Other inputs
            keep their layout requirements.
        k (torch.Tensor):
            Key with the same shape as ``q``. Must be bfloat16.
        v (torch.Tensor):
            Value of shape ``[B, T, HV, V]``, or
            ``[1, total_tokens, HV, V]`` when packed. Must be bfloat16. GQA is
            applied when ``HV != H``.
        g (torch.Tensor):
            Per-K-dimension gate of shape ``[B, T, HV, K]``, or
            ``[1, total_tokens, HV, K]`` when packed. Must be bfloat16.
            Log-space if pre-computed, raw input if
            ``use_gate_in_kernel=True``.
        beta (torch.Tensor):
            Delta-rule learning rate of shape ``[B, T, HV]``, or
            ``[1, total_tokens, HV]`` when packed. Must be bfloat16.
            Pre-sigmoided unless ``beta_is_logit=True``. Eligible frozen
            prefill accepts non-overlapping token-row-strided storage with a
            unit head stride, including a view into a fused projection.
            On SM100/SM103, CuTe DSL also accepts this layout when batches
            flatten without a copy. Contiguous beta retains 16-byte base
            alignment; persistent CuTe requires 16-byte base and row alignment.
        A_log (Optional[torch.Tensor]):
            Log decay parameter of shape ``[H]``. Must be float32.
            Required when ``use_gate_in_kernel=True``.
        dt_bias (Optional[torch.Tensor]):
            Per-head-K decay bias of shape ``[H*K]`` or ``[H, K]``. Must be
            float32.
        scale (Optional[float]):
            Scale factor for queries. If ``None``, defaults to ``1 / sqrt(K)``.
        initial_state (Optional[torch.Tensor]):
            Initial state of shape ``[N, HV, V, K]``. Eligible prefill
            backends accept bfloat16 or float32; decode, speculative decode and
            packed calls with no more tokens than sequences accept bfloat16 or
            float32 on the CuTe DSL kernels (Cake requires bfloat16).
            If ``None``, zero-initialized. Updated in-place. For
            batched spec decode without ``cu_seqlens``, ``N`` is the packed
            checkpoint-slot count ``B * (1 + num_spec_tokens)`` when
            ``ssm_state_indices`` is omitted. For eligible frozen prefill and
            ``backend="small-bh"`` prefill with ``ssm_state_indices``, this is
            a state pool ``[N_pool, H, 128, 128]`` whose inner slots are
            contiguous; padding between pool slots is allowed. The small-BH
            pool must be bfloat16.
            State-updating indexed batched ``T=1`` CuTe DSL decode gathers
            and scatters the selected rows, except for calls served by the
            default-on ``T=1`` fast path (``H=HV=12``, ``K=V=128``,
            SM100/SM103/SM107), which index the pool in-kernel; frozen decode
            (``disable_state_update=True``) reads the rows directly. See
            :ref:`kda-indexed-single-token-decode` for the conditions and for
            a packed layout for calls outside the fast path.
        output_final_state (bool):
            Whether to return the final state. Default: ``False``.
        use_qk_l2norm_in_kernel (bool):
            Whether to apply L2 normalization to Q and K. Default: ``True``.
        use_gate_in_kernel (bool):
            Whether to compute the gate inside the kernel from ``A_log`` and
            ``g``. Default: ``False``.
        lower_bound (Optional[float]):
            If set, uses ``lower_bound * sigmoid(exp(A_log) * (g + dt_bias))``
            gate formula. If ``None``, uses
            ``-exp(A_log) * softplus(g + dt_bias)``. A supplied bound must be
            negative.
        cu_seqlens (Optional[torch.Tensor]):
            Contiguous CUDA cumulative sequence lengths of shape ``[N+1]``.
            May be int32 or int64. Frozen prefill converts int32 offsets to
            int64 outside graph capture; graph capture requires caller-provided
            int64 offsets. For frozen prefill, values must start at zero, be
            non-decreasing, and end at the total token count. This value
            contract is not normally host-validated. Cake may read these values
            to prepare and cache host scheduling metadata. CuTe DSL generates
            packed sequence ordering on the device and can generate decomposed
            chunk metadata there when using
            :class:`RecurrentKDAPrefillWrapper`. Small-BH prefill caches the
            maximum sequence length. Eligible 148-SM B200 and
            152-SM GB200 Cake calls additionally cache persistent worker task
            bins.
        ssm_state_indices (Optional[torch.Tensor]):
            State cache indices. Shape ``[N]`` int32 for standard decode, or
            ``[N, 1+S]`` int32 for spec decode (``num_spec_tokens`` must also
            be set). Eligible frozen packed prefill and ``backend="small-bh"``
            prefill accept contiguous CUDA int32 ``[N_seq]`` indices and update
            the selected ``initial_state`` pool slots directly. For
            ``backend="small-bh"``, every index must be a unique slot in
            ``[0, N_pool)``: the kernel addresses the pool with the raw index,
            so a negative padding index reads and writes outside the pool, and
            a repeated index makes sequences race on one slot.
        num_spec_tokens (Optional[int]):
            Number of speculative tokens (S). When set, processes 1+S tokens in
            a single fused kernel launch. Must be >= 1.
        num_accepted_tokens (Optional[torch.Tensor]):
            Per-sequence accepted token count from the previous spec decode
            round. Shape ``[N]`` int32. If ``None``, initial state is loaded
            from ``ssm_state_indices[n, 0]``. Values above ``1+S`` are clamped
            to the final checkpoint slot.
        output (Optional[torch.Tensor]):
            Pre-allocated output tensor. Shape ``[B, T, HV, V]`` for fixed
            layout, or the corresponding packed/speculative shape when using
            ``cu_seqlens``. If ``None``, a new tensor is allocated. Frozen
            prefill requires storage disjoint from Q, K, V, G, beta, and
            ``initial_state``.
        initial_state_source (Optional[torch.Tensor]):
            Optional read-only committed state pool ``[N0, HV, V, K]``. When
            provided, token 0 is loaded from this pool instead of
            ``initial_state``.
        initial_state_indices (Optional[torch.Tensor]):
            Source slot per sequence, shape ``[N]`` int32. Required together
            with ``initial_state_source``.
        beta_is_logit (bool):
            If ``True``, apply sigmoid to ``beta`` inside the recurrent kernel.
        verify_parents (Optional[torch.Tensor]):
            State-updating spec decode only: int32 ``[N, 1+S]`` parent index of
            each draft token for tree-structured drafts: token ``i`` continues
            from the state token ``verify_parents[n, i]`` left in its slot of
            ``ssm_state_indices``. Requires ``0 <= parent[i] < i`` for
            ``i >= 1`` (``-1`` is valid only at index 0, unlike GDN) and distinct
            slots within a row. With a bf16 state pool the state is rounded at
            fork edges only, so one path can differ by about one bf16 ulp
            between tree shapes. Pass ``None`` for a chain. See
            :func:`flashinfer.kda_kernels.recurrent_kda.run_recurrent_kda`.
        disable_state_update (bool):
            Frozen / speculative-verify mode: compute outputs for up to 16
            tokens per sequence from the committed state and never write any
            state back (``final_state`` is ``None``). See
            :func:`flashinfer.kda_decode.recurrent_kda` for the full mode
            contract, including the optional slot-indexed
            ``correction_cache`` / ``kg_cache`` verify outputs.
        correction_cache (Optional[torch.Tensor]):
            Frozen-verify only: slot-indexed float32 per-token delta-rule
            corrections ``[num_slots, HV, T_max, V]``.
        kg_cache (Optional[torch.Tensor]):
            Frozen-verify only: slot-indexed bf16 (raw key | raw gate)
            cache ``[num_slots, HV, T_max, 2*K]``.
        cu_seqlens_host (Optional[Union[torch.Tensor, Sequence[int]]]):
            Host copy of ``cu_seqlens`` (a 1-D CPU tensor or a sequence of
            ints, same values and length). Packed prefill routes that need the
            sequence lengths on the host (small-BH, CuTe DSL decomp, Cake) use
            it instead of reading ``cu_seqlens`` back from the device, which
            costs a stream synchronization per call and is not cached for
            inference tensors, except that the CuTe DSL routes memoize an
            int64 inference tensor per object and miss in-place refills.
            Serving frameworks that already hold the batch
            offsets on the host should pass them. The values are trusted, not
            checked against the device tensor. With ``batch_invariant=True``
            they are checked instead, and ignored where the call reads the
            device tensor; see ``ssm_state_indices_host``.
            Keyword-only. Default: ``None``.
        seq_order (Optional[torch.Tensor]):
            Optional packed-prefill sequence order, as a contiguous CUDA int32
            permutation of shape ``[N]``. CuTe DSL packed engine calls generate
            a stable longest-sequence-first order on the device when this is
            omitted; CuTe DSL decomp keeps the original order unless the graph
            wrapper requests device-generated metadata. Cake constructs and
            caches its own eager host metadata. On Cake, supplying an order
            disables persistent host task-bin planning but does not force direct
            M128; the selected non-persistent route may still be BT16
            prepare/chain, M64, small-BH, or direct according to the input shape.
            Automatic cuDNN selection validates this scheduling hint through the
            native eligibility checks and may ignore it; output sequence order
            is unchanged.
            Fixed-layout prefill and decode calls must leave it as ``None``.
        prefill_workspace (Optional[RecurrentKDAPrefillWorkspace]):
            Caller-owned workspace for SM100-family and SM120 prefill backends.
            It is optional for eager execution and required for native CUDA
            graph capture. Auto-selected cuDNN leaves it unused and manages
            its own scratch buffers. Native fallback uses the supplied workspace.
            Warm the selected backend with the exact tensors on the capture
            stream before capture. Use one workspace per captured
            ``recurrent_kda`` invocation. Cake's persistent task planning is
            eager-only because its bins depend on host-visible sequence lengths.
        state_checkpoints (Optional[torch.Tensor]):
            Checkpoint output or pool ``[C, H, 128, 128]`` for prefill. CuTe DSL
            accepts BF16 or FP32 and requires it to match ``initial_state`` when
            present; Cake accepts BF16. Without ``checkpoint_state_indices``,
            row zero for each sequence is its initial state and later rows are
            states before token blocks beginning at ``N, 2N, ...``. CuTe DSL
            allocates this packed output during eager execution when omitted;
            CUDA graph capture requires a caller-owned tensor.
        checkpoint_cu_starts (Optional[torch.Tensor]):
            Contiguous CUDA int64 cumulative checkpoint counts ``[N_seq+1]``.
            The first value must be zero. Without ``checkpoint_state_indices``,
            each difference is ``ceil(seq_len / N)``. With indices, each
            difference is ``floor(seq_len / N)`` and counts completed periodic
            boundaries, including an aligned final boundary and excluding the
            initial state.
        checkpoint_state_indices (Optional[torch.Tensor]):
            CuTe DSL-only contiguous CUDA int32 destination rows. Entry ``i``
            selects the row of the ``state_checkpoints`` pool written for packed
            completed-boundary entry ``i``. The kernel writes the pool directly;
            no temporary checkpoint tensor or scatter is used.
        checkpoint_every_n_tokens (int):
            Checkpoint interval. Zero disables checkpoints; a positive value
            must be divisible by 32, except that the SM100-family exact-N16
            frozen route also accepts multiples of 16. SGLang normally uses
            64 or a larger cache-page-aligned multiple. With
            ``batch_invariant=True`` only 16, and only without ``initial_state``.
        backend (Literal["auto", "cute-dsl", "cute-dsl-persistent", "tirx", "ptx", "cake", "small-bh", "cudnn"]):
            Implementation backend. ``"cute-dsl-persistent"`` explicitly selects
            the SM100/SM103 persistent prefill kernel with token-strided BF16
            Q/K/V/beta and contiguous G, D128, heads divisible by eight,
            FP32 state, fused Q/K normalization and beta sigmoid, and a gate
            bound in [-5, 0).
            Packed sequences must be nonempty. Graph capture requires an
            explicit workspace and output, warmed with the exact tensors;
            sequence offsets must remain fixed throughout replay.
            ``"tirx"`` explicitly selects the optional SM100/SM103 TIRx prefill
            kernels for contiguous BF16 inputs, D128, heads divisible by eight,
            FP32 state, fused Q/K normalization, beta sigmoid and a gate bound
            in [-5, 0). Requires CUDA-enabled TVM with TIRx and
            ``tirx_kernels.tirx_lite``. Capture requires an explicit workspace
            and output warmed with the exact buffers.
            ``"ptx"`` selects the static SM103a prefill
            kernels: contiguous BF16 B=1, T>=32, H64/H96, D128; fused Q/K normalization,
            gate and beta sigmoid, ``lower_bound=-5.0``; FP32 V-first state.
            Sequence lengths must be positive and at most 16384. Initial state
            must remain finite with absolute values <= 4096, including graph
            replays. Requires ptxas >= 13.2 and TVM FFI. Capture requires a
            caller-owned warmed workspace and output; packed offsets must stay
            unchanged during capture/replay. See ``docs/api/kda.rst``.
            ``"auto"`` selects the bundled small-BH
            CuTe DSL kernel for eligible SM100-family calls whose logical batch
            size times head count does not exceed half the device's SM count. It
            selects other architecture-appropriate CuTe DSL kernels for
            supported ordinary multi-token prefill, including the SM120
            backend and SM100-family state checkpoints, and otherwise falls
            back to an exported frozen Cake specialization. A multi-token
            prefill that none of these backends supports raises
            ``ValueError``; it does not reach the one-token decode kernels.
            ``"cake"``, ``"small-bh"``, and ``"cute-dsl"`` select those backends
            strictly. The Cake prefill path chooses among direct, persistent,
            small-BH, and two-stage BT16 schedules from the input shape and
            physical device. ``"small-bh"`` selects the small-BH CuTe DSL KDA
            prefill kernel; ``"auto"`` does not route ``ssm_state_indices``
            calls to it. The SM100-family CuTe DSL kernels (not including
            small-BH) additionally need ``nvidia-cutlass-dsl>=4.7``; below that
            ``"auto"`` uses Cake there and an explicitly selected CuTe backend
            raises :class:`ImportError`.
            ``"cudnn"`` runs cuDNN's fused SM100 linear-attention engine
            through :func:`flashinfer.cudnn.cudnn_recurrent_kda`, and raises
            ``NotImplementedError`` carrying the reason when that engine cannot
            serve the call. Its in-kernel gate has the bounded sigmoid form
            only, so ``use_gate_in_kernel=True`` with ``lower_bound=None``
            raises ``ValueError``. It covers
            ordinary multi-token prefill only: no speculative decode, no
            ``initial_state_source``, no state checkpoints. With a cuDNN frontend
            supporting state pools, ``ssm_state_indices`` reads and updates the
            selected slots of ``initial_state`` in place. ``output_final_state``
            returns that pool, not a gathered per-sequence copy. State-pool calls
            are not automatically selected for cuDNN.
        batch_invariant (bool):
            Keyword-only. ``True`` runs the batch-invariant class ``kda.bf16.c16``
            (``flashinfer.batch_invariant``) in place of the backends: every
            output row and every state at a multiple of 16 tokens is the
            native SM100 / SM103 / SM107 chunked prefill kernel's, so decode row ``p``
            of a request is bit for bit the row a prefill of the whole sequence
            gives at ``p``, whatever the batch, the neighbours or the slot. The
            state is an fp32 pool ``initial_state`` ``[slots, HV, 128, 128]``
            addressed by ``ssm_state_indices`` (``arange`` when omitted) and
            updated in place; a slot holds the state at the sequence's last
            16-token boundary and the class keeps what the open chunk needs
            next to the pool, so a chunked prefill cuts at multiples of 16
            tokens except for its last piece (a prefill discards the slot's
            open rows), and a call with one token per sequence is a decode step
            (one launch of a step kernel that reads nothing back to the host:
            its ``cu_seqlens`` are taken as ``arange(N + 1)`` and its slots as
            unique, unchecked; a sequence whose slot is outside the pool gets
            NaN rows). A slot whose state the caller replaced starts a new
            chunk. A slot recycled after a request shorter than 16 tokens
            still holds that request's open rows and an unchanged state (for
            example zeros written over zeros), which the class cannot see:
            call ``flashinfer.batch_invariant.kda.api.recurrent_kda_batch_invariant_reset(pool, slots)``
            before the new request, or prefill it with more than one token;
            otherwise its decode rows are wrong without an error. The
            guarantee is stated for finite inputs: a non-finite value inside
            a 16-token chunk shows from the chunk's first row in a prefill
            and from its own row in a decode step.
            Without ``initial_state`` the call is stateless (the form of a
            trainer's forward pass): every sequence is whole and runs from the
            zero state, also a sequence of one token, its rows are bit for
            bit the rows the pool calls return for it, no state is kept or
            returned, and ``ssm_state_indices`` and
            ``output_final_state=True`` are refused. The rows carry no
            ``grad_fn``, also when an input requires grad: the class has no
            backward. For a backward that reads the forward's states, the
            stateless call takes ``checkpoint_every_n_tokens=16`` (with
            optional ``state_checkpoints`` and ``checkpoint_cu_starts``) and
            returns ``(output, None, state_checkpoints)``: the state before
            every 16-token chunk of every sequence, bf16 or fp32, in fp32
            bit for bit the pool's state after that many tokens.
            Requires ``backend="auto"``, bf16 activations, head dim 128,
            ``HV == H`` (a multiple of 8, or 1 to 10 or 12), ``A_log`` / ``dt_bias`` with
            ``use_gate_in_kernel``, ``use_qk_l2norm_in_kernel`` and
            ``beta_is_logit``, a finite negative ``lower_bound``; checkpoints
            with a state pool or at another interval,
            ``checkpoint_state_indices``, ``initial_state_source``, ``seq_order``,
            ``prefill_workspace`` and the frozen-verify arguments are not in
            the class. Speculative decode is: ``num_spec_tokens=S`` with
            ``1 + S`` tokens per sequence and one slot per sequence
            (``ssm_state_indices`` ``[N]``; the class keeps the drafts next to
            the pool, so the ``[N, 1 + S]`` checkpoint form is refused) returns
            the rows ``1 + S`` single decode steps give, in one launch of the
            step kernel, and ``num_accepted_tokens`` (int32 ``[N]``, the count
            kept of each slot's previous verify; ``None`` keeps all, where the
            backends read it as checkpoint slot 0) first takes a slot that kept
            fewer back to the state that many decode steps leave; at most 16
            tokens per sequence; see
            ``recurrent_kda_batch_invariant_verify`` and
            ``recurrent_kda_batch_invariant_accept`` in
            ``flashinfer.batch_invariant.kda.api``. Unsupported inputs raise
            :class:`flashinfer.batch_invariant.BatchInvariantUnsupportedError`
            instead of falling back. ``fingerprint("recurrent_kda")`` names the
            class; see ``flashinfer/batch_invariant/README.md``.
        ssm_state_indices_host (Optional[Sequence[int] | torch.Tensor]):
            ``batch_invariant=True`` only, on a state pool: the caller's host
            copy of the slots, one per sequence (a 1-D int32 / int64 CPU
            tensor, or a list or tuple of Python ints). The call checks it on
            the host and runs from it; ``ssm_state_indices`` is then not
            read. With ``batch_invariant=True`` ``cu_seqlens_host`` is taken
            the same way (same types, checked, the call runs from it and
            ``cu_seqlens`` may be omitted) instead of being trusted. A verify,
            a call without ``initial_state`` and a call inside a CUDA graph
            capture read the device tensors: ``cu_seqlens_host`` next to
            ``cu_seqlens`` is ignored there, and ``ssm_state_indices_host``,
            or ``cu_seqlens_host`` alone, is refused.

    Returns:
        Tuple of ``(output, final_state)`` where ``final_state`` is ``None``
        when ``output_final_state=False``. When checkpointing is enabled, a
        triple ``(output, final_state, state_checkpoints)`` is returned. See
        :func:`flashinfer.kda_kernels.recurrent_kda.run_recurrent_kda` for the
        backend implementation.
    """
    if prefill_workspace is not None and not isinstance(
        prefill_workspace, _kda_prefill.RecurrentKDAPrefillWorkspace
    ):
        raise TypeError("prefill_workspace must be a RecurrentKDAPrefillWorkspace")
    if backend not in (
        "auto",
        "cute-dsl",
        "cute-dsl-persistent",
        "tirx",
        "ptx",
        "cake",
        "small-bh",
        "cudnn",
    ):
        raise ValueError(
            "backend must be 'auto', 'cute-dsl', 'cute-dsl-persistent', 'tirx', 'ptx', 'cake', 'small-bh', or 'cudnn', "
            f"got {backend!r}"
        )
    if batch_invariant:
        from .batch_invariant.kda.api import recurrent_kda_batch_invariant

        return recurrent_kda_batch_invariant(
            q,
            k,
            v,
            g,
            beta,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=use_gate_in_kernel,
            lower_bound=lower_bound,
            cu_seqlens=cu_seqlens,
            ssm_state_indices=ssm_state_indices,
            output=output,
            beta_is_logit=beta_is_logit,
            backend=backend,
            num_spec_tokens=num_spec_tokens,
            num_accepted_tokens=num_accepted_tokens,
            state_checkpoints=state_checkpoints,
            checkpoint_cu_starts=checkpoint_cu_starts,
            checkpoint_every_n_tokens=checkpoint_every_n_tokens,
            cu_seqlens_host=cu_seqlens_host,
            ssm_state_indices_host=ssm_state_indices_host,
            refused=dict(
                initial_state_source=initial_state_source,
                initial_state_indices=initial_state_indices,
                seq_order=seq_order,
                prefill_workspace=prefill_workspace,
                checkpoint_state_indices=checkpoint_state_indices,
                disable_state_update=disable_state_update,
                correction_cache=correction_cache,
                kg_cache=kg_cache,
                verify_parents=verify_parents,
            ),
        )
    if ssm_state_indices_host is not None:
        raise ValueError("ssm_state_indices_host requires batch_invariant=True")
    if backend == "cute-dsl-persistent":
        from .kda_prefill_persistent import _run_persistent_kda

        unsupported = [
            name
            for name, requested in (
                ("ssm_state_indices", ssm_state_indices is not None),
                ("num_spec_tokens", num_spec_tokens is not None),
                ("num_accepted_tokens", num_accepted_tokens is not None),
                ("initial_state_source", initial_state_source is not None),
                ("initial_state_indices", initial_state_indices is not None),
                ("seq_order", seq_order is not None),
                ("state_checkpoints", state_checkpoints is not None),
                ("checkpoint_cu_starts", checkpoint_cu_starts is not None),
                ("checkpoint_state_indices", checkpoint_state_indices is not None),
                ("checkpoint_every_n_tokens", checkpoint_every_n_tokens != 0),
                ("disable_state_update", disable_state_update),
                ("correction_cache", correction_cache is not None),
                ("kg_cache", kg_cache is not None),
                ("verify_parents", verify_parents is not None),
            )
            if requested
        ]
        if unsupported:
            raise NotImplementedError(
                "backend='cute-dsl-persistent' does not support "
                + ", ".join(unsupported)
            )
        return _run_persistent_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=use_gate_in_kernel,
            beta_is_logit=beta_is_logit,
            lower_bound=lower_bound,
            cu_seqlens=cu_seqlens,
            output=output,
            prefill_workspace=prefill_workspace,
        )
    if backend == "tirx":
        from .kda_prefill_tirx import _run_tirx_kda

        unsupported = [
            name
            for name, requested in (
                ("ssm_state_indices", ssm_state_indices is not None),
                ("num_spec_tokens", num_spec_tokens is not None),
                ("num_accepted_tokens", num_accepted_tokens is not None),
                ("initial_state_source", initial_state_source is not None),
                ("initial_state_indices", initial_state_indices is not None),
                ("seq_order", seq_order is not None),
                ("state_checkpoints", state_checkpoints is not None),
                ("checkpoint_cu_starts", checkpoint_cu_starts is not None),
                ("checkpoint_state_indices", checkpoint_state_indices is not None),
                ("checkpoint_every_n_tokens", checkpoint_every_n_tokens != 0),
                ("disable_state_update", disable_state_update),
                ("correction_cache", correction_cache is not None),
                ("kg_cache", kg_cache is not None),
                ("verify_parents", verify_parents is not None),
            )
            if requested
        ]
        if unsupported:
            raise NotImplementedError(
                "backend='tirx' does not support " + ", ".join(unsupported)
            )
        return _run_tirx_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=use_gate_in_kernel,
            beta_is_logit=beta_is_logit,
            lower_bound=lower_bound,
            cu_seqlens=cu_seqlens,
            output=output,
            prefill_workspace=prefill_workspace,
        )
    if backend == "ptx":
        from .kda_prefill_ptx import _run_ptx_kda

        unsupported = [
            name
            for name, requested in (
                ("ssm_state_indices", ssm_state_indices is not None),
                ("num_spec_tokens", num_spec_tokens is not None),
                ("num_accepted_tokens", num_accepted_tokens is not None),
                ("initial_state_source", initial_state_source is not None),
                ("initial_state_indices", initial_state_indices is not None),
                ("seq_order", seq_order is not None),
                ("state_checkpoints", state_checkpoints is not None),
                ("checkpoint_cu_starts", checkpoint_cu_starts is not None),
                ("checkpoint_state_indices", checkpoint_state_indices is not None),
                ("checkpoint_every_n_tokens", checkpoint_every_n_tokens != 0),
                ("disable_state_update", disable_state_update),
                ("correction_cache", correction_cache is not None),
                ("kg_cache", kg_cache is not None),
                ("verify_parents", verify_parents is not None),
            )
            if requested
        ]
        if unsupported:
            raise NotImplementedError(
                "backend='ptx' does not support " + ", ".join(unsupported)
            )
        return _run_ptx_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=use_gate_in_kernel,
            beta_is_logit=beta_is_logit,
            lower_bound=lower_bound,
            cu_seqlens=cu_seqlens,
            output=output,
            prefill_workspace=prefill_workspace,
        )
    if backend == "cudnn":
        from .cudnn import cudnn_recurrent_kda

        unsupported = [
            name
            for name, requested in (
                ("num_spec_tokens", num_spec_tokens is not None),
                ("num_accepted_tokens", num_accepted_tokens is not None),
                ("initial_state_source", initial_state_source is not None),
                ("initial_state_indices", initial_state_indices is not None),
                ("seq_order", seq_order is not None),
                ("prefill_workspace", prefill_workspace is not None),
                ("state_checkpoints", state_checkpoints is not None),
                ("checkpoint_cu_starts", checkpoint_cu_starts is not None),
                ("checkpoint_every_n_tokens", checkpoint_every_n_tokens != 0),
                ("checkpoint_state_indices", checkpoint_state_indices is not None),
                ("disable_state_update", disable_state_update),
                ("correction_cache", correction_cache is not None),
                ("kg_cache", kg_cache is not None),
                ("verify_parents", verify_parents is not None),
            )
            if requested
        ]
        if unsupported:
            raise NotImplementedError(
                'recurrent_kda(backend="cudnn") does not support '
                + ", ".join(unsupported)
            )
        if (
            ssm_state_indices is not None
            and not _kda_prefill._is_plain_multi_token_prefill(
                q, cu_seqlens, num_spec_tokens
            )
        ):
            raise NotImplementedError(
                'recurrent_kda(backend="cudnn") state pools require ordinary multi-token prefill'
            )
        return cudnn_recurrent_kda(
            q,
            k,
            v,
            g,
            beta,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=use_gate_in_kernel,
            lower_bound=lower_bound,
            cu_seqlens=cu_seqlens,
            beta_is_logit=beta_is_logit,
            output=output,
            state_indices=ssm_state_indices,
        )
    if checkpoint_state_indices is not None and backend == "cake":
        raise ValueError("checkpoint_state_indices is supported only by CuTe DSL")
    if verify_parents is not None and (
        num_spec_tokens is None
        or disable_state_update
        or backend not in ("auto", "cute-dsl")
    ):
        raise ValueError(
            "verify_parents requires state-updating spec decode "
            "(num_spec_tokens set, disable_state_update=False) "
            "on backend 'auto' or 'cute-dsl'"
        )

    if (correction_cache is not None or kg_cache is not None) and (
        not disable_state_update
    ):
        raise ValueError(
            "correction_cache/kg_cache are speculative-verify caches and "
            "require disable_state_update=True"
        )
    if disable_state_update:
        # Frozen / speculative-verify mode (mirrors GDN's
        # gated_delta_rule_mtp flag): outputs only, no state writes,
        # optional slot-indexed correction/kg caches. Handled ahead of the
        # prefill routing — none of the prefill-only features apply.
        if backend == "small-bh":
            raise ValueError(
                f"backend={backend!r} has no frozen-state kernels; "
                "disable_state_update=True requires the CuTe-DSL backends"
            )
        if (
            seq_order is not None
            or prefill_workspace is not None
            or state_checkpoints is not None
            or checkpoint_cu_starts is not None
            or checkpoint_state_indices is not None
            or checkpoint_every_n_tokens != 0
        ):
            raise ValueError(
                "prefill-only arguments are incompatible with disable_state_update=True"
            )
        return _kda_decode._dispatch_recurrent_kda_decode(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=use_gate_in_kernel,
            lower_bound=lower_bound,
            cu_seqlens=cu_seqlens,
            ssm_state_indices=ssm_state_indices,
            num_spec_tokens=num_spec_tokens,
            num_accepted_tokens=num_accepted_tokens,
            output=output,
            initial_state_source=initial_state_source,
            initial_state_indices=initial_state_indices,
            beta_is_logit=beta_is_logit,
            disable_state_update=disable_state_update,
            correction_cache=correction_cache,
            kg_cache=kg_cache,
            verify_parents=verify_parents,
            backend=backend,
        )

    is_plain_prefill = _kda_prefill._is_plain_multi_token_prefill(
        q, cu_seqlens, num_spec_tokens
    )
    # Backend eligibility below still validates math and tensor metadata.
    auto_prefill = (
        backend == "auto"
        and is_plain_prefill
        and cu_seqlens is not None
        and q.is_contiguous()
        and isinstance(k, torch.Tensor)
        and k.is_contiguous()
        and ssm_state_indices is None
        and initial_state_source is None
        and initial_state_indices is None
        and num_accepted_tokens is None
        and state_checkpoints is None
        and checkpoint_cu_starts is None
        and checkpoint_state_indices is None
        and checkpoint_every_n_tokens == 0
        and (
            initial_state is None
            or (
                isinstance(initial_state, torch.Tensor)
                and initial_state.is_contiguous()
            )
        )
        and isinstance(g, torch.Tensor)
        and g.shape == q.shape
        and isinstance(beta, torch.Tensor)
        and beta.shape == q.shape[:-1]
    )
    cudnn_auto = (
        auto_prefill
        # The substitution runs cuDNN's in-kernel bounded gate only
        # (lower_bound * sigmoid(...)); it has no unbounded softplus form.
        and use_gate_in_kernel
        and lower_bound is not None
        and _prefer_cudnn_kda_prefill(q, initial_state, cu_seqlens)
        and _cudnn_kda_prefill_available()
    )
    original_q, original_k = q, k
    if (
        is_plain_prefill
        and isinstance(k, torch.Tensor)
        and (not q.is_contiguous() or not k.is_contiguous())
    ):
        # Validate original storage before packing can hide an output alias.
        if output is not None:
            _kda_prefill._check_output_does_not_overlap_inputs(
                output,
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=initial_state,
            )
        if backend != "cute-dsl" or not (
            q.ndim == 4 and _kda_prefill._supports_strided_qkv(q)
        ):
            q = q.contiguous()
        if backend != "cute-dsl" or not (
            k.ndim == 4 and _kda_prefill._supports_strided_qkv(k)
        ):
            k = k.contiguous()
    if backend in ("auto", "small-bh"):
        small_bh_available = (
            is_cute_dsl_available()
            if backend == "small-bh" or is_plain_prefill
            else False
        )
        if backend == "small-bh" and not small_bh_available:
            raise ImportError(
                "backend='small-bh' requires the optional CuTe DSL runtime; "
                "install the appropriate FlashInfer CUDA extra"
            )
        eligible = (
            small_bh_available
            and is_plain_prefill
            and checkpoint_state_indices is None
            and _kda_prefill_cute_small_bh._is_kda_prefill_cute_small_bh_eligible(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                A_log=A_log,
                dt_bias=dt_bias,
                initial_state=initial_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                use_gate_in_kernel=use_gate_in_kernel,
                lower_bound=lower_bound,
                cu_seqlens=cu_seqlens,
                seq_order=seq_order,
                ssm_state_indices=ssm_state_indices,
                num_spec_tokens=num_spec_tokens,
                num_accepted_tokens=num_accepted_tokens,
                output=output,
                initial_state_source=initial_state_source,
                initial_state_indices=initial_state_indices,
                beta_is_logit=beta_is_logit,
                state_checkpoints=state_checkpoints,
                checkpoint_cu_starts=checkpoint_cu_starts,
                checkpoint_every_n_tokens=checkpoint_every_n_tokens,
            )
        )
        if backend == "small-bh" and not eligible:
            raise ValueError(
                "backend='small-bh' does not support this recurrent_kda prefill contract"
            )
        use_small_bh = backend == "small-bh"
        if eligible and backend == "auto" and ssm_state_indices is None:
            batch_size = q.shape[0] if cu_seqlens is None else cu_seqlens.numel() - 1
            use_small_bh = (
                2 * batch_size * q.shape[2]
                <= torch.cuda.get_device_properties(q.device).multi_processor_count
            )
        if eligible and use_small_bh:
            assert A_log is not None
            assert dt_bias is not None
            if cudnn_auto:
                result = _try_cudnn_kda_prefill(
                    q=q,
                    k=k,
                    v=v,
                    g=g,
                    beta=beta,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    scale=scale,
                    initial_state=initial_state,
                    output_final_state=output_final_state,
                    lower_bound=lower_bound,
                    cu_seqlens=cu_seqlens,
                    output=output,
                )
                if result is not None:
                    return result
            return _kda_prefill_cute_small_bh._run_kda_prefill_cute_small_bh(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=scale,
                initial_state=initial_state,
                output_final_state=output_final_state,
                lower_bound=lower_bound,
                cu_seqlens=cu_seqlens,
                output=output,
                prefill_workspace=prefill_workspace,
                ssm_state_indices=ssm_state_indices,
            )

    # SM120 is an architecture-specific CuTe DSL implementation. Try it before
    # the SM100-family CuTe DSL path, whose eligibility check rejects SM120.
    sm120_rejection: Optional[str] = None
    if backend in ("auto", "cute-dsl") and checkpoint_state_indices is None:
        sm120_prefill_kwargs = dict(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=initial_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=use_gate_in_kernel,
            lower_bound=lower_bound,
            cu_seqlens=cu_seqlens,
            ssm_state_indices=ssm_state_indices,
            num_spec_tokens=num_spec_tokens,
            num_accepted_tokens=num_accepted_tokens,
            output=output,
            initial_state_source=initial_state_source,
            initial_state_indices=initial_state_indices,
            beta_is_logit=beta_is_logit,
            seq_order=seq_order,
            prefill_workspace=prefill_workspace,
            state_checkpoints=state_checkpoints,
            checkpoint_cu_starts=checkpoint_cu_starts,
            checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        )
        if _kda_prefill._sm120_kda_prefill_is_eligible(**sm120_prefill_kwargs):
            assert A_log is not None
            assert dt_bias is not None
            assert lower_bound is not None
            return _kda_prefill._run_sm120_kda_prefill(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=scale,
                initial_state=initial_state,
                output_final_state=output_final_state,
                lower_bound=lower_bound,
                cu_seqlens=cu_seqlens,
                output=output,
                prefill_workspace=prefill_workspace,
            )
        if (
            backend == "cute-dsl"
            and q.is_cuda
            and get_compute_capability(q.device) == (12, 0)
        ):
            # Recorded, not raised: a decode or any other call this backend does
            # not take must keep falling through exactly as before.  It is used
            # only where the CC 10.0/10.3 block already refuses an explicit
            # request, which on this architecture can only answer with the
            # contract when the reason is known right here.
            sm120_rejection = _kda_prefill._sm120_kda_prefill_rejection_reason(
                **sm120_prefill_kwargs
            )

    flash_kda_eligibility_kwargs = dict(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state=initial_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        lower_bound=lower_bound,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_spec_tokens=num_spec_tokens,
        num_accepted_tokens=num_accepted_tokens,
        output=output,
        initial_state_source=initial_state_source,
        initial_state_indices=initial_state_indices,
        beta_is_logit=beta_is_logit,
        state_checkpoints=state_checkpoints,
        checkpoint_cu_starts=checkpoint_cu_starts,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
    )
    try_cute_dsl_prefill = backend in ("auto", "cute-dsl")
    if try_cute_dsl_prefill and is_plain_prefill:
        cute_dsl_eligible = _kda_prefill_cute._is_cute_dsl_kda_prefill_eligible(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state=initial_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=use_gate_in_kernel,
            lower_bound=lower_bound,
            cu_seqlens=cu_seqlens,
            seq_order=seq_order,
            ssm_state_indices=ssm_state_indices,
            num_spec_tokens=num_spec_tokens,
            num_accepted_tokens=num_accepted_tokens,
            output=output,
            initial_state_source=initial_state_source,
            initial_state_indices=initial_state_indices,
            beta_is_logit=beta_is_logit,
            state_checkpoints=state_checkpoints,
            checkpoint_cu_starts=checkpoint_cu_starts,
            checkpoint_state_indices=checkpoint_state_indices,
            checkpoint_every_n_tokens=checkpoint_every_n_tokens,
            allow_strided_beta=(backend == "cute-dsl"),
        )
        if backend == "cute-dsl" and not cute_dsl_eligible:
            if _kda_prefill_cute._is_cute_dsl_kda_prefill_dsl_too_old(q):
                raise ImportError(
                    "backend='cute-dsl' requires nvidia-cutlass-dsl>=4.7.0 "
                    "(cutlass.experimental); backend='auto' falls back to Cake"
                )
            raise ValueError(
                "backend='cute-dsl' does not support this recurrent_kda "
                "prefill contract"
                if sm120_rejection is None
                else "backend='cute-dsl' selects the SM120 prefill backend on "
                "a CC 12.0 device, and it does not support this call: "
                + sm120_rejection
            )
        if cute_dsl_eligible:
            assert A_log is not None
            assert dt_bias is not None
            assert lower_bound is not None
            if cudnn_auto:
                result = _try_cudnn_kda_prefill(
                    q=q,
                    k=k,
                    v=v,
                    g=g,
                    beta=beta,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    scale=scale,
                    initial_state=initial_state,
                    output_final_state=output_final_state,
                    lower_bound=lower_bound,
                    cu_seqlens=cu_seqlens,
                    output=output,
                )
                if result is not None:
                    return result
            # cuDNN was skipped or declined; select a native fallback.
            native_backend = (
                _select_kda_prefill_backend(
                    q, initial_state, cu_seqlens, allow_cudnn=False
                )
                if auto_prefill
                and seq_order is None
                and correction_cache is None
                and kg_cache is None
                else None
            )
            if native_backend == "cake" and not (
                _kda_prefill._flash_kda_prefill_is_eligible(
                    **flash_kda_eligibility_kwargs
                )
            ):
                # Cake does not read every layout CuTe DSL does (for example a
                # token-strided V), so keep the eligible CuTe DSL launch.
                native_backend = None
            if (
                native_backend == "cute-dsl-persistent"
                and -5.0 <= float(lower_bound) < 0.0
                and q.shape[2]
                <= torch.cuda.get_device_properties(q.device).multi_processor_count
                and all(
                    tensor.data_ptr() % 16 == 0
                    for tensor in (q, k, v, g, beta, A_log, dt_bias)
                )
                and (beta.shape[1] == 1 or beta.stride(1) % 8 == 0)
                and initial_state.data_ptr() % 32 == 0
                and (output is None or output.data_ptr() % 16 == 0)
            ):
                # One sequence with H <= SM count cannot need inter-CTA handoffs.
                from .kda_prefill_persistent import _run_persistent_kda

                return _run_persistent_kda(
                    q=q,
                    k=k,
                    v=v,
                    g=g,
                    beta=beta,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    scale=scale,
                    initial_state=initial_state,
                    output_final_state=output_final_state,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    use_gate_in_kernel=use_gate_in_kernel,
                    beta_is_logit=beta_is_logit,
                    lower_bound=lower_bound,
                    cu_seqlens=cu_seqlens,
                    output=output,
                    prefill_workspace=prefill_workspace,
                )
            if native_backend != "cake":
                return _kda_prefill_cute._run_cute_dsl_kda_prefill(
                    q=q,
                    k=k,
                    v=v,
                    g=g,
                    beta=beta,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    scale=scale,
                    initial_state=initial_state,
                    output_final_state=output_final_state,
                    lower_bound=lower_bound,
                    cu_seqlens=cu_seqlens,
                    seq_order=seq_order,
                    output=output,
                    prefill_workspace=prefill_workspace,
                    state_indices=ssm_state_indices,
                    state_checkpoints=state_checkpoints,
                    checkpoint_cu_starts=checkpoint_cu_starts,
                    checkpoint_state_indices=checkpoint_state_indices,
                    checkpoint_every_n_tokens=checkpoint_every_n_tokens,
                )

    use_flash_kda_prefill = (
        not (
            isinstance(initial_state, torch.Tensor)
            and initial_state.dtype in (torch.float32, torch.float16)
            and (
                checkpoint_every_n_tokens != 0
                or state_checkpoints is not None
                or checkpoint_cu_starts is not None
            )
        )
        and backend != "cute-dsl"
        and checkpoint_state_indices is None
        and _kda_prefill._flash_kda_prefill_is_eligible(**flash_kda_eligibility_kwargs)
    )
    if (
        backend in ("auto", "cake")
        and is_plain_prefill
        and isinstance(initial_state, torch.Tensor)
        and initial_state.dtype in (torch.float32, torch.float16)
        and (
            checkpoint_every_n_tokens != 0
            or state_checkpoints is not None
            or checkpoint_cu_starts is not None
        )
    ):
        raise ValueError(
            "FP32/FP16 state checkpoints are not supported by Cake prefill"
        )
    if use_flash_kda_prefill:
        assert A_log is not None
        assert dt_bias is not None
        return _kda_prefill._run_flash_kda_prefill(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            lower_bound=lower_bound,
            cu_seqlens=cu_seqlens,
            output=output,
            seq_order=seq_order,
            prefill_workspace=prefill_workspace,
            state_indices=ssm_state_indices,
            state_checkpoints=state_checkpoints,
            checkpoint_cu_starts=checkpoint_cu_starts,
            checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        )

    if backend == "cake" and is_plain_prefill:
        raise ValueError(
            "backend='cake' does not support this recurrent_kda prefill contract"
        )

    if (
        checkpoint_every_n_tokens != 0
        or state_checkpoints is not None
        or checkpoint_cu_starts is not None
        or checkpoint_state_indices is not None
    ):
        raise ValueError(
            "state checkpoints are supported only by eligible frozen "
            "SM100/SM103 recurrent_kda prefill"
        )

    if prefill_workspace is not None:
        raise ValueError(
            "prefill_workspace is only supported by eligible ordinary "
            "multi-token prefill backends"
        )
    if seq_order is not None:
        raise ValueError(
            "seq_order is only supported by eligible packed ordinary "
            "SM100-family prefill"
        )
    # An explicit small-BH request either returned or raised in prefill dispatch.
    assert backend != "small-bh"
    if is_plain_prefill:
        # The decode kernels advance one token per sequence, so a packed
        # multi-token call would return wrong outputs instead of failing.
        raise ValueError(
            f"backend={backend!r} found no prefill backend for this "
            "recurrent_kda multi-token prefill contract "
            f"(initial_state dtype {getattr(initial_state, 'dtype', None)}, "
            f"lower_bound={lower_bound!r}, "
            f"use_gate_in_kernel={use_gate_in_kernel}, "
            f"beta_is_logit={beta_is_logit}, "
            f"use_qk_l2norm_in_kernel={use_qk_l2norm_in_kernel})"
        )
    return _kda_decode._dispatch_recurrent_kda_decode(
        q=original_q,
        k=original_k,
        v=v,
        g=g,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        lower_bound=lower_bound,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=ssm_state_indices,
        num_spec_tokens=num_spec_tokens,
        num_accepted_tokens=num_accepted_tokens,
        output=output,
        initial_state_source=initial_state_source,
        initial_state_indices=initial_state_indices,
        beta_is_logit=beta_is_logit,
        disable_state_update=disable_state_update,
        correction_cache=correction_cache,
        kg_cache=kg_cache,
        verify_parents=verify_parents,
        backend=backend,
    )


class RecurrentKDAPrefillWrapper:
    """Plan-and-run wrapper for packed recurrent-KDA prefill.

    .. warning::
        ``RecurrentKDAPrefillWrapper`` is experimental: it provides no
        compatibility guarantees and may change or be removed without
        deprecation.  It has not appeared in a release; the plan-and-run shape
        is expected to change as the ``recurrent_kda`` surface is unified.  See
        `#5069 <https://github.com/flashinfer-ai/flashinfer/issues/5069>`_ for
        the graduation plan and
        `#4936 <https://github.com/flashinfer-ai/flashinfer/issues/4936>`_ for
        the wider unification audit.  Calling ``plan`` or ``run`` is the opt-in
        and needs no environment variable; the planning implementation lives in
        ``flashinfer.experimental.kda_prefill_wrapper``.

    Compute capability 10.0 and 10.3 only.  ``run`` forces ``backend="cute-dsl"``
    and always passes the ``seq_order`` it planned, and the CC 12.0 backend
    supports neither, so a CC 12.0 caller should use
    :func:`flashinfer.kda.recurrent_kda` directly.

    ``plan`` runs outside CUDA Graph capture and copies ``cu_seqlens`` into a
    fixed-address device buffer without reading its values on the host. ``run``
    generates the stable descending-length sequence order and cumulative chunk
    prefix on the GPU before the recurrent kernels consume them.

    The number of sequences and packed token tensor extent are fixed after the
    first warmup run so device buffer addresses, workspace capacity, and launch
    geometry remain valid across CUDA Graph replays. Call ``plan`` again before
    replay to update individual lengths in place.

    This wrapper is specific to the CuTe DSL backend and intentionally uses
    its non-persistent schedule. One wrapper instance is a single-writer
    resource: do not call ``plan`` concurrently with ``run`` or while a kernel
    launched by ``run`` may still be reading the wrapper's planned buffers.
    """

    #: Mechanical identification: the decorators only mark ``plan`` and ``run``.
    is_experimental = True

    def __init__(
        self,
        device: torch.device | str,
    ) -> None:
        from .experimental.kda_prefill_wrapper import RecurrentKDAPrefillPlanner

        self._impl = RecurrentKDAPrefillPlanner(device)
        self.device = self._impl.device

    @flashinfer_experimental_api(feature="recurrent KDA packed prefill wrapper")
    def plan(
        self,
        cu_seqlens: torch.Tensor,
        *,
        non_blocking: bool = True,
    ) -> None:
        """Plan a packed prefill sequence order outside CUDA Graph capture.

        ``cu_seqlens`` may reside on CPU or on this wrapper's CUDA device and
        may use int32 or int64 storage. Its values are copied into a stable
        int64 CUDA buffer; GPU metadata generation during ``run`` handles
        repeated offsets for zero-length sequences.
        """

        self._impl.plan(cu_seqlens, non_blocking=non_blocking)

    @flashinfer_experimental_api(feature="recurrent KDA packed prefill wrapper")
    def run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A_log: Optional[torch.Tensor] = None,
        dt_bias: Optional[torch.Tensor] = None,
        scale: Optional[float] = None,
        initial_state: Optional[torch.Tensor] = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = True,
        use_gate_in_kernel: bool = False,
        lower_bound: Optional[float] = None,
        output: Optional[torch.Tensor] = None,
        beta_is_logit: bool = False,
        state_checkpoints: Optional[torch.Tensor] = None,
        checkpoint_cu_starts: Optional[torch.Tensor] = None,
        checkpoint_every_n_tokens: int = 0,
        checkpoint_state_indices: Optional[torch.Tensor] = None,
        ssm_state_indices: Optional[torch.Tensor] = None,
    ) -> (
        tuple[torch.Tensor, Optional[torch.Tensor]]
        | tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]
    ):
        """Run packed recurrent-KDA prefill using the most recent plan."""

        return self._impl.run(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=use_gate_in_kernel,
            lower_bound=lower_bound,
            output=output,
            beta_is_logit=beta_is_logit,
            state_checkpoints=state_checkpoints,
            checkpoint_cu_starts=checkpoint_cu_starts,
            checkpoint_state_indices=checkpoint_state_indices,
            checkpoint_every_n_tokens=checkpoint_every_n_tokens,
            ssm_state_indices=ssm_state_indices,
        )
