"""
Copyright (c) 2026 by FlashInfer team.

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

from typing import Literal, Optional, Tuple, Union, get_args

import torch

from .api_logging import flashinfer_api
from .gdp_checkpoint import validate_checkpoint_interval
from .trace.templates.gdp import gdp_prefill_trace

GDPPrefillBackend = Literal["auto", "cake", "cudnn"]
GDP_PREFILL_BACKENDS = get_args(GDPPrefillBackend)

_CU_SEQLENS_DTYPES = (torch.int32, torch.int64)
_CAKE_AUTO_CAPABILITIES = ((10, 0), (10, 3))
_CAKE_AUTO_NUM_HOUSEHOLDER = 3
_CAKE_AUTO_HEAD_SIZE_K = 128
_CAKE_AUTO_HEAD_SIZE_V = 64
_CAKE_AUTO_STATE_ELEMENTS = _CAKE_AUTO_HEAD_SIZE_V * _CAKE_AUTO_HEAD_SIZE_K
_CAKE_AUTO_STATE_STRIDE_ELEMENTS = 4
_CAKE_AUTO_GATE_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_CAKE_AUTO_BETA_DTYPES = (torch.float32, torch.bfloat16)
_CAKE_AUTO_STATE_DTYPES = (torch.float32, torch.bfloat16)


def _validate_backend(backend: str) -> None:
    if backend not in GDP_PREFILL_BACKENDS:
        raise ValueError(
            f"backend must be one of {GDP_PREFILL_BACKENDS}, got {backend!r}"
        )


def _is_writable_in_place(tensor: torch.Tensor) -> bool:
    if torch.is_grad_enabled() and tensor.requires_grad:
        return False
    if torch.is_inference(tensor) and not torch.is_inference_mode_enabled():
        return False
    return True


def _is_cake_pool_layout(tensor: torch.Tensor, heads: int, dtype: torch.dtype) -> bool:
    strides = tensor.stride()
    dense_rows = (
        strides[3] == 1
        and strides[2] == _CAKE_AUTO_HEAD_SIZE_K
        and (heads == 1 or strides[1] == _CAKE_AUTO_STATE_ELEMENTS)
    )
    slot_stride = tensor.shape[0] <= 1 or (
        strides[0] % _CAKE_AUTO_STATE_STRIDE_ELEMENTS == 0
        and strides[0] >= heads * _CAKE_AUTO_STATE_ELEMENTS
    )
    alignment = 16 if dtype == torch.float32 else 8
    return dense_rows and slot_stride and tensor.data_ptr() % alignment == 0


def _pool_span_overlaps(a: torch.Tensor, b: torch.Tensor, heads: int) -> bool:
    if a.shape == b.shape and a.data_ptr() == b.data_ptr() and a.stride() == b.stride():
        return False

    def byte_span(pool: torch.Tensor) -> Tuple[int, int]:
        begin = pool.data_ptr()
        elements = (pool.shape[0] - 1) * pool.stride(0) + (
            heads * _CAKE_AUTO_STATE_ELEMENTS
        )
        return begin, begin + elements * pool.element_size()

    a_begin, a_end = byte_span(a)
    b_begin, b_end = byte_span(b)
    return a_begin < b_end and b_begin < a_end


def _is_cake_gdp_prefill_auto_eligible(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: Optional[torch.Tensor],
    beta: Optional[torch.Tensor],
    num_householder: int,
    scale: Optional[float],
    initial_state: Optional[torch.Tensor],
    output_final_state: bool,
    cu_seqlens: torch.Tensor,
    output: Optional[torch.Tensor],
    output_state: Optional[torch.Tensor],
    state_indices: Optional[torch.Tensor],
    cu_seqlens_cpu: Optional[torch.Tensor],
    checkpoint_every_n_tokens: int = 0,
    *,
    explicit_cake: bool = False,
) -> bool:
    """Whether ``backend="auto"`` routes this call to the SM100 / SM103 Cake GDP prefill.

    Requires ``cu_seqlens_cpu`` so automatic dispatch never issues a hidden
    device-to-host synchronization and keeps eager warm-up and CUDA graph
    capture on the same backend.
    """
    if cu_seqlens_cpu is None:
        return False
    if (
        isinstance(num_householder, bool)
        or int(num_householder) != _CAKE_AUTO_NUM_HOUSEHOLDER
    ):
        return False
    if not isinstance(q, torch.Tensor) or q.ndim != 3 or q.device.type != "cuda":
        return False
    if (
        q.dtype != torch.bfloat16
        or q.shape[2] != _CAKE_AUTO_HEAD_SIZE_K
        or q.shape[1] < 1
    ):
        return False
    device = q.device
    capability = tuple(torch.cuda.get_device_capability(device))
    if capability not in _CAKE_AUTO_CAPABILITIES and not (
        explicit_cake and capability == (10, 7)
    ):
        return False

    T, H = int(q.shape[0]), int(q.shape[1])
    expanded = T * _CAKE_AUTO_NUM_HOUSEHOLDER
    if (
        not isinstance(k, torch.Tensor)
        or k.device != device
        or k.dtype != torch.bfloat16
        or k.shape != (expanded, H, _CAKE_AUTO_HEAD_SIZE_K)
    ):
        return False
    if (
        not isinstance(v, torch.Tensor)
        or v.device != device
        or v.dtype != torch.bfloat16
        or v.shape != (expanded, H, _CAKE_AUTO_HEAD_SIZE_V)
    ):
        return False
    if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 1 or cu_seqlens.device != device:
        return False
    N = int(cu_seqlens.numel()) - 1
    if (
        not isinstance(cu_seqlens_cpu, torch.Tensor)
        or cu_seqlens_cpu.device.type != "cpu"
        or cu_seqlens_cpu.ndim != 1
        or cu_seqlens_cpu.dtype not in _CU_SEQLENS_DTYPES
        or cu_seqlens_cpu.numel() != N + 1
    ):
        return False
    if scale is not None and (
        isinstance(scale, bool) or not isinstance(scale, (int, float))
    ):
        return False

    if g is None and beta is None and N > 0 and T > 0:
        return False
    if g is not None and (
        not isinstance(g, torch.Tensor)
        or g.device != device
        or g.dtype not in _CAKE_AUTO_GATE_DTYPES
        or g.shape != (T, H)
    ):
        return False
    if beta is not None and (
        not isinstance(beta, torch.Tensor)
        or beta.device != device
        or beta.dtype not in _CAKE_AUTO_BETA_DTYPES
        or beta.shape != (expanded, H)
    ):
        return False
    if output is not None and (
        not isinstance(output, torch.Tensor)
        or output.device != device
        or output.dtype != torch.bfloat16
        or output.shape != (T, H, _CAKE_AUTO_HEAD_SIZE_V)
        or not _is_writable_in_place(output)
    ):
        return False

    stored = output_state if output_final_state else None
    if isinstance(checkpoint_every_n_tokens, int) and checkpoint_every_n_tokens:
        if state_indices is not None or any(
            t is not None
            and (not isinstance(t, torch.Tensor) or t.dtype != torch.float32)
            for t in (initial_state, stored)
        ):
            return False
    pool_mode = state_indices is not None
    if pool_mode:
        if (
            not isinstance(state_indices, torch.Tensor)
            or state_indices.device != device
            or state_indices.ndim != 1
            or state_indices.shape != (N,)
            or state_indices.dtype not in _CU_SEQLENS_DTYPES
        ):
            return False
        if output_final_state and stored is None:
            return False
        for tensor in (initial_state, stored):
            if tensor is None:
                continue
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.device != device
                or tensor.ndim != 4
                or tensor.shape[0] < 1
                or tensor.shape[1:]
                != (H, _CAKE_AUTO_HEAD_SIZE_V, _CAKE_AUTO_HEAD_SIZE_K)
                or tensor.dtype not in _CAKE_AUTO_STATE_DTYPES
                or not _is_cake_pool_layout(tensor, H, tensor.dtype)
            ):
                return False
        if initial_state is not None and stored is not None:
            if initial_state.dtype != stored.dtype or _pool_span_overlaps(
                initial_state, stored, H
            ):
                return False
        if stored is not None and not _is_writable_in_place(stored):
            return False
        state_dtype = (
            stored.dtype
            if stored is not None
            else (initial_state.dtype if initial_state is not None else torch.float32)
        )
    else:
        for tensor in (initial_state, stored):
            if tensor is None:
                continue
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.device != device
                or tensor.dtype not in _CAKE_AUTO_STATE_DTYPES
                or tensor.shape
                != (N, H, _CAKE_AUTO_HEAD_SIZE_V, _CAKE_AUTO_HEAD_SIZE_K)
            ):
                return False
        if (
            initial_state is not None
            and stored is not None
            and initial_state.dtype != stored.dtype
        ):
            return False
        # Preserve cuDNN's return dtype when a dense bfloat16 initial_state has
        # no explicit output_state (cuDNN allocates bfloat16, Cake allocates float32).
        if (
            initial_state is not None
            and initial_state.dtype == torch.bfloat16
            and output_final_state
            and stored is None
        ):
            return False
        if stored is not None:
            if not _is_writable_in_place(stored):
                return False
            if stored.dtype == torch.float32:
                if not stored.is_contiguous():
                    return False
            elif not _is_cake_pool_layout(stored, H, stored.dtype):
                return False
        state_dtype = (
            stored.dtype
            if stored is not None
            else (initial_state.dtype if initial_state is not None else torch.float32)
        )

    from .cake_gdp_backend import cake_jit as _cake_loader
    from .cake_gdp_backend import is_cake_gdp_prefill_supported

    if not is_cake_gdp_prefill_supported(device, _CAKE_AUTO_NUM_HOUSEHOLDER):
        return False
    arch = _cake_loader.arch_for_capability(capability)
    if arch is None:
        return False
    state_key = _cake_loader.PREFILL_STATE_DTYPES[state_dtype]
    use_pool_program = pool_mode or state_dtype != torch.float32
    return (state_key, use_pool_program) in _cake_loader.v6_state_forms(arch)


@flashinfer_api
def plan_gdp_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    num_householder: int,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    output: Optional[torch.Tensor] = None,
    *,
    cu_seqlens_cpu: Optional[torch.Tensor] = None,
    checkpoint_every_n_tokens: int = 0,
    backend: GDPPrefillBackend = "auto",
):
    """Plan dense GDP with normalized q/k, default scale and final state output.

    With backend="auto", use the same backend selection as
    chunk_gated_delta_product. Cake requires matching CPU offsets.
    Both backends return a callable. With checkpointing disabled, call
    replay(q, k, v, g, beta, initial_state, cu_seqlens, output).
    With checkpointing enabled, append the checkpoints tensor after output.
    Pass output=None for allocation when planned with the default layout.

    Replay returns (output, final_state). The interval counts Householder
    updates. Re-plan if sequence boundaries change, even for the same shape.
    cuDNN records compatible launches on first use and otherwise reuses
    the execution graph. Warm up before CUDA graph capture.
    Replay is unchecked. The caller must preserve device, shapes, strides,
    dtypes and alignment, and supply writable, disjoint output buffers.
    For checkpoints, pass a contiguous FP32 buffer of shape
    (max(1, T * num_householder // interval), H, V, K). Without checkpoints,
    omit the buffer. No tensor or stream workspace is retained.
    """
    _validate_backend(backend)
    if cu_seqlens.dtype not in _CU_SEQLENS_DTYPES:
        raise ValueError("GDP replay requires int32 or int64 sequence offsets")
    if initial_state is None or g is None or beta is None:
        raise ValueError("GDP replay requires an initial state and both gates")
    validate_checkpoint_interval(checkpoint_every_n_tokens)
    if backend == "cudnn" or not _is_cake_gdp_prefill_auto_eligible(
        q,
        k,
        v,
        g,
        beta,
        num_householder,
        scale=None,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        output=output,
        output_state=None,
        state_indices=None,
        cu_seqlens_cpu=cu_seqlens_cpu,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        explicit_cake=backend == "cake",
    ):
        if backend == "cake":
            raise ValueError(
                "Cake replay requires supported dense inputs and CPU sequence offsets"
            )
        from .cudnn.linear_attention import _plan_cudnn_gdp_prefill

        return _plan_cudnn_gdp_prefill(
            q,
            k,
            v,
            g,
            beta,
            num_householder,
            initial_state,
            cu_seqlens,
            output,
            checkpoint_every_n_tokens,
        )
    from .cake_gdp_backend import _plan_cake_gdp_prefill

    return _plan_cake_gdp_prefill(
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        cu_seqlens,
        num_householder,
        cu_seqlens_cpu,
        checkpoint_every_n_tokens,
    )


@flashinfer_api(trace=gdp_prefill_trace)
def chunk_gated_delta_product(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: Optional[torch.Tensor] = None,
    beta: Optional[torch.Tensor] = None,
    num_householder: int = 1,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    cu_seqlens: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = False,
    output: Optional[torch.Tensor] = None,
    output_state: Optional[torch.Tensor] = None,
    *,
    backend: GDPPrefillBackend = "auto",
    state_indices: Optional[torch.Tensor] = None,
    cu_seqlens_cpu: Optional[torch.Tensor] = None,
    output_state_indices: Optional[torch.Tensor] = None,
    rand_seed: Optional[torch.Tensor] = None,
    philox_rounds: int = 10,
    state_checkpoints: Optional[torch.Tensor] = None,
    checkpoint_every_n_tokens: int = 0,
    checkpoint_after_block: bool = False,
    checkpoint_dtype: Optional[torch.dtype] = None,
) -> Union[
    torch.Tensor,
    Tuple[torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor],
]:
    r"""Chunked Gated DeltaProduct (GDP) attention for prefill.

    GDP generalizes :func:`flashinfer.chunk_gated_delta_rule` from one
    beta-gated Householder update per token to ``n = num_householder`` of
    them, with one per-head scalar decay per token: the decay acts before the
    token's updates and the readout follows the last one. Per real token, with
    sub-token rows ``t*n .. t*n + n - 1`` of ``k`` / ``v`` / ``beta``,

    .. math::

        S &\mathrel{*}= \alpha_t \\
        v^{new}_{t,j} &= \beta_{t,j} (v_{t,j} - S k_{t,j}),
            \quad S \mathrel{+}= v^{new}_{t,j} \otimes k_{t,j},
            \quad j = 0 \ldots n - 1 \\
        o_t &= \mathrm{scale} \cdot S q_t

    ``num_householder == 1`` is exactly
    :func:`flashinfer.chunk_gated_delta_rule`.

    Only varlen (packed / THD) input is accepted, matching
    :func:`flashinfer.chunk_gated_delta_rule`: pass ``cu_seqlens`` over the
    real tokens and lay the tokens of all sequences end to end.

    Parameters
    ----------
    q : torch.Tensor
        ``[total_seq_len, num_q_heads, head_size]``, float16 or bfloat16, at
        real-token rows.  Strides are honored, so only the innermost dimension
        has to be contiguous.
    k, v : torch.Tensor
        ``[total_seq_len * num_householder, num_k_heads / num_v_heads,
        head_size]``, float16 or bfloat16, on the expanded sub-token timeline:
        the ``n`` Householder updates of token ``t`` occupy rows
        ``t*n .. t*n + n - 1``.  ``num_k_heads`` must equal ``num_q_heads`` or
        ``num_v_heads``.
    g : torch.Tensor, optional
        Per-head forget gate in linear space (``alpha``, elementwise in
        ``(0, 1]``), shape ``[total_seq_len, num_sab_heads]`` at real-token
        rows, at float32, bfloat16 or float16.  All-ones (no decay) when
        ``None``.
    beta : torch.Tensor, optional
        Per-head, per-Householder update gate ``[total_seq_len *
        num_householder, num_sab_heads]``, post-sigmoid, in float32 or
        ``q.dtype``.  All-ones when ``None``.
    num_householder : int
        Householder updates per token (``n >= 1``).
    scale : float, optional
        Query scale; ``1 / sqrt(head_size)`` when ``None`` or ``0.0``, matching
        :func:`flashinfer.chunk_gated_delta_rule`.
    initial_state : torch.Tensor, optional
        Incoming recurrent state ``[num_seqs, num_sab_heads, head_size,
        head_size]``, V-major (``[..., V, K]``), float32 or bfloat16 (also
        float16 on the Cake backend).  A zero state when ``None``.
    output_final_state : bool
        Return the outgoing recurrent state alongside the output.
    cu_seqlens : torch.Tensor
        Cumulative real-token sequence lengths ``[num_seqs + 1]``, int32 or
        int64.  Required.
    use_qk_l2norm_in_kernel : bool
        Fuse the q/k L2 normalization into the kernel instead of expecting
        pre-normalized inputs.
    output : torch.Tensor, optional
        Pre-allocated output ``[total_seq_len, num_o_heads, head_size]`` at
        real-token rows, written in place.  Allocated internally when ``None``.
    output_state : torch.Tensor, optional
        Pre-allocated final-state buffer, written in place.  Allocated
        internally when ``None`` and ``output_final_state`` is set, except
        with ``state_indices`` or a Cake float16 ``initial_state``, which
        require an explicit buffer (float16 for a float16 state). It must
        not alias ``initial_state`` without ``state_indices``; the kernel splits one sequence across
        CTAs, so the CTA reading the incoming state would race the one writing
        the outgoing state.  Its dtype is the state dtype of the call: when
        ``initial_state`` is given too, both share it, except that a bfloat16
        ``initial_state`` with a float32 ``output_state`` is accepted and converted
        only with ``backend="cake"`` and without ``state_indices``. Indexed input
        and output pools must have matching dtypes.
        Cake allocates the final state as float32. cuDNN uses the dtype of
        ``initial_state`` if provided, otherwise float32.
    backend : Literal["auto", "cudnn", "cake"], optional
        ``"auto"`` (default) selects the Cake backend on SM100 (B200 / GB200)
        and SM103 (B300 / GB300) when ``cu_seqlens_cpu`` is provided and the
        call matches Cake's qualified Blackwell contract: ``num_householder ==
        3``, bfloat16 ``q`` / ``k`` / ``v`` / ``output`` with ``head_size ==
        128``, 64-wide ``v`` / state rows, one head count for q, k and v, not
        both ``g`` and ``beta`` omitted on a non-empty batch, and a matching
        float32 or bfloat16 state (dense per-sequence tensors or a
        ``state_indices`` pool; a dense bfloat16 ``initial_state`` with
        ``output_final_state=True`` and ``output_state=None`` stays on cuDNN to
        preserve its bfloat16 return dtype), with or without
        ``use_qk_l2norm_in_kernel``. With checkpoints, auto selection of
        Cake requires dense FP32 state. All other ``"auto"`` calls (including
        calls without ``cu_seqlens_cpu``) and ``"cudnn"`` run cuDNN's fused
        SM100 linear-attention engine through
        :func:`flashinfer.cudnn.cudnn_chunk_gated_delta_product`.  ``"cake"``
        runs the Cake GDP prefill kernel
        (:func:`flashinfer.cake_gdp_backend.cake_chunk_gated_delta_product`):
        ``head_size == 128`` with a 64-wide value / state row, one head count
        for q, k and v, ``num_householder`` in 1..4 on an SM90 (H100 / H200)
        device and 3 on SM100, SM103 or SM107. SM107 requires explicit
        ``backend="cake"`` selection. The state is float32, bfloat16 or
        float16, one dtype for the initial and the output state (the
        bfloat16-to-float32 conversion above aside): a bfloat16 / float16
        state is read widened exactly and its final value rounded once when
        it is stored, to nearest even, or stochastically with ``rand_seed``.
        On SM100 / SM103 / SM107 pools and dense bfloat16 / float16 state tensors
        may pad the slot stride (see
        ``state_indices``), a dense float32 ``output_state`` must be
        contiguous (a padded dense float32 ``initial_state`` is copied once).
        On SM90 a float32 call without ``output_state_indices`` takes
        contiguous float32 tensors; a bfloat16 / float16 state or
        ``output_state_indices`` runs the pool programs with write slots,
        whose state tensors follow the SM100 / SM103 / SM107 rules above. Selected
        dense FP32 calls probe the input gates on the GPU and choose between
        two programs on each replay. The split programs use a workspace and an item-table upload
        (from pinned host memory into a cached device buffer, so the call
        captures into a CUDA graph when ``cu_seqlens_cpu`` is given).  On
        SM100 / SM103 / SM107 one launch serves a mixed batch: the plan (the cuts of
        the long sequences and the build) is chosen per batch by a modeled
        launch time, and the short sequences run on the least-loaded CTAs
        after the long ones.  On SM90 one launch serves a mixed batch too: a long
        sequence that fills the SMs (when that is the lighter launch) is cut
        into one slot per SM, each piece after a cut starting from a zero
        state a warm-up before it (a cut whose gates do not decay by
        2^-14.43 within the warm-up is run through), and the short sequences
        run in the same launch; any other batch runs one kernel body chosen
        by a modeled kernel time.  The results agree with any other batch
        composition within rounding and the dropped warm-up decay.  With
        ``cu_seqlens_cpu`` given, no device-to-host synchronization is issued
        (the split rule reads the host copy); without it the sequence offsets
        are copied to the host once.  On SM90 ``g=None`` runs the kernel's
        unit-gate program and ``beta=None`` the unit-beta program, from a zero
        state (on SM100 / SM103 / SM107 unit tensors are filled in); ``g=None``
        together with ``beta=None``, on SM90 a unit-gate / unit-beta call with
        a float32 ``initial_state`` or a float32 ``state_indices`` pool and no
        ``output_state_indices`` (the pool programs fill unit tensors in),
        and a device without an exported route raise ``ValueError`` naming
        what is exported.  Only ``backend="cake"`` takes ``output_state_indices`` and
        ``rand_seed``; the other backends raise ``ValueError`` when they are
        given.
    cu_seqlens_cpu : torch.Tensor, optional
        The host copy of ``cu_seqlens`` (a CPU int32 / int64 1-D tensor of ``N +
        1`` entries, as vLLM keeps ``query_start_loc_cpu``).  The Cake backend
        reads the sequence lengths on the host for the kernel's split rule of
        record (a long sequence is cut into items for the gate-saturation split
        program; a batch the rule leaves whole runs the exact program; the two
        agree bitwise).  When it is None the Cake backend reads
        ``cu_seqlens.cpu()``: one device-to-host synchronization, which CUDA
        Graph capture does not allow, so a graph-captured caller passes it.  It
        is checked for device, rank, length and dtype, never compared with
        ``cu_seqlens`` value by value.  The cuDNN backends accept and ignore it.
        The Cake backend plans the launch from these host lengths, so a CUDA
        graph it captures is valid only for the batch it captured (the
        sequence offsets, ``N`` and ``T``): a batch with other lengths needs a
        new capture or an eager call.  On SM100 / SM103 / SM107 the kernel compares the
        planned offsets with ``cu_seqlens`` on the device; a replay over changed
        offsets computes nothing and writes NaN to ``output[0, 0, :2]`` (and to
        ``output_state[0, 0, 0, 0]`` when a dense float32 final state is
        stored; a pool or a bfloat16 / float16 state gets no marker, so the
        state is left as it was), so the failure is visible.  On SM90 the
        split program has the same check; the other SM90 programs have none,
        and the result of their replay over changed offsets is unspecified.
        The cuDNN backends read the lengths on the device and accept such a
        replay.

    state_indices : torch.Tensor, optional
        Contiguous int32 ``[num_seqs]`` slots in ``initial_state`` and
        ``output_state`` pools, requiring cuDNN frontend 1.31+. Pools have
        shape ``[N_pool, H, V, K]``, dense inner rows, and a 16-byte aligned
        slot stride. Slot values must be unique and in range.
        When ``output_final_state=True``, an explicit output pool is required;
        it may be the identical input view or disjoint memory. The returned
        state is the whole output pool, with unselected slots unchanged.
        When false, neither pool is modified. Values are not read on the CPU.
        The Cake backend also takes int64 slots (converted once; an entry
        outside the int32 range counts as a slot outside the pool) and slots
        outside the pool.  On SM100 / SM103 / SM107 its pools are float32, bfloat16 or
        float16 and may pad the slot stride (a multiple of 4 elements, rows
        dense); the read slot is checked against ``initial_state`` and the
        write slot against ``output_state``: a read slot outside
        ``initial_state`` (such as -1) starts that sequence from a zero state,
        and a write slot outside ``output_state`` stores nothing.  On SM90 a
        float32 pool without ``output_state_indices`` is contiguous, and a
        slot outside either pool starts that sequence from a zero state and
        stores nothing; bfloat16 / float16 pools, or ``output_state_indices``,
        follow the SM100 / SM103 / SM107 rules.
    output_state_indices : torch.Tensor, optional
        ``backend="cake"`` only: int32 / int64
        ``[num_seqs]`` slots of ``output_state`` the final states are written
        to (a slot outside the pool, such as -1, stores nothing).
        ``state_indices`` stays the read slots.  Defaults to
        ``state_indices``; requires it.  A write slot must not be another
        sequence's read or write slot (not checked).
    rand_seed : torch.Tensor, optional
        ``backend="cake"`` with a bfloat16 / float16 state only: a
        one-element int64 tensor on the state's device, read by the kernel at
        each launch (so a captured graph rounds with the seed it holds at
        replay).  With it, the final state is rounded stochastically: each
        element takes 16 (bfloat16) or 13 (float16) random bits of a
        Philox-4x32 draw keyed by the seed, through the hardware ``cvt.rs``
        instruction on SM100 / SM103 / SM107 and a software form of it on SM90, which
        has no ``cvt.rs``.  One draw covers columns ``k .. k+3`` and
        ``k+64 .. k+67`` (``k`` a multiple of 4 below 64) of one state row,
        and its counter is the element offset of column ``k`` of that row
        from the base of ``initial_state`` at the sequence's read slot when
        the call reads an initial state and the slot is inside the pool,
        else from the base of ``output_state`` at its write slot.  The
        counter carries no step, layer or token term: advance the seed per
        step and use one per layer.  Sequences that read one slot get the
        same random bits.  Without a seed the final state is rounded to
        nearest even.  A seed with a float32 state raises ``ValueError``, as
        does a seed with a per-sequence ``initial_state`` the kernel cannot
        read in place (a copy would change the counters).
    philox_rounds : int
        Philox rounds of a stochastic rounding, 5 to 16 (default 10); read
        only with ``rand_seed``.
    state_checkpoints : torch.Tensor, optional
        Contiguous output buffer, disjoint from other arguments, of shape
        ``[capacity, H, V, K]``. Rows are packed in sequence order. For
        interval ``C > 0``, capacity is ``max(T * num_householder // C + extra, 1)``,
        with ``extra = 0`` after blocks and ``extra = num_seqs`` before blocks.
        Only the packed prefix is defined. Empty sequences contribute no rows.
    checkpoint_every_n_tokens : int
        Interval in Householder updates, a multiple of 64. Zero disables
        checkpoints. With three updates per token, use 192 to save every
        64 real tokens. Cake supports dense FP32 recurrent state on SM100,
        SM103 and SM107. Long single-sequence, 40-head calls saving FP32
        states after every 64 tokens can use a parallel prefix scan on SM100,
        SM103 and SM107. Other calls use the regular split kernel.
    checkpoint_after_block : bool
        For a sequence of ``L`` expanded updates, save after each complete
        interval (positions ``C, 2*C, ..., floor(L/C)*C``) when true.
        Otherwise save before each interval (positions ``0, C, ... < L``).
    checkpoint_dtype : torch.dtype, optional
        Storage dtype, float32 or ``q.dtype``. Defaults to the supplied
        checkpoint buffer's dtype, or ``q.dtype`` when allocating.

    Returns
    -------
    torch.Tensor or tuple
        With checkpoints, ``(output, final_state, state_checkpoints)``, with
        ``final_state=None`` when ``output_final_state=False``. Otherwise
        ``output``, or ``(output, final_state)`` when ``output_final_state``.

    Note
    ----
    The cuDNN backend requires an SM100-family (Blackwell) device and cudnn-frontend 1.29+ with
    the ``cutedsl`` extra (``pip install 'nvidia-cudnn-frontend[cutedsl]'``).
    Everything finer -- head dims, input dtypes, head-count relations -- is the
    engine's call: a graph it cannot serve is declined by cuDNN (the per-engine
    reason lands in the frontend's log).
    """
    _validate_backend(backend)
    if cu_seqlens is None:
        raise ValueError("cu_seqlens is required for varlen mode")
    if cu_seqlens.dtype not in _CU_SEQLENS_DTYPES:
        raise ValueError(
            f"cu_seqlens must have an integer dtype, got {cu_seqlens.dtype}"
        )

    if backend != "cake" and (
        output_state_indices is not None or rand_seed is not None
    ):
        raise ValueError(
            f"{'output_state_indices' if output_state_indices is not None else 'rand_seed'} "
            f'needs backend="cake"; the {backend!r} backend does not take it'
        )

    use_cake = backend == "cake" or (
        backend == "auto"
        and _is_cake_gdp_prefill_auto_eligible(
            q,
            k,
            v,
            g,
            beta,
            num_householder,
            scale,
            initial_state,
            output_final_state,
            cu_seqlens,
            output,
            output_state,
            state_indices,
            cu_seqlens_cpu,
            checkpoint_every_n_tokens,
        )
    )
    if use_cake:
        from .cake_gdp_backend import cake_chunk_gated_delta_product

        return cake_chunk_gated_delta_product(
            q,
            k,
            v,
            g,
            beta,
            num_householder,
            scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            output=output,
            output_state=output_state,
            state_indices=state_indices,
            cu_seqlens_cpu=cu_seqlens_cpu,
            output_state_indices=output_state_indices,
            rand_seed=rand_seed,
            philox_rounds=philox_rounds,
            state_checkpoints=state_checkpoints,
            checkpoint_every_n_tokens=checkpoint_every_n_tokens,
            checkpoint_after_block=checkpoint_after_block,
            checkpoint_dtype=checkpoint_dtype,
        )

    from .cudnn import cudnn_chunk_gated_delta_product

    return cudnn_chunk_gated_delta_product(
        q,
        k,
        v,
        g,
        beta,
        num_householder,
        scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        output=output,
        output_state=output_state,
        state_indices=state_indices,
        state_checkpoints=state_checkpoints,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        checkpoint_after_block=checkpoint_after_block,
        checkpoint_dtype=checkpoint_dtype,
    )
