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

Gated Delta Net Chunked Prefill - Blackwell SM100 Adapter
==========================================================

Bridges FlashInfer's PyTorch-based ``chunk_gated_delta_rule()`` API to the
CuTe DSL chunked GDN kernel for SM100 (Blackwell).

Follows the same compile-once-cache-and-replay pattern used by the decode
kernels in ``gdn_decode_pretranspose.py``.

State layout: ``[N, H, V, K]``.
"""

import functools
import os
from typing import Optional

import torch

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

from flashinfer.cute_dsl.utils import get_num_sm

from ..device_target import gdn_compile_options, gdn_device_target, target_arch
from .gated_delta_net_chunked import GatedDeltaNetChunkedKernel
from .gated_delta_net_chunked_sm107 import RubinGatedDeltaNetChunkedKernel
from ...jit.cute_dsl_core import build_and_load_cute_dsl_kernel
from ..cute_dsl_cache_naming import make_kernel_name


# ---------------------------------------------------------------------------
# Compilation cache
# ---------------------------------------------------------------------------


# Keyed on static kernel configuration. Head counts (HQ, HV) are part of
# the key because the tile scheduler and GQA reshape logic bake them in.
_CUTE_DSL_MODULE = "gdn_blackwell_prefill"


def _kernel_source_files() -> tuple:
    """Source files whose content invalidates the on-disk kernel cache."""
    from . import (
        gated_delta_net_chunked,
        gated_delta_net_chunked_sm107,
        gated_delta_net_tile_scheduler,
    )

    return (
        __file__,
        gated_delta_net_chunked.__file__,
        gated_delta_net_chunked_sm107.__file__,
        gated_delta_net_tile_scheduler.__file__,
    )


def _prefill_kernel_variant(major: int, minor: int) -> str:
    """``"sm107"`` on Rubin unless FLASHINFER_GDN_SM107_PREFILL_KERNEL=sm100."""
    if (major, minor) == (10, 7):
        forced = os.environ.get("FLASHINFER_GDN_SM107_PREFILL_KERNEL", "sm107")
        return "sm100" if forced == "sm100" else "sm107"
    return "sm100"


_PREFILL_KERNEL_CLASSES = {
    "sm100": GatedDeltaNetChunkedKernel,
    "sm107": RubinGatedDeltaNetChunkedKernel,
}


def _prefill_kernel_name(
    kernel_variant: str,
    target_key: tuple,
    num_sm: int,
    io_dtype_str: str,
    state_dtype_str: str,
    HQ: int,
    HV: int,
    is_GQA: bool,
    use_initial_state: bool,
    store_final_state: bool,
    enable_checkpoints: bool,
    use_state_indices: bool,
    cu_seqlens_dtype_str: str,
    state_indices_dtype_str: str,
    cu_checkpoints_dtype_str: str,
    initial_state_inner_strides,
    output_state_inner_strides,
    state_stride_divisibility: int,
    slot_key: tuple | None = None,
    *,
    zero_empty_final_state: bool = False,
) -> str:
    """Specialization name within the gdn_blackwell_prefill module.

    Encodes every ``_get_compiled_cache`` key component, including ``num_sm``,
    which the compile below bakes in as ``max_active_clusters``. ``slot_key``
    (see :func:`_slot_key`) is appended only for slot-addressed calls, and
    ``zero_empty_final_state`` only when set, so the names of all other
    specializations are unchanged.
    """
    return make_kernel_name(
        target_arch(target_key)
        + ("" if kernel_variant == "sm100" else f"_{kernel_variant}"),
        num_sm,
        io_dtype_str,
        state_dtype_str,
        HQ,
        HV,
        is_GQA,
        use_initial_state,
        store_final_state,
        enable_checkpoints,
        use_state_indices,
        cu_seqlens_dtype_str,
        state_indices_dtype_str,
        cu_checkpoints_dtype_str,
        initial_state_inner_strides,
        output_state_inner_strides,
        state_stride_divisibility,
        *(() if slot_key is None else ("slot", slot_key)),
        *(("zero_empty",) if zero_empty_final_state else ()),
    )


@functools.cache
def _get_compiled_cache(
    kernel_variant: str,
    target_key: tuple,
    num_sm: int,
    io_dtype_str: str,
    state_dtype_str: str,
    HQ: int,
    HV: int,
    is_GQA: bool,
    use_initial_state: bool,
    store_final_state: bool,
    enable_checkpoints: bool,
    use_state_indices: bool,
    cu_seqlens_dtype_str: str,
    state_indices_dtype_str: str,
    cu_checkpoints_dtype_str: str,
    initial_state_inner_strides: tuple[int, ...] | None,
    output_state_inner_strides: tuple[int, ...] | None,
    state_stride_divisibility: int,
    slot_key: tuple | None = None,
    *,
    zero_empty_final_state: bool = False,
):
    """Return a mutable dict that lazily stores the compiled kernel.

    Holds only the compiled callable and static metadata (``num_sm``). Mutable
    execution state such as workspaces must not be stored here: the dict is
    process-global per specialization, so any buffer it holds is shared across
    streams and CUDA graphs.
    """
    return {}


def _slot_key(
    output_state_indices: Optional[torch.Tensor],
    checkpoint_state_indices: Optional[torch.Tensor],
    prefix_lens: Optional[torch.Tensor],
    output_checkpoints: Optional[torch.Tensor],
    state_align: tuple = (16, 16),
) -> tuple | None:
    """Compile key of the slot arguments; None when no slot argument is given.

    Each argument is a compile-time switch, so its presence and dtype select the
    kernel; a checkpoint pool also keys its inner strides like the state pools,
    and the assumed byte alignments (stored, loaded) of the state tensors are
    part of the key.
    """
    slot_args = (output_state_indices, checkpoint_state_indices, prefix_lens)
    if all(t is None for t in slot_args):
        return None
    return (
        "none" if output_state_indices is None else str(output_state_indices.dtype),
        (
            "none"
            if checkpoint_state_indices is None
            else str(checkpoint_state_indices.dtype)
        ),
        "none" if prefix_lens is None else str(prefix_lens.dtype),
        (
            tuple(output_checkpoints.stride()[1:])
            if checkpoint_state_indices is not None
            else None
        ),
        state_align,
    )


def _state_align(*states: Optional[torch.Tensor]) -> int:
    """32 when every given state tensor starts on a 32-byte boundary, else 16.

    Slot calls compile with this alignment so the state rows move in 256-bit
    accesses (full 32-byte sectors) when the tensors allow it.
    """
    if all(s.data_ptr() % 32 == 0 for s in states if s is not None):
        return 32
    return 16


def _cutlass_io_dtype(torch_dtype: torch.dtype):
    if torch_dtype == torch.bfloat16:
        return cutlass.BFloat16
    elif torch_dtype == torch.float16:
        return cutlass.Float16
    else:
        raise ValueError(
            f"Unsupported dtype {torch_dtype}, expected bfloat16 or float16"
        )


def _cutlass_state_dtype(torch_dtype: torch.dtype):
    if torch_dtype == torch.float32:
        return cutlass.Float32
    elif torch_dtype == torch.bfloat16:
        return cutlass.BFloat16
    elif torch_dtype == torch.float16:
        return cutlass.Float16
    elif torch_dtype == torch.float8_e4m3fn:
        return cutlass.Float8E4M3FN
    elif torch_dtype == torch.float8_e5m2:
        return cutlass.Float8E5M2
    else:
        raise ValueError(
            f"Unsupported state dtype {torch_dtype}, expected float32, bfloat16, "
            "float16, float8_e4m3fn, or float8_e5m2"
        )


def _state_stride_divisibility(states, max_divisibility: int) -> int:
    """Largest power of two <= ``max_divisibility`` dividing all slot/head/V strides."""
    divisibility = max_divisibility
    for state in states:
        if state is None:
            continue
        strides = state.stride()
        if strides[3] != 1:
            return 1
        for stride in strides[:3]:
            while divisibility > 1 and stride % divisibility:
                divisibility //= 2
    return divisibility


def _mark_state_layout(s_cute, use_state_indices: bool, DK: int) -> None:
    """Mark the recurrent-state tensor layout for compilation.

    Packed mode (``use_state_indices=False``): the caller passes a compact
    ``[num_seqs, H, V, K]`` state, so we keep the original marking that both
    makes the layout dynamic (stride-1 K dim auto-deduced) and attaches a
    ``divisibility=DK`` hint on the K dim for wider vectorized state copies.

    Pool/indexed mode (``use_state_indices=True``): the caller passes its SSM
    state pool ``[N_pool, H, V, K]``, whose slot stride may be padded, so only
    ``mark_layout_dynamic()`` applies. It carries no stride alignment; the
    kernel restores it from ``state_stride_divisibility`` via ``cute.assume``.
    """
    if use_state_indices:
        s_cute.mark_layout_dynamic()
    else:
        s_cute.mark_layout_dynamic().mark_compact_shape_dynamic(
            mode=3, stride_order=(0, 1, 2, 3), divisibility=DK
        )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def chunk_gated_delta_rule_sm100(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    output: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state: Optional[torch.Tensor],
    output_state: Optional[torch.Tensor],
    scale: float,
    checkpoint_every_n_tokens: int = 0,
    cu_checkpoints: Optional[torch.Tensor] = None,
    output_checkpoints: Optional[torch.Tensor] = None,
    state_indices: Optional[torch.Tensor] = None,
    output_state_indices: Optional[torch.Tensor] = None,
    checkpoint_state_indices: Optional[torch.Tensor] = None,
    prefix_lens: Optional[torch.Tensor] = None,
    zero_empty_final_state: bool = False,
) -> None:
    """Execute the Blackwell chunked GDN prefill kernel.

    All tensors are on the same CUDA device and contiguous, except the indexed
    state and checkpoint pools, whose row stride may be padded.

    Args:
        q: ``(total_tokens, HQ, DK)`` float16/bfloat16
        k: ``(total_tokens, HK, DK)`` float16/bfloat16
        v: ``(total_tokens, HV, DK)`` float16/bfloat16
        gate: ``(total_tokens, HO)`` float32, forget gate
        beta: ``(total_tokens, HO)`` float32, update gate
        output: ``(total_tokens, HO, DK)`` float16/bfloat16, pre-allocated
        cu_seqlens: ``(num_seqs + 1,)`` int32
        initial_state: ``(num_seqs, HO, DK, DK)`` float32/bfloat16/float16/fp8, or None
        output_state: ``(num_seqs, HO, DK, DK)`` float32/bfloat16/float16/fp8, or None
        scale: attention scale factor (must not be 0)
        checkpoint_every_n_tokens: store intermediate state every N tokens (0 = disabled)
        cu_checkpoints: ``(num_seqs + 1,)`` int32/int64 cumulative checkpoint counts;
            with ``checkpoint_state_indices`` only entry ``b`` is read, so
            ``(num_seqs,)`` first entries are accepted
        output_checkpoints: ``(total_checkpoints, HO, DK, DK)`` float32/bfloat16/float16/fp8,
            or, with ``checkpoint_state_indices``, a ``[C, HO, DK, DK]`` pool; or None
        state_indices: ``(num_seqs,)`` int32/int64 rows of the initial/output state pools
        output_state_indices: ``(num_seqs,)`` int32/int64 final-state rows of ``output_state``
        checkpoint_state_indices: int32/int64 ``output_checkpoints`` pool row of each
            checkpoint entry (``cu_checkpoints[b] + j``)
        prefix_lens: ``(num_seqs,)`` int32/int64 tokens processed before this call
        zero_empty_final_state: without ``initial_state``, write the zero state
            as the final state of an empty sequence; otherwise its row of
            ``output_state`` keeps its contents. Set it for an ``output_state``
            nothing has written yet. An empty sequence with ``initial_state``
            always writes that state, and with ``output_state_indices`` never
            writes.

    With any of the last three (slot mode), a negative read row starts from the
    zero state, and a negative final-state or checkpoint row skips that store.
    ``prefix_lens`` places checkpoints at absolute positions; a sequence whose
    prefix is not a multiple of 64 is chunked from its aligned absolute position
    with leading identity rows (gate 1, beta 0), so checkpoints land on chunk ends.
    """
    HQ = q.size(1)
    HV = v.size(1)
    DK = q.size(2)
    is_GQA = HQ >= HV
    use_initial_state = initial_state is not None
    store_final_state = output_state is not None
    enable_checkpoints = checkpoint_every_n_tokens > 0
    io_dtype = _cutlass_io_dtype(q.dtype)

    # State dtype: from initial_state, else output_state, else the checkpoint
    # buffer of a checkpoint-only call; float32 by default.
    if initial_state is not None:
        state_torch_dtype = initial_state.dtype
    elif output_state is not None:
        state_torch_dtype = output_state.dtype
    elif enable_checkpoints and output_checkpoints is not None:
        state_torch_dtype = output_checkpoints.dtype
    else:
        state_torch_dtype = torch.float32
    state_dtype = _cutlass_state_dtype(state_torch_dtype)

    _initial_state = initial_state if use_initial_state else None
    B = cu_seqlens.size(0) - 1
    _output_state = output_state if store_final_state else None
    use_state_indices = state_indices is not None
    _state_indices = state_indices if use_state_indices else None
    use_output_state_indices = output_state_indices is not None
    use_checkpoint_state_indices = checkpoint_state_indices is not None
    use_prefix_lens = prefix_lens is not None
    # Only a call that would otherwise leave an empty sequence's row unwritten
    # compiles the zero store, so every other call keeps its specialization.
    zero_empty_final_state = (
        zero_empty_final_state
        and store_final_state
        and not use_initial_state
        and not use_output_state_indices
    )
    slot_call = not (
        output_state_indices is None
        and checkpoint_state_indices is None
        and prefix_lens is None
    )
    target = gdn_device_target(q.device)
    kernel_variant = _prefill_kernel_variant(target.major, target.minor)
    # Slot calls store final states and checkpoints with 256-bit accesses when
    # those tensors are 32-byte aligned; the initial state is loaded that way
    # too except on SM107, where the wider load measured slower.
    store_align = (
        _state_align(
            output_state if store_final_state else None,
            output_checkpoints if enable_checkpoints else None,
        )
        if slot_call
        else 16
    )
    load_align = (
        _state_align(initial_state) if slot_call and kernel_variant != "sm107" else 16
    )
    state_align = (store_align, load_align)
    slot_key = _slot_key(
        output_state_indices,
        checkpoint_state_indices,
        prefix_lens,
        output_checkpoints,
        state_align,
    )
    # Pools (indexed rows, possibly padded) restore their stride alignment from
    # this divisibility; a checkpoint pool joins the state pools.
    pools: tuple[Optional[torch.Tensor], ...]
    if use_checkpoint_state_indices:
        pools = (_initial_state, _output_state, output_checkpoints)
    elif use_state_indices:
        pools = (_initial_state, _output_state)
    else:
        pools = ()
    state_stride_divisibility = _state_stride_divisibility(pools, DK) if pools else 1

    # num_sm is baked in as max_active_clusters, so it belongs to the key.
    num_sm = get_num_sm(q.device)
    kernel_cls = _PREFILL_KERNEL_CLASSES[kernel_variant]
    cache_key: tuple = (
        kernel_variant,
        target.compile_key,
        num_sm,
        str(q.dtype),
        str(state_torch_dtype),
        HQ,
        HV,
        is_GQA,
        use_initial_state,
        store_final_state,
        enable_checkpoints,
        use_state_indices,
        str(cu_seqlens.dtype),
        str(state_indices.dtype) if state_indices is not None else "none",
        str(cu_checkpoints.dtype) if cu_checkpoints is not None else "none",
        (
            tuple(initial_state.stride()[1:])
            if use_state_indices and initial_state is not None
            else None
        ),
        (
            tuple(output_state.stride()[1:])
            if use_state_indices and output_state is not None
            else None
        ),
        state_stride_divisibility,
    )
    if slot_key is not None:
        cache_key += (slot_key,)
    cache = _get_compiled_cache(
        *cache_key, zero_empty_final_state=zero_empty_final_state
    )

    if "compiled" not in cache:
        # --- First call: compile the kernel ---
        max_active_clusters = num_sm

        gdn = kernel_cls(
            io_dtype=io_dtype,
            # The kernel requires the triangular-inverse dtype to match io_dtype
            # (asserted in its __init__); pass io_dtype so bf16 uses the same
            # validated path as fp16 instead of the default Float16.
            inverse_dtype=io_dtype,
            acc_dtype=cutlass.Float32,
            state_dtype=state_dtype,
            mma_tiler_qk=(64, 64, 128),
            mma_tiler_qs=(128, 64, 128),
            mma_tiler_qkv=(128, 64, 64),
            mma_tiler_kv=(128, 128, 64),
            max_active_clusters=max_active_clusters,
            num_sm=num_sm,
            is_GQA=is_GQA,
            use_initial_state=use_initial_state,
            store_final_state=store_final_state,
            enable_checkpoints=enable_checkpoints,
            is_persistent=True,
            state_stride_divisibility=state_stride_divisibility,
            use_output_state_indices=use_output_state_indices,
            use_checkpoint_state_indices=use_checkpoint_state_indices,
            use_prefix_lens=use_prefix_lens,
            zero_empty_final_state=zero_empty_final_state,
        )

        # Convert PyTorch tensors to CuTe tensors for compilation.
        # Token dimension (dim 0) must be dynamic to handle varying seq lengths.
        # Head and head_dim dimensions stay static (part of cache key).
        q_cute = from_dlpack(q, assumed_align=16)
        q_cute.mark_compact_shape_dynamic(
            mode=0, stride_order=(0, 1, 2), divisibility=1
        )
        k_cute = from_dlpack(k, assumed_align=16)
        k_cute.mark_compact_shape_dynamic(
            mode=0, stride_order=(0, 1, 2), divisibility=1
        )
        v_cute = from_dlpack(v, assumed_align=16)
        v_cute.mark_compact_shape_dynamic(
            mode=0, stride_order=(0, 1, 2), divisibility=1
        )
        gate_cute = from_dlpack(gate, assumed_align=16)
        gate_cute.mark_compact_shape_dynamic(
            mode=0, stride_order=(0, 1), divisibility=1
        )
        beta_cute = from_dlpack(beta, assumed_align=16)
        beta_cute.mark_compact_shape_dynamic(
            mode=0, stride_order=(0, 1), divisibility=1
        )
        o_cute = from_dlpack(output, assumed_align=16)
        o_cute.mark_compact_shape_dynamic(
            mode=0, stride_order=(0, 1, 2), divisibility=1
        )
        cu_seqlens_cute = from_dlpack(cu_seqlens, assumed_align=4).mark_layout_dynamic()

        s_in_cute = None
        if use_initial_state:
            s_in_cute = from_dlpack(_initial_state, assumed_align=load_align)
            _mark_state_layout(s_in_cute, use_state_indices, DK)

        s_out_cute = None
        if store_final_state:
            s_out_cute = from_dlpack(_output_state, assumed_align=store_align)
            _mark_state_layout(s_out_cute, use_state_indices, DK)

        s_indices_cute = None
        if use_state_indices:
            s_indices_cute = from_dlpack(
                _state_indices, assumed_align=4
            ).mark_layout_dynamic()

        s_checkpoints_cute = None
        cu_checkpoints_cute = None
        if enable_checkpoints:
            s_checkpoints_cute = from_dlpack(
                output_checkpoints, assumed_align=store_align
            )
            if use_checkpoint_state_indices:
                # A checkpoint pool may pad its row stride like the state pools.
                _mark_state_layout(s_checkpoints_cute, True, DK)
            else:
                s_checkpoints_cute.mark_layout_dynamic().mark_compact_shape_dynamic(
                    mode=3, stride_order=(0, 1, 2, 3), divisibility=DK
                )
            cu_checkpoints_cute = from_dlpack(
                cu_checkpoints, assumed_align=4
            ).mark_layout_dynamic()

        def _index_cute(t):
            if t is None:
                return None
            return from_dlpack(t, assumed_align=4).mark_layout_dynamic()

        s_out_indices_cute = _index_cute(output_state_indices)
        checkpoint_indices_cute = _index_cute(checkpoint_state_indices)
        prefix_lens_cute = _index_cute(prefix_lens)

        workspace_size = GatedDeltaNetChunkedKernel.get_workspace_size(
            num_sm, B, HQ, HV, True
        )
        workspace = torch.empty(workspace_size, dtype=torch.int8, device=q.device)
        workspace_cute = from_dlpack(workspace, assumed_align=16)

        stream = cuda.CUstream(torch.cuda.current_stream(device=q.device).cuda_stream)

        compiled = build_and_load_cute_dsl_kernel(
            _CUTE_DSL_MODULE,
            _prefill_kernel_name(
                *cache_key, zero_empty_final_state=zero_empty_final_state
            ),
            lambda: cute.compile[
                gdn_compile_options(q.device, cute.EnableTVMFFI(True), cute.OptLevel(3))
            ](
                gdn,
                q_cute,
                k_cute,
                v_cute,
                gate_cute,
                beta_cute,
                o_cute,
                cu_seqlens_cute,
                s_in_cute,
                s_out_cute,
                s_indices_cute,
                s_checkpoints_cute,
                cu_checkpoints_cute,
                s_out_indices_cute,
                checkpoint_indices_cute,
                prefix_lens_cute,
                checkpoint_every_n_tokens,
                scale,
                workspace_cute,
                stream,
            ),
            extra_key_files=_kernel_source_files(),
        )

        cache["compiled"] = compiled
        cache["num_sm"] = num_sm

    # --- Execute ---
    compiled = cache["compiled"]
    num_sm = cache["num_sm"]

    workspace_size = GatedDeltaNetChunkedKernel.get_workspace_size(
        num_sm, B, HQ, HV, True
    )
    # Fresh per-call allocation: the kernel writes TMA tensormap descriptors into
    # the workspace on every launch, so a cached buffer shared across streams lets
    # concurrent same-specialization calls clobber each other's descriptors. The
    # caching allocator makes this near-free next to the prefill kernel itself.
    workspace = torch.empty(workspace_size, dtype=torch.int8, device=q.device)

    stream = cuda.CUstream(torch.cuda.current_stream(device=q.device).cuda_stream)
    compiled(
        q,
        k,
        v,
        gate,
        beta,
        output,
        cu_seqlens,
        _initial_state,
        _output_state,
        _state_indices,
        output_checkpoints,
        cu_checkpoints,
        output_state_indices,
        checkpoint_state_indices,
        prefix_lens,
        checkpoint_every_n_tokens,
        scale,
        workspace,
        stream,
    )
