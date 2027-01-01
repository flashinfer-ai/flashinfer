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

SSD (Structured State-Space Duality) Combined Forward Pass for Mamba2
=====================================================================

This module provides the combined forward pass for Mamba2 SSD, combining:
1. Triton kernel for cumsum computation
2. CuTe DSL kernel for the main SSD computation (Blackwell optimized)
"""

import functools
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import cutlass.torch as cutlass_torch
import torch
from cutlass import Int32
from cutlass.base_dsl.compiler import GenerateLineInfo  # profiling

from ..api_logging import (
    flashinfer_api,
    require_experimental_auto_backends,
    warn_experimental_backend_once,
)
from ..gdn_kernels.cute_dsl_cache_naming import persist_cute_dsl_compile
from ..jit.mamba.seq_chunk_cumsum import gen_seq_chunk_cumsum_module
from ..trace.templates.mamba import ssd_combined_trace_dispatch
from ..triton.kernels.ssd_chunk_state import chunk_cumsum_fwd
from ..utils import is_sm90a_supported
from .ssd_kernel import SSDKernel


@functools.cache
def _get_seq_chunk_cumsum_module():
    """Get cached seq_chunk_cumsum JIT module."""
    return gen_seq_chunk_cumsum_module().build_and_load()


_CUTE_DSL_MODULE = "mamba_ssd_combined"
_SOURCE_FILES = tuple(
    os.path.join(os.path.dirname(os.path.realpath(__file__)), name)
    for name in ("ssd_combined.py", "ssd_kernel.py", "ssd_tile_scheduler.py")
)


@functools.cache
@persist_cute_dsl_compile(_CUTE_DSL_MODULE, _SOURCE_FILES)
def _get_compiled_ssd_kernel(
    chunk_size: int,
    headdim: int,
    dstate: int,
    has_d: bool,
    d_has_hdim: bool,
    has_init_states: bool,
    has_varlen: bool,
    has_z: bool,
    io_dtype,
    state_dtype,
    seq_idx_dtype,
    cumsum_dtype,
    acc_dtype,
    max_active_clusters: int,
):
    """Compile SSD kernel with fake tensors for shape-polymorphic caching.

    Uses CuTe DSL fake tensors with symbolic dimensions so the compiled kernel
    can be reused across different batch sizes, sequence lengths, etc.
    The compiled kernel accepts torch tensors directly via TVM-FFI.
    """
    kernel_obj = SSDKernel(
        chunk_size,
        headdim,
        dstate,
        has_d,
        d_has_hdim,
        has_init_states,
        has_varlen,
        has_z,
        io_dtype=io_dtype,
        state_dtype=state_dtype,
        seq_idx_dtype=seq_idx_dtype,
        cumsum_delta_dtype=cumsum_dtype,
        acc_dtype=acc_dtype,
    )

    L = chunk_size
    D = headdim
    N = dstate

    # Symbolic dimensions for all runtime-variable sizes
    sym_C = cute.sym_int()  # nchunks
    sym_EH = cute.sym_int()  # nheads
    sym_B = cute.sym_int()  # batch
    sym_G = cute.sym_int()  # ngroups

    # Stride order convention for make_fake_compact_tensor:
    #   stride_order[i] = rank of dim i, where rank 0 = innermost (stride 1).
    # This differs from mark_compact_shape_dynamic which uses inv(perm).
    # Formula: make_fake_stride_order[i] = N - 1 - permute_order[i]

    # x: (D, L, C, EH, B) — D stride 1 (from permute (4,2,1,3,0) of 5D)
    x_fake = cute.runtime.make_fake_compact_tensor(
        io_dtype,
        (D, L, sym_C, sym_EH, sym_B),
        stride_order=(0, 2, 3, 1, 4),
        assumed_align=16,
    )

    # cumsum_delta: (L, C, EH, B) — L stride 1 (from permute (3,2,1,0) of 4D)
    cumsum_delta_fake = cute.runtime.make_fake_compact_tensor(
        cumsum_dtype,
        (L, sym_C, sym_EH, sym_B),
        stride_order=(0, 1, 2, 3),
        assumed_align=16,
    )

    # delta: (L, C, EH, B) — L stride 1 (same layout as cumsum_delta)
    delta_fake = cute.runtime.make_fake_compact_tensor(
        io_dtype,
        (L, sym_C, sym_EH, sym_B),
        stride_order=(0, 1, 2, 3),
        assumed_align=16,
    )

    # B: (L, N, C, G, B) — N stride 1 (from permute (2,4,1,3,0) of 5D)
    b_fake = cute.runtime.make_fake_compact_tensor(
        io_dtype,
        (L, N, sym_C, sym_G, sym_B),
        stride_order=(2, 0, 3, 1, 4),
        assumed_align=16,
    )

    # C: (L, N, C, G, B) — N stride 1 (same layout as B)
    c_fake = cute.runtime.make_fake_compact_tensor(
        io_dtype,
        (L, N, sym_C, sym_G, sym_B),
        stride_order=(2, 0, 3, 1, 4),
        assumed_align=16,
    )

    # y: (L, D, C, EH, B) — L stride 1 (from permute (4,2,3,1,0) of 5D)
    y_fake = cute.runtime.make_fake_compact_tensor(
        io_dtype,
        (L, D, sym_C, sym_EH, sym_B),
        stride_order=(0, 2, 1, 3, 4),
        assumed_align=16,
    )

    # init_states and fstate use a separate batch sym because in varlen mode
    # init_states has num_seqs as batch dim (not the packed batch dim of x).
    sym_state_B = cute.sym_int()

    # init_states: (N, D, EH, state_B) — N stride 1 (from permute (3,2,1,0) of 4D)
    init_states_fake = None
    if has_init_states:
        init_states_fake = cute.runtime.make_fake_compact_tensor(
            state_dtype,
            (N, D, sym_EH, sym_state_B),
            stride_order=(0, 1, 2, 3),
            assumed_align=16,
        )

    # fstate: (N, D, EH, state_B) — N stride 1 (same layout as init_states)
    fstate_fake = cute.runtime.make_fake_compact_tensor(
        state_dtype,
        (N, D, sym_EH, sym_state_B),
        stride_order=(0, 1, 2, 3),
        assumed_align=16,
    )

    # D tensor: (D_dim, EH) — D_dim stride 1 (from permute (1,0) of 2D)
    d_fake = None
    if has_d:
        d_dim = D if d_has_hdim else 1
        d_fake = cute.runtime.make_fake_compact_tensor(
            io_dtype,
            (d_dim, sym_EH),
            stride_order=(0, 1),
            assumed_align=16,
        )

    # z: same layout as x — optional
    z_fake = None
    if has_z:
        z_fake = cute.runtime.make_fake_compact_tensor(
            io_dtype,
            (D, L, sym_C, sym_EH, sym_B),
            stride_order=(0, 2, 3, 1, 4),
            assumed_align=16,
        )

    # Varlen metadata — optional
    seq_idx_fake = None
    chunk_indices_fake = None
    chunk_offsets_fake = None
    seq_chunk_cumsum_fake = None
    if has_varlen:
        sym_batch_dim = cute.sym_int()
        sym_seqlen = cute.sym_int()
        seq_idx_fake = cute.runtime.make_fake_compact_tensor(
            seq_idx_dtype,
            (sym_batch_dim, sym_seqlen),
            stride_order=(1, 0),
            assumed_align=4,
        )
        sym_nlc = cute.sym_int()  # num_logical_chunks
        chunk_indices_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Int32,
            (sym_nlc,),
            assumed_align=4,
        )
        chunk_offsets_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Int32,
            (sym_nlc,),
            assumed_align=4,
        )
        sym_nsp1 = cute.sym_int()  # num_seqs + 1
        seq_chunk_cumsum_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Int32,
            (sym_nsp1,),
            assumed_align=4,
        )

    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

    compiled = cute.compile[GenerateLineInfo(True)](
        kernel_obj,
        x_fake,
        cumsum_delta_fake,
        delta_fake,
        b_fake,
        c_fake,
        y_fake,
        init_states_fake,
        fstate_fake,
        d_fake,
        z_fake,
        seq_idx_fake,
        chunk_indices_fake,
        chunk_offsets_fake,
        seq_chunk_cumsum_fake,
        Int32(0),  # num_logical_chunks (dummy, runtime value)
        Int32(0),  # num_seqs (dummy, runtime value)
        max_active_clusters,
        stream_fake,
        options="--enable-tvm-ffi",
    )

    return compiled


# Backends selectable on SSDCombined. "auto" (the default) behaves exactly
# like "cute" except where the dispatch surface of the "specialized" backend
# (agent-generated SM120 kernel; see flashinfer/mamba/specialized/) applies;
# an explicitly selected backend is never silently swapped.
SSD_BACKENDS = ("auto", "specialized", "cute", "cake")


class SSDCombined:
    """Mamba2 SSD combined forward pass with cached host-side state.

    Caches compiled kernel, hardware info, and pre-allocated buffers
    to minimize host-side overhead on repeated calls.

    Dtype expectations (no runtime conversions — assert on mismatch):
        io_dtype (bf16):  x, B, C, z, D, out, dt_processed
        state_dtype:      initial_states, final_states (bf16/fp16 for the CuTe
                          backend; bf16/fp16/fp32 for backend="cake")
        fp32 always:      A, dA_cumsum
        any (bf16/fp32):  dt, dt_bias (consumed by the cumsum preprocessor)

    Output layout differs per backend: the CuTe kernel writes the chunked
    ``[batch, nheads, headdim, nchunks, chunk_size]`` buffer and ``run``
    returns a token-major view of it; the Cake kernels write the token-major
    ``[batch, seqlen, nheads, headdim]`` buffer directly and return it.  The
    Cake backend also accepts any positive ``seqlen``, including fewer than
    ``chunk_size`` tokens per call (the token axis of the x/B/C/out tensor
    maps admits an extent below the 128-row box: TMA zero-fills the rows past
    ``seqlen`` on loads and clips them on stores; the kernels are unchanged),
    any positive ``chunk_size``
    (a caller convention: the Cake programs tile 128 tokens internally and the
    results are chunk-size independent up to rounding), the packed-varlen
    ``cu_seqlens`` form (the kernels derive the segment metadata on the
    device; the ``seq_idx`` / ``chunk_indices`` / ``chunk_offsets`` triple is
    the chunk-128 form) and, in varlen mode, ``initial_states=None`` with the
    sequence count from ``cu_seqlens``, ``seq_chunk_cumsum`` or ``num_seqs``.

    Backend selection (``backend`` argument, see ``SSD_BACKENDS``): the
    default ``"auto"`` behaves exactly like ``"cute"`` on datacenter
    Blackwell; on SM120 (where neither the CuTe nor the Cake kernels can
    run) it routes to the ``"specialized"`` backend — an agent-generated
    SM120 prefill kernel — when the geometry and call form match its
    dispatch surface (``flashinfer/mamba/specialized/
    ssd_prefill_sm120_workload.json``), and keeps today's refusal
    otherwise.  An explicitly selected backend is never silently swapped.
    ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1`` disables the specialized
    backend (checked at construction for routing and again at call time).

    The specialized backend's call contract is stricter than the generic
    dtype table above: bf16 ``x``/``dt``/``B``/``C``/``D`` (fp32 ``A``, bf16
    or fp32 ``dt_bias``), ``D`` and ``dt_bias`` required (``D`` per head, no
    hdim), ``dt_softplus=True``, the default ``dt_limit``, no ``z``, batch
    dimension 1.  It serves one sequence, or several packed sequences
    through ``cu_seqlens`` (int32 offsets read on the device; boundaries
    need not be chunk-aligned; an empty sequence keeps its initial state),
    dense per-sequence ``initial_states`` ``[num_seqs, nheads, headdim,
    dstate]`` (constructor ``has_initial_states=True``) and
    ``return_final_states=True``, which returns a new tensor of that shape;
    the state dtype is bf16 or fp32.  ``x``, ``dt``, ``B`` and ``C`` may be
    token-strided views with contiguous trailing dimensions (last-axis
    slices of one projection), which the kernel reads in place; any other
    strided view is copied first.  Caller-owned ``final_states``, state
    slots and flags, ``null_slot_id``, the ``seq_idx`` / ``chunk_indices`` /
    ``chunk_offsets`` triple, ``seq_chunk_cumsum``, checkpoints, batch > 1
    and fp16 state are not served: the call raises ``NotImplementedError``
    with the reason.
    It writes and returns the token-major ``[1, seqlen, nheads, headdim]``
    output directly (never the CuTe chunked buffer).  The module JIT-builds
    for ``sm_120a`` on first use, which requires a CUDA >= 13.3 toolkit.
    For CUDA-graph capture, warm each head-count variant on the capture
    device first — one eager ``run`` call, or
    ``flashinfer.mamba.specialized.ssd_prefill_sm120.warmup(nheads,
    device)`` — because an unwarmed variant never dispatches under capture.

    Usage::

        ssd = SSDCombined(chunk_size=128, nheads=8, headdim=64,
                          dstate=128, ngroups=8)
        out, final_states = ssd.run(x, dt, A, B, C, D=D, dt_bias=dt_bias, ...)
    """

    def __init__(
        self,
        chunk_size: int,
        nheads: int,
        headdim: int,
        dstate: int,
        ngroups: int,
        io_dtype: torch.dtype = torch.bfloat16,
        state_dtype: torch.dtype = torch.bfloat16,
        has_d: bool = True,
        d_has_hdim: bool = False,
        has_initial_states: bool = False,
        has_varlen: bool = False,
        has_z: bool = False,
        seq_idx_dtype=torch.int64,
        backend: str = "auto",
    ):
        from ..utils import get_compute_capability

        # Key the (cached) capability lookup by the current ordinal: an
        # unindexed torch.device("cuda") would share one cache entry across
        # every current device in a mixed-architecture process.
        major, minor = get_compute_capability(
            torch.device("cuda", torch.cuda.current_device())
        )
        if backend not in SSD_BACKENDS:
            raise ValueError(
                f"SSDCombined backend must be one of {SSD_BACKENDS}, got {backend!r}"
            )
        if backend == "auto":
            # "auto" behaves exactly like "cute" (today's default) except
            # where the dispatch surface of the "specialized" backend
            # (agent-generated SM120 kernel; see flashinfer/mamba/specialized/)
            # applies; an explicitly selected backend is never silently
            # swapped, and off-surface SM120 keeps today's refusal below.
            if (major, minor) == (12, 0):
                from .specialized.ssd_prefill_sm120 import (
                    construction_supported,
                )

                if (
                    construction_supported(
                        chunk_size=chunk_size,
                        nheads=nheads,
                        headdim=headdim,
                        dstate=dstate,
                        ngroups=ngroups,
                        io_dtype=io_dtype,
                        has_d=has_d,
                        d_has_hdim=d_has_hdim,
                        has_z=has_z,
                        has_initial_states=has_initial_states,
                        state_dtype=state_dtype,
                    )
                    is None
                ):
                    backend = "specialized"
            if backend == "auto":
                backend = "cute"
        if backend == "specialized":
            from .specialized.ssd_prefill_sm120 import construction_supported

            reason = construction_supported(
                chunk_size=chunk_size,
                nheads=nheads,
                headdim=headdim,
                dstate=dstate,
                ngroups=ngroups,
                io_dtype=io_dtype,
                has_d=has_d,
                d_has_hdim=d_has_hdim,
                has_z=has_z,
                has_initial_states=has_initial_states,
                state_dtype=state_dtype,
            )
            if reason is None and (major, minor) != (12, 0):
                reason = "compute_capability"
            if reason is not None:
                # Never silently swapped: an explicit "specialized" that
                # cannot serve this geometry raises instead of falling back
                # to another backend.
                raise NotImplementedError(
                    "backend='specialized' cannot serve this SSDCombined "
                    f"geometry (reason: {reason}); it serves the SM120 "
                    "bf16 prefill surface declared in "
                    "flashinfer/mamba/specialized/"
                    "ssd_prefill_sm120_workload.json"
                )
            self.chunk_size = chunk_size
            self.nheads = nheads
            self.headdim = headdim
            self.dstate = dstate
            self.ngroups = ngroups
            self._has_d = has_d
            self._d_has_hdim = d_has_hdim
            self._has_init_states = has_initial_states
            self._has_varlen = has_varlen
            self._has_z = has_z
            self._io_torch_dtype = io_dtype
            self._state_torch_dtype = state_dtype
            self._backend = "specialized"
            self._seq_cumsum_key = None
            self._seq_cumsum_buf = None
            return
        # The SSD CuTe-DSL kernel uses tcgen05 MMA (MmaF16BF16Op), which is only
        # available on datacenter Blackwell (SM100/SM103/SM110). Consumer/workstation
        # Blackwell (SM120/SM121) lacks tcgen05, so reject it here with a clear message
        # instead of a cryptic cute-dsl "expects ... sm_100a ... got sm_120a" OpError.
        if major not in (10, 11):
            raise ValueError(
                f"SSDCombined requires datacenter Blackwell (SM100/SM103/SM107/SM110) "
                f"for tcgen05 MMA. Got SM{major}{minor}."
            )

        self.chunk_size = chunk_size
        self.nheads = nheads
        self.headdim = headdim
        self.dstate = dstate
        self.ngroups = ngroups
        self._has_d = has_d
        self._d_has_hdim = d_has_hdim
        self._has_init_states = has_initial_states
        self._has_varlen = has_varlen
        self._has_z = has_z
        self._io_torch_dtype = io_dtype
        self._state_torch_dtype = state_dtype
        self._backend = backend

        if backend == "cake":
            from .cake_ssd_combined import CakeSSDCombined

            self._cake_runner = CakeSSDCombined(
                chunk_size,
                nheads,
                headdim,
                dstate,
                ngroups,
                io_dtype=io_dtype,
                state_dtype=state_dtype,
                has_d=has_d,
                d_has_hdim=d_has_hdim,
                has_initial_states=has_initial_states,
                has_varlen=has_varlen,
                has_z=has_z,
                seq_idx_dtype=seq_idx_dtype,
            )
            self._seq_cumsum_key = None
            self._seq_cumsum_buf = None
            return

        # Resolve dtypes
        assert io_dtype == torch.bfloat16, f"io_dtype must be bfloat16, got {io_dtype}"
        self._io_dtype = cutlass.BFloat16
        _state_dtype_map = {
            torch.bfloat16: cutlass.BFloat16,
            torch.float16: cutlass.Float16,
            # torch.float32: cutlass.Float32, # -- not supported yet
        }
        assert state_dtype in _state_dtype_map, (
            f"state_dtype must be one of {list(_state_dtype_map.keys())}, got {state_dtype}"
        )
        self._state_dtype = _state_dtype_map[state_dtype]
        self._cumsum_dtype = cutlass.Float32
        self._acc_dtype = cutlass.Float32

        # Resolve seq_idx dtype
        _seq_idx_dtype_map = {
            torch.int32: cutlass.Int32,
            torch.int64: cutlass.Int64,
        }
        self._seq_idx_cutlass_dtype = _seq_idx_dtype_map.get(
            seq_idx_dtype, cutlass.Int32
        )

        # Compile kernel (cached across instances with same compile-time params).
        # HardwareInfo uses cuda.bindings.driver which requires a driver context.
        # torch.cuda.init() alone is insufficient; allocating on GPU forces
        # creation of the full driver context.
        _, ctx = cuda_drv.cuCtxGetCurrent()
        if int(ctx) == 0:
            torch.empty(0, device="cuda")
        hardware_info = cutlass.utils.HardwareInfo()
        self._max_active_clusters = hardware_info.get_max_active_clusters(1)

        self._compiled_kernel = _get_compiled_ssd_kernel(
            chunk_size,
            headdim,
            dstate,
            has_d,
            d_has_hdim,
            has_initial_states,
            has_varlen,
            has_z,
            self._io_dtype,
            self._state_dtype,
            self._seq_idx_cutlass_dtype,
            self._cumsum_dtype,
            self._acc_dtype,
            self._max_active_clusters,
        )

        # Pre-allocated buffer caches (lazily initialized on first run)
        self._fstate_shape = None
        self._fstate_torch = None

        self._seq_cumsum_key = None
        self._seq_cumsum_buf = None

    def prepare(
        self,
        *,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: Optional[torch.Tensor] = None,
        z: Optional[torch.Tensor] = None,
        dt_bias: Optional[torch.Tensor] = None,
        dt_softplus: bool = False,
        dt_limit: Tuple[float, float] = (0.0, float("inf")),
        initial_states: Optional[torch.Tensor] = None,
        seq_idx: Optional[torch.Tensor] = None,
        chunk_indices: Optional[torch.Tensor] = None,
        chunk_offsets: Optional[torch.Tensor] = None,
        seq_chunk_cumsum: Optional[torch.Tensor] = None,
        return_final_states: bool = True,
        num_seqs: Optional[int] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
        final_states: Optional[torch.Tensor] = None,
        initial_state_slots: Optional[torch.Tensor] = None,
        final_state_slots: Optional[torch.Tensor] = None,
        initial_state_flags: Optional[torch.Tensor] = None,
        null_slot_id: int = -1,
        checkpoint_token_indices: Optional[torch.Tensor] = None,
        checkpoint_state_slots: Optional[torch.Tensor] = None,
        checkpoint_states: Optional[torch.Tensor] = None,
    ):
        """Prepare a call shape eagerly so that :meth:`run` on it is a pure
        launch that can be recorded into a CUDA graph (Cake backend only).

        Delegates to :meth:`CakeSSDCombined.prepare`, which materialises the
        shape's workspace (pinned from then on), builds and loads its
        program and freezes the kernel-family choice without launching a
        kernel; the arguments are those of :meth:`run` that determine the
        shape.  Run the shape eagerly once after preparing it and before
        capturing it (the host shim resolves its kernel handles on the first
        launch).  After ``prepare(..., return_final_states=True)`` without
        ``final_states`` eager
        :meth:`run` calls on the shape return the same static final-states
        buffer every time (overwritten by each launch) instead of fresh
        storage; a warm call captured without ``prepare`` allocates its
        outputs from the graph's private pool.  Returns the
        :class:`~flashinfer.mamba.cake_ssd_combined.PreparedSSDCombined`
        record.  A state-slot call (``initial_state_slots`` /
        ``final_state_slots``) is prepared with the ``initial_state_flags``,
        ``null_slot_id`` and checkpoint arguments it runs with; a call
        without slot vectors takes its checkpoint arguments per :meth:`run`
        only.  The CuTe backend has no prepared submission and raises
        :class:`NotImplementedError`.
        """

        if self._backend != "cake":
            raise NotImplementedError(
                "SSDCombined.prepare requires backend='cake'; the CuTe backend has "
                "no graph-capturable prepared submission"
            )
        return self._cake_runner.prepare(
            x=x,
            dt=dt,
            A=A,
            B=B,
            C=C,
            D=D,
            z=z,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            initial_states=initial_states,
            seq_idx=seq_idx,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            seq_chunk_cumsum=seq_chunk_cumsum,
            return_final_states=return_final_states,
            num_seqs=num_seqs,
            cu_seqlens=cu_seqlens,
            out=out,
            final_states=final_states,
            initial_state_slots=initial_state_slots,
            final_state_slots=final_state_slots,
            initial_state_flags=initial_state_flags,
            null_slot_id=null_slot_id,
            checkpoint_token_indices=checkpoint_token_indices,
            checkpoint_state_slots=checkpoint_state_slots,
            checkpoint_states=checkpoint_states,
        )

    # -- buffer cache helpers --------------------------------------------------

    def _get_or_alloc_fstate(self, fstate_batch):
        shape = (fstate_batch, self.nheads, self.headdim, self.dstate)
        if self._fstate_shape != shape:
            state_torch_dtype = cutlass_torch.dtype(self._state_dtype)
            # Allocate contiguous (B, EH, D, N); kernel receives permuted view
            self._fstate_torch = torch.empty(
                *shape, dtype=state_torch_dtype, device="cuda"
            )
            self._fstate_shape = shape
        return self._fstate_torch

    def _get_or_alloc_seq_cumsum(self, num_seqs, device):
        size = num_seqs + 1
        key = (device.index, size)
        if self._seq_cumsum_key != key:
            self._seq_cumsum_buf = torch.zeros(
                size,
                dtype=torch.int32,
                device=device,
            )
            self._seq_cumsum_key = key
        else:
            self._seq_cumsum_buf.zero_()
        return self._seq_cumsum_buf

    def compute_seq_chunk_cumsum(
        self,
        seq_idx: torch.Tensor,
        chunk_indices: torch.Tensor,
        chunk_offsets: torch.Tensor,
        chunk_size: int,
        num_seqs: int,
        seq_chunk_cumsum: Optional[torch.Tensor] = None,
        tile_state: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute (or fill) the seq_chunk_cumsum mapping for varlen mode.

        Args:
            seq_idx: int32/int64 tensor [1, total_seqlen].
            chunk_indices: int32 tensor [num_logical_chunks].
            chunk_offsets: int32 tensor [num_logical_chunks].
            chunk_size: chunk size used by the SSD kernel.
            num_seqs: number of sequences.
            seq_chunk_cumsum: Optional output buffer of shape [num_seqs + 1],
                dtype int32.  Allocated internally if None.
            tile_state: Optional pre-allocated uint8 workspace for
                cub::ScanTileState (multi-block path only).  Size must be at
                least ``tile_state_size(num_seqs)`` bytes.  Allocated
                internally if None.

        Returns:
            int32 tensor [num_seqs + 1] with the exclusive prefix sum of
            per-sequence logical chunk counts.
        """
        if seq_chunk_cumsum is None:
            seq_chunk_cumsum = self._get_or_alloc_seq_cumsum(num_seqs, seq_idx.device)
        if tile_state is None:
            module = _get_seq_chunk_cumsum_module()
            tile_state_bytes = module.seq_chunk_cumsum_tile_state_size(num_seqs)
            tile_state = (
                torch.empty(
                    tile_state_bytes,
                    dtype=torch.uint8,
                    device=seq_idx.device,
                )
                if tile_state_bytes > 0
                else None
            )
        _get_seq_chunk_cumsum_module().seq_chunk_cumsum(
            seq_idx,
            chunk_indices,
            chunk_offsets,
            seq_chunk_cumsum,
            tile_state,
            chunk_size,
            len(chunk_indices),
            num_seqs,
        )
        return seq_chunk_cumsum

    @staticmethod
    def tile_state_size(num_seqs: int) -> int:
        """Return the tile_state buffer size in bytes for the given num_seqs."""
        return _get_seq_chunk_cumsum_module().seq_chunk_cumsum_tile_state_size(num_seqs)

    # -- main entry point ------------------------------------------------------

    def run(
        self,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: Optional[torch.Tensor] = None,
        z: Optional[torch.Tensor] = None,
        dt_bias: Optional[torch.Tensor] = None,
        dt_softplus: bool = False,
        dt_limit: Tuple[float, float] = (0.0, float("inf")),
        initial_states: Optional[torch.Tensor] = None,
        seq_idx: Optional[torch.Tensor] = None,
        chunk_indices: Optional[torch.Tensor] = None,
        chunk_offsets: Optional[torch.Tensor] = None,
        seq_chunk_cumsum: Optional[torch.Tensor] = None,
        update_seq_chunk_cumsum: bool = False,
        checkpoint_token_indices: Optional[torch.Tensor] = None,
        checkpoint_state_slots: Optional[torch.Tensor] = None,
        checkpoint_states: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
        return_final_states: bool = True,
        num_seqs: Optional[int] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        final_states: Optional[torch.Tensor] = None,
        initial_state_slots: Optional[torch.Tensor] = None,
        final_state_slots: Optional[torch.Tensor] = None,
        initial_state_flags: Optional[torch.Tensor] = None,
        null_slot_id: int = -1,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run SSD combined forward pass.

        Args:
            x: Input tensor of shape ``[batch, seqlen, nheads, headdim]``.
                The CuTe backend requires ``seqlen`` to be a multiple of
                ``chunk_size``; the Cake backend accepts any positive length,
                including fewer than ``chunk_size`` tokens.
            dt: Per-token step sizes of shape ``[batch, seqlen, nheads]``.
            A: Float32 state-transition coefficients of shape ``[nheads]``.
            B: Input projection of shape
                ``[batch, seqlen, ngroups, dstate]``.
            C: Output projection with the same shape and dtype as ``B``.
            D: Optional skip coefficient with shape ``[nheads]`` or
                ``[nheads, headdim]``, according to ``d_has_hdim``.
            z: Optional gating tensor with the same shape and dtype as ``x``.
            dt_bias: Optional step-size bias of shape ``[nheads]``.
            dt_softplus: Whether to apply softplus to ``dt + dt_bias``.
            dt_limit: Inclusive lower and upper limits for processed step sizes.
            initial_states: Optional initial state tensor of shape
                ``[num_seqs, nheads, headdim, dstate]`` in varlen mode, or
                ``[batch, nheads, headdim, dstate]`` in batched mode.  The
                CuTe backend requires it in varlen mode (it supplies the
                sequence count); the Cake backend starts from zero state when
                it is omitted and takes the count from ``seq_chunk_cumsum``
                or ``num_seqs``.  With ``initial_state_slots`` it is a state
                pool ``[num_slots, nheads, headdim, dstate]`` instead.
            seq_idx: Optional int32/int64 packed-sequence IDs of shape
                ``[batch, seqlen]``.  IDs must be non-decreasing along the
                packed token axis and lie in ``[0, num_seqs)``; neither is
                checked on the host (that would need a device sync on the
                hot path).  CuTe backend: every ID in that range must also
                own at least one token, and an out-of-range ID indexes
                ``initial_states`` / the ``[num_seqs + 1]`` chunk-boundary
                table out of bounds.  Cake backend: an ID without tokens is
                allowed (empty chunk range; its final state is the initial
                state or zero), and an out-of-range or non-monotonic ID is
                memory-safe: it is flagged in a runner-owned status word
                (``CakeSSDCombined.seq_idx_status``, a synchronizing debug
                read for tests), the offending tokens' outputs are
                undefined and the in-range sequences they do not touch stay
                correct.
            chunk_indices: Optional int32 physical-chunk index for every logical
                varlen segment.
            chunk_offsets: Optional int32 in-chunk start offset for every logical
                varlen segment.
            seq_chunk_cumsum: Optional int32 tensor of shape [num_seqs + 1].
                If provided with update_seq_chunk_cumsum=False (default), treated
                as pre-computed and the internal computation is skipped (the
                Cake backend then trusts the table as the sequence boundaries
                and does not read ``seq_idx``, so ``seq_idx_status()`` does not
                cover that call).
                If provided with update_seq_chunk_cumsum=True, used as the output
                buffer and filled by the internal computation.
                If None, an internal buffer is allocated and computed.  The
                CuTe backend computes it with a separate kernel; the Cake
                backend's preprocess kernel writes it, so filling a
                caller-owned buffer costs no extra launch there.
            update_seq_chunk_cumsum: If True, (re)compute seq_chunk_cumsum into
                the provided tensor.  Defaults to False.
            checkpoint_token_indices: Optional contiguous int32 vector with one
                exclusive token boundary per sequence.  Batched boundaries are
                sequence-relative; packed-varlen boundaries are absolute in the
                packed token axis.  Negative entries disable capture.
            checkpoint_state_slots: Optional contiguous int32 vector mapping
                each sequence to a row in ``checkpoint_states``.  Negative entries
                disable capture.  Must be provided with the other checkpoint
                arguments.  Supported by the Cake backend.  In a state-slot
                call (``initial_state_slots`` / ``final_state_slots``) it may
                be strided like the slot vectors, and an entry equal to
                ``null_slot_id`` disables capture too.
            checkpoint_states: Optional caller-owned contiguous output with shape
                ``[num_checkpoints, nheads, headdim, dstate]`` and state dtype.
                Supported by the Cake backend.  In a state-slot call it is a
                state pool with the layout of ``initial_state_slots``' pool and
                may be the initial and / or final pool tensor itself; its
                rows must then be distinct and disjoint from every initial
                row read and final row written in the call, the sequence's
                own included (unchecked: the host never reads slot values).
                In the ``cu_seqlens`` form every token in ``(start, end]``
                of a sequence is captured; in the ``seq_idx`` triple form
                only a token at a segment end of ``chunk_indices`` /
                ``chunk_offsets``.
            out: Optional caller-owned contiguous output storage.  Its layout
                is the backend's kernel layout: chunked
                ``[batch, nheads, headdim, nchunks, chunk_size]`` for the CuTe
                backend and token-major ``[batch, seqlen, nheads, headdim]``
                for the Cake backend.  A fresh tensor is allocated when
                omitted.
            return_final_states: Whether to return the final state for every
                batch element or packed sequence.
            num_seqs: Optional packed-sequence count for the Cake backend when
                varlen mode runs without ``initial_states`` and without
                ``seq_chunk_cumsum``.  Rejected by the CuTe backend.  Every
                ``seq_idx`` ID must lie in ``[0, num_seqs)``; IDs without
                tokens are allowed (see ``seq_idx``).
            cu_seqlens: Optional int32 cumulative token offsets
                ``[num_seqs + 1]`` on the device (``cu_seqlens[0] == 0``,
                non-decreasing, ``cu_seqlens[-1] == seqlen``, ``batch == 1``):
                the packed-varlen form of the Cake backend that works with any
                ``chunk_size``.  The Cake preprocess derives the 128-token
                segment tables, the sequence prefix sum and a sentinel on the
                device, so no ``chunk_indices`` / ``chunk_offsets`` may be
                given (``seq_idx`` is optional and never read), the sequence
                count is ``cu_seqlens.numel() - 1`` (it must agree with
                ``initial_states`` / ``seq_chunk_cumsum`` / ``num_seqs`` when
                those are given) and chunk-unaligned
                ``checkpoint_token_indices`` are inserted as segment
                boundaries automatically.  ``seq_chunk_cumsum`` may only be
                passed as an output buffer (``update_seq_chunk_cumsum=True``).
                An invalid ``cu_seqlens`` is memory-safe: it is flagged in the
                runner's status word (``CakeSSDCombined.seq_idx_status``), the
                untouched sequences stay exact and the offending tokens'
                outputs are undefined.  Rejected by the CuTe backend, which
                takes the ``seq_idx`` triple.
            final_states: Optional caller-owned contiguous output with shape
                ``[num_seqs, nheads, headdim, dstate]`` (``[batch, ...]`` in
                batched mode) and the state dtype, written in place.  It
                requires ``return_final_states=True`` and must not overlap
                ``initial_states`` or ``checkpoint_states``.  Without it the
                final states are allocated per call, and with
                ``return_final_states=False`` no final-state storage is
                allocated.  Supported by the Cake backend.  With
                ``final_state_slots`` it is a state pool
                ``[num_slots, nheads, headdim, dstate]`` instead.
            initial_state_slots: Optional int32 ``[num_seqs]`` vector
                (packed-varlen mode, Cake backend), possibly strided: sequence
                ``i``'s slot is element ``i * stride(0)``, e.g. column 0 of a
                ``[num_seqs, 1 + num_spec]`` slot table.  With it
                ``initial_states`` is a state pool
                ``[num_slots, nheads, headdim, dstate]`` whose rows are dense
                ``[nheads, headdim, dstate]`` blocks, possibly strided apart
                (16-byte aligned base and row stride), and sequence ``i``
                starts from row ``initial_state_slots[i]``; a slot outside
                ``[0, num_slots)`` (e.g. -1) or equal to ``null_slot_id``
                starts from zero state.  Slot values are read only on the
                device, so a captured CUDA graph replays with the vector's
                contents at replay time.
            final_state_slots: Optional int32 ``[num_seqs]`` vector
                (packed-varlen mode, Cake backend), possibly strided like
                ``initial_state_slots``.  With it ``final_states`` is a state
                pool of the same layout and sequence ``i`` stores its final
                state to row ``final_state_slots[i]``; a slot outside
                ``[0, num_slots)`` (e.g. -1) or equal to ``null_slot_id``
                stores nothing.  Final slots in ``[0, num_slots)`` must be
                unique.  ``final_states`` may be the ``initial_states`` pool
                when both slot vectors are given (a sequence's final slot may
                equal its own initial slot; an initial row may be shared by
                several sequences when no sequence writes it; any other
                aliasing across sequences is undefined).
            initial_state_flags: Optional contiguous bool or uint8
                ``[num_seqs]`` vector (requires ``initial_state_slots``, so a
                runner constructed with ``has_initial_states=True``).  A
                sequence whose flag is 0 starts from zero state whatever its
                initial slot, so one slot vector can address an in-place
                pool while new sequences start from zero.  Read on the
                device only.
            null_slot_id: The slot value that means "no row" in every slot
                vector of a state-slot call: -1 (default; already outside
                every pool) or a row index in ``[0, 2**31 - 1]``, e.g. 0 for
                a cache whose row 0 is a placeholder block.  When not -1 it
                requires a slot vector on every state side the call binds:
                ``initial_states`` without ``initial_state_slots`` or
                ``return_final_states=True`` without ``final_state_slots``
                (dense rows addressed by sequence index, which the null slot
                could name) raises ``ValueError``.  A dense
                ``checkpoint_states`` tensor of a state-slot call skips each
                ``checkpoint_state_slots`` entry equal to it.

        Returns:
            A pair containing token-major output with shape
            ``[batch, seqlen, nheads, headdim]`` and either the final states or
            ``None`` when ``return_final_states`` is false.  The Cake backend
            returns ``out`` itself and a given ``final_states`` itself (the
            pool with ``final_state_slots``); the CuTe backend returns a view
            of the chunked ``out`` buffer.
        """
        if self._backend == "specialized":
            from .specialized.ssd_prefill_sm120 import maybe_run_specialized

            extras_none = (
                seq_idx is None
                and chunk_indices is None
                and chunk_offsets is None
                and seq_chunk_cumsum is None
                and not update_seq_chunk_cumsum
                and checkpoint_token_indices is None
                and checkpoint_state_slots is None
                and checkpoint_states is None
                and final_states is None
                and initial_state_slots is None
                and final_state_slots is None
                and initial_state_flags is None
                and null_slot_id == -1
            )
            served, fallback_reason = maybe_run_specialized(
                x=x,
                dt=dt,
                A=A,
                B=B,
                C=C,
                D=D,
                z=z,
                dt_bias=dt_bias,
                dt_softplus=dt_softplus,
                dt_limit=dt_limit,
                initial_states=initial_states,
                out=out,
                return_final_states=return_final_states,
                num_seqs=num_seqs,
                cu_seqlens=cu_seqlens,
                extras_none=extras_none,
                geo=(self.chunk_size, self.nheads, self.headdim, self.dstate),
                has_initial_states=self._has_init_states,
                state_dtype=self._state_torch_dtype,
            )
            if served is not None:
                return served
            # Fail-closed: no composable in-tree SSD path exists on SM120, so
            # an unservable call raises with the recorded reason instead of
            # being silently swapped to another backend.
            raise NotImplementedError(
                "backend='specialized' cannot serve this SSDCombined.run "
                f"call (reason: {fallback_reason}); the dispatch surface is "
                "flashinfer/mamba/specialized/ssd_prefill_sm120_workload.json"
            )
        # Keep backend-independent public validation ahead of dispatch so Cake
        # and CuTe expose the same exception type and message for shared API
        # errors.  Backend-specific domain checks remain in their runners.
        chunk_size = self.chunk_size
        batch, seqlen, nheads, headdim = x.shape
        cake = self._backend == "cake"
        nchunks = seqlen // chunk_size
        if not cake:
            assert seqlen % chunk_size == 0, (
                f"seqlen ({seqlen}) must be divisible by chunk_size ({chunk_size})"
            )
        assert A.dtype == torch.float32, f"A must be float32, got {A.dtype}"
        if out is not None:
            expected_out: Tuple[int, ...]
            if cake:
                expected_out = (batch, seqlen, nheads, headdim)
                layout = "(B, S, EH, D)"
            else:
                expected_out = (batch, nheads, headdim, nchunks, chunk_size)
                layout = "(B, EH, D, C, L)"
            assert out.shape == expected_out, (
                f"out shape {out.shape} doesn't match expected {expected_out}"
            )
            assert out.dtype == x.dtype, (
                f"out dtype {out.dtype} doesn't match x dtype {x.dtype}"
            )
            assert out.is_contiguous(), f"out must be contiguous in {layout} layout"

        io_torch_dtype = self._io_torch_dtype
        assert x.dtype == io_torch_dtype, (
            f"x dtype {x.dtype} doesn't match {io_torch_dtype}"
        )
        assert B.dtype == io_torch_dtype, (
            f"B dtype {B.dtype} doesn't match {io_torch_dtype}"
        )
        assert C.dtype == io_torch_dtype, (
            f"C dtype {C.dtype} doesn't match {io_torch_dtype}"
        )
        if self._has_d and D is not None:
            assert D.dtype == io_torch_dtype, (
                f"D dtype {D.dtype} doesn't match io_dtype {io_torch_dtype}"
            )
        if z is not None:
            assert z.dtype == io_torch_dtype, (
                f"z dtype {z.dtype} doesn't match {io_torch_dtype}"
            )
        if self._has_init_states and initial_states is not None:
            assert initial_states.dtype == self._state_torch_dtype, (
                f"init_states dtype {initial_states.dtype} doesn't match "
                f"state_dtype {self._state_torch_dtype}"
            )
        if seq_idx is not None:
            assert seq_idx.shape == (batch, seqlen), (
                f"seq_idx shape {seq_idx.shape} doesn't match "
                f"(batch={batch}, seqlen={seqlen})"
            )
            assert seq_idx.dtype in (torch.int32, torch.int64), (
                f"seq_idx must be int32 or int64, got {seq_idx.dtype}"
            )
        if chunk_indices is not None:
            assert chunk_indices.dim() == 1, (
                f"chunk_indices must be 1D, got {chunk_indices.dim()}D"
            )
            assert chunk_indices.dtype == torch.int32, (
                f"chunk_indices must be int32, got {chunk_indices.dtype}"
            )
        if chunk_offsets is not None:
            assert chunk_offsets.dim() == 1, (
                f"chunk_offsets must be 1D, got {chunk_offsets.dim()}D"
            )
            assert chunk_offsets.dtype == torch.int32, (
                f"chunk_offsets must be int32, got {chunk_offsets.dtype}"
            )
        if chunk_indices is not None and chunk_offsets is not None:
            assert chunk_indices.shape == chunk_offsets.shape, (
                "chunk_indices and chunk_offsets must have the same shape, "
                f"got {chunk_indices.shape} vs {chunk_offsets.shape}"
            )
        if (
            not cake
            and seq_idx is not None
            and chunk_indices is not None
            and chunk_offsets is not None
            and initial_states is None
        ):
            raise ValueError(
                "initial_states must be provided in varlen mode (when seq_idx, "
                "chunk_indices, and chunk_offsets are given) to determine num_seqs"
            )

        if cake:
            return self._cake_runner.run(
                x,
                dt,
                A,
                B,
                C,
                D=D,
                z=z,
                dt_bias=dt_bias,
                dt_softplus=dt_softplus,
                dt_limit=dt_limit,
                initial_states=initial_states,
                seq_idx=seq_idx,
                chunk_indices=chunk_indices,
                chunk_offsets=chunk_offsets,
                seq_chunk_cumsum=seq_chunk_cumsum,
                update_seq_chunk_cumsum=update_seq_chunk_cumsum,
                checkpoint_token_indices=checkpoint_token_indices,
                checkpoint_state_slots=checkpoint_state_slots,
                checkpoint_states=checkpoint_states,
                out=out,
                return_final_states=return_final_states,
                num_seqs=num_seqs,
                cu_seqlens=cu_seqlens,
                final_states=final_states,
                initial_state_slots=initial_state_slots,
                final_state_slots=final_state_slots,
                initial_state_flags=initial_state_flags,
                null_slot_id=null_slot_id,
            )

        if any(
            value is not None
            for value in (
                checkpoint_token_indices,
                checkpoint_state_slots,
                checkpoint_states,
            )
        ):
            raise ValueError(
                "selective checkpoint state outputs require SSDCombined backend='cake'"
            )
        if num_seqs is not None:
            raise ValueError(
                "num_seqs requires SSDCombined backend='cake'; the CuTe backend "
                "takes the sequence count from initial_states"
            )
        if cu_seqlens is not None:
            raise ValueError(
                "cu_seqlens requires SSDCombined backend='cake'; the CuTe backend "
                "takes the seq_idx / chunk_indices / chunk_offsets varlen form"
            )
        if final_states is not None:
            raise ValueError(
                "caller-owned final_states require SSDCombined backend='cake'"
            )
        if (
            initial_state_slots is not None
            or final_state_slots is not None
            or initial_state_flags is not None
            or null_slot_id != -1
        ):
            raise ValueError("state slots require SSDCombined backend='cake'")

        _, _, ngroups, dstate = B.shape

        # Triton kernel outputs dt_processed directly in io_dtype (bf16),
        # avoiding a separate float32->bf16 copy.
        dA_cumsum, dt_processed = chunk_cumsum_fwd(
            dt,
            A,
            chunk_size,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            dt_out_dtype=self._io_torch_dtype,
        )

        if out is None:
            out = torch.empty(
                batch,
                nheads,
                headdim,
                nchunks,
                chunk_size,
                dtype=x.dtype,
                device=x.device,
            )

        io_torch_dtype = self._io_torch_dtype

        # x: (B, seqlen, EH, D) -> (D, L, C, EH, B)
        x_reshaped = x.reshape(batch, nchunks, chunk_size, nheads, headdim)
        x_permuted = x_reshaped.permute(4, 2, 1, 3, 0)

        # z: same layout as x
        z_permuted = None
        if z is not None:
            z_reshaped = z.reshape(batch, nchunks, chunk_size, nheads, headdim)
            z_permuted = z_reshaped.permute(4, 2, 1, 3, 0)

        # dt: already in io_dtype from cumsum kernel
        delta_permuted = dt_processed.permute(3, 2, 1, 0)  # (L, C, EH, B)

        # dA_cumsum: (B, EH, C, L) -> (L, C, EH, B)
        assert dA_cumsum.dtype == cutlass_torch.dtype(self._cumsum_dtype), (
            f"dA_cumsum dtype {dA_cumsum.dtype} doesn't match "
            f"cumsum_dtype {self._cumsum_dtype}"
        )
        cumsum_delta_permuted = dA_cumsum.permute(3, 2, 1, 0)

        # B: (B, seqlen, G, N) -> (L, N, C, G, B)
        B_reshaped = B.reshape(batch, nchunks, chunk_size, ngroups, dstate)
        b_permuted = B_reshaped.permute(2, 4, 1, 3, 0)

        # C: (B, seqlen, G, N) -> (L, N, C, G, B)
        C_reshaped = C.reshape(batch, nchunks, chunk_size, ngroups, dstate)
        c_permuted = C_reshaped.permute(2, 4, 1, 3, 0)

        # D tensor: reshape to match kernel layout
        d_tensor = None
        if self._has_d and D is not None:
            if self._d_has_hdim:
                if D.dim() == 1:
                    # (nheads,) -> (headdim, nheads): broadcast must be materialized
                    # (TVM-FFI enforces stride_order=(0,1), so dim 0 must be stride 1)
                    # it's a copy, but a small one.
                    # afaik no inference framework really hits this case
                    d_tensor = D.unsqueeze(1).expand(-1, headdim).contiguous().t()
                else:
                    # (nheads, headdim) -> (headdim, nheads): view, no copy
                    d_tensor = D.t()
            else:
                if D.dim() == 2:
                    # CuTe requires the head dimension to be contiguous even
                    # when the public API accepts D with a trailing singleton.
                    d_tensor = D[:, 0].unsqueeze(0).contiguous()  # (1, nheads)
                else:
                    d_tensor = D.unsqueeze(0)  # (1, nheads)

        # init_states: (B, EH, D, N) -> (N, D, EH, B)
        init_states_permuted = None
        if self._has_init_states and initial_states is not None:
            init_states_permuted = initial_states.permute(3, 2, 1, 0)

        # out: (B, EH, D, C, L) -> (L, D, C, EH, B)
        assert out.dtype == io_torch_dtype, (
            f"out dtype {out.dtype} doesn't match {io_torch_dtype}"
        )
        y_permuted = out.permute(4, 2, 3, 1, 0)

        # fstate: allocate (B, EH, D, N), pass permuted (N, D, EH, B) to kernel
        fstate_batch = initial_states.shape[0] if initial_states is not None else batch
        fstate_torch = self._get_or_alloc_fstate(fstate_batch)
        fstate_permuted = fstate_torch.permute(3, 2, 1, 0)

        # Varlen metadata: seq_chunk_cumsum maps sequence IDs to logical chunk ranges.
        # It can be pre-computed by the caller via compute_seq_chunk_cumsum().
        num_seqs = 0

        if (
            seq_idx is not None
            and chunk_indices is not None
            and chunk_offsets is not None
        ):
            num_seqs = initial_states.shape[0]
            if seq_chunk_cumsum is None or update_seq_chunk_cumsum:
                seq_chunk_cumsum = self.compute_seq_chunk_cumsum(
                    seq_idx,
                    chunk_indices,
                    chunk_offsets,
                    chunk_size,
                    num_seqs,
                    seq_chunk_cumsum,
                )

        num_logical_chunks = (
            len(chunk_indices) if chunk_indices is not None else nchunks
        )

        self._compiled_kernel(
            x_permuted,
            cumsum_delta_permuted,
            delta_permuted,
            b_permuted,
            c_permuted,
            y_permuted,
            init_states_permuted,
            fstate_permuted,
            d_tensor,
            z_permuted,
            seq_idx,
            chunk_indices,
            chunk_offsets,
            seq_chunk_cumsum,
            Int32(num_logical_chunks),
            Int32(num_seqs),
        )

        out_view = out.permute(0, 3, 4, 1, 2).reshape(
            batch,
            seqlen,
            nheads,
            headdim,
        )
        # fstate_torch is (B, EH, D, N) — already in the expected return layout
        fstate_out = fstate_torch if return_final_states else None
        return out_view, fstate_out


@dataclass(frozen=True)
class _SSDCombinedRunnerConfig:
    """Immutable constructor configuration for the functional API cache."""

    chunk_size: int
    nheads: int
    headdim: int
    dstate: int
    ngroups: int
    io_dtype: torch.dtype
    state_dtype: torch.dtype
    has_d: bool
    d_has_hdim: bool
    has_initial_states: bool
    has_varlen: bool
    has_z: bool
    seq_idx_dtype: torch.dtype
    backend: str


@functools.lru_cache(maxsize=64)
def _get_ssd_combined_runner(
    device_index: int,
    cuda_stream: int,
    config: _SSDCombinedRunnerConfig,
) -> SSDCombined:
    """Return a process-local runner isolated by device, stream, and config."""

    # ``cuda_stream`` participates in the cache key even though construction
    # itself only needs the device. Runner workspaces are mutable, so sharing
    # one across concurrently active streams would make reuse unsafe. Streams
    # are created and destroyed over a process lifetime, so the cache is
    # bounded; an evicted runner is rebuilt on its next call.
    with torch.cuda.device(device_index):
        return SSDCombined(
            config.chunk_size,
            config.nheads,
            config.headdim,
            config.dstate,
            config.ngroups,
            io_dtype=config.io_dtype,
            state_dtype=config.state_dtype,
            has_d=config.has_d,
            d_has_hdim=config.d_has_hdim,
            has_initial_states=config.has_initial_states,
            has_varlen=config.has_varlen,
            has_z=config.has_z,
            seq_idx_dtype=config.seq_idx_dtype,
            backend=config.backend,
        )


@flashinfer_api(trace=ssd_combined_trace_dispatch)
def ssd_combined_fwd(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: Optional[torch.Tensor] = None,
    z: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    dt_softplus: bool = False,
    dt_limit: Tuple[float, float] = (0.0, float("inf")),
    initial_states: Optional[torch.Tensor] = None,
    seq_idx: Optional[torch.Tensor] = None,
    chunk_indices: Optional[torch.Tensor] = None,
    chunk_offsets: Optional[torch.Tensor] = None,
    seq_chunk_cumsum: Optional[torch.Tensor] = None,
    update_seq_chunk_cumsum: bool = False,
    checkpoint_token_indices: Optional[torch.Tensor] = None,
    checkpoint_state_slots: Optional[torch.Tensor] = None,
    checkpoint_states: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    return_final_states: bool = True,
    num_seqs: Optional[int] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    state_dtype: Optional[torch.dtype] = None,
    final_states: Optional[torch.Tensor] = None,
    initial_state_slots: Optional[torch.Tensor] = None,
    final_state_slots: Optional[torch.Tensor] = None,
    initial_state_flags: Optional[torch.Tensor] = None,
    null_slot_id: int = -1,
    backend: str = "auto",
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run the Mamba2 SSDCombined forward pass.

    Args:
        x: BF16 input tensor of shape
            ``[batch, seqlen, nheads, headdim]``; any positive ``seqlen`` is
            accepted (a partial trailing 128-token chunk is handled in-kernel;
            a call shorter than one chunk binds the caller's tensors directly,
            TMA zero-filling the rows past ``seqlen`` and clipping the store).
        dt: Per-token step sizes of shape ``[batch, seqlen, nheads]``.
        A: Float32 state-transition coefficients of shape ``[nheads]``.
        B: BF16 input projection of shape
            ``[batch, seqlen, ngroups, dstate]``.
        C: BF16 output projection with the same shape as ``B``.
        D: Optional BF16 skip coefficient with shape ``[nheads]`` or
            ``[nheads, headdim]``.
        z: Optional BF16 gating tensor with the same shape as ``x``.
        dt_bias: Optional step-size bias of shape ``[nheads]``.
        dt_softplus: Whether to apply softplus to ``dt + dt_bias``.
        dt_limit: Inclusive lower and upper limits for processed step sizes.
        initial_states: Optional BF16, FP16, or FP32 initial states of shape
            ``[num_seqs, nheads, headdim, dstate]`` in packed-varlen mode, or
            ``[batch, nheads, headdim, dstate]`` in batched mode. Its dtype
            must match ``state_dtype`` when that is given and otherwise
            selects the state dtype. When omitted in packed-varlen mode the
            scan starts from zero state and the sequence count comes from
            ``seq_chunk_cumsum`` or ``num_seqs``.
        seq_idx: Optional int32 or int64 packed-sequence IDs of shape
            ``[batch, seqlen]``.
        chunk_indices: Optional int32 physical-chunk index for every logical
            packed-varlen segment.
        chunk_offsets: Optional int32 in-chunk start offset for every logical
            packed-varlen segment.
        seq_chunk_cumsum: Optional caller-owned int32 tensor of shape
            ``[num_seqs + 1]``. It is treated as precomputed unless
            ``update_seq_chunk_cumsum`` is true; when omitted, the runner
            computes an internal buffer.
        update_seq_chunk_cumsum: Whether to recompute ``seq_chunk_cumsum`` into
            the supplied tensor.
        checkpoint_token_indices: Optional contiguous int32 vector containing
            one exclusive checkpoint token boundary per sequence. Batched
            boundaries are sequence-relative and packed-varlen boundaries are
            absolute; negative entries disable capture.
        checkpoint_state_slots: Optional contiguous int32 vector mapping each
            sequence to a row in ``checkpoint_states``. Negative entries
            disable capture. In a state-slot call it may be strided and an
            entry equal to ``null_slot_id`` disables capture too.
        checkpoint_states: Optional caller-owned contiguous checkpoint output
            with shape ``[num_checkpoints, nheads, headdim, dstate]`` and the
            selected state dtype. All three checkpoint arguments must be
            supplied together. In a state-slot call it is a state pool (it
            may be the initial and / or final pool tensor; its rows disjoint
            from every initial and final row of the call). See
            :meth:`SSDCombined.run`.
        out: Optional caller-owned contiguous token-major output storage with
            shape ``[batch, seqlen, nheads, headdim]``, written directly by the
            kernels. A fresh tensor is allocated when omitted.
        return_final_states: Whether to return the final state for every batch
            element or packed sequence.
        num_seqs: Optional packed-sequence count for varlen mode without
            ``initial_states`` and without ``seq_chunk_cumsum``.
        cu_seqlens: Optional int32 cumulative token offsets ``[num_seqs + 1]``
            on the device: the packed-varlen form in which the kernels derive
            the segment metadata themselves (no ``chunk_indices`` /
            ``chunk_offsets``; ``seq_idx`` optional).  See
            :meth:`SSDCombined.run`.
        state_dtype: Optional state dtype (``torch.bfloat16``,
            ``torch.float16`` or ``torch.float32``) of the initial, final and
            checkpoint states.  When omitted it is taken from
            ``initial_states``, else ``final_states``, else
            ``checkpoint_states``, else ``torch.bfloat16``.  Every given state
            tensor must have this dtype.
        final_states: Optional caller-owned contiguous final-state output of
            shape ``[num_seqs, nheads, headdim, dstate]`` with the state
            dtype, written in place and returned.  It requires
            ``return_final_states=True`` and must not overlap
            ``initial_states`` or ``checkpoint_states``.  Without it the
            final states are allocated per call; with
            ``return_final_states=False`` no final-state storage is
            allocated.
        initial_state_slots: Optional int32 ``[num_seqs]`` vector
            (packed-varlen mode), possibly strided (a column of a slot
            table).  With it ``initial_states`` is a state pool
            ``[num_slots, nheads, headdim, dstate]`` (rows may be strided;
            16-byte aligned base and row stride) and sequence ``i`` starts
            from row ``initial_state_slots[i]``; -1, ``null_slot_id`` or any
            slot outside ``[0, num_slots)`` starts from zero state.  See
            :meth:`SSDCombined.run`.
        final_state_slots: Optional int32 ``[num_seqs]`` vector
            (packed-varlen mode), possibly strided.  With it ``final_states``
            is a state pool and sequence ``i`` stores its final state to row
            ``final_state_slots[i]``; -1, ``null_slot_id`` or any slot
            outside ``[0, num_slots)`` stores nothing.  ``final_states`` may
            be the ``initial_states`` pool when both slot vectors are given.
        initial_state_flags: Optional contiguous bool or uint8 ``[num_seqs]``
            vector (requires ``initial_state_slots``): a sequence whose flag
            is 0 starts from zero state whatever its initial slot.
        null_slot_id: The "no row" slot value of a state-slot call: -1
            (default) or a row index, e.g. 0 for a cache whose row 0 is a
            placeholder block.  When not -1, every state side the call binds
            needs a slot vector (a dense initial or returned final side
            raises ``ValueError``); checkpoint slots equal to it are skipped.
        backend: Backend selection: ``"auto"`` (default), ``"cake"`` (Blackwell
            SM100/SM103/SM107/SM110), or ``"sm90_cuda"`` (experimental Hopper
            SM90a backend under :mod:`flashinfer.experimental.sm90_ssd_combined`).
            Explicit ``backend="sm90_cuda"`` needs no environment variable and
            emits :class:`~flashinfer.api_logging.ExperimentalWarning` once;
            ``backend="auto"`` selects ``"sm90_cuda"`` on SM90a only when
            ``FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1`` is set.  On
            ``"sm90_cuda"``, packed-varlen ``cu_seqlens`` / ``seq_idx`` values
            are preprocessed on-device without host synchronization (for CUDA
            Graph capture); malformed metadata is memory-safe but yields
            undefined outputs and final states.

    Returns:
        A pair containing the token-major output ``out`` with shape
        ``[batch, seqlen, nheads, headdim]`` and either final states of shape
        ``[num_seqs, nheads, headdim, dstate]`` (``final_states`` itself when
        given, the pool with ``final_state_slots``) or ``None`` when
        ``return_final_states`` is false.
    """

    if backend not in ("auto", "cake", "sm90_cuda"):
        raise ValueError(
            f"ssd_combined_fwd backend must be 'auto', 'cake', or 'sm90_cuda', "
            f"got {backend!r}"
        )

    if state_dtype is None:
        state_dtype = next(
            (
                states.dtype
                for states in (initial_states, final_states, checkpoint_states)
                if states is not None
            ),
            torch.bfloat16,
        )
    elif state_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(
            "state_dtype must be torch.bfloat16, torch.float16 or "
            f"torch.float32, got {state_dtype}"
        )
    for name, states in (
        ("initial_states", initial_states),
        ("final_states", final_states),
        ("checkpoint_states", checkpoint_states),
    ):
        if states is not None and states.dtype != state_dtype:
            raise ValueError(
                f"{name} dtype {states.dtype} doesn't match state_dtype {state_dtype}"
            )

    use_sm90_cuda = False
    if backend == "sm90_cuda" or (
        backend == "auto"
        and isinstance(x, torch.Tensor)
        and x.is_cuda
        and is_sm90a_supported(x.device)
    ):
        from ..experimental.sm90_ssd_combined.support import (
            sm90_ssd_combined_requirement,
        )

        supported = sm90_ssd_combined_requirement(
            x,
            dt,
            A,
            B,
            C,
            D=D,
            z=z,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            initial_states=initial_states,
            seq_idx=seq_idx,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            seq_chunk_cumsum=seq_chunk_cumsum,
            update_seq_chunk_cumsum=update_seq_chunk_cumsum,
            checkpoint_token_indices=checkpoint_token_indices,
            checkpoint_state_slots=checkpoint_state_slots,
            checkpoint_states=checkpoint_states,
            out=out,
            return_final_states=return_final_states,
            num_seqs=num_seqs,
            cu_seqlens=cu_seqlens,
            state_dtype=state_dtype,
            final_states=final_states,
            initial_state_slots=initial_state_slots,
            final_state_slots=final_state_slots,
            initial_state_flags=initial_state_flags,
            null_slot_id=null_slot_id,
            backend=backend,
        )
        if supported:
            if backend == "auto":
                require_experimental_auto_backends("ssd_combined_fwd -> sm90_cuda")
                warn_experimental_backend_once(
                    "ssd_combined_fwd", "sm90_cuda", automatic=True
                )
            else:
                warn_experimental_backend_once("ssd_combined_fwd", "sm90_cuda")
            use_sm90_cuda = True

    if use_sm90_cuda:
        from ..experimental.sm90_ssd_combined import sm90_ssd_combined_fwd

        return sm90_ssd_combined_fwd(
            x,
            dt,
            A,
            B,
            C,
            D=D,
            z=z,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            initial_states=initial_states,
            out=out,
            final_states=final_states,
            return_final_states=return_final_states,
            state_dtype=state_dtype,
            cu_seqlens=cu_seqlens,
            seq_idx=seq_idx,
            num_seqs=num_seqs,
        )

    _, _, nheads, headdim = x.shape
    _, _, ngroups, dstate = B.shape
    config = _SSDCombinedRunnerConfig(
        chunk_size=128,
        nheads=nheads,
        headdim=headdim,
        dstate=dstate,
        ngroups=ngroups,
        io_dtype=x.dtype,
        state_dtype=state_dtype,
        has_d=D is not None,
        d_has_hdim=D is not None and D.ndim == 2,
        has_initial_states=initial_states is not None,
        has_varlen=seq_idx is not None or cu_seqlens is not None,
        has_z=z is not None,
        seq_idx_dtype=seq_idx.dtype if seq_idx is not None else torch.int64,
        backend="cake",
    )
    device_index = x.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    with torch.cuda.device(device_index):
        cuda_stream = int(torch.cuda.current_stream(device_index).cuda_stream)
        runner = _get_ssd_combined_runner(device_index, cuda_stream, config)
    return runner.run(
        x,
        dt,
        A,
        B,
        C,
        D=D,
        z=z,
        dt_bias=dt_bias,
        dt_softplus=dt_softplus,
        dt_limit=dt_limit,
        initial_states=initial_states,
        seq_idx=seq_idx,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        seq_chunk_cumsum=seq_chunk_cumsum,
        update_seq_chunk_cumsum=update_seq_chunk_cumsum,
        checkpoint_token_indices=checkpoint_token_indices,
        checkpoint_state_slots=checkpoint_state_slots,
        checkpoint_states=checkpoint_states,
        out=out,
        return_final_states=return_final_states,
        num_seqs=num_seqs,
        cu_seqlens=cu_seqlens,
        final_states=final_states,
        initial_state_slots=initial_state_slots,
        final_state_slots=final_state_slots,
        initial_state_flags=initial_state_flags,
        null_slot_id=null_slot_id,
    )
