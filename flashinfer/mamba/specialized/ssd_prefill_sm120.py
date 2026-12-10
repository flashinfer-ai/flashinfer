"""Specialized Mamba2 SSD chunk-scan prefill for SM120 (RTX PRO 6000):
chunk_size=128, headdim=64, dstate=128, ngroups=8, 64 or 128 heads, bf16 io
with fp32 state/accumulation, ``dt_softplus``, no z.  One call serves a
packed stream of one or more sequences (``cu_seqlens``, batch dimension 1),
with optional dense per-sequence ``initial_states`` and returned per-sequence
final states in bf16 or fp32.

This is an agent-generated kernel (CUDA, tvm-ffi destination-passing entry,
JIT-built for ``sm_120a``): a cooperative persistent-CTA design that keeps the
SSM state in fp32 registers (bf16 ``mma.sync`` with fp32 accumulation) and
runs the whole scan in one launch. The state a later 64-row window reads is
passed as two bf16 planes (the rounded value and its rounding residual), so
the carried state keeps about 16 significant bits where a single bf16 image
keeps 8.
``SSDCombined`` refuses SM120 outright today
("requires datacenter Blackwell ... for tcgen05 MMA"); this backend is the
first FlashInfer-resident SSD prefill path on that arch.

Dispatch follows the specialized-backend pattern (PR #5667): it serves
``SSDCombined`` through ``backend="auto"`` (routes here on SM120 only when
the constructor geometry and the per-call form match the dispatch surface in
``ssd_prefill_sm120_workload.json``) or an explicit ``backend="specialized"``;
an explicitly selected other backend is never swapped, and off-surface
``auto`` keeps today's refusal (fail-closed — no composable in-tree path
exists for this op on SM120). ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1``
(read at call time) disables the backend entirely. Guard order: GPU-free
checks (kill switch, dtype, geometry, layout, call form) -> device guards
(compute capability, CUDA-graph warm state). Every refusal is counted in
``fallback_reasons``.

The sequence length is a runtime value (the kernel is varlen/ragged by
construction): the dispatch surface constrains geometry and call form, never
an exact-T list.
"""

import functools
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

from ...jit import env as jit_env
from ...jit.core import JitSpec, gen_jit_spec
from ...utils import get_compute_capability

logger = logging.getLogger(__name__)

# Kill switch shared by FlashInfer's specialized kernels: read at CALL time.
_DISABLE_ENV = "FLASHINFER_SPECIALIZED_KERNEL_DISABLE"

_WORKLOAD_FILE = "ssd_prefill_sm120_workload.json"

# (device_index, nheads, native entry) triples that ran eagerly once; the
# entry is the value of ``_sequence_form``.
_warmed: set = set()
# The native module binds per-kernel launch state (shared-memory opt-in,
# cooperative residency) to the first CUDA device that runs it; the guard
# refuses any other device instead of launching against that state.
_native_device: Optional[int] = None
_allowlist_cache: Optional[dict] = None

_stats: Dict[str, Any] = {
    "calls": 0,
    "specialized_dispatches": 0,
    # Dispatches that used the sequence/state entry (cu_seqlens with more or
    # fewer than one sequence, initial or final states, fp32 dt_bias, or a
    # token-strided x / dt / B / C).
    "sequence_form_dispatches": 0,
    # Dispatches that read a token-strided x / dt / B / C in place.
    "strided_input_dispatches": 0,
    # Calls with an x / dt / B / C view the kernel cannot read in place
    # (see ``_reads_in_place``), which was copied to contiguous storage.
    "strided_input_copies": 0,
    "fallback_dispatches": 0,
    "fallback_reasons": {},
}

# Flags of the native ``run_seq`` entry (mirrors the SF_* enum in the source).
_SF_INIT, _SF_FINAL, _SF_CU = 1, 2, 16
_STATE_DTYPES = (torch.bfloat16, torch.float32)


def _bump_fallback(reason: str) -> str:
    _stats["fallback_dispatches"] += 1
    reasons = _stats["fallback_reasons"]
    reasons[reason] = reasons.get(reason, 0) + 1
    return reason


def _load_allowlist() -> Optional[dict]:
    """Load the dispatch surface; ``None`` => never dispatch."""
    global _allowlist_cache
    if _allowlist_cache is not None:
        return _allowlist_cache
    try:
        payload = json.loads((Path(__file__).parent / _WORKLOAD_FILE).read_text())
        geo = payload["geometry"]
        _allowlist_cache = {
            "min_cc": tuple(int(v) for v in payload["min_compute_capability"]),
            "max_cc": tuple(int(v) for v in payload["max_compute_capability"]),
            "chunk_size": int(geo["chunk_size"]),
            "headdim": int(geo["headdim"]),
            "dstate": int(geo["dstate"]),
            "ngroups": int(geo["ngroups"]),
            "nheads": frozenset(int(v) for v in geo["nheads_allowlist"]),
        }
    except (
        FileNotFoundError,
        json.JSONDecodeError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        logger.warning(
            "flashinfer.mamba specialized SSD prefill: workload allowlist "
            "unavailable, backend disabled: %s",
            exc,
        )
        _allowlist_cache = None
    return _allowlist_cache


def specialized_ssd_prefill_stats() -> dict:
    """Diagnostics: dispatch counters and the dispatch surface."""
    allow = _load_allowlist()
    return {
        **_stats,
        "fallback_reasons": dict(_stats["fallback_reasons"]),
        # Shallow copy: handing out the live dict would let a diagnostics
        # consumer mutate the dispatch surface the guards read (its values
        # are immutable, so a shallow copy suffices).
        "allowlist": dict(allow) if allow is not None else None,
        "warmed": sorted(_warmed),
        "kill_switch_env": _DISABLE_ENV,
    }


def gen_specialized_ssd_prefill_sm120_module() -> JitSpec:
    src_dir = jit_env.FLASHINFER_CSRC_DIR / "specialized_mamba2_ssd_prefill_sm120"
    sources = sorted(Path(src_dir).glob("*.cu"))
    return gen_jit_spec(
        "specialized_mamba2_ssd_prefill_sm120",
        sources,
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            "-std=c++17",
            "--pre-include=cooperative_groups.h,mutex,tvm/ffi/extra/cuda/base.h",
            # single-token form REQUIRED: cpp_ext only treats "-gencode=..."
            # as a module arch override; the kernel's dynamic-smem sizing and
            # cooperative residency math assume the sm_120a target.
            "-gencode=arch=compute_120a,code=sm_120a",
        ],
        extra_ldflags=["-lcuda"],
    )


@functools.cache
def _get_cuda_module():
    return gen_specialized_ssd_prefill_sm120_module().build_and_load()


def _kernel_entry():
    """The DPS kernel entry (JIT/module load happens here — never under
    CUDA-graph capture, which the guard's warmed rule already prevents)."""
    return _get_cuda_module().run


def _kernel_entry_seq():
    """The sequence/state entry: ``run`` plus cu_seqlens, initial_states,
    final_states and a flag word."""
    return _get_cuda_module().run_seq


def construction_supported(
    *,
    chunk_size: int,
    nheads: int,
    headdim: int,
    dstate: int,
    ngroups: int,
    io_dtype: torch.dtype,
    has_d: bool,
    d_has_hdim: bool,
    has_z: bool,
    has_initial_states: bool = False,
    state_dtype: torch.dtype = torch.bfloat16,
) -> Optional[str]:
    """Constructor-time (GPU-free) half of the guard: ``None`` when the
    specialized backend can serve instances with this geometry, else the
    refusal reason."""
    allow = _load_allowlist()
    if allow is None:
        return "allowlist_unavailable"
    if os.environ.get(_DISABLE_ENV, "0") == "1":
        return "kill_switch"
    if chunk_size != allow["chunk_size"]:
        return "chunk_size"
    if headdim != allow["headdim"] or dstate != allow["dstate"]:
        return "head_geometry"
    if ngroups != allow["ngroups"]:
        return "ngroups"
    if nheads not in allow["nheads"]:
        return "nheads_off_allowlist"
    if io_dtype != torch.bfloat16:
        return "io_dtype"
    if not has_d or d_has_hdim:
        return "d_form"
    if has_z:
        return "z_unsupported"
    # Dense per-sequence initial states are served; the state dtype matters
    # only to calls that pass initial states or ask for final states.
    del has_initial_states
    if state_dtype not in _STATE_DTYPES:
        return "state_dtype"
    return None


@functools.cache
def _device_cc(device_index: int) -> Tuple[int, int]:
    return get_compute_capability(torch.device("cuda", device_index))


@functools.cache
def _device_sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _reads_in_place(t: torch.Tensor, vector_rows: bool) -> bool:
    """Whether the kernel can read ``t`` (``[1, seqlen, ...]``) without a
    copy: contiguous, or a token-strided view whose trailing dimensions are
    packed, such as a last-axis slice of a wider ``[1, seqlen, width]``
    activation.  ``vector_rows`` (``x``, ``B``, ``C``): rows are read with
    16-byte operations, so the token stride and the first element must be
    16-byte aligned."""
    if t.is_contiguous():
        return True
    if t.dim() < 2:
        return False
    strides, shape = t.stride(), t.shape
    inner = 1
    for k in range(t.dim() - 1, 1, -1):
        if shape[k] != 1 and strides[k] != inner:
            return False
        inner *= shape[k]
    row = strides[1]
    if row < inner or row >= 2**31:
        return False
    if vector_rows and (row * t.element_size() % 16 != 0 or t.data_ptr() % 16 != 0):
        return False
    return True


def _span_bytes(t: torch.Tensor) -> int:
    """Bytes from the first element of ``t`` to one past its last."""
    if t.numel() == 0 or t.is_contiguous():
        return t.numel() * t.element_size()
    last = sum((n - 1) * abs(st) for n, st in zip(t.shape, t.stride(), strict=True))
    return (last + 1) * t.element_size()


def _sequence_form(
    dt_bias: Optional[torch.Tensor],
    initial_states: Optional[torch.Tensor],
    return_final_states: bool,
    cu_seqlens: Optional[torch.Tensor],
    strided: bool = False,
) -> int:
    """The native entry a call needs: 0 the plain entry, 1 the sequence/state
    entry, 2 the sequence/state entry reading token-strided inputs in place.
    A ``cu_seqlens`` of exactly two offsets with nothing else is the legacy
    single-sequence form (its offsets are trusted as ``[0, T]``)."""
    if strided:
        return 2
    return int(
        initial_states is not None
        or return_final_states
        or (cu_seqlens is not None and cu_seqlens.numel() != 2)
        or (dt_bias is not None and dt_bias.dtype == torch.float32)
    )


def _guard_call(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: Optional[torch.Tensor],
    z: Optional[torch.Tensor],
    dt_bias: Optional[torch.Tensor],
    dt_softplus: bool,
    dt_limit: Tuple[float, float],
    initial_states: Optional[torch.Tensor],
    out: Optional[torch.Tensor],
    return_final_states: bool,
    num_seqs: Optional[int],
    cu_seqlens: Optional[torch.Tensor],
    extras_none: bool,
    geo: Tuple[int, int, int, int],
    has_initial_states: bool = False,
    state_dtype: torch.dtype = torch.bfloat16,
    strided: bool = False,
) -> Optional[str]:
    """Per-call half of the guard; ``None`` when servable.  ``x``, ``dt``,
    ``B`` and ``C`` are checked after any view the kernel cannot read in
    place has been copied; ``strided`` says that at least one of them is a
    token-strided view and that the dispatcher has checked every such view
    with ``_reads_in_place``."""
    if os.environ.get(_DISABLE_ENV, "0") == "1":
        return "kill_switch"
    allow = _load_allowlist()
    if allow is None:
        return "allowlist_unavailable"
    chunk_size, nheads, headdim, dstate = geo
    # --- GPU-free call-form checks ---
    if not extras_none:
        return "unsupported_call_arguments"
    if z is not None:
        return "z_unsupported"
    if not dt_softplus:
        return "dt_softplus_required"
    if not (dt_limit[0] == 0.0 and dt_limit[1] == float("inf")):
        return "dt_limit"
    if D is None or dt_bias is None:
        return "d_dt_bias_required"
    if x.ndim != 4 or x.shape[0] != 1:
        return "batch_form"
    count = 1
    if cu_seqlens is not None:
        # Metadata-only checks (never a device sync): the documented device
        # int32 offset-vector form.  The offsets themselves are read on the
        # device; the kernel clamps them into [0, T], and a two-offset
        # vector without state arguments is trusted as [0, T].
        if (
            cu_seqlens.dim() != 1
            or cu_seqlens.numel() < 2
            or cu_seqlens.dtype != torch.int32
            or cu_seqlens.device != x.device
            or not cu_seqlens.is_contiguous()
        ):
            return "cu_seqlens_form"
        count = cu_seqlens.numel() - 1
    if num_seqs is not None and num_seqs != count:
        return "num_seqs_mismatch"
    if initial_states is not None:
        if not has_initial_states:
            return "initial_states_without_constructor_flag"
        if (
            initial_states.shape != (count, nheads, headdim, dstate)
            or initial_states.dtype != state_dtype
            or not initial_states.is_contiguous()
            or initial_states.device != x.device
        ):
            return "initial_states_form"
    if (initial_states is not None or return_final_states) and (
        state_dtype not in _STATE_DTYPES
    ):
        return "state_dtype"
    T = x.shape[1]
    if T < 1:
        return "empty_sequence"
    if x.shape[2] != nheads or x.shape[3] != headdim:
        return "x_geometry"
    if x.dtype != torch.bfloat16 or not (strided or x.is_contiguous()):
        return "x_form"
    if (
        dt.shape != (1, T, nheads)
        or dt.dtype != torch.bfloat16
        or not (strided or dt.is_contiguous())
    ):
        return "dt_form"
    if A.shape != (nheads,) or A.dtype != torch.float32 or not A.is_contiguous():
        return "a_form"
    ng = allow["ngroups"]
    if (
        B.shape != (1, T, ng, dstate)
        or B.dtype != torch.bfloat16
        or not (strided or B.is_contiguous())
    ):
        return "b_form"
    if (
        C.shape != (1, T, ng, dstate)
        or C.dtype != torch.bfloat16
        or not (strided or C.is_contiguous())
    ):
        return "c_form"
    if D.shape != (nheads,) or D.dtype != torch.bfloat16 or not D.is_contiguous():
        return "d_form"
    if (
        dt_bias.shape != (nheads,)
        or dt_bias.dtype not in (torch.bfloat16, torch.float32)
        or not dt_bias.is_contiguous()
    ):
        return "dt_bias_form"
    if out is not None and (
        out.shape != (1, T, nheads, headdim)
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
        or out.device != x.device
    ):
        return "out_form"
    # --- GPU-free pointer checks (placement, alignment, aliasing) ---
    if x.device.type != "cuda":
        return "device_mismatch"
    for t in (dt, A, B, C, D, dt_bias):
        if t.device != x.device:
            return "device_mismatch"
    # The kernel uses 16-byte vector memory operations and TMA tensor maps;
    # a storage-offset view can defeat the allocator's natural alignment.
    for t in (x, B, C):
        if t.data_ptr() % 16 != 0:
            return "alignment"
    if out is not None:
        if out.data_ptr() % 16 != 0:
            return "alignment"
        # Output stores must never land in memory an input still reads.
        o0 = out.data_ptr()
        o1 = o0 + out.numel() * out.element_size()
        inputs = [x, dt, A, B, C, D, dt_bias]
        if cu_seqlens is not None:
            inputs.append(cu_seqlens)
        if initial_states is not None:
            inputs.append(initial_states)
        for t in inputs:
            t0 = t.data_ptr()
            # Only a strided call can hold a view; the packed size is cheaper.
            t1 = t0 + (_span_bytes(t) if strided else t.numel() * t.element_size())
            if o0 < t1 and t0 < o1:
                return "out_overlap"
    # --- device guards ---
    cc = _device_cc(x.device.index)
    if not (allow["min_cc"] <= cc <= allow["max_cc"]):
        return "compute_capability"
    # The NH128 path is one cooperative launch of ``nheads + 8`` CTAs whose
    # shared-memory footprint caps residency at one CTA per SM, so a device
    # with fewer SMs can never hold the whole grid: refuse here instead of
    # letting the native residency check raise on every call.  (The NH64
    # path is a plain launch with no residency requirement.)  The native
    # kernel still enforces the exact occupancy envelope at first launch.
    if nheads >= 96 and _device_sm_count(x.device.index) < nheads + 8:
        return "insufficient_sm_count"
    if _native_device is not None and x.device.index != _native_device:
        return "native_state_other_device"
    # CUDA-graph rule: the first call of each entry JIT-compiles and
    # initializes its launch state on the host — never under capture.  Query
    # the capture state on the operand's device: the launch runs on that
    # device's current stream, not on the host-current device's.
    if x.device.index == torch.cuda.current_device():
        capturing = torch.cuda.is_current_stream_capturing()
    else:
        with torch.cuda.device(x.device):
            capturing = torch.cuda.is_current_stream_capturing()
    seq_form = _sequence_form(
        dt_bias, initial_states, return_final_states, cu_seqlens, strided
    )
    if capturing and (x.device.index or 0, nheads, seq_form) not in _warmed:
        return "capture_unwarmed"
    return None


def maybe_run_specialized(
    *,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: Optional[torch.Tensor],
    z: Optional[torch.Tensor],
    dt_bias: Optional[torch.Tensor],
    dt_softplus: bool,
    dt_limit: Tuple[float, float],
    initial_states: Optional[torch.Tensor],
    out: Optional[torch.Tensor],
    return_final_states: bool,
    num_seqs: Optional[int],
    cu_seqlens: Optional[torch.Tensor],
    extras_none: bool,
    geo: Tuple[int, int, int, int],
    has_initial_states: bool = False,
    state_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]], Optional[str]]:
    """Dispatch to the specialized kernel when the guard passes.

    Returns ``((out, final_states), None)`` when served: the token-major
    ``[1, seqlen, nheads, headdim]`` output and, with
    ``return_final_states=True``, a new ``[num_seqs, nheads, headdim,
    dstate]`` tensor in ``state_dtype`` (``None`` otherwise).  Returns
    ``(None, reason)`` with the reason recorded in ``fallback_reasons`` when
    the call is not served.

    ``x``, ``dt``, ``B`` and ``C`` may be token-strided views with packed
    trailing dimensions (last-axis slices of one ``[1, seqlen, width]``
    projection or activation): the kernel reads them in place.  Any other
    strided view (a transposed layout, a token stride that is not a multiple
    of 16 bytes for ``x`` / ``B`` / ``C``) is copied to contiguous storage
    first and counted in ``strided_input_copies``.
    """
    _stats["calls"] += 1
    # Views of the right dtype that the kernel cannot read in place are
    # copied; anything else is left for the guard to refuse by name.
    copied = strided = False
    if (
        os.environ.get(_DISABLE_ENV, "0") != "1"
        and extras_none
        and all(isinstance(t, torch.Tensor) for t in (x, dt, B, C))
        # The usual call is contiguous throughout: nothing to classify.
        and not (
            x.is_contiguous()
            and dt.is_contiguous()
            and B.is_contiguous()
            and C.is_contiguous()
        )
    ):
        views = []
        for i, t in enumerate((x, dt, B, C)):
            if t.dtype == torch.bfloat16 and not t.is_contiguous():
                if _reads_in_place(t, i != 1):
                    strided = True
                else:
                    t = t.contiguous()
                    copied = True
            views.append(t)
        x, dt, B, C = views
    reason = _guard_call(
        x,
        dt,
        A,
        B,
        C,
        D,
        z,
        dt_bias,
        dt_softplus,
        dt_limit,
        initial_states,
        out,
        return_final_states,
        num_seqs,
        cu_seqlens,
        extras_none,
        geo,
        has_initial_states,
        state_dtype,
        strided,
    )
    if reason is not None:
        return None, _bump_fallback(reason)
    T, nheads, headdim = x.shape[1], x.shape[2], x.shape[3]
    seq_form = _sequence_form(
        dt_bias, initial_states, return_final_states, cu_seqlens, strided
    )
    if out is None:
        out = torch.empty(
            (1, T, nheads, headdim), dtype=torch.bfloat16, device=x.device
        )
    final_states = None
    if strided:
        # Dropping the batch dimension keeps a view's token stride.
        operands = (x[0], dt[0], A, B[0], C[0], D, dt_bias, out[0])
    else:
        operands = (
            x.view(T, nheads, headdim),
            dt.view(T, nheads),
            A,
            B.view(T, B.shape[2], B.shape[3]),
            C.view(T, C.shape[2], C.shape[3]),
            D,
            dt_bias,
            out.view(T, nheads, headdim),
        )
    if seq_form:
        flags = 0
        count = 1
        if cu_seqlens is not None:
            flags |= _SF_CU
            count = cu_seqlens.numel() - 1
        if initial_states is not None:
            flags |= _SF_INIT
        if return_final_states:
            flags |= _SF_FINAL
            final_states = torch.empty(
                (count, nheads, headdim, geo[3]), dtype=state_dtype, device=x.device
            )
        # An absent tensor is never read natively; A stands in for it.
        _kernel_entry_seq()(
            *operands,
            cu_seqlens if cu_seqlens is not None else A,
            initial_states if initial_states is not None else A,
            final_states if final_states is not None else A,
            flags,
        )
        _stats["sequence_form_dispatches"] += 1
    else:
        _kernel_entry()(*operands)
    global _native_device
    _native_device = x.device.index
    _warmed.add((x.device.index or 0, nheads, seq_form))
    _stats["specialized_dispatches"] += 1
    if strided:
        _stats["strided_input_dispatches"] += 1
    if copied:
        _stats["strided_input_copies"] += 1
    return (out, final_states), None


def warmup(nheads: int, device=None) -> None:
    """Pre-build the module and run one eager call of each entry (plain,
    sequence/state, and sequence/state with token-strided inputs) for this
    head count (CUDA-graph rule: an unwarmed entry never dispatches under
    capture)."""
    global _native_device
    allow = _load_allowlist()
    if allow is None or nheads not in allow["nheads"]:
        return
    if os.environ.get(_DISABLE_ENV, "0") == "1":
        return
    if isinstance(device, int):  # 0 is a device index, never falsy
        device = torch.device("cuda", device)
    elif device is not None:
        device = torch.device(device)
        if device.type != "cuda":
            return
    if not torch.cuda.is_available():
        return
    if device is None or device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if _native_device is not None and device.index != _native_device:
        return
    cc = _device_cc(device.index)
    if not (allow["min_cc"] <= cc <= allow["max_cc"]):
        return
    # Mirror the dispatch guard's cooperative-residency refusal: warming the
    # NH128 variant on a device that cannot hold the whole grid would raise.
    if nheads >= 96 and _device_sm_count(device.index) < nheads + 8:
        return
    run, run_seq = _kernel_entry(), _kernel_entry_seq()
    hd, ds, ng = allow["headdim"], allow["dstate"], allow["ngroups"]
    T = allow["chunk_size"]
    x = torch.zeros(T, nheads, hd, dtype=torch.bfloat16, device=device)
    dt = torch.zeros(T, nheads, dtype=torch.bfloat16, device=device)
    A = -torch.ones(nheads, dtype=torch.float32, device=device)
    B = torch.zeros(T, ng, ds, dtype=torch.bfloat16, device=device)
    C = torch.zeros(T, ng, ds, dtype=torch.bfloat16, device=device)
    D = torch.zeros(nheads, dtype=torch.bfloat16, device=device)
    db = torch.zeros(nheads, dtype=torch.bfloat16, device=device)
    y = torch.empty(T, nheads, hd, dtype=torch.bfloat16, device=device)
    run(x, dt, A, B, C, D, db, y)
    run_seq(x, dt, A, B, C, D, db, y, A, A, A, 0)
    # Token-strided inputs: every second row of buffers twice as long.
    xs = torch.zeros(2 * T, nheads, hd, dtype=torch.bfloat16, device=device)[::2]
    dts = torch.zeros(2 * T, nheads, dtype=torch.bfloat16, device=device)[::2]
    bcs = torch.zeros(2 * T, ng, ds, dtype=torch.bfloat16, device=device)[::2]
    run_seq(xs, dts, A, bcs, bcs, D, db, y, A, A, A, 0)
    torch.cuda.synchronize(device)
    _native_device = device.index
    for entry in (0, 1, 2):
        _warmed.add((device.index or 0, nheads, entry))
