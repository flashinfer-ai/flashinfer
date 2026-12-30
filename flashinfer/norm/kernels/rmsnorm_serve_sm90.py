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

SM90 serve-shape RMSNorm fast path (H100/H200 decode-serve envelope)
====================================================================

An alternative 2D bf16 RMSNorm implementation for the launch-bound
decode-serve envelope on SM90, served through the ``"specialized"`` backend
of :func:`flashinfer.norm.rmsnorm` (#5667 pattern):

- ``backend="specialized"`` selects it explicitly; a call it cannot serve
  raises ``ValueError`` with the refusal reason (also recorded in the
  dispatch stats) — an explicitly selected backend never falls back; only
  ``"auto"`` routes around a refusal.
- ``backend="auto"`` (the default) routes to ``"specialized"`` only on the
  dispatch allowlist (``flashinfer/rmsnorm_serve_sm90_dispatch.json``), a
  per-width token cap for the hidden sizes that were measured: T <= 64 at
  H = 512; T <= 256 at H = 2056, 3080, 3840, 4608, 5888 and 6136; T <= 512
  at H = 2048, 2560, 2816, 3072, 3584, 4352, 4864, 5120 and 6144;
  otherwise among the named incumbents. Auto is purely a router and carries
  no behavior of its own: the specialized kernel returns the incumbent CuTe
  DSL kernel's bits (see below), so which of the two serves a row does not
  change the row's result.  A process-level ``{hidden: max tokens}`` table
  (:func:`rmsnorm_serve_auto_caps`, empty without an SM90 device) lets other
  devices and off-envelope shapes bypass the guard.
- ``backend="cuda"`` pins the legacy CUDA JIT norm kernel and
  ``backend="cute-dsl"`` the CuTe DSL kernels — the incumbent
  implementations; an explicitly selected backend is never silently
  swapped, and unknown names raise.

The kernel is a CuTe DSL kernel with one row per CTA, staged in registers.
It is generic over 16-byte-vectorizable H; the explicit backend admits H a
multiple of 8 in [512, 6144], and ``"auto"`` the measured widths listed
above.

Bitwise equality with the incumbent: ``"auto"`` picks between this kernel
and the incumbent CuTe DSL kernel (``"cute-dsl"``) by token count, so the
two must agree bit for bit or a row's output would depend on the batch it
arrives in.  This kernel therefore repeats the incumbent's arithmetic
exactly: the per-H plan (``_plan``) takes the incumbent's threads per row,
each of those threads accumulates its values in the incumbent's order in
one fused multiply-add chain, the lanes and warps are combined in the
incumbent's order, and the mean, the eps add, the reciprocal square root and
the output product are the incumbent's expressions.  The legacy ``"cuda"``
kernel is not bitwise equal to either (it sums in another order); ``"auto"``
never switches between it and this kernel, because every condition that
makes ``"auto"`` use ``"cuda"`` also makes it decline this kernel.

Kill switch: ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1`` (checked per call;
shared by FlashInfer's specialized kernels) disables this kernel:
``backend="auto"`` keeps the incumbent path, explicit
``backend="specialized"`` raises. ``FLASHINFER_SM90_SERVE_RMSNORM=0``
remains a deprecated kill alias for one release.  Any call outside the guard
(shape, dtype, layout, architecture, token count or CUDA-graph constraints
below) is likewise declined: ``"auto"`` routes it to the incumbent path,
explicit ``"specialized"`` raises with the reason.

Per-call cost: everything that cannot change between calls is resolved once
— whether a device is SM90 (first call per device), whether the DSL's
compile target can run on SM90 (first call per process) and the dispatch
allowlist (first call per process) — so a warm admitted call pays only the
tensor checks and the kill switch's two ``os.environ`` reads.

Programmatic dependent launch (PDL): the kernel honours ``rmsnorm``'s
``enable_pdl`` argument exactly as the incumbent kernels do. ``None`` (the
default) and ``True`` launch with PDL (every device this kernel serves is
SM90, which supports it); ``False`` launches without. With PDL the kernel
waits on the previous kernel before its first read and releases its
dependents after its last store, so launches queued back to back (a CUDA
graph, or eager calls behind other GPU work) overlap the way the incumbent's
do. The two launch modes are separate compiled kernels with the same
arithmetic: their outputs are bitwise identical.

CUDA-graph rules: the compiled kernel takes its stream from the caller's
current stream on every call (TVM-FFI env stream), so capture goes to the
capture stream; nothing is JIT-compiled under capture (an uncompiled
(H, dtype, PDL mode) during capture is declined — under ``"auto"`` the
incumbent path, which has the same no-JIT-under-capture discipline once
warmed, serves the call).
"""

import math
import operator
import os
from time import monotonic
from typing import Optional

import cuda.bindings.driver as cuda  # noqa: F401 (CUstream type for cute)
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import Float32, Int32, const_expr

from ..utils import warp_reduce
from .rmsnorm import RMSNormKernel

# Envelope of the explicit backend: the kernel's own guard relations
# (correctness stressed up to T=8192).
_GENERIC_H_MIN = 512
_GENERIC_H_MAX = 6144
_MAX_TOKENS = 8192
# backend="auto" admits a (H, T) cell only where the default caller measured
# not slower than the incumbent in every lens of an H100 sweep (27 widths,
# T = 1..512 in powers of two): eager wall time, eager device time, and
# CUDA-graph replay with the calls back to back and with another kernel
# between them, with PDL on and off. Only measured widths are listed, each
# with the largest T up to which every sampled T passed; a T at the edge that
# only ties is left out, and so is a width that is slower at T = 1 when
# replayed back to back (H = 520 to 1792 and 4096). The explicit specialist
# pin is not restricted by this table.
_AUTO_MAX_TOKENS_BY_H = {
    512: 64,
    2048: 512,
    2056: 256,
    2560: 512,
    2816: 512,
    3072: 512,
    3080: 256,
    3584: 512,
    3840: 256,
    4352: 512,
    4608: 256,
    4864: 512,
    5120: 512,
    5888: 256,
    6136: 256,
    6144: 512,
}

# Deprecated kill alias ("0"), kept for one release.
_ENV_VAR = "FLASHINFER_SM90_SERVE_RMSNORM"
# Kill switch shared by FlashInfer's specialized kernels (read per call).
_SPECIALIZED_KERNEL_DISABLE_ENV = "FLASHINFER_SPECIALIZED_KERNEL_DISABLE"
# Backends of flashinfer.norm.rmsnorm, as plain strings (#5667): "specialized"
# is the SM90 serve-shape fast path; the two incumbent implementations are
# "cuda" (the legacy CUDA JIT norm kernel) and "cute-dsl" (the CuTe DSL
# kernels); "auto" is purely a router over the named backends. An explicitly
# selected backend is never silently swapped.
RMSNORM_BACKENDS = ("auto", "specialized", "cuda", "cute-dsl")
_DISPATCH_FILE = "rmsnorm_serve_sm90_dispatch.json"

# calls counts attributed dispatches plus recorded explicit specialist
# refusals. A consulted auto decline is attributed to its incumbent, not
# counted twice. Auto calls that never consult the specialist are excluded.
_stats: dict = {
    "calls": 0,
    "backend_dispatches": {"specialized": 0, "cuda": 0, "cute-dsl": 0},
    "fallback_reasons": {},
}


def _fallback(reason):
    # Record the decline reason. Under backend="auto" the call will be served
    # by an incumbent backend (the dispatcher attributes it, "cuda" or
    # "cute-dsl", via record_incumbent_dispatch once it knows which
    # implementation ran). Explicit backend="specialized" never falls back:
    # every decline site prefixes the reason with the requested backend, so
    # refuse loudly here.
    _stats["fallback_reasons"][reason] = _stats["fallback_reasons"].get(reason, 0) + 1
    if reason.startswith("specialized:"):
        _stats["calls"] += 1
        raise ValueError(
            f"rmsnorm backend='specialized' cannot serve this call "
            f"({reason.split(': ', 1)[1]}); an explicitly selected backend "
            "never falls back — use backend='auto', 'cuda' or 'cute-dsl'"
        )


def record_incumbent_dispatch(impl: str) -> None:
    """Count a submitted incumbent pin or consulted auto fallback."""
    _stats["calls"] += 1
    _stats["backend_dispatches"][impl] += 1


def _capturing_on(device: torch.device) -> bool:
    """Whether the current stream on ``device`` is capturing a CUDA graph.
    ``torch.cuda.is_current_stream_capturing()`` only inspects the process's
    current device, which on a mixed-device host may differ from the device
    the launch targets, so query under that device."""
    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


def _rmsnorm_serve_sm90_stats() -> dict:
    return {
        "calls": _stats["calls"],
        "backend_dispatches": dict(_stats["backend_dispatches"]),
        "fallback_reasons": dict(_stats["fallback_reasons"]),
        "backends": RMSNORM_BACKENDS,
        "dispatch_table_loaded": _dispatch_table() is not None,
    }


def _reset_rmsnorm_serve_sm90_stats() -> None:
    _stats["calls"] = 0
    for k in _stats["backend_dispatches"]:
        _stats["backend_dispatches"][k] = 0
    _stats["fallback_reasons"].clear()


def _parse_policy(table) -> dict:
    """The auto policy as ``{hidden: max tokens}``; the package data may only
    narrow the compiled-in envelope."""

    def positive(n):
        if type(n) is not int or n <= 0:
            raise ValueError("expected positive integer")
        return n

    op = table["ops"]["rmsnorm_serve"]
    cc = op["compute_capability"]
    if (
        table["kill_switch"] != _SPECIALIZED_KERNEL_DISABLE_ENV
        or not isinstance(table["backends"], list)
        or not {"auto", "specialized"}.issubset(table["backends"])
        or op["dtype"] != "bfloat16"
        or positive(op["input_dim"]) != 2
        or cc != [9, 0]
        or not all(type(n) is int for n in cc)
    ):
        raise ValueError("incompatible SM90 auto policy")
    env = op["envelope"]
    max_tokens = positive(env["max_tokens"])
    by_hidden = env["auto_max_tokens_by_hidden"]
    if not isinstance(by_hidden, dict):
        raise ValueError("expected per-width token caps")
    by_hidden = {int(h): positive(t) for h, t in by_hidden.items()}
    band = env["hidden_band"]
    lo, hi = positive(band["min"]), positive(band["max"])
    step = positive(band["multiple_of"])
    if lo > hi:
        raise ValueError("invalid hidden band")
    return {
        h: min(t, _AUTO_MAX_TOKENS_BY_H[h], max_tokens, _MAX_TOKENS)
        for h, t in sorted(by_hidden.items())
        if h in _AUTO_MAX_TOKENS_BY_H and lo <= h <= hi and h % step == 0
    }


def _dispatch_table():
    """Load the dispatch surface (package data) once; ``None`` means
    ``backend="auto"`` never routes to "specialized"."""
    global _DISPATCH_TABLE
    try:
        return _DISPATCH_TABLE
    except NameError:
        pass
    try:
        import json as _json
        from importlib import resources

        payload = _json.loads(
            resources.files("flashinfer").joinpath(_DISPATCH_FILE).read_text()
        )
        _DISPATCH_TABLE = _parse_policy(payload)
    except Exception:
        _DISPATCH_TABLE = None
    return _DISPATCH_TABLE


_TORCH2CUTE = {
    torch.bfloat16: cutlass.BFloat16,
    torch.float16: cutlass.Float16,
    torch.float32: cutlass.Float32,
}

# Output vectors (16 bytes each) per thread when the output pass is spread
# over more threads than the sum, and the sum-chain length from which it is.
_SPREAD_VPT = 2
_SPREAD_MIN_SUM_VPT = 8


def _plan(h):
    """Launch plan for hidden size ``h``: ``(vec, nv, threads, vpt,
    sum_threads, sum_vpt)``.

    The sum of squares is accumulated in the incumbent CuTe DSL kernel's
    order, which is what makes the output bitwise equal to the incumbent's:
    ``sum_threads`` is the incumbent's threads per row (one warp up to
    H = 3072, two above) and ``sum_vpt`` its 16-byte vectors per thread.
    By default the same threads also do the output pass (``threads ==
    sum_threads``). Where the sum fits one warp whose threads would hold
    ``_SPREAD_MIN_SUM_VPT`` or more vectors each (H from 1800, which is 225
    vectors and so 8 for the first lane, to 3072), the output pass is spread
    over ``threads`` threads of ``_SPREAD_VPT`` vectors each. That measured
    faster at the sampled widths of the range (2048 to 3072; none was
    sampled from 1800 to 2040) and not at the sampled widths outside it.
    """
    vec = math.gcd(h, 8)
    nv = h // vec
    # A constraint the code cannot show: the bits match the incumbent as it
    # compiles today (its ``x * x`` and ordered reduce contracting to this
    # fused multiply-add chain, ``_compute_threads_per_row``, ``cluster_n ==
    # 1``). A DSL or incumbent change can split the two kernels, and only the
    # SM90 bit tests in tests/norm/test_rmsnorm_serve_sm90.py would notice.
    sum_threads = RMSNormKernel._compute_threads_per_row(h)
    sum_vpt = (nv + sum_threads - 1) // sum_threads
    threads = sum_threads
    if sum_threads == 32 and sum_vpt >= _SPREAD_MIN_SUM_VPT:
        threads = ((nv + _SPREAD_VPT - 1) // _SPREAD_VPT + 31) // 32 * 32
    vpt = (nv + threads - 1) // threads
    return vec, nv, threads, vpt, sum_threads, sum_vpt


@cute.kernel
def _rmsnorm_kernel(
    xv: cute.Tensor,
    wv: cute.Tensor,
    ov: cute.Tensor,
    eps: Float32,
    H: cutlass.Constexpr,
    VEC: cutlass.Constexpr,
    NV: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    VPT: cutlass.Constexpr,
    SUM_THREADS: cutlass.Constexpr,
    SUM_VPT: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    # PDL: wait for the previous kernel before the first global read, so
    # everything it wrote (possibly this kernel's input or weight) is visible.
    if const_expr(PDL):
        cute.arch.griddepcontrol_wait()

    EXACT = VPT * THREADS == NV
    SUM_EXACT = SUM_VPT * SUM_THREADS == NV
    SUM_WARPS = SUM_THREADS // 32
    # With THREADS == SUM_THREADS a thread's output share is its chain.
    SPLIT = THREADS != SUM_THREADS

    # Each thread's share of the row for the output pass.
    idxs = []
    frx = []
    for j in cutlass.range_constexpr(VPT):
        idx = Int32(j * THREADS) + tidx
        sidx = idx if const_expr(EXACT) else (idx if idx < NV else Int32(0))
        idxs.append((idx, sidx))
        src = xv[(bidx, sidx, None)]
        f = cute.make_fragment_like(src)
        cute.autovec_copy(src, f)
        frx.append(f)

    frw = []
    for j in cutlass.range_constexpr(VPT):
        wsrc = wv[(idxs[j][1], None)]
        wf = cute.make_fragment_like(wsrc)
        cute.autovec_copy(wsrc, wf)
        frw.append(wf)

    # Sum of squares, bit for bit the incumbent kernel's. Its row is covered
    # by SUM_THREADS threads; thread t folds vectors t, t + SUM_THREADS, ...
    # element by element in ascending order into one fused multiply-add
    # chain that starts from zero (a vector past the end of the row leaves
    # the chain unchanged), a warp combines its lanes with the incumbent's
    # butterfly, and two warps add their sums. Floating-point addition is
    # not associative, so a chain cannot be split over more threads: when
    # the output pass uses more threads than the sum, the first SUM_THREADS
    # threads also read the vectors of their chain and the rest wait.
    total = Float32(0.0)
    if const_expr(SPLIT or SUM_WARPS > 1):
        smem = cutlass_utils.SmemAllocator()
        red = smem.allocate_tensor(
            Float32, cute.make_layout(SUM_WARPS), byte_alignment=4
        )
        # warp_idx() is a warp-wide shuffle: every lane must execute it.
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
    if const_expr(SPLIT):
        if tidx < SUM_THREADS:
            acc = Float32(0.0)
            for j in cutlass.range_constexpr(SUM_VPT):
                cidx = Int32(j * SUM_THREADS) + tidx
                if const_expr(SUM_EXACT):
                    csrc = xv[(bidx, cidx, None)]
                else:
                    csrc = xv[(bidx, cidx if cidx < NV else Int32(0), None)]
                cf = cute.make_fragment_like(csrc)
                cute.autovec_copy(csrc, cf)
                cx = cf.load().to(Float32)
                nxt = acc
                for k in cutlass.range_constexpr(VEC):
                    nxt = cute.fma(cx[k], cx[k], nxt)
                if const_expr(SUM_EXACT):
                    acc = nxt
                else:
                    acc = nxt if cidx < NV else acc
            wsum = warp_reduce(acc, operator.add)
            if lane == 0:
                red[warp] = wsum
    else:
        acc = Float32(0.0)
        for j in cutlass.range_constexpr(VPT):
            cx = frx[j].load().to(Float32)
            nxt = acc
            for k in cutlass.range_constexpr(VEC):
                nxt = cute.fma(cx[k], cx[k], nxt)
            if const_expr(EXACT):
                acc = nxt
            else:
                acc = nxt if idxs[j][0] < NV else acc
        total = warp_reduce(acc, operator.add)
        if const_expr(SUM_WARPS > 1):
            if lane == 0:
                red[warp] = total
    if const_expr(SPLIT or SUM_WARPS > 1):
        cute.arch.barrier()
        total = red[0]
        for k in cutlass.range_constexpr(1, SUM_WARPS):
            total = total + red[k]

    # The incumbent's expressions, term for term, so the compiler makes the
    # same choices (a power-of-two H turns the division and the eps add into
    # one fused multiply-add in both): divide by H, add eps, approximate
    # rsqrt, then (x * rstd) * (weight + 0); adding zero turns a -0 weight
    # into +0, as the incumbent's weight bias does.
    mean_sq = total / Float32(H)
    rstd = cute.math.rsqrt(mean_sq + eps, fastmath=True)

    for j in cutlass.range_constexpr(VPT):
        xf = frx[j].load().to(Float32)
        wf = frw[j].load().to(Float32)
        fo = cute.make_fragment_like(frx[j])
        fo.store((xf * rstd * (wf + Float32(0.0))).to(fo.element_type))
        if const_expr(EXACT):
            cute.autovec_copy(fo, ov[(bidx, idxs[j][1], None)])
        else:
            if idxs[j][0] < NV:
                cute.autovec_copy(fo, ov[(bidx, idxs[j][1], None)])

    # PDL: release the dependent launch after this thread's last store, the
    # incumbent rmsnorm kernels' placement. A dependent that honours PDL
    # still waits for this whole grid before reading; releasing here only
    # lets its launch overlap this kernel's exit.
    if const_expr(PDL):
        cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def _rmsnorm_host(
    mX: cute.Tensor,
    mW: cute.Tensor,
    mO: cute.Tensor,
    eps: Float32,
    stream: cuda.CUstream,
    H: cutlass.Constexpr,
    VEC: cutlass.Constexpr,
    NV: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    VPT: cutlass.Constexpr,
    SUM_THREADS: cutlass.Constexpr,
    SUM_VPT: cutlass.Constexpr,
    PDL: cutlass.Constexpr,
):
    t = mX.shape[0]
    xv = cute.make_tensor(
        mX.iterator, cute.make_layout((t, NV, VEC), stride=(H, VEC, 1))
    )
    ov = cute.make_tensor(
        mO.iterator, cute.make_layout((t, NV, VEC), stride=(H, VEC, 1))
    )
    wv = cute.make_tensor(mW.iterator, cute.make_layout((NV, VEC), stride=(VEC, 1)))
    _rmsnorm_kernel(
        xv, wv, ov, eps, H, VEC, NV, THREADS, VPT, SUM_THREADS, SUM_VPT, PDL
    ).launch(
        grid=[t, 1, 1],
        block=[THREADS, 1, 1],
        smem=4 * (SUM_THREADS // 32) if THREADS > 32 else 0,
        stream=stream,
        use_pdl=PDL,
    )


# (H, dtype, PDL mode) -> compiled callable.
_COMPILED: dict = {}


def _build(h, torch_dtype, pdl):
    dt = _TORCH2CUTE[torch_dtype]
    vec, nv, threads, vpt, sum_threads, sum_vpt = _plan(h)
    batch = cute.sym_int()
    align = min(16, (vec * dt.width) // 8)
    fx = cute.runtime.make_fake_tensor(
        dt, (batch, h), stride=(h, 1), assumed_align=align
    )
    fo = cute.runtime.make_fake_tensor(
        dt, (batch, h), stride=(h, 1), assumed_align=align
    )
    fw = cute.runtime.make_fake_tensor(dt, (h,), stride=(1,), assumed_align=align)
    return cute.compile(
        _rmsnorm_host,
        fx,
        fw,
        fo,
        Float32(0.0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        h,
        vec,
        nv,
        threads,
        vpt,
        sum_threads,
        sum_vpt,
        pdl,
        options="--enable-tvm-ffi",
    )


# A failed JIT build is not retried by backend="auto" until this many seconds
# have passed (per (H, dtype, PDL mode) key); an explicit pin always retries.
_RETRY_AT: dict[tuple[int, torch.dtype, bool], float] = {}
_BUILD_BACKOFF = 5.0


def _cooling_down(key, requested):
    deadline = _RETRY_AT.get(key)
    return requested == "auto" and deadline is not None and monotonic() < deadline


def _build_failed(key, requested):
    _RETRY_AT[key] = monotonic() + _BUILD_BACKOFF
    _fallback(f"{requested}: JIT build failed")
    return False


# ---------------------------------------------------------------------------
# Dispatch guard
# ---------------------------------------------------------------------------


def _disabled() -> bool:
    """Kill switch, read on every call."""
    value = os.environ.get(_SPECIALIZED_KERNEL_DISABLE_ENV)
    if value is not None and value.strip() not in ("", "0"):
        return True
    # deprecated kill alias (one release)
    alias = os.environ.get(_ENV_VAR)
    return alias is not None and alias.strip().lower() in (
        "0",
        "off",
        "false",
        "disable",
        "disabled",
    )


# Per-device cache for the one guard input that costs a runtime query:
# whether the device is SM90.  device index -> bool.
_SM90_DEVICE_CACHE: dict = {}


def _is_sm90(device: torch.device) -> bool:
    index = device.index
    if index is None:
        # An unindexed CUDA device follows the current device; don't cache it.
        return torch.cuda.get_device_capability(device) == (9, 0)
    is_sm90 = _SM90_DEVICE_CACHE.get(index)
    if is_sm90 is None:
        is_sm90 = torch.cuda.get_device_capability(device) == (9, 0)
        _SM90_DEVICE_CACHE[index] = is_sm90
    return is_sm90


def rmsnorm_serve_auto_caps() -> dict:
    """The process-level auto policy, ``{hidden: max tokens}``: empty when
    no CUDA device visible to this process is SM90 or the dispatch allowlist
    is unavailable.  The set of visible devices is fixed once CUDA is
    initialized, so the caller resolves this once per process (after its
    first CUDA call) and, when it is empty, skips the specialized dispatch
    before reading any tensor attribute."""
    policy = _dispatch_table()
    if not policy or not any(
        _is_sm90(torch.device("cuda", index))
        for index in range(torch.cuda.device_count())
    ):
        return {}
    return policy


def rmsnorm_serve_device_eligible(device: torch.device) -> bool:
    """Per-device part of the auto pre-gate (cached per device index)."""
    return device.type == "cuda" and _is_sm90(device)


# Why the CuTe DSL cannot run this kernel on SM90 in this process (None = it
# can).  The DSL captures its compile target when it is first imported, so
# this cannot change between calls and is resolved on the first call.
_UNRESOLVED = object()
_CUTE_ARCH_REASON: object = _UNRESOLVED


def _cute_arch_reason() -> Optional[str]:
    global _CUTE_ARCH_REASON
    if _CUTE_ARCH_REASON is _UNRESOLVED:
        # Import here because the parent imports this module during
        # initialization.
        from .. import _cute_dsl_norm_arch_unavailable

        _CUTE_ARCH_REASON = _cute_dsl_norm_arch_unavailable((9, 0))
    return _CUTE_ARCH_REASON  # type: ignore[return-value]


def try_rmsnorm_serve_sm90(
    out: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    requested: str = "auto",
    enable_pdl: bool | None = None,
) -> bool:
    """Run the SM90 serve-shape RMSNorm when the call is inside the measured
    envelope.  Returns ``True`` when the output has been produced; ``False``
    means the caller must run an incumbent backend (auto routing's composable
    path: guard miss, kill switch, off the auto allowlist, or an uncompiled
    (H, dtype, PDL mode) under CUDA-graph capture).  ``requested`` is the public
    backend kwarg: "specialized" is explicit (guards still apply, and a guard
    miss RAISES ``ValueError`` with the reason — an explicitly selected
    backend never falls back); "auto" additionally requires the dispatch
    allowlist to be loaded; the incumbent names never reach this kernel.
    Incumbent-backend attribution is the caller's
    (record_incumbent_dispatch), since only the caller knows which
    implementation ran.  ``enable_pdl`` is the public argument: ``False``
    launches without PDL, ``None`` and ``True`` with it (the guard admits
    SM90 devices only, and SM90 supports PDL)."""
    auto = requested == "auto"
    if not auto and requested != "specialized":
        return False
    if _disabled():
        _fallback(f"{requested}: kill switch")
        return False
    if input.dim() != 2:
        _fallback(f"{requested}: input dim {input.dim()}")
        return False
    tokens, hidden = input.shape
    if (
        input.dtype is not torch.bfloat16
        or weight.dtype is not torch.bfloat16
        or out.dtype is not torch.bfloat16
    ):
        _fallback(f"{requested}: non-bf16 dtypes")
        return False
    if not 0 < tokens <= _MAX_TOKENS:
        _fallback(f"{requested}: tokens {tokens} outside envelope")
        return False
    if auto:
        policy = _dispatch_table()
        if policy is None:
            _fallback("auto: dispatch allowlist unavailable")
            return False
        if tokens > policy.get(hidden, 0):
            _fallback("auto: outside dispatch allowlist")
            return False
    elif hidden % 8 != 0 or not _GENERIC_H_MIN <= hidden <= _GENERIC_H_MAX:
        # Measured band: fully vectorized plans (H % 8 == 0) inside the
        # measured H range.
        _fallback(f"{requested}: H {hidden} off the allowlist")
        return False
    device = input.device
    if device.type != "cuda":
        _fallback(f"{requested}: non-CUDA device")
        return False
    if weight.shape != (hidden,) or out.shape != input.shape:
        _fallback(f"{requested}: shape mismatch")
        return False
    if weight.device != device or out.device != device:
        _fallback(f"{requested}: device mismatch")
        return False
    if not (input.is_contiguous() and out.is_contiguous() and weight.is_contiguous()):
        _fallback(f"{requested}: non-contiguous tensor")
        return False
    x_ptr, out_ptr, w_ptr = input.data_ptr(), out.data_ptr(), weight.data_ptr()
    if (x_ptr | out_ptr | w_ptr) % 16 != 0:
        _fallback(f"{requested}: data pointer not 16B-aligned")
        return False
    # All three tensors are contiguous bf16 of verified shape, so each one
    # covers [data_ptr, data_ptr + 2 * numel).
    nbytes = 2 * tokens * hidden
    out_end = out_ptr + nbytes
    if out_ptr != x_ptr and x_ptr < out_end and out_ptr < x_ptr + nbytes:
        # Exact out-is-input aliasing is fine (one CTA per row, staged in
        # registers); a partial overlap is not: row r's write can land in a
        # byte range another row's CTA has yet to read.
        _fallback(f"{requested}: out partially overlaps input")
        return False
    if w_ptr < out_end and out_ptr < w_ptr + 2 * hidden:
        # Each row's CTA reads the full weight row while other rows' CTAs
        # write out, so weight sharing bytes with out can be read after an
        # overwrite. Such calls take the incumbent path.
        _fallback(f"{requested}: weight overlaps out")
        return False
    if not _is_sm90(device):
        _fallback(f"{requested}: not SM90")
        return False
    # The device guard above established SM90. Even a cached callable may
    # target an incompatible architecture captured by the DSL at import.
    reason = _CUTE_ARCH_REASON
    if reason is not None:
        if reason is _UNRESOLVED:
            reason = _cute_arch_reason()
        if reason is not None:
            _fallback(f"{requested}: {reason}")
            return False
    # Same resolution as the incumbent path (None and True mean "PDL where the
    # device supports it"); the device is SM90 here, so no capability query.
    pdl = enable_pdl is None or bool(enable_pdl)
    key = (hidden, torch.bfloat16, pdl)
    fn = _COMPILED.get(key)
    if fn is None:
        if _capturing_on(device):
            # Never JIT-compile a new (H, dtype, PDL mode) kernel under capture.
            _fallback(f"{requested}: kernel uncompiled under capture")
            return False
        if _cooling_down(key, requested):
            _fallback("auto: JIT build cooldown")
            return False
        try:
            # Compile under the input tensor's device: the guard admits any
            # SM90 device, but on a mixed-architecture host the process's
            # current device may be a different architecture, and a callable
            # compiled there would not launch on this one.
            with torch.cuda.device(device):
                fn = _build(hidden, torch.bfloat16, pdl)
        except Exception:
            return _build_failed(key, requested)
        _RETRY_AT.pop(key, None)
        _COMPILED[key] = fn
    # The compiled kernel takes the TVM-FFI env stream, i.e. the caller's
    # current torch stream re-queried on every call (CUDA-graph safe).
    fn(input, weight, out, float(eps))
    _stats["calls"] += 1
    _stats["backend_dispatches"]["specialized"] += 1
    return True


__all__ = [
    "RMSNORM_BACKENDS",
    "rmsnorm_serve_auto_caps",
    "rmsnorm_serve_device_eligible",
    "try_rmsnorm_serve_sm90",
]
