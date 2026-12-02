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
  dispatch allowlist (``flashinfer/rmsnorm_serve_sm90_dispatch.json``) and
  for T <= 512 and H != 512 (H=512 stays on the incumbent), and otherwise
  among the named incumbents; auto is purely a router and carries no
  behavior of its own.  A cheap cached pre-gate
  (:func:`rmsnorm_serve_auto_eligible`) lets non-SM90 devices and
  off-envelope shapes bypass the full guard.
- ``backend="cuda"`` pins the legacy CUDA JIT norm kernel and
  ``backend="cute-dsl"`` the CuTe DSL kernels — the incumbent
  implementations; an explicitly selected backend is never silently
  swapped, and unknown names raise.

The kernel is a CuTe DSL kernel whose per-H plan (``_plan``) picks vector
width, thread count and values-per-thread from H itself.  It is generic over
16-byte-vectorizable H; dispatch admits the measured band (H a multiple of 8
in [512, 6144]).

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
tensor checks and two environment lookups.

CUDA-graph rules: the compiled kernel takes its stream from the caller's
current stream on every call (TVM-FFI env stream), so capture goes to the
capture stream; nothing is JIT-compiled under capture (an uncompiled
(H, dtype) during capture is declined — under ``"auto"`` the incumbent path,
which has the same no-JIT-under-capture discipline once warmed, serves the
call).
"""

import math
import os
from time import monotonic
from typing import NamedTuple, Optional

import cuda.bindings.driver as cuda  # noqa: F401 (CUstream type for cute)
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import Float32, Int32, const_expr

# Envelope derived from the kernel's own guard relations and the measured
# win envelope (12 timed serve rows + the H=4096 generality probe;
# correctness additionally stressed at T=8192).
_GENERIC_H_MIN = 512
_GENERIC_H_MAX = 6144
_MAX_TOKENS = 8192
# Auto stops at T=512. Even within that cap, public warm-call timings
# favor the incumbent at H=512 (T=1, 4, 512). Neither restriction applies
# to an explicit specialist pin.
_AUTO_MAX_TOKENS = 512
_AUTO_EXCLUDED_H = (512,)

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


class _AutoPolicy(NamedTuple):
    cap: int
    widths: frozenset


def _parse_policy(table):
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
    cap = min(
        positive(env["auto_max_tokens"]), positive(env["max_tokens"]), _AUTO_MAX_TOKENS
    )
    band = env["hidden_band"]
    lo, hi = positive(band["min"]), positive(band["max"])
    step = positive(band["multiple_of"])
    if lo > hi:
        raise ValueError("invalid hidden band")
    widths = frozenset(
        h
        for h in range(_GENERIC_H_MIN, _GENERIC_H_MAX + 1, 8)
        if h not in _AUTO_EXCLUDED_H and lo <= h <= hi and h % step == 0
    )
    return _AutoPolicy(cap, widths)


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

MAX_THREADS = 384
MIN_VPT = 2


def _plan(h, max_threads=MAX_THREADS):
    vec = math.gcd(h, 8)
    nv = h // vec
    threads = min(max_threads, max(32, ((nv + 31) // 32) * 32))
    for cand in (384, 256, 192, 128, 96, 64, 32):
        if cand <= max_threads and nv % cand == 0 and nv // cand >= MIN_VPT:
            threads = cand
            break
    vpt = (nv + threads - 1) // threads
    exact = vpt * threads == nv
    return vec, nv, threads, vpt, exact


@cute.kernel
def _rmsnorm_kernel(
    xv: cute.Tensor,
    wv: cute.Tensor,
    ov: cute.Tensor,
    eps: Float32,
    VEC: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    VPT: cutlass.Constexpr,
    NV: cutlass.Constexpr,
    NWARP: cutlass.Constexpr,
    INV_H: cutlass.Constexpr,
    EXACT: cutlass.Constexpr,
):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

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

    acc = Float32(0.0)
    frxf = []
    for j in cutlass.range_constexpr(VPT):
        xf = frx[j].load().to(Float32)
        frxf.append(xf)
        sum0 = Float32(0.0)
        sum1 = Float32(0.0)
        for k in cutlass.range_constexpr(VEC):
            if const_expr(k % 2 == 0):
                sum0 = cute.fma(xf[k], xf[k], sum0)
            else:
                sum1 = cute.fma(xf[k], xf[k], sum1)
        part = sum0 + sum1
        if const_expr(EXACT):
            acc = acc + part
        else:
            acc = acc + (part if idxs[j][0] < NV else Float32(0.0))

    total = cute.arch.warp_reduction_sum(acc)
    if const_expr(NWARP > 1):
        smem = cutlass_utils.SmemAllocator()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        if const_expr(NWARP <= 12):
            red = smem.allocate_tensor(
                Float32, cute.make_layout(NWARP), byte_alignment=4
            )
            if lane == 0:
                red[warp] = total
            cute.arch.barrier()
            if const_expr(NWARP == 12):
                s01 = red[0] + red[1]
                s23 = red[2] + red[3]
                s45 = red[4] + red[5]
                s67 = red[6] + red[7]
                s89 = red[8] + red[9]
                sab = red[10] + red[11]
                total = ((s01 + s23) + (s45 + s67)) + (s89 + sab)
            else:
                total = red[0]
                for k in cutlass.range_constexpr(1, NWARP):
                    total = total + red[k]
        else:
            red = smem.allocate_tensor(Float32, cute.make_layout(32), byte_alignment=4)
            if lane == 0:
                red[warp] = total
            if const_expr(NWARP < 32):
                if tidx < Int32(32 - NWARP):
                    red[Int32(NWARP) + tidx] = Float32(0.0)
            cute.arch.barrier()
            total = cute.arch.warp_reduction_sum(red[lane])

    rstd = cute.math.rsqrt(total * Float32(INV_H) + eps, fastmath=True)

    for j in cutlass.range_constexpr(VPT):
        xf = frxf[j]
        wf = frw[j].load().to(Float32)
        fo = cute.make_fragment_like(frx[j])
        fo.store((xf * rstd * wf).to(fo.element_type))
        if const_expr(EXACT):
            cute.autovec_copy(fo, ov[(bidx, idxs[j][1], None)])
        else:
            if idxs[j][0] < NV:
                cute.autovec_copy(fo, ov[(bidx, idxs[j][1], None)])


@cute.jit
def _rmsnorm_host(
    mX: cute.Tensor,
    mW: cute.Tensor,
    mO: cute.Tensor,
    eps: Float32,
    stream: cuda.CUstream,
    H: cutlass.Constexpr,
    VEC: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    VPT: cutlass.Constexpr,
    NV: cutlass.Constexpr,
    EXACT: cutlass.Constexpr,
):
    t = mX.shape[0]
    xv = cute.make_tensor(
        mX.iterator, cute.make_layout((t, NV, VEC), stride=(H, VEC, 1))
    )
    ov = cute.make_tensor(
        mO.iterator, cute.make_layout((t, NV, VEC), stride=(H, VEC, 1))
    )
    wv = cute.make_tensor(mW.iterator, cute.make_layout((NV, VEC), stride=(VEC, 1)))
    nwarp = THREADS // 32
    _rmsnorm_kernel(
        xv, wv, ov, eps, VEC, THREADS, VPT, NV, nwarp, 1.0 / H, EXACT
    ).launch(
        grid=[t, 1, 1],
        block=[THREADS, 1, 1],
        smem=128 if nwarp > 1 else 0,
        stream=stream,
    )


_COMPILED: dict = {}


def _build(h, torch_dtype):
    dt = _TORCH2CUTE[torch_dtype]
    vec, nv, threads, vpt, exact = _plan(h)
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
        threads,
        vpt,
        nv,
        exact,
        options="--enable-tvm-ffi",
    )


# A failed JIT build is not retried by backend="auto" until this many seconds
# have passed (per (H, dtype) key); an explicit pin always retries.
_RETRY_AT: dict[tuple[int, torch.dtype], float] = {}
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


def _raw_env_reader(name, environ=os.environ):
    """A zero-argument reader of ``name``'s raw value (``None`` when unset).

    The kill switch stays a per-call read, and ``os.environ.get`` costs about
    0.4 us for an unset name (it encodes the key and raises ``KeyError``
    internally).  The dict behind ``os.environ`` holds the same data and is
    kept current by every ``os.environ`` assignment and deletion, so read it
    directly; fall back to ``environ.get`` where it is not exposed."""
    data = getattr(environ, "_data", None)
    encodekey = getattr(environ, "encodekey", None)
    if type(data) is dict and callable(encodekey):
        try:
            key = encodekey(name)
        except Exception:
            key = None
        if key is not None:
            return lambda get=data.get, key=key: get(key)
    return lambda get=environ.get: get(name)


_raw_disable_env = _raw_env_reader(_SPECIALIZED_KERNEL_DISABLE_ENV)
_raw_alias_env = _raw_env_reader(_ENV_VAR)


def _disabled() -> bool:
    """Kill switch, read on every call (two dict lookups when both are unset)."""
    if _raw_disable_env() is None and _raw_alias_env() is None:
        return False
    if os.environ.get(_SPECIALIZED_KERNEL_DISABLE_ENV, "").strip() not in ("", "0"):
        return True
    # deprecated kill alias (one release)
    value = os.environ.get(_ENV_VAR, "").strip().lower()
    return value in ("0", "off", "false", "disable", "disabled")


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


def rmsnorm_serve_sm90_device_present() -> bool:
    """Whether any CUDA device visible to this process is SM90.  The set of
    visible devices is fixed once CUDA is initialized, so the caller may
    resolve this once per process (after its first CUDA call) and skip the
    specialized dispatch entirely when it is False."""
    return any(
        _is_sm90(torch.device("cuda", index))
        for index in range(torch.cuda.device_count())
    )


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


def rmsnorm_serve_auto_eligible(input: torch.Tensor) -> bool:
    """O(1) pre-gate for ``backend="auto"``: the cheap dtype/shape/token
    checks plus a per-device cached "SM90 CUDA device" flag, evaluated BEFORE
    :func:`try_rmsnorm_serve_sm90`, so a call this kernel can never serve
    skips the full guard chain and its stats bookkeeping. The full guard
    stays authoritative: this gate may admit a call the guard then declines,
    but never excludes one auto would serve.
    """
    if input.dtype is not torch.bfloat16:
        return False
    shape = input.shape
    if len(shape) != 2:
        return False
    tokens, hidden = shape
    if tokens <= 0 or tokens > _AUTO_MAX_TOKENS or hidden in _AUTO_EXCLUDED_H:
        return False
    if hidden % 8 != 0 or not _GENERIC_H_MIN <= hidden <= _GENERIC_H_MAX:
        return False
    device = input.device
    if device.type != "cuda":
        return False
    return _is_sm90(device)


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
    (H, dtype) under CUDA-graph capture).  ``requested`` is the public
    backend kwarg: "specialized" is explicit (guards still apply, and a guard
    miss RAISES ``ValueError`` with the reason — an explicitly selected
    backend never falls back); "auto" additionally requires the dispatch
    allowlist to be loaded; the incumbent names never reach this kernel.
    Incumbent-backend attribution is the caller's
    (record_incumbent_dispatch), since only the caller knows which
    implementation ran."""
    auto = requested == "auto"
    if not auto and requested != "specialized":
        return False
    if _disabled():
        _fallback(f"{requested}: kill switch")
        return False
    if enable_pdl:
        _fallback(f"{requested}: PDL not supported")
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
        if tokens > policy.cap or hidden not in policy.widths:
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
    key = (hidden, torch.bfloat16)
    fn = _COMPILED.get(key)
    if fn is None:
        if _capturing_on(device):
            # Never JIT-compile a new (H, dtype) kernel under capture.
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
                fn = _build(hidden, torch.bfloat16)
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
    "rmsnorm_serve_auto_eligible",
    "rmsnorm_serve_sm90_device_present",
    "try_rmsnorm_serve_sm90",
]
