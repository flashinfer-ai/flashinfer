"""Specialized SM120 backend for fp8 1x128/128x128 blockwise-scale GEMM.

An agent-generated, shape-specialized kernel set for the dense decode GEMMs
of fp8-blockwise-quantized serving workloads (per-token 1x128 fp32
activation scales, 128x128 fp32 weight block scales, NT layout, bf16 out).
Exposed through ``gemm_fp8_nt_groupwise`` as the ``"specialized"`` backend
(PR #5667 pattern):

- ``backend="auto"`` routes to ``"specialized"`` only on the allowlisted
  shapes/contracts below; everything else resolves as before.
- An explicitly selected backend is NEVER silently swapped: explicit
  ``backend="specialized"`` that cannot serve a call falls back to the
  composable torch path (dequant + matmul), not to another fused backend.
- Kill switch: ``FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1`` forces the
  composable/stock path.
- ``fallback_reasons``/``dispatch_stats`` record why calls were (not)
  served.

Allowlist (every admitted row measured on RTX PRO 6000, two independent
runs; shipped in ``specialized_fp8_blockwise_sm120_allowlist.json``):
(N, K) in {(64, 2048), (1024, 2048), (2048, 512), (2048, 4096)} with
1 <= M <= 32, plus (9216, 2048) and (12288, 2048) with 1 <= M <= 16.
The N=64 class is 128-unaligned: the stock SM120 cutlass groupwise kernel
accepts it and returns silently wrong output, so there the backend is also
a correctness fix.

``backend="auto"`` additionally declines a shape whose kernel is a fixed
grid sized for one wave on the 188-SM card when the device has too few SMs
to run that grid in one wave (``_SINGLE_WAVE_CTAS``): (M, N, K) = (32, 2048,
4096) needs 128 SMs and otherwise resolves to cutlass. This applies only to
calls with ``scale_major_mode="K"``: cutlass requires an explicit layout, so
a call that omits it stays on specialized. An explicit
``backend="specialized"`` still runs the kernel.

CUDA-graph rules: the host entry takes the ambient stream per call
(tvm-ffi); under stream capture only (M, N, K) shapes already launched on
that device (all of them after :func:`warmup`) dispatch, so no lazy
module/kernel load happens under capture. The key is the exact shape, not
the (N, K) class, because the dispatcher picks a different kernel per M
range. Autotune mode falls back.
"""

import functools
import json
import os
import threading
from collections import Counter, deque
from pathlib import Path
from typing import Set, Tuple

import torch

from ..jit.cpp_ext import is_cuda_version_at_least
from ..jit.gemm.specialized_fp8_blockwise_sm120 import (
    gen_specialized_gemm_fp8_blockwise_sm120_module,
)

_HERE = Path(__file__).parent


@functools.cache
def _allowlist() -> dict:
    """(N, K) -> max admitted M, loaded from the shipped allowlist JSON."""
    with open(_HERE / "specialized_fp8_blockwise_sm120_allowlist.json") as f:
        raw = json.load(f)
    return {
        tuple(int(x) for x in k.split("x")): int(v)
        for k, v in raw["auto_route"]["nk_to_m_max"].items()
    }


# telemetry: why calls fell back, and per-backend dispatch counts
fallback_reasons: deque = deque(maxlen=256)
dispatch_stats: Counter = Counter()

# (device_index, M, N, K) calls already launched on that device (CUDA-graph
# readiness). Keyed by the full shape, NOT by (N, K) class: combo_entry.cu
# picks a different kernel per M range inside a class (with exact-M cluster
# forms, e.g. at N=64), so one launched M says nothing about the kernel a
# different M would lazily load under capture. A given (M, N, K) always takes
# the same dispatch route, so this key identifies the kernel actually loaded;
# warmup() launches every admitted M and therefore warms every route.
_warmed: Set[Tuple[int, int, int, int]] = set()


_module_lock = threading.Lock()
_module = None
_module_failure = None  # (exception name, diagnostic), never an exception or traceback


class _ModuleUnavailable(RuntimeError):
    def __init__(self, kind, detail):
        super().__init__(f"SM120 specialized GEMM module unavailable: {kind}: {detail}")
        self.kind = kind


def get_specialized_gemm_fp8_blockwise_sm120_module():
    global _module, _module_failure
    if _module is not None:
        return _module
    with _module_lock:
        if _module is None and _module_failure is None:
            try:
                _module = (
                    gen_specialized_gemm_fp8_blockwise_sm120_module().build_and_load()
                )
            except Exception as exc:  # build/load only; do not cache launch failures
                _module_failure = (type(exc).__name__, str(exc)[-2048:])
        if _module_failure is not None:
            raise _ModuleUnavailable(*_module_failure)
        return _module


# Exact (M, N, K) shapes whose specialized launch is a fixed grid, mapped to
# the number of SMs that grid needs to run in a single wave. combo_entry.cu
# sends (32, 2048, 4096) to peer_kernel.cu's hard-coded launch: grid (64, 2)
# = 128 CTAs of 512 threads, with __launch_bounds__(512, 1) and 128 registers
# per thread (cuobjdump -res-usage, CUDA 13.3), i.e. the whole 64K-register
# file of an SM120 SM: one CTA per SM, so 128 SMs for one wave. On a 36-SM
# RTX 5060 Ti the grid takes 4 waves and the call is 1.38-1.40x slower than
# the stock cutlass swap-AB kernel, while M <= 24 of the same class is not
# affected. The 188-SM card the allowlist was measured on fits the grid in
# one wave; auto keeps the route there. Entries must be shapes the stock
# kernel can take over (SM120 cutlass needs N % 128 == 0).
_SINGLE_WAVE_CTAS = {(32, 2048, 4096): 128}


@functools.cache
def _sm_count(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


@functools.cache
def _is_sm120_exactly(device: torch.device) -> bool:
    major, minor = torch.cuda.get_device_capability(device)
    return major == 12 and minor == 0


@functools.cache
def _autotuner_class():
    from ..autotuner import AutoTuner

    return AutoTuner


def is_specialized_supported(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    scale_major_mode,
    scale_granularity_mnk,
    out: torch.Tensor = None,
    out_dtype: torch.dtype = None,
) -> bool:
    """Contract guard. Guard order per the specialized-backend spec:
    GPU-free checks (kill switch, geometry, dtype, allowlist, contiguity)
    first, then device guards. Returns False with the reason recorded."""

    def _no(reason):
        fallback_reasons.append(("specialized", reason))
        return False

    # --- GPU-free checks
    if os.environ.get("FLASHINFER_SPECIALIZED_KERNEL_DISABLE") == "1":
        return _no("kill_switch")
    if a.dim() != 2 or b.dim() != 2:
        return _no("geometry:not_2d")
    # The kernel launches on A's device (combo_entry makes it current) and
    # reads every operand through raw pointers: an operand on another device
    # would be an illegal cross-device access, not a torch error.
    device = a.device
    if (
        b.device != device
        or a_scale.device != device
        or b_scale.device != device
        or (out is not None and out.device != device)
    ):
        return _no("device:operand_mismatch")
    M, K = a.shape
    N = b.shape[0]
    m_max = _allowlist().get((N, K))
    if m_max is None or not (1 <= M <= m_max):
        return _no(f"allowlist:m{M}n{N}k{K}")
    if a.dtype != torch.float8_e4m3fn or b.dtype != torch.float8_e4m3fn:
        return _no("dtype:operands")
    if scale_major_mode not in (None, "K"):
        return _no("layout:scale_major_mode")
    if tuple(scale_granularity_mnk) != (1, 128, 128):
        return _no("layout:scale_granularity")
    KB = K // 128
    NB = (N + 127) // 128
    if a_scale.shape != (M, KB) or b_scale.shape != (NB, KB):
        return _no("layout:scale_shape")
    if a_scale.dtype != torch.float32 or b_scale.dtype != torch.float32:
        return _no("dtype:scales")
    if out is None:
        if out_dtype not in (None, torch.bfloat16):
            return _no("layout:out_dtype")
    elif out.shape != (M, N) or out.dtype != torch.bfloat16 or not out.is_contiguous():
        return _no("layout:out")
    if not (
        a.is_contiguous()
        and b.is_contiguous()
        and a_scale.is_contiguous()
        and b_scale.is_contiguous()
    ):
        return _no("layout:contiguity")
    # The kernels use 256-bit (v8.b32) operand loads and 32-bit packed bf16
    # output stores: operand base pointers must be 32B aligned and the output
    # base 4B aligned (offset storage views can violate this; fresh torch
    # allocations are always 256B aligned). Scales are read as f32 and are
    # naturally aligned for any fp32 tensor.
    a0, b0 = a.data_ptr(), b.data_ptr()
    if a0 % 32 != 0 or b0 % 32 != 0:
        return _no("layout:operand_alignment")
    # The kernel reads its operands through raw pointers while it writes Y:
    # an ``out`` that shares storage bytes with any input could be clobbered
    # mid-read. The composable fallback reads inputs before writing out, so
    # route overlapping calls there. All five tensors are contiguous here,
    # so byte-interval overlap is exact.
    if out is not None:
        o0 = out.data_ptr()
        if o0 % 4 != 0:
            return _no("layout:out_alignment")
        # Dtypes and contiguous shapes checked above: bf16 out, byte FP8
        # operands and fp32 scales. Use B's actual byte length here.
        o1 = o0 + 2 * M * N
        sa0, sb0 = a_scale.data_ptr(), b_scale.data_ptr()
        if (
            (a0 < o1 and o0 < a0 + M * K)
            or (b0 < o1 and o0 < b0 + b.numel())
            or (sa0 < o1 and o0 < sa0 + 4 * M * KB)
            or (sb0 < o1 and o0 < sb0 + 4 * NB * KB)
        ):
            return _no("layout:out_overlaps_input")
    # 256-bit global loads need PTX ISA 8.8, first shipped with CUDA 12.9;
    # older toolkits would fail JIT compilation instead of running.
    try:
        if not is_cuda_version_at_least("12.9"):
            return _no("toolkit:cuda_below_12.9")
    except Exception:  # noqa: BLE001 - no detectable toolkit: cannot JIT
        return _no("toolkit:version_unknown")
    # --- device guards
    if not _is_sm120_exactly(device):  # sm_121 unmeasured -> stock
        return _no("device:not_sm120")
    try:
        if _autotuner_class().get().is_tuning_mode:
            return _no("autotune_mode")
    except Exception:  # noqa: BLE001 - autotuner surface moved: be safe
        return _no("autotune_probe_failed")
    # A warmed exact shape is admissible on either kind of stream. Only
    # a miss needs the live capture state, queried on the launch device.
    if (device.index, M, N, K) not in _warmed:
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                return _no("capture:unwarmed")
    return True


def run_specialized_gemm_fp8_blockwise(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """DPS entry: Y = dequant(A) @ dequant(B).T, written into ``out``."""
    module = get_specialized_gemm_fp8_blockwise_sm120_module()
    module.run(a, b, a_scale, b_scale, out)
    _warmed.add((a.device.index, a.shape[0], b.shape[0], a.shape[1]))
    dispatch_stats["specialized"] += 1
    return out


def run_composable_fallback(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor,
    scale_major_mode=None,
    scale_granularity_mnk=(1, 128, 128),
) -> torch.Tensor:
    """Composable torch path for a declined explicit specialized call or
    an auto N=64 call with no eligible fused implementation. Correct for any
    shape (including 128-unaligned N), either scale layout, and any scale
    granularity; not performance-tuned."""
    M, K = a.shape
    N = b.shape[0]
    gm, gn, gk = (int(x) for x in scale_granularity_mnk)
    a_s = a_scale.to(torch.float32)
    b_s = b_scale.to(torch.float32)
    if scale_major_mode == "MN":  # (k_blocks, *) -> (*, k_blocks)
        a_s = a_s.transpose(0, 1)
        b_s = b_s.transpose(0, 1)
    a_full = a_s.repeat_interleave(gm, dim=0)[:M].repeat_interleave(gk, dim=1)[:, :K]
    b_full = b_s.repeat_interleave(gn, dim=0)[:N].repeat_interleave(gk, dim=1)[:, :K]
    a32 = a.to(torch.float32) * a_full
    b32 = b.to(torch.float32) * b_full
    out.copy_((a32 @ b32.T).to(out.dtype))
    dispatch_stats["specialized_composable_fallback"] += 1
    return out


def warmup(device: torch.device = None) -> None:
    """Build the module and launch every admitted M of every allowlisted
    (N, K) class so each dispatched kernel specialization loads before
    CUDA-graph capture (the per-class dispatcher picks different kernels
    for different M ranges; lazy kernel load happens here, not under
    capture). Warmup is per device."""
    dev = device or torch.device("cuda")
    for (N, K), m_max in sorted(_allowlist().items()):
        for M in range(1, m_max + 1):
            a = torch.zeros(M, K, dtype=torch.float8_e4m3fn, device=dev)
            b = torch.zeros(N, K, dtype=torch.float8_e4m3fn, device=dev)
            a_s = torch.ones(M, K // 128, dtype=torch.float32, device=dev)
            b_s = torch.ones(
                (N + 127) // 128, K // 128, dtype=torch.float32, device=dev
            )
            y = torch.empty(M, N, dtype=torch.bfloat16, device=dev)
            run_specialized_gemm_fp8_blockwise(a, b, a_s, b_s, y)
    torch.cuda.synchronize()


def check_specialized_requirement(
    a,
    b,
    a_scale,
    b_scale,
    scale_major_mode=None,
    mma_sm=1,
    scale_granularity_mnk=(1, 128, 128),
    out=None,
    out_dtype=None,
    backend="specialized",
    batch_invariant=False,
):
    """Check auto admission; explicit specialized requests are guarded at dispatch."""
    if batch_invariant:
        return False
    if backend == "specialized":
        # Explicitly selected: always accepted — the dispatch body serves it
        # with the kernel when the contract guard passes, else with the
        # composable torch fallback (never another fused backend). A module
        # build/load failure on an explicit request RAISES (an explicit
        # backend is never silently substituted).
        return True
    if not is_specialized_supported(
        a,
        b,
        a_scale,
        b_scale,
        scale_major_mode,
        scale_granularity_mnk,
        out,
        out_dtype,
    ):
        return False
    # A fixed-grid launch on a device that cannot run it in one wave loses to
    # the stock kernel: leave auto to cutlass (explicit requests are not
    # affected; they return above). Only a call with an explicit "K" layout
    # is handed over: cutlass rejects an omitted scale_major_mode, so such a
    # call keeps specialized as its auto backend.
    ctas = _SINGLE_WAVE_CTAS.get((a.shape[0], b.shape[0], a.shape[1]))
    if ctas is not None and scale_major_mode == "K" and _sm_count(a.device) < ctas:
        fallback_reasons.append(("specialized", f"device:sm_count_below_{ctas}"))
        return False
    # Auto admission additionally requires the module to actually build and
    # load: a missing toolkit, a jit-cache install without this module, or a
    # compile failure must not raise out of a ``backend="auto"`` call. The
    # failure is recorded and auto resolves to the stock backend instead.
    try:
        get_specialized_gemm_fp8_blockwise_sm120_module()
    except Exception as e:  # noqa: BLE001 - any build/load failure falls back
        kind = e.kind if isinstance(e, _ModuleUnavailable) else type(e).__name__
        fallback_reasons.append(("specialized", f"module_unavailable:{kind}"))
        return False
    return True
