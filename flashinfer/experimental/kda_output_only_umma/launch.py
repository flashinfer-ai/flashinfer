"""Host side of the UMMA output-only KDA decode: availability check, compile cache
and launch. The caller (``kda_decode_wy_output_only``) validates the contract and
builds the argument list shared with the WY kernel."""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch
from cutlass.cute.runtime import from_dlpack

from flashinfer.gdn_kernels.device_target import (
    gdn_compile_options,
    gdn_device_target,
)

# Number of UMMA launches issued (tests read it to confirm the backend ran).
_LAUNCHES = 0
_KERNELS: dict = {}
_T_MAX = 16


class _Device(NamedTuple):
    """Call-independent facts of one CUDA device, resolved once (``_device``)."""

    unavailable: Optional[str]  # why the backend cannot run here, else None
    target_key: tuple  # gdn_device_target(...).compile_key
    num_sms: int
    # SM107 (Rubin): min_blocks_per_mp > 1 makes the DSL auto-derive an SMEM carveout
    # that faults (#4957); the WY kernel forces 1 there too. Other SM10x parts keep
    # the build's own occupancy bound (ctas_per_sm).
    min_blocks: Optional[int]


_DEVICES: dict = {}  # CUDA device index -> _Device


def _resolve_device(index: int) -> _Device:
    try:
        from . import kda_output_only_umma  # noqa: F401  (CuTe DSL with tcgen05)
    except (ImportError, RuntimeError) as e:  # pragma: no cover
        return _Device(
            f"UMMA module import failed ({type(e).__name__}: {e})", (), 0, None
        )
    cc = tuple(torch.cuda.get_device_capability(index))
    if cc[0] != 10:
        return _Device(f"needs SM10x (tcgen05), got SM{cc[0]}{cc[1]}", (), 0, None)
    try:
        target = gdn_device_target(torch.device("cuda", index))
    except (RuntimeError, ValueError) as e:
        return _Device(f"no usable compile target ({e})", (), 0, None)
    # tcgen05 needs an architecture-specific (sm_10Xa) or family (sm_10Xf) compile
    # target; e.g. CUTE_DSL_ARCH=sm_100 resolves to plain sm_100, where the WY kernel
    # compiles but this one cannot.
    if target.major != 10 or target.arch[-1] not in "af":
        return _Device(
            f"compile target {target.arch} lacks tcgen05 (needs sm_10Xa / sm_10Xf; "
            "check CUTE_DSL_ARCH)",
            (),
            0,
            None,
        )
    return _Device(
        None, target.compile_key, target.num_sms, 1 if cc == (10, 7) else None
    )


def _device(device: torch.device) -> _Device:
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    d = _DEVICES.get(index)
    if d is None:
        d = _DEVICES[index] = _resolve_device(index)
    return d


def kda_oo_umma_unavailable_reason(device: torch.device, T: int) -> Optional[str]:
    """``None`` when the UMMA backend can run this configuration, else why not."""
    why = _device(device).unavailable
    if why is not None:
        return why
    if not 1 <= T <= _T_MAX:
        return f"T={T} outside [1, {_T_MAX}]"
    return None


# backend="auto" (with FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1) picks this kernel
# up to this many tokens: B200 / H=12 (ncu, B 1-2048) measured it 1.03-1.25x faster
# than the WY kernel at T <= 8 (dense) and 1.14-2.02x (drop-in); at T = 16 it is
# about even (dense 0.96-0.98x at B >= 512, drop-in 0.94-1.06x), so not selected.
_AUTO_T_MAX = 8


def kda_oo_umma_auto_ok(device: torch.device, T: int) -> bool:
    """Whether ``backend="auto"`` (with the experimental opt-in) should pick this
    kernel: where it is measured faster than the WY kernel and can run."""
    return 1 <= T <= _AUTO_T_MAX and _device(device).unavailable is None


# Persistent grid (CTAs stride over the work items) where it measured faster on B200
# (H=12, ncu, B 128 / 2048): T > 8 (dense 1.01-1.11x with the next-item input
# prefetch, drop-in 1.07-1.12x) and the drop-in at T <= 4 (1.00-1.03x); else one item
# per CTA (dense T <= 8: the persistent grid 1-8 % slower; drop-in T 5-8 even to 9 %
# slower). The persistent grid is sized num_sms * ctas_per_sm(T), the occupancy the
# build's min_blocks_per_mp bound guarantees; where that bound is forced to 1 (SM107,
# below) the residency is not known (registers may then limit it), so those parts keep
# one item per CTA, which lets the hardware fill each SM with however many CTAs fit.
# The next-item input prefetch (registers loaded during the current item) is on for
# the dense persistent grid only (drop-in T = 16 0.98x, mixed elsewhere). Tests set
# _PERSISTENT / _PREFETCH_NEXT to force either choice.
_PERSISTENT: Optional[bool] = None
_PREFETCH_NEXT: Optional[bool] = None


def _use_persistent(T: int, min_blocks: Optional[int], dropin: bool) -> bool:
    if _PERSISTENT is not None:
        return _PERSISTENT
    if min_blocks is not None:
        return False
    return T > 8 or (dropin and T <= 4)


def _use_prefetch_next(dropin: bool) -> bool:
    if _PREFETCH_NEXT is not None:
        return _PREFETCH_NEXT
    return not dropin


def _base_align(t: torch.Tensor) -> int:
    """Largest power of two (up to 16) dividing the tensor's base address."""
    p = t.data_ptr()
    return 16 if p % 16 == 0 else p & -p


def _redeclare(t: torch.Tensor, align: int, dropin: bool):
    """The kernel argument for ``t`` declaring its real base alignment (the DSL
    rejects a call whose pointer is less aligned than declared); same layout
    marking as the caller's descriptor."""
    d = from_dlpack(t, assumed_align=align)
    if dropin:
        return d.mark_layout_dynamic(leading_dim=t.dim() - 1)
    return d.mark_compact_shape_dynamic(
        mode=0, stride_order=tuple(range(t.dim())), divisibility=1
    )


def run_kda_oo_umma(
    args: list,
    *,
    device: torch.device,
    T: int,
    gate_mode: int,
    has_dt_bias: bool,
    beta_is_logit: bool,
    emit_corrections: bool,
    vllm_dropin: bool,
    null_min: int,
    HV: int,
    H: int,
    gate: torch.Tensor,
    kg_cache: Optional[torch.Tensor] = None,
) -> None:
    """Compile (once per specialisation) and launch on ``args`` -- the
    ``KdaDecodeWyOutputOnlyKernel`` argument list. ``gate`` is the tensor behind
    ``args[3]`` and, in the drop-in, ``kg_cache`` the one behind ``args[11]``: the
    kernel reads gate rows with 16-byte loads and writes the kg key half with 16-byte
    stores where the base address and the strides allow it (multiples of 8
    elements), else with the 2-byte builds; their arguments are then re-declared
    with the real base alignment."""
    global _LAUNCHES
    d = _device(device)
    g_align = _base_align(gate)
    g_v4 = g_align == 16 and gate.stride(1) % 8 == 0
    kg_align = 16
    kg_v4 = True  # dense: the kg output is compact (16-byte stores only)
    if vllm_dropin:
        kg_align = _base_align(kg_cache)
        s0, s1, s2 = kg_cache.stride()[:3]
        kg_v4 = kg_align == 16 and (s0 | s1 | s2) % 8 == 0
    if g_align != 16 or kg_align != 16:
        args = list(args)
        if g_align != 16:
            args[3] = _redeclare(gate, g_align, vllm_dropin)
        if kg_align != 16:
            args[11] = _redeclare(kg_cache, kg_align, True)
    persistent = _use_persistent(T, d.min_blocks, vllm_dropin)
    prefetch_next = persistent and _use_prefetch_next(vllm_dropin)
    key = (
        d.target_key,
        persistent,
        prefetch_next,
        g_v4,
        g_align,
        T,
        gate_mode,
        has_dt_bias,
        beta_is_logit,
        emit_corrections,
        vllm_dropin,
        null_min,
        HV,
        H,
        kg_v4,
        kg_align,
    )
    fn = _KERNELS.get(key)
    if fn is None:
        import cutlass.cute as cute

        from .kda_output_only_umma import KdaOutputOnlyUmma

        kernel = KdaOutputOnlyUmma(
            T,
            gate_mode=gate_mode,
            has_dt_bias=has_dt_bias,
            beta_is_logit=beta_is_logit,
            emit_corrections=emit_corrections,
            vllm_dropin=vllm_dropin,
            null_min=null_min,
            kg_v4=kg_v4,
            min_blocks=d.min_blocks,
            g_v4=g_v4,
            hv_heads=HV,
            q_heads=H,
            num_sms=d.num_sms,
            persistent=persistent,
            prefetch_next=prefetch_next,
        )
        fn = cute.compile[gdn_compile_options(device)](kernel, *args)
        _KERNELS[key] = fn
    fn(*args)
    _LAUNCHES += 1
