# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM100a (B200) backend of the multi-head latent MoE routed-expert GEMMs (CuTe DSL).

Expert MLPs over the shared plan: the same plan (128-row expert blocks, ``blk_e``, ``nvb``, ``src``; ``plan`` or
``plan_fast``) drives either the fused flash-MLP kernel ``_sm100_fused`` (default where ``supports_fused_sm100``: up GEMM,
SwiGLU and down GEMM per pair of expert blocks with h on chip, bitwise equal to the two GEMMs) or two persistent tcgen05
grouped GEMMs:

1. up:   ``h[m_max, I] = swiglu7(x_rows[src] @ W13[e])`` in bf16 (fp32 accumulation, clamped SwiGLU on the accumulators,
   one bf16 rounding), gate/up interleaved on N so every (gate, up) pair is thread-local in the TMEM epilogue; the rows
   are gathered from ``x_rows`` by TMA gather4 into a per-block resident A buffer (no permuted copy of x);
2. down: ``y[m_max, D] = h @ W_down[e]``, fp32 accumulation, bf16 slot rows (one rounding).

Kernels: ``_sm100_gemm2cta`` (2-CTA, M=256 tiles over pairs of same-expert blocks listed by ``_plan_cute.pair_units``) when the
shape allows (up: D <= 512; down: D % 256 == 0), else ``_sm100_gemm`` (1-CTA). Weights are stored K-major:
``w13t [G, 2I, D]`` (row ``2j`` gate ``j``, ``2j+1`` up ``j``) and ``w2t [G, D, I]``. Every output element is computed by
one CTA in a fixed K order: y is bitwise deterministic.
"""

import functools

import torch

from ._layout import interleave_gate_up

BLOCK_M = 128  # rows per plan block
_BM = BLOCK_M


def supports_sm100(dim: int, inter: int, experts: int, device) -> bool:
    """True when the CuTe DSL kernels cover this shape on this device."""
    device = torch.device(device)
    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] != 10:
        return False
    if dim % 128 or (2 * inter) % 256 or inter % 64 or experts < 1:
        return False
    try:
        import cutlass  # noqa: F401
    except ImportError:
        return False
    return True


def prepare_sm100_weights(
    w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor
):
    """Checkpoint layout (``w_gate``/``w_up`` [G, D, I], ``w_down`` [G, I, D], bf16) -> ``(w13t [G, 2I, D], w2t [G, D, I])``."""
    w13t = interleave_gate_up(w_gate, w_up).transpose(1, 2).contiguous()
    w2t = w_down.transpose(1, 2).contiguous()
    return w13t, w2t


def _down_bn(dim: int) -> int:
    return 256 if dim % 256 == 0 else 128


@functools.cache
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _cute_tensor(t: torch.Tensor, leading_dim: int):
    from cutlass.cute.runtime import from_dlpack

    return from_dlpack(t, assumed_align=16).mark_layout_dynamic(leading_dim=leading_dim)


@functools.cache
def _compiled(k_dim: int, n_dim: int, swiglu: bool, bn: int, gather: bool):
    """Compile one GEMM for these static dims on representative tensors (shapes and strides stay dynamic)."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from ._sm100_gemm import GroupedGemmSm100

    gemm = GroupedGemmSm100(k_dim, n_dim, swiglu, bn, gather_resident=gather)
    dev = torch.cuda.current_device()
    m = 2 * _BM
    a = torch.zeros(m, k_dim, dtype=torch.bfloat16, device=dev)
    b = torch.zeros(2, n_dim, k_dim, dtype=torch.bfloat16, device=dev)
    c_dtype = torch.bfloat16
    c = torch.zeros(m, n_dim // 2 if swiglu else n_dim, dtype=c_dtype, device=dev)
    blk = torch.zeros(m // _BM, dtype=torch.int32, device=dev)
    nvb = torch.zeros(1, dtype=torch.int32, device=dev)
    src = torch.zeros(m, dtype=torch.int32, device=dev)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute.compile(
        gemm,
        _cute_tensor(a, 1),
        _cute_tensor(b.permute(1, 2, 0), 1),
        _cute_tensor(c, 1),
        _cute_tensor(blk, 0),
        _cute_tensor(nvb, 0),
        _cute_tensor(src, 0),
        cutlass.Float32(1.0),
        cutlass.Float32(1.0),
        cutlass.Int32(1),
        stream,
    )


def _launch(
    k_dim,
    n_dim,
    swiglu,
    bn,
    gather,
    a,
    b,
    c,
    blk_e,
    nvb,
    src,
    alpha,
    limit,
    m_rows,
    ctas=None,
):
    import cuda.bindings.driver as cuda

    fn = _compiled(k_dim, n_dim, swiglu, bn, gather)
    n_tiles = n_dim // bn
    units = m_rows // _BM if gather else (m_rows // _BM) * n_tiles
    ctas = ctas or max(1, min(_sm_count(c.device.index or 0), units))
    fn(
        _cute_tensor(a, 1),
        _cute_tensor(b.permute(1, 2, 0), 1),
        _cute_tensor(c, 1),
        _cute_tensor(blk_e, 0),
        _cute_tensor(nvb, 0),
        _cute_tensor(src, 0),
        float(alpha),
        float(limit),
        ctas,
        cuda.CUstream(torch.cuda.current_stream(c.device).cuda_stream),
    )


def _gather_in_kernel(dim: int) -> bool:
    from ._sm100_gemm import resident_b_stages

    return resident_b_stages(dim) >= 3


@functools.cache
def _compiled_2cta(k_dim: int, n_dim: int, swiglu: bool, gather: bool):
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from ._sm100_gemm2cta import GroupedGemm2CtaSm100

    gemm = GroupedGemm2CtaSm100(k_dim, n_dim, swiglu, 256, gather_resident=gather)
    dev = torch.cuda.current_device()
    m = 2 * _BM
    a = torch.zeros(m, k_dim, dtype=torch.bfloat16, device=dev)
    b = torch.zeros(2, n_dim, k_dim, dtype=torch.bfloat16, device=dev)
    c_dtype = torch.bfloat16
    c = torch.zeros(m, n_dim // 2 if swiglu else n_dim, dtype=c_dtype, device=dev)
    i32 = dict(dtype=torch.int32, device=dev)
    blk, nvb, src = (
        torch.zeros(m // _BM, **i32),
        torch.zeros(1, **i32),
        torch.zeros(m, **i32),
    )
    units, n_units = torch.zeros(m // _BM, **i32), torch.zeros(1, **i32)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute.compile(
        gemm,
        _cute_tensor(a, 1),
        _cute_tensor(b.permute(1, 2, 0), 1),
        _cute_tensor(c, 1),
        _cute_tensor(blk, 0),
        _cute_tensor(nvb, 0),
        _cute_tensor(src, 0),
        _cute_tensor(units, 0),
        _cute_tensor(n_units, 0),
        cutlass.Float32(1.0),
        cutlass.Float32(1.0),
        cutlass.Int32(1),
        stream,
    )


def pair_units(blk_e: torch.Tensor, nvb: torch.Tensor):
    """2-CTA work units (see ``_plan_cute.pair_units``): ``(units [m_blocks] int32, n_units [1] int32)``, one launch, no host
    sync."""
    from ._plan_cute import pair_units as _pair_units

    return _pair_units(blk_e, nvb)


def _launch_2cta(
    k_dim,
    n_dim,
    swiglu,
    gather,
    a,
    b,
    c,
    blk_e,
    nvb,
    src,
    units,
    alpha,
    limit,
    ctas=None,
):
    import cuda.bindings.driver as cuda

    fn = _compiled_2cta(k_dim, n_dim, swiglu, gather)
    clusters = (
        max(1, ctas // 2)
        if ctas
        else max(1, min(_sm_count(c.device.index or 0) // 2, blk_e.numel()))
    )
    fn(
        _cute_tensor(a, 1),
        _cute_tensor(b.permute(1, 2, 0), 1),
        _cute_tensor(c, 1),
        _cute_tensor(blk_e, 0),
        _cute_tensor(nvb, 0),
        _cute_tensor(src, 0),
        _cute_tensor(units[0], 0),
        _cute_tensor(units[1], 0),
        float(alpha),
        float(limit),
        clusters,
        cuda.CUstream(torch.cuda.current_stream(c.device).cuda_stream),
    )


USE_2CTA = True  # False forces the 1-CTA kernels (A/B comparisons)


def _up_2cta(dim: int) -> bool:
    from ._sm100_gemm2cta import resident_b_stages_2cta

    return USE_2CTA and resident_b_stages_2cta(dim) >= 4


def _down_2cta(dim: int) -> bool:
    return USE_2CTA and dim % 256 == 0


def gather_rows(x_rows: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """Expert-sorted operand ``a [m_max, D]``: row ``r`` is ``x_rows[src[r]]`` (padding rows read row 0, never used)."""
    return x_rows.index_select(0, src.clamp(min=0))


def up_sm100(x_rows, src, w13t, blk_e, nvb, h, alpha, limit, units=None, ctas=None):
    """``h = swiglu7(x_rows[src] @ W13[e])`` on the used blocks. ``x_rows`` [T*H, D] bf16 (unpermuted rows), ``h`` [m_max, I].
    ``units``: ``pair_units(blk_e, nvb)`` for the 2-CTA kernel (computed here when omitted); ``ctas``: grid override (tests)."""
    dim, n2 = x_rows.shape[1], w13t.shape[1]
    if _up_2cta(dim):
        units = pair_units(blk_e, nvb) if units is None else units
        _launch_2cta(
            dim,
            n2,
            True,
            True,
            x_rows,
            w13t,
            h,
            blk_e,
            nvb,
            src,
            units,
            alpha,
            limit,
            ctas,
        )
    elif _gather_in_kernel(dim):
        _launch(
            dim,
            n2,
            True,
            256,
            True,
            x_rows,
            w13t,
            h,
            blk_e,
            nvb,
            src,
            alpha,
            limit,
            h.shape[0],
            ctas,
        )
    else:
        a = gather_rows(x_rows, src)
        _launch(
            dim,
            n2,
            True,
            256,
            False,
            a,
            w13t,
            h,
            blk_e,
            nvb,
            src,
            alpha,
            limit,
            h.shape[0],
            ctas,
        )
    return h


def down_sm100(h, w2t, blk_e, nvb, src, y, units=None, ctas=None):
    """``y = h @ W_down[e]`` on the used blocks, fp32 accumulation; ``y`` bf16 (one rounding)."""
    if y.dtype != torch.bfloat16:
        raise ValueError("y must be bf16")
    inter, dim = h.shape[1], w2t.shape[1]
    if _down_2cta(dim):
        units = pair_units(blk_e, nvb) if units is None else units
        _launch_2cta(
            inter, dim, False, False, h, w2t, y, blk_e, nvb, src, units, 0.0, 0.0, ctas
        )
    else:
        _launch(
            inter,
            dim,
            False,
            _down_bn(dim),
            False,
            h,
            w2t,
            y,
            blk_e,
            nvb,
            src,
            0.0,
            0.0,
            h.shape[0],
            ctas,
        )
    return y


USE_FUSED = True  # False forces the two-GEMM path (A/B comparisons)


def supports_fused_sm100(dim: int, inter: int) -> bool:
    """Shapes of the fused flash-MLP kernel (``_sm100_fused``): the D=256 y accumulator takes half of TMEM, I in chunks of
    128 intermediate units (``_sm100_fused.CHUNK``)."""
    return dim == 256 and inter % 128 == 0


@functools.cache
def _compiled_fused(dim: int, inter: int, **opts):
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from ._sm100_fused import FusedMlp2CtaSm100

    kern = FusedMlp2CtaSm100(dim, inter, **opts)
    dev = torch.cuda.current_device()
    m = 2 * _BM
    i32 = dict(dtype=torch.int32, device=dev)
    a = torch.zeros(m, dim, dtype=torch.bfloat16, device=dev)
    w13 = torch.zeros(2, 2 * inter, dim, dtype=torch.bfloat16, device=dev)
    w2 = torch.zeros(2, dim, inter, dtype=torch.bfloat16, device=dev)
    y = torch.zeros(m, dim, dtype=torch.bfloat16, device=dev)
    blk, nvb, src = (
        torch.zeros(m // _BM, **i32),
        torch.zeros(1, **i32),
        torch.zeros(m, **i32),
    )
    units, n_units = torch.zeros(m // _BM, **i32), torch.zeros(1, **i32)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute.compile(
        kern,
        _cute_tensor(a, 1),
        _cute_tensor(w13.permute(1, 2, 0), 1),
        _cute_tensor(w2.permute(1, 2, 0), 1),
        _cute_tensor(y, 1),
        _cute_tensor(blk, 0),
        _cute_tensor(nvb, 0),
        _cute_tensor(src, 0),
        _cute_tensor(units, 0),
        _cute_tensor(n_units, 0),
        cutlass.Float32(1.0),
        cutlass.Float32(1.0),
        cutlass.Int32(1),
        stream,
    )


def fused_sm100(
    x_rows, src, w13t, w2t, blk_e, nvb, y, alpha, limit, units=None, ctas=None, **opts
):
    """``y = swiglu7(x_rows[src] @ W13[e]) @ W_down[e]`` per used block in one kernel (h on chip); bitwise equal to
    ``up_sm100`` + ``down_sm100``. ``y`` [m_max, D] bf16; ``ctas``: grid override (tests)."""
    import cuda.bindings.driver as cuda

    dim, inter = x_rows.shape[1], w2t.shape[2]
    units = pair_units(blk_e, nvb) if units is None else units
    if y.dtype != torch.bfloat16:
        raise ValueError("y must be bf16")
    fn = _compiled_fused(dim, inter, **opts)
    clusters = (
        max(1, ctas // 2)
        if ctas
        else max(1, min(_sm_count(y.device.index or 0) // 2, blk_e.numel()))
    )
    fn(
        _cute_tensor(x_rows, 1),
        _cute_tensor(w13t.permute(1, 2, 0), 1),
        _cute_tensor(w2t.permute(1, 2, 0), 1),
        _cute_tensor(y, 1),
        _cute_tensor(blk_e, 0),
        _cute_tensor(nvb, 0),
        _cute_tensor(src, 0),
        _cute_tensor(units[0], 0),
        _cute_tensor(units[1], 0),
        float(alpha),
        float(limit),
        clusters,
        cuda.CUstream(torch.cuda.current_stream(y.device).cuda_stream),
    )
    return y


def run_experts_sm100(
    x_rows, src, blk_e, nvb, w13t, w2t, m_max, alpha, limit, fused=None
):
    """Expert MLPs over the planned rows. ``x_rows`` [T*H, D] bf16; returns ``y`` [m_max, D] bf16 (one rounding of the fp32
    accumulators) at the sorted rows (unweighted; padding rows hold anything). ``fused``
    (default: ``USE_FUSED`` where ``supports_fused_sm100``) runs the fused kernel, else the up and down GEMMs; same bits."""
    dim = x_rows.shape[1]
    inter = w2t.shape[2]
    if fused is None:
        fused = USE_FUSED and supports_fused_sm100(dim, inter)
    if fused:
        y = torch.empty((m_max, dim), dtype=torch.bfloat16, device=x_rows.device)
        return fused_sm100(x_rows, src, w13t, w2t, blk_e, nvb, y, alpha, limit)
    units = pair_units(blk_e, nvb) if _up_2cta(dim) or _down_2cta(dim) else None
    h = torch.empty((m_max, inter), dtype=torch.bfloat16, device=x_rows.device)
    up_sm100(x_rows, src, w13t, blk_e, nvb, h, alpha, limit, units)
    y = torch.empty((m_max, dim), dtype=torch.bfloat16, device=x_rows.device)
    down_sm100(h, w2t, blk_e, nvb, src, y, units)
    return y
