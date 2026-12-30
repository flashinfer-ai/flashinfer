# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM90 (Hopper) CuTe DSL backend of the multi-head latent MoE: the routed-expert GEMMs.

Expert MLPs on H100/H200 (plan/combine stay shared; plan with ``bm`` from ``select_block_m``, 64 or 128):

- fused (default where ``supports_fused``): one persistent kernel, both GEMMs per ``bm``-row expert block with h kept on chip.
- K1 + K2 (all other supported shapes, ``bm = SM90_BLOCK_M``): K1 up + clamped SwiGLU writes h bf16 [m_max, I], K2 down.

Weights from ``prepare_sm90_weights`` and ``run_experts_sm90`` agree on the W13 column order by default
(``default_h_vec``: 2 where the fused kernel applies, else 4).

Slot rows y [m_max, D] are bf16: fp32 accumulation, one rounding. Every path is deterministic and the fused kernel's y
equals K1 + K2's bit for bit.

Weight layout (``prepare_sm90_weights``): ``w13`` [G, 2I, D] and ``w2`` [G, D, I], both K-major. W13 columns are gate/up
pairs (column ``2p`` gate, ``2p + 1`` up of one intermediate unit, adjacent accumulator registers of one thread), and within
every ``8 * h_vec``-column block the units are ordered so that each wgmma thread owns ``h_vec`` consecutive units of a row
(``sm90_w13_column_order``): ``h_vec=2`` is the order the fused kernel's register operand needs (K1 then writes h with
4-byte stores), ``h_vec=4`` gives K1 8-byte stores. W_down rows are permuted within 32-row blocks (``sm90_w2_row_order``) so
that each thread owns 8 consecutive y columns. Both are pure permutations: h and y keep their natural column order.
"""

import functools
from typing import Any, Dict, Tuple

import torch

SM90_BLOCK_M = 128  # rows per expert block of the plan these kernels consume
BLOCK_M = SM90_BLOCK_M  # the name api.py plans with


def sm90_w13_column_order(
    inter: int, h_vec: int = 2, device=None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """For each of the 2I W13 columns: (intermediate unit, 0 = gate / 1 = up).

    Column ``c = 8*h_vec*b + 8*s + 2*q + t`` (block ``b``, accumulator group ``s < h_vec``, quad lane ``q < 4``, ``t``
    gate/up) holds unit ``h_vec*(4*b + q) + s``: the wgmma thread with quad lane ``q`` owns ``h_vec`` consecutive units of a
    row. With ``h_vec=2`` the units of a thread are those of its wgmma A fragment (k = 2q, 2q+1, 2q+8, 2q+9 of each k16 step).
    """
    if h_vec not in (2, 4) or inter % (4 * h_vec):
        raise ValueError(
            f"h_vec must be 2 or 4 and the intermediate size a multiple of {4 * h_vec}"
        )
    c = torch.arange(2 * inter, device=device)
    blk, s, q, t = c // (8 * h_vec), (c % (8 * h_vec)) // 8, (c % 8) // 2, c % 2
    return h_vec * (4 * blk + q) + s, t


def sm90_w2_row_order(dim: int, device=None) -> torch.Tensor:
    """For each of the D W_down rows (y columns of the wgmma tile): the y column it computes.

    Row ``c = 32*b + 8*j + 2*q + t`` (accumulator group ``j < 4``, quad lane ``q``) holds y column ``32*b + 8*q + 2*j + t``:
    the thread with quad lane ``q`` owns 8 consecutive y columns of a row (16-byte stores)."""
    if dim % 32:
        raise ValueError("head dim must be a multiple of 32")
    c = torch.arange(dim, device=device)
    return 32 * (c // 32) + 8 * ((c % 8) // 2) + 2 * ((c % 32) // 8) + c % 2


def prepare_sm90_weights(
    w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor, h_vec=None
):
    """Checkpoint layout (``w_gate``/``w_up`` [G, D, I], ``w_down`` [G, I, D], bf16) -> ``(w13 [G, 2I, D], w2 [G, D, I])``.

    ``h_vec`` (2 or 4, default ``default_h_vec``) is the W13 column order; run with the same value. The fused kernel
    needs 2."""
    if (
        w_gate.shape != w_up.shape
        or w_gate.ndim != 3
        or w_down.shape != (w_gate.shape[0], w_gate.shape[2], w_gate.shape[1])
    ):
        raise ValueError("expected w_gate/w_up [G, D, I] and w_down [G, I, D]")
    groups, dim, inter = w_gate.shape
    h_vec = default_h_vec(dim, inter) if h_vec is None else h_vec
    unit, is_up = sm90_w13_column_order(inter, h_vec, w_gate.device)
    w13 = torch.empty(
        (groups, 2 * inter, dim), dtype=w_gate.dtype, device=w_gate.device
    )
    chunk = max(1, (1 << 27) // (dim * inter * 2))  # bound the temporaries to ~256 MB
    for g0 in range(0, groups, chunk):
        gate_t = w_gate[g0 : g0 + chunk].transpose(1, 2)  # [g, I, D]
        up_t = w_up[g0 : g0 + chunk].transpose(1, 2)
        w13[g0 : g0 + chunk] = torch.where(
            is_up.bool()[None, :, None], up_t[:, unit], gate_t[:, unit]
        )
    w2 = w_down.transpose(1, 2)[:, sm90_w2_row_order(dim, w_down.device)].contiguous()
    return w13, w2


def supports_sm90(dim: int, inter: int, experts: int, device) -> bool:
    """Shapes and devices the SM90 kernels implement (``prepare_weights`` raises for the others)."""
    try:
        if torch.cuda.get_device_capability(device) != (9, 0):
            return False
        import cutlass  # noqa: F401
    except Exception:
        return False
    k1_ok = dim % 64 == 0 and 64 <= dim <= 512 and inter % 128 == 0
    k2_ok = (dim <= 256 or dim % 256 == 0) and dim % 32 == 0 and inter % 64 == 0
    return k1_ok and k2_ok and experts >= 1


def supports_fused(dim: int, inter: int) -> bool:
    """Shapes of the fused kernel (64 x D fp32 y accumulators per consumer warpgroup must fit the register file)."""
    return dim in (128, 256) and inter % 64 == 0 and inter >= 128


def select_block_m(tokens: int, top_k: int, experts: int, dim: int, inter: int) -> int:
    """Select plan block size for SM90: 64 for small token counts on the fused path, else 128."""
    if supports_fused(dim, inter) and tokens * top_k <= 48 * experts:
        return 64
    return SM90_BLOCK_M


def needs_work_cnt(dim: int, inter: int) -> bool:
    """True when SM90 uses the fused dynamic-queue kernel and can consume a pre-zeroed work counter."""
    return supports_fused(dim, inter)


def default_h_vec(dim: int, inter: int) -> int:
    """W13 column order used by default: 2 (the fused kernel's) where it applies, else 4 (K1's 8-byte h stores)."""
    return 2 if supports_fused(dim, inter) else 4


@functools.lru_cache(maxsize=None)
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@functools.lru_cache(maxsize=None)
def _max_ctas(cluster_m: int, device_index: int) -> int:
    from ...cute_dsl.utils import get_max_active_clusters

    sms = _sm_count(device_index)
    try:
        clusters = min(get_max_active_clusters(cluster_m), sms // cluster_m)
    except Exception:
        clusters = sms // cluster_m
    return clusters * cluster_m


_COMPILED: Dict[tuple, Any] = {}


def _compiled(
    kind: str, dim: int, inter: int, num_ctas: int, ptrs, scalars, stream: int, **opts
):
    key = (kind, dim, inter, num_ctas, tuple(sorted(opts.items())))
    fn = _COMPILED.get(key)
    if fn is not None:
        return fn
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from ...cute_dsl.utils import make_ptr
    from ._sm90_kernels import (
        Sm90DownKernel,
        Sm90FusedMlpConfig,
        Sm90FusedMlpKernel,
        Sm90UpSwigluKernel,
    )

    bf16, i32 = cutlass.BFloat16, cutlass.Int32
    kern: Any
    dtypes: Tuple[Any, ...]
    if kind == "up":
        kern = Sm90UpSwigluKernel(dim, 2 * inter, **opts)
        dtypes = (bf16, bf16, bf16, i32, i32, i32)
    elif kind == "down":
        kern = Sm90DownKernel(dim, inter, **opts)
        dtypes = (bf16, bf16, bf16, i32, i32, i32)
    else:
        kern = Sm90FusedMlpKernel(Sm90FusedMlpConfig(dim, inter, **opts))
        dtypes = (bf16, bf16, bf16, bf16, i32, i32, i32, i32)
    args = [
        make_ptr(
            dt, p, cute.AddressSpace.gmem, assumed_align=16 if dt is not i32 else 4
        )
        for dt, p in zip(dtypes, ptrs, strict=True)
    ]
    compile_scalars = [
        cutlass.Float32(v) if isinstance(v, float) else v for v in scalars
    ]
    fn = cute.compile(
        kern,
        *args,
        *compile_scalars,
        num_ctas=num_ctas,
        stream=cuda.CUstream(stream),
        options="--enable-tvm-ffi --gpu-arch=sm_90a",
    )
    _COMPILED[key] = fn
    return fn


def _device_index(t: torch.Tensor) -> int:
    return t.device.index if t.device.index is not None else torch.cuda.current_device()


def _check_rows(a_rows: int, m_max: int) -> None:
    """Row indices (``src``, sorted rows) are int32; element offsets into x, h and y are 64-bit."""
    if max(a_rows, m_max) >= 2**31:
        raise ValueError(f"x rows ({a_rows}) and m_max ({m_max}) must be below 2**31")


def _slot_rows(m_max: int, dim: int, device, out=None) -> torch.Tensor:
    if out is None:
        return torch.empty((m_max, dim), dtype=torch.bfloat16, device=device)
    if (
        out.dtype != torch.bfloat16
        or tuple(out.shape) != (m_max, dim)
        or not out.is_contiguous()
    ):
        raise ValueError(f"out must be contiguous bf16 [{m_max}, {dim}]")
    return out


def run_up_sm90(
    a_rows,
    src,
    blk_e,
    nvb,
    w13,
    m_max,
    alpha=1.702,
    limit=7.0,
    *,
    h_vec=None,
    gather_a=True,
    cluster_m=1,
    stages=0,
    wg_sched=None,
    num_ctas=None,
    out=None,
):
    """K1 -> h bf16 [m_max, I]. ``gather_a``: ``a_rows`` are the x rows [T*H, D] gathered through ``src`` inside the kernel;
    otherwise ``a_rows`` is a permuted A buffer [m_max, D] (row r = sorted row r) loaded by TMA."""
    from ._sm90_kernels import MathWgSchedule

    groups, n2, dim = w13.shape
    inter = n2 // 2
    h_vec = default_h_vec(dim, inter) if h_vec is None else h_vec
    wg_sched = MathWgSchedule.PINGPONG if wg_sched is None else wg_sched
    _check_rows(a_rows.shape[0], m_max)
    h = _slot_rows(m_max, inter, a_rows.device, out)
    if m_max == 0:
        return h
    if a_rows.numel() > 0 and a_rows.data_ptr() % 16:
        raise ValueError("a_rows must be 16-byte aligned")
    num_ctas = num_ctas or _max_ctas(cluster_m, _device_index(a_rows))
    stream = torch._C._cuda_getCurrentRawStream(_device_index(a_rows))
    ptrs = (
        a_rows.data_ptr(),
        w13.data_ptr(),
        h.data_ptr(),
        blk_e.data_ptr(),
        nvb.data_ptr(),
        src.data_ptr(),
    )
    dims = (m_max, groups, a_rows.shape[0])
    fn = _compiled(
        "up",
        dim,
        inter,
        num_ctas,
        ptrs,
        dims,
        stream,
        cluster_m=cluster_m,
        alpha=float(alpha),
        limit=float(limit),
        b_stages=stages,
        gather_a=gather_a,
        h_vec=h_vec,
        wg_sched=wg_sched,
    )
    fn(*ptrs, *dims, stream)
    return h


def run_down_sm90(
    h,
    blk_e,
    nvb,
    w2,
    m_max,
    *,
    cluster_m=1,
    stages=0,
    src=None,
    num_ctas=None,
    out=None,
):
    """K2: y [m_max, D] bf16 = h @ W_down per 128-row expert block, fp32 accumulation."""
    groups, dim, inter = w2.shape
    _check_rows(m_max, m_max)
    y = _slot_rows(m_max, dim, h.device, out)
    if m_max == 0:
        return y
    num_ctas = num_ctas or _max_ctas(cluster_m, _device_index(h))
    stream = torch._C._cuda_getCurrentRawStream(_device_index(h))
    skip_pad = src is not None
    src_ref = src if skip_pad else nvb
    ptrs = (
        h.data_ptr(),
        w2.data_ptr(),
        y.data_ptr(),
        blk_e.data_ptr(),
        nvb.data_ptr(),
        src_ref.data_ptr(),
    )
    fn = _compiled(
        "down",
        dim,
        inter,
        num_ctas,
        ptrs,
        (m_max, groups),
        stream,
        cluster_m=cluster_m,
        stages=stages,
        skip_pad=skip_pad,
    )
    fn(*ptrs, m_max, groups, stream)
    return y


def run_fused_sm90(
    x_rows,
    src,
    blk_e,
    nvb,
    w13,
    w2,
    m_max,
    alpha=1.702,
    limit=7.0,
    *,
    bm=SM90_BLOCK_M,
    cluster_m=0,
    stages=0,
    a_bufs=0,
    num_ctas=None,
    work_cnt=None,
    out=None,
):
    """Fused up + SwiGLU + down, h on chip: y [m_max, D] bf16. Needs weights in the ``h_vec=2`` order.

    ``work_cnt``: optional pre-zeroed int32[1] counter (e.g. from ``_plan_cute.Workspace``) to avoid an extra
    stream memset between ``plan`` and the fused kernel.
    """
    groups, n2, dim = w13.shape
    inter = n2 // 2
    if not supports_fused(dim, inter):
        raise ValueError(f"fused kernel does not support D={dim} I={inter}")
    if bm not in (64, 128) or m_max % bm:
        raise ValueError(f"fused kernel needs bm in (64, 128) dividing m_max={m_max}")
    if x_rows.data_ptr() % 16:
        raise ValueError("x_rows must be 16-byte aligned")
    _check_rows(x_rows.shape[0], m_max)
    y = _slot_rows(m_max, dim, x_rows.device, out)
    if m_max == 0:
        return y
    cm = (1 if bm == 64 else 2) if cluster_m == 0 else cluster_m
    if cm not in (1, 2):
        raise ValueError(f"unsupported cluster_m={cm}, expected 1 or 2")
    dev = _device_index(x_rows)
    num_ctas = num_ctas or _max_ctas(cm, dev)
    if num_ctas % cm:
        raise ValueError(f"num_ctas={num_ctas} must be a multiple of cluster_m={cm}")
    stream = torch._C._cuda_getCurrentRawStream(dev)
    if work_cnt is None:
        from . import _plan_cute

        work_cnt = torch.empty(1, dtype=torch.int32, device=x_rows.device)
        _plan_cute._memset0(work_cnt)
    ptrs = (
        x_rows.data_ptr(),
        w13.data_ptr(),
        w2.data_ptr(),
        y.data_ptr(),
        blk_e.data_ptr(),
        nvb.data_ptr(),
        src.data_ptr(),
        work_cnt.data_ptr(),
    )
    scalars = (m_max, groups, x_rows.shape[0], 0.5 * float(alpha), float(limit))
    fn = _compiled(
        "fused",
        dim,
        inter,
        num_ctas,
        ptrs,
        scalars,
        stream,
        bm=bm,
        cluster_m=cm,
        w13_stages=stages,
        a_bufs=a_bufs,
    )
    fn(*ptrs, *scalars, stream)
    return y


def gather_rows(x_rows: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """Permuted A buffer: row r = x_rows[src[r]] (padding rows, src = -1, read row 0; their results are never used)."""
    return x_rows.index_select(0, src.clamp(min=0))


def _select_2gemm_tactic(num_x_rows: int, dim: int, inter: int):
    from ._sm90_kernels import MathWgSchedule

    small_batch = num_x_rows <= 1536
    fc1_cm = 1 if small_batch else 2
    fc2_cm = 1 if (small_batch or dim <= 64) else 2
    wg_sched = (
        MathWgSchedule.PINGPONG
        if (not small_batch and inter % 128 == 0)
        else MathWgSchedule.COOP
    )
    return wg_sched, fc1_cm, fc2_cm


def run_experts_sm90(
    x_rows,
    src,
    blk_e,
    nvb,
    w13,
    w2,
    m_max,
    alpha=1.702,
    limit=7.0,
    *,
    bm=SM90_BLOCK_M,
    work_cnt=None,
    fused=None,
    h_vec=None,
    cluster_up=0,
    cluster_down=0,
    gather_a=True,
):
    """Expert MLPs over the planned rows: x_rows [T*H, D] bf16, plan outputs, prepared weights (same ``h_vec``) -> y
    [m_max, D] bf16 (unweighted, at the sorted row positions; padding rows hold garbage). ``fused=None`` uses
    the fused kernel where it applies (it needs ``h_vec=2`` weights)."""
    if x_rows.dtype != torch.bfloat16 or not x_rows.is_contiguous():
        raise ValueError("x_rows must be contiguous bf16")
    dim, inter = w13.shape[2], w13.shape[1] // 2
    h_vec = default_h_vec(dim, inter) if h_vec is None else h_vec
    if fused is None:
        fused = h_vec == 2 and supports_fused(dim, inter)
    if fused:
        if h_vec != 2:
            raise ValueError("the fused kernel needs weights prepared with h_vec=2")
        return run_fused_sm90(
            x_rows,
            src,
            blk_e,
            nvb,
            w13,
            w2,
            m_max,
            alpha,
            limit,
            bm=bm,
            work_cnt=work_cnt,
        )
    if bm != SM90_BLOCK_M or m_max % SM90_BLOCK_M:
        raise ValueError(f"plan must use {SM90_BLOCK_M}-row blocks")
    wg_sched, auto_up_cm, auto_down_cm = _select_2gemm_tactic(
        x_rows.shape[0], dim, inter
    )
    up_cm = auto_up_cm if cluster_up == 0 else cluster_up
    down_cm = auto_down_cm if cluster_down == 0 else cluster_down
    a_rows = x_rows if gather_a else gather_rows(x_rows, src)
    h = run_up_sm90(
        a_rows,
        src,
        blk_e,
        nvb,
        w13,
        m_max,
        alpha,
        limit,
        h_vec=h_vec,
        gather_a=gather_a,
        cluster_m=up_cm,
        wg_sched=wg_sched,
    )
    return run_down_sm90(h, blk_e, nvb, w2, m_max, cluster_m=down_cm, src=src)
