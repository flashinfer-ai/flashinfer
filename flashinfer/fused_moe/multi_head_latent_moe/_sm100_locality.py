# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM100 locality-domain + Green Context execution for the 2-GEMM path of multi-head latent MoE.

Splits the ``G = H * E`` expert groups statically across locality domain 0 (``[0, split_g)``) and domain 1
(``[split_g, G)``) into matched locality-domain MemPools so that the large intermediate ``h`` tensor and expert
weights stay resident in each domain's local HBM across ``up_sm100`` -> ``down_sm100`` (both 1-CTA and 2-CTA).
Activations ``x`` are read zero-copy, and the final branchless combine produces bitwise-identical outputs.
"""

from __future__ import annotations

import functools
from typing import Optional, Tuple

import cutlass
import cutlass.cute as cute
import torch

from . import _plan_cute, _route_cute, _sm100

_FILL_THREADS = 256
_FILL_ITEMS = 4
_FILL_SPAN = _FILL_THREADS * _FILL_ITEMS  # 1024 slots / rows per CTA
_COMBINE_VEC = 8
_COMBINE_THREADS = 128


class _LocalizedFill:
    """Split routed slots across Die 0 (g < split_g) and Die 1 (g >= split_g) in one launch.

    Encodes die ownership in the sign bit of ``mPos``: ``p >= 0`` -> Die 0 row ``p``;
    ``p < 0`` -> Die 1 row ``-p - 1``.
    """

    def __init__(self, experts: int, top_k: int, bm: int):
        if bm < 1 or _FILL_SPAN % bm:
            raise ValueError(f"bm={bm} must divide {_FILL_SPAN}")
        self.experts = experts
        self.top_k = top_k
        self.bm = bm
        self.blocks = _FILL_SPAN // bm

    @cute.jit
    def __call__(
        self,
        mIdx: cute.Tensor,
        mRank: cute.Tensor,
        mCnt: cute.Tensor,
        mOffs0: cute.Tensor,
        mEnds0: cute.Tensor,
        mOffs1: cute.Tensor,
        mEnds1: cute.Tensor,
        mPos: cute.Tensor,
        mSrc0: cute.Tensor,
        mBlk0: cute.Tensor,
        mSrc1: cute.Tensor,
        mBlk1: cute.Tensor,
        heads: cutlass.Int32,
        split_g: cutlass.Int32,
        stream,
    ):
        n = mIdx.shape[0]
        m_max0 = mSrc0.shape[0]
        m_max1 = mSrc1.shape[0]
        span = max(n, m_max0, m_max1)
        self.kernel(
            mIdx,
            mRank,
            mCnt,
            mOffs0,
            mEnds0,
            mOffs1,
            mEnds1,
            mPos,
            mSrc0,
            mBlk0,
            mSrc1,
            mBlk1,
            heads,
            split_g,
        ).launch(
            grid=((span + _FILL_SPAN - 1) // _FILL_SPAN, 1, 1),
            block=(_FILL_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mIdx: cute.Tensor,
        mRank: cute.Tensor,
        mCnt: cute.Tensor,
        mOffs0: cute.Tensor,
        mEnds0: cute.Tensor,
        mOffs1: cute.Tensor,
        mEnds1: cute.Tensor,
        mPos: cute.Tensor,
        mSrc0: cute.Tensor,
        mBlk0: cute.Tensor,
        mSrc1: cute.Tensor,
        mBlk1: cute.Tensor,
        heads: cutlass.Int32,
        split_g: cutlass.Int32,
    ):
        E, K, NB = self.experts, self.top_k, self.blocks
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        n = mIdx.shape[0]
        g0_cnt = mOffs0.shape[0]
        g1_cnt = mOffs1.shape[0]
        nb0 = mBlk0.shape[0]
        nb1 = mBlk1.shape[0]
        base = bidx * _FILL_SPAN

        for j in cutlass.range_constexpr(_FILL_ITEMS):
            s = base + j * _FILL_THREADS + tidx
            if s < n:
                row = s // K
                g = (row % heads) * E + mIdx[s]
                rk = mRank[s]
                if g < split_g:
                    p = mOffs0[g] + rk
                    mPos[s] = p
                    mSrc0[p] = row
                else:
                    g1 = g - split_g
                    p = mOffs1[g1] + rk
                    mPos[s] = -p - 1
                    mSrc1[p] = row

        sMeta = cutlass.utils.SmemAllocator().allocate_tensor(
            cutlass.Int32, cute.make_layout((NB, 4)), 16
        )
        if tidx < NB:
            b = bidx * NB + tidx
            seg0 = cutlass.Int32(0)
            cnt0 = cutlass.Int32(0)
            if b < nb0:
                lo = cutlass.Int32(0)
                hi = g0_cnt
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if mEnds0[mid] <= b:
                        lo = mid + 1
                    else:
                        hi = mid
                mBlk0[b] = lo
                if lo < g0_cnt:
                    seg0 = mOffs0[lo]
                    cnt0 = mCnt[lo]
            sMeta[tidx, 0] = seg0
            sMeta[tidx, 1] = cnt0

            seg1 = cutlass.Int32(0)
            cnt1 = cutlass.Int32(0)
            if b < nb1:
                lo = cutlass.Int32(0)
                hi = g1_cnt
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if mEnds1[mid] <= b:
                        lo = mid + 1
                    else:
                        hi = mid
                mBlk1[b] = lo
                if lo < g1_cnt:
                    seg1 = mOffs1[lo]
                    cnt1 = mCnt[split_g + lo]
            sMeta[tidx, 2] = seg1
            sMeta[tidx, 3] = cnt1

        cute.arch.sync_threads()
        m_max0 = mSrc0.shape[0]
        m_max1 = mSrc1.shape[0]
        for j in cutlass.range_constexpr(_FILL_ITEMS):
            r = base + j * _FILL_THREADS + tidx
            lb = (j * _FILL_THREADS + tidx) >> 7  # BM = 128
            if r < m_max0:
                if r - sMeta[lb, 0] >= sMeta[lb, 1]:
                    mSrc0[r] = -1
            if r < m_max1:
                if r - sMeta[lb, 2] >= sMeta[lb, 3]:
                    mSrc1[r] = -1


class _LocalizedCombine:
    """Branchless, bitwise-exact localized combine reading y0 (pos >= 0) and y1 (pos < 0 -> -pos-1)."""

    def __init__(self, dim: int, top_k: int):
        self.dim = dim
        self.top_k = top_k
        self.vec = _COMBINE_VEC
        self.row_threads = dim // self.vec
        self.threads = max(_COMBINE_THREADS, self.row_threads)
        self.row_threads_shift = self.row_threads.bit_length() - 1
        self.rows_per_cta = self.threads // self.row_threads

    @cute.jit
    def __call__(
        self,
        mY0: cute.Tensor,
        mY1: cute.Tensor,
        mPos: cute.Tensor,
        mProbs: cute.Tensor,
        mOut: cute.Tensor,
        stream,
    ):
        n_rows = mOut.shape[0]
        self.kernel(mY0, mY1, mPos, mProbs, mOut, n_rows).launch(
            grid=((n_rows + self.rows_per_cta - 1) // self.rows_per_cta, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mY0: cute.Tensor,
        mY1: cute.Tensor,
        mPos: cute.Tensor,
        mProbs: cute.Tensor,
        mOut: cute.Tensor,
        n_rows: cutlass.Int32,
    ):
        D, K, VEC = self.dim, self.top_k, self.vec
        f32 = cutlass.Float32
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        col = (tidx & (self.row_threads - 1)) * VEC
        row = bidx * self.rows_per_cta + (tidx >> self.row_threads_shift)
        row_clamped = cutlass.min(row, n_rows - 1)

        base0 = cutlass.Int64(mY0.iterator.toint())
        base1 = cutlass.Int64(mY1.iterator.toint())
        col_bytes = cutlass.Int64(col) * 2

        yv = cute.make_rmem_tensor(cute.make_layout((VEC, K)), cutlass.BFloat16)
        w = cute.make_rmem_tensor(cute.make_layout((K,)), f32)
        for k in cutlass.range_constexpr(K):
            p = mPos[row_clamped * K + k]
            w[k] = mProbs[row_clamped, k]
            is_d0 = p >= 0
            row_d = cutlass.select_(is_d0, p, -p - 1)
            base = cutlass.select_(is_d0, base0, base1)
            addr = base + cutlass.Int64(row_d) * (D * 2) + col_bytes
            src = cute.make_tensor(
                cute.make_ptr(
                    cutlass.BFloat16, addr, cute.AddressSpace.gmem, assumed_align=16
                ),
                cute.make_layout(VEC),
            )
            cute.autovec_copy(src, yv[None, k])

        acc = cute.make_rmem_tensor(cute.make_layout(VEC), f32)
        acc.fill(0.0)
        for k in cutlass.range_constexpr(K):
            for i in cutlass.range_constexpr(VEC):
                acc[i] = cute.fma(w[k], f32(yv[i, k]), acc[i])
        ob = cute.make_rmem_tensor(cute.make_layout(VEC), cutlass.BFloat16)
        ob.store(acc.load().to(cutlass.BFloat16))
        if row < n_rows:
            dst = cute.make_tensor(
                mOut.iterator + cute.assume(cutlass.Int64(row) * D + col, divby=VEC),
                cute.make_layout(VEC),
            )
            cute.autovec_copy(ob, dst)


def _fake_i32_1d():
    return cute.runtime.make_fake_tensor(
        cutlass.Int32, (cute.sym_int(),), (1,), assumed_align=16
    )


def _fake_bf16_2d(dim: int):
    return cute.runtime.make_fake_tensor(
        cutlass.BFloat16, (cute.sym_int(), dim), (dim, 1), assumed_align=16
    )


def _fake_f32_2d(top_k: int):
    return cute.runtime.make_fake_tensor(
        cutlass.Float32, (cute.sym_int(), top_k), (top_k, 1), assumed_align=4
    )


@functools.cache
def _compile_localized_fill(experts: int, top_k: int, bm: int, device_index: int):
    major, minor = torch.cuda.get_device_capability(device_index)
    return cute.compile(
        _LocalizedFill(experts, top_k, bm),
        *(_fake_i32_1d() for _ in range(12)),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=f"--enable-tvm-ffi --gpu-arch=sm_{major}{minor}a",
    )


@functools.cache
def _compile_localized_combine(dim: int, top_k: int, device_index: int):
    major, minor = torch.cuda.get_device_capability(device_index)
    return cute.compile(
        _LocalizedCombine(dim, top_k),
        _fake_bf16_2d(dim),
        _fake_bf16_2d(dim),
        _fake_i32_1d(),
        _fake_f32_2d(top_k),
        _fake_bf16_2d(dim),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=f"--enable-tvm-ffi --gpu-arch=sm_{major}{minor}a",
    )


class _Sm100LocalityRuntime:
    """Process-lifetime SM100 Die 0/1 MemPools and Green Context streams (backfill)."""

    def __init__(self, device_index: int):
        from packaging.version import Version

        from ...green_ctx import split_device_green_ctx_by_locality_domain
        from ...jit.cpp_ext import get_cuda_version
        from ...jit.locality_domain import gen_locality_domain_module

        if get_cuda_version() < Version("13.4"):
            raise RuntimeError("SM100 locality domains require CUDA >= 13.4")
        get_backend = getattr(torch.cuda, "get_allocator_backend", None) or getattr(
            torch.cuda.memory, "get_allocator_backend", None
        )
        if get_backend is None or str(get_backend()) != "native":
            raise RuntimeError(
                "SM100 locality-domain MemPools require PyTorch native allocator"
            )

        self.device = torch.device("cuda", device_index)
        try:
            spec = gen_locality_domain_module()
        except FileNotFoundError:
            from pathlib import Path

            import flashinfer
            from ...jit import env as jit_env
            from ...jit.core import gen_jit_spec, write_if_different

            csrc_path = (
                Path(flashinfer.__file__).resolve().parent.parent
                / "csrc"
                / "locality_domain.cu"
            )
            gen_dir = jit_env.FLASHINFER_GEN_SRC_DIR / "locality_domain"
            gen_dir.mkdir(parents=True, exist_ok=True)
            source = gen_dir / "locality_domain.cu"
            write_if_different(source, csrc_path.read_text())
            spec = gen_jit_spec(
                "locality_domain",
                [source],
                extra_ldflags=["-lcuda"],
                use_fast_math=False,
            )
        mod = spec.build_and_load()
        reason = str(mod.probe(device_index))
        if reason:
            raise RuntimeError(f"CUDA locality domains unavailable: {reason}")
        if int(mod.domain_count(device_index)) < 2:
            raise RuntimeError(
                f"cuda:{device_index} exposes fewer than 2 locality domains"
            )

        lib_path = str(spec.get_library_path().resolve())
        allocators = tuple(
            torch.cuda.memory.CUDAPluggableAllocator(
                lib_path,
                f"flashinfer_locality_domain{d}_alloc",
                "flashinfer_locality_domain_free",
            )
            for d in (0, 1)
        )
        pools = tuple(torch.cuda.MemPool(a.allocator()) for a in allocators)
        for d, pool in enumerate(pools):
            with torch.cuda.use_mem_pool(pool, device=self.device):
                probe = torch.empty(1, dtype=torch.uint8, device=self.device)
            if int(mod.pointer_domain(probe.data_ptr())) != d:
                raise RuntimeError(f"Locality domain {d} placement verification failed")

        streams, resources = split_device_green_ctx_by_locality_domain(
            self.device, backfill=True
        )
        self._mod = mod
        self._allocators = allocators
        self.pools = pools
        self.streams = (streams[0], streams[1])
        self.sm_counts = (int(resources[0].sm.smCount), int(resources[1].sm.smCount))
        self._ev_fork = torch.cuda.Event()
        self._ev_done = (torch.cuda.Event(), torch.cuda.Event())
        self._ev_combine_done = torch.cuda.Event()
        self._ws: dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}

    def empty(
        self, domain: int, shape: Tuple[int, ...], dtype: torch.dtype
    ) -> torch.Tensor:
        with torch.cuda.use_mem_pool(self.pools[domain], device=self.device):
            return torch.empty(shape, dtype=dtype, device=self.device)

    def scratch(
        self, domain: int, key: str, shape: Tuple[int, ...], dtype: torch.dtype
    ) -> torch.Tensor:
        """Return a cached locality-domain buffer (avoids per-call VMM cuMemCreate/Release)."""
        numel = 1
        for s in shape:
            numel *= s
        k = (domain, key, dtype)
        buf = self._ws.get(k)
        if buf is None or buf.numel() < numel:
            buf = self.empty(domain, (numel,), dtype)
            self._ws[k] = buf
        return buf[:numel].view(shape)

    def pin(self, domain: int, src: torch.Tensor) -> torch.Tensor:
        dst = self.empty(domain, tuple(src.shape), src.dtype)
        dst.copy_(src)
        return dst


@functools.cache
def _get_runtime(
    device_index: int,
) -> Tuple[Optional[_Sm100LocalityRuntime], Optional[str]]:
    try:
        return _Sm100LocalityRuntime(device_index), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def prepare_localized_sm100_weights(
    w13t: torch.Tensor,
    w2t: torch.Tensor,
    *,
    strict: bool = False,
) -> Optional[
    Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]
]:
    """Pin ``w13t``/``w2t`` halves into Die 0 / Die 1 MemPools; returns ``None`` if unavailable (unless ``strict``)."""
    groups = w13t.shape[0]
    if groups < 2:
        if strict:
            raise ValueError(
                f"localize_experts requires at least 2 (head, expert) groups, got {groups}"
            )
        return None
    dev_idx = (
        w13t.device.index
        if w13t.device.index is not None
        else torch.cuda.current_device()
    )
    rt, err = _get_runtime(dev_idx)
    if rt is None:
        if strict:
            raise RuntimeError(
                f"SM100 locality domains unavailable on cuda:{dev_idx}: {err}"
            )
        return None
    split_g = groups // 2
    d0 = (rt.pin(0, w13t[:split_g].contiguous()), rt.pin(0, w2t[:split_g].contiguous()))
    d1 = (rt.pin(1, w13t[split_g:].contiguous()), rt.pin(1, w2t[split_g:].contiguous()))
    return (d0, d1)


def run_localized_2gemm_sm100(
    x: torch.Tensor,
    router3: torch.Tensor,
    expert_bias: torch.Tensor,
    localized_weights: Tuple[
        Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]
    ],
    *,
    top_k: int,
    route_scale: float,
    norm_eps: float,
    alpha: float,
    limit: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run full E2E SM100 2-GEMM MHL MoE across locality domains 0 / 1 with local ``h`` and ``y`` buffers."""
    tokens, heads, dim = x.shape
    experts = router3.shape[2]
    groups = heads * experts
    split_g = localized_weights[0][0].shape[0]
    inter = localized_weights[0][1].shape[2]
    device = x.device
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    rt, err = _get_runtime(dev_idx)
    if rt is None:
        raise RuntimeError(
            f"SM100 locality runtime unavailable on cuda:{dev_idx}: {err}"
        )

    n = tokens * heads * top_k
    out = torch.empty((tokens * heads, dim), dtype=torch.bfloat16, device=device)
    if tokens == 0:
        empty_idx = torch.empty((0, top_k), dtype=torch.int32, device=device)
        empty_probs = torch.empty((0, top_k), dtype=torch.float32, device=device)
        return out.view(tokens, heads, dim), empty_idx, empty_probs

    bm = _sm100.BLOCK_M
    g_counts = (split_g, groups - split_g)
    m_max_d = tuple(_plan_cute.max_sorted_rows(n, gc, bm) for gc in g_counts)
    mb_d = tuple(mm // bm for mm in m_max_d)

    # 1. Route once on main stream
    counts = torch.zeros(groups, dtype=torch.int32, device=device)
    ranks = torch.empty(n, dtype=torch.int32, device=device)
    idx_flat = torch.empty(n, dtype=torch.int32, device=device)
    probs_flat = torch.empty(n, dtype=torch.float32, device=device)
    pos = torch.empty(n, dtype=torch.int32, device=device)

    idx, probs = _route_cute._route_launch(
        x,
        router3,
        expert_bias,
        top_k,
        route_scale,
        norm_eps,
        True,
        counts,
        ranks,
        idx_flat,
        probs_flat,
    )

    # 2. Localized plan (scan + single-launch _LocalizedFill, cached MemPool scratch)
    s_main = torch.cuda.current_stream(device)
    capturing = torch.cuda.is_current_stream_capturing()
    if not capturing:
        s_main.wait_event(rt._ev_combine_done)
    offs = tuple(rt.scratch(d, "offs", (g_counts[d],), torch.int32) for d in (0, 1))
    ends = tuple(rt.scratch(d, "ends", (g_counts[d],), torch.int32) for d in (0, 1))
    nvb = tuple(rt.scratch(d, "nvb", (1,), torch.int32) for d in (0, 1))
    blk_e = tuple(rt.scratch(d, "blk_e", (mb_d[d],), torch.int32) for d in (0, 1))
    src = tuple(rt.scratch(d, "src", (m_max_d[d],), torch.int32) for d in (0, 1))

    scan_fn = _plan_cute._scan(bm, dev_idx)
    scan_fn(counts[:split_g], offs[0], ends[0], nvb[0])
    scan_fn(counts[split_g:], offs[1], ends[1], nvb[1])
    _compile_localized_fill(experts, top_k, bm, dev_idx)(
        idx_flat,
        ranks,
        counts,
        offs[0],
        ends[0],
        offs[1],
        ends[1],
        pos,
        src[0],
        blk_e[0],
        src[1],
        blk_e[1],
        heads,
        split_g,
    )

    # 3. Concurrent Die 0 / Die 1: pair_units (if 2-CTA) + up_sm100 -> local h_d -> down_sm100 -> local y_d
    use_2cta = _sm100._up_2cta(dim) or _sm100._down_2cta(dim)
    pair_fn = _plan_cute._pair(dev_idx) if use_2cta else None
    units = (
        tuple(
            (
                rt.scratch(d, "u_idx", (mb_d[d],), torch.int32),
                rt.scratch(d, "u_cnt", (1,), torch.int32),
            )
            for d in (0, 1)
        )
        if use_2cta
        else (None, None)
    )
    h_d = tuple(rt.scratch(d, "h", (m_max_d[d], inter), torch.bfloat16) for d in (0, 1))
    y_d = tuple(rt.scratch(d, "y", (m_max_d[d], dim), torch.bfloat16) for d in (0, 1))
    x_rows = x.view(tokens * heads, dim)

    s_main = torch.cuda.current_stream(device)
    rt._ev_fork.record(s_main)
    for d in (0, 1):
        sd = rt.streams[d]
        sd.wait_event(rt._ev_fork)
        w13_d, w2_d = localized_weights[d]
        ctas_d = rt.sm_counts[d]
        with torch.cuda.stream(sd):
            if pair_fn is not None:
                pair_fn(blk_e[d], nvb[d], units[d][0], units[d][1])
            _sm100.up_sm100(
                x_rows,
                src[d],
                w13_d,
                blk_e[d],
                nvb[d],
                h_d[d],
                alpha,
                limit,
                units=units[d],
                ctas=ctas_d,
            )
            _sm100.down_sm100(
                h_d[d],
                w2_d,
                blk_e[d],
                nvb[d],
                src[d],
                y_d[d],
                units=units[d],
                ctas=ctas_d,
            )
            rt._ev_done[d].record(sd)
    s_main.wait_event(rt._ev_done[0])
    s_main.wait_event(rt._ev_done[1])

    # 4. Branchless localized combine
    _compile_localized_combine(dim, top_k, dev_idx)(y_d[0], y_d[1], pos, probs, out)
    if not capturing:
        rt._ev_combine_done.record(s_main)
    return out.view(tokens, heads, dim), idx, probs
