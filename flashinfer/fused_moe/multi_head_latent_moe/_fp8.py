# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 D512 experts with E4M3FN weights and per-output-channel scales."""

import torch
import triton
import triton.language as tl

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except (ImportError, OSError):
    TensorDescriptor = None


from dataclasses import dataclass

from . import _combine_cute, _route_cute

_DTYPE = torch.float8_e4m3fn


@dataclass(frozen=True)
class _Weights:
    router: torch.Tensor
    experts: tuple[torch.Tensor, ...]


@torch.no_grad()
def _pack(inputs, device):
    """Interleave gate and up rows and their scales. Limit FP32 work to a tile."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("prepare FP8 weights before CUDA graph capture")
    groups, dim, inter = inputs[0].shape
    gate_up = torch.empty((groups, 2 * inter, dim), device=device, dtype=_DTYPE)
    down = torch.empty((groups, dim, inter), device=device, dtype=_DTYPE)
    sg = torch.empty((groups, 2 * inter), device=device, dtype=torch.float32)
    sd = torch.empty((groups, dim), device=device, dtype=torch.float32)
    invalid = torch.zeros((), device=device, dtype=torch.bool)
    for src, dst, scale in zip(
        inputs,
        (gate_up[:, ::2], gate_up[:, 1::2], down),
        (sg[:, ::2], sg[:, 1::2], sd),
        strict=True,
    ):
        # One group is 2 MiB of BF16 at D512/I2048.
        for j in range(0, groups, 16):
            section = slice(j, j + 16)
            rows = src[section].mT
            r = rows.float()
            s = r.abs().amax(dim=-1).clamp_min_(1e-12).div_(448.0)
            q = r.div_(s.unsqueeze(-1)).clamp_(-448.0, 448.0).to(_DTYPE)
            dst[section].copy_(q)
            scale[section].copy_(s)
    for s in (sg, sd):
        invalid.logical_or_((~torch.isfinite(s) | (s <= 0)).any())
    if invalid.item():
        raise ValueError(
            "FP8 expert weights must be finite and scales finite and positive"
        )
    if torch.cuda.get_device_capability(device)[0] != 12 or not hasattr(
        TensorDescriptor, "from_tensor"
    ):
        return gate_up, down, sg, sd
    # ||gate||_1 is computed from deployed FP8 values and FP32 scales.
    # Invalid scales were rejected above. Allow 1% headroom for rounding.
    bounds = torch.empty(groups, device=device, dtype=torch.float32)
    for j in range(0, groups, 16):
        part = slice(j, j + 16)
        norms = gate_up[part, ::2].float().abs_().sum(-1) * sg[part, ::2]
        bounds[part].copy_(norms.amax(1) * 1.01)
    return gate_up, down, sg, sd, bounds


def prepare_weights(gate, up, down, router, *, backend="fp8"):
    if backend != "fp8":
        raise ValueError("Only W8A8 E4M3 is supported")
    d = gate.device
    if not gate.is_cuda or torch.cuda.get_device_capability(d)[0] not in (9, 10, 12):
        raise ValueError("Requires SM90, SM100/103 or SM120")
    if (
        gate.shape != (512, 512, 2048)
        or up.shape != gate.shape
        or down.shape != (512, 2048, 512)
    ):
        raise ValueError("Expected two heads, D512 I2048 E256")
    if any(t.dtype != torch.bfloat16 or t.device != d for t in (gate, up, down)):
        raise ValueError("Expected BF16 projections on a single GPU")
    if (
        router.shape != (2, 256, 512)
        or router.device != d
        or router.dtype != torch.float32
    ):
        raise ValueError("Expected FP32 router on the same GPU")
    with torch.cuda.device(d):
        return _Weights(
            _route_cute.split_router_weight(router), _pack((gate, up, down), d)
        )


@triton.jit
def _quant_rows(X, Q, S, Src, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    if Src is not None:
        if tl.load(Src + row) < 0:
            return
    offs = row.to(tl.int64) * WIDTH + tl.arange(0, WIDTH)
    a = tl.load(X + offs).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(a), 0), 1.0e-12) / 448.0
    b = tl.div_rn(a, tl.full((WIDTH,), 1.0, tl.float32) * scale)
    tl.store(Q + offs, tl.maximum(-448.0, tl.minimum(448.0, b)).to(tl.float8e4nv))
    tl.store(S + row, scale)


@triton.jit
def _project(
    X,
    XS,
    W,
    WS,
    Src,
    Blk,
    Count,
    Y,
    start,
    alpha,
    limit,
    FIRST: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    TMA: tl.constexpr,
):
    DIM: tl.constexpr = 2048 if FIRST else 512
    RED: tl.constexpr = 512 if FIRST else 2048
    COLS: tl.constexpr = BN * 2 if FIRST else BN
    pid = tl.program_id(0)
    local, tile = tl.swizzle2d(
        pid // (DIM // BN),
        pid % (DIM // BN),
        tl.num_programs(0) // (DIM // BN),
        DIM // BN,
        32,
    )
    block = start + local
    if block >= tl.load(Count):
        return
    expert = tl.load(Blk + block)
    lanes = tl.arange(0, BM)
    src = tl.load(Src + block * BM + lanes)
    valid = src >= 0
    row = local * BM + lanes
    addr = (tl.maximum(src, 0) if FIRST else row).to(tl.int64)
    cols = (expert.to(tl.int64) * (DIM // BN) + tile) * COLS + tl.arange(0, COLS)
    k = tl.arange(0, BK)
    acc = tl.full((BM, COLS), 0, tl.float32)
    for i in range(RED // BK):
        a = tl.load(
            X + addr[:, None] * RED + i * BK + k[None, :], valid[:, None], other=0.0
        )
        if TMA:
            b = W.load([(expert * (DIM // BN) + tile) * COLS, i * BK])
        else:
            b = tl.load(W + cols[:, None] * RED + i * BK + k[None, :])
        acc = tl.dot(a, tl.trans(b), acc, max_num_imprecise_acc=BK)
    acc *= tl.load(XS + addr, valid, other=0.0)[:, None]
    acc *= tl.load(WS + cols)[None, :]
    if FIRST:
        g, u = tl.split(tl.reshape(acc, (BM, BN, 2)))
        g = tl.minimum(g, limit)
        u = tl.maximum(-limit, tl.minimum(u, limit))
        z = tl.inline_asm_elementwise(
            "tanh.approx.f32 $0, $1;",
            constraints="=f,f",
            args=[g * (alpha * 0.5)],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        acc = (g * tl.fma(z, 0.5, 0.5)) * (u + 1.0)
    out_row = row if FIRST else block * BM + lanes
    n = tile * BN + tl.arange(0, BN)
    values = acc.to(tl.bfloat16)
    tl.store(
        Y + out_row.to(tl.int64)[:, None] * DIM + n[None, :],
        values,
        valid[:, None],
        eviction_policy="evict_last" if FIRST else "",
    )


@triton.jit
def _sm120_input(X, Q, S):
    row = tl.program_id(0)
    offsets = row.to(tl.int64) * 512 + tl.arange(0, 512)
    a = tl.load(X + offsets).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(a), 0), 1.0e-12) / 448.0
    b = tl.div_rn(a, tl.full((512,), 1.0, tl.float32) * scale)
    tl.store(Q + offsets, b.to(tl.float8e4nv))
    tl.store(S + row, scale)


@triton.jit
def _sm120_tile(
    X,
    XS,
    W,
    WS,
    Src,
    Y,
    YS,
    GX,
    coords,
    alpha,
    limit,
    FIRST: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    ROWS: tl.constexpr,
):
    DIM: tl.constexpr = 2048 if FIRST else 512
    RED: tl.constexpr = 512 if FIRST else 2048
    COLS: tl.constexpr = BN * 2 if FIRST else BN
    expert, block, local, tile = coords
    offsets = tl.arange(0, ROWS)
    m = block * BM + offsets
    row = local * BM + offsets
    if FIRST:
        src = tl.load(Src + m)
        valid = src >= 0
        addr = src
        ptr = X + addr[:, None].to(tl.int64) * RED + tl.arange(0, BK)[None, :]
    wrow = (expert * (DIM // BN) + tile) * COLS
    acc = tl.full((ROWS, COLS), 0.0, tl.float32)
    for i in range(RED // BK):
        if FIRST:
            a = tl.load(ptr + i * BK, valid[:, None], other=0.0)
        else:
            a = X.load([local * BM, i * BK])
        w = W.load([wrow, i * BK])
        acc = tl.dot(a, tl.trans(w), acc, max_num_imprecise_acc=BK)
    if FIRST:
        sx = tl.load(XS + src, valid, other=0.0)
    else:
        sx = tl.load(XS + row)
    sw = tl.load(WS + wrow + tl.arange(0, COLS))
    acc *= sx[:, None]
    acc *= sw[None, :]
    if FIRST:
        g, u = tl.split(tl.reshape(acc, (ROWS, BN, 2)))
        g = tl.minimum(g, limit)
        u = tl.maximum(-limit, tl.minimum(u, limit))
        z = tl.inline_asm_elementwise(
            "tanh.approx.f32 $0, $1;",
            constraints="=f,f",
            args=[g * (alpha * 0.5)],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

        # |x| is bounded by 448*sx. An expert's maximum channel L1
        # norm bounds the gate dot product at every output position.
        # With |up + 1| <= 8, all gate/up tiles can compute the same
        # scale locally, even if the input is far below unit magnitude.
        bound_g = tl.load(GX + expert)
        scale = tl.minimum(0.125, sx * (bound_g * 8.0))
        scale = tl.maximum(1.0e-12 / 448.0, scale)
        if tile == 0:
            tl.store(YS + row, scale)
        inv = 0.5 / scale
        q = (g * tl.fma(z, inv[:, None], inv[:, None])) * (u + 1.0)
        values = q.to(tl.float8e4nv)
    else:
        values = acc.to(tl.bfloat16)
    dst = row if FIRST else m
    n = tile * BN + tl.arange(0, BN)
    out = Y + dst.to(tl.int64)[:, None] * DIM + n[None, :]
    tl.store(out, values, eviction_policy="evict_last" if FIRST else "")


@triton.jit
def _sm120_project(
    X,
    X64,
    X32,
    XS,
    W,
    WS,
    Src,
    Blk,
    Count,
    Y,
    YS,
    GX,
    start,
    alpha,
    limit,
    FIRST: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
):
    DIM: tl.constexpr = 2048 if FIRST else 512
    COLS: tl.constexpr = DIM // BN
    pid = tl.program_id(0)
    local, tile = pid // COLS, pid % COLS
    count = tl.num_programs(0) // COLS
    if GROUP > 1:
        local, tile = tl.swizzle2d(local, tile, count, COLS, GROUP)
    block = start + local
    if block >= tl.load(Count):
        return
    coords = (tl.load(Blk + block), block, local, tile)
    if BM == 128:
        if tl.load(Src + block * BM + 64) < 0:
            if tl.load(Src + block * BM + 32) < 0:
                x32 = X if FIRST else X32
                _sm120_tile(
                    x32,
                    XS,
                    W,
                    WS,
                    Src,
                    Y,
                    YS,
                    GX,
                    coords,
                    alpha,
                    limit,
                    FIRST,
                    BM,
                    BN,
                    BK,
                    32,
                )
            else:
                x64 = X if FIRST else X64
                _sm120_tile(
                    x64,
                    XS,
                    W,
                    WS,
                    Src,
                    Y,
                    YS,
                    GX,
                    coords,
                    alpha,
                    limit,
                    FIRST,
                    BM,
                    BN,
                    BK,
                    64,
                )
            return
    _sm120_tile(
        X, XS, W, WS, Src, Y, YS, GX, coords, alpha, limit, FIRST, BM, BN, BK, BM
    )


def _sm120_run(x, src, blocks, nvb, weights, m_max, bm):
    w1, w2, s1, s2, gx = weights.experts
    y = x.new_empty((m_max, 512))
    if not m_max:
        return y
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    chunk = min(m_max, 65536, ((sms + 1) // 2) * bm * 2)
    hq = x.new_empty((chunk, 2048), dtype=_DTYPE)
    hs = x.new_empty(chunk, dtype=torch.float32)
    xq = torch.empty_like(x, dtype=_DTYPE)
    xs = x.new_empty(len(x), dtype=torch.float32)
    _sm120_input[(len(x),)](x, xq, xs, num_warps=1)
    w1 = TensorDescriptor.from_tensor(w1.view(-1, 512), [128, 64])
    w2 = TensorDescriptor.from_tensor(w2.view(-1, 2048), [128, 64])
    q = TensorDescriptor.from_tensor(hq, [bm, 64])
    q64 = TensorDescriptor.from_tensor(hq, [64, 64])
    q32 = TensorDescriptor.from_tensor(hq, [32, 64])
    for start in range(0, m_max, chunk):
        rows = min(m_max - start, chunk)
        _sm120_project[(rows // bm * 32,)](
            xq,
            None,
            None,
            xs,
            w1,
            s1,
            src,
            blocks,
            nvb,
            hq,
            hs,
            gx,
            start // bm,
            1.702,
            7.0,
            True,
            bm,
            64,
            64,
            64,
            num_warps=4,
            num_stages=3,
        )
        _sm120_project[(rows // bm * 4,)](
            q,
            q64,
            q32,
            hs,
            w2,
            s2,
            src,
            blocks,
            nvb,
            y,
            None,
            None,
            start // bm,
            1.702,
            7.0,
            False,
            bm,
            128,
            64,
            1,
            num_warps=4,
            num_stages=4,
        )
    return y


def _run(x, src, blocks, nvb, weights, m_max, bm):
    if len(weights.experts) == 5:
        return _sm120_run(x, src, blocks, nvb, weights, m_max, bm)
    w1, w2, s1, s2 = weights.experts
    y = x.new_empty((m_max, 512))
    if not m_max:
        return y
    # Bound the BF16 scratch. Scale the post-SwiGLU activation per slot
    # without relying on a global amplitude bound.
    chunk = min(1 << 18, m_max)
    h = x.new_empty((chunk, 2048))
    hq = torch.empty_like(h, dtype=_DTYPE)
    hs = x.new_empty(chunk, dtype=torch.float32)
    xq = torch.empty_like(x, dtype=_DTYPE)
    xs = x.new_empty(len(x), dtype=torch.float32)
    _quant_rows[(len(x),)](x, xq, xs, None, 512, num_warps=4)
    bk = 64 if torch.cuda.get_device_capability(x.device)[0] == 12 else 128
    tma = hasattr(TensorDescriptor, "from_tensor")
    if tma:
        w1 = TensorDescriptor.from_tensor(w1.view(-1, 512), [128, bk])
        w2 = TensorDescriptor.from_tensor(w2.view(-1, 2048), [128, bk])
    for start in range(0, m_max, chunk):
        rows = min(chunk, m_max - start)
        for first, a, ascale, w, s, out in (
            (True, xq, xs, w1, s1, h),
            (False, hq, hs, w2, s2, y),
        ):
            if not first:
                _quant_rows[(rows,)](h, hq, hs, src[start:], 2048, num_warps=4)
            bn = 64 if first else 128
            grid = (rows // bm * (out.shape[1] // bn),)
            _project[grid](
                a,
                ascale,
                w,
                s,
                src,
                blocks,
                nvb,
                out,
                start // bm,
                1.702,
                7.0,
                first,
                bm,
                bn,
                bk,
                tma,
                num_warps=4,
                num_stages=3,
            )
    return y


def multi_head_latent_moe(
    x, w, bias, *, top_k=8, route_scale=5.16, return_routing=False
):
    if (
        x.ndim != 3
        or x.shape[1:] != (2, 512)
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
    ):
        raise ValueError("Expected contiguous CUDA BF16 [T,2,512]")
    if (
        top_k != 8
        or bias.shape != (2, 256)
        or bias.dtype != torch.float32
        or any(t.device != x.device for t in (w.router, bias, *w.experts))
    ):
        raise ValueError("Expected local weights and FP32 expert bias for Top-8")
    bm = 64 if len(x) * top_k <= 128 * 256 else 128
    with torch.cuda.device(x.device):
        idx, p, pos, owners, capacity, nvb, src = _route_cute.route_plan(
            x, w.router, bias, top_k, route_scale, bm
        )
        y = _run(x.view(-1, 512), src, owners, nvb, w, capacity, bm)
        out = torch.empty_like(x)
        if len(x):
            _combine_cute.combine(y, pos, p, out.view(-1, 512))
        if return_routing:
            return out, idx.view(len(x), 2, 8), p.view(len(x), 2, 8)
        return out
