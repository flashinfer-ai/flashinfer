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


_DTYPE = torch.float8_e4m3fn


def block_size(tokens, top_k, experts):
    return 64 if tokens * top_k <= 128 * experts else 128


def prepare_weights(gate, up, down):
    """Interleave gate and up rows with per-output-channel scales."""
    inputs = gate, up, down
    device = gate.device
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
    if torch.cuda.get_device_capability(device)[0] not in (9, 12) or not hasattr(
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
def _tma_input(X, Q, S):
    row = tl.program_id(0)
    offsets = row.to(tl.int64) * 512 + tl.arange(0, 512)
    a = tl.load(X + offsets).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(a), 0), 1.0e-12) / 448.0
    b = tl.div_rn(a, tl.full((512,), 1.0, tl.float32) * scale)
    tl.store(Q + offsets, b.to(tl.float8e4nv))
    tl.store(S + row, scale)


@triton.jit
def _tma_gather(X, XS, Src, Count, A, AS, start, BM: tl.constexpr):
    # One gathered 512-byte activation per routed slot for all 32 FC1 panels.
    pid = tl.program_id(0)
    if start + pid // (BM // 8) >= tl.load(Count):
        return
    row = pid * 8 + tl.arange(0, 8)
    src = tl.load(Src + start * BM + row)
    col = tl.arange(0, 512)
    valid = src >= 0
    x = tl.load(
        X + src[:, None].to(tl.int64) * 512 + col[None, :], valid[:, None], other=0.0
    )
    sx = tl.load(XS + src, valid, other=0.0)
    tl.store(A + row[:, None] * 512 + col[None, :], x, eviction_policy="evict_last")
    tl.store(AS + row, sx)


@triton.jit
def _tma_tile(
    X,
    XS,
    W,
    WS,
    Y,
    YS,
    GX,
    coords,
    alpha: tl.constexpr,
    limit: tl.constexpr,
    FIRST: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    ROWS: tl.constexpr,
):
    DIM: tl.constexpr = 2048 if FIRST else 512
    RED: tl.constexpr = 512 if FIRST else 2048
    COLS: tl.constexpr = BN * 2 if FIRST else BN
    expert, local, tile = coords
    offsets = tl.arange(0, ROWS)
    row = local * BM + offsets
    wrow = (expert * (DIM // BN) + tile) * COLS
    # Fetch independent scales ahead of the TMA loop.
    if FIRST:
        bound_g = tl.load(GX + expert)
    sx = tl.load(XS + row)
    sw = tl.load(WS + wrow + tl.arange(0, COLS))
    acc = tl.full((ROWS, COLS), 0.0, tl.float32)
    for i in range(RED // BK):
        a = X.load([local * BM, i * BK])
        w = W.load([wrow, i * BK])
        if BK == 128:
            acc = tl.dot(a, tl.trans(w), acc)
        else:
            acc = tl.dot(a, tl.trans(w), acc, max_num_imprecise_acc=BK)
    acc *= sx[:, None]
    acc *= sw[None, :]
    if FIRST:
        g, u = tl.split(tl.reshape(acc, (ROWS, BN, 2)))
        g = tl.minimum(g, limit)
        # The positive limit preserves the sign bit of u.
        u = tl.inline_asm_elementwise(
            "min.xorsign.abs.f32 $0, $1, $2;",
            constraints="=f,f,f",
            args=[u, tl.full((1,), limit, tl.float32)],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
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
        scale = tl.minimum(0.125, sx * (bound_g * 8.0))
        scale = tl.maximum(1.0e-12 / 448.0, scale)
        if tile == 0:
            tl.store(YS + row, scale)
        inv = 0.5 / scale
        q = (g * tl.fma(z, inv[:, None], inv[:, None])) * (u + 1.0)
        values = q.to(tl.float8e4nv)
    else:
        values = acc.to(tl.bfloat16)
    n = tile * BN + tl.arange(0, BN)
    out = Y + row[:, None] * DIM + n[None, :]
    tl.store(out, values, eviction_policy="evict_last" if FIRST else "evict_first")


@triton.jit
def _tma_project(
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
    alpha: tl.constexpr,
    limit: tl.constexpr,
    FIRST: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    DIM: tl.constexpr = 2048 if FIRST else 512
    COLS: tl.constexpr = DIM // BN
    pid = tl.program_id(0)
    if BK == 128:
        # Reuse an expert weight panel across adjacent blocks of routed rows.
        local, tile = tl.swizzle2d(
            pid // COLS, pid % COLS, tl.num_programs(0) // COLS, COLS, 16
        )
    else:
        local, tile = pid // COLS, pid % COLS
    block = start + local
    if block >= tl.load(Count):
        return
    coords = (tl.load(Blk + block), local, tile)
    if BM == 128 and BK == 64:
        if tl.load(Src + block * BM + 64) < 0:
            if tl.load(Src + block * BM + 32) < 0:
                _tma_tile(
                    X32,
                    XS,
                    W,
                    WS,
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
                _tma_tile(
                    X64,
                    XS,
                    W,
                    WS,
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
    _tma_tile(X, XS, W, WS, Y, YS, GX, coords, alpha, limit, FIRST, BM, BN, BK, BM)


def _tma_run(x, src, blocks, nvb, weights, m_max, bm):
    w1, w2, s1, s2, gx = weights
    y = x.new_empty((m_max, 512))
    if not m_max:
        return y
    hopper = torch.cuda.get_device_capability(x.device)[0] == 9
    fused = hopper and bm == 128
    if fused:
        try:
            from ._hopper_up import up
        except ImportError:
            fused = False
        sms = torch.cuda.get_device_properties(x.device).multi_processor_count
        packed_up = w1
    bk = 128 if hopper else 64
    if hopper:
        # Bound the gathered input and FP8 intermediate to 320 MiB.
        chunk = min(m_max, 1 << 17)
    else:
        sms = torch.cuda.get_device_properties(x.device).multi_processor_count
        chunk = min(m_max, 65536, ((sms + 1) // 2) * bm * 2)
    hq = x.new_empty((chunk, 2048), dtype=_DTYPE)
    hs = x.new_empty(chunk, dtype=torch.float32)
    xq = torch.empty_like(x, dtype=_DTYPE)
    xs = x.new_empty(len(x), dtype=torch.float32)
    _tma_input[(len(x),)](x, xq, xs, num_warps=1)
    w1 = TensorDescriptor.from_tensor(w1.view(-1, 512), [128, bk])
    w2 = TensorDescriptor.from_tensor(w2.view(-1, 2048), [128, bk])
    q = TensorDescriptor.from_tensor(hq, [bm, bk])
    q64 = q if hopper else TensorDescriptor.from_tensor(hq, [64, bk])
    q32 = q if hopper else TensorDescriptor.from_tensor(hq, [32, bk])
    aq = x.new_empty((chunk, 512), dtype=_DTYPE)
    asc = x.new_empty(chunk, dtype=torch.float32)
    a = TensorDescriptor.from_tensor(aq, [bm, bk])
    a64 = a if hopper else TensorDescriptor.from_tensor(aq, [64, bk])
    a32 = a if hopper else TensorDescriptor.from_tensor(aq, [32, bk])
    for start in range(0, m_max, chunk):
        rows = min(m_max - start, chunk)
        _tma_gather[(rows // 8,)](
            xq, xs, src, nvb, aq, asc, start // bm, bm, num_warps=4
        )
        if fused:
            up(aq, asc, packed_up, s1, blocks, nvb, hq, hs, gx, start // bm, rows, sms)
        else:
            _tma_project[(rows // bm * 32,)](
                a,
                a64,
                a32,
                asc,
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
                bk,
                num_warps=4,
                num_stages=2 if hopper else 3,
            )
        _tma_project[(rows // bm * 4,)](
            q,
            q64,
            q32,
            hs,
            w2,
            s2,
            src,
            blocks,
            nvb,
            y[start:],
            None,
            None,
            start // bm,
            1.702,
            7.0,
            False,
            bm,
            128,
            bk,
            num_warps=4,
            num_stages=3,
        )
    return y


def run_experts(x, src, blocks, nvb, weights, m_max, *, block_m):
    bm = block_m
    if len(weights) == 5:
        return _tma_run(x, src, blocks, nvb, weights, m_max, bm)
    w1, w2, s1, s2 = weights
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
