# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM100/103 MAGI-2 MXFP8 projections.

Each 32-value block has an E8M0 scale. The first projection performs
SwiGLU and emits FP8 and its scales directly into the second projection's
layout. Keep the MAGI-2 combine after FC2, with no routing weights folded
into the intermediate quantization.
"""

import math
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from . import _combine_cute, _route_cute


@triton.jit
def _encode(a, GROUPS: tl.constexpr):
    x = tl.reshape(a, (GROUPS, 32))
    peak = tl.max(tl.abs(x), 1)
    # ceil(log2(peak / 448)) with a floor of -22. The maximum finite
    # E4M3 value is 1.75 * 2**8. Only mantissas above 1.75 need another bit.
    raw = peak.to(tl.int32, bitcast=True)
    exp = tl.maximum(105, (raw >> 23) - 8 + ((raw & 0x7FFFFF) > 0x600000).to(tl.int32))
    inv = ((254 - exp) << 23).to(tl.float32, bitcast=True)
    return (x * inv[:, None]).to(tl.float8e4nv), exp.to(tl.uint8)


@triton.jit
def _scale_address(row, group, WIDTH: tl.constexpr):
    # Hardware order is [128-row tile, 128-column slice, lane, warp, 4 scales].
    return (
        ((row // 128) * (WIDTH // 128) + group // 4) * 512
        + (row % 32) * 16
        + ((row // 32) % 4) * 4
        + group % 4
    )


@triton.jit
def _encode_matrix(
    A,
    Q,
    S,
    stride_g,
    stride_r,
    stride_k,
    N: tl.constexpr,
    K: tl.constexpr,
    STEP: tl.constexpr,
    LANE: tl.constexpr,
    WEIGHT: tl.constexpr,
):
    r = tl.program_id(0)
    base = (r // N).to(tl.int64) * stride_g + (r % N) * stride_r
    x = tl.load(A + base + tl.arange(0, K) * stride_k).to(tl.float32)
    q, scale = _encode(x, K // 32)
    dst = r * STEP + LANE
    tl.store(Q + dst.to(tl.int64) * K + tl.arange(0, K), tl.reshape(q, (K,)))
    group = tl.arange(0, K // 32)
    if WEIGHT:
        tl.store(S + _scale_address(dst, group, K), scale)
    else:
        tl.store(S + dst * (K // 32) + group, scale)


def _matrix(parts, *, weight):
    """Pack [expert, out, in] views, optionally interleaving gate and up in place."""
    experts, rows, width = parts[0].shape
    count = experts * rows * len(parts)
    device = parts[0].device
    q = torch.empty((count, width), dtype=torch.float8_e4m3fn, device=device)
    s = torch.empty((count, width // 32), dtype=torch.uint8, device=device)
    for lane, part in enumerate(parts):
        # A single activation matrix must not specialize the kernel by token count.
        strides = (
            part.stride()
            if weight
            else (part.stride(1), part.stride(1), part.stride(2))
        )
        _encode_matrix[(experts * rows,)](
            part,
            q,
            s,
            *strides,
            rows if weight else 1,
            width,
            len(parts),
            lane,
            weight,
            num_warps=4,
        )
    if weight:
        s = s.view(count // 128, width // 128, 32, 4, 4)
    return q, s


@dataclass(frozen=True)
class _Weights:
    router: torch.Tensor
    experts: tuple[torch.Tensor, ...]
    backend: str = "mxfp8"


def _check_device(device):
    if device.type != "cuda" or torch.cuda.get_device_capability(device) not in (
        (10, 0),
        (10, 3),
    ):
        raise ValueError("mxfp8 requires SM100 or SM103")


def prepare_weights(gate, up, down, router, *, backend="mxfp8"):
    if backend != "mxfp8":
        raise ValueError("expected backend='mxfp8'")
    if (
        gate.shape != (512, 512, 2048)
        or up.shape != gate.shape
        or down.shape != (512, 2048, 512)
    ):
        raise ValueError("expected the two-head MAGI-2 Base expert checkpoint layout")
    if any(
        t.device != gate.device or t.dtype != torch.bfloat16 for t in (gate, up, down)
    ):
        raise ValueError("expert weights must be BF16 on one GPU")
    if (
        router.shape != (2, 256, 512)
        or router.dtype != torch.float32
        or router.device != gate.device
    ):
        raise ValueError("expected an FP32 router [2,256,512] on the same device")
    _check_device(gate.device)
    with torch.cuda.device(gate.device):
        paired = _matrix((gate.mT, up.mT), weight=True)
        output = _matrix((down.mT,), weight=True)
        return _Weights(_route_cute.split_router_weight(router), paired + output)


@triton.jit
def _dispatch(A, AS, mapping, valid, Q, S, start):
    tile = tl.program_id(0)
    global_tile = tile + start
    if global_tile >= tl.load(valid):
        return
    r = tl.arange(0, 128)
    src = tl.maximum(tl.load(mapping + global_tile * 128 + r), 0)
    dest = tile * 128 + r
    groups = tl.arange(0, 16)
    scales = tl.load(AS + src[:, None] * 16 + groups[None, :])
    tl.store(S + _scale_address(dest[:, None], groups[None, :], 512), scales)
    for part in tl.static_range(2):
        col = 256 * part + tl.arange(0, 256)
        val = tl.load(A + src[:, None].to(tl.int64) * 512 + col[None, :])
        tl.store(Q + dest[:, None] * 512 + col[None, :], val)


@triton.jit
def _load_scale_tile(S, tile, k, K: tl.constexpr):
    start = (tile * (K // 128) + k) * 512
    data = tl.load(S + start + tl.arange(0, 512))
    block = tl.reshape(data, (32, 4, 4))
    return tl.reshape(tl.permute(block, (1, 0, 2)), (128, 4))


@triton.jit
def _dot(A, AS, B, BS, left, right, K: tl.constexpr, N: tl.constexpr):
    accum = tl.full((128, N), 0.0, tl.float32)
    for k in range(K // 128):
        a = A.load([128 * left, 128 * k])
        b = B.load([N * right, 128 * k])
        sa = _load_scale_tile(AS, left, k, K)
        if N == 256:
            idx = tl.arange(0, 1024)
            start = (2 * right * (K // 128) + k) * 512
            scale = tl.load(BS + start + idx + idx // 512 * ((K // 128 - 1) * 512))
            sb = tl.reshape(
                tl.permute(tl.reshape(scale, (2, 32, 4, 4)), (0, 2, 1, 3)), (256, 4)
            )
        else:
            sb = _load_scale_tile(BS, right, k, K)
        accum = tl.dot_scaled(a, sa, "e4m3", tl.trans(b), sb, "e4m3", accum)
    return accum


@triton.jit
def _swiglu_scaled(accum, N: tl.constexpr):
    gate, up = tl.split(tl.reshape(accum, (128, N // 2, 2)))
    gate = tl.minimum(gate, 7.0)
    up = tl.clamp(up, -7.0, 7.0)
    z = tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;",
        constraints="=f,f",
        args=[gate * 0.851],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    return (gate * tl.fma(z, 0.5, 0.5)) * (up + 1.0)


@triton.jit
def _first(A, AS, B, BS, owners, valid, H, HS, start, N: tl.constexpr, P: tl.constexpr):
    row_tile = tl.program_id(1)
    global_tile = start + row_tile
    if global_tile >= tl.load(valid):
        return
    expert = tl.load(owners + global_tile)
    base = tl.program_id(0) * P
    for offset in tl.range(P, loop_unroll_factor=2):
        panel = (base + offset + row_tile) % (4096 // N)
        product = _dot(A, AS, B, BS, row_tile, expert * (4096 // N) + panel, 512, N)
        act = _swiglu_scaled(product, N)
        codes, scales = _encode(act, N * 2)
        H.store([128 * row_tile, N // 2 * panel], tl.reshape(codes, (128, N // 2)))
        r = row_tile * 128 + tl.arange(0, 128)
        group = (N // 64) * panel + tl.arange(0, N // 64)
        dst = _scale_address(r[:, None], group[None, :], 2048)
        tl.store(HS + dst, tl.reshape(scales, (128, N // 64)))


@triton.jit
def _second(A, AS, B, BS, owners, valid, Y, start, N: tl.constexpr, P: tl.constexpr):
    row_tile = tl.program_id(0)
    global_tile = start + row_tile
    if global_tile >= tl.load(valid):
        return
    expert = tl.load(owners + global_tile)
    row = tl.arange(0, 128)
    for half in tl.static_range(P):
        panel = (tl.program_id(1) + (512 // N // P) * half + row_tile) % (512 // N)
        product = _dot(A, AS, B, BS, row_tile, expert * (512 // N) + panel, 2048, N)
        col = panel * N + tl.arange(0, N)
        dst = global_tile.to(tl.int64) * 65536 + row[:, None] * 512 + col[None, :]
        tl.store(Y + dst, product.to(tl.bfloat16))


def _descriptor(tensor, width=128):
    return TensorDescriptor.from_tensor(tensor, [128, width])


def _check_layout(w):
    expected = (
        ((3, 2, 256, 512), torch.bfloat16),
        ((512 * 4096, 512), torch.float8_e4m3fn),
        ((16384, 4, 32, 4, 4), torch.uint8),
        ((512 * 512, 2048), torch.float8_e4m3fn),
        ((2048, 16, 32, 4, 4), torch.uint8),
    )
    tensors = (w.router, *w.experts)
    if len(tensors) != len(expected) or any(
        t.shape != shape or t.dtype != dtype or not t.is_contiguous()
        for t, (shape, dtype) in zip(tensors, expected, strict=True)
    ):
        raise ValueError("invalid mxfp8 tensor layout")


def multi_head_latent_moe(
    x, w, bias, *, top_k, route_scale, return_routing, config=(128, 8, 4, 256, 2, 3)
):
    n, p, u, d, v, z = config
    if (
        x.ndim != 3
        or x.shape[1:] != (2, 512)
        or not len(x)
        or not x.is_contiguous()
        or x.dtype != torch.bfloat16
    ):
        raise ValueError("expected contiguous BF16 activations [T,2,512] with T > 0")
    if top_k != 8 or not math.isfinite(route_scale) or route_scale <= 0:
        raise ValueError("expected top_k=8 and finite positive route_scale")
    if (
        bias.shape != (2, 256)
        or bias.dtype != torch.float32
        or not bias.is_contiguous()
    ):
        raise ValueError("expected contiguous FP32 bias [2,256]")
    if w.backend != "mxfp8" or any(
        t.device != x.device for t in (bias, w.router, *w.experts)
    ):
        raise ValueError("invalid weight bank or device")
    _check_layout(w)
    _check_device(x.device)
    with torch.cuda.device(x.device):
        idx, probs, positions, experts, capacity, valid, mapping = (
            _route_cute.route_plan(
                x,
                w.router,
                bias,
                top_k,
                route_scale,
                128,
            )
        )
        flat = x.view(-1, 512)
        aq, scales = _matrix((flat.unsqueeze(0),), weight=False)
        gate_up, gate_scales, down, down_scales = w.experts
        first_w = TensorDescriptor.from_tensor(gate_up, [n, 128])
        second_w = TensorDescriptor.from_tensor(down, [d, 128])
        slots = flat.new_empty((capacity, 512))
        chunk = min(capacity, 524288)
        ordered = aq.new_empty((chunk, 512))
        ordered_scales = scales.new_empty((chunk, 16))
        hidden = aq.new_empty((chunk, 2048))
        hidden_scales = scales.new_empty((chunk, 64))
        inputs = _descriptor(ordered)
        write = _descriptor(hidden, n // 2)
        read = _descriptor(hidden)
        for begin in range(0, capacity, chunk):
            tiles = min(chunk, capacity - begin) // 128
            start = begin // 128
            _dispatch[(tiles,)](
                aq, scales, mapping, valid, ordered, ordered_scales, start, num_warps=8
            )
            _first[(4096 // n // p, tiles)](
                inputs,
                ordered_scales,
                first_w,
                gate_scales,
                experts,
                valid,
                write,
                hidden_scales,
                start,
                n,
                p,
                num_warps=4,
                num_stages=u,
            )
            _second[(tiles, 512 // d // v)](
                read,
                hidden_scales,
                second_w,
                down_scales,
                experts,
                valid,
                slots,
                start,
                d,
                v,
                num_warps=4,
                num_stages=z,
            )
        result = torch.empty_like(flat)
        _combine_cute.combine(slots, positions, probs, result)
        y = result.view_as(x)
        if not return_routing:
            return y
        return y, idx.view(len(x), 2, top_k), probs.view(len(x), 2, top_k)
