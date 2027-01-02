# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Blackwell NVFP4 projections. Weight scale search follows FlashInfer PR #11229."""

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def _nearest_magnitude(a):
    # Positive E2M1 has eight levels. Ties select the code with bit 0 clear.
    small = tl.where(
        a <= 0.25, 0.0, tl.where(a < 0.75, 0.5, tl.where(a <= 1.25, 1.0, 1.5))
    )
    large = tl.where(
        a <= 2.5, 2.0, tl.where(a < 3.5, 3.0, tl.where(a <= 5.0, 4.0, 6.0))
    )
    return tl.where(a < 1.75, small, large)


@triton.jit
def _choose_weight_scale(block, seed, GROUPS: tl.constexpr):
    # Use the unsigned error. Sign is symmetric even when a code rounds to zero.
    magnitude = tl.abs(block)
    origin = seed.to(tl.uint8, bitcast=True).to(tl.int32)
    chosen = seed.to(tl.float32)
    minimum = tl.full((GROUPS,), float("inf"), tl.float32)
    for trial in range(11):
        radius = (trial + 1) >> 1
        shift = tl.where((trial & 1) == 0, radius, -radius)
        code = tl.maximum(1, tl.minimum(origin + shift, 126)).to(tl.uint8)
        scale = code.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        level = _nearest_magnitude(magnitude * (1.0 / scale[:, None]))
        residual = level * scale[:, None] - magnitude
        error = tl.sum(residual * residual, axis=1)
        chosen = tl.where(error < minimum, scale, chosen)
        minimum = tl.minimum(minimum, error)
    return chosen


@triton.jit
def _encode_blocks(
    values,
    GROUPS: tl.constexpr,
    WEIGHT: tl.constexpr,
    HIDDEN: tl.constexpr,
    restore=None,
):
    block = tl.reshape(values, (GROUPS, 16))
    # Inputs and weights are already multiplied by 32 and 1024 respectively.
    # FC1 multiplies two factors in 2^15 units. Retain 2^5 for the next GEMM.
    gain: tl.constexpr = 2.98023223876953125e-8 if HIDDEN else 1.0
    # In the SM120 epilogue the extra power-of-two factor is common
    # to every value. Undo it once on the two quantization coefficients.
    unit = gain if restore is None else gain * restore
    peak = tl.max(tl.abs(block), axis=1)
    initial = tl.clamp(peak * (unit / 6.0), 0.015625, 448.0).to(tl.float8e4nv)
    if WEIGHT:
        scale = _choose_weight_scale(block, initial, GROUPS)
    else:
        scale = initial.to(tl.float32)
    if HIDDEN:
        inverse = tl.inline_asm_elementwise(
            "rcp.approx.ftz.f32 $0, $1;",
            constraints="=f,f",
            args=[scale],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        normalized = block * (inverse[:, None] * unit)
    else:
        normalized = block * (1.0 / scale[:, None])
    even, odd = tl.split(tl.reshape(normalized, (GROUPS * 8, 2)))
    # PTX takes the high nibble first. Emit four packed bytes per 32-bit register.
    codes = tl.inline_asm_elementwise(
        """{
          .reg .b8 v<4>;
          cvt.rn.satfinite.e2m1x2.f32 v0, $5, $1;
          cvt.rn.satfinite.e2m1x2.f32 v1, $6, $2;
          cvt.rn.satfinite.e2m1x2.f32 v2, $7, $3;
          cvt.rn.satfinite.e2m1x2.f32 v3, $8, $4;
          mov.b32 $0, {v0,v1,v2,v3};
        }""",
        constraints="=r,f,f,f,f,f,f,f,f",
        args=[even, odd],
        dtype=tl.uint8,
        is_pure=True,
        pack=4,
    )
    return codes, scale.to(tl.float8e4nv)


@triton.jit
def _scale_address(row, group, WIDTH: tl.constexpr):
    # Hardware order is [128-row tile, 64-column slice, lane, warp, 4 scales].
    return (
        ((row // 128) * (WIDTH // 64) + group // 4) * 512
        + (row % 32) * 16
        + ((row // 32) % 4) * 4
        + group % 4
    )


@triton.jit
def _encode_matrix(
    A,
    Q,
    S,
    gain,
    stride_g,
    stride_r,
    stride_k,
    N: tl.constexpr,
    K: tl.constexpr,
    STEP: tl.constexpr,
    LANE: tl.constexpr,
    WEIGHT: tl.constexpr,
    GROUP: tl.constexpr = 1,
):
    r = tl.program_id(0)
    base = (r // N).to(tl.int64) * stride_g + (r % N) * stride_r
    x = tl.load(A + base + tl.arange(0, K) * stride_k).to(tl.float32)
    y = x * (1024.0 if WEIGHT else 32.0)
    if not WEIGHT:
        y *= tl.load(gain)
    q, scale = _encode_blocks(y, K // 16, WEIGHT, False)
    dst = (r // GROUP) * (GROUP * STEP) + LANE * GROUP + (r % GROUP)
    tl.store(Q + dst.to(tl.int64) * (K // 2) + tl.arange(0, K // 2), q)
    group = tl.arange(0, K // 16)
    if WEIGHT:
        tl.store(S + _scale_address(dst, group, K), scale)
    else:
        tl.store(S + dst * (K // 16) + group, scale)


@triton.jit
def _encode_weight_chunk256(
    A,
    Q,
    S,
    stride_g,
    stride_r,
    stride_k,
    N: tl.constexpr,
    K_FULL: tl.constexpr,
    STEP: tl.constexpr,
    LANE: tl.constexpr,
):
    r = tl.program_id(0)
    k_blk = tl.program_id(1)
    k_off = k_blk * 256
    base = (r // N).to(tl.int64) * stride_g + (r % N) * stride_r
    x = tl.load(A + base + (k_off + tl.arange(0, 256)) * stride_k).to(tl.float32)
    q, scale = _encode_blocks(x * 1024.0, 16, True, False)
    dst = r * STEP + LANE
    tl.store(Q + dst.to(tl.int64) * (K_FULL // 2) + (k_off // 2) + tl.arange(0, 128), q)
    group = (k_off // 16) + tl.arange(0, 16)
    tl.store(S + _scale_address(dst, group, K_FULL), scale)


def _matrix(parts, *, weight, gain=None, num_warps=4, interleave_group=1):
    """Pack [expert, out, in] views, optionally interleaving gate and up in place."""
    experts, rows, width = parts[0].shape
    count = experts * rows * len(parts)
    device = parts[0].device
    q = torch.empty((count, width // 2), dtype=torch.uint8, device=device)
    s = torch.empty((count, width // 16), dtype=torch.float8_e4m3fn, device=device)
    chunked = weight and (width & (width - 1)) != 0
    if chunked and width % 256 != 0:
        raise ValueError(
            f"non-power-of-two NVFP4 weight width {width} must be a multiple of 256"
        )
    if interleave_group < 1 or (
        interleave_group > 1
        and (not weight or chunked or len(parts) != 2 or rows % interleave_group != 0)
    ):
        raise ValueError(
            f"interleave_group={interleave_group} requires a power-of-two weight pair with rows % interleave_group == 0, got rows={rows} width={width}"
        )
    for lane, part in enumerate(parts):
        if chunked:
            _encode_weight_chunk256[(experts * rows, width // 256)](
                part,
                q,
                s,
                *part.stride(),
                rows,
                width,
                len(parts),
                lane,
                num_warps=num_warps,
            )
            continue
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
            gain,
            *strides,
            rows if weight else 1,
            width,
            len(parts),
            lane,
            weight,
            GROUP=interleave_group,
            num_warps=num_warps,
        )
    if weight:
        s = s.view(count // 128, width // 64, 32, 4, 4)
    return q, s


BLOCK_M = 128


def prepare_weights(gate, up, down, *, interleave_group=1):
    paired = _matrix((gate.mT, up.mT), weight=True, interleave_group=interleave_group)
    output = _matrix((down.mT,), weight=True)
    # Each E2M1 value is at most 6 times its block scale. Reduce
    # K-blocks, preserving the 128 output rows in each tile.
    bound = paired[1].float().sum((1, 4)).amax() * (16 * 6 / 1024)
    return paired + output + (bound.reshape(1),)


@triton.jit
def _choose_gain(peak, fc1_bound, gain):
    # Let a >= max(abs(x)) * max(1, ||FC1||_infty). Nearest E2M1
    # rounding gives |dequantized x| <= 2*peak, even at the scale floor.
    # For a <= 1/4, |gate|,|up| <= 2a, so |SwiGLU| <= 2a*(1+2a).
    # Gain*a <= 1 leaves both tensors far inside the 84-unit ceiling.
    a = tl.load(peak).to(tl.float32) * tl.maximum(tl.load(fc1_bound), 1.0)
    exponent = a.to(tl.int32, bitcast=True) >> 23
    shift = tl.where(a <= 0.25, tl.minimum(24, 126 - exponent), 0)
    tl.store(gain, ((127 + shift) << 23).to(tl.float32, bitcast=True))
    tl.store(gain + 1, ((127 - shift) << 23).to(tl.float32, bitcast=True))


@triton.jit
def _sm120_probe(X, Bound, Peak):
    # A single observed value can certify the unit gain for the entire tensor.
    # Keep the certificate separate from the atomic reduction destination.
    x = tl.load(X + tl.arange(0, 512)).to(tl.float32)
    peak = tl.max(tl.where(x != x, float("inf"), tl.abs(x)), 0)
    a = peak * tl.maximum(tl.load(Bound), 1.0)
    tl.store(Peak, peak)
    tl.store(Peak + 1, (a > 0.25).to(tl.float32))


@triton.jit
def _sm120_max(X, Peak, n):
    if tl.load(Peak + 1) != 0.0:
        return
    peak = tl.full((), 0.0, tl.float32)
    for i in range(tl.program_id(0), (n - 1) // 4096 + 1, tl.num_programs(0)):
        off = i.to(tl.int64) * 4096 + tl.arange(0, 4096)
        x = tl.load(X + off, off < n, other=0.0).to(tl.float32)
        peak = tl.maximum(peak, tl.max(tl.where(x != x, float("inf"), tl.abs(x)), 0))
    tl.atomic_max(Peak, peak, sem="relaxed")


def _range(x, bound, sm120=False):
    if sm120 and x.numel() >= 512:
        peak = torch.empty(2, device=x.device, dtype=torch.float32)
        _sm120_probe[(1,)](x, bound, peak, num_warps=4)
        grid = min(1024, triton.cdiv(x.numel(), 4096))
        _sm120_max[(grid,)](x, peak, x.numel(), num_warps=4)
    else:
        peak = torch.linalg.vector_norm(x, ord=float("inf"))
    gain = torch.empty(2, device=x.device, dtype=torch.float32)
    _choose_gain[(1,)](peak, bound, gain, num_warps=1)
    return gain


@triton.jit
def _dispatch(A, AS, mapping, valid, Q, S, start):
    tile = tl.program_id(0)
    global_tile = tile + start
    if global_tile >= tl.load(valid):
        return
    r = tl.arange(0, 128)
    src = tl.maximum(tl.load(mapping + global_tile * 128 + r), 0)
    dest = tile * 128 + r
    groups = tl.arange(0, 32)
    scales = tl.load(AS + src[:, None] * 32 + groups[None, :])
    tl.store(S + _scale_address(dest[:, None], groups[None, :], 512), scales)
    col = tl.arange(0, 256)
    data = tl.load(A + src[:, None].to(tl.int64) * 256 + col[None, :])
    tl.store(Q + dest[:, None] * 256 + col[None, :], data)


@triton.jit
def _load_scale_tile(S, tile, k, K: tl.constexpr):
    # One dot consumes 128 by 256 values, i.e. four contiguous 512-byte slices.
    start = tile * (8 * K) + k * 2048
    data = tl.load(S + start + tl.arange(0, 2048))
    block = tl.reshape(data, (4, 32, 4, 4))
    return tl.reshape(tl.permute(block, (2, 1, 0, 3)), (128, 16))


@triton.jit
def _dot(A, AS, B, BS, left, right, K: tl.constexpr):
    accum = tl.full((128, 128), 0.0, tl.float32)
    for k in range(K // 256):
        a = A.load([128 * left, 128 * k])
        b = B.load([128 * right, 128 * k])
        sa = _load_scale_tile(AS, left, k, K)
        sb = _load_scale_tile(BS, right, k, K)
        accum = tl.dot_scaled(a, sa, "e2m1", tl.trans(b), sb, "e2m1", accum)
    return accum


@triton.jit
def _swiglu_scaled(accum, boost=1.0, restore=1.0):
    gate, up = tl.split(tl.reshape(accum, (128, 64, 2)))
    # 7 * 32 * 1024 in accumulator units. Gate has an upper clamp only.
    cap = 229376.0 * boost
    gate = tl.minimum(gate, cap)
    up = tl.clamp(up, -cap, cap)
    # Keep separate FP32 roundings for -1.702/32768 and log2(e).
    sigmoid = tl.inline_asm_elementwise(
        """{
           .reg .f32 z;
           mul.rn.f32 z, $1, $2;
           mul.rn.f32 z, z, 0f3fb8aa3b;
           ex2.approx.ftz.f32 z, z;
           add.rn.f32 z, z, 0f3f800000;
           rcp.approx.ftz.f32 $0, z;
        }""",
        constraints="=f,f,f",
        args=[gate, tl.full((), -1.702 / 32768.0, tl.float32) * restore],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    return (gate * sigmoid) * (up + 32768.0 * boost)


@triton.jit
def _first(A, AS, B, BS, owners, valid, H, HS, gain, start):
    row_tile = tl.program_id(1)
    global_tile = start + row_tile
    if global_tile >= tl.load(valid):
        return
    expert = tl.load(owners + global_tile)
    boost, restore = tl.load(gain), tl.load(gain + 1)
    base = tl.program_id(0) * 16
    for offset in tl.range(16, loop_unroll_factor=2):
        panel = (base + offset + row_tile) & 31
        product = _dot(A, AS, B, BS, row_tile, expert * 32 + panel, 512)
        act = _swiglu_scaled(product * restore) * boost
        codes, scales = _encode_blocks(act, 512, False, True)
        H.store([128 * row_tile, 32 * panel], tl.reshape(codes, (128, 32)))
        r = row_tile * 128 + tl.arange(0, 128)
        group = 4 * panel + tl.arange(0, 4)
        dst = _scale_address(r[:, None], group[None, :], 2048)
        tl.store(HS + dst, tl.reshape(scales, (128, 4)))


@triton.jit
def _second(A, AS, B, BS, owners, valid, Y, gain, start):
    row_tile = tl.program_id(1)
    global_tile = start + row_tile
    if global_tile >= tl.load(valid):
        return
    expert = tl.load(owners + global_tile)
    row = tl.arange(0, 128)
    scale = tl.load(gain + 1) * 0.000030517578125
    for half in tl.static_range(2):
        panel = (tl.program_id(0) + 2 * half + row_tile) & 3
        product = _dot(A, AS, B, BS, row_tile, expert * 4 + panel, 2048)
        col = panel * 128 + tl.arange(0, 128)
        dst = global_tile.to(tl.int64) * 65536 + row[:, None] * 512 + col[None, :]
        tl.store(Y + dst, (product * scale).to(tl.bfloat16))


def _descriptor(tensor, width=128):
    return TensorDescriptor.from_tensor(tensor, [128, width])


@triton.jit
def _sm120_scales(S, tile, k, K: tl.constexpr, ROWS: tl.constexpr):
    # Each K128 slice is exactly 1024 contiguous bytes of packed scales.
    tl.static_assert(ROWS == 128)
    offset = (tile * (K // 128) + k) * 8
    data = S.load([offset, 0])
    block = tl.reshape(data, (2, 32, ROWS // 32, 4))
    return tl.reshape(tl.permute(block, (2, 1, 0, 3)), (ROWS, 8))


@triton.jit
def _sm120_dot(A, AS, B, BS, left, right, K: tl.constexpr, ROWS: tl.constexpr):
    accum = tl.full((ROWS, 128), 0.0, tl.float32)
    for k in range(K // 128):
        a = A.load([ROWS * left, 64 * k])
        b = B.load([128 * right, 64 * k])
        sa = _sm120_scales(AS, left, k, K, ROWS)
        sb = _sm120_scales(BS, right, k, K, 128)
        accum = tl.dot_scaled(a, sa, "e2m1", tl.trans(b), sb, "e2m1", accum)
    return accum


@triton.jit
def _sm120_first(
    A,
    AS,
    B,
    BS,
    owners,
    valid,
    H,
    HS,
    gain,
    start,
    ROWS: tl.constexpr,
    PANELS: tl.constexpr,
):
    tile = tl.program_id(1)
    owner_tile = start + tile // (128 // ROWS)
    if owner_tile >= tl.load(valid):
        return
    expert = tl.load(owners + owner_tile)
    boost, restore = tl.load(gain), tl.load(gain + 1)
    base = tl.program_id(0) * PANELS
    for i in tl.range(PANELS, loop_unroll_factor=2):
        # Rotate panels by M tile to spread simultaneous scale and weight reads.
        panel = (base + i + tile) & 31
        prod = _sm120_dot(A, AS, B, BS, tile, expert * 32 + panel, 512, ROWS)
        act = _swiglu_scaled(prod, boost, restore)
        codes, scales = _encode_blocks(act, ROWS * 4, False, True, restore)
        H.store([ROWS * tile, 32 * panel], tl.reshape(codes, (ROWS, 32)))
        r = tile * ROWS + tl.arange(0, ROWS)
        group = 4 * panel + tl.arange(0, 4)
        dst = _scale_address(r[:, None], group[None, :], 2048)
        tl.store(HS + dst, tl.reshape(scales, (ROWS, 4)))


@triton.jit
def _sm120_second(A, AS, B, BS, owners, valid, Y, gain, start, ROWS: tl.constexpr):
    tile = tl.program_id(1)
    owner_tile = start + tile // (128 // ROWS)
    if owner_tile >= tl.load(valid):
        return
    expert = tl.load(owners + owner_tile)
    row = tl.arange(0, ROWS)
    panel = (tl.program_id(0) + tile) & 3
    prod = _sm120_dot(A, AS, B, BS, tile, expert * 4 + panel, 2048, ROWS)
    col = panel * 128 + tl.arange(0, 128)
    dst = (
        ((start * 128 + tile * ROWS).to(tl.int64)) * 512
        + row[:, None] * 512
        + col[None, :]
    )
    tl.store(Y + dst, (prod * (tl.load(gain + 1) * 0.000030517578125)).to(tl.bfloat16))


def _sm120_descriptor(tensor, height=128, width=64):
    return TensorDescriptor.from_tensor(tensor, [height, width])


def run_experts(x, mapping, experts, valid, weights, capacity):
    flat = x.view(-1, 512)
    gate_up, gate_scales, down, down_scales, _ = weights
    sm120 = torch.cuda.get_device_capability(x.device) == (12, 0)
    gain = _range(flat, weights[-1], sm120)
    aq, scales = _matrix(
        (flat.unsqueeze(0),), weight=False, gain=gain, num_warps=1 if sm120 else 4
    )
    descriptor = _sm120_descriptor if sm120 else _descriptor
    first_w = descriptor(gate_up)
    second_w = descriptor(down)
    slots = flat.new_empty((capacity, 512))
    chunk = min(capacity, 524288)
    ordered = aq.new_empty((chunk, 256))
    ordered_scales = scales.new_empty((chunk, 32))
    hidden = aq.new_empty((chunk, 1024))
    hidden_scales = scales.new_empty((chunk, 128))
    inputs = descriptor(ordered)
    write = descriptor(hidden, width=32)
    read = descriptor(hidden)

    if sm120:

        def sf_descriptor(t):
            return _sm120_descriptor(t.view(-1, 128), height=8, width=128)

        input_sf = sf_descriptor(ordered_scales)
        first_sf = sf_descriptor(gate_scales)
        second_sf = sf_descriptor(down_scales)
        hidden_sf = sf_descriptor(hidden_scales)

    for begin in range(0, capacity, chunk):
        tiles = min(chunk, capacity - begin) // 128
        start = begin // 128
        _dispatch[(tiles,)](
            aq, scales, mapping, valid, ordered, ordered_scales, start, num_warps=8
        )
        if sm120:
            _sm120_first[(16, tiles)](
                inputs,
                input_sf,
                first_w,
                first_sf,
                experts,
                valid,
                write,
                hidden_scales,
                gain,
                start,
                128,
                2,
                num_warps=4,
                num_stages=3,
            )
            _sm120_second[(4, tiles)](
                read,
                hidden_sf,
                second_w,
                second_sf,
                experts,
                valid,
                slots,
                gain,
                start,
                128,
                num_warps=4,
                num_stages=3,
            )
            continue
        _first[(2, tiles)](
            inputs,
            ordered_scales,
            first_w,
            gate_scales,
            experts,
            valid,
            write,
            hidden_scales,
            gain,
            start,
            num_warps=4,
            num_stages=3,
        )
        _second[(2, tiles)](
            read,
            hidden_scales,
            second_w,
            down_scales,
            experts,
            valid,
            slots,
            gain,
            start,
            num_warps=4,
            num_stages=3,
        )
    return slots
