# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 by FlashInfer team.
"""SM120 W8A8 FP8 (float8_e4m3fn) L2-resident 4-CTA MegaMoE expert kernel (Triton Gluon).

Supports multi-head latent MoE shapes with ``D in (128, 256, 512)`` and
``I % 256 == 0`` (e.g., MAGI-2 Preview ``D = 256, I = 1280``):
- Native SM120 ``m16n8k32`` FP8 MMA via Gluon ``mma_v2`` (2 CTAs/SM, 255 regs, 0 spills).
- Dynamic power-of-2 / limit-derived hidden FP8 scale supporting any finite ``swiglu_limit``.
- Cooperative 4-CTA gather of per-tile FP8 activations + per-row scales into L2.
- Persistent mbarrier phase tracking across all panels and tiles.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import mma_v2
from triton.experimental.gluon.language.nvidia.blackwell import mbarrier, tma
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from ._sm120_bf16_l2 import (
    _claim_next,
    _ensure_triton_allocator,
    _fence_async_global,
    _publish,
    _ready_group,
)

BLOCK_M = 128
_FP8_MAX: float = 448.0


def supports_sm120_fp8(dim: int, inter: int, experts: int, device) -> bool:
    dev = torch.device(device)
    if dev.type != "cuda":
        return False
    major, minor = torch.cuda.get_device_capability(dev)
    return (
        (major, minor) == (12, 0)
        and dim in (128, 256, 512)
        and inter >= 256
        and inter % 256 == 0
        and experts >= 1
    )


@triton.jit
def _quantize_rows_fp8_kernel(x_ptr, fp8_ptr, sc_ptr, n_rows, DIM: gl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, DIM)
    vals = tl.load(x_ptr + row * DIM + cols).to(tl.float32)
    amax = tl.max(tl.abs(vals), axis=0)
    sc = tl.maximum(amax / 448.0, 1e-12)
    q = tl.clamp(vals / sc, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(fp8_ptr + row * DIM + cols, q)
    tl.store(sc_ptr + row, sc)


def quantize_rows_fp8(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    n_rows, dim = x.shape
    x_c = x.contiguous()
    fp8 = torch.empty((n_rows, dim), dtype=torch.float8_e4m3fn, device=x.device)
    sc = torch.empty((n_rows,), dtype=torch.float32, device=x.device)
    if n_rows > 0:
        with torch.cuda.device(x.device):
            _quantize_rows_fp8_kernel[(n_rows,)](
                x_c, fp8, sc, n_rows, DIM=dim, num_warps=4
            )
    return fp8, sc


def prepare_sm120_fp8_weights(
    w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [G, D, I] gate/up & [G, I, D] down weights to per-expert FP8 E4M3."""
    E, D, I = w_gate.shape
    w13 = (
        torch.stack((w_gate.transpose(1, 2), w_up.transpose(1, 2)), dim=2)
        .reshape(E, 2 * I, D)
        .contiguous()
    )
    w13_sc = (
        (w13.float().abs().amax(dim=(1, 2)) / _FP8_MAX).clamp(min=1e-12).contiguous()
    )
    w13_fp8 = (
        (w13.float() / w13_sc.view(E, 1, 1))
        .clamp(-_FP8_MAX, _FP8_MAX)
        .to(torch.float8_e4m3fn)
        .contiguous()
    )

    w2 = w_down.transpose(1, 2).contiguous()
    w2_sc = (w2.float().abs().amax(dim=(1, 2)) / _FP8_MAX).clamp(min=1e-12).contiguous()
    w2_fp8 = (
        (w2.float() / w2_sc.view(E, 1, 1))
        .clamp(-_FP8_MAX, _FP8_MAX)
        .to(torch.float8_e4m3fn)
        .contiguous()
    )
    return (w13_fp8, w13_sc, w2_fp8, w2_sc)


@gluon.jit
def _up_epilogue_fp8(
    acc,
    a_scales,
    w13_sc,
    hidden_fp8,
    panel,
    group,
    INTER: gl.constexpr,
    ALPHA: gl.constexpr,
    LIMIT: gl.constexpr,
    HIDDEN_INV_SCALE: gl.constexpr,
):
    store_layout: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
    pair_layout: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
    scaled = gl.convert_layout(acc, pair_layout) * (a_scales[:, None] * w13_sc)
    pairs = scaled.reshape((128, 64, 2))
    g, u = gl.split(pairs)
    g = gl.minimum(g, LIMIT)
    u = gl.maximum(gl.minimum(u, LIMIT), -LIMIT)
    ex = gl.inline_asm_elementwise(
        "ex2.approx.ftz.f32 $0, $1;",
        "=f,f",
        [(-ALPHA * g) * 1.4426950408889634],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )
    act_q = gl.maximum(
        gl.minimum((g / (1.0 + ex) * (u + 1.0)) * HIDDEN_INV_SCALE, 448.0), -448.0
    ).to(gl.float8e4nv)
    act_q = gl.convert_layout(act_q, store_layout)
    r = gl.arange(0, 128, layout=gl.SliceLayout(1, store_layout)) + group * 128
    c = gl.arange(0, 64, layout=gl.SliceLayout(0, store_layout)) + panel * 64
    gl.store(hidden_fp8 + r.to(gl.int64)[:, None] * INTER + c[None, :], act_q)


@gluon.jit
def _fused_experts_fp8_kernel(
    x_fp8_ptr,
    x_sc_ptr,
    src_ptr,
    blk_e_ptr,
    nvb_ptr,
    up_weight,
    w13_sc_ptr,
    down_weight,
    w2_sc_ptr,
    tile_a_fp8,
    tile_a_sc,
    hidden_fp8,
    y_out,
    a_flags,
    up_flags,
    done_flags,
    next_pos,
    m_max,
    num_groups,
    DIM: gl.constexpr,
    INTER: gl.constexpr,
    ALPHA: gl.constexpr,
    LIMIT: gl.constexpr,
    HIDDEN_SCALE: gl.constexpr,
    HIDDEN_INV_SCALE: gl.constexpr,
):
    TWO_INTER: gl.constexpr = 2 * INTER
    FC1_K: gl.constexpr = DIM // 64
    FC1_P: gl.constexpr = TWO_INTER // 512
    FC1_STEPS: gl.constexpr = FC1_P * FC1_K
    FC2_K: gl.constexpr = INTER // 64
    FC2_MEMBERS: gl.constexpr = DIM // 128

    worker = gl.program_id(0)
    group = worker // 4
    member = worker & 3
    total = gl.load(nvb_ptr)

    mma: gl.constexpr = gl.NVMMADistributedLayout(
        version=[2, 0], warps_per_cta=[2, 2], instr_shape=[16, 8]
    )
    la: gl.constexpr = gl.DotOperandLayout(0, mma, k_width=4)
    lb: gl.constexpr = gl.DotOperandLayout(1, mma, k_width=4)
    smem_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [128, 64], gl.float8e4nv
    )
    copy_layout: gl.constexpr = gl.BlockedLayout([1, 16], [4, 8], [4, 1], [1, 0])
    pair_layout: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
    store_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])

    a_buf = gl.allocate_shared_memory(gl.float8e4nv, [2, 128, 64], smem_layout)
    b_buf = gl.allocate_shared_memory(gl.float8e4nv, [2, 128, 64], smem_layout)
    tma_ready = mbarrier.allocate_mbarrier(batch=2)
    for i in gl.static_range(2):
        mbarrier.init(tma_ready.index(i), count=1)
    gl.barrier()

    tile_a_desc = tma.make_tensor_descriptor(
        tile_a_fp8,
        shape=[num_groups * 128, DIM],
        strides=[DIM, 1],
        block_shape=[128, 64],
        layout=smem_layout,
    )
    hidden_desc = tma.make_tensor_descriptor(
        hidden_fp8,
        shape=[num_groups * 128, INTER],
        strides=[INTER, 1],
        block_shape=[128, 64],
        layout=smem_layout,
    )
    group_a = a_flags + group * 128
    group_up = up_flags + group * 128
    group_done = done_flags + group * 128
    claim_slot = done_flags + num_groups * 128 + group * 32

    # Persistent mbarrier phases across all panels and tiles (safe for any even/odd FC1_K or FC2_K!)
    tma_par0 = 0
    tma_par1 = 0
    generation = 1
    running = True
    while running:
        if generation > 1:
            _ready_group(group_done, generation - 1)
        tile = _claim_next(next_pos, claim_slot, member, generation)
        if tile >= total:
            running = False
        else:
            expert = gl.load(blk_e_ptr + tile)
            local_r = gl.arange(0, 32, layout=gl.SliceLayout(1, copy_layout))
            r_in_tile = member * 32 + local_r
            row_idx = tile * 128 + r_in_tile
            in_bounds = row_idx < m_max
            sid = gl.load(src_ptr + row_idx, mask=in_bounds, other=-1)
            valid = sid >= 0
            safe_sid = gl.where(valid, sid, 0).to(gl.int64)
            cols = gl.arange(0, DIM, layout=gl.SliceLayout(0, copy_layout))
            a_vals = gl.load(
                x_fp8_ptr + safe_sid[:, None] * DIM + cols[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            gl.store(
                tile_a_fp8
                + (group * 128 + r_in_tile).to(gl.int64)[:, None] * DIM
                + cols[None, :],
                a_vals,
            )
            sc_r = gl.arange(0, 32, layout=gl.SliceLayout(1, copy_layout))
            sc_row_idx = tile * 128 + member * 32 + sc_r
            sc_sid = gl.load(src_ptr + sc_row_idx, mask=sc_row_idx < m_max, other=-1)
            sc_val = gl.load(
                x_sc_ptr + gl.where(sc_sid >= 0, sc_sid, 0), mask=sc_sid >= 0, other=0.0
            )
            gl.store(tile_a_sc + group * 128 + member * 32 + sc_r, sc_val)

            gl.barrier()
            tile = _fence_async_global(tile)
            _publish(group_a + member * 32, generation)
            _ready_group(group_a, generation)

            ready_row = _fence_async_global(group) * 128
            a_sc_rows = gl.load(
                tile_a_sc
                + group * 128
                + gl.arange(0, 128, layout=gl.SliceLayout(1, pair_layout))
            )
            w13_sc = gl.load(w13_sc_ptr + expert)

            for fb in gl.static_range(2):
                mbarrier.expect(tma_ready.index(fb), 16384)
                tma.async_load(
                    tile_a_desc,
                    [ready_row, fb * 64],
                    tma_ready.index(fb),
                    a_buf.index(fb),
                )
                tma.async_load(
                    up_weight,
                    [expert * TWO_INTER + member * 128, fb * 64],
                    tma_ready.index(fb),
                    b_buf.index(fb),
                )

            for p in range(FC1_P):
                panel = member + 4 * p
                acc = gl.full((128, 128), 0.0, gl.float32, mma)
                for k in range(FC1_K):
                    bank = k & 1
                    step = p * FC1_K + k
                    if bank == 0:
                        mbarrier.wait(tma_ready.index(0), tma_par0, deps=[a_buf, b_buf])
                        tma_par0 = tma_par0 ^ 1
                    else:
                        mbarrier.wait(tma_ready.index(1), tma_par1, deps=[a_buf, b_buf])
                        tma_par1 = tma_par1 ^ 1
                    for half in gl.static_range(2):
                        af = a_buf.index(bank).slice(half * 32, 32, dim=1).load(la)
                        bf = (
                            b_buf.index(bank)
                            .slice(half * 32, 32, dim=1)
                            .permute((1, 0))
                            .load(lb)
                        )
                        acc = mma_v2(af, bf, acc)
                    gl.barrier()
                    next_step = step + 2
                    if next_step < FC1_STEPS:
                        np_idx = next_step // FC1_K
                        nk_idx = next_step % FC1_K
                        mbarrier.expect(tma_ready.index(bank), 16384)
                        tma.async_load(
                            tile_a_desc,
                            [ready_row, nk_idx * 64],
                            tma_ready.index(bank),
                            a_buf.index(bank),
                        )
                        tma.async_load(
                            up_weight,
                            [
                                expert * TWO_INTER + (member + 4 * np_idx) * 128,
                                nk_idx * 64,
                            ],
                            tma_ready.index(bank),
                            b_buf.index(bank),
                        )
                _up_epilogue_fp8(
                    acc,
                    a_sc_rows,
                    w13_sc,
                    hidden_fp8,
                    panel,
                    group,
                    INTER,
                    ALPHA,
                    LIMIT,
                    HIDDEN_INV_SCALE,
                )

            gl.barrier()
            tile = _fence_async_global(tile)
            _publish(group_up + member * 32, generation)
            _ready_group(group_up, generation)

            if member < FC2_MEMBERS:
                ready_row = _fence_async_global(group) * 128
                for fb in gl.static_range(2):
                    mbarrier.expect(tma_ready.index(fb), 16384)
                    tma.async_load(
                        hidden_desc,
                        [ready_row, fb * 64],
                        tma_ready.index(fb),
                        a_buf.index(fb),
                    )
                    tma.async_load(
                        down_weight,
                        [expert * DIM + member * 128, fb * 64],
                        tma_ready.index(fb),
                        b_buf.index(fb),
                    )

                acc = gl.full((128, 128), 0.0, gl.float32, mma)
                for k in range(FC2_K):
                    bank = k & 1
                    if bank == 0:
                        mbarrier.wait(tma_ready.index(0), tma_par0, deps=[a_buf, b_buf])
                        tma_par0 = tma_par0 ^ 1
                    else:
                        mbarrier.wait(tma_ready.index(1), tma_par1, deps=[a_buf, b_buf])
                        tma_par1 = tma_par1 ^ 1
                    for half in gl.static_range(2):
                        af = a_buf.index(bank).slice(half * 32, 32, dim=1).load(la)
                        bf = (
                            b_buf.index(bank)
                            .slice(half * 32, 32, dim=1)
                            .permute((1, 0))
                            .load(lb)
                        )
                        acc = mma_v2(af, bf, acc)
                    gl.barrier()
                    if k + 2 < FC2_K:
                        mbarrier.expect(tma_ready.index(bank), 16384)
                        tma.async_load(
                            hidden_desc,
                            [ready_row, (k + 2) * 64],
                            tma_ready.index(bank),
                            a_buf.index(bank),
                        )
                        tma.async_load(
                            down_weight,
                            [expert * DIM + member * 128, (k + 2) * 64],
                            tma_ready.index(bank),
                            b_buf.index(bank),
                        )

                w2_sc = gl.load(w2_sc_ptr + expert) * HIDDEN_SCALE
                out_tile = gl.convert_layout(
                    (acc * w2_sc).to(gl.bfloat16), store_layout
                )
                r = tile * 128 + gl.arange(
                    0, 128, layout=gl.SliceLayout(1, store_layout)
                )
                c = member * 128 + gl.arange(
                    0, 128, layout=gl.SliceLayout(0, store_layout)
                )
                gl.store(
                    y_out + r.to(gl.int64)[:, None] * DIM + c[None, :],
                    out_tile,
                    mask=(r < m_max)[:, None],
                    cache_modifier=".cs",
                )
            _publish(group_done + member * 32, generation)
            generation += 1


def run_experts_sm120_fp8(
    x_rows: torch.Tensor,
    src: torch.Tensor,
    blk_e: torch.Tensor,
    nvb: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_sc: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_sc: torch.Tensor,
    m_max: int,
    swiglu_alpha: float,
    swiglu_limit: float,
) -> torch.Tensor:
    """Run persistent 4-CTA L2-resident W8A8 FP8 MoE experts (expects dedicated stream occupancy)."""
    if not math.isfinite(swiglu_alpha) or swiglu_alpha < 1e-3 or swiglu_alpha > 1e6:
        raise ValueError(
            f"backend 'sm120_fp8' requires 1e-3 <= swiglu_alpha <= 1e6, got {swiglu_alpha}"
        )
    if not math.isfinite(swiglu_limit) or swiglu_limit <= 0.0 or swiglu_limit > 1e6:
        raise ValueError(
            f"backend 'sm120_fp8' requires 0 < swiglu_limit <= 1e6, got {swiglu_limit}"
        )
    device = x_rows.device
    dim = int(x_rows.shape[-1])
    inter = int(w2_fp8.shape[-1])
    if m_max == 0:
        return torch.empty((0, dim), dtype=torch.bfloat16, device=device)
    with torch.cuda.device(device):
        _ensure_triton_allocator()
        sm_count = torch.cuda.get_device_properties(device).multi_processor_count
        groups = max(1, (2 * sm_count - 4) // 4)

        # Bound both positive (limit * (limit + 1)) and negative (-min(x*sigmoid(alpha*x)) <= 0.28/alpha) SwiGLU excursions.
        pos_max = float(swiglu_limit) * (float(swiglu_limit) + 1.0)
        neg_max = (0.28 / float(swiglu_alpha)) * (float(swiglu_limit) + 1.0)
        max_act = max(pos_max, neg_max)
        if not math.isfinite(max_act) or max_act <= 0.0:
            raise ValueError(
                f"backend 'sm120_fp8' cannot represent swiglu_alpha={swiglu_alpha}, swiglu_limit={swiglu_limit}"
            )
        if max_act <= 56.0:
            hidden_scale = 0.125
            hidden_inv_scale = 8.0
        else:
            hidden_scale = max_act / _FP8_MAX
            hidden_inv_scale = _FP8_MAX / max_act

        x_fp8, x_sc = quantize_rows_fp8(x_rows)
        layout = gl.NVMMASharedLayout.get_default_for([128, 64], gl.float8e4nv)
        up_desc = TensorDescriptor.from_tensor(w13_fp8.view(-1, dim), [128, 64], layout)
        dn_desc = TensorDescriptor.from_tensor(
            w2_fp8.view(-1, inter), [128, 64], layout
        )

        tile_a_fp8 = torch.empty(
            (groups * 128, dim), dtype=torch.float8_e4m3fn, device=device
        )
        tile_a_sc = torch.empty((groups * 128,), dtype=torch.float32, device=device)
        hidden_fp8 = torch.empty(
            (groups * 128, inter), dtype=torch.float8_e4m3fn, device=device
        )
        y_out = torch.empty((m_max, dim), dtype=torch.bfloat16, device=device)
        a_flags = torch.zeros((groups * 128,), dtype=torch.int32, device=device)
        up_flags = torch.zeros((groups * 128,), dtype=torch.int32, device=device)
        done_flags = torch.zeros(
            (groups * 128 + groups * 32,), dtype=torch.int32, device=device
        )
        next_pos = torch.zeros((1,), dtype=torch.int32, device=device)

        _fused_experts_fp8_kernel[(groups * 4,)](
            x_fp8,
            x_sc,
            src.contiguous(),
            blk_e.contiguous(),
            nvb.contiguous(),
            up_desc,
            w13_sc.contiguous(),
            dn_desc,
            w2_sc.contiguous(),
            tile_a_fp8,
            tile_a_sc,
            hidden_fp8,
            y_out,
            a_flags,
            up_flags,
            done_flags,
            next_pos,
            m_max,
            groups,
            DIM=dim,
            INTER=inter,
            ALPHA=float(swiglu_alpha),
            LIMIT=float(swiglu_limit),
            HIDDEN_SCALE=hidden_scale,
            HIDDEN_INV_SCALE=hidden_inv_scale,
            num_warps=4,
            num_ctas=1,
            maxnreg=255,
        )
        return y_out
