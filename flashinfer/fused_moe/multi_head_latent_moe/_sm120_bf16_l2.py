# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 by FlashInfer team.
"""SM120 L2-resident 4-CTA cooperative BF16 MegaMoE expert kernel (Triton Gluon).

Supports multi-head latent MoE shapes with ``D in (128, 256, 512)`` and
``I % 256 == 0`` (e.g., MAGI-2 Preview ``D = 256, I = 1280``), dynamically
scaling persistent worker groups to GPU ``sm_count`` while keeping the
intermediate activation tile resident in L2 cache via 4-CTA group handoff.
"""

from __future__ import annotations

from typing import Tuple

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy, mma_v2
from triton.experimental.gluon.language.nvidia.blackwell import mbarrier, tma
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

BLOCK_M = 128


def supports_sm120_bf16_l2(dim: int, inter: int, experts: int, device) -> bool:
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


@gluon.jit
def _fence_async_global(token):
    return gl.inline_asm_elementwise(
        "fence.proxy.async.global;\nmov.b32 $0, $1;",
        "=r,r",
        [token],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _publish(ptr, epoch):
    gl.barrier()
    gl.inline_asm_elementwise(
        "{ .reg .u32 tid; .reg .pred l0; mov.u32 tid, %tid.x; setp.eq.u32 l0, tid, 0; "
        "@l0 st.release.gpu.global.u32 [$1], $2; mov.u32 $0, 0; }",
        "=r,l,r",
        [ptr, epoch],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _ready_group(flag_base, epoch):
    gl.barrier()
    lanes = gl.arange(0, 128, layout=gl.BlockedLayout([1], [32], [4], [0]))
    addrs = flag_base + (lanes & 3) * 32
    ok = False
    while not ok:
        vals = gl.inline_asm_elementwise(
            "ld.acquire.gpu.global.u32 $0, [$1];",
            "=r,l",
            [addrs],
            dtype=gl.int32,
            is_pure=False,
            pack=1,
        )
        ok = gl.min(vals, 0) >= epoch
    gl.barrier()


@gluon.jit
def _claim_next(next_pos, claim_slot, member, generation):
    gl.barrier()
    if member == 0:
        gl.inline_asm_elementwise(
            "{ .reg .u32 tid, p; .reg .pred l0; mov.u32 tid, %tid.x; setp.eq.u32 l0, tid, 0; "
            "@l0 atom.relaxed.gpu.global.add.u32 p, [$1], 1; "
            "@l0 st.global.u32 [$2], p; "
            "@l0 st.release.gpu.global.u32 [$3], $4; "
            "mov.u32 $0, 0; }",
            "=r,l,l,l,r",
            [next_pos, claim_slot, claim_slot + 1, generation],
            dtype=gl.int32,
            is_pure=False,
            pack=1,
        )
    ready = False
    while not ready:
        g = gl.inline_asm_elementwise(
            "ld.acquire.gpu.global.u32 $0, [$1];",
            "=r,l",
            [claim_slot + 1],
            dtype=gl.int32,
            is_pure=False,
            pack=1,
        )
        ready = g >= generation
    tile = gl.inline_asm_elementwise(
        "ld.global.u32 $0, [$1];",
        "=r,l",
        [claim_slot],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )
    gl.barrier()
    return tile


@gluon.jit
def _issue_fc1_bf16(
    up_weight,
    x_ptr,
    row_base,
    row_mask,
    expert,
    panel,
    k_step,
    bank,
    a_buf,
    b_buf,
    a_ready,
    tma_ready,
    TWO_INTER: gl.constexpr,
):
    load_layout: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])
    cols = gl.arange(0, 32, layout=gl.SliceLayout(0, load_layout)) + k_step * 32
    async_copy.async_load(
        a_buf.index(bank),
        x_ptr + row_base + cols[None, :],
        row_mask,
        cache_modifier=".ca",
    )
    async_copy.mbarrier_arrive(a_ready.index(bank), increment_count=False)
    mbarrier.expect(tma_ready.index(bank), 8192)
    tma.async_load(
        up_weight,
        [expert * TWO_INTER + panel * 128, k_step * 32],
        tma_ready.index(bank),
        b_buf.index(bank),
    )


@gluon.jit
def _up_epilogue_bf16(
    acc,
    hidden,
    panel,
    group,
    INTER: gl.constexpr,
    ALPHA: gl.constexpr,
    LIMIT: gl.constexpr,
):
    narrowed = acc.to(gl.bfloat16)
    store_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    pairs = gl.convert_layout(
        narrowed, gl.BlockedLayout([1, 16], [8, 4], [4, 1], [1, 0])
    ).reshape((128, 64, 2))
    g, u = gl.split(pairs)
    g = gl.minimum(g.to(gl.float32), LIMIT)
    u = gl.maximum(gl.minimum(u.to(gl.float32), LIMIT), -LIMIT)
    ex = gl.inline_asm_elementwise(
        "ex2.approx.ftz.f32 $0, $1;",
        "=f,f",
        [(-ALPHA * g) * 1.4426950408889634],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )
    act = (g / (1.0 + ex) * (u + 1.0)).to(gl.bfloat16)
    act = gl.convert_layout(act, store_layout)
    r = gl.arange(0, 128, layout=gl.SliceLayout(1, store_layout)) + group * 128
    c = gl.arange(0, 64, layout=gl.SliceLayout(0, store_layout)) + panel * 64
    gl.store(hidden + r.to(gl.int64)[:, None] * INTER + c[None, :], act)


@gluon.jit
def _fused_experts_bf16_l2_kernel(
    x_ptr,
    src_ptr,
    blk_e_ptr,
    nvb_ptr,
    up_weight,
    down_weight,
    hidden,
    y_out,
    up_flags,
    done_flags,
    next_pos,
    m_max,
    num_groups,
    DIM: gl.constexpr,
    INTER: gl.constexpr,
    ALPHA: gl.constexpr,
    LIMIT: gl.constexpr,
):
    TWO_INTER: gl.constexpr = 2 * INTER
    FC1_K: gl.constexpr = DIM // 32
    FC1_P: gl.constexpr = TWO_INTER // 512
    FC1_STEPS: gl.constexpr = FC1_P * FC1_K
    FC2_K: gl.constexpr = INTER // 32
    FC2_MEMBERS: gl.constexpr = DIM // 128

    worker = gl.program_id(0)
    group = worker // 4
    member = worker & 3
    total = gl.load(nvb_ptr)

    mma: gl.constexpr = gl.NVMMADistributedLayout(
        version=[2, 0], warps_per_cta=[2, 2], instr_shape=[16, 8]
    )
    la: gl.constexpr = gl.DotOperandLayout(0, mma, k_width=2)
    lb: gl.constexpr = gl.DotOperandLayout(1, mma, k_width=2)
    load_layout: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])
    store_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    smem_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for(
        [128, 32], gl.bfloat16
    )

    a_buf = gl.allocate_shared_memory(gl.bfloat16, [2, 128, 32], smem_layout)
    b_buf = gl.allocate_shared_memory(gl.bfloat16, [2, 128, 32], smem_layout)
    a_ready = mbarrier.allocate_mbarrier(batch=2)
    tma_ready = mbarrier.allocate_mbarrier(batch=2)
    for i in gl.static_range(2):
        mbarrier.init(a_ready.index(i), count=128)
        mbarrier.init(tma_ready.index(i), count=1)
    gl.barrier()

    hidden_desc = tma.make_tensor_descriptor(
        hidden,
        shape=[num_groups * 128, INTER],
        strides=[INTER, 1],
        block_shape=[128, 32],
        layout=smem_layout,
    )
    group_up = up_flags + group * 128
    group_done = done_flags + group * 128
    claim_slot = done_flags + num_groups * 128 + group * 32

    # Persistent mbarrier phases across all panels and tiles
    a_par0 = 0
    a_par1 = 0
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
            row_idx = tile * 128 + gl.arange(
                0, 128, layout=gl.SliceLayout(1, load_layout)
            )
            in_bounds = row_idx < m_max
            sid = gl.load(src_ptr + row_idx, mask=in_bounds, other=-1)
            row_mask = (sid >= 0)[:, None]
            row_base = gl.where(sid >= 0, sid, 0).to(gl.int64)[:, None] * DIM

            for fb in gl.static_range(2):
                _issue_fc1_bf16(
                    up_weight,
                    x_ptr,
                    row_base,
                    row_mask,
                    expert,
                    member,
                    fb,
                    fb,
                    a_buf,
                    b_buf,
                    a_ready,
                    tma_ready,
                    TWO_INTER,
                )

            for p in range(FC1_P):
                panel = member + 4 * p
                acc = gl.full((128, 128), 0.0, gl.float32, mma)
                for k in range(FC1_K):
                    bank = k & 1
                    step = p * FC1_K + k
                    if bank == 0:
                        mbarrier.wait(a_ready.index(0), a_par0, deps=[a_buf])
                        mbarrier.wait(tma_ready.index(0), tma_par0, deps=[b_buf])
                        a_par0 = a_par0 ^ 1
                        tma_par0 = tma_par0 ^ 1
                    else:
                        mbarrier.wait(a_ready.index(1), a_par1, deps=[a_buf])
                        mbarrier.wait(tma_ready.index(1), tma_par1, deps=[b_buf])
                        a_par1 = a_par1 ^ 1
                        tma_par1 = tma_par1 ^ 1
                    for half in gl.static_range(2):
                        af = a_buf.index(bank).slice(half * 16, 16, dim=1).load(la)
                        bf = (
                            b_buf.index(bank)
                            .slice(half * 16, 16, dim=1)
                            .permute((1, 0))
                            .load(lb)
                        )
                        acc = mma_v2(af, bf, acc)
                    gl.barrier()
                    next_step = step + 2
                    if next_step < FC1_STEPS:
                        np_idx = next_step // FC1_K
                        nk_idx = next_step % FC1_K
                        _issue_fc1_bf16(
                            up_weight,
                            x_ptr,
                            row_base,
                            row_mask,
                            expert,
                            member + 4 * np_idx,
                            nk_idx,
                            bank,
                            a_buf,
                            b_buf,
                            a_ready,
                            tma_ready,
                            TWO_INTER,
                        )
                _up_epilogue_bf16(acc, hidden, panel, group, INTER, ALPHA, LIMIT)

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
                        [ready_row, fb * 32],
                        tma_ready.index(fb),
                        a_buf.index(fb),
                    )
                    tma.async_load(
                        down_weight,
                        [expert * DIM + member * 128, fb * 32],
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
                        af = a_buf.index(bank).slice(half * 16, 16, dim=1).load(la)
                        bf = (
                            b_buf.index(bank)
                            .slice(half * 16, 16, dim=1)
                            .permute((1, 0))
                            .load(lb)
                        )
                        acc = mma_v2(af, bf, acc)
                    gl.barrier()
                    if k + 2 < FC2_K:
                        mbarrier.expect(tma_ready.index(bank), 16384)
                        tma.async_load(
                            hidden_desc,
                            [ready_row, (k + 2) * 32],
                            tma_ready.index(bank),
                            a_buf.index(bank),
                        )
                        tma.async_load(
                            down_weight,
                            [expert * DIM + member * 128, (k + 2) * 32],
                            tma_ready.index(bank),
                            b_buf.index(bank),
                        )

                out_tile = gl.convert_layout(acc.to(gl.bfloat16), store_layout)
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


def prepare_sm120_bf16_l2_weights(
    w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack [G, D, I] gate/up and [G, I, D] down weights into contiguous interleaved [G, 2*I, D] and [G, D, I]."""
    E, D, I = w_gate.shape
    w13 = (
        torch.stack((w_gate.transpose(1, 2), w_up.transpose(1, 2)), dim=2)
        .reshape(E, 2 * I, D)
        .contiguous()
    )
    w2 = w_down.transpose(1, 2).contiguous()
    return (w13, w2)


_TRITON_ALLOCATOR_SET = False


def _ensure_triton_allocator() -> None:
    global _TRITON_ALLOCATOR_SET
    if _TRITON_ALLOCATOR_SET:
        return

    def _alloc(size: int, alignment: int, stream: int):
        return torch.empty(size, dtype=torch.int8, device="cuda")

    triton.set_allocator(_alloc)
    _TRITON_ALLOCATOR_SET = True


def run_experts_sm120_bf16_l2(
    x_rows: torch.Tensor,
    src: torch.Tensor,
    blk_e: torch.Tensor,
    nvb: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    m_max: int,
    swiglu_alpha: float,
    swiglu_limit: float,
) -> torch.Tensor:
    """Run persistent 4-CTA L2-resident BF16 MoE experts (expects dedicated stream occupancy)."""
    device = x_rows.device
    dim = int(x_rows.shape[-1])
    inter = int(w2.shape[-1])
    if m_max == 0:
        return torch.empty((0, dim), dtype=torch.bfloat16, device=device)
    with torch.cuda.device(device):
        _ensure_triton_allocator()
        sm_count = torch.cuda.get_device_properties(device).multi_processor_count
        # 2 CTAs/SM with 1-SM headroom so 4-CTA cooperative groups always co-reside
        groups = max(1, (2 * sm_count - 4) // 4)

        layout = gl.NVMMASharedLayout.get_default_for([128, 32], gl.bfloat16)
        up_desc = TensorDescriptor.from_tensor(w13.view(-1, dim), [128, 32], layout)
        dn_desc = TensorDescriptor.from_tensor(w2.view(-1, inter), [128, 32], layout)

        hidden = torch.empty((groups * 128, inter), dtype=torch.bfloat16, device=device)
        y_out = torch.empty((m_max, dim), dtype=torch.bfloat16, device=device)
        up_flags = torch.zeros((groups * 128,), dtype=torch.int32, device=device)
        done_flags = torch.zeros(
            (groups * 128 + groups * 32,), dtype=torch.int32, device=device
        )
        next_pos = torch.zeros((1,), dtype=torch.int32, device=device)

        _fused_experts_bf16_l2_kernel[(groups * 4,)](
            x_rows.contiguous(),
            src.contiguous(),
            blk_e.contiguous(),
            nvb.contiguous(),
            up_desc,
            dn_desc,
            hidden,
            y_out,
            up_flags,
            done_flags,
            next_pos,
            m_max,
            groups,
            DIM=dim,
            INTER=inter,
            ALPHA=float(swiglu_alpha),
            LIMIT=float(swiglu_limit),
            num_warps=4,
            num_ctas=1,
            maxnreg=255,
        )
        return y_out
