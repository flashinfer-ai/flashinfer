# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Compile wrapper for the Swaps-AB kernel: one TVM-FFI object per static tuple ``(D, g, page, n_pad)`` with dynamic
shapes, strides, page table, work units and scale; cache module ``batch_invariant_attention``. Operand views as the row body's (``engine.py``) minus the ``O_m`` scratch (the merged chunk state
is in TMEM at every D here).
"""

from __future__ import annotations

import functools

import cutlass
import cutlass.cute as cute

from ....batch_invariant import jit
from ..plan import GROUP_FIELDS, MASK_SUFFIX
from ..spec import MASK_CAUSAL
from ..blocks.operands import run_pages, split_pages
from .kernel import SwapsKernel
from .operands import check_swaps_mask_mode

MODULE = "batch_invariant_attention"


def kernel_name(
    D: int,
    g: int,
    page: int,
    n_pad: int,
    ragged: bool = False,
    cap: int = 0,
    pdl: bool = False,
    *,
    mask_mode: str = MASK_CAUSAL,
    sinks: bool = False,
    fixed: bool = False,
    gather: bool = False,
) -> str:
    return jit.sanitize_symbol_name(
        f"attn_swaps_d{D}_g{g}_p{page}_n{n_pad}"
        + ("_rg" if ragged else "")
        + ("_ga" if gather else "")
        + ("_sp" if split_pages(page, ragged) and not gather else "")
        + ("r" if run_pages(page, ragged) and not gather else "")
        + (f"_c{cap >> 10}" if cap else "")
        + ("_pdl" if pdl else "")
        + MASK_SUFFIX[check_swaps_mask_mode(mask_mode)]
        + ("_sink" if sinks else "")
        + ("_cg" if fixed else "")
    )


@functools.cache
def get_compiled_swaps(
    D: int,
    g: int,
    page: int,
    n_pad: int,
    ragged: bool = False,
    cap: int = 0,
    pdl: bool = False,
    *,
    mask_mode: str = MASK_CAUSAL,
    sinks: bool = False,
    fixed: bool = False,
    gather: bool = False,
):
    """``gather``: the gather body (gather warps copy V and part of K through the page table beside the K boxes), part of
    its name. ``fixed``: the kernel of a fixed launch (``engine.FixedLaunch``: the unit count and the walking CTAs read from the counts
    table), part of its name. ``sinks``: the kernel of the class's sink member, part of its name. ``cap``: the shared-memory capacity the ring is sized for (the execution device's; the current device's when 0): part of
    the kernel's identity in this process's cache and on disk; ``pdl``: launched as a programmatic dependent (its load warp waits
    for the preceding grid before the first TMA). ``mask_mode`` (keyword-only): what a row sees, a compile-time constant -- one of the two
    modes this body implements (``operands.SWAPS_MASK_MODES``; ``_nc`` names the non-causal object, the causal body is
    unchanged)."""
    from .operands import arch_smem_cap

    cap = cap or arch_smem_cap()
    name = kernel_name(
        D,
        g,
        page,
        n_pad,
        ragged,
        cap,
        pdl,
        mask_mode=mask_mode,
        sinks=sinks,
        fixed=fixed,
        gather=gather,
    )

    def compile_fn():
        bf16, f32, i32 = cutlass.BFloat16, cutlass.Float32, cutlass.Int32
        s_hq, s_tq, s_npages, s_nunits, s_hkv = (cute.sym_int(32) for _ in range(5))
        s_ws = (
            cute.sym_int64()
        )  # fp32 elements of the workspace: beyond 2^31 on large batches
        s_nidx = cute.sym_int(32)
        q_fake = cute.runtime.make_fake_tensor(
            bf16,
            (D, s_hq, s_tq),
            (1, cute.sym_int64(divisibility=8), cute.sym_int64(divisibility=8)),
            assumed_align=16,
        )
        kv_tok = cute.sym_int(32) if ragged else page
        k_fake = cute.runtime.make_fake_tensor(
            bf16,
            (D, kv_tok, s_hkv, s_npages),
            (
                1,
                cute.sym_int64(divisibility=8),
                cute.sym_int64(divisibility=8),
                cute.sym_int64(divisibility=8),
            ),
            assumed_align=16,
        )
        v_fake = cute.runtime.make_fake_tensor(
            bf16,
            (D, kv_tok, s_hkv, s_npages),
            (
                1,
                cute.sym_int64(divisibility=8),
                cute.sym_int64(divisibility=8),
                cute.sym_int64(divisibility=8),
            ),
            assumed_align=16,
        )
        o_fake = cute.runtime.make_fake_tensor(
            bf16,
            (cute.sym_int(32), D),
            (cute.sym_int64(divisibility=8), 1),
            assumed_align=16,
        )
        lse_fake = cute.runtime.make_fake_tensor(
            f32, (cute.sym_int(32),), (1,), assumed_align=4
        )
        sink_fake = cute.runtime.make_fake_tensor(
            f32, (cute.sym_int(32),), (1,), assumed_align=4
        )
        ws_fake = cute.runtime.make_fake_tensor(f32, (s_ws,), (1,), assumed_align=16)
        groups_fake = cute.runtime.make_fake_tensor(
            i32, (cute.sym_int(32), GROUP_FIELDS), (GROUP_FIELDS, 1), assumed_align=4
        )
        counters_fake = cute.runtime.make_fake_tensor(
            i32, (cute.sym_int(32),), (1,), assumed_align=4
        )
        desc_fake = cute.runtime.make_fake_tensor(
            i32, (s_nunits, 16), (16, 1), assumed_align=16
        )
        indices_fake = cute.runtime.make_fake_tensor(
            i32, (s_nidx,), (1,), assumed_align=4
        )
        counts_fake = cute.runtime.make_fake_tensor(
            i32, (cute.sym_int(32),), (1,), assumed_align=4
        )
        stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        k = SwapsKernel(
            D,
            g,
            page,
            n_pad,
            ragged,
            cap,
            pdl,
            mask_mode=mask_mode,
            sinks=sinks,
            fixed=fixed,
            gather=gather,
        )
        return cute.compile(
            k,
            q_fake,
            k_fake,
            v_fake,
            o_fake,
            lse_fake,
            sink_fake,
            ws_fake,
            groups_fake,
            counters_fake,
            desc_fake,
            indices_fake,
            cutlass.Float32(1.0),
            cutlass.Float32(-1.0),
            cutlass.Int32(-1),
            cutlass.Int32(1),
            counts_fake,
            cutlass.Int32(1),
            cutlass.Int32(0),
            stream_fake,
            options="--enable-tvm-ffi",
        )

    return jit.build_and_load(MODULE, name, compile_fn)
