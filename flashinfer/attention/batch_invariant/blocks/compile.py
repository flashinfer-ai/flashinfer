# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Compile wrapper for the attention kernel: one TVM-FFI object per static tuple ``(D, g, page,
kv_slots, n_wg, q2, ragged, hw_rowmax, cap, kv_fmt, v_sf_swizzled, mask_mode)`` with dynamic shapes, strides, page table, work units and
scales; cache module ``batch_invariant_attention``.
``cap`` is the shared-memory capacity the smem plan is sized for (the execution device's): part of the kernel's identity, in-process
and on disk, so a kernel compiled for one part is never loaded for another. ``kv_fmt`` ``"bf16"`` is the bf16 class's kernel;
``"e4m3"`` / ``"e5m2"`` the fp8-KV kernels, whose K / V operands are the fp8 caches viewed as bytes (``(D, page, Hkv, num_pages)``
uint8, 16-byte-aligned strides) and which take the value scale ``vs``; ``"nvfp4"`` the NVFP4-KV kernel (packed ``(D / 2, ...)``
bytes with the ``(D / 16, ...)`` block scales; ``v_sf_swizzled`` selects the address the V block scales are read at, the linear
layout or the 4-token swizzle of a paged cache); ``"e4m3th"`` / ``"e5m2th"`` the token-head-scale kernels, which take the fp8
byte caches and two binary32 scale tensors ``(page, Hkv, num_pages)`` of any strides.

Operand views the kernel expects (all built by ``engine.py`` from the FlashInfer-shaped tensors):
Q as ``(D, Hq, total_q)`` (strides ``(1, D, Hq*D)`` for a packed ``(total_q, Hq, D)`` tensor), K and V as
``(D, page, Hkv, num_pages)`` (NHD or HND pools: runtime strides), O as ``(total_q * Hq, D)``, the fp32 LSE as
``(total_q * Hq,)`` (written under a nonzero ``lse_mode``: 1 base 2, 2 base e; any one-element tensor otherwise), the fp32
sinks as ``(Hq,)`` (read by a kernel compiled with ``sinks``; any one-element tensor otherwise), the fp32
workspace flat, the fp32 per-CTA ``O_m`` scratch flat (``grid x 128 x D`` at D = 256, one element otherwise), the int32 split-group table ``(num_groups, GROUP_FIELDS)`` and the per-group arrival
counters (the in-kernel chunk fold), the int32 descriptor table ``(num_units, 16)``, ``kv_indptr`` and ``kv_indices``, and the
int32 counts table (``plan.COUNT_FIELDS``), which a kernel compiled for a fixed launch (``fixed``, part of the kernel's name) reads
at entry for the unit count and the number of CTAs that walk the units; the other kernels take the unit count as an argument and
never read the table (any int32 tensor). Under a
mask mode whose keys are data (``plan.keys_are_data``) the kernel has no sink member and takes, in the sinks' place, the int32
table ``(rows, 16)`` that holds the requests' row-visibility blocks, a unit's block ``plan.F_VIS`` table rows from its start: the
descriptor table itself, which an eager plan continues with the blocks (``engine.plan_attention``), or a fixed launch's key table
(``engine.FixedLaunch``).
"""

from __future__ import annotations

import functools

import cutlass
import cutlass.cute as cute

from ....batch_invariant import jit
from ..plan import GROUP_FIELDS, MASK_SUFFIX, keys_are_data
from ..spec import MASK_CAUSAL, TH_KV_FMTS, check_mask_mode
from .kernel import AttentionKernel
from .operands import run_pages, split_pages

MODULE = "batch_invariant_attention"


def kernel_name(
    D: int,
    g: int,
    page: int,
    kv_slots: int,
    n_wg: int = 1,
    q2: bool = False,
    ragged: bool = False,
    hw_rowmax: bool = False,
    cap: int = 0,
    *,
    kv_fmt: str = "bf16",
    v_sf_swizzled: bool = False,
    mask_mode: str = MASK_CAUSAL,
    sinks: bool = False,
    fixed: bool = False,
) -> str:
    return jit.sanitize_symbol_name(
        f"attn_d{D}_g{g}_p{page}_s{kv_slots}_w{n_wg}"
        + ("_q2" if q2 else "")
        + ("_rg" if ragged else "")
        + ("_sp" if split_pages(page, ragged) and kv_fmt == "bf16" else "")
        + ("r" if run_pages(page, ragged) and kv_fmt == "bf16" else "")
        + ("_hwm" if hw_rowmax else "")
        + (f"_c{cap >> 10}" if cap else "")
        + ("" if kv_fmt == "bf16" else f"_kv{kv_fmt}")
        + ("_vsfswz" if v_sf_swizzled else "")
        + MASK_SUFFIX[check_mask_mode(mask_mode)]
        + ("_sink" if sinks else "")
        + ("_cg" if fixed else "")
    )


@functools.cache
def get_compiled_attention(
    D: int,
    g: int,
    page: int,
    kv_slots: int,
    n_wg: int = 1,
    q2: bool = False,
    ragged: bool = False,
    hw_rowmax: bool = False,
    cap: int = 0,
    *,
    kv_fmt: str = "bf16",
    v_sf_swizzled: bool = False,
    mask_mode: str = MASK_CAUSAL,
    sinks: bool = False,
    fixed: bool = False,
):
    """``hw_rowmax``: the softmax's row maximum from the TMEM load (``engine.hw_row_max_enabled``); part of the kernel's name.
    ``cap``: the shared-memory capacity the smem plan is checked against (the execution device's; the current device's when 0).
    ``kv_fmt``, ``v_sf_swizzled`` (keyword-only): the cache format (``spec.KV_FMTS``) and, for NVFP4, the V block scales read
    in the 4-token swizzle (``convert.sf_swizzle_coord``); parts of the kernel's name (``_kv<fmt>``, ``_vsfswz``, before the mode).
    ``mask_mode`` (keyword-only): what a row sees (``spec.MASK_MODES``), a compile-time constant of the body -- one object per
    mode (``plan.MASK_SUFFIX``); the causal mode's objects keep their names and their code. A mode whose keys are data
    (``plan.keys_are_data``) exists for the bf16 cache only.
    ``sinks``: the kernel of the class's sink member (the sink step where a row is completed); part of the
    kernel's name (``_sink``, after the mode).
    ``fixed``: the kernel of a fixed launch (``engine.FixedLaunch``: the unit count and the walking CTAs read from the counts
    table); part of the kernel's name (``_cg``, the last suffix)."""
    from .operands import arch_smem_cap

    cap = cap or arch_smem_cap()
    name = kernel_name(
        D,
        g,
        page,
        kv_slots,
        n_wg,
        q2,
        ragged,
        hw_rowmax,
        cap,
        kv_fmt=kv_fmt,
        v_sf_swizzled=v_sf_swizzled,
        mask_mode=mask_mode,
        sinks=sinks,
        fixed=fixed,
    )

    def compile_fn():
        bf16, f32, i32 = cutlass.BFloat16, cutlass.Float32, cutlass.Int32
        lowbit = kv_fmt != "bf16"
        fp4 = kv_fmt == "nvfp4"
        th = kv_fmt in TH_KV_FMTS
        kv_dtype = cutlass.Uint8 if lowbit else bf16
        kv_div = (
            16 if lowbit else 8
        )  # outer strides: 16-byte multiples in either element size
        kv_d = (
            D // 2 if fp4 else D
        )  # the cache row: D bf16 or fp8 elements, or D / 2 packed bytes
        s_hq, s_tq, s_npages, s_nunits, s_hkv = (cute.sym_int(32) for _ in range(5))
        s_ws = (
            cute.sym_int64()
        )  # fp32 elements of the workspace: beyond 2^31 on large batches
        s_nb1, s_nidx = cute.sym_int(32), cute.sym_int(32)
        q_fake = cute.runtime.make_fake_tensor(
            bf16,
            (D, s_hq, s_tq),
            (1, cute.sym_int64(divisibility=8), cute.sym_int64(divisibility=8)),
            assumed_align=16,
        )
        kv_tok = (
            cute.sym_int(32) if ragged else page
        )  # the ragged pool: one page of total_kv (dynamic) tokens
        k_fake = cute.runtime.make_fake_tensor(
            kv_dtype,
            (kv_d, kv_tok, s_hkv, s_npages),
            (
                1,
                cute.sym_int64(divisibility=kv_div),
                cute.sym_int64(divisibility=kv_div),
                cute.sym_int64(divisibility=kv_div),
            ),
            assumed_align=16,
        )
        v_fake = cute.runtime.make_fake_tensor(
            kv_dtype,
            (kv_d, kv_tok, s_hkv, s_npages),
            (
                1,
                cute.sym_int64(divisibility=kv_div),
                cute.sym_int64(divisibility=kv_div),
                cute.sym_int64(divisibility=kv_div),
            ),
            assumed_align=16,
        )
        if fp4:
            # the NVFP4 block scales: one byte per 16 elements, the cache's geometry, byte loads (no stride constraint)
            ksf_fake = cute.runtime.make_fake_tensor(
                cutlass.Uint8,
                (D // 16, kv_tok, s_hkv, s_npages),
                (1, cute.sym_int64(), cute.sym_int64(), cute.sym_int64()),
                assumed_align=1,
            )
            vsf_fake = cute.runtime.make_fake_tensor(
                cutlass.Uint8,
                (D // 16, kv_tok, s_hkv, s_npages),
                (1, cute.sym_int64(), cute.sym_int64(), cute.sym_int64()),
                assumed_align=1,
            )
        elif th:
            # the per-(token, head) scales: one binary32 per key and KV head in the cache's geometry minus the head dim, with
            # the scale tensor's own strides (a view into a wider slot tensor is addressed as it is)
            ksf_fake = cute.runtime.make_fake_tensor(
                f32,
                (kv_tok, s_hkv, s_npages),
                (cute.sym_int64(), cute.sym_int64(), cute.sym_int64()),
                assumed_align=4,
            )
            vsf_fake = cute.runtime.make_fake_tensor(
                f32,
                (kv_tok, s_hkv, s_npages),
                (cute.sym_int64(), cute.sym_int64(), cute.sym_int64()),
                assumed_align=4,
            )
        else:
            ksf_fake = cute.runtime.make_fake_tensor(
                cutlass.Uint8, (cute.sym_int(32),), (1,), assumed_align=1
            )
            vsf_fake = cute.runtime.make_fake_tensor(
                cutlass.Uint8, (cute.sym_int(32),), (1,), assumed_align=1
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
        if keys_are_data(mask_mode):
            # these classes have no sink member: the operand is their row-visibility table (``plan.F_VIS``)
            sink_fake = cute.runtime.make_fake_tensor(
                i32, (cute.sym_int(32), 16), (16, 1), assumed_align=16
            )
        ws_fake = cute.runtime.make_fake_tensor(f32, (s_ws,), (1,), assumed_align=16)
        scratch_fake = cute.runtime.make_fake_tensor(
            f32, (cute.sym_int(32),), (1,), assumed_align=16
        )
        groups_fake = cute.runtime.make_fake_tensor(
            i32, (cute.sym_int(32), GROUP_FIELDS), (GROUP_FIELDS, 1), assumed_align=4
        )
        counters_fake = cute.runtime.make_fake_tensor(
            i32, (cute.sym_int(32),), (1,), assumed_align=4
        )
        desc_fake = cute.runtime.make_fake_tensor(
            i32, (s_nunits, 16), (16, 1), assumed_align=16
        )
        indptr_fake = cute.runtime.make_fake_tensor(
            i32, (s_nb1,), (1,), assumed_align=4
        )
        indices_fake = cute.runtime.make_fake_tensor(
            i32, (s_nidx,), (1,), assumed_align=4
        )
        counts_fake = cute.runtime.make_fake_tensor(
            i32, (cute.sym_int(32),), (1,), assumed_align=4
        )
        stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        k = AttentionKernel(
            D,
            g,
            page,
            kv_slots,
            n_wg,
            q2,
            ragged,
            hw_rowmax,
            cap,
            kv_fmt=kv_fmt,
            v_sf_swizzled=v_sf_swizzled,
            mask_mode=mask_mode,
            sinks=sinks,
            fixed=fixed,
        )
        return cute.compile(
            k,
            q_fake,
            k_fake,
            v_fake,
            ksf_fake,
            vsf_fake,
            o_fake,
            lse_fake,
            sink_fake,
            ws_fake,
            scratch_fake,
            groups_fake,
            counters_fake,
            desc_fake,
            indptr_fake,
            indices_fake,
            cutlass.Float32(1.0),
            cutlass.Float32(-1.0),
            cutlass.Float32(1.0),
            cutlass.Int32(-1),
            cutlass.Int32(1),
            counts_fake,
            cutlass.Int32(1),
            cutlass.Int32(0),
            stream_fake,
            options="--enable-tvm-ffi",
        )

    return jit.build_and_load(MODULE, name, compile_fn)
