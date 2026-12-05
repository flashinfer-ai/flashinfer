# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The two class dimensions of the batch-invariant attention kernels together: the KV cache format (``kv_fmt``) and the mask
mode (``mask_mode``). Both are keyword-only at every kernel-facing signature and both are in a kernel's name, the format
before the mode. The modes whose keys are data (custom masks, bidirectional ranges) are bf16-KV classes: with a low-bit
cache they raise the typed error -- at the receipts, at the engine's planner and at the wrappers, eagerly and under
``use_cuda_graph=True`` -- and nothing falls back.
"""

import importlib.util
import inspect
import itertools
import os

import pytest
import torch

import flashinfer
from flashinfer import batch_invariant as bi
from flashinfer.attention.batch_invariant import spec
from flashinfer.attention.batch_invariant.wrappers import ATTENTION_ARCHS

_base_spec = importlib.util.spec_from_file_location(
    "_bi_attention_base",
    os.path.join(os.path.dirname(__file__), "test_batch_invariant_attention.py"),
)
assert _base_spec is not None and _base_spec.loader is not None
_base = importlib.util.module_from_spec(_base_spec)
_base_spec.loader.exec_module(_base)
Problem, workspace = _base.Problem, _base.workspace

needs_device = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not bi.is_supported_device(torch.device("cuda"), ATTENTION_ARCHS),
    reason="needs a CUDA device of SM100 / SM103 / SM107 with the CuTe DSL",
)

MODE_SUFFIX = {"causal": "", "non_causal": "_nc", "key_ranges": "_br", "key_set": "_mk"}
DATA_MODES = ("key_ranges", "key_set")
LOWBIT_FMTS = tuple(f for f in spec.KV_FMTS if f != "bf16")
PAGED = "BatchPrefillWithPagedKVCacheWrapper"
RAGGED = "BatchPrefillWithRaggedKVCacheWrapper"
# (kv_data_type, use_token_head_sf) of the five low-bit classes
LOWBIT_PLANS = (
    (torch.float8_e4m3fn, False),
    (torch.float8_e5m2, False),
    (torch.uint8, False),
    (torch.float8_e4m3fn, True),
    (torch.float8_e5m2, True),
)


def test_cache_format_and_mask_mode_are_keyword_only():
    """``kv_fmt`` / ``v_sf_swizzled`` (the fixup's ``scaled``) and ``mask_mode`` are keyword-only wherever a kernel is named,
    compiled, built or planned: a positional use raises instead of selecting another class's kernel."""
    pytest.importorskip("cutlass")
    from flashinfer.attention.batch_invariant import engine, fixup
    from flashinfer.attention.batch_invariant.blocks import compile as row
    from flashinfer.attention.batch_invariant.blocks import kernel as row_kernel
    from flashinfer.attention.batch_invariant.blocks import operands as row_operands

    kw_only = inspect.Parameter.KEYWORD_ONLY
    for fn, names in (
        (row.kernel_name, ("kv_fmt", "v_sf_swizzled", "mask_mode", "sinks", "fixed")),
        (
            row.get_compiled_attention.__wrapped__,
            ("kv_fmt", "v_sf_swizzled", "mask_mode", "sinks", "fixed"),
        ),
        (
            row_kernel.AttentionKernel.__init__,
            ("kv_fmt", "v_sf_swizzled", "mask_mode", "sinks", "fixed"),
        ),
        (row_operands.StaticPlan.__init__, ("kv_fmt", "v_sf_swizzled", "mask_mode")),
        (fixup.kernel_name, ("scaled", "mask_mode", "sinks", "fixed")),
        (fixup.get_fixup.__wrapped__, ("scaled", "mask_mode", "sinks", "fixed")),
        (fixup.SplitKVFixup.__init__, ("scaled", "mask_mode", "sinks", "fixed")),
        (engine.FixedLaunch.__init__, ("kv_fmt", "mask_mode", "key_buffer")),
        (engine.plan_attention, ("kv_fmt", "causal", "key_sets", "ranges", "fixed")),
        (engine.workspace_bytes, ("kv_fmt", "mask_mode", "ranges")),
    ):
        params = inspect.signature(fn).parameters
        for name in names:
            assert params[name].kind is kw_only, (fn, name)
    # positional use: the tenth positional argument of the row body's name, the third of the fixup's
    for extra in (
        ("e4m3",),
        ("e4m3", False),
        ("key_set",),
        ("nvfp4", True, "non_causal"),
    ):
        with pytest.raises(TypeError):
            row.kernel_name(128, 4, 16, 4, 1, False, False, False, 0, *extra)
        with pytest.raises(TypeError):
            row.get_compiled_attention.__wrapped__(
                128, 4, 16, 4, 1, False, False, False, 0, *extra
            )
        with pytest.raises(TypeError):
            row_kernel.AttentionKernel(128, 4, 16, 4, 1, False, False, False, 0, *extra)
        with pytest.raises(TypeError):
            row_operands.StaticPlan(128, 4, 16, 4, 1, False, False, False, 0, *extra)
    for extra in ((True,), ("non_causal",), (True, "key_set")):
        with pytest.raises(TypeError):
            fixup.kernel_name(128, 4, *extra)
        with pytest.raises(TypeError):
            fixup.get_fixup.__wrapped__(128, 4, *extra)
    with pytest.raises(TypeError):
        # the third positional argument of the fixup kernel is its launch attribute, never the class dimension
        fixup.SplitKVFixup(128, 4, True, True)


def test_every_combination_has_its_object_name():
    """The name of every (cache format, V scale layout, mask mode, member, launch) a kernel can be asked for is the bf16 causal
    name followed by its suffixes in one order: format, layout, mode, sink, fixed launch. The bf16 names and the low-bit names
    of the causal and the non-causal mode are those the two dimensions had on their own."""
    pytest.importorskip("cutlass")
    from flashinfer.attention.batch_invariant import fixup
    from flashinfer.attention.batch_invariant.blocks.compile import kernel_name

    base = kernel_name(128, 4, 16, 4)
    assert base == "attn_d128_g4_p16_s4_w1"
    seen = set()
    for fmt, swz, mode, sinks, fixed in itertools.product(
        spec.KV_FMTS, (False, True), spec.MASK_MODES, (False, True), (False, True)
    ):
        if swz and fmt != "nvfp4":
            continue
        name = kernel_name(
            128,
            4,
            16,
            4,
            kv_fmt=fmt,
            v_sf_swizzled=swz,
            mask_mode=mode,
            sinks=sinks,
            fixed=fixed,
        )
        assert name == (
            base
            + ("" if fmt == "bf16" else f"_kv{fmt}")
            + ("_vsfswz" if swz else "")
            + MODE_SUFFIX[mode]
            + ("_sink" if sinks else "")
            + ("_cg" if fixed else "")
        ), (fmt, swz, mode, sinks, fixed)
        seen.add(name)
    assert len(seen) == (len(spec.KV_FMTS) + 1) * len(spec.MASK_MODES) * 4
    fbase = fixup.kernel_name(128, 4)
    fseen = set()
    for scaled, mode, sinks, fixed in itertools.product(
        (False, True), spec.MASK_MODES, (False, True), (False, True)
    ):
        name = fixup.kernel_name(
            128, 4, scaled=scaled, mask_mode=mode, sinks=sinks, fixed=fixed
        )
        assert name == (
            fbase
            + ("_vs" if scaled else "")
            + MODE_SUFFIX[mode]
            + ("_sink" if sinks else "")
            + ("_cg" if fixed else "")
        )
        fseen.add(name)
    assert len(fseen) == 2 * len(spec.MASK_MODES) * 4


def test_low_bit_kernels_of_the_data_modes_are_not_built():
    """A static plan of a mode whose keys are data exists for the bf16 cache alone: the low-bit bodies never read a
    row-visibility block (and their operand list has the scale tensors next to the slot the bf16 body reads it from)."""
    pytest.importorskip("cutlass")
    from flashinfer.attention.batch_invariant.blocks.operands import (
        StaticPlan,
        arch_smem_cap,
    )

    if not torch.cuda.is_available():
        pytest.skip("the static plan is sized for a device's shared memory")
    cap = arch_smem_cap(torch.device("cuda"))
    for fmt in LOWBIT_FMTS:
        for mode in DATA_MODES:
            with pytest.raises(AssertionError):
                StaticPlan(
                    128,
                    4,
                    16,
                    4,
                    1,
                    False,
                    False,
                    False,
                    cap,
                    kv_fmt=fmt,
                    mask_mode=mode,
                )


@pytest.mark.parametrize("D", [64, 128, 256])
def test_receipts_of_the_data_modes_are_bf16_receipts(D):
    """The explicit-key-set class and the ranged class have no low-bit receipt, and their bf16 receipts do not move with the
    cache-format dimension."""
    for fmt in LOWBIT_FMTS:
        for mode in DATA_MODES:
            with pytest.raises(ValueError, match="bf16-KV class"):
                spec.spec_fingerprint(D, kv_fmt=fmt, mask_mode=mode)
            with pytest.raises(ValueError, match="bf16-KV class"):
                spec.lse_fingerprint(D, "log2", mask_mode=mode, kv_fmt=fmt)
    for mode in DATA_MODES:
        assert spec.spec_fingerprint(D, mask_mode=mode) == spec.spec_fingerprint(
            D, kv_fmt="bf16", mask_mode=mode
        )
    for dtype, th in LOWBIT_PLANS:
        for wrapper in (PAGED, RAGGED):
            for member in ({}, {"lse_base": "ln"}):
                with pytest.raises(ValueError, match="bf16-KV class"):
                    bi.fingerprint(
                        wrapper,
                        head_dim=D,
                        custom_mask=True,
                        kv_dtype=dtype,
                        use_token_head_sf=th,
                        **member,
                    )
    assert bi.fingerprint(PAGED, head_dim=D, custom_mask=True) == bi.fingerprint(
        PAGED, head_dim=D, custom_mask=True, kv_dtype=torch.bfloat16
    )
    # the low-bit classes keep both position-derived modes
    for dtype, th in LOWBIT_PLANS:
        names = {
            bi.fingerprint(
                PAGED, head_dim=D, causal=c, kv_dtype=dtype, use_token_head_sf=th
            )
            for c in (True, False)
        }
        assert len(names) == 2


def test_engine_refuses_low_bit_caches_with_key_data():
    """``engine.plan_attention``: a low-bit ``kv_fmt`` with key sets or key ranges raises before a plan is built."""
    from flashinfer.attention.batch_invariant import engine

    qo = torch.tensor([0, 4], dtype=torch.int32)
    kv = torch.tensor([0, 20], dtype=torch.int32)
    last = torch.tensor([1], dtype=torch.int32)
    args = (qo, kv, last, 8, 8, 128, 1)
    mask = torch.ones(4 * 20, dtype=torch.bool)
    key_sets = engine.pack_key_sets([4], [20], mask, None, -1)
    ranges = torch.tensor([[0, 20]] * 4, dtype=torch.int64)
    for fmt in LOWBIT_FMTS:
        with pytest.raises(ValueError, match="bf16-KV classes"):
            engine.plan_attention(
                *args, device="cpu", sm_count=148, kv_fmt=fmt, key_sets=key_sets
            )
        with pytest.raises(ValueError, match="bf16-KV classes"):
            engine.plan_attention(
                *args, device="cpu", sm_count=148, kv_fmt=fmt, ranges=ranges
            )
    with pytest.raises(TypeError):
        # the cache format is not the positional argument after ``ragged``
        engine.plan_attention(*args, -1, None, None, "cpu", 148, False, "e4m3")


def _masked_problem(seed=71):
    pr = Problem([9, 3], [70, 41], 8, 4, 128, 16, seed=seed)
    mask = torch.ones(
        sum(q * k for q, k in zip(pr.q_lens, pr.kv_lens, strict=True)),
        dtype=torch.bool,
        device=pr.device,
    )
    return pr, mask


@needs_device
@pytest.mark.parametrize("dtype,th", LOWBIT_PLANS)
def test_wrappers_refuse_custom_masks_over_low_bit_caches(dtype, th):
    """Paged and ragged prefill: ``plan()`` with a custom mask (flat or packed) and a low-bit cache raises the typed error,
    with and without per-(token, head) scales, and leaves the wrapper's last plan in place; the same cache without a mask and
    the same mask over a bf16 cache plan."""
    E = bi.BatchInvariantUnsupportedError
    pr, mask = _masked_problem()
    kw = dict(q_data_type=torch.bfloat16, kv_data_type=dtype, use_token_head_sf=th)
    paged = (
        pr.qo_indptr,
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        pr.Hq,
        pr.Hkv,
        128,
        16,
    )
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        workspace(pr.device, mb=8), "NHD", batch_invariant=True
    )
    w.plan(*paged, causal=True, **kw)
    planned = w._batch_invariant._planned
    for mask_kw in (
        dict(custom_mask=mask),
        dict(
            packed_custom_mask=_base._packed(_base._random_masks(pr, seed=3), pr.device)
        ),
    ):
        for causal in (True, False):
            with pytest.raises(E, match="custom mask with a"):
                w.plan(*paged, causal=causal, **mask_kw, **kw)
    assert w._batch_invariant._planned is planned
    w.plan(*paged, causal=False, **kw)
    w.plan(
        *paged,
        custom_mask=mask,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
    )
    assert w._batch_invariant._planned.mask_mode == "key_set"
    kv_tok = torch.tensor([0, 70, 111], dtype=torch.int32)
    r = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        workspace(pr.device, mb=8), "NHD", batch_invariant=True
    )
    with pytest.raises(E, match="custom mask with a"):
        r.plan(pr.qo_indptr, kv_tok, pr.Hq, pr.Hkv, 128, custom_mask=mask, **kw)
    r.plan(pr.qo_indptr, kv_tok, pr.Hq, pr.Hkv, 128, causal=True, **kw)


@needs_device
@pytest.mark.parametrize("dtype,th", LOWBIT_PLANS)
def test_graph_mode_masked_wrapper_refuses_low_bit_caches(dtype, th):
    """A ``use_cuda_graph=True`` wrapper built with the mask buffer: a first plan with a low-bit cache raises the typed error
    and builds no fixed launch; the bf16 plan after it is the wrapper's first plan."""
    E = bi.BatchInvariantUnsupportedError
    pr = Problem([1] * 2, [600] * 2, 8, 4, 128, 16, seed=72)
    q_lens, kv_lens = [6, 3], [200, 40]
    masks = _base._slot_masks(q_lens, kv_lens, seed=5)
    gp = _base._GraphPrefillMasked(pr, 16, 1 << 14)
    with pytest.raises(E, match="custom mask with a"):
        gp.plan(q_lens, kv_lens, masks, kv_data_type=dtype, use_token_head_sf=th)
    assert gp.w._batch_invariant._fixed is None
    gp.check(q_lens, kv_lens, masks)
    # the launch is frozen as a bf16 key_set launch: a low-bit replan is refused and the replay is the last plan's
    good = _base.bits(gp.out).clone()
    with pytest.raises(E):
        gp.plan(q_lens, kv_lens, masks, kv_data_type=dtype, use_token_head_sf=th)
    gp.launch()
    torch.cuda.synchronize()
    assert torch.equal(_base.bits(gp.out), good)


@needs_device
def test_ranges_wrapper_refuses_low_bit_caches():
    """The ranges wrapper: a low-bit cache is refused where the wrapper takes its dtypes (the constructor), and the delegate's
    ``plan()`` refuses it too, with and without per-(token, head) scales."""
    E = bi.BatchInvariantUnsupportedError
    pr = Problem([8], [200], 8, 4, 128, 16, seed=73)
    ws = workspace(pr.device, mb=8)
    W = flashinfer.BatchPrefillWithCausalBidirectionalRangesWrapper
    for dtype, _ in LOWBIT_PLANS[:3]:
        with pytest.raises(E):
            W(ws, batch_invariant=True, kv_data_type=dtype)
    w = W(ws, batch_invariant=True)
    w.plan(
        pr.qo_indptr, pr.kv_indptr, pr.kv_indices, pr.kv_last, pr.Hq, pr.Hkv, 128, 16
    )
    delegate = w._batch_invariant
    for dtype, th in LOWBIT_PLANS:
        with pytest.raises(E, match="bidirectional ranges with a"):
            delegate.plan(
                qo_indptr=pr.qo_indptr,
                kv_indptr=pr.kv_indptr,
                kv_indices=pr.kv_indices,
                kv_last_page_len=pr.kv_last,
                num_qo_heads=pr.Hq,
                num_kv_heads=pr.Hkv,
                head_dim_qk=128,
                head_dim_vo=128,
                page_size=16,
                causal=False,
                window_left=-1,
                logits_soft_cap=None,
                pos_encoding_mode="NONE",
                q_data_type=torch.bfloat16,
                kv_data_type=dtype,
                o_data_type=torch.bfloat16,
                sm_scale=None,
                use_token_head_sf=th,
            )
    # the bf16 plan is untouched by the refusals, and the scale arguments of run() stay unit-only
    ranges = torch.full((8, 2), -1, dtype=torch.int32, device=pr.device)
    out = w.run(pr.q, pr.cache("NHD"), ranges)
    assert out.shape == pr.q.shape
    with pytest.raises(E):
        w.run(pr.q, pr.cache("NHD"), ranges, k_scale=0.5)
