# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks of the facts KERNELS.md states. Nothing here compiles or launches a kernel; it must pass with
CUDA_VISIBLE_DEVICES="". Each test names the KERNELS.md section it pins. Facts only a compile shows (exact SMEM total,
registers, SASS) are listed in KERNELS.md section 9 instead."""

from __future__ import annotations

import inspect
import math
import re

import pytest
import torch

cutlass = pytest.importorskip("cutlass")

from flashinfer.gdp_conv_replay_kernels import (
    conv,
    conv_math,
    dispatch,
    fused,
    gdp,
    gdp_stages,
    host,
    op,
)  # noqa: E402
from flashinfer.gdp_conv_replay_kernels.fused import FusedConvGdpKernel  # noqa: E402
from flashinfer.gdp_conv_replay_kernels.gdp import GdpReplayKernel  # noqa: E402
from flashinfer.gdp_conv_replay_kernels.gdp_stages import GdpStages  # noqa: E402


# ---- Section 1: what runs / per-call buffers ---------------------------------------------------------------------
def test_s1_block_size_and_launch():
    # S1 / S4: both GDP kernels launch 192-thread CTAs with min_blocks_per_mp 4.
    # (Both __call__ methods delegate to _launch, which the FP8 entry points Fp8GdpEntry / Fp8FusedEntry share.)
    for src in (
        inspect.getsource(GdpReplayKernel._launch),
        inspect.getsource(FusedConvGdpKernel._launch),
    ):
        assert "block=(192, 1, 1)" in src
        assert "min_blocks_per_mp=self.min_blocks" in src
    assert (
        inspect.signature(GdpReplayKernel.__init__).parameters["min_blocks"].default
        == 4
    )
    assert (
        inspect.signature(FusedConvGdpKernel.__init__).parameters["min_blocks"].default
        == 4
    )


def test_s1_cpu_dispatch_is_b200_portfolio(monkeypatch):
    # S1: without a CUDA device the dispatch uses the sm_100 (B200) tables. CUDA is hidden here, so the result does not
    # depend on the GPU the suite runs on.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert dispatch.device_arch(None) == "sm_100"
    plan = dispatch.select_kernels(8, 64, 80, None)
    assert plan.fused and dict(plan.knobs) == next(
        dict(k)
        for lo, hi, k in dispatch.fused_knobs("sm_100", 8, 80)
        if lo <= 64 * 80 <= hi
    )
    plan = dispatch.select_kernels(8, 64, 80, None, fused=False)
    assert not plan.fused and plan.knobs == ()


# ---- Section 2: global buffers, history sizes, conv-state ring -----------------------------------------------------
@pytest.mark.parametrize("tokens", range(1, 9))
def test_s2_hist_slots(tokens):
    # S2 history-size table: banked two banks of 8 + T, canonical 8 + 2T.
    assert op.hist_slots(tokens, "banked") == 8 + tokens
    assert op.hist_slots(tokens, "canonical") == 8 + 2 * tokens


def test_s2_hist_slot_examples_and_default():
    # S2: T1 / T4 / T8 = 9 / 12 / 16 per bank banked, 10 / 16 / 24 canonical; banked is the default layout.
    assert [op.hist_slots(t, "banked") for t in (1, 4, 8)] == [9, 12, 16]
    assert [op.hist_slots(t, "canonical") for t in (1, 4, 8)] == [10, 16, 24]
    assert op.DEFAULT_HIST_LAYOUT == "banked" and set(op.HIST_LAYOUTS) == {
        "banked",
        "canonical",
    }


def test_s2_base_modulus():
    # S2: M = R_c (banked), lcm(R, R_c) (canonical).
    assert op.ring_start_modulus(32, 12, "banked") == 12
    assert op.ring_start_modulus(24, 12, "canonical") == 24
    assert op.ring_start_modulus(16, 12, "canonical") == math.lcm(16, 12) == 48


def test_s2_conv_state_rows_and_position():
    # S2: tuned R_c 4 / 8 / 12; conv position offset 3; R_c >= T + 2.
    assert dispatch.CONV_STATE_ROWS == {
        1: 4,
        2: 4,
        3: 8,
        4: 8,
        5: 8,
        6: 8,
        7: 12,
        8: 12,
    }
    assert all(op.conv_state_rows(t) >= t + 2 for t in range(1, 9))
    assert conv_math.CONV_POS_OFFSET == 3 == conv_math.WIDTH - 1


def test_s2_head_dims():
    # Intro / S2: K / Q 128, V 64, NU 3, 704 conv channels per head.
    assert (conv_math.DK, conv_math.DV, conv_math.NU, conv_math.WIDTH) == (
        128,
        64,
        3,
        4,
    )
    assert conv_math.C_HEAD == 704


# ---- Section 3: separate conv -----------------------------------------------------------------------------------
def test_s3_conv_thread_map():
    # S3 thread-map table: vec 8 -> 96 threads, vec 4 -> 192.
    assert conv.RingConvKernel.threads_for(8) == 96
    assert conv.RingConvKernel.threads_for(4) == 192
    for vec, lanes, norm, v, spare in ((8, 16, 64, 24, 8), (4, 32, 128, 48, 16)):
        assert conv_math.DK // vec == lanes and 4 * lanes == norm
        assert conv_math.NU * conv_math.DV // vec == v
        assert conv.RingConvKernel.threads_for(vec) - norm - v == spare


def test_s3_conv_host_policy():
    # S3: 4 channels per thread up to 640 items, l2_prefetch_ahead 0 up to 4096 items, else 2 x SMs; chain group 2.
    assert (conv.SMALL_ITEMS, conv.PREFETCH_MIN_ITEMS, conv.LOOKAHEAD_PER_SM) == (
        640,
        4096,
        2,
    )
    cfg = conv.resolve_config(640, None)
    assert cfg == dict(channels_per_thread=4, token_chain_group=2, l2_prefetch_ahead=0)
    assert conv.resolve_config(641, None)["channels_per_thread"] == 8
    assert conv.resolve_config(4096, None)["l2_prefetch_ahead"] == 0


def test_s3_conv_options():
    # S3: the codegen options and the smem staging size (3 + T) x 1408 B (15,488 B at T8); vector gate prep: 2 heads
    # per thread.
    assert (
        frozenset(
            {
                "hoisted_path",
                "incremental_row_addr",
                "unsigned_ring_mod",
                "state_rows_from_window",
            }
        )
        == conv.CODEGEN_OPTIONS
    )
    assert conv.GATE_PREP_HEADS == 2
    kernel = conv.RingConvKernel(8, 32, input_staging="smem", conv_rows=12)
    assert kernel.smem_bytes == (3 + 8) * 1408 == 15488
    assert conv.RingConvKernel(8, 32, conv_rows=12).smem_bytes == 0


# ---- Section 4: GDP stages ----------------------------------------------------------------------------------------
def test_s4_named_barrier_ids():
    # S4.3 named-barrier table: ids 1, 2, 4, 5, 6, 7 (+1), 9, 11, 12, 13, 14 (+1); 10 float8_e4m3fn only; 3 unused.
    ids = {
        name: value
        for name, value in vars(gdp_stages).items()
        if name.startswith("NBAR_")
    }
    assert ids == dict(
        NBAR_SX_READY=1,
        NBAR_RETIRE=2,
        NBAR_INVERSE_READY=4,
        NBAR_D_READY=5,
        NBAR_TABLES_TO_MATH=6,
        NBAR_STORE_READY_W0=7,
        NBAR_STAGING_DONE=9,
        NBAR_TABLES_TO_W0=11,
        NBAR_GRAM_C_FREE=12,
        NBAR_FOLD0_FREE=13,
        NBAR_STORE_READY_W1=14,
        NBAR_U_AMAX=10,
    )
    used = (
        {0}
        | set(ids.values())
        | {ids["NBAR_STORE_READY_W0"] + 1, ids["NBAR_STORE_READY_W1"] + 1}
    )
    assert set(range(16)) - used == {3}


def test_s4_named_barrier_thread_counts():
    # S4.3: thread counts per barrier (192 retire / staging, 128 math tables, 64 gram_c_free, 160 the others).
    src = inspect.getsource(gdp_stages)
    counts = {}
    for name, n in re.findall(
        r"named_barrier_(?:arrive|sync)\((NBAR_\w+)(?: \+ \w+)?, (\d+)\)", src
    ):
        counts.setdefault(name, set()).add(int(n))
    assert counts == dict(
        NBAR_SX_READY={160},
        NBAR_RETIRE={192},
        NBAR_INVERSE_READY={160},
        NBAR_D_READY={160},
        NBAR_TABLES_TO_MATH={128},
        NBAR_STORE_READY_W0={160},
        NBAR_STAGING_DONE={192},
        NBAR_TABLES_TO_W0={64, 160},
        NBAR_GRAM_C_FREE={64},
        NBAR_FOLD0_FREE={160},
        NBAR_STORE_READY_W1={160},
        NBAR_U_AMAX={128},
    )


def test_s4_mbarrier_counts():
    # S4.3 mbarrier table: arrival counts as _init_barriers sets them; 24 item mbarriers + clc_mbar in _smem_plan.
    src = inspect.getsource(GdpStages._init_barriers)
    inits = dict(
        re.findall(r'mbarrier_init\(smem_plan\["(\w+)"\](?:\[\d\])?, ([^)]+)\)', src)
    )
    # float8_e4m3fn balance options widen gram_a_ready's count (65 / 66 / 33 / 34); 1 for 16-bit states.
    assert re.search(r'mbarrier_init\(smem_plan\["gram_a_ready"\],\s+\(66 if', src)
    inits["gram_a_ready"] = "1"
    assert inits["x_full"] == "x_full_arrivals"
    expected = dict(
        state_full="1",
        r_done="1",
        fold_done="1",
        u_full="32",
        old_k_ready="32",
        gram_done="1",
        gram_a_ready="1",
        staging_done="192",
        gram_c_free="32",
        inverse_ready="32",
        h_done="1",
        store_ready="128",
        fold_free="128",
        d_ready="128",
        item_retire="192",
        state_ready="128",
        clc_mbar="1",
        gate_tables_ready="32 if self.smem_conv else 128",
        u_retired="32 if self.smem_conv else 128",
    )
    for name, count in expected.items():
        assert inits[name] == count, name
    plan = inspect.getsource(GdpStages._smem_plan)
    pairs = len(
        re.findall(r"\[smem\.allocate_array\(Int64, 1\) for _ in range\(2\)\]", plan)
    )
    singles = len(re.findall(r"= smem\.allocate_array\(Int64, 1\)", plan))
    assert (pairs, singles) == (5, 15)  # 2 x 5 + 14 item mbarriers, + clc_mbar
    # The fused kernel's extra mbarriers (S4.3, S6): v_full 32 arrivals, weights_full 1.
    mw = inspect.getsource(FusedConvGdpKernel.kernel)
    assert "mbarrier_init(weights_full, 1)" in mw and "mbarrier_init(v_full, 32)" in mw


def test_s4_smem_plan_layouts():
    # S4.1 SMEM table: the buffer shapes behind the byte sizes.
    plan = inspect.getsource(GdpStages._smem_plan)
    assert (
        "make_layout((64, (64, 2)), stride=(64, (1, 4096)))" in plan
    )  # SS / SKT: 64 x 128 FP16 = 16 KB
    assert (
        "make_layout((32, (64, 2)), stride=(64, (1, 2048)))" in plan
    )  # SX: 32 x 128 FP16 = 8 KB
    assert "make_layout((32, 64), stride=(64, 1))" in plan  # SC: 32 x 64 FP16 = 4 KB
    assert "make_layout(48 * 64)" in plan  # UW: 48 x 64 FP16 = 6 KB
    assert "make_layout((32, 24), stride=(24, 1))" in plan  # sPanel: 1,536 B
    assert "make_layout((8, 2), stride=(1, 8))" in plan  # mailbox 8 words x 2 buffers
    assert "make_layout((8, (8, 2)), stride=(8, (1, 72)))" in plan  # sDecay: 136 words
    assert "allocate_tensor(Float32, cute.make_layout(48)" in plan  # sHistWeight
    mw = inspect.getsource(FusedConvGdpKernel.kernel)
    assert (
        "make_layout((NU * 8, DV), stride=(DV, 1)), byte_alignment=1024" in mw
    )  # sRawV 24 x 64 BF16
    assert "56 KB, 4 per SM" in mw


def test_s4_resident_slots_and_tmem():
    # S4.1 / S4.2 / S4.4: 4 CTAs per SM; 128 TMEM columns per CTA (4 x 128 = 512).
    assert host.SLOTS_PER_SM == 4
    for fn in (GdpReplayKernel.kernel, FusedConvGdpKernel.kernel):
        src = inspect.getsource(fn)
        assert "cute.arch.alloc_tmem(128, tmem_holding_buf)" in src
        assert (
            "cute.arch.dealloc_tmem(cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_holding_buf), 128)"
            in src
        )
    assert host.SLOTS_PER_SM * 128 == 512


@pytest.mark.parametrize(
    "tokens, query_row, gram_sources, panel_targets, drain_cols",
    [
        (1, 8, 16, 16, 16),
        (2, 8, 16, 16, 16),
        (3, 9, 16, 16, 16),
        (4, 12, 16, 16, 16),
        (5, 24, 16, 32, 32),
        (6, 24, 24, 32, 32),
        (7, 24, 24, 32, 32),
        (8, 24, 24, 32, 32),
    ],
)
def test_s4_panel_shape(tokens, query_row, gram_sources, panel_targets, drain_cols):
    # S4.2 panel-shape table (compact panel at T <= 4).
    stages = GdpStages()
    stages.tokens, stages.compact_panel = tokens, tokens <= 4
    assert (
        stages.query_row,
        stages.gram_sources,
        stages.panel_targets,
        stages.drain_cols,
    ) == (query_row, gram_sources, panel_targets, drain_cols)


def test_s4_mailbox_and_roles():
    # S4.4: mailbox_words 0 (separate) / 2 (fused); hist_gram_warp 3 / 2; claim split fused only.
    assert GdpReplayKernel.mailbox_words == 0 and FusedConvGdpKernel.mailbox_words == 2
    assert (
        GdpReplayKernel.hist_gram_warp == 3 and FusedConvGdpKernel.hist_gram_warp == 2
    )
    assert FusedConvGdpKernel.claim_split and not GdpStages.claim_split
    assert FusedConvGdpKernel.smem_conv and not GdpReplayKernel.smem_conv
    assert not FusedConvGdpKernel.small_batch


def _gdp(items, tokens=8, ring=32, slots=592, **kw):
    return GdpReplayKernel(
        ring,
        True,
        tokens=tokens,
        batch_plan=gdp.gdp_batch_plan(items, slots, tokens),
        resident_slots=slots,
        ring_layout="banked",
        **kw,
    )


def test_s4_clc_rule():
    # S4.4: CLC is compiled in only when items exceed the resident slots (never on the small-batch path); the choice is
    # the host's batch plan, B itself is a run-time value.
    assert not _gdp(592)._clc_enabled() and _gdp(593)._clc_enabled()
    small = _gdp(64)
    assert small.small_batch and not small._clc_enabled()
    for items in (1, 592, 593, 1184, 1185, 2000, 10656, 10657, 50000):
        plan = dict(fused.fused_batch_plan(items, 592, 8))
        assert plan["clc"] == (items > 592) and plan["history_before_wait"] == (
            items <= 2 * 592
        )


def test_s4_batch_plan_is_the_only_b_dependence():
    # S4.4: the kernels hold no item count: two launches with the same batch plan build the same kernel (fingerprint).
    a, b = _gdp(1000), _gdp(1100)
    assert dict(gdp.gdp_batch_plan(1000, 592)) == dict(gdp.gdp_batch_plan(1100, 592))
    assert vars(a) == vars(b)
    fa, fb = _fused(8, 32, 12, items=3000), _fused(8, 32, 12, items=5000)
    assert vars(fa) == vars(fb)


def test_s4_fp8_plan_one_request():
    # S4.4, float8_e4m3fn separate GDP: B = 1 is its own plan (one_request: the Q descriptors drop q's B rank); the other
    # small-batch B share one.
    plan = lambda batch: dict(
        gdp.gdp_batch_plan(batch * 80, 592, 2, fp8=dict(heads=80))
    )  # noqa: E731
    assert plan(1)["one_request"] and not plan(2)["one_request"]
    assert plan(1) != plan(2) and plan(2) == plan(7)


# ---- Section 5: separate GDP --------------------------------------------------------------------------------------
def test_s5_separate_gdp_forms():
    # S5: EVICT_FIRST up to 18 waves; short_one_copy above 2 waves; unified staging below T8; compact panel T <= 4.
    assert gdp.EVICT_FIRST_WAVES == 18
    assert GdpReplayKernel.zero_inactive_out
    slots = 592
    above = _gdp(2 * slots + 1, slots=slots)
    at = _gdp(2 * slots, slots=slots)
    assert above.short_one_copy and not at.short_one_copy
    t4 = _gdp(64, tokens=4, ring=24, slots=slots)
    assert (
        t4.unified_staging
        and t4.compact_panel
        and not above.unified_staging
        and not above.compact_panel
    )


# ---- Section 6: fused kernel ---------------------------------------------------------------------------------------
def _fused(tokens, ring, rows, items=5120, **kw):
    plan = fused.fused_batch_plan(items, 592, tokens, kw.get("knobs", ()))
    return FusedConvGdpKernel(
        ring,
        True,
        False,
        batch_plan=plan,
        heads=80,
        x_pitch=61760,
        conv_rows=rows,
        pdl=True,
        resident_slots=592,
        tokens=tokens,
        ring_layout="banked",
        **kw,
    )


def test_s6_fused_knobs_and_defaults():
    # S6: 33 knobs and the defaults the page lists.
    assert len(FusedConvGdpKernel.KNOBS) == 33
    k = FusedConvGdpKernel
    assert (
        k.fused_prewait_history_max_waves,
        k.fused_first_item_early,
        k.fused_conv_engine,
        k.fused_state_evict_first,
    ) == (2, False, "smem_staged", None)
    assert (
        k.fused_kq_conv_pingpong is None and frozenset({5, 6, 7, 8}) == k.KQ_PINGPONG_T
    )
    assert (
        k.fused_kq_conv_unmasked_full_window is None
        and frozenset({3}) == k.KQ_UNMASKED_FULL_WINDOW_OFF_T
    )
    assert k.fused_unified_history_staging is None and k.fused_v_addr == "item_start"
    assert k.fused_kq_conv_tap_major == 1
    others = k.KNOBS - {
        "fused_prewait_history_max_waves",
        "fused_conv_engine",
        "fused_state_evict_first",
        "fused_kq_conv_pingpong",
        "fused_kq_conv_unmasked_full_window",
        "fused_unified_history_staging",
        "fused_v_addr",
        "fused_kq_conv_tap_major",
    }
    cuts = {
        "fused_solve_v_lane",
        "fused_stage_row_limit",
        "fused_gwait_literal",
        "fused_cursor_word",
    }
    assert all(getattr(k, name) is None for name in cuts), cuts
    others -= cuts
    assert all(getattr(k, name) is False for name in others), others
    assert k.column_inverse and k.raw_gates


def test_s6_fused_ptxas_o2():
    # S6: fused_ptxas_o2 compiles with ptxas -O2. The B200 and B300 tables set it in norm-off and norm-on
    # (GATED_NORM_TABLE) knob sets where a 4.8 spill makes -O3 slower than -O2.
    on, off = _fused(7, 30, 12, knobs=(("fused_ptxas_o2", True),)), _fused(7, 30, 12)
    assert on.ptxas_options == "-O2" and off.ptxas_options is None
    assert fused.FusedThenNorm(on, None).ptxas_options == on.ptxas_options

    def setting(arch):
        """{(table, T)} whose rows set fused_ptxas_o2 True."""
        out = {
            ("off", t)
            for t, rows in dispatch.FUSED_KNOBS_BY_ARCH[arch].items()
            if any(k.get("fused_ptxas_o2") for _, _, k in rows)
        }
        out |= {
            ("off", t)
            for t, by_h in dispatch.FUSED_KNOBS_BY_H[arch].items()
            for rows in by_h.values()
            if any(k.get("fused_ptxas_o2") for _, _, k in rows)
        }
        out |= {
            ("off", t)
            for layout in dispatch.FUSED_KNOBS_LAYOUT.values()
            for t, rows in layout.get(arch, {}).items()
            if any(k.get("fused_ptxas_o2") for _, _, k in rows)
        }
        out |= {
            ("on", t)
            for t, by_h in dispatch.GATED_NORM_TABLE[arch].items()
            for tables in by_h.values()
            if any(k.get("fused_ptxas_o2") for _, _, k in tables["knobs"])
        }
        return out | {
            ("on", t)
            for layout in dispatch.GATED_NORM_LAYOUT.values()
            for t, by_h in layout.get(arch, {}).items()
            for tables in by_h.values()
            if any(k.get("fused_ptxas_o2") for _, _, k in tables.get("knobs", ()))
        }

    assert setting("sm_100") == {("off", 7), ("on", 4), ("on", 7)}
    assert setting("sm_103") == {
        ("off", 4),
        ("off", 5),
        ("off", 8),
        ("on", 4),
        ("on", 5),
        ("on", 7),
        ("on", 8),
    }
    # arch -> (T, B, H, norm on) -> the knob, at cells of the timing studies (B200: rows' ends and splits; B300: the
    # ends of knob-set groups)
    cells = {
        "sm_100": {
            (7, 10, 40, False): False,
            (7, 4, 80, False): False,
            (7, 3, 80, False): False,
            (7, 1024, 24, False): False,
            (8, 18, 20, False): False,
            (8, 25, 40, False): False,
            (8, 18, 20, True): False,
            (8, 25, 40, True): False,
            (7, 28, 80, False): False,
            (7, 28, 80, True): False,
            (7, 22, 80, True): False,
            (7, 1, 40, True): False,
            (7, 29, 40, True): True,
            (7, 31, 40, True): False,
            (7, 7, 10, True): False,
            (7, 8, 10, True): False,
            (7, 112, 10, True): True,
            (7, 120, 10, True): False,
            (7, 186, 6, True): True,
            (7, 248, 6, True): False,
            (7, 1024, 24, True): False,
            (5, 11, 80, True): False,
            (5, 18, 40, True): False,
            (5, 19, 40, True): False,
            (5, 26, 40, True): False,
            (4, 94, 6, False): False,
            (4, 57, 10, False): False,
            (4, 94, 6, True): True,
            (4, 64, 10, True): False,
            (7, 13, 6, False): False,
            (7, 81, 20, True): False,
            (5, 33, 10, True): False,
            (5, 10, 80, True): False,
        },
        "sm_103": {
            (7, 30, 20, False): False,
            (8, 20, 24, False): False,
            (8, 1, 10, False): False,
            (8, 40, 10, False): True,
            (7, 10, 40, False): False,
            (7, 11, 40, False): False,
            (4, 30, 40, False): True,
            (4, 128, 40, False): True,
            (4, 232, 20, False): False,
            (4, 94, 6, False): False,
            (5, 54, 6, False): True,
            (5, 16, 20, False): False,
            (7, 4, 6, False): False,
            (6, 3, 80, False): False,
            (4, 193, 24, True): True,
            (7, 5, 40, True): False,
            (7, 6, 40, True): False,
            (7, 28, 80, True): False,
            (7, 30, 80, True): False,
            (7, 1, 80, True): False,
            (8, 8, 80, True): False,
            (8, 7, 40, True): False,
            (8, 25, 20, True): False,
            (8, 21, 24, True): True,
            (8, 24, 24, True): True,
            (8, 25, 24, True): True,
            (8, 25, 24, False): False,
            (8, 27, 24, True): False,
            (8, 21, 30, True): True,
            (8, 22, 30, True): False,
            (5, 54, 6, True): False,
        },
    }
    for arch, arch_cells in cells.items():
        for (tokens, batch, heads, norm), want in arch_cells.items():
            plan = dispatch._select(
                arch, tokens, batch, heads, None, "banked", True if norm else None
            )
            assert (
                plan.fused and bool(dict(plan.knobs).get("fused_ptxas_o2")) == want
            ), (arch, tokens, batch, heads, norm)


def test_s6_fused_per_t_forms():
    # S6: inverse_packed_f32x2 at T8 only; unified staging default T < 8; compact panel T <= 4.
    t8, t4 = _fused(8, 32, 12), _fused(4, 24, 8)
    assert t8.inverse_packed_f32x2 and not t4.inverse_packed_f32x2
    assert not t8.unified_staging and t4.unified_staging
    assert not t8.compact_panel and t4.compact_panel


def test_s6_knob_set_letters():
    # S6 / glossary: the knob-set compositions.
    assert (
        dict(fused_gate_params_with_logits=True, fused_first_item_early=True)
        == dispatch._FUSED_EARLY
    )
    assert (
        dict(dispatch._FUSED_EARLY, fused_prewait_history_max_waves=0)
        == dispatch._FUSED_EARLY_NOHIST
    )
    assert (
        dict(dispatch._FUSED_EARLY_NOHIST, fused_gate_tables_on_math_warp=True)
        == dispatch._FUSED_EARLY_NOHIST_MATHTAB
    )
    assert (
        dict(dispatch._FUSED_EARLY, fused_prewait_history_on_math_warp=True)
        == dispatch._FUSED_EARLY_HISTMATH
    )
    assert dict(fused_inverse_branchless_select=True) == dispatch._FUSED_BRANCHLESS_INV
    assert set(dispatch._FUSED_LATENCY_STACK) == {
        "fused_next_item_tap_l2_prefetch",
        "fused_k_ring_store_after_inverse",
        "fused_v_conv_unmasked_store",
        "fused_u_pad_constant_copy",
        "fused_v_conv_32_lanes",
        "fused_conv_weight_lane_offset",
    }
    assert set(dispatch._FUSED_NOHIST_BRANCHLESS_LATENCY) <= FusedConvGdpKernel.KNOBS


def test_s6_raw_input_tma_bytes():
    # S4.3 / S6: x_full expects 1024 T bytes (raw K + Q), v_full 384 T (raw V), weights_full 4096 (K / Q weights).
    raw = "".join(
        inspect.getsource(getattr(FusedConvGdpKernel, f))
        for f in ("_issue_raw_x", "_issue_raw_kq", "_issue_raw_v")
    )
    assert "mbarrier_arrive_and_expect_tx(x_full, 1024 * T)" in raw
    assert "mbarrier_arrive_and_expect_tx(v_full, NU * DV * T * 2)" in raw
    assert conv_math.NU * conv_math.DV * 2 == 384
    assert "mbarrier_arrive_and_expect_tx(weights_full, 4096)" in inspect.getsource(
        FusedConvGdpKernel._issue_conv_weights
    )
    assert 4 * 128 * conv_math.WIDTH * 2 == 4096


# ---- Section 7: flush ------------------------------------------------------------------------------------------------
def test_s7_flush_defaults():
    # S7: flush_min default 9; P <= 8 + T at step start.
    assert inspect.signature(op.gdp_conv_replay).parameters["flush_min"].default == 9
    assert (
        gdp_stages.min_ring_slots(8, "canonical") == 8 + 8 + 8
    )  # P (<= 16) history + T appends


# ---- Section 8: PDL ------------------------------------------------------------------------------------------------
def test_s8_only_the_conv_triggers_dependents():
    # S8: the conv triggers launch_dependents at entry; the GDP and fused kernels trigger early only with the op's
    # launch_dependents (compile-time GdpStages.launch_dependents, default False; the GDP / fused kernel always does
    # when the standalone gated norm is its dependent), from one site (GdpStages._maybe_launch_dependents).
    assert "griddepcontrol_launch_dependents" in inspect.getsource(
        conv.RingConvKernel.kernel
    )
    assert gdp_stages.GdpStages.launch_dependents is False
    for module in (gdp, fused):
        assert "griddepcontrol_launch_dependents" not in inspect.getsource(module)
    # Two sites: the wave trigger and the float8_e4m3fn pdl_trigger positions (_launch_dependents_at).
    assert inspect.getsource(gdp_stages).count("griddepcontrol_launch_dependents") == 2
    assert "griddepcontrol_launch_dependents()" in inspect.getsource(
        gdp_stages.GdpStages._maybe_launch_dependents
    )


# ---- Section 10: FP8 state ------------------------------------------------------------------------------------------
def test_s10_fp8_norm_off_takes_norm_on_row():
    # S10 (Dispatch): an FP8 norm-off call (gated_norm None) on sm_100 and sm_103 runs the norm-on (gated_norm True)
    # plan of the same call (the bucket's family, fused knob set or separate options; the sm_103 fallback to sm_100's
    # fused plans included) without the norm: no placement, no FP8_NORM_ONLY_OPTIONS, pdl_trigger "none", norm_grid
    # None; the work-table field kept.
    from dataclasses import replace
    from types import MappingProxyType

    drop = dispatch.FP8_NORM_ONLY_OPTIONS
    seen = set()
    for arch in ("sm_100", "sm_103"):
        for tokens in range(1, 9):
            for heads in (5, 8, 20, 40, 80, 96):
                for batch in (1, 2, 8, 16, 64, 128, 256, 512, 2048):
                    for fused_arg in (None, True, False):
                        for layout in ("banked", "canonical"):
                            args = (arch, tokens, batch, heads, fused_arg, layout)
                            on = dispatch._select(*args, True, True)
                            off = dispatch._select(*args, None, True)
                            assert off == replace(
                                on,
                                gated_norm=None,
                                pdl_trigger="none",
                                norm_grid=None,
                                knobs=tuple(kv for kv in on.knobs if kv[0] not in drop),
                                gdp=MappingProxyType(
                                    {k: v for k, v in on.gdp.items() if k not in drop}
                                ),
                            ), args
                            seen |= {(arch, k) for k, _ in on.knobs if k in drop} | {
                                (arch, k) for k in on.gdp if k in drop
                            }
                            if (
                                arch == "sm_103"
                                and fused_arg is None
                                and dispatch.gated_norm_heads(heads, arch) != 80
                            ):
                                ref = dispatch._select(
                                    "sm_100",
                                    tokens,
                                    batch,
                                    heads,
                                    None,
                                    layout,
                                    None,
                                    True,
                                )
                                assert off == ref or not ref.fused, (
                                    args
                                )  # sm_100's plan where it is fused
    # the rule removes options the tables set, on both architectures
    assert {a for a, _ in seen} == {"sm_100", "sm_103"}, seen
