# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which kernels `gdp_conv_replay` runs for a (T, B, H): one set of tables per GPU architecture.

`device_arch` picks the tables: compute capability 10.3 (B300) runs the sm_103 tables, every other device (B200,
unknown devices, no device) the sm_100 ones.

`select_kernels` returns a Plan: the fused conv + GDP kernel (fused.py) with a knob set, or the separate conv -> GDP
pair with the conv and GDP options of a row. Every table is keyed by B * H items per T. Each kind of table has a part
shared by every H and per-(T, H) entries for the tuned head counts (TUNED_HEADS = 10, 20, 40, 80) where that H
differs; a per-H entry takes precedence at its items. Other head counts use the nearest tuned H on a log scale
(`tuned_heads`), with items still B * H of the real H.

- Fused or separate (fused=None): FUSED_ITEMS_BY_H[arch][T][H] ((lo, hi, fused), ...), else the shared
  FUSED_ITEMS_BY_ARCH[arch][T] ((lo, hi), ...: fused there, separate elsewhere).
- Fused knob sets: FUSED_KNOBS_BY_H[arch][T][H], then the shared FUSED_KNOBS_BY_ARCH[arch][T]
  ((lo, hi, knobs), ...; the shared ranges cover every item count, so fused=True runs at any T and batch).
- Separate rows: SEPARATE_ROWS_BY_H[arch][T][H] ((first item, Row), ...), then the shared SEPARATE_ROWS[arch][T] (Rows
  covering every item count, so fused=False runs at any T and batch).
- A history layout listed in FUSED_*_LAYOUT replaces an architecture's fused entries of a T, shared and per-H
  (B200 T8 with the canonical layout).

Tuning setup: the tables were tuned per H on a 148-SM B200 and a 148-SM B300 for the in_proj -> conv -> GDP ->
gated-norm span, with nothing else running on the GPU. in_proj was the NVFP4 GEMM of FlashInfer 0.7.0's mm_fp4 (CuTe
DSL backend, autotuned per shape), and the op was launched with PDL after it. The choices depend on wave quantization
(items per wave of resident CTAs), which assumes the op has every SM to itself; overlapping work (e.g. kernels on
another stream) changes the best choices.

A range that reaches the largest tuned cell is open-ended. Separate rows and knob ranges at items the default dispatch
does not run them serve forced fused=False / fused=True calls, untimed there. Options and knob sets are speed
choices with the same values, except where the conv's channels per thread change (fused_conv_engine="registers" or a
separate conv at vec 4 where the default is 8): there K / Q can differ by at most 1 ulp.

The GDP and fused kernels derive their launch shape from B * H and the resident CTA slots
(gdp_conv_replay_kernels.host): one item per CTA up to one wave, CLC claiming above; history loads before the PDL wait
up to 2 waves; EVICT_FIRST from 2 to 18 waves (gdp.EVICT_FIRST_WAVES).

The SiLU form is the caller's numerics choice, not a dispatch output: select_kernels takes no SiLU argument and every
kernel it selects computes the form the caller passed.
"""
from __future__ import annotations

import functools
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import NamedTuple

import torch

# The conv's code-shape options (conv.CODEGEN_OPTIONS) used by the conv sets below.
CODEGEN_ALL = ("hoisted_path", "incremental_row_addr", "unsigned_ring_mod", "state_rows_from_window")
_CODEGEN_NO_UNSIGNED_MOD = ("hoisted_path", "incremental_row_addr",
                            "state_rows_from_window")   # without unsigned_ring_mod

# Conv-state ring rows per T (any R_c from T + 2 to CONV_STATE_ROWS[8] works; the sizes the tables were tuned with).
CONV_STATE_ROWS = {1: 4, 2: 4, 3: 8, 4: 8, 5: 8, 6: 8, 7: 12, 8: 12}

# The head counts with their own table entries; other head counts use the nearest one (tuned_heads).
TUNED_HEADS = (10, 20, 40, 80)

# GDP option sets (gdp.run_gdp). Every set computes the same values; they differ in speed.
_GDP_ROW_INVERSE = {}                                                          # column inverse off
_GDP_COL_INV = dict(column_inverse=True, inverse_packed_f32x2=True)              # column inverse, packed f32x2 prep
_GDP_COL_INV_EF = dict(_GDP_COL_INV, state_evict_first=True)                     # + EVICT_FIRST (acts at (2, 18] waves)
_GDP_COL_INV_BRANCHLESS = dict(_GDP_COL_INV, inverse_branchless_select=True)     # + the branchless W0 inverse select
_GDP_COL_INV_EF_BRANCHLESS = dict(_GDP_COL_INV_EF, inverse_branchless_select=True)


@dataclass(frozen=True)
class Row:
    max_items: int                            # B * H <= max_items
    conv: dict = field(default_factory=dict)  # run_conv keywords
    gdp: dict = field(default_factory=dict)   # run_gdp options


_UNBOUNDED = 1 << 30

# Separate-row conv option sets (conv.run_conv keywords; {} = every option off):
# EARLY_TAPS: taps before the PDL wait + static shape + every codegen option + L2 store hints.
_CONV_EARLY_TAPS = dict(taps_before_pdl_wait=True, static_shape=True, codegen_options=CODEGEN_ALL, l2_store_hints=True)
# EARLY_TAPS_VEC4: EARLY_TAPS at 4 channels per thread also above conv.SMALL_ITEMS (640 items), where the default is 8.
_CONV_EARLY_TAPS_VEC4 = dict(_CONV_EARLY_TAPS, channels_per_thread=4)
# EARLY_TAPS_PREFETCH: EARLY_TAPS + L2 prefetch of the conv inputs 296 items (2 x 148 SMs) ahead.
_CONV_EARLY_TAPS_PREFETCH = dict(_CONV_EARLY_TAPS, l2_prefetch_ahead=296)
# NOHINT_EARLY_TAPS: no L2 hint on the conv-state stores + taps before the PDL wait.
_CONV_NOHINT_EARLY_TAPS = dict(conv_state_store_hint="none", taps_before_pdl_wait=True)
# STATIC_CODEGEN: static shape + every codegen option; NOHINT_EARLY_TAPS_STATIC: both sets.
_CONV_STATIC_CODEGEN = dict(static_shape=True, codegen_options=CODEGEN_ALL)
_CONV_NOHINT_EARLY_TAPS_STATIC = dict(_CONV_NOHINT_EARLY_TAPS, **_CONV_STATIC_CODEGEN)
# SMEM_STATIC: SMEM input staging, no conv-state store hint, static shape, no L2 prefetch, every codegen option, L2
# store hints; SMEM_STATIC_EARLY_TAPS: + taps before the PDL wait.
_CONV_SMEM_STATIC = dict(input_staging="smem", conv_state_store_hint="none", static_shape=True, l2_prefetch_ahead=0,
                         codegen_options=CODEGEN_ALL, l2_store_hints=True)
_CONV_SMEM_STATIC_EARLY_TAPS = dict(_CONV_SMEM_STATIC, taps_before_pdl_wait=True)
# SMEM_NOHINT: SMEM input staging + no conv-state store hint + L2 store hints.
_CONV_SMEM_NOHINT = dict(input_staging="smem", conv_state_store_hint="none", l2_store_hints=True)
# TAPS_EVICT_FIRST: static shape + L2 store hints + the conv-state tap loads with an L2 evict_first policy.
_CONV_TAPS_EVICT_FIRST = dict(static_shape=True, l2_store_hints=True, taps_evict_first=True)

# ---- Fused-kernel knob sets (fused.FusedConvGdpKernel.KNOBS). Every set computes the same values as the defaults,
# except with the register conv (fused_conv_engine="registers": an inline per-H row (B200 T3 H80) and some norm-on
# knob deltas; 4 channels per lane), where K / Q can differ by at most 1 ulp.
# EARLY: the first item's raw-X / weight TMAs early + the gate parameters loaded with the logits.
_FUSED_EARLY = dict(fused_gate_params_with_logits=True, fused_first_item_early=True)
# EARLY_NOHIST: EARLY + no history loads before the PDL wait.
_FUSED_EARLY_NOHIST = dict(_FUSED_EARLY, fused_prewait_history_max_waves=0)
# EARLY_NOHIST_MATHTAB: EARLY_NOHIST + the gate tables on math warp 2.
_FUSED_EARLY_NOHIST_MATHTAB = dict(_FUSED_EARLY_NOHIST, fused_gate_tables_on_math_warp=True)
# EARLY_HISTMATH: EARLY + math warp 2 stages the first item's pre-wait old K.
_FUSED_EARLY_HISTMATH = dict(_FUSED_EARLY, fused_prewait_history_on_math_warp=True)
# BRANCHLESS_INV: the branchless W0 inverse select.
_FUSED_BRANCHLESS_INV = dict(fused_inverse_branchless_select=True)
# LATENCY_STACK: next-item tap-row L2 prefetch, K-ring TMA store after inverse_ready, V conv stores without the
# valid_len mask, the constant-false non-flush U padding copy, the 32-lane x 6-channel V conv, the conv weight lane
# offset.
_FUSED_LATENCY_STACK = dict(fused_next_item_tap_l2_prefetch=True, fused_k_ring_store_after_inverse=True,
                            fused_v_conv_unmasked_store=True, fused_u_pad_constant_copy=True,
                            fused_v_conv_32_lanes=True, fused_conv_weight_lane_offset=True)
# NOHIST_BRANCHLESS_LATENCY = EARLY_NOHIST + BRANCHLESS_INV + LATENCY_STACK; NOHIST_LATENCY = EARLY_NOHIST +
# LATENCY_STACK.
_FUSED_NOHIST_BRANCHLESS_LATENCY = _FUSED_EARLY_NOHIST | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
_FUSED_NOHIST_LATENCY = _FUSED_EARLY_NOHIST | _FUSED_LATENCY_STACK
# Single-knob modifiers: KQ_UNROLL = the K / Q conv token loop fully unrolled, KQ_PINGPONG_OFF = K / Q ping-pong off.
_KQ_UNROLL = dict(fused_kq_conv_unroll=True)
_KQ_PINGPONG_OFF = dict(fused_kq_conv_pingpong=False)
# PTXAS_O2 = the fused compile with ptxas -O2 (fused_ptxas_o2; see GATED_NORM_TABLE_SM100's comment).
_PTXAS_O2 = dict(fused_ptxas_o2=True)
# Live-range forms of the fused kernel: K = fused_k_ring_addr_per_store, fused_v_addr solve / warp_uniform (S / U),
# WL = fused_v_weights_wait_late. On in the rows where the 4.8 retune (B200, protocol A, 12-14 / 12-15) measured them
# faster at both ends of the row and slower nowhere in it. (The flush-parity form P is always on: no knob.)
_FORM_KU = dict(fused_k_ring_addr_per_store=True, fused_v_addr="warp_uniform")
_FORM_KS = dict(fused_k_ring_addr_per_store=True, fused_v_addr="solve")
_FORM_WL = dict(fused_v_weights_wait_late=True)
# The same forms switched back off, for gated-norm rows (knob_delta) whose norm-off row has them on.
_FORM_OFF_KS = dict(fused_k_ring_addr_per_store=False, fused_v_addr="item_start")
# -O3 source forms that replace fused_ptxas_o2 in some B200 rows (DSL 4.8, 12-15; GATED_NORM_TABLE_SM100's comment).
# Names: K = fused_k_ring_addr_per_store; U / S = fused_v_addr warp_uniform / solve; G2 = fused_kq_conv_tap_major
# 2; SA = fused_math_single_item; DW = fused_conv_defer_wrap; CS = fused_checkpoint_split; RT =
# fused_math_refresh_tid; PW2 = fused_prewait_history_max_waves 2; RP = fused_kq_conv_rolled_partial; QM =
# fused_conv_row_mask with fused_kq_conv_unmasked_full_window off.
_FORM_K = dict(fused_k_ring_addr_per_store=True)
_FORM_QM = dict(fused_conv_row_mask=True, fused_kq_conv_unmasked_full_window=False)
_FORM_KSG2SAQM = _FORM_KS | dict(fused_kq_conv_tap_major=2, fused_math_single_item=True) | _FORM_QM
_FORM_KUSADW = _FORM_KU | dict(fused_math_single_item=True, fused_conv_defer_wrap=True)
_FORM_KSSADW = _FORM_KS | dict(fused_math_single_item=True, fused_conv_defer_wrap=True)
_FORM_KSG2DWRT = dict(fused_k_ring_addr_per_store=True, fused_v_addr="solve", fused_kq_conv_tap_major=2,
                      fused_conv_defer_wrap=True, fused_math_refresh_tid=True)
_FORM_KUG2DWCSRP = dict(fused_k_ring_addr_per_store=True, fused_v_addr="warp_uniform", fused_kq_conv_tap_major=2,
                        fused_conv_defer_wrap=True, fused_checkpoint_split=True, fused_kq_conv_rolled_partial=True)
_FORM_USADW = dict(fused_v_addr="warp_uniform", fused_math_single_item=True, fused_conv_defer_wrap=True)

# ======================================================================================================== B200
# B200 (sm_100): separate rows shared by every H (B * H <= max_items).
_B200_SEP_T1 = (
    Row(36, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(64, _CONV_NOHINT_EARLY_TAPS_STATIC, _GDP_COL_INV_EF),
    Row(239, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(760, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS),
    Row(840, _CONV_TAPS_EVICT_FIRST, _GDP_COL_INV_EF_BRANCHLESS),
    Row(920, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS),
    Row(1000, _CONV_EARLY_TAPS_VEC4, _GDP_COL_INV_EF_BRANCHLESS),
    Row(1120, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS),
    Row(5040, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS),
    Row(5120, _CONV_SMEM_STATIC, _GDP_COL_INV_EF_BRANCHLESS),
    Row(10240, _CONV_TAPS_EVICT_FIRST, _GDP_COL_INV_EF_BRANCHLESS),
    Row(12800, dict(l2_store_hints=True, conv_state_store_hint="none", static_shape=True), _GDP_COL_INV_EF_BRANCHLESS),
    Row(15360, dict(_CONV_EARLY_TAPS, codegen_options=("hoisted_path",), conv_state_store_hint="none"),
        dict(column_inverse=True)),
    Row(25600, dict(_CONV_EARLY_TAPS, codegen_options=("hoisted_path",), conv_state_store_hint="none"),
        dict(column_inverse=True, inverse_branchless_select=True)),
    Row(35840, dict(_CONV_STATIC_CODEGEN, codegen_options=("hoisted_path",), l2_store_hints=True,
                    conv_state_store_hint="none"), dict(column_inverse=True)),
    Row(_UNBOUNDED,
        dict(_CONV_STATIC_CODEGEN, codegen_options=("hoisted_path",), l2_store_hints=True,
             conv_state_store_hint="none"), _GDP_COL_INV_EF_BRANCHLESS),
)
_B200_SEP_T2 = (
    Row(36, _CONV_SMEM_STATIC, _GDP_COL_INV_EF),
    Row(64, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(399, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(619, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(680, dict(l2_store_hints=True, conv_state_store_hint="none", static_shape=True), _GDP_COL_INV_EF),
    Row(760, _CONV_EARLY_TAPS, _GDP_ROW_INVERSE),
    Row(840, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(919, _CONV_EARLY_TAPS_PREFETCH, _GDP_COL_INV_EF),
    Row(1000, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS),
    Row(1080, _CONV_EARLY_TAPS_PREFETCH, _GDP_COL_INV_EF),
    Row(1159, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(5040, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS),
    Row(7680, _CONV_SMEM_STATIC, _GDP_COL_INV_EF_BRANCHLESS),
    Row(8960, _CONV_TAPS_EVICT_FIRST, _GDP_COL_INV_EF),
    Row(12800, dict(_CONV_EARLY_TAPS, codegen_options=("hoisted_path", "unsigned_ring_mod", "state_rows_from_window"),
                    l2_prefetch_ahead=0, input_staging="smem"), _GDP_COL_INV_EF_BRANCHLESS),
    Row(17920, dict(_CONV_EARLY_TAPS, codegen_options=("hoisted_path", "unsigned_ring_mod", "state_rows_from_window"),
                    l2_prefetch_ahead=0, input_staging="smem"), _GDP_COL_INV_EF),
    Row(25600, dict(_CONV_SMEM_STATIC_EARLY_TAPS, l2_prefetch_ahead=592), _GDP_COL_INV_EF_BRANCHLESS),
    Row(35840, dict(_CONV_EARLY_TAPS_PREFETCH, input_staging="smem"), _GDP_COL_INV_EF),
    Row(_UNBOUNDED,
        dict(_CONV_SMEM_STATIC_EARLY_TAPS,
             codegen_options=("hoisted_path", "unsigned_ring_mod", "state_rows_from_window"), l2_prefetch_ahead=592),
        _GDP_COL_INV_EF),
)
_B200_SEP_T3 = (
    Row(36, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(64, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(119, _CONV_TAPS_EVICT_FIRST, _GDP_COL_INV_EF),
    Row(560, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(640, _CONV_TAPS_EVICT_FIRST, _GDP_COL_INV_EF),
    Row(759, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(839, _CONV_EARLY_TAPS_PREFETCH, _GDP_COL_INV_EF),
    Row(960, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(1440, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=4), _GDP_COL_INV_EF),
    Row(6080, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=1), _GDP_COL_INV_EF_BRANCHLESS),
    Row(8960, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=1), _GDP_COL_INV_EF),
    Row(10240, dict(_CONV_EARLY_TAPS, token_chain_group=1, l2_prefetch_ahead=0, input_staging="smem"),
        _GDP_COL_INV_EF_BRANCHLESS),
    Row(13440, dict(_CONV_SMEM_STATIC_EARLY_TAPS, codegen_options=_CODEGEN_NO_UNSIGNED_MOD, token_chain_group=1,
                    l2_prefetch_ahead=148), _GDP_COL_INV_EF_BRANCHLESS),
    Row(20480, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=1), _GDP_COL_INV_EF_BRANCHLESS),
    Row(_UNBOUNDED,
        dict(_CONV_SMEM_STATIC_EARLY_TAPS, codegen_options=_CODEGEN_NO_UNSIGNED_MOD, token_chain_group=1,
             l2_prefetch_ahead=148), _GDP_COL_INV_EF_BRANCHLESS),
)
_B200_SEP_T4 = (
    Row(63, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(119, dict(l2_store_hints=True, conv_state_store_hint="none", static_shape=True), _GDP_COL_INV_EF),
    Row(399, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(519, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(579, _CONV_EARLY_TAPS_PREFETCH, _GDP_COL_INV_EF),
    Row(619, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(759, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(839, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(960, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(1040, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=4), _GDP_COL_INV_EF),
    Row(2560, dict(_CONV_EARLY_TAPS, token_chain_group=4, l2_prefetch_ahead=0, input_staging="smem"),
        _GDP_COL_INV_EF_BRANCHLESS),
    Row(4480, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=4), _GDP_COL_INV_EF),
    Row(5760, dict(_CONV_EARLY_TAPS, token_chain_group=4, l2_prefetch_ahead=0, input_staging="smem"),
        _GDP_COL_INV_EF_BRANCHLESS),
    Row(12800, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=4), _GDP_COL_INV_EF_BRANCHLESS),
    Row(15360, _CONV_EARLY_TAPS_PREFETCH, _GDP_COL_INV_EF_BRANCHLESS),
    Row(_UNBOUNDED, dict(_CONV_EARLY_TAPS, token_chain_group=4, l2_prefetch_ahead=0, input_staging="smem"),
        _GDP_COL_INV_EF_BRANCHLESS),
)
_B200_SEP_T5 = (
    Row(36, _CONV_EARLY_TAPS, _GDP_COL_INV),
    Row(64, _CONV_STATIC_CODEGEN, _GDP_COL_INV),
    Row(120, _CONV_NOHINT_EARLY_TAPS_STATIC, _GDP_COL_INV),
    Row(720, _CONV_EARLY_TAPS, _GDP_COL_INV),
    Row(1040, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV_BRANCHLESS),
    Row(6080, dict(_CONV_EARLY_TAPS, token_chain_group=4, l2_prefetch_ahead=0, input_staging="smem"),
        _GDP_COL_INV_EF_BRANCHLESS),
    Row(6240, _CONV_SMEM_STATIC, _GDP_COL_INV_EF_BRANCHLESS),
    Row(8960, dict(_CONV_SMEM_STATIC, codegen_options=_CODEGEN_NO_UNSIGNED_MOD), _GDP_COL_INV_EF_BRANCHLESS),
    Row(10240, _CONV_SMEM_STATIC, _GDP_COL_INV_EF_BRANCHLESS),
    Row(12160, _CONV_SMEM_NOHINT, _GDP_COL_INV_EF_BRANCHLESS),
    Row(_UNBOUNDED, dict(_CONV_EARLY_TAPS, token_chain_group=4, l2_prefetch_ahead=0, input_staging="smem"),
        _GDP_COL_INV_EF_BRANCHLESS),
)
_B200_SEP_T6 = (
    Row(759, _CONV_EARLY_TAPS, _GDP_COL_INV),
    Row(1000, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV),
    Row(1080, _CONV_SMEM_STATIC, _GDP_COL_INV),
    Row(1159, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV),
    Row(4200, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS),
    Row(5040, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(10240, _CONV_SMEM_STATIC, _GDP_COL_INV_EF_BRANCHLESS),
    Row(12799, _CONV_SMEM_NOHINT, _GDP_COL_INV_EF_BRANCHLESS),
    Row(25599, _CONV_SMEM_STATIC, _GDP_COL_INV_BRANCHLESS),
    Row(_UNBOUNDED, _CONV_SMEM_NOHINT, _GDP_COL_INV_BRANCHLESS),
)
_B200_SEP_T7 = (
    Row(64, _CONV_NOHINT_EARLY_TAPS_STATIC, _GDP_COL_INV),
    Row(759, _CONV_EARLY_TAPS, _GDP_COL_INV),
    Row(919, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV),
    Row(1760, _CONV_EARLY_TAPS_VEC4, _GDP_COL_INV_EF_BRANCHLESS),
    Row(3200, dict(_CONV_EARLY_TAPS, token_chain_group=1, l2_prefetch_ahead=0, input_staging="smem"),
        _GDP_COL_INV_EF_BRANCHLESS),
    Row(4200, dict(_CONV_SMEM_NOHINT, codegen_options=CODEGEN_ALL, token_chain_group=1, l2_prefetch_ahead=0,
                   taps_before_pdl_wait=True), _GDP_COL_INV_EF_BRANCHLESS),
    Row(6239, _CONV_EARLY_TAPS_PREFETCH, _GDP_COL_INV_EF_BRANCHLESS),
    Row(8959, _CONV_EARLY_TAPS_PREFETCH, _GDP_COL_INV_EF),
    Row(_UNBOUNDED, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
)
_B200_SEP_T8 = (
    Row(63, _CONV_STATIC_CODEGEN, _GDP_ROW_INVERSE),
    Row(120, _CONV_TAPS_EVICT_FIRST, _GDP_ROW_INVERSE),
    Row(579, _CONV_EARLY_TAPS, _GDP_ROW_INVERSE),
    Row(619, _CONV_NOHINT_EARLY_TAPS_STATIC, _GDP_ROW_INVERSE),
    Row(679, _CONV_EARLY_TAPS, _GDP_ROW_INVERSE),
    Row(720, _CONV_EARLY_TAPS_VEC4, _GDP_ROW_INVERSE),
    Row(840, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS),
    Row(920, _CONV_NOHINT_EARLY_TAPS_STATIC, _GDP_COL_INV_EF_BRANCHLESS),
    Row(5280, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS),
    Row(_UNBOUNDED, _CONV_SMEM_STATIC, _GDP_COL_INV_EF_BRANCHLESS),
)
_B200_SEPARATE = {1: _B200_SEP_T1, 2: _B200_SEP_T2, 3: _B200_SEP_T3, 4: _B200_SEP_T4, 5: _B200_SEP_T5,
    6: _B200_SEP_T6, 7: _B200_SEP_T7, 8: _B200_SEP_T8}
# T -> H -> ((first item, Row), ...): an H's own rows, ahead of the shared ones at their items (an override
# covers part of the item axis, so it carries its first item).
_B200_SEPARATE_BY_H = {
    3: {
        80: (
            (1201, Row(1440, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=1), _GDP_COL_INV_EF_BRANCHLESS)),
            (5761, Row(6080, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=1), _GDP_COL_INV_EF)),
            (7681, Row(12800, dict(_CONV_EARLY_TAPS, token_chain_group=1, l2_prefetch_ahead=0, input_staging="smem"),
                       _GDP_COL_INV_EF_BRANCHLESS)),
            (12801, Row(13440, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=1), _GDP_COL_INV_EF_BRANCHLESS)),
            (26881, Row(30720, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=1), _GDP_COL_INV_EF_BRANCHLESS)),
        ),
        40: (
            (1441, Row(2560, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=4), _GDP_COL_INV_EF)),
            (17281, Row(20480, dict(_CONV_SMEM_STATIC_EARLY_TAPS, codegen_options=_CODEGEN_NO_UNSIGNED_MOD,
                                    token_chain_group=1, l2_prefetch_ahead=148), _GDP_COL_INV_EF_BRANCHLESS)),
        ),
        20: (
            (1441, Row(1600, _CONV_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS)),
            (6081, Row(7680, dict(_CONV_EARLY_TAPS, token_chain_group=1, input_staging="smem"),
                       _GDP_COL_INV_EF_BRANCHLESS)),
            (7681, Row(20480, dict(_CONV_SMEM_STATIC_EARLY_TAPS, codegen_options=_CODEGEN_NO_UNSIGNED_MOD,
                                   token_chain_group=1, l2_prefetch_ahead=148), _GDP_COL_INV_EF_BRANCHLESS)),
        ),
        10: (
            (1281, Row(1320, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS)),
            (1321, Row(1360, _CONV_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS)),
            (1361, Row(1440, dict(_CONV_EARLY_TAPS, token_chain_group=4, l2_prefetch_ahead=0, input_staging="smem"),
                       _GDP_COL_INV_EF_BRANCHLESS)),
            (6081, Row(_UNBOUNDED, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=1),
                       _GDP_COL_INV_EF_BRANCHLESS)),
        ),
    },
    4: {
        80: (
            (1201, Row(1760, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV_EF)),
            (1761, Row(2080, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=4), _GDP_COL_INV_EF_BRANCHLESS)),
            (2081, Row(2560, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=4), _GDP_COL_INV_EF)),
            (4481, Row(15360, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=4), _GDP_COL_INV_EF_BRANCHLESS)),
        ),
        40: (
            (1201, Row(2560, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=4), _GDP_COL_INV_EF)),
            (3841, Row(4480, dict(_CONV_EARLY_TAPS, token_chain_group=4, l2_prefetch_ahead=0, input_staging="smem"),
                       _GDP_COL_INV_EF_BRANCHLESS)),
            (5121, Row(5760, dict(_CONV_SMEM_STATIC_EARLY_TAPS, token_chain_group=4), _GDP_COL_INV_EF_BRANCHLESS)),
        ),
        20: (
            (5761, Row(7680, _CONV_SMEM_STATIC, _GDP_COL_INV_EF_BRANCHLESS)),
            (7681, Row(8959, _CONV_TAPS_EVICT_FIRST, _GDP_COL_INV_EF)),
            (8960, Row(10240, _CONV_EARLY_TAPS, _GDP_COL_INV_EF)),
            (10241, Row(12799, dict(l2_store_hints=True, conv_state_store_hint="none", static_shape=True),
                        _GDP_COL_INV_EF_BRANCHLESS)),
            (12800, Row(12800, _CONV_EARLY_TAPS_PREFETCH, _GDP_COL_INV_EF_BRANCHLESS)),
        ),
        10: (
            (2561, Row(4160, dict(_CONV_EARLY_TAPS, token_chain_group=4, l2_prefetch_ahead=0, input_staging="smem"),
                       _GDP_COL_INV_EF_BRANCHLESS)),
            (4161, Row(4320, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV_EF)),
            (4321, Row(15360, dict(_CONV_EARLY_TAPS, token_chain_group=4, l2_prefetch_ahead=0, input_staging="smem"),
                       _GDP_COL_INV_EF_BRANCHLESS)),
        ),
    },
    5: {
        80: (
            (1761, Row(1840, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS)),
            (2561, Row(5760, _CONV_SMEM_STATIC, _GDP_COL_INV_EF_BRANCHLESS)),
            (5761, Row(6240, dict(_CONV_SMEM_STATIC, codegen_options=_CODEGEN_NO_UNSIGNED_MOD),
                       _GDP_COL_INV_EF_BRANCHLESS)),
            (10241, Row(12160, _CONV_SMEM_STATIC, _GDP_COL_INV_EF_BRANCHLESS)),
        ),
        40: (
            (1241, Row(1280, _CONV_SMEM_STATIC_EARLY_TAPS, _GDP_COL_INV_EF_BRANCHLESS)),
            (5121, Row(6080, _CONV_SMEM_STATIC, _GDP_COL_INV_EF_BRANCHLESS)),
        ),
        10: (
            (2561, Row(2880, dict(_CONV_SMEM_STATIC, codegen_options=_CODEGEN_NO_UNSIGNED_MOD),
                       _GDP_COL_INV_EF_BRANCHLESS)),
            (6081, Row(12160, dict(_CONV_EARLY_TAPS, token_chain_group=4, l2_prefetch_ahead=0, input_staging="smem"),
                       _GDP_COL_INV_EF_BRANCHLESS)),
        ),
    },
    7: {
        80: (
            (2241, Row(2560, dict(_CONV_SMEM_NOHINT, codegen_options=CODEGEN_ALL, token_chain_group=1,
                                  l2_prefetch_ahead=0, taps_before_pdl_wait=True), _GDP_COL_INV_EF_BRANCHLESS)),
        ),
    },
}
# B200 (sm_100): fused item ranges shared by every H, T -> ((lo, hi), ...).
_B200_FUSED_ITEMS = {
    1: ((1, _UNBOUNDED),),
    2: ((1, _UNBOUNDED),),
    3: ((1, 1200),),
    4: ((1, 1200), (15361, _UNBOUNDED)),
    5: ((1, 1200), (12161, _UNBOUNDED)),
    6: ((1, _UNBOUNDED),),
    7: ((1, 2240), (2881, _UNBOUNDED)),
    8: ((1, _UNBOUNDED),),
}
# T -> H -> ((lo, hi, fused), ...): an H's own fused / separate decision at those items.
_B200_FUSED_ITEMS_BY_H = {
    1: {
        80: ((5121, 10240, False), (15361, _UNBOUNDED, False)),
    },
    3: {
        20: ((601, 640, False), (1121, 1200, False), (1441, 1600, True)),
        10: ((561, 640, False), (961, 1200, False), (1281, 1360, True)),
    },
    4: {
        80: ((1201, 1760, True),),
        40: ((12801, 15360, True),),
        20: ((1121, 1200, False), (6401, 15360, True)),
        10: ((961, _UNBOUNDED, False),),
    },
    5: {
        80: ((1281, 1760, True), (2001, 2080, True)),
        40: ((1201, 1240, True), (1281, 1600, True), (5121, 8000, True), (10241, 12160, True)),
        20: ((1121, 1200, False), (6081, 12160, True)),
        10: ((1041, _UNBOUNDED, False),),
    },
    7: {
        80: ((2561, 2880, True),),
        20: ((1761, 2240, False), (2561, 2880, True)),
        10: ((1921, 3200, False),),
    },
}
# B200 (sm_100): fused knob sets shared by every H, T -> ((lo, hi, knobs), ...) over every item count.
# Retuned 12-16 at T6-T8 (DSL 4.8, the final kernels, B at run time; pairwise protocol-A timing, 12 fresh seed sets per
# decision): a row's "| dict(...)" is its adopted set (no loss at any timed cell of the row, mean <= -0.5 %) or a
# neighbour row's set (no loss at every timed cell of the row: a merge). Norm-on calls that read a changed row keep
# their old knobs through GATED_NORM_TABLE_SM100 deltas, except GN H24 rows (H 22-30 read both the H20 and the H40
# rows), which take the new sets (timed at their norm-on calls).
_B200_FUSED_KNOBS = {
    1: (
        (1, 320, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_v_conv_32_lanes=False)),
        (321, 1120, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_kq_conv_unmasked_full_window=True, fused_first_item_early=False)
          | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_kq_conv_tap_major=2,
          fused_v_addr='warp_uniform')),
        (1121, 1280, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_first_item_early=False) | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
          fused_math_single_item=True, fused_v_addr='solve', fused_v_weights_wait_late=True)),
        (1281, 7680, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_state_evict_first="waves", fused_first_item_early=False, fused_v_conv_unmasked_store=False)),
        (7681, _UNBOUNDED, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_state_evict_first="waves", fused_first_item_early=False) | dict(fused_conv_defer_wrap=True,
          fused_k_ring_addr_per_store=True, fused_math_single_item=True, fused_v_addr='solve',
          fused_v_weights_wait_late=True)),
    ),
    2: (
        (1, 160, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_v_conv_32_lanes=False)),
        (161, 640, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_first_item_early=False)),
        (641, _UNBOUNDED, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_kq_conv_unmasked_full_window=False, fused_state_evict_first="waves",
                fused_first_item_early=False)),
    ),
    3: (
        (1, 200, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_kq_conv_unmasked_full_window=True, fused_first_item_early=False)
          | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
        (201, 520, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_kq_conv_unmasked_full_window=True) | dict(fused_conv_defer_wrap=True,
          fused_conv_weight_lane_offset=True, fused_first_item_early=False, fused_gate_params_with_logits=True,
          fused_gate_tables_on_math_warp=True, fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True,
          fused_k_ring_store_after_inverse=True, fused_kq_conv_unmasked_full_window=True,
          fused_next_item_tap_l2_prefetch=True, fused_prewait_history_max_waves=0, fused_u_pad_constant_copy=True,
          fused_v_addr='solve', fused_v_conv_32_lanes=True, fused_v_conv_unmasked_store=True)),
        (521, 720, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_kq_conv_unmasked_full_window=True, fused_first_item_early=False)
          | dict(fused_conv_defer_wrap=True, fused_conv_row_mask=True, fused_k_ring_addr_per_store=True,
          fused_math_single_item=True, fused_v_addr='warp_uniform')),
        (721, 960, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_kq_conv_unmasked_full_window=True) | dict(fused_conv_defer_wrap=True, fused_conv_row_mask=True,
          fused_conv_weight_lane_offset=True, fused_first_item_early=False, fused_gate_params_with_logits=True,
          fused_gate_tables_on_math_warp=True, fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True,
          fused_k_ring_store_after_inverse=True, fused_kq_conv_unmasked_full_window=True, fused_math_single_item=True,
          fused_next_item_tap_l2_prefetch=True, fused_prewait_history_max_waves=0, fused_u_pad_constant_copy=True,
          fused_v_addr='warp_uniform', fused_v_conv_32_lanes=True, fused_v_conv_unmasked_store=True)),
        (961, 1200, _FUSED_NOHIST_LATENCY
         | dict(fused_kq_conv_unmasked_full_window=True, fused_next_item_tap_l2_prefetch=False)
          | dict(fused_conv_defer_wrap=True, fused_conv_weight_lane_offset=True, fused_first_item_early=True,
          fused_gate_params_with_logits=True, fused_gate_tables_on_math_warp=True, fused_k_ring_addr_per_store=True,
          fused_k_ring_store_after_inverse=True, fused_kq_conv_tap_major=2, fused_kq_conv_unmasked_full_window=True,
          fused_next_item_tap_l2_prefetch=False, fused_prewait_history_max_waves=0, fused_u_pad_constant_copy=True,
          fused_v_addr='warp_uniform', fused_v_conv_32_lanes=True, fused_v_conv_unmasked_store=True)),
        (1201, _UNBOUNDED, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_LATENCY_STACK
         | dict(fused_kq_conv_unmasked_full_window=True, fused_next_item_tap_l2_prefetch=False)
          | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_kq_conv_tap_major=2,
          fused_v_addr='warp_uniform')),
    ),
    4: (
        (1, 560, _FUSED_EARLY_NOHIST_MATHTAB
         | dict(fused_k_ring_store_after_inverse=True, fused_conv_weight_lane_offset=True)),
        (561, 640, _FUSED_EARLY | _FUSED_BRANCHLESS_INV
         | dict(fused_k_ring_store_after_inverse=True, fused_unified_history_staging=False)
          | dict(fused_checkpoint_split=True, fused_conv_defer_wrap=True, fused_v_conv_32_lanes=True)),
        (641, 1120, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
         | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False)),
        (1121, 4080, _FUSED_EARLY | _FUSED_BRANCHLESS_INV
         | dict(fused_k_ring_store_after_inverse=True, fused_unified_history_staging=False)
          | dict(fused_conv_row_mask=True, fused_k_ring_addr_per_store=True, fused_kq_conv_tap_major=2,
          fused_kq_conv_unmasked_full_window=False, fused_math_single_item=True, fused_v_addr='solve')),
        (4081, 8960, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
         | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True,
          fused_conv_row_mask=True, fused_conv_weight_lane_offset=True, fused_first_item_early=True,
          fused_gate_params_with_logits=True, fused_gate_tables_on_math_warp=True, fused_inverse_branchless_select=True,
          fused_k_ring_addr_per_store=True, fused_k_ring_store_after_inverse=True, fused_kq_conv_tap_major=2,
          fused_next_item_tap_l2_prefetch=True, fused_prewait_history_max_waves=0, fused_u_pad_constant_copy=True,
          fused_unified_history_staging=False, fused_v_addr='warp_uniform', fused_v_conv_32_lanes=False,
          fused_v_conv_unmasked_store=True)),
        (8961, _UNBOUNDED, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True,
          fused_conv_row_mask=True, fused_k_ring_addr_per_store=True, fused_kq_conv_tap_major=2,
          fused_v_addr='warp_uniform')),
    ),
    5: (
        (1, 160, _FUSED_EARLY_NOHIST_MATHTAB | dict(fused_first_item_early=False) | dict(fused_conv_defer_wrap=True,
         fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
        (161, 240, _FUSED_EARLY_NOHIST_MATHTAB
         | dict(fused_k_ring_store_after_inverse=True, fused_conv_weight_lane_offset=True)
          | dict(fused_conv_defer_wrap=True, fused_first_item_early=False, fused_gate_params_with_logits=True,
          fused_gate_tables_on_math_warp=True, fused_k_ring_addr_per_store=True, fused_prewait_history_max_waves=0,
          fused_v_addr='solve')),
        (241, 560, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
         | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True,
          fused_k_ring_addr_per_store=True, fused_math_single_item=True, fused_v_addr='warp_uniform')),
        (561, 580, _FUSED_NOHIST_BRANCHLESS_LATENCY),
        (581, 680, _FUSED_EARLY | _FUSED_BRANCHLESS_INV
         | dict(fused_k_ring_store_after_inverse=True, fused_unified_history_staging=False) | _FORM_WL
          | dict(fused_checkpoint_split=True, fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
          fused_kq_conv_tap_major=2, fused_next_item_tap_l2_prefetch=True, fused_v_addr='warp_uniform')),
        (681, 720, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
         | _KQ_PINGPONG_OFF | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False)),
        (721, 960, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
         | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True,
          fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
        (961, 1180, _FUSED_NOHIST_LATENCY | dict(fused_next_item_tap_l2_prefetch=False)
         | dict(fused_conv_defer_wrap=True, fused_conv_weight_lane_offset=True, fused_first_item_early=True,
         fused_gate_params_with_logits=True, fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True,
         fused_k_ring_store_after_inverse=True, fused_kq_conv_pingpong=False, fused_kq_conv_unroll=True,
         fused_next_item_tap_l2_prefetch=True, fused_prewait_history_max_waves=0, fused_u_pad_constant_copy=True,
         fused_unified_history_staging=False, fused_v_addr='solve', fused_v_conv_32_lanes=False,
         fused_v_conv_unmasked_store=True)),
        (1181, 1260, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF
         | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True,
          fused_conv_weight_lane_offset=True, fused_first_item_early=True, fused_gate_params_with_logits=True,
          fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True, fused_k_ring_store_after_inverse=True,
          fused_kq_conv_pingpong=False, fused_kq_conv_unroll=True, fused_next_item_tap_l2_prefetch=False,
          fused_prewait_history_max_waves=0, fused_u_pad_constant_copy=True, fused_unified_history_staging=False,
          fused_v_addr='solve', fused_v_conv_32_lanes=False, fused_v_conv_unmasked_store=True)),
        (1261, 1880, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
         | dict(fused_next_item_tap_l2_prefetch=False, fused_unified_history_staging=False,
                fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
                 fused_v_addr='solve')),
        (1881, 3600, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF
         | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True,
          fused_conv_weight_lane_offset=True, fused_first_item_early=True, fused_gate_params_with_logits=True,
          fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True, fused_k_ring_store_after_inverse=True,
          fused_kq_conv_pingpong=False, fused_kq_conv_unroll=True, fused_next_item_tap_l2_prefetch=False,
          fused_prewait_history_max_waves=0, fused_u_pad_constant_copy=True, fused_unified_history_staging=False,
          fused_v_addr='solve', fused_v_conv_32_lanes=False, fused_v_conv_unmasked_store=True)),
        (3601, 6080, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
         | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True,
          fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
        (6081, 8000, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL | _KQ_PINGPONG_OFF
         | dict(fused_k_ring_store_after_inverse=False, fused_unified_history_staging=False,
                fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True, fused_conv_weight_lane_offset=True,
                 fused_first_item_early=True, fused_gate_params_with_logits=True, fused_inverse_branchless_select=True,
                 fused_k_ring_addr_per_store=True, fused_k_ring_store_after_inverse=True, fused_kq_conv_pingpong=False,
                 fused_kq_conv_unroll=True, fused_next_item_tap_l2_prefetch=True, fused_prewait_history_max_waves=0,
                 fused_u_pad_constant_copy=True, fused_unified_history_staging=False, fused_v_addr='solve',
                 fused_v_conv_32_lanes=False, fused_v_conv_unmasked_store=True)),
        (8001, 8960, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
         | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True,
          fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
        (8961, _UNBOUNDED, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
         | _KQ_PINGPONG_OFF
         | dict(fused_k_ring_store_after_inverse=False, fused_unified_history_staging=False,
                fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True, fused_conv_weight_lane_offset=True,
                 fused_first_item_early=True, fused_gate_params_with_logits=True, fused_inverse_branchless_select=True,
                 fused_k_ring_addr_per_store=True, fused_k_ring_store_after_inverse=True, fused_kq_conv_pingpong=False,
                 fused_kq_conv_unroll=True, fused_next_item_tap_l2_prefetch=True, fused_prewait_history_max_waves=0,
                 fused_u_pad_constant_copy=True, fused_unified_history_staging=False, fused_v_addr='solve',
                 fused_v_conv_32_lanes=False, fused_v_conv_unmasked_store=True)),
    ),
    6: (
        (1, 160, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF | _FORM_WL | dict(fused_conv_defer_wrap=True,
         fused_conv_weight_lane_offset=True, fused_first_item_early=True, fused_gate_params_with_logits=True,
         fused_gate_tables_on_math_warp=True, fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True,
         fused_k_ring_store_after_inverse=True, fused_kq_conv_pingpong=False, fused_kq_conv_unroll=True,
         fused_next_item_tap_l2_prefetch=False, fused_prewait_history_max_waves=0, fused_state_evict_first='waves',
         fused_u_pad_constant_copy=True, fused_v_addr='solve', fused_v_conv_32_lanes=True,
         fused_v_conv_unmasked_store=True)),
        (161, 220, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
         | _KQ_PINGPONG_OFF | dict(fused_state_evict_first="waves",
          fused_next_item_tap_l2_prefetch=False) | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
          fused_v_addr='solve')),
        (221, 360, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF | dict(fused_conv_defer_wrap=True,
         fused_conv_weight_lane_offset=True, fused_first_item_early=True, fused_gate_params_with_logits=True,
         fused_gate_tables_on_math_warp=True, fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True,
         fused_k_ring_store_after_inverse=True, fused_kq_conv_pingpong=False, fused_kq_conv_unroll=True,
         fused_next_item_tap_l2_prefetch=False, fused_prewait_history_max_waves=0, fused_state_evict_first='waves',
         fused_u_pad_constant_copy=True, fused_v_addr='solve', fused_v_conv_32_lanes=True,
         fused_v_conv_unmasked_store=True)),
        (361, 400, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
         | _KQ_PINGPONG_OFF | dict(fused_state_evict_first="waves",
          fused_next_item_tap_l2_prefetch=False) | dict(fused_conv_defer_wrap=True,
          fused_gate_tables_on_math_warp=False, fused_kq_conv_rolled_partial=True, fused_math_single_item=True)),
        (401, 560, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF | dict(fused_conv_defer_wrap=True,
         fused_k_ring_addr_per_store=True, fused_kq_conv_tap_major=2, fused_math_single_item=True,
         fused_v_addr='warp_uniform')),
        (561, 640, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _KQ_PINGPONG_OFF
         | dict(fused_k_ring_store_after_inverse=True,
          fused_unified_history_staging=False) | _FORM_WL | dict(fused_checkpoint_split=True,
          fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_math_single_item=True,
          fused_next_item_tap_l2_prefetch=True, fused_v_addr='warp_uniform', fused_v_conv_32_lanes=True)),
        (641, 5120, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
         | _KQ_PINGPONG_OFF | dict(fused_state_evict_first="waves",
          fused_next_item_tap_l2_prefetch=False) | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
          fused_v_addr='solve')),
        (5121, 8960,
         _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF | dict(fused_unified_history_staging=False)
          | dict(fused_conv_defer_wrap=True,
         fused_k_ring_addr_per_store=True, fused_kq_conv_unroll=True, fused_v_addr='solve')),
        (8961, _UNBOUNDED, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF
         | dict(fused_k_ring_store_after_inverse=False,
          fused_unified_history_staging=False) | dict(fused_conv_defer_wrap=True, fused_conv_weight_lane_offset=True,
          fused_first_item_early=True, fused_gate_params_with_logits=True, fused_inverse_branchless_select=True,
          fused_k_ring_addr_per_store=True, fused_k_ring_store_after_inverse=True, fused_kq_conv_pingpong=False,
          fused_kq_conv_unroll=True, fused_next_item_tap_l2_prefetch=True, fused_prewait_history_max_waves=0,
          fused_u_pad_constant_copy=True, fused_unified_history_staging=False, fused_v_addr='solve',
          fused_v_conv_32_lanes=True, fused_v_conv_unmasked_store=True)),
    ),
    7: (
        (1, 40, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _FORM_KS | dict(fused_conv_defer_wrap=True,
         fused_k_ring_addr_per_store=True, fused_math_single_item=True, fused_v_addr='solve',
         fused_v_weights_wait_late=True)),
        (41, 160, _FUSED_NOHIST_LATENCY | dict(fused_conv_defer_wrap=True, fused_conv_weight_lane_offset=True,
         fused_first_item_early=True, fused_gate_params_with_logits=True, fused_inverse_branchless_select=True,
         fused_k_ring_addr_per_store=True, fused_k_ring_store_after_inverse=True, fused_kq_conv_unroll=True,
         fused_math_single_item=True, fused_next_item_tap_l2_prefetch=True, fused_prewait_history_max_waves=0,
         fused_u_pad_constant_copy=True, fused_v_addr='solve', fused_v_conv_32_lanes=True,
         fused_v_conv_unmasked_store=True, fused_v_weights_wait_late=True)),
        (161, 280, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF | dict(fused_conv_defer_wrap=True,
         fused_k_ring_addr_per_store=True, fused_math_single_item=True, fused_v_addr='solve')),
        (281, 400, _FUSED_NOHIST_LATENCY | _KQ_UNROLL
         | dict(fused_unified_history_staging=False,
          fused_v_conv_unmasked_store=False) | _FORM_KUSADW | dict(fused_conv_defer_wrap=True,
          fused_conv_weight_lane_offset=True, fused_first_item_early=True, fused_gate_params_with_logits=True,
          fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True, fused_k_ring_store_after_inverse=True,
          fused_kq_conv_unroll=True, fused_math_single_item=True, fused_next_item_tap_l2_prefetch=True,
          fused_prewait_history_max_waves=0, fused_u_pad_constant_copy=True, fused_v_addr='warp_uniform',
          fused_v_conv_32_lanes=True, fused_v_conv_unmasked_store=True)),
        (401, 560, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _FORM_KUSADW),
        (561, 1040, _FUSED_NOHIST_LATENCY | _KQ_UNROLL
         | dict(fused_unified_history_staging=False,
          fused_v_conv_unmasked_store=False) | _PTXAS_O2 | dict(fused_conv_defer_wrap=True,
          fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True, fused_kq_conv_tap_major=2,
          fused_math_single_item=True, fused_v_addr='warp_uniform')),
        (1041, 1120, _FUSED_EARLY_HISTMATH | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
         | _KQ_PINGPONG_OFF
         | dict(fused_next_item_tap_l2_prefetch=False, fused_unified_history_staging=False,
                fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True, fused_conv_weight_lane_offset=True,
                 fused_first_item_early=True, fused_gate_params_with_logits=True, fused_k_ring_addr_per_store=True,
                 fused_k_ring_store_after_inverse=True, fused_kq_conv_rolled_partial=True, fused_kq_conv_tap_major=2,
                 fused_kq_conv_unroll=True, fused_math_single_item=True, fused_next_item_tap_l2_prefetch=True,
                 fused_prewait_history_max_waves=0, fused_ptxas_o2=True, fused_u_pad_constant_copy=True,
                 fused_unified_history_staging=False, fused_v_addr='warp_uniform', fused_v_conv_32_lanes=True,
                 fused_v_conv_unmasked_store=False)),
        (1121, 2400, _FUSED_EARLY_HISTMATH | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_PINGPONG_OFF
         | dict(fused_next_item_tap_l2_prefetch=False) | dict(fused_conv_defer_wrap=True,
          fused_k_ring_addr_per_store=True, fused_kq_conv_tap_major=2, fused_prewait_history_max_waves=0,
          fused_v_addr='warp_uniform')),
        (2401, 2560, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
         | dict(fused_k_ring_store_after_inverse=False, fused_unified_history_staging=False,
                fused_v_conv_32_lanes=False)),
        (2561, 8960, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
         | dict(fused_unified_history_staging=False,
          fused_v_conv_32_lanes=False) | _FORM_KSSADW | dict(fused_conv_defer_wrap=True,
          fused_conv_weight_lane_offset=True, fused_first_item_early=False, fused_gate_params_with_logits=True,
          fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True,
          fused_k_ring_store_after_inverse=False, fused_kq_conv_pingpong=False, fused_kq_conv_rolled_partial=True,
          fused_kq_conv_unroll=True, fused_next_item_tap_l2_prefetch=True, fused_prewait_history_max_waves=0,
          fused_u_pad_constant_copy=True, fused_unified_history_staging=False, fused_v_addr='warp_uniform',
          fused_v_conv_32_lanes=False, fused_v_conv_unmasked_store=True)),
        (8961, _UNBOUNDED, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
         | dict(fused_k_ring_store_after_inverse=False, fused_unified_history_staging=False,
                fused_v_conv_32_lanes=False) | _FORM_KS | dict(fused_conv_defer_wrap=True, fused_first_item_early=False,
                 fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True, fused_v_addr='warp_uniform')),
    ),
    8: (
        (1, 280, _FUSED_NOHIST_BRANCHLESS_LATENCY),
        (281, 480, _FUSED_NOHIST_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF | _FORM_KS | dict(fused_conv_defer_wrap=True,
         fused_k_ring_addr_per_store=True, fused_math_single_item=True, fused_unified_history_staging=True,
         fused_v_addr='solve')),
        (481, 1160, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_conv_defer_wrap=True)),
        (1161, 2240, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_v_conv_unmasked_store=False) | dict(fused_conv_defer_wrap=True,
          fused_conv_weight_lane_offset=True, fused_first_item_early=True, fused_gate_params_with_logits=True,
          fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True, fused_k_ring_store_after_inverse=True,
          fused_next_item_tap_l2_prefetch=False, fused_prewait_history_on_math_warp=True,
          fused_state_evict_first='waves', fused_u_pad_constant_copy=True, fused_unified_history_staging=True,
          fused_v_addr='solve', fused_v_conv_32_lanes=True, fused_v_conv_unmasked_store=False)),
        (2241, 2880, _FUSED_EARLY_HISTMATH | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_state_evict_first="waves", fused_v_conv_unmasked_store=False) | dict(fused_conv_defer_wrap=True,
          fused_k_ring_addr_per_store=True, fused_next_item_tap_l2_prefetch=False, fused_unified_history_staging=True,
          fused_v_addr='solve')),
        (2881, 8960,
         _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_v_conv_unmasked_store=False) | dict(fused_conv_defer_wrap=True,
         fused_conv_weight_lane_offset=True, fused_first_item_early=True, fused_gate_params_with_logits=True,
         fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True, fused_k_ring_store_after_inverse=True,
         fused_next_item_tap_l2_prefetch=False, fused_prewait_history_on_math_warp=True,
         fused_state_evict_first='waves', fused_u_pad_constant_copy=True, fused_unified_history_staging=True,
         fused_v_addr='solve', fused_v_conv_32_lanes=True, fused_v_conv_unmasked_store=False)),
        (8961, _UNBOUNDED, _FUSED_NOHIST_BRANCHLESS_LATENCY
         | dict(fused_k_ring_store_after_inverse=False,
          fused_v_conv_unmasked_store=False) | dict(fused_conv_defer_wrap=True, fused_v_conv_unmasked_store=True)),
    ),
}
# T -> H -> ((lo, hi, knobs), ...): an H's own knob sets, ahead of the shared ones at their items.
_B200_FUSED_KNOBS_BY_H = {
    1: {
        80: (
            (241, 320, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=True, fused_first_item_early=False)),
            (1041, 1120, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
            (1281, 1680, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_first_item_early=False)),
            (1681, 2320, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
        ),
        40: (
            (961, 1120, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_first_item_early=False) | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
              fused_v_addr='solve')),
            (3841, 7680, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_state_evict_first="waves", fused_first_item_early=False) | dict(fused_conv_defer_wrap=True,
              fused_k_ring_addr_per_store=True, fused_math_single_item=True, fused_v_addr='warp_uniform',
              fused_v_weights_wait_late=True)),
        ),
        20: (
            (321, 580, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_v_conv_32_lanes=False)),
            (581, 1600, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=False, fused_state_evict_first="waves",
                    fused_first_item_early=False)),
            (5761, 7680, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_state_evict_first="waves", fused_first_item_early=False)),
        ),
        10: (
            (281, 320, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=True, fused_first_item_early=False)),
            (801, 960, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=False, fused_state_evict_first="waves",
                    fused_first_item_early=False)),
            (961, _UNBOUNDED, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_state_evict_first="waves", fused_first_item_early=False, fused_v_conv_unmasked_store=False)),
        ),
    },
    2: {
        80: (
            (81, 160, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_first_item_early=False) | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
              fused_kq_conv_tap_major=2, fused_v_addr='warp_uniform')),
            (10881, 30720, _FUSED_NOHIST_BRANCHLESS_LATENCY
             | dict(fused_kq_conv_unmasked_full_window=True, fused_state_evict_first="waves",
                    fused_first_item_early=False, fused_next_item_tap_l2_prefetch=False)
                     | dict(fused_conv_defer_wrap=True, fused_gate_tables_on_math_warp=True,
                     fused_k_ring_addr_per_store=True, fused_math_single_item=True,
                     fused_next_item_tap_l2_prefetch=True, fused_v_addr='warp_uniform',
                     fused_v_weights_wait_late=True)),
        ),
        40: (
            (121, 160, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_first_item_early=False) | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
              fused_kq_conv_tap_major=2, fused_v_addr='warp_uniform')),
            (521, 600, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_conv_defer_wrap=True, fused_first_item_early=False, fused_k_ring_addr_per_store=True,
             fused_kq_conv_rolled_partial=True, fused_kq_conv_tap_major=2, fused_v_addr='warp_uniform')),
            (601, 640, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=False, fused_state_evict_first="waves",
                    fused_first_item_early=False) | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
                     fused_math_single_item=True, fused_v_addr='solve', fused_v_weights_wait_late=True)),
            (3201, 4160, _FUSED_NOHIST_BRANCHLESS_LATENCY
             | dict(fused_kq_conv_unmasked_full_window=True, fused_state_evict_first="waves",
                    fused_first_item_early=False, fused_next_item_tap_l2_prefetch=False)),
        ),
        20: (
            (161, 220, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True, fused_first_item_early=False,
              fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True, fused_kq_conv_tap_major=2,
              fused_v_addr='warp_uniform', fused_v_conv_32_lanes=True)),
        ),
        10: (
            (1, 40, _FUSED_EARLY_NOHIST_MATHTAB
             | dict(fused_k_ring_store_after_inverse=True, fused_conv_weight_lane_offset=True) | _FORM_WL
              | dict(fused_conv_defer_wrap=True, fused_first_item_early=False, fused_k_ring_addr_per_store=True,
              fused_kq_conv_rolled_partial=True, fused_kq_conv_tap_major=2, fused_v_addr='warp_uniform',
              fused_v_conv_32_lanes=True)),
            (161, 280, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=True) | dict(fused_conv_defer_wrap=True,
              fused_first_item_early=False, fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True,
              fused_kq_conv_tap_major=2, fused_v_addr='warp_uniform')),
            (561, 640, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=False, fused_state_evict_first="waves",
                    fused_first_item_early=False) | dict(fused_conv_row_mask=True,
                     fused_kq_conv_unmasked_full_window=False)),
        ),
    },
    3: {
        80: (
            (1, 80, _FUSED_EARLY_HISTMATH | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_conv_engine="registers")),
            (201, 240, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=True, fused_first_item_early=False)),
            (481, 800, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=True, fused_first_item_early=False)
              | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_kq_conv_tap_major=2,
              fused_math_single_item=True, fused_v_addr='warp_uniform')),
            (1121, 1240, _FUSED_EARLY_HISTMATH | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=True, fused_first_item_early=False,
                    fused_gate_tables_on_math_warp=True) | dict(fused_conv_defer_wrap=True,
                     fused_k_ring_addr_per_store=True, fused_kq_conv_tap_major=2, fused_next_item_tap_l2_prefetch=False,
                     fused_v_addr='warp_uniform', fused_v_weights_wait_late=True)),
        ),
        40: (
            (521, 720, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=True) | dict(fused_conv_defer_wrap=True,
              fused_first_item_early=False, fused_k_ring_addr_per_store=True, fused_kq_conv_pingpong=True,
              fused_v_addr='solve')),
            (1201, 1240, _FUSED_NOHIST_LATENCY
             | dict(fused_kq_conv_unmasked_full_window=True, fused_next_item_tap_l2_prefetch=False)),
        ),
        20: (
            (121, 200, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=True) | dict(fused_conv_row_mask=True,
              fused_conv_weight_lane_offset=True, fused_first_item_early=False, fused_gate_params_with_logits=True,
              fused_gate_tables_on_math_warp=True, fused_inverse_branchless_select=True,
              fused_k_ring_addr_per_store=True, fused_k_ring_store_after_inverse=True, fused_kq_conv_pingpong=True,
              fused_kq_conv_tap_major=2, fused_kq_conv_unmasked_full_window=False, fused_math_single_item=True,
              fused_next_item_tap_l2_prefetch=True, fused_prewait_history_max_waves=0, fused_u_pad_constant_copy=True,
              fused_v_addr='warp_uniform', fused_v_conv_32_lanes=True, fused_v_conv_unmasked_store=True)),
            (541, 580, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=True) | dict(fused_conv_row_mask=True,
              fused_first_item_early=False, fused_k_ring_addr_per_store=True, fused_kq_conv_pingpong=True,
              fused_kq_conv_tap_major=2, fused_kq_conv_unmasked_full_window=False, fused_math_single_item=True,
              fused_v_addr='warp_uniform')),
            (581, 620, _FUSED_EARLY | _FUSED_BRANCHLESS_INV
             | dict(fused_k_ring_store_after_inverse=True, fused_unified_history_staging=False,
                    fused_v_conv_32_lanes=True) | dict(fused_checkpoint_split=True, fused_conv_defer_wrap=True,
                     fused_k_ring_addr_per_store=True, fused_v_addr='warp_uniform')),
            (621, 800, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=True, fused_state_evict_first="always",
                    fused_first_item_early=False) | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
                     fused_kq_conv_tap_major=2, fused_next_item_tap_l2_prefetch=False, fused_v_addr='warp_uniform',
                     fused_v_weights_wait_late=True)),
        ),
        10: (
            (101, 200, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=True) | dict(fused_conv_weight_lane_offset=True,
              fused_first_item_early=False, fused_gate_params_with_logits=True, fused_gate_tables_on_math_warp=True,
              fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True,
              fused_k_ring_store_after_inverse=True, fused_kq_conv_unmasked_full_window=True,
              fused_next_item_tap_l2_prefetch=True, fused_prewait_history_max_waves=0, fused_u_pad_constant_copy=True,
              fused_v_addr='solve', fused_v_conv_32_lanes=True, fused_v_conv_unmasked_store=True)),
            (321, 520, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=True, fused_first_item_early=False)
              | dict(fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
        ),
    },
    4: {
        80: (
            (1, 160, _FUSED_EARLY_NOHIST_MATHTAB | dict(fused_first_item_early=False)),
            (241, 560, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_kq_conv_tap_major=2,
             fused_v_addr='warp_uniform')),
            (14081, 30720, _FUSED_NOHIST_BRANCHLESS_LATENCY
             | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True,
              fused_conv_weight_lane_offset=True, fused_first_item_early=True, fused_gate_params_with_logits=True,
              fused_gate_tables_on_math_warp=True, fused_inverse_branchless_select=True,
              fused_k_ring_addr_per_store=True, fused_k_ring_store_after_inverse=True, fused_kq_conv_tap_major=2,
              fused_next_item_tap_l2_prefetch=True, fused_prewait_history_max_waves=0, fused_u_pad_constant_copy=True,
              fused_v_addr='warp_uniform', fused_v_conv_32_lanes=True, fused_v_conv_unmasked_store=True)),
            (30721, _UNBOUNDED, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_pingpong=True) | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
              fused_kq_conv_tap_major=2, fused_unified_history_staging=False, fused_v_addr='warp_uniform')),
        ),
        40: (
            (361, 480, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_conv_weight_lane_offset=True, fused_first_item_early=True, fused_gate_params_with_logits=True,
             fused_gate_tables_on_math_warp=True, fused_inverse_branchless_select=True,
             fused_k_ring_addr_per_store=True, fused_k_ring_store_after_inverse=True,
             fused_next_item_tap_l2_prefetch=True, fused_prewait_history_max_waves=0,
             fused_prewait_history_on_math_warp=True, fused_u_pad_constant_copy=True, fused_v_addr='warp_uniform',
             fused_v_conv_32_lanes=True, fused_v_conv_unmasked_store=True)),
            (481, 560, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_prewait_history_on_math_warp=True) | dict(fused_k_ring_addr_per_store=True,
              fused_v_addr='warp_uniform')),
            (561, 680, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_pingpong=True, fused_unified_history_staging=False, fused_v_conv_32_lanes=False)
              | dict(fused_checkpoint_split=True, fused_conv_defer_wrap=True)),
            (681, 760, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF
             | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False)
              | dict(fused_checkpoint_split=True, fused_conv_defer_wrap=True, fused_conv_weight_lane_offset=True,
              fused_first_item_early=True, fused_gate_params_with_logits=True, fused_inverse_branchless_select=True,
              fused_k_ring_store_after_inverse=True, fused_kq_conv_pingpong=True, fused_next_item_tap_l2_prefetch=True,
              fused_u_pad_constant_copy=True, fused_unified_history_staging=False, fused_v_conv_32_lanes=False,
              fused_v_conv_unmasked_store=True)),
            (1121, 1160, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
             | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True,
              fused_conv_weight_lane_offset=True, fused_first_item_early=False, fused_gate_params_with_logits=True,
              fused_gate_tables_on_math_warp=True, fused_inverse_branchless_select=True,
              fused_k_ring_addr_per_store=True, fused_k_ring_store_after_inverse=True,
              fused_next_item_tap_l2_prefetch=True, fused_prewait_history_max_waves=0, fused_u_pad_constant_copy=True,
              fused_unified_history_staging=False, fused_v_addr='solve', fused_v_conv_32_lanes=False,
              fused_v_conv_unmasked_store=True)),
            (12801, 14080, _FUSED_NOHIST_BRANCHLESS_LATENCY
             | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True,
              fused_first_item_early=False, fused_gate_tables_on_math_warp=True, fused_k_ring_addr_per_store=True,
              fused_v_addr='solve')),
            (14081, 17920, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
             | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True,
              fused_gate_tables_on_math_warp=True, fused_k_ring_addr_per_store=True, fused_v_addr='solve',
              fused_v_conv_32_lanes=True)),
            (17921, _UNBOUNDED, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_pingpong=True) | dict(fused_conv_defer_wrap=True, fused_conv_weight_lane_offset=True,
              fused_first_item_early=True, fused_gate_params_with_logits=True, fused_gate_tables_on_math_warp=True,
              fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True,
              fused_k_ring_store_after_inverse=True, fused_kq_conv_pingpong=False, fused_kq_conv_unroll=True,
              fused_next_item_tap_l2_prefetch=True, fused_prewait_history_max_waves=0, fused_u_pad_constant_copy=True,
              fused_unified_history_staging=False, fused_v_addr='solve', fused_v_conv_32_lanes=True,
              fused_v_conv_unmasked_store=True)),
        ),
        20: (
            (521, 580, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_prewait_history_on_math_warp=True)
             | dict(fused_conv_row_mask=True, fused_first_item_early=False, fused_gate_params_with_logits=True,
             fused_k_ring_addr_per_store=True, fused_kq_conv_unmasked_full_window=False, fused_math_single_item=True,
             fused_v_addr='solve', fused_v_conv_32_lanes=False)),
            (961, 1140, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_conv_defer_wrap=True,
             fused_k_ring_addr_per_store=True, fused_v_addr='solve', fused_v_weights_wait_late=True)),
        ),
        10: (
            (561, 640, _FUSED_EARLY | _FUSED_BRANCHLESS_INV
             | dict(fused_k_ring_store_after_inverse=True, fused_unified_history_staging=False) | _FORM_QM
              | dict(fused_checkpoint_split=True, fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
              fused_kq_conv_tap_major=2, fused_v_addr='solve')),
            (641, 720, _FUSED_EARLY | _FUSED_BRANCHLESS_INV
             | dict(fused_k_ring_store_after_inverse=True, fused_unified_history_staging=False)
              | dict(fused_checkpoint_split=True, fused_conv_defer_wrap=True, fused_conv_row_mask=True,
              fused_first_item_early=True, fused_gate_params_with_logits=True, fused_inverse_branchless_select=True,
              fused_k_ring_addr_per_store=True, fused_k_ring_store_after_inverse=True, fused_kq_conv_tap_major=2,
              fused_kq_conv_unmasked_full_window=False, fused_unified_history_staging=False, fused_v_addr='solve')),
            (1061, 1120, _FUSED_EARLY | _FUSED_BRANCHLESS_INV
             | dict(fused_k_ring_store_after_inverse=True, fused_unified_history_staging=False)),
        ),
    },
    5: {
        80: (
            (81, 160, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF | dict(fused_conv_defer_wrap=True,
             fused_math_single_item=True)),
            (241, 320, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
             | _KQ_PINGPONG_OFF | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False)
              | dict(fused_conv_defer_wrap=True, fused_conv_weight_lane_offset=True, fused_first_item_early=True,
              fused_gate_params_with_logits=True, fused_inverse_branchless_select=True,
              fused_k_ring_store_after_inverse=True, fused_kq_conv_pingpong=False, fused_math_single_item=True,
              fused_next_item_tap_l2_prefetch=True, fused_prewait_history_max_waves=0, fused_u_pad_constant_copy=True,
              fused_v_conv_32_lanes=True, fused_v_conv_unmasked_store=True)),
            (321, 480, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_conv_weight_lane_offset=True,
             fused_first_item_early=True, fused_gate_params_with_logits=True, fused_k_ring_addr_per_store=True,
             fused_k_ring_store_after_inverse=True, fused_math_single_item=True, fused_next_item_tap_l2_prefetch=True,
             fused_prewait_history_max_waves=0, fused_u_pad_constant_copy=True, fused_v_addr='warp_uniform',
             fused_v_conv_32_lanes=True, fused_v_conv_unmasked_store=True)),
            (481, 560, _FUSED_NOHIST_LATENCY | dict(fused_k_ring_addr_per_store=True, fused_math_single_item=True,
             fused_v_addr='warp_uniform')),
            (581, 720, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_conv_weight_lane_offset=True,
             fused_first_item_early=True, fused_gate_params_with_logits=True, fused_k_ring_addr_per_store=True,
             fused_k_ring_store_after_inverse=True, fused_math_single_item=True, fused_next_item_tap_l2_prefetch=True,
             fused_prewait_history_max_waves=0, fused_u_pad_constant_copy=True, fused_v_addr='warp_uniform',
             fused_v_conv_32_lanes=True, fused_v_conv_unmasked_store=True)),
            (721, 1200, _FUSED_NOHIST_LATENCY | dict(fused_next_item_tap_l2_prefetch=False)
             | dict(fused_conv_defer_wrap=True, fused_conv_weight_lane_offset=True, fused_first_item_early=True,
             fused_gate_params_with_logits=True, fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True,
             fused_k_ring_store_after_inverse=True, fused_kq_conv_pingpong=False, fused_kq_conv_unroll=True,
             fused_next_item_tap_l2_prefetch=True, fused_prewait_history_max_waves=0, fused_u_pad_constant_copy=True,
             fused_unified_history_staging=False, fused_v_addr='solve', fused_v_conv_32_lanes=False,
             fused_v_conv_unmasked_store=True)),
            (25601, _UNBOUNDED, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
             | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True,
              fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
        ),
        40: (
            (241, 280, _FUSED_EARLY_NOHIST_MATHTAB
             | dict(fused_k_ring_store_after_inverse=True, fused_conv_weight_lane_offset=True)
              | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_v_addr='warp_uniform')),
            (561, 580, _FUSED_EARLY | _FUSED_BRANCHLESS_INV
             | dict(fused_k_ring_store_after_inverse=True, fused_unified_history_staging=False)),
            (761, 960, _FUSED_NOHIST_LATENCY | dict(fused_next_item_tap_l2_prefetch=False)),
            (1161, 1180, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF
             | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False)),
            (14081, 17920, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
             | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True,
              fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
        ),
        20: (
            (101, 120, _FUSED_EARLY_NOHIST | dict(fused_conv_defer_wrap=True, fused_conv_weight_lane_offset=True,
             fused_first_item_early=False, fused_gate_params_with_logits=True, fused_gate_tables_on_math_warp=True,
             fused_k_ring_addr_per_store=True, fused_k_ring_store_after_inverse=True, fused_prewait_history_max_waves=0,
             fused_v_addr='solve')),
            (121, 160, _FUSED_EARLY_NOHIST_MATHTAB
             | dict(fused_k_ring_store_after_inverse=True, fused_conv_weight_lane_offset=True)
              | dict(fused_conv_defer_wrap=True, fused_first_item_early=False, fused_k_ring_addr_per_store=True,
              fused_v_addr='solve')),
            (201, 240, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
             | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True,
              fused_conv_weight_lane_offset=True, fused_first_item_early=False, fused_gate_params_with_logits=True,
              fused_gate_tables_on_math_warp=True, fused_k_ring_addr_per_store=True,
              fused_k_ring_store_after_inverse=True, fused_prewait_history_max_waves=0, fused_v_addr='solve')),
            (501, 560, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_conv_defer_wrap=True,
             fused_conv_weight_lane_offset=True, fused_first_item_early=True, fused_gate_params_with_logits=True,
             fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True,
             fused_k_ring_store_after_inverse=True, fused_kq_conv_pingpong=False, fused_kq_conv_unroll=True,
             fused_next_item_tap_l2_prefetch=False, fused_prewait_history_max_waves=0, fused_u_pad_constant_copy=True,
             fused_unified_history_staging=True, fused_v_addr='solve', fused_v_conv_32_lanes=False,
             fused_v_conv_unmasked_store=True)),
            (641, 1120, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
             | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True,
              fused_k_ring_addr_per_store=True, fused_next_item_tap_l2_prefetch=False,
              fused_unified_history_staging=True, fused_v_addr='solve')),
        ),
        10: (
            (81, 100, _FUSED_EARLY_NOHIST_MATHTAB
             | dict(fused_k_ring_store_after_inverse=True, fused_conv_weight_lane_offset=True)
              | dict(fused_conv_defer_wrap=True, fused_first_item_early=False, fused_k_ring_addr_per_store=True,
              fused_kq_conv_tap_major=2, fused_v_addr='warp_uniform')),
            (151, 240, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
             | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False)
              | dict(fused_conv_defer_wrap=True)),
            (321, 480, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
             | _KQ_PINGPONG_OFF | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False)),
            (561, 640, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _KQ_PINGPONG_OFF
             | dict(fused_k_ring_store_after_inverse=True, fused_unified_history_staging=False)
              | dict(fused_checkpoint_split=True, fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
              fused_kq_conv_tap_major=2, fused_math_single_item=True, fused_unified_history_staging=True,
              fused_v_addr='warp_uniform')),
            (641, 680, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
             | _KQ_PINGPONG_OFF | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False)
              | dict(fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
        ),
    },
    6: {
        80: (
            (221, 360, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
             | _KQ_PINGPONG_OFF | dict(fused_state_evict_first="waves",
              fused_next_item_tap_l2_prefetch=False) | dict(fused_conv_defer_wrap=True,
              fused_k_ring_addr_per_store=True, fused_v_addr='warp_uniform')),
            (561, 5120, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF
             | dict(fused_unified_history_staging=False) | dict(fused_conv_defer_wrap=True,
              fused_conv_weight_lane_offset=True, fused_first_item_early=True, fused_gate_params_with_logits=True,
              fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True,
              fused_k_ring_store_after_inverse=False, fused_kq_conv_pingpong=False,
              fused_next_item_tap_l2_prefetch=True, fused_prewait_history_max_waves=0, fused_u_pad_constant_copy=True,
              fused_unified_history_staging=False, fused_v_addr='solve', fused_v_conv_32_lanes=True,
              fused_v_conv_unmasked_store=True)),
            (5121, 8960, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF
             | dict(fused_k_ring_store_after_inverse=False,
              fused_unified_history_staging=False) | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
              fused_v_addr='solve')),
            (25601, 28160, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_PINGPONG_OFF
             | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True,
              fused_conv_weight_lane_offset=True, fused_first_item_early=True, fused_gate_params_with_logits=True,
              fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True,
              fused_k_ring_store_after_inverse=False, fused_kq_conv_pingpong=False,
              fused_next_item_tap_l2_prefetch=True, fused_prewait_history_max_waves=0, fused_u_pad_constant_copy=True,
              fused_unified_history_staging=False, fused_v_addr='solve', fused_v_conv_32_lanes=True,
              fused_v_conv_unmasked_store=True)),
        ),
        40: (
            (161, 220, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF | dict(fused_conv_defer_wrap=True,
             fused_math_single_item=True)),
            (361, 400, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_conv_defer_wrap=True,
             fused_kq_conv_rolled_partial=True, fused_math_single_item=True)),
            (641, 720, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _KQ_PINGPONG_OFF
             | dict(fused_k_ring_store_after_inverse=True,
              fused_unified_history_staging=False) | dict(fused_checkpoint_split=True, fused_conv_defer_wrap=True,
              fused_next_item_tap_l2_prefetch=True)),
            (721, 840,
             _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF | dict(fused_unified_history_staging=False)
              | dict(fused_conv_defer_wrap=True,
             fused_conv_weight_lane_offset=True, fused_first_item_early=True, fused_gate_params_with_logits=True,
             fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True,
             fused_k_ring_store_after_inverse=True, fused_kq_conv_pingpong=False, fused_kq_conv_unroll=True,
             fused_next_item_tap_l2_prefetch=True, fused_prewait_history_max_waves=0, fused_u_pad_constant_copy=True,
             fused_unified_history_staging=False, fused_v_addr='solve', fused_v_conv_32_lanes=True,
             fused_v_conv_unmasked_store=True)),
            (4481, 5120, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF
             | dict(fused_unified_history_staging=False) | dict(fused_conv_defer_wrap=True,
              fused_k_ring_addr_per_store=True, fused_kq_conv_unroll=True, fused_v_addr='solve')),
        ),
        20: (
            (1, 140,
             _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _FORM_WL
              | dict(fused_conv_defer_wrap=True,
             fused_conv_weight_lane_offset=True, fused_first_item_early=False, fused_gate_params_with_logits=True,
             fused_gate_tables_on_math_warp=True, fused_inverse_branchless_select=True,
             fused_k_ring_addr_per_store=True, fused_k_ring_store_after_inverse=True, fused_kq_conv_pingpong=False,
             fused_kq_conv_unroll=True, fused_next_item_tap_l2_prefetch=False, fused_prewait_history_max_waves=0,
             fused_state_evict_first='waves', fused_u_pad_constant_copy=True, fused_v_addr='warp_uniform',
             fused_v_conv_32_lanes=True, fused_v_conv_unmasked_store=True)),
            (141, 160, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
             | _KQ_PINGPONG_OFF | dict(fused_state_evict_first="waves",
              fused_next_item_tap_l2_prefetch=False) | dict(fused_conv_defer_wrap=True, fused_first_item_early=False,
              fused_k_ring_addr_per_store=True, fused_v_addr='warp_uniform')),
            (361, 580, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF | dict(fused_conv_defer_wrap=True,
             fused_conv_weight_lane_offset=True, fused_first_item_early=False, fused_gate_params_with_logits=True,
             fused_gate_tables_on_math_warp=True, fused_inverse_branchless_select=True,
             fused_k_ring_addr_per_store=True, fused_k_ring_store_after_inverse=True, fused_kq_conv_pingpong=False,
             fused_kq_conv_unroll=True, fused_next_item_tap_l2_prefetch=False, fused_prewait_history_max_waves=0,
             fused_state_evict_first='waves', fused_u_pad_constant_copy=True, fused_v_addr='warp_uniform',
             fused_v_conv_32_lanes=True, fused_v_conv_unmasked_store=True)),
        ),
        10: (
            (1, 20,
             _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _FORM_WL
              | dict(fused_conv_defer_wrap=True,
             fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
            (21, 140,
             _FUSED_EARLY_NOHIST_MATHTAB | dict(fused_first_item_early=False) | dict(fused_conv_defer_wrap=True,
             fused_conv_row_mask=True, fused_conv_weight_lane_offset=True, fused_first_item_early=False,
             fused_gate_params_with_logits=True, fused_gate_tables_on_math_warp=True,
             fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True,
             fused_k_ring_store_after_inverse=True, fused_kq_conv_pingpong=False, fused_kq_conv_unroll=True,
             fused_next_item_tap_l2_prefetch=False, fused_prewait_history_max_waves=0, fused_state_evict_first='waves',
             fused_u_pad_constant_copy=True, fused_v_addr='solve', fused_v_conv_32_lanes=True,
             fused_v_conv_unmasked_store=True)),
            (141, 150, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
             | _KQ_PINGPONG_OFF | dict(fused_state_evict_first="waves",
              fused_next_item_tap_l2_prefetch=False) | dict(fused_conv_defer_wrap=True, fused_conv_row_mask=True,
              fused_first_item_early=False, fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
            (151, 320, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_conv_defer_wrap=True, fused_conv_row_mask=True,
             fused_conv_weight_lane_offset=True, fused_first_item_early=False, fused_gate_params_with_logits=True,
             fused_gate_tables_on_math_warp=True, fused_inverse_branchless_select=True,
             fused_k_ring_addr_per_store=True, fused_k_ring_store_after_inverse=True, fused_kq_conv_pingpong=False,
             fused_kq_conv_unroll=True, fused_next_item_tap_l2_prefetch=False, fused_prewait_history_max_waves=0,
             fused_state_evict_first='waves', fused_u_pad_constant_copy=True, fused_v_addr='solve',
             fused_v_conv_32_lanes=True, fused_v_conv_unmasked_store=True)),
            (321, 480, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
             | _KQ_PINGPONG_OFF | dict(fused_state_evict_first="waves",
              fused_next_item_tap_l2_prefetch=False) | dict(fused_conv_defer_wrap=True,
              fused_gate_tables_on_math_warp=False, fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True,
              fused_v_addr='warp_uniform')),
            (5121, _UNBOUNDED, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | _KQ_UNROLL | _KQ_PINGPONG_OFF
             | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False)),
        ),
    },
    7: {
        80: (
            (1, 40, _FUSED_NOHIST_LATENCY),
            (241, 560, _FUSED_NOHIST_LATENCY | _KQ_UNROLL
             | dict(fused_unified_history_staging=False,
              fused_v_conv_unmasked_store=False) | _FORM_KUSADW | dict(fused_conv_defer_wrap=True,
              fused_conv_weight_lane_offset=True, fused_first_item_early=True, fused_gate_params_with_logits=True,
              fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True,
              fused_k_ring_store_after_inverse=True, fused_kq_conv_pingpong=False, fused_kq_conv_tap_major=2,
              fused_kq_conv_unroll=True, fused_next_item_tap_l2_prefetch=False, fused_prewait_history_max_waves=0,
              fused_state_evict_first='always', fused_u_pad_constant_copy=True, fused_v_addr='solve',
              fused_v_conv_32_lanes=True, fused_v_conv_unmasked_store=True)),
            (2001, 2400, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
             | dict(fused_next_item_tap_l2_prefetch=False) | _FORM_KS | dict(fused_conv_defer_wrap=True,
              fused_k_ring_addr_per_store=True, fused_kq_conv_tap_major=2, fused_state_evict_first='always',
              fused_v_addr='solve')),
            (2561, 8960, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
             | dict(fused_k_ring_store_after_inverse=False, fused_unified_history_staging=False,
                    fused_v_conv_32_lanes=False) | _FORM_KS | dict(fused_conv_defer_wrap=True,
                     fused_first_item_early=False, fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True,
                     fused_v_addr='warp_uniform')),
        ),
        40: (
            (1, 40, _FUSED_NOHIST_LATENCY | dict(fused_conv_defer_wrap=True, fused_math_single_item=True,
             fused_v_weights_wait_late=True)),
            (161, 280, _FUSED_NOHIST_LATENCY | _KQ_UNROLL
             | dict(fused_unified_history_staging=False,
              fused_v_conv_unmasked_store=False) | _FORM_KUSADW | dict(fused_checkpoint_split=True,
              fused_conv_defer_wrap=True, fused_conv_weight_lane_offset=True, fused_first_item_early=True,
              fused_gate_params_with_logits=True, fused_inverse_branchless_select=True,
              fused_k_ring_addr_per_store=True, fused_k_ring_store_after_inverse=True,
              fused_kq_conv_rolled_partial=True, fused_kq_conv_unroll=True, fused_math_single_item=True,
              fused_next_item_tap_l2_prefetch=True, fused_u_pad_constant_copy=True, fused_v_addr='solve',
              fused_v_conv_32_lanes=True, fused_v_conv_unmasked_store=False, fused_v_weights_wait_late=True)),
            (561, 640, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
             | dict(fused_v_conv_unmasked_store=False) | dict(fused_checkpoint_split=True, fused_conv_defer_wrap=True,
              fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True, fused_math_single_item=True,
              fused_v_addr='solve', fused_v_weights_wait_late=True)),
            (801, 840,
             _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL | dict(fused_first_item_early=True)
              | dict(fused_checkpoint_split=True,
             fused_conv_defer_wrap=True, fused_gate_params_with_logits=True, fused_k_ring_addr_per_store=True,
             fused_kq_conv_rolled_partial=True, fused_state_evict_first='always', fused_v_addr='warp_uniform')),
            (841, 880, _FUSED_NOHIST_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
             | dict(fused_next_item_tap_l2_prefetch=False) | _FORM_KSSADW | dict(fused_checkpoint_split=True,
              fused_conv_defer_wrap=True, fused_conv_weight_lane_offset=True, fused_first_item_early=True,
              fused_gate_params_with_logits=True, fused_inverse_branchless_select=True,
              fused_k_ring_addr_per_store=True, fused_k_ring_store_after_inverse=True,
              fused_kq_conv_rolled_partial=True, fused_kq_conv_unroll=True, fused_next_item_tap_l2_prefetch=True,
              fused_state_evict_first='always', fused_u_pad_constant_copy=True, fused_v_addr='warp_uniform',
              fused_v_conv_32_lanes=True, fused_v_conv_unmasked_store=True)),
            (1001, 1160, _FUSED_EARLY_HISTMATH | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
             | _KQ_PINGPONG_OFF
             | dict(fused_next_item_tap_l2_prefetch=False, fused_unified_history_staging=False,
                    fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True, fused_conv_weight_lane_offset=True,
                     fused_first_item_early=False, fused_gate_params_with_logits=True,
                     fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True,
                     fused_k_ring_store_after_inverse=False, fused_kq_conv_pingpong=False,
                     fused_kq_conv_rolled_partial=True, fused_kq_conv_unroll=True, fused_next_item_tap_l2_prefetch=True,
                     fused_prewait_history_max_waves=0, fused_u_pad_constant_copy=True,
                     fused_unified_history_staging=False, fused_v_addr='warp_uniform', fused_v_conv_32_lanes=False,
                     fused_v_conv_unmasked_store=True)),
            (1921, 2400, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
             | dict(fused_k_ring_store_after_inverse=False, fused_unified_history_staging=False,
                    fused_v_conv_32_lanes=False) | _FORM_KS | dict(fused_conv_defer_wrap=True,
                     fused_first_item_early=False, fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True,
                     fused_v_addr='warp_uniform')),
            (5121, 8960, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
             | dict(fused_k_ring_store_after_inverse=False, fused_unified_history_staging=False,
                    fused_v_conv_32_lanes=False) | _FORM_KS | dict(fused_conv_defer_wrap=True,
                     fused_first_item_early=False, fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True,
                     fused_v_addr='warp_uniform')),
        ),
        20: (
            (41, 160,
             _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF | dict(fused_conv_defer_wrap=True,
             fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True, fused_math_single_item=True,
             fused_v_addr='solve')),
            (341, 400,
             _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF | dict(fused_conv_defer_wrap=True,
             fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True, fused_math_single_item=True,
             fused_v_addr='solve')),
            (561, 580,
             _FUSED_NOHIST_LATENCY | _KQ_UNROLL | dict(fused_v_conv_unmasked_store=False) | _FORM_KSSADW
              | dict(fused_conv_defer_wrap=True,
             fused_conv_weight_lane_offset=True, fused_first_item_early=True, fused_gate_params_with_logits=True,
             fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True,
             fused_k_ring_store_after_inverse=True, fused_kq_conv_pingpong=False, fused_kq_conv_rolled_partial=True,
             fused_kq_conv_unroll=True, fused_math_single_item=True, fused_next_item_tap_l2_prefetch=True,
             fused_prewait_history_max_waves=0, fused_u_pad_constant_copy=True, fused_v_addr='solve',
             fused_v_conv_32_lanes=True, fused_v_conv_unmasked_store=True)),
            (1041, 1120, _FUSED_NOHIST_LATENCY | _KQ_UNROLL
             | dict(fused_unified_history_staging=False, fused_v_conv_unmasked_store=False) | _PTXAS_O2),
            (1441, 1760, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
             | dict(fused_unified_history_staging=False,
              fused_v_conv_32_lanes=False) | _FORM_KS | dict(fused_conv_defer_wrap=True,
              fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True, fused_math_single_item=True,
              fused_v_addr='warp_uniform', fused_v_conv_32_lanes=True)),
            (2241, 2560, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
             | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False)),
        ),
        10: (
            (41, 80, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _FORM_KUSADW | dict(fused_conv_defer_wrap=True,
             fused_conv_weight_lane_offset=True, fused_first_item_early=True, fused_gate_params_with_logits=True,
             fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True,
             fused_k_ring_store_after_inverse=True, fused_kq_conv_pingpong=False, fused_kq_conv_rolled_partial=True,
             fused_kq_conv_unroll=True, fused_math_single_item=True, fused_next_item_tap_l2_prefetch=True,
             fused_prewait_history_max_waves=0, fused_u_pad_constant_copy=True, fused_v_addr='warp_uniform',
             fused_v_conv_32_lanes=True, fused_v_conv_unmasked_store=True)),
            (81, 290,
             _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF | _FORM_KS
              | dict(fused_conv_defer_wrap=True,
             fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True, fused_math_single_item=True,
             fused_v_addr='warp_uniform')),
            (321, 400, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF | _FORM_KUSADW),
            (401, 560,
             _FUSED_NOHIST_LATENCY | _KQ_UNROLL | dict(fused_v_conv_unmasked_store=False) | _FORM_KSSADW
              | dict(fused_conv_defer_wrap=True,
             fused_conv_weight_lane_offset=True, fused_first_item_early=True, fused_gate_params_with_logits=True,
             fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True,
             fused_k_ring_store_after_inverse=True, fused_kq_conv_pingpong=False, fused_kq_conv_unroll=True,
             fused_math_single_item=True, fused_next_item_tap_l2_prefetch=True, fused_prewait_history_max_waves=0,
             fused_u_pad_constant_copy=True, fused_v_addr='warp_uniform', fused_v_conv_32_lanes=True,
             fused_v_conv_unmasked_store=True)),
            (721, 800, _FUSED_NOHIST_BRANCHLESS_LATENCY | _FORM_KS | dict(fused_conv_defer_wrap=True,
             fused_k_ring_addr_per_store=True, fused_next_item_tap_l2_prefetch=False, fused_v_addr='warp_uniform')),
            (801, 1120, _FUSED_EARLY_HISTMATH | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
             | _KQ_PINGPONG_OFF | dict(fused_unified_history_staging=False,
              fused_v_conv_32_lanes=False) | _PTXAS_O2 | dict(fused_conv_defer_wrap=True,
              fused_k_ring_addr_per_store=True, fused_v_addr='solve', fused_v_conv_32_lanes=True)),
            (2401, 2560, _FUSED_EARLY_HISTMATH | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_PINGPONG_OFF
             | dict(fused_next_item_tap_l2_prefetch=False)),
            (8961, _UNBOUNDED, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
             | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False) | _PTXAS_O2),
        ),
    },
    8: {
        80: (
            (241, 280, _FUSED_NOHIST_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF),
            (1041, 1120, _FUSED_EARLY_NOHIST | _FUSED_BRANCHLESS_INV | _KQ_UNROLL
             | dict(fused_k_ring_store_after_inverse=True) | dict(fused_conv_defer_wrap=True,
              fused_conv_weight_lane_offset=True, fused_first_item_early=True, fused_gate_params_with_logits=True,
              fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True,
              fused_k_ring_store_after_inverse=True, fused_next_item_tap_l2_prefetch=False,
              fused_u_pad_constant_copy=True, fused_unified_history_staging=True, fused_v_addr='solve',
              fused_v_conv_32_lanes=True, fused_v_conv_unmasked_store=False, fused_v_weights_wait_late=True)),
            (1121, 2560, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_v_conv_unmasked_store=False) | dict(fused_conv_defer_wrap=True,
              fused_k_ring_addr_per_store=True, fused_next_item_tap_l2_prefetch=False,
              fused_unified_history_staging=True, fused_v_addr='solve', fused_v_weights_wait_late=True)),
            (2561, 2880,
             _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_v_conv_unmasked_store=False)
              | dict(fused_conv_defer_wrap=True,
             fused_conv_weight_lane_offset=True, fused_first_item_early=True, fused_gate_params_with_logits=True,
             fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True,
             fused_k_ring_store_after_inverse=True, fused_next_item_tap_l2_prefetch=False,
             fused_u_pad_constant_copy=True, fused_unified_history_staging=True, fused_v_addr='solve',
             fused_v_conv_32_lanes=True, fused_v_conv_unmasked_store=False, fused_v_weights_wait_late=True)),
            (35841, _UNBOUNDED,
             _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_k_ring_store_after_inverse=False)
              | dict(fused_conv_defer_wrap=True)),
        ),
        40: (
            (481, 560, _FUSED_NOHIST_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF | _FORM_KUSADW),
            (561, 640, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | dict(fused_checkpoint_split=True,
             fused_conv_defer_wrap=True, fused_v_weights_wait_late=True)),
            (961, 1080, _FUSED_EARLY_NOHIST | _FUSED_BRANCHLESS_INV | _KQ_UNROLL | dict(fused_conv_defer_wrap=True,
             fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
            (2241, 9280,
             _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_v_conv_unmasked_store=False)
              | dict(fused_conv_defer_wrap=True,
             fused_v_conv_unmasked_store=True)),
        ),
        20: (
            (261, 280,
             _FUSED_NOHIST_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF | _FORM_KSSADW | dict(fused_conv_defer_wrap=True,
             fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True, fused_unified_history_staging=True,
             fused_v_addr='solve')),
            (581, 640, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | dict(fused_checkpoint_split=True,
             fused_conv_defer_wrap=True)),
            (1121, 2240, _FUSED_EARLY_HISTMATH | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_state_evict_first="waves",
              fused_v_conv_unmasked_store=False) | dict(fused_conv_defer_wrap=True, fused_conv_weight_lane_offset=True,
              fused_first_item_early=True, fused_gate_params_with_logits=True, fused_inverse_branchless_select=True,
              fused_k_ring_addr_per_store=True, fused_k_ring_store_after_inverse=False,
              fused_kq_conv_rolled_partial=True, fused_next_item_tap_l2_prefetch=True,
              fused_prewait_history_max_waves=0, fused_u_pad_constant_copy=True, fused_unified_history_staging=True,
              fused_v_addr='solve', fused_v_conv_32_lanes=True, fused_v_conv_unmasked_store=False)),
            (4481, 5760, _FUSED_NOHIST_BRANCHLESS_LATENCY
             | dict(fused_k_ring_store_after_inverse=False,
              fused_v_conv_unmasked_store=False) | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
              fused_kq_conv_rolled_partial=True, fused_unified_history_staging=True, fused_v_addr='solve')),
        ),
        10: (
            (401, 480, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_checkpoint_split=True, fused_conv_defer_wrap=True,
             fused_conv_weight_lane_offset=True, fused_first_item_early=True, fused_gate_params_with_logits=True,
             fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True,
             fused_k_ring_store_after_inverse=True, fused_next_item_tap_l2_prefetch=False,
             fused_u_pad_constant_copy=True, fused_unified_history_staging=True, fused_v_addr='solve',
             fused_v_conv_32_lanes=True, fused_v_conv_unmasked_store=True)),
            (1121, 1200, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | dict(fused_checkpoint_split=True,
             fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_next_item_tap_l2_prefetch=False,
             fused_unified_history_staging=True, fused_v_addr='solve')),
            (1201, _UNBOUNDED, _FUSED_EARLY_HISTMATH | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_state_evict_first="waves",
              fused_v_conv_unmasked_store=False) | dict(fused_checkpoint_split=True, fused_conv_defer_wrap=True,
              fused_conv_weight_lane_offset=True, fused_first_item_early=True, fused_gate_params_with_logits=True,
              fused_inverse_branchless_select=True, fused_k_ring_addr_per_store=True,
              fused_k_ring_store_after_inverse=True, fused_next_item_tap_l2_prefetch=False,
              fused_u_pad_constant_copy=True, fused_unified_history_staging=True, fused_v_addr='solve',
              fused_v_conv_32_lanes=True, fused_v_conv_unmasked_store=True)),
        ),
    },
}

# ======================================================================================================== B300
# B300 (sm_103): separate rows shared by every H (B * H <= max_items).
_B300_SEP_T124 = (
    Row(80, _CONV_STATIC_CODEGEN, _GDP_COL_INV_EF),
    Row(560, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(640, _CONV_NOHINT_EARLY_TAPS_STATIC, _GDP_COL_INV_EF),
    Row(1200, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(2000, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(4640, dict(l2_store_hints=True, static_shape=True), _GDP_COL_INV_EF),
    Row(_UNBOUNDED, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
)
_B300_SEP_T3 = (
    Row(80, _CONV_STATIC_CODEGEN, _GDP_COL_INV_EF),
    Row(560, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(640, dict(l2_store_hints=True, static_shape=True), _GDP_COL_INV_EF),
    Row(960, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(1120, dict(l2_store_hints=True, static_shape=True), _GDP_COL_INV_EF),
    Row(1200, _CONV_NOHINT_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(1280, dict(l2_store_hints=True, static_shape=True), _GDP_COL_INV_EF),
    Row(1920, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(4320, _CONV_EARLY_TAPS_PREFETCH, _GDP_COL_INV_EF),
    Row(12800, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
    Row(17920, dict(_CONV_EARLY_TAPS, codegen_options=_CODEGEN_NO_UNSIGNED_MOD, conv_state_store_hint="none",
                    l2_prefetch_ahead=592), _GDP_COL_INV_BRANCHLESS),
    Row(_UNBOUNDED, dict(_CONV_EARLY_TAPS, conv_state_store_hint="none", l2_prefetch_ahead=592), _GDP_COL_INV_EF),
)
_B300_SEP_T567 = (
    Row(640, _CONV_EARLY_TAPS, _GDP_COL_INV),
    Row(720, _CONV_EARLY_TAPS_PREFETCH, _GDP_COL_INV),
    Row(1280, _CONV_EARLY_TAPS_VEC4, _GDP_COL_INV),
    Row(5040, _CONV_SMEM_NOHINT, _GDP_COL_INV),
    Row(15200, dict(l2_store_hints=True), _GDP_COL_INV),
    Row(_UNBOUNDED, _CONV_EARLY_TAPS, _GDP_COL_INV),
)
_B300_SEP_T8 = (
    Row(640, _CONV_EARLY_TAPS, _GDP_ROW_INVERSE),
    Row(720, _CONV_EARLY_TAPS_PREFETCH, _GDP_ROW_INVERSE),
    Row(1280, _CONV_EARLY_TAPS_VEC4, _GDP_COL_INV_EF),
    Row(5040, _CONV_SMEM_NOHINT, _GDP_COL_INV_EF),
    Row(15200, dict(l2_store_hints=True), _GDP_COL_INV_EF),
    Row(_UNBOUNDED, _CONV_EARLY_TAPS, _GDP_COL_INV_EF),
)
_B300_SEPARATE = {1: _B300_SEP_T124, 2: _B300_SEP_T124, 3: _B300_SEP_T3, 4: _B300_SEP_T124, 5: _B300_SEP_T567,
    6: _B300_SEP_T567, 7: _B300_SEP_T567, 8: _B300_SEP_T8}
# T -> H -> ((first item, Row), ...): an H's own rows, ahead of the shared ones at their items (an override
# covers part of the item axis, so it carries its first item).
_B300_SEPARATE_BY_H = {
    3: {
        80: (
            (1761, Row(1920, _CONV_EARLY_TAPS_PREFETCH, _GDP_COL_INV_EF)),
            (3841, Row(4320, _CONV_EARLY_TAPS, _GDP_COL_INV_EF)),
        ),
        20: (
            (1121, Row(1200, dict(l2_store_hints=True, static_shape=True), _GDP_COL_INV_EF)),
            (1761, Row(3200, dict(_CONV_EARLY_TAPS_PREFETCH, token_chain_group=1), _GDP_COL_INV_EF)),
        ),
        10: (
            (1121, Row(1280, dict(_CONV_EARLY_TAPS_PREFETCH, token_chain_group=1), _GDP_COL_INV_EF)),
            (1761, Row(2560, dict(l2_store_hints=True, static_shape=True), _GDP_COL_INV_EF)),
            (3361, Row(3520, dict(l2_store_hints=True, l2_prefetch_ahead=296, static_shape=True,
                                  taps_before_pdl_wait=True), _GDP_COL_INV_EF)),
            (3521, Row(4320, dict(l2_store_hints=True, l2_prefetch_ahead=296, static_shape=True), _GDP_COL_INV_EF)),
        ),
    },
}
# B300 (sm_103): fused item ranges shared by every H, T -> ((lo, hi), ...).
_B300_FUSED_ITEMS = {
    1: ((1, _UNBOUNDED),),
    2: ((1, _UNBOUNDED),),
    3: ((1, 1200), (1281, 1760), (4321, _UNBOUNDED)),
    4: ((1, _UNBOUNDED),),
    5: ((1, _UNBOUNDED),),
    6: ((1, _UNBOUNDED),),
    7: ((1, _UNBOUNDED),),
    8: ((1, _UNBOUNDED),),
}
# T -> H -> ((lo, hi, fused), ...): an H's own fused / separate decision at those items.
_B300_FUSED_ITEMS_BY_H = {
    3: {
        80: ((4321, 7040, False),),
        40: ((1761, 1920, True), (3521, 4320, True)),
        20: ((581, 640, False), (961, 1200, False), (3201, 4320, True)),
        10: ((561, 640, False), (1041, 1200, False), (2561, 3360, True)),
    },
}
# B300 (sm_103): fused knob sets shared by every H, T -> ((lo, hi, knobs), ...) over every item count.
# Retuned 12-17 at T3-T8 and some T1-T2 rows (DSL 4.8, the final kernels, B at run time; pairwise protocol-A timing,
# 12 fresh seed sets per decision; a DSL 4.9 check at sampled cells): a row's last "| dict(...)" is its adopted set
# (no loss at any timed cell of the row, mean <= -0.5 %). fused_ptxas_o2 is off where the row's -O3 set is at most
# 1 % slower at every timed cell. Norm-on calls that read a changed row keep their old knobs through
# GATED_NORM_TABLE_SM103 deltas, except GN H24 rows (H 22-30 read both the H20 and the H40 rows), which take the new
# sets except for T8 -O2 in gated_norm_row. The other T1-T2 rows are not retuned yet.
_B300_FUSED_KNOBS = {
    1: (
        (1, 560, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_first_item_early=False, fused_v_conv_32_lanes=False)),
        (561, 960, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
        (961, 1920, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_kq_conv_unmasked_full_window=False, fused_state_evict_first="waves",
                fused_first_item_early=False)),
        (1921, _UNBOUNDED, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_state_evict_first="waves") | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
          fused_kq_conv_tap_major=2, fused_v_addr='warp_uniform')),
    ),
    2: (
        (1, 120, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_first_item_early=False, fused_v_conv_32_lanes=False)),
        (121, 200, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_first_item_early=False)),
        (201, 240, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_kq_conv_unmasked_full_window=True)),
        (241, 480, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
        (481, _UNBOUNDED, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_kq_conv_unmasked_full_window=False, fused_state_evict_first="waves",
                fused_first_item_early=False)),
    ),
    3: (
        (1, 1240, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_kq_conv_unmasked_full_window=True) | dict(fused_conv_defer_wrap=True,
          fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
        (1241, 2240, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_kq_conv_unmasked_full_window=True, fused_v_conv_unmasked_store=False)
          | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_next_item_tap_l2_prefetch=False,
          fused_v_addr='solve')),
        (2241, 5280, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_kq_conv_unmasked_full_window=True, fused_state_evict_first="waves")
          | dict(fused_conv_defer_wrap=True, fused_conv_row_mask=True, fused_k_ring_addr_per_store=True,
          fused_v_addr='solve')),
        (5281, _UNBOUNDED, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_kq_conv_unmasked_full_window=True) | dict(fused_conv_defer_wrap=True,
          fused_k_ring_addr_per_store=True, fused_v_addr='solve', fused_v_weights_wait_late=True)),
    ),
    4: (
        (1, 280, _FUSED_EARLY_NOHIST_MATHTAB),
        (281, 360, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_v_conv_32_lanes=False) | dict(fused_conv_row_mask=True,
         fused_k_ring_addr_per_store=True, fused_kq_conv_tap_major=2, fused_kq_conv_unmasked_full_window=False,
         fused_math_single_item=True, fused_v_addr='solve')),
        (361, 580, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
        (581, 640, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_state_evict_first="waves", fused_unified_history_staging=False, fused_v_conv_32_lanes=False)
          | dict(fused_conv_row_mask=True, fused_kq_conv_unmasked_full_window=False)),
        (641, 1080, _FUSED_EARLY_NOHIST | _FUSED_BRANCHLESS_INV | dict(fused_unified_history_staging=False)
         | dict(fused_conv_row_mask=True, fused_kq_conv_unmasked_full_window=False)),
        (1081, 1120, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_next_item_tap_l2_prefetch=False)
         | dict(fused_conv_row_mask=True, fused_first_item_early=False, fused_kq_conv_unmasked_full_window=False,
         fused_v_conv_32_lanes=False)),
        (1121, 5120, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_state_evict_first="waves", fused_unified_history_staging=False, fused_v_conv_32_lanes=False)),
        (5121, 8960, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_state_evict_first="waves") | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
          fused_v_addr='warp_uniform')),
        (8961, _UNBOUNDED, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_PINGPONG_OFF
         | dict(fused_state_evict_first="waves", fused_gate_tables_on_math_warp=True,
                fused_unified_history_staging=False, fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True,
                 fused_first_item_early=False, fused_k_ring_addr_per_store=True, fused_v_addr='warp_uniform')),
    ),
    5: (
        (1, 60, _FUSED_EARLY_HISTMATH | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
          fused_math_single_item=True, fused_v_addr='solve')),
        (61, 280, _FUSED_EARLY_NOHIST),
        (281, 600, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
         fused_math_single_item=True, fused_v_addr='solve')),
        (601, 640, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_PINGPONG_OFF
         | dict(fused_state_evict_first="waves", fused_unified_history_staging=False, fused_v_conv_32_lanes=False)
          | dict(fused_checkpoint_split=True, fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
          fused_unified_history_staging=True, fused_v_addr='solve')),
        (641, 760, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
         fused_v_addr='solve')),
        (761, 1200, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_next_item_tap_l2_prefetch=False) | dict(fused_conv_defer_wrap=True,
          fused_k_ring_addr_per_store=True, fused_v_addr='warp_uniform', fused_v_conv_32_lanes=False)),
        (1201, _UNBOUNDED, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_PINGPONG_OFF
         | dict(fused_state_evict_first="waves", fused_unified_history_staging=False, fused_v_conv_32_lanes=False)
          | dict(fused_conv_row_mask=True, fused_k_ring_addr_per_store=True, fused_kq_conv_tap_major=2,
          fused_kq_conv_unmasked_full_window=False, fused_math_single_item=True, fused_v_addr='solve')),
    ),
    6: (
        (1, 10, _FUSED_EARLY_NOHIST | _FUSED_BRANCHLESS_INV | _KQ_PINGPONG_OFF),
        (11, 80, _FUSED_EARLY_NOHIST | _KQ_PINGPONG_OFF),
        (81, 400, _FUSED_NOHIST_LATENCY),
        (401, 560, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF | dict(fused_conv_defer_wrap=True,
         fused_k_ring_addr_per_store=True, fused_math_single_item=True, fused_v_addr='solve')),
        (561, 840, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_PINGPONG_OFF
         | dict(fused_state_evict_first="waves", fused_unified_history_staging=False, fused_v_conv_32_lanes=False)
          | dict(fused_checkpoint_split=True, fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
          fused_math_single_item=True, fused_v_addr='solve')),
        (841, 960, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
         | dict(fused_next_item_tap_l2_prefetch=False) | dict(fused_conv_defer_wrap=True,
          fused_gate_tables_on_math_warp=False, fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
        (961, 1040, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
         | _KQ_PINGPONG_OFF | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False)
          | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
        (1041, 1200, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
         | dict(fused_next_item_tap_l2_prefetch=False) | dict(fused_conv_defer_wrap=True,
          fused_k_ring_addr_per_store=True, fused_math_refresh_tid=True, fused_v_addr='solve')),
        (1201, 3200, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
         | _KQ_PINGPONG_OFF | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False)
          | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
        (3201, 4320, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_PINGPONG_OFF
         | dict(fused_state_evict_first="waves", fused_unified_history_staging=False, fused_v_conv_32_lanes=False)
          | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_kq_conv_tap_major=2,
          fused_v_addr='warp_uniform')),
        (4321, _UNBOUNDED, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_first_item_early=False) | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
          fused_v_addr='solve')),
    ),
    7: (
        (1, 40, _FUSED_EARLY_NOHIST | _KQ_UNROLL | dict(fused_k_ring_addr_per_store=True, fused_math_single_item=True,
         fused_v_addr='solve')),
        (41, 560, _FUSED_NOHIST_LATENCY | _KQ_UNROLL | dict(fused_conv_defer_wrap=True, fused_math_single_item=True)),
        (561, 960, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
         | _KQ_PINGPONG_OFF | dict(fused_conv_defer_wrap=True, fused_gate_tables_on_math_warp=False,
          fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True, fused_math_single_item=True,
          fused_v_addr='warp_uniform')),
        (961, 1280, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
         | dict(fused_next_item_tap_l2_prefetch=False)),
        (1281, 2560, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
         | _KQ_PINGPONG_OFF | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False)
          | dict(fused_conv_defer_wrap=True, fused_gate_tables_on_math_warp=False, fused_k_ring_addr_per_store=True,
          fused_kq_conv_rolled_partial=True, fused_kq_conv_unroll=False, fused_v_addr='warp_uniform')),
        (2561, 5760, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
         | _KQ_PINGPONG_OFF | dict(fused_conv_defer_wrap=True, fused_gate_tables_on_math_warp=False,
          fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True, fused_v_addr='warp_uniform')),
        (5761, _UNBOUNDED, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | dict(fused_unified_history_staging=False)
         | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True,
         fused_kq_conv_tap_major=2, fused_v_addr='warp_uniform')),
    ),
    8: (
        (1, 80, _FUSED_NOHIST_LATENCY | _KQ_PINGPONG_OFF),
        (81, 480, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _PTXAS_O2 | dict(fused_conv_defer_wrap=True,
         fused_k_ring_addr_per_store=True, fused_math_single_item=True, fused_v_addr='warp_uniform')),
        (481, 1160, _FUSED_NOHIST_BRANCHLESS_LATENCY),
        (1161, 4320, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
         | dict(fused_state_evict_first="waves") | dict(fused_checkpoint_split=True, fused_conv_defer_wrap=True,
          fused_next_item_tap_l2_prefetch=False, fused_unified_history_staging=True)),
        (4321, 7680, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_u_pad_constant_copy=False)),
        (7681, _UNBOUNDED, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_first_item_early=False)),
    ),
}
# T -> H -> ((lo, hi, knobs), ...): an H's own knob sets, ahead of the shared ones at their items.
_B300_FUSED_KNOBS_BY_H = {
    1: {
        80: (
            (961, 2080, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
            (2561, 20480, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_state_evict_first="waves", fused_first_item_early=False)),
        ),
        40: (
            (961, 12800, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_state_evict_first="waves", fused_first_item_early=False)),
        ),
        20: (
            (181, 240, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
            (241, 280, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_first_item_early=False)),
            (301, 640, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_first_item_early=False)),
            (641, 960, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=False, fused_state_evict_first="waves",
                    fused_first_item_early=False)),
        ),
        10: (
            (151, 280, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
            (281, 560, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_first_item_early=False)),
            (561, 960, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=False, fused_state_evict_first="waves",
                    fused_first_item_early=False)),
        ),
    },
    2: {
        80: (
            (81, 240, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_first_item_early=False)),
            (401, 560, _FUSED_NOHIST_LATENCY),
            (10881, _UNBOUNDED, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=False, fused_k_ring_store_after_inverse=False)
              | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_v_addr='warp_uniform')),
        ),
        40: (
            (481, 560, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_first_item_early=False, fused_v_conv_32_lanes=False)),
            (561, 600, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
        ),
        20: (
            (121, 140, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_first_item_early=False, fused_v_conv_32_lanes=False)),
            (141, 240, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
            (401, 460, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_first_item_early=False)),
            (461, 480, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=False, fused_state_evict_first="waves",
                    fused_first_item_early=False)),
        ),
        10: (
            (151, 200, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=True)),
            (241, 400, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=True, fused_first_item_early=False)),
            (401, 480, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_first_item_early=False, fused_v_conv_32_lanes=False)),
        ),
    },
    3: {
        80: (
            (1041, 1120, _FUSED_EARLY_NOHIST | _FUSED_BRANCHLESS_INV | dict(fused_kq_conv_unmasked_full_window=True)
             | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_v_addr='solve',
             fused_v_conv_32_lanes=True)),
            (1441, 1760, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=True) | dict(fused_conv_row_mask=True,
              fused_k_ring_addr_per_store=True, fused_kq_conv_pingpong=True, fused_kq_conv_tap_major=2,
              fused_kq_conv_unmasked_full_window=False, fused_math_single_item=True,
              fused_next_item_tap_l2_prefetch=False, fused_v_addr='solve')),
        ),
        40: (
            (3521, 5280, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=True) | dict(fused_conv_defer_wrap=True,
              fused_k_ring_addr_per_store=True, fused_v_addr='solve', fused_v_weights_wait_late=True)),
        ),
        20: (
            (561, 580, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=True, fused_first_item_early=False)
              | dict(fused_conv_row_mask=True, fused_k_ring_addr_per_store=True, fused_kq_conv_pingpong=True,
              fused_kq_conv_tap_major=2, fused_kq_conv_unmasked_full_window=False, fused_math_single_item=True,
              fused_v_addr='solve')),
            (1241, 1600, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=True) | dict(fused_conv_defer_wrap=True,
              fused_k_ring_addr_per_store=True, fused_next_item_tap_l2_prefetch=False, fused_v_addr='warp_uniform')),
            (1601, 1760, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=True) | dict(fused_conv_defer_wrap=True,
              fused_k_ring_addr_per_store=True, fused_next_item_tap_l2_prefetch=False, fused_v_addr='solve')),
            (5281, 7680, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=True, fused_state_evict_first="waves")
              | dict(fused_conv_defer_wrap=True, fused_conv_row_mask=True, fused_k_ring_addr_per_store=True,
              fused_v_addr='solve')),
        ),
        10: (
            (321, 570, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=True, fused_first_item_early=False)),
            (3921, 5280, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_unmasked_full_window=True) | dict(fused_checkpoint_split=True,
              fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_v_addr='solve',
              fused_v_weights_wait_late=True)),
        ),
    },
    4: {
        80: (
            (1, 160, _FUSED_EARLY_NOHIST_MATHTAB | dict(fused_first_item_early=False)),
            (241, 360, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_kq_conv_tap_major=2,
             fused_v_addr='warp_uniform')),
            (401, 960, _FUSED_NOHIST_BRANCHLESS_LATENCY | _PTXAS_O2),
            (1081, 1120, _FUSED_EARLY_NOHIST | _FUSED_BRANCHLESS_INV | dict(fused_unified_history_staging=False)
             | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
            (1121, 1280, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | dict(fused_unified_history_staging=False) | _PTXAS_O2
             | dict(fused_conv_row_mask=True, fused_k_ring_addr_per_store=True, fused_kq_conv_tap_major=2,
             fused_kq_conv_unmasked_full_window=False, fused_math_single_item=True, fused_v_addr='solve')),
            (1281, 5120, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_state_evict_first="waves", fused_unified_history_staging=False, fused_v_conv_32_lanes=False)
             | dict(fused_conv_row_mask=True, fused_kq_conv_unmasked_full_window=False)),
            (8961, _UNBOUNDED, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_pingpong=True) | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
              fused_kq_conv_tap_major=2, fused_v_addr='warp_uniform')),
        ),
        40: (
            (281, 360, _FUSED_EARLY_NOHIST_MATHTAB),
            (561, 600, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_PINGPONG_OFF
             | dict(fused_state_evict_first="waves", fused_unified_history_staging=False, fused_v_conv_32_lanes=False)
              | dict(fused_conv_row_mask=True, fused_kq_conv_unmasked_full_window=False)),
            (601, 640, _FUSED_EARLY_NOHIST | _FUSED_BRANCHLESS_INV | dict(fused_unified_history_staging=False)
             | dict(fused_conv_row_mask=True, fused_k_ring_addr_per_store=True, fused_kq_conv_tap_major=2,
              fused_kq_conv_unmasked_full_window=False, fused_math_single_item=True, fused_prewait_history_max_waves=2,
              fused_v_addr='solve')),
            (681, 960, _FUSED_EARLY_NOHIST | _FUSED_BRANCHLESS_INV
             | dict(fused_next_item_tap_l2_prefetch=True, fused_unified_history_staging=False) | _PTXAS_O2
              | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_kq_conv_tap_major=2,
              fused_v_addr='warp_uniform')),
            (1081, 1160, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_next_item_tap_l2_prefetch=False) | dict(fused_conv_defer_wrap=True,
              fused_k_ring_addr_per_store=True, fused_v_addr='warp_uniform')),
            (1161, 5120, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_state_evict_first="waves", fused_unified_history_staging=False, fused_v_conv_32_lanes=False)
             | dict(fused_k_ring_addr_per_store=True, fused_kq_conv_tap_major=2, fused_v_addr='warp_uniform')),
            (8961, _UNBOUNDED, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_kq_conv_pingpong=True) | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
              fused_kq_conv_tap_major=2, fused_v_addr='warp_uniform')),
        ),
        20: (
            (361, 580, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_v_conv_32_lanes=False)
             | dict(fused_conv_row_mask=True, fused_k_ring_addr_per_store=True, fused_kq_conv_tap_major=2,
             fused_kq_conv_unmasked_full_window=False, fused_math_single_item=True, fused_v_addr='solve')),
            (641, 1080, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_next_item_tap_l2_prefetch=False)
             | dict(fused_conv_row_mask=True, fused_kq_conv_unmasked_full_window=False,
             fused_prewait_history_max_waves=2, fused_v_conv_32_lanes=False)),
            (4641, 8960, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_PINGPONG_OFF
             | dict(fused_state_evict_first="waves", fused_gate_tables_on_math_warp=True,
                    fused_unified_history_staging=False, fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True,
                     fused_k_ring_addr_per_store=True, fused_v_addr='solve', fused_v_weights_wait_late=True)),
        ),
        10: (
            (1, 30, _FUSED_EARLY_NOHIST_MATHTAB | dict(fused_conv_weight_lane_offset=True)),
            (321, 560, _FUSED_EARLY_HISTMATH | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_first_item_early=False, fused_unified_history_staging=False)
              | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_v_addr='warp_uniform')),
            (561, 580, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_state_evict_first="waves", fused_unified_history_staging=False, fused_v_conv_32_lanes=False)
             | dict(fused_checkpoint_split=True, fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
              fused_kq_conv_tap_major=2, fused_unified_history_staging=True, fused_v_addr='warp_uniform')),
            (581, 640, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_state_evict_first="waves", fused_unified_history_staging=False, fused_v_conv_32_lanes=False)
             | dict(fused_checkpoint_split=True, fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
              fused_v_addr='solve')),
            (801, 960, _FUSED_EARLY_NOHIST | _FUSED_BRANCHLESS_INV
             | dict(fused_k_ring_store_after_inverse=True, fused_unified_history_staging=False)
              | dict(fused_conv_row_mask=True, fused_k_ring_addr_per_store=True, fused_kq_conv_tap_major=2,
              fused_kq_conv_unmasked_full_window=False, fused_math_single_item=True, fused_unified_history_staging=True,
              fused_v_addr='solve')),
            (961, 1080, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_next_item_tap_l2_prefetch=False)
             | dict(fused_conv_row_mask=True, fused_kq_conv_unmasked_full_window=False, fused_v_conv_32_lanes=False)),
            (1121, 3840, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_state_evict_first="waves", fused_unified_history_staging=False, fused_v_conv_32_lanes=False)
             | _PTXAS_O2 | dict(fused_v_weights_wait_late=True)),
            (3841, 8960, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_PINGPONG_OFF
             | dict(fused_state_evict_first="waves", fused_gate_tables_on_math_warp=True,
                    fused_unified_history_staging=False, fused_v_conv_32_lanes=False)
                     | dict(fused_checkpoint_split=True, fused_conv_defer_wrap=True, fused_first_item_early=False,
                     fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
        ),
    },
    5: {
        80: (
            (1, 60, _FUSED_EARLY_NOHIST),
            (161, 240, _FUSED_EARLY_NOHIST_MATHTAB),
            (241, 800, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_k_ring_addr_per_store=True,
             fused_math_single_item=True, fused_v_addr='solve')),
            (801, 960, _FUSED_EARLY_NOHIST | _FUSED_BRANCHLESS_INV | dict(fused_unified_history_staging=False)),
            (961, 1200, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_next_item_tap_l2_prefetch=False)
             | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
            (1521, 1760, _FUSED_EARLY_NOHIST | _FUSED_BRANCHLESS_INV
             | dict(fused_k_ring_store_after_inverse=True, fused_unified_history_staging=False)
              | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
        ),
        40: (
            (41, 60, _FUSED_EARLY_NOHIST),
            (281, 560, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_conv_defer_wrap=True,
             fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
            (561, 600, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_PINGPONG_OFF
             | dict(fused_state_evict_first="waves", fused_unified_history_staging=False, fused_v_conv_32_lanes=False)
              | dict(fused_checkpoint_split=True, fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
              fused_v_addr='solve')),
            (1201, 2560, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_PINGPONG_OFF
             | dict(fused_unified_history_staging=False, fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True,
              fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
        ),
        20: (
            (241, 300, _FUSED_NOHIST_LATENCY | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
             fused_v_addr='solve', fused_v_conv_32_lanes=False)),
            (601, 760, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_next_item_tap_l2_prefetch=False) | dict(fused_conv_defer_wrap=True,
              fused_k_ring_addr_per_store=True, fused_v_addr='warp_uniform', fused_v_conv_32_lanes=False,
              fused_v_weights_wait_late=True)),
            (1121, 1200, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_PINGPONG_OFF
             | dict(fused_state_evict_first="waves", fused_unified_history_staging=False, fused_v_conv_32_lanes=False)
              | dict(fused_checkpoint_split=True, fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
              fused_next_item_tap_l2_prefetch=False, fused_unified_history_staging=True, fused_v_addr='solve')),
        ),
        10: (
            (61, 140, _FUSED_EARLY_NOHIST_MATHTAB | dict(fused_conv_defer_wrap=True, fused_first_item_early=False,
             fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
            (141, 290, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_v_conv_32_lanes=False)
             | dict(fused_conv_defer_wrap=True, fused_math_single_item=True)),
            (291, 320, _FUSED_NOHIST_LATENCY),
            (321, 560, _FUSED_EARLY_HISTMATH | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _PTXAS_O2
             | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_math_single_item=True,
             fused_prewait_history_max_waves=0, fused_v_addr='warp_uniform', fused_v_conv_32_lanes=False)),
            (561, 720, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_PINGPONG_OFF
             | dict(fused_state_evict_first="waves", fused_unified_history_staging=False, fused_v_conv_32_lanes=False)),
            (721, 760, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_next_item_tap_l2_prefetch=False) | dict(fused_conv_defer_wrap=True,
              fused_k_ring_addr_per_store=True, fused_v_addr='warp_uniform', fused_v_conv_32_lanes=False)),
        ),
    },
    6: {
        80: (
            (1, 10, _FUSED_EARLY_NOHIST | _KQ_PINGPONG_OFF),
            (161, 960, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
             | _KQ_PINGPONG_OFF),
            (961, 1120, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_next_item_tap_l2_prefetch=False)
             | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
            (1121, 1920, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF),
            (1921, 7680, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_PINGPONG_OFF
             | dict(fused_state_evict_first="waves", fused_unified_history_staging=False, fused_v_conv_32_lanes=False)
              | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
        ),
        40: (
            (1, 10, _FUSED_EARLY_NOHIST | _KQ_PINGPONG_OFF),
            (321, 400, _FUSED_NOHIST_BRANCHLESS_LATENCY),
            (641, 840, _FUSED_NOHIST_LATENCY | _KQ_PINGPONG_OFF | dict(fused_unified_history_staging=False)),
            (961, 1280, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
             | dict(fused_next_item_tap_l2_prefetch=False) | dict(fused_conv_defer_wrap=True,
              fused_gate_tables_on_math_warp=False, fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
            (1281, 2560, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
             | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False)
              | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_v_addr='solve',
              fused_v_weights_wait_late=True)),
            (2561, 3840, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF | dict(fused_state_evict_first="waves")),
            (3841, 4320, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_first_item_early=False) | dict(fused_conv_defer_wrap=True, fused_conv_row_mask=True,
              fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
        ),
        20: (
            (11, 100, _FUSED_EARLY_NOHIST | _FUSED_BRANCHLESS_INV | _KQ_PINGPONG_OFF),
            (101, 160, _FUSED_NOHIST_BRANCHLESS_LATENCY),
            (161, 580, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_PINGPONG_OFF | dict(fused_conv_defer_wrap=True,
             fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
            (581, 640, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_PINGPONG_OFF
             | dict(fused_checkpoint_split=True, fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
             fused_kq_conv_pingpong=True, fused_unified_history_staging=False, fused_v_addr='solve')),
            (641, 840, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
             | dict(fused_next_item_tap_l2_prefetch=False) | dict(fused_checkpoint_split=True,
              fused_conv_defer_wrap=True, fused_conv_row_mask=True, fused_k_ring_addr_per_store=True,
              fused_math_refresh_tid=True, fused_next_item_tap_l2_prefetch=True, fused_prewait_history_max_waves=2,
              fused_v_addr='solve')),
            (1041, 1200, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
             | _KQ_PINGPONG_OFF | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False)
              | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
        ),
        10: (
            (11, 30, _FUSED_EARLY_HISTMATH | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_v_conv_32_lanes=False) | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
              fused_kq_conv_tap_major=2, fused_math_single_item=True, fused_v_addr='warp_uniform')),
            (31, 80, _FUSED_EARLY_NOHIST | _FUSED_BRANCHLESS_INV | _KQ_PINGPONG_OFF),
            (241, 320, _FUSED_NOHIST_BRANCHLESS_LATENCY),
            (321, 400, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
             | dict(fused_next_item_tap_l2_prefetch=False) | dict(fused_conv_defer_wrap=True,
              fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
            (641, 960, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
             | _KQ_PINGPONG_OFF | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False)
              | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
            (3201, 4000, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
             | _KQ_PINGPONG_OFF | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False)
              | dict(fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
            (4001, _UNBOUNDED, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
        ),
    },
    7: {
        80: (
            (1, 160, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_conv_defer_wrap=True,
             fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True, fused_math_single_item=True,
             fused_v_addr='warp_uniform')),
            (161, 240, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
             | _KQ_PINGPONG_OFF | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
              fused_kq_conv_rolled_partial=True, fused_math_single_item=True, fused_v_addr='solve')),
            (241, 560, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _PTXAS_O2),
            (961, 2000, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
             | _KQ_PINGPONG_OFF | dict(fused_conv_defer_wrap=True, fused_gate_tables_on_math_warp=False,
              fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True, fused_v_addr='warp_uniform')),
            (2001, 2160, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
             | _KQ_PINGPONG_OFF | dict(fused_state_evict_first="waves") | dict(fused_conv_defer_wrap=True,
              fused_gate_tables_on_math_warp=False, fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True,
              fused_v_addr='warp_uniform')),
            (2161, 2320, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL
             | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False)
              | dict(fused_conv_defer_wrap=True)),
            (2321, 2560, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL
             | dict(fused_state_evict_first="waves", fused_unified_history_staging=False)
              | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True,
              fused_v_addr='warp_uniform')),
            (2561, 5760, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | dict(fused_unified_history_staging=False)
             | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True,
             fused_unified_history_staging=True, fused_v_addr='warp_uniform')),
            (25601, 35840, _FUSED_NOHIST_LATENCY | _KQ_UNROLL
             | dict(fused_first_item_early=False, fused_unified_history_staging=False)
              | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True,
              fused_v_addr='warp_uniform')),
            (35841, _UNBOUNDED, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL
             | dict(fused_first_item_early=False, fused_unified_history_staging=False, fused_v_conv_32_lanes=False)
              | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True,
              fused_kq_conv_tap_major=2, fused_v_addr='warp_uniform')),
        ),
        40: (
            (41, 80, _FUSED_EARLY_NOHIST | _KQ_UNROLL | dict(fused_conv_defer_wrap=True,
             fused_k_ring_addr_per_store=True, fused_kq_conv_tap_major=2, fused_math_single_item=True,
             fused_v_addr='warp_uniform')),
            (81, 160, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_conv_defer_wrap=True,
             fused_k_ring_addr_per_store=True, fused_math_single_item=True, fused_v_addr='solve')),
            (161, 240, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF),
            (241, 400, _FUSED_NOHIST_LATENCY | _KQ_UNROLL | dict(fused_conv_defer_wrap=True,
             fused_math_single_item=True)),
            (401, 560, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | dict(fused_conv_defer_wrap=True,
             fused_kq_conv_tap_major=2, fused_math_single_item=True)),
            (561, 600, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_PINGPONG_OFF
             | dict(fused_state_evict_first="waves", fused_unified_history_staging=False, fused_v_conv_32_lanes=False)
              | dict(fused_checkpoint_split=True, fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
              fused_kq_conv_tap_major=2, fused_v_addr='warp_uniform')),
            (601, 680, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | dict(fused_conv_defer_wrap=True,
             fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True, fused_v_addr='solve')),
            (1081, 1920, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
             | _KQ_PINGPONG_OFF | dict(fused_next_item_tap_l2_prefetch=False)),
            (1921, 3520, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
             | _KQ_PINGPONG_OFF | dict(fused_state_evict_first="waves") | dict(fused_conv_defer_wrap=True,
              fused_gate_tables_on_math_warp=False, fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True,
              fused_v_addr='warp_uniform')),
            (3521, 5760, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | dict(fused_unified_history_staging=False)
             | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True,
             fused_v_addr='warp_uniform')),
        ),
        20: (
            (561, 580, _FUSED_NOHIST_LATENCY | _KQ_UNROLL | dict(fused_conv_defer_wrap=True,
             fused_first_item_early=False, fused_gate_tables_on_math_warp=True, fused_k_ring_addr_per_store=True,
             fused_kq_conv_rolled_partial=True, fused_v_addr='solve')),
            (581, 640, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
             | dict(fused_unified_history_staging=False) | dict(fused_checkpoint_split=True, fused_conv_defer_wrap=True,
              fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True, fused_prewait_history_max_waves=2,
              fused_v_addr='solve')),
            (5761, 8640, _FUSED_NOHIST_LATENCY | _KQ_UNROLL
             | dict(fused_first_item_early=False, fused_unified_history_staging=False)
              | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True,
              fused_kq_conv_tap_major=2, fused_v_addr='warp_uniform')),
        ),
        10: (
            (21, 40, _FUSED_NOHIST_LATENCY | _KQ_UNROLL | dict(fused_conv_defer_wrap=True,
             fused_k_ring_addr_per_store=True, fused_math_single_item=True, fused_v_addr='solve')),
            (221, 240, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _PTXAS_O2),
            (641, 1280, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_UNROLL
             | _KQ_PINGPONG_OFF | dict(fused_state_evict_first="waves", fused_next_item_tap_l2_prefetch=False)),
            (5761, _UNBOUNDED, _FUSED_EARLY_NOHIST_MATHTAB | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | _KQ_UNROLL | _KQ_PINGPONG_OFF),
        ),
    },
    8: {
        80: (
            (81, 160, _FUSED_NOHIST_LATENCY | _KQ_PINGPONG_OFF),
            (561, 720, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
             | dict(fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True,
             fused_v_addr='warp_uniform')),
            (721, 880, _FUSED_NOHIST_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
             | dict(fused_next_item_tap_l2_prefetch=False) | dict(fused_conv_defer_wrap=True,
              fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
            (1121, 1160, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_state_evict_first="waves")),
            (3841, 4320, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_u_pad_constant_copy=False)),
        ),
        40: (
            (81, 240, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
             | dict(fused_conv_defer_wrap=True, fused_kq_conv_rolled_partial=True, fused_math_single_item=True)),
            (401, 560, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
             | dict(fused_conv_defer_wrap=True, fused_math_single_item=True)),
            (561, 600, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK | _KQ_PINGPONG_OFF
             | dict(fused_state_evict_first="waves", fused_unified_history_staging=False, fused_v_conv_32_lanes=False)
              | dict(fused_checkpoint_split=True, fused_conv_defer_wrap=True, fused_k_ring_addr_per_store=True,
              fused_v_addr='warp_uniform')),
            (601, 720, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | dict(fused_conv_defer_wrap=True,
             fused_k_ring_addr_per_store=True, fused_kq_conv_rolled_partial=True, fused_kq_conv_tap_major=2,
             fused_v_addr='warp_uniform')),
            (4161, 7680, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_first_item_early=False)),
        ),
        20: (
            (41, 80, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | dict(fused_conv_defer_wrap=True,
             fused_k_ring_addr_per_store=True, fused_math_single_item=True, fused_v_addr='solve',
             fused_v_weights_wait_late=True)),
            (481, 640, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | _KQ_PINGPONG_OFF
             | dict(fused_unified_history_staging=False) | dict(fused_conv_defer_wrap=True,
              fused_k_ring_addr_per_store=True, fused_v_addr='solve')),
            (1121, 1160, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_state_evict_first="waves") | dict(fused_checkpoint_split=True, fused_conv_defer_wrap=True,
              fused_next_item_tap_l2_prefetch=False)),
            (7681, _UNBOUNDED, _FUSED_NOHIST_BRANCHLESS_LATENCY | dict(fused_u_pad_constant_copy=False)),
        ),
        10: (
            (1, 80, _FUSED_NOHIST_BRANCHLESS_LATENCY | _KQ_UNROLL | dict(fused_conv_defer_wrap=True,
             fused_k_ring_addr_per_store=True, fused_math_single_item=True, fused_v_addr='solve')),
            (401, 480, _FUSED_NOHIST_BRANCHLESS_LATENCY),
            (561, 640, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_state_evict_first="waves") | dict(fused_checkpoint_split=True, fused_conv_defer_wrap=True,
              fused_k_ring_addr_per_store=True, fused_math_refresh_tid=True, fused_math_single_item=True,
              fused_v_addr='item_start', fused_v_weights_wait_late=True)),
            (1161, 1280, _FUSED_NOHIST_BRANCHLESS_LATENCY),
            (4321, _UNBOUNDED, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK
             | dict(fused_state_evict_first="waves")),
        ),
    },
}

# ================================================================================================ per architecture
# Tuned with the op owning the whole GPU (see the module docstring, "Tuning setup").
SEPARATE_ROWS = {"sm_100": _B200_SEPARATE, "sm_103": _B300_SEPARATE}
SEPARATE_ROWS_BY_H = {"sm_100": _B200_SEPARATE_BY_H, "sm_103": _B300_SEPARATE_BY_H}
FUSED_ITEMS_BY_ARCH = {"sm_100": _B200_FUSED_ITEMS, "sm_103": _B300_FUSED_ITEMS}
FUSED_ITEMS_BY_H = {"sm_100": _B200_FUSED_ITEMS_BY_H, "sm_103": _B300_FUSED_ITEMS_BY_H}
FUSED_KNOBS_BY_ARCH = {"sm_100": _B200_FUSED_KNOBS, "sm_103": _B300_FUSED_KNOBS}
FUSED_KNOBS_BY_H = {"sm_100": _B200_FUSED_KNOBS_BY_H, "sm_103": _B300_FUSED_KNOBS_BY_H}

# A history layout listed here replaces an architecture's fused entries of a T (shared and per-H): on B200 at T8 the
# canonical layout's wrap costs move the fused / separate edges.
FUSED_ITEMS_LAYOUT = {
    "canonical": {"sm_100": {8: ((1, 2240), (25601, _UNBOUNDED))}},
}
FUSED_KNOBS_LAYOUT = {
    "canonical": {"sm_100": {8: ((1, 240, _FUSED_NOHIST_BRANCHLESS_LATENCY), (241, 400, _FUSED_NOHIST_LATENCY),
                                 (401, 580, _FUSED_NOHIST_BRANCHLESS_LATENCY),
                                 (581, 680, _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
                                 (681, 920, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
                                 (921, 1160, _FUSED_NOHIST_LATENCY),
                                 (1161, 16400, _FUSED_EARLY | _FUSED_BRANCHLESS_INV | _FUSED_LATENCY_STACK),
                                 (16401, _UNBOUNDED, _FUSED_NOHIST_BRANCHLESS_LATENCY))}},
}


# ---------------------------------------------------------------------------------------------- gated norm placement
# Norm-on tables (gated_norm only; norm-off calls never read them). A norm-on call starts from the norm-off decision
# at its exact (arch, T, H, items); the rows only add to it. Per arch, T and H (GATED_NORM_HEADS, nearest on a log
# scale), rows (lo, hi, placement if fused, placement if separate, family override, fused knob delta, separate delta)
# over items = B * H, first match wins:
#   placement       "standalone" (gated_norm.GatedNormKernel, PDL dependent) or an epilogue (gated_norm.EPILOGUE_IMPLS)
#   override        None (the norm-off family) or True / False
#   knob delta      None or {knob: value} over the norm-off fused knobs
#   separate delta  None or {"conv": {...}, "gdp": {...}} over the norm-off separate row
# Every placement writes the same bytes, so the tables trade speed only. Rows are measured per arch (the module
# docstring's tuning setup); bounds lie at geometric midpoints between measured item counts.
# fused_ptxas_o2 (fused.FusedConvGdpKernel; ptxas -O2 for the fused compile) is on where a CuTe DSL 4.8 register spill
# makes the -O3 build slower than -O2, per the B200 and B300 timing studies (B200: >= 1 % at both ends of the fused
# range, or at one end with -O2 not slower at the others; B300: -O2 faster by >= 1 % and >= 2 SE at both ends of the
# knob set's B range, or at one end with -O2 not slower at the other): in the norm-off knob sets marked _PTXAS_O2
# (sm_100: T7; sm_103: T4, T5, T7, T8) and in the norm-on rows below whose knob delta sets it (sm_100: T4, T5, T7;
# sm_103: T4, T7, T8). Norm-on rows give fused_ptxas_o2 False where the study found no such win (or did not time the
# norm-on knob set) at items whose norm-off knob set has it on.
# sm_100, 12-15 (DSL 4.8, flush parity always on): 54 rows dropped fused_ptxas_o2 for an -O3 source form (pairwise
# protocol-A timing, base + one arm, 12 seed sets: the form at most 1 % slower than -O2 at every timed cell of the row,
# rows within 0.5-1 % confirmed by a second run). K: T5 on H80 641-880; KS: T7 off shared 8961+, T7 off H20 1441-1760,
# T7 off H40 1921-2400, T7 off H40 5121-8960, T7 on H20 3521+, T7 on H40 5121+, T7 on H80 5121+, T7 off H80 2001-2400,
# T5 on H40 1281-4480, T5 on H80 1281-1760, T7 on H20 1601-1760, T7 on H80 1601-1680, T7 on H80 161-240; KSG2SAQM: T5 on
# H40 721-760; KSSADW: T7 off H10 401-560, T7 off H40 841-880, T7 off shared 2561-8960, T7 on H6 321-400, T7 on H10
# 401-560, T7 off H20 561-580, T8 off H20 261-280, T5 on H10 241-640, T7 on H10 81-320; KU: T7 on H80 1681-1760; KUSADW:
# T7 off H80 241-560, T7 off shared 281-400, T7 off shared 401-560, T7 on H6 193-320, T7 on H10 321-400, T7 on H10
# 1201-1280, T7 on H10 1521-1600, T7 on H10 1681-1760, T7 on H20 41-60, T7 on H40 1-200, T7 on H40 201-240, T7 on H40
# 1241-1280, T7 on H80 1201-1600, T7 off H10 41-80, T7 off H10 321-400, T7 off H40 161-280, T8 off H40 481-560, T7 on H6
# 41-48, T7 on H6 49-80, T7 on H6 81-186, T7 on H6 187-192, T7 on H10 71-80, T7 on H80 1-160; QM: T4 off H10 561-640;
# _FORM_KIS2DHRW: T7 on H6 721-800; _FORM_KSS2DHRW: T8 on H40 961-1080, T8 on H80 1041-1120; _FORM_KWS1DHRW: T7 on H20
# 61-80; _FORM_KWS2DHRWQ: T7 on H10 561-640. The other -O2 rows keep it (their best -O3 form was more than 1 % slower at
# a timed cell).
# Rechecked 12-15 with B at run time (the final kernels; both ends of each row changed since the pushed tables, DSL 4.8
# and 4.9, vs the pushed plan and the -O2 plan): back on -O2 (the -O3 form > 1 % slower at an end): T7 on H6 7-12,
# 13-40, 1489-2560; T7 on H10 11-20, 21-30, 31-40; T7 on H20 1121-1280. Back to the pushed knob set (the new forms
# > 0.5 % slower at an end): T5 on H40 481-600, T7 on H20 1-20, T8 off H20 581-640, T8 on H6 401-720, T8 on H10 401-560,
# T8 on H20 621-640, T8 on H40 121-160, T8 on H80 481-1040.
# T4 on H6 / H10 561-640 now set -O2 (their norm-off row dropped it for the QM form): with B at run time the
# norm-on -O3 build spills (STL 3 / LDL 2) and -O2 times faster (4.8: 4.8 % at B64 H10 and B106 H6, 2.1 % at B94 H6).
# Retuned 12-16 at T7-T8 norm on (DSL 4.8, B at run time, 12 fresh seed sets per decision): deltas ending in "| {...}"
# add the adopted or a neighbour row's set; fused_ptxas_o2 False where the row's set at -O3 is at most 1 % slower at
# every timed cell (T7 on H6 7-12, 561-720; T7 on H24 97-160, 161-580, 581-840, 8961+; T7 on H40 841-880) or the
# adopted set is -O3. A second T8 norm-on pass the same day added 24 rows (H6-H80). Canonical-layout T8 calls keep
# their earlier delta through GATED_NORM_DELTA_LAYOUT. B200 rows that run -O2 after it: 4 norm-off, 20 norm-on
# (35 before).
# Why fused_ptxas_o2: we tuned these tables against CuTe DSL 4.6. On 4.8 some cells got slower because of new
# register spills in the fused kernel. Compiling it with ptxas -O2 removes those spills and recovers the time at
# these cells, but it is slower elsewhere, so it is on only here. A stopgap until we optimize directly against 4.8.
# sm_100 (B200).
GATED_NORM_TABLE_SM100 = {
    1: {
        6: (
            (1, 144, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_first_item_early': False}, None),
            (145, 720, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True,
             'fused_kq_conv_tap_major': 1, 'fused_v_addr': 'warp_uniform'}, None),
            (721, _UNBOUNDED, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_engine': 'registers'}
             | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1,
             'fused_v_addr': 'item_start'}, None),
        ),
        10: (
            (1, 120, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_first_item_early': False}, None),
            (121, 1200, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True,
             'fused_kq_conv_tap_major': 1, 'fused_v_addr': 'warp_uniform'}, None),
            (1201, 3520, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_engine': 'registers'}
             | {'fused_conv_defer_wrap': True}, None),
            (3521, _UNBOUNDED, 'standalone', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_math_refresh_tid': True}, None),
        ),
        20: (
            (1, 160, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_first_item_early': False}, None),
            (161, 1120, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True,
             'fused_kq_conv_tap_major': 2, 'fused_v_addr': 'warp_uniform'}, None),
            (1121, 1600, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_engine': 'registers'}
             | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_v_addr': 'solve'}, None),
            (1601, 4960, 'epilogue_smem_rows', 'epilogue_smem_rows', False, None, None),
            (4961, _UNBOUNDED, 'standalone', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_math_single_item': True, 'fused_v_addr': 'solve',
             'fused_v_weights_wait_late': True}, None),
        ),
        24: (
            (1, 144, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_first_item_early': False}
             | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2,
             'fused_v_addr': 'warp_uniform'}, None),
            (145, 1344, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True,
             'fused_kq_conv_tap_major': 2, 'fused_kq_conv_unmasked_full_window': True, 'fused_math_single_item': False,
             'fused_v_addr': 'warp_uniform', 'fused_v_weights_wait_late': False}, None),
            (1345, 1536, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_engine': 'registers'}
             | {'fused_conv_defer_wrap': True}, None),
            (1537, 4992, 'epilogue_smem_rows', 'epilogue_smem_rows', False, None, None),
            (4993, _UNBOUNDED, 'standalone', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_math_single_item': True, 'fused_v_addr': 'solve',
             'fused_v_weights_wait_late': True}, None),
        ),
        40: (
            (1, 160, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_first_item_early': False}
             | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_v_addr': 'solve'}, None),
            (161, 1240, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1, 'fused_math_single_item': False,
             'fused_v_addr': 'item_start', 'fused_v_weights_wait_late': False}, None),
            (1241, 1600, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_engine': 'registers'}
             | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_math_single_item': False,
             'fused_v_addr': 'solve', 'fused_v_weights_wait_late': False}, None),
            (1601, 5120, 'epilogue_smem_rows', 'epilogue_smem_rows', False, None, None),
            (5121, _UNBOUNDED, 'standalone', 'epilogue_smem_rows', None, {'fused_kq_conv_tap_major': 2,
             'fused_math_single_item': False, 'fused_v_addr': 'warp_uniform', 'fused_v_weights_wait_late': False},
             None),
        ),
        80: (
            (1, 240, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_first_item_early': False}, None),
            (241, 880, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1, 'fused_v_addr': 'item_start'}, None),
            (881, 2560, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_engine': 'registers'}
             | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 1,
             'fused_math_single_item': False, 'fused_v_addr': 'warp_uniform', 'fused_v_weights_wait_late': False},
             None),
            (2561, 3200, 'epilogue_smem_rows', 'epilogue_smem_rows', False, None, {'conv': {'input_staging': 'regs'}}),
            (3201, 5120, 'epilogue_smem_rows', 'epilogue_smem_rows', False, None, None),
            (5121, 10240, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None,
             {'conv': {'l2_prefetch_ahead': 0, 'min_blocks': 4}}),
            (10241, 15360, 'standalone', 'epilogue_smem_rows', None, {'fused_v_addr': 'warp_uniform'}, None),
            (15361, _UNBOUNDED, 'standalone', 'standalone', None, None, {'conv': {'min_blocks': 4}}),
        ),
    },
    2: {
        6: (
            (1, 144, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_first_item_early': False,
             'fused_v_weights_wait_late': False} | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_rolled_partial': False, 'fused_kq_conv_tap_major': 1, 'fused_v_addr': 'warp_uniform',
             'fused_v_conv_32_lanes': True}, None),
            (145, 280, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': False,
             'fused_first_item_early': True, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_rolled_partial': False, 'fused_kq_conv_tap_major': 1, 'fused_v_addr': 'item_start'}, None),
            (281, 1248, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_row_mask': False}, None),
            (1249, 1344, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_next_item_tap_l2_prefetch': False},
             None),
            (1345, 1536, 'epilogue_smem_rows', 'epilogue_smem_rows', False, None, {'conv': {'input_staging': 'regs'}}),
            (1537, 2208, 'epilogue_smem_rows', 'epilogue_smem_rows', False, None, None),
            (2209, _UNBOUNDED, 'epilogue_smem_rows', 'epilogue_smem_rows', False, None,
             {'conv': {'codegen_options': ('hoisted_path', 'unsigned_ring_mod', 'incremental_row_addr')}}),
        ),
        10: (
            (1, 60, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_first_item_early': False}
             | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_rolled_partial': False, 'fused_kq_conv_tap_major': 1, 'fused_v_addr': 'item_start',
             'fused_v_conv_32_lanes': False, 'fused_v_conv_unmasked_store': True}, None),
            (61, 283, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': True, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_rolled_partial': False, 'fused_kq_conv_tap_major': 1, 'fused_v_addr': 'item_start'}, None),
            (284, 2880, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': False}, None),
            (2881, 3680, 'epilogue_smem_rows', 'epilogue_smem_rows', False, None, None),
            (3681, 3840, 'epilogue_smem_rows', 'epilogue_smem_rows', False, None,
             {'conv': {'codegen_options': ('hoisted_path', 'unsigned_ring_mod', 'incremental_row_addr')}}),
            (3841, 4000, 'standalone', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_unmasked_full_window': True, 'fused_v_addr': 'solve'},
             None),
            (4001, 4160, 'standalone', 'epilogue_smem_rows', False, None,
             {'conv': {'codegen_options': ('hoisted_path', 'unsigned_ring_mod', 'incremental_row_addr')}}),
            (4161, 4320, 'standalone', 'epilogue_smem_rows', False, None, None),
            (4321, _UNBOUNDED, 'standalone', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_unmasked_full_window': True,
             'fused_math_single_item': True, 'fused_v_addr': 'solve', 'fused_v_weights_wait_late': True}, None),
        ),
        20: (
            (1, 80, 'epilogue_smem_rows', 'epilogue_smem_rows', None,
             {'fused_first_item_early': False} | _FORM_WL, None),
            (81, 220, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True,
             'fused_kq_conv_tap_major': 1, 'fused_v_addr': 'warp_uniform', 'fused_v_conv_32_lanes': False}, None),
            (221, 2880, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_v_addr': 'warp_uniform'},
             None),
            (2881, 4640, 'epilogue_smem_rows', 'epilogue_smem_rows', False, None,
             {'conv': {'codegen_options': ('hoisted_path', 'unsigned_ring_mod', 'incremental_row_addr')}}),
            (4641, _UNBOUNDED, 'standalone', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_v_addr': 'warp_uniform'}, None),
        ),
        24: (
            (1, 144, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_first_item_early': False}
             | {'fused_conv_defer_wrap': True, 'fused_math_refresh_tid': True}, None),
            (145, 744, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
            (745, 768, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_state_evict_first': 'always'}
             | {'fused_conv_defer_wrap': True}, None),
            (769, 960, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_v_addr': 'solve'}, None),
            (961, 1152, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_next_item_tap_l2_prefetch': False}
             | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_v_addr': 'warp_uniform'},
             None),
            (1153, _UNBOUNDED, 'epilogue_smem_rows', 'epilogue_smem_rows', False, None, None),
        ),
        40: (
            (1, 1240, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': False, 'fused_kq_conv_tap_major': 1, 'fused_math_single_item': False,
             'fused_v_addr': 'warp_uniform', 'fused_v_weights_wait_late': False}, None),
            (1241, 1280, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_next_item_tap_l2_prefetch': True,
             'fused_v_addr': 'warp_uniform'}, None),
            (1281, 1600, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_math_single_item': True, 'fused_v_addr': 'solve',
             'fused_v_weights_wait_late': True}, None),
            (1601, 1920, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_state_evict_first': None}
             | {'fused_conv_row_mask': True, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2,
             'fused_math_single_item': True, 'fused_v_addr': 'solve'}, None),
            (1921, 4800, 'epilogue_smem_rows', 'epilogue_smem_rows', False, None, None),
            (4801, 5120, 'epilogue_smem_rows', 'epilogue_smem_rows', False, None,
             {'conv': {'taps_before_pdl_wait': True}}),
            (5121, 6720, 'epilogue_smem_rows', 'epilogue_smem_rows', False, None, None),
            (6721, _UNBOUNDED, 'standalone', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_unmasked_full_window': True,
             'fused_v_addr': 'warp_uniform'}, None),
        ),
        80: (
            (1, 1200, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1, 'fused_v_addr': 'item_start'}, None),
            (1201, 1280, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_state_evict_first': None}
             | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_v_addr': 'solve'}, None),
            (1281, 2560, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_math_single_item': True, 'fused_v_addr': 'solve',
             'fused_v_weights_wait_late': True}, None),
            (2561, 7680, 'epilogue_smem_rows', 'epilogue_smem_rows', False, None, None),
            (7681, 10240, 'standalone', 'epilogue_smem_rows', None, {'fused_conv_row_mask': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2,
             'fused_kq_conv_unmasked_full_window': True, 'fused_math_single_item': True, 'fused_v_addr': 'solve'},
             None),
            (10241, 10880, 'standalone', 'epilogue_smem_rows', True, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_unmasked_full_window': True, 'fused_v_addr': 'solve'},
             None),
            (10881, _UNBOUNDED, 'standalone', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_math_single_item': False, 'fused_v_addr': 'solve',
             'fused_v_weights_wait_late': False}, None),
        ),
    },
    3: {
        6: (
            (1, 100, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (101, 138, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': True,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (139, 144, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_pingpong': True,
             'fused_kq_conv_tap_major': 2, 'fused_v_addr': 'warp_uniform'}, None),
            (145, 320, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_first_item_early': True, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (321, 528, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_conv_row_mask': False, 'fused_k_ring_addr_per_store': False, 'fused_math_single_item': False,
             'fused_v_addr': 'item_start'}, None),
            (529, 576, 'epilogue_lanes', 'epilogue_lanes', True, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': False, 'fused_k_ring_addr_per_store': True,
             'fused_k_ring_store_after_inverse': False, 'fused_kq_conv_rolled_partial': True,
             'fused_math_single_item': True, 'fused_state_evict_first': 'always', 'fused_v_addr': 'solve'}, None),
            (577, 588, 'epilogue_lanes', 'epilogue_lanes', True, None, {'conv': {'l2_store_hints': False}}),
            (589, 624, 'epilogue_lanes', 'epilogue_lanes', None, None, {'conv': {'l2_store_hints': False}}),
            (625, 720, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'always'}
             | {'fused_conv_defer_wrap': False, 'fused_conv_row_mask': False, 'fused_k_ring_addr_per_store': False,
             'fused_math_single_item': False, 'fused_v_addr': 'item_start'}, None),
            (721, 960, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'always'}
             | {'fused_conv_defer_wrap': False, 'fused_conv_row_mask': False, 'fused_first_item_early': True,
             'fused_k_ring_addr_per_store': False, 'fused_math_single_item': False, 'fused_v_addr': 'item_start'},
             None),
            (961, 966, 'epilogue_smem_rows', 'epilogue_lanes', True, None, None),
            (967, 1008, 'epilogue_smem_rows', 'epilogue_lanes', None, None, None),
            (1009, 1248, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
            (1249, 1296, 'epilogue_smem_rows', 'epilogue_smem_rows', False, None, None),
            (1297, 1344, 'epilogue_smem_rows', 'epilogue_smem_rows', False, None,
             {'conv': {'l2_prefetch_ahead': 296, 'channels_per_thread': 4, 'min_blocks': 8}}),
            (1345, _UNBOUNDED, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 1, 'fused_v_addr': 'warp_uniform'}, None),
        ),
        10: (
            (1, 10, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 2,
             'fused_kq_conv_unmasked_full_window': None, 'fused_v_addr': 'item_start',
             'fused_v_weights_wait_late': True}, None),
            (11, 102, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (103, 321, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_first_item_early': True, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (322, 560, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_conv_row_mask': False, 'fused_k_ring_addr_per_store': False, 'fused_math_single_item': False,
             'fused_v_addr': 'item_start'}, None),
            (561, 640, 'epilogue_lanes', 'epilogue_lanes', True, None, {'conv': {'conv_state_store_hint': 'none'}}),
            (641, 723, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_conv_row_mask': False, 'fused_k_ring_addr_per_store': False, 'fused_math_single_item': False,
             'fused_v_addr': 'item_start'}, None),
            (724, 880, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_conv_row_mask': False, 'fused_first_item_early': True, 'fused_k_ring_addr_per_store': False,
             'fused_math_single_item': False, 'fused_v_addr': 'item_start'}, None),
            (881, 960, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': False, 'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_math_single_item': False,
             'fused_next_item_tap_l2_prefetch': False, 'fused_state_evict_first': 'always', 'fused_v_addr': 'solve'},
             None),
            (961, 1280, 'epilogue_lanes', 'epilogue_smem_rows', None, None, None),
            (1281, 1320, 'epilogue_lanes', 'epilogue_smem_rows', False, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': True, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 1,
             'fused_math_single_item': True, 'fused_state_evict_first': 'always', 'fused_v_addr': 'solve',
             'fused_v_weights_wait_late': True}, None),
            (1321, 1360, 'epilogue_lanes', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': True, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 1,
             'fused_math_single_item': True, 'fused_state_evict_first': 'always', 'fused_v_addr': 'solve',
             'fused_v_weights_wait_late': True}, None),
            (1361, 1440, 'epilogue_lanes', 'epilogue_smem_rows', None, None, {'conv': {'l2_prefetch_ahead': 296}}),
            (1441, _UNBOUNDED, 'epilogue_lanes', 'epilogue_smem_rows', None, None, None),
        ),
        20: (
            (1, 123, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (124, 460, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_conv_row_mask': False, 'fused_first_item_early': True, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_pingpong': None, 'fused_kq_conv_tap_major': 1, 'fused_kq_conv_unmasked_full_window': True,
             'fused_math_single_item': False, 'fused_v_addr': 'item_start'}, None),
            (461, 480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True, 'fused_v_addr': 'solve'}, None),
            (481, 521, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_first_item_early': True, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (522, 540, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_conv_row_mask': False, 'fused_k_ring_addr_per_store': False, 'fused_math_single_item': False,
             'fused_v_addr': 'item_start'}, None),
            (541, 560, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': False, 'fused_first_item_early': False, 'fused_gate_tables_on_math_warp': False,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_pingpong': None, 'fused_kq_conv_tap_major': 1,
             'fused_kq_conv_unmasked_full_window': True, 'fused_math_single_item': True,
             'fused_state_evict_first': 'always', 'fused_unified_history_staging': False, 'fused_v_addr': 'solve',
             'fused_v_weights_wait_late': True}, None),
            (561, 580, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': False, 'fused_first_item_early': False, 'fused_gate_tables_on_math_warp': False,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_pingpong': None, 'fused_kq_conv_tap_major': 1,
             'fused_kq_conv_unmasked_full_window': True, 'fused_math_single_item': True,
             'fused_state_evict_first': 'always', 'fused_unified_history_staging': False, 'fused_v_addr': 'solve',
             'fused_v_weights_wait_late': True}, None),
            (581, 600, 'epilogue_lanes', 'epilogue_smem_rows', False, None, None),
            (601, 800, 'epilogue_lanes', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 1,
             'fused_next_item_tap_l2_prefetch': True, 'fused_v_addr': 'solve', 'fused_v_weights_wait_late': False},
             None),
            (801, 960, 'epilogue_lanes', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': False, 'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_math_single_item': False, 'fused_state_evict_first': 'always',
             'fused_v_addr': 'solve'}, None),
            (961, 1440, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_gate_tables_on_math_warp': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 1, 'fused_math_refresh_tid': True,
             'fused_v_addr': 'warp_uniform'}, None),
            (1441, 1600, 'epilogue_lanes', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 1, 'fused_state_evict_first': 'always',
             'fused_v_addr': 'solve'}, None),
            (1601, 3520, 'epilogue_lanes', 'epilogue_smem_rows', None, None, None),
            (3521, _UNBOUNDED, 'epilogue_lanes', 'standalone', None, None, None),
        ),
        24: (
            (1, 24, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_engine': 'registers', 'fused_conv_row_mask': True, 'fused_k_ring_addr_per_store': True,
             'fused_v_addr': 'solve'}, None),
            (25, 120, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_pingpong': True, 'fused_kq_conv_tap_major': 2,
             'fused_v_addr': 'warp_uniform'}, None),
            (121, 144, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': False, 'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_pingpong': True, 'fused_kq_conv_tap_major': 2, 'fused_kq_conv_unmasked_full_window': True,
             'fused_math_single_item': False, 'fused_v_addr': 'warp_uniform'}, None),
            (145, 552, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
            (553, 576, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_conv_row_mask': True, 'fused_first_item_early': False, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_pingpong': None, 'fused_kq_conv_tap_major': 1, 'fused_kq_conv_unmasked_full_window': False,
             'fused_math_single_item': False, 'fused_v_addr': 'item_start'}, None),
            (577, 768, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_row_mask': True, 'fused_math_single_item': True, 'fused_v_addr': 'solve'}, None),
            (769, 960, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'always'}, None),
            (961, 1128, 'epilogue_smem_rows', 'epilogue_lanes', True, {'fused_conv_defer_wrap': True,
             'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 1, 'fused_v_addr': 'item_start'}, None),
            (1129, 1152, 'epilogue_smem_rows', 'epilogue_lanes', False, {'fused_conv_defer_wrap': True,
             'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 1, 'fused_v_addr': 'item_start'}, None),
            (1153, 1344, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': False,
             'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_tap_major': 1, 'fused_v_addr': 'item_start'}, None),
            (1345, 1536, 'epilogue_lanes', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 1, 'fused_math_single_item': True,
             'fused_state_evict_first': 'always', 'fused_v_addr': 'solve', 'fused_v_weights_wait_late': True}, None),
            (1537, 3456, 'epilogue_lanes', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 1, 'fused_math_single_item': True,
             'fused_state_evict_first': 'always', 'fused_v_addr': 'solve', 'fused_v_weights_wait_late': True}, None),
            (3457, _UNBOUNDED, 'epilogue_lanes', 'standalone', None, None, None),
        ),
        40: (
            (1, 40, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_gate_tables_on_math_warp': False}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (41, 202, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (203, 600, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_first_item_early': True, 'fused_k_ring_addr_per_store': False, 'fused_kq_conv_pingpong': None,
             'fused_v_addr': 'item_start'}, None),
            (601, 640, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_pingpong': True,
             'fused_v_addr': 'solve'}, None),
            (641, 960, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': False, 'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_pingpong': True, 'fused_math_single_item': False, 'fused_v_addr': 'solve'}, None),
            (961, 1200, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 1,
             'fused_math_single_item': True, 'fused_v_addr': 'warp_uniform', 'fused_v_weights_wait_late': True}, None),
            (1201, 3200, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
            (3201, 9920, 'epilogue_smem_rows', 'standalone', None, None, None),
            (9921, _UNBOUNDED, 'epilogue_smem_rows', 'standalone', None, None, {'conv': {'l2_prefetch_ahead': None}}),
        ),
        80: (
            (1, 80, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_prewait_history_max_waves': 0}, None),
            (81, 240, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_pingpong': True, 'fused_kq_conv_tap_major': 2,
             'fused_v_addr': 'warp_uniform'}, None),
            (241, 481, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_first_item_early': True, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (482, 800, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1, 'fused_math_single_item': False,
             'fused_v_addr': 'item_start'}, None),
            (801, 880, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_conv_row_mask': False, 'fused_first_item_early': True, 'fused_k_ring_addr_per_store': False,
             'fused_math_single_item': False, 'fused_v_addr': 'item_start'}, None),
            (881, 960, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': False, 'fused_first_item_early': True, 'fused_inverse_branchless_select': False,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_pingpong': True, 'fused_math_single_item': False,
             'fused_v_addr': 'solve'}, None),
            (961, 1120, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_tap_major': 1, 'fused_v_addr': 'item_start'}, None),
            (1121, 1200, 'epilogue_lanes', 'epilogue_lanes', False, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1,
             'fused_next_item_tap_l2_prefetch': True, 'fused_v_addr': 'item_start', 'fused_v_weights_wait_late': False},
             None),
            (1201, 1280, 'epilogue_lanes', 'epilogue_lanes', None, None, {'conv': {'token_chain_group': 4}}),
            (1281, 2560, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
            (2561, 9600, 'epilogue_lanes', 'standalone', None, None, None),
            (9601, 10240, 'epilogue_lanes', 'standalone', None, None, {'conv': {'l2_prefetch_ahead': 592}}),
            (10241, _UNBOUNDED, 'epilogue_lanes', 'standalone', None, None, None),
        ),
    },
    4: {
        6: (
            (1, 114, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
            (115, 138, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True,
             'fused_kq_conv_tap_major': 2, 'fused_v_addr': 'warp_uniform'}, None),
            (139, 144, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False}
             | {'fused_checkpoint_split': True, 'fused_conv_defer_wrap': True, 'fused_conv_row_mask': True,
             'fused_k_ring_addr_per_store': True, 'fused_math_single_item': True}, None),
            (145, 384, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_conv_row_mask': True, 'fused_first_item_early': False,
             'fused_k_ring_addr_per_store': True, 'fused_math_single_item': True}, None),
            (385, 528, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_state_evict_first': 'always'}
             | {'fused_conv_defer_wrap': True}, None),
            (529, 560, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True}, None),
            (561, 640, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_checkpoint_split': False,
             'fused_conv_defer_wrap': True, 'fused_conv_row_mask': False, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_tap_major': 1, 'fused_kq_conv_unmasked_full_window': None, 'fused_ptxas_o2': True,
             'fused_unified_history_staging': True, 'fused_v_addr': 'item_start'}, None),
            (641, 912, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': False, 'fused_conv_row_mask': False, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_tap_major': 1, 'fused_kq_conv_unmasked_full_window': None, 'fused_v_addr': 'item_start'},
             None),
            (913, 960, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_state_evict_first': 'always',
             'fused_unified_history_staging': True,
              'fused_next_item_tap_l2_prefetch': False} | {'fused_conv_defer_wrap': True,
               'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_v_addr': 'solve'},
               None),
            (961, 966, 'epilogue_smem_rows', 'epilogue_lanes', True, None, None),
            (967, 1200, 'epilogue_smem_rows', 'epilogue_lanes', None, None, None),
            (1201, 1488, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
            (1489, _UNBOUNDED, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None,
             {'conv': {'token_chain_group': 1}}),
        ),
        10: (
            (1, 320, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
            (321, 400, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_state_evict_first': 'always'}
             | {'fused_conv_row_mask': True, 'fused_kq_conv_unmasked_full_window': False}, None),
            (401, 480, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_row_mask': True,
             'fused_first_item_early': True, 'fused_kq_conv_unmasked_full_window': False,
             'fused_state_evict_first': 'always'}, None),
            (481, 560, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_v_conv_unmasked_store': True}, None),
            (561, 640, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': False, 'fused_conv_row_mask': True, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_tap_major': 1, 'fused_kq_conv_unmasked_full_window': False, 'fused_ptxas_o2': False,
             'fused_v_addr': 'item_start', 'fused_v_conv_unmasked_store': True}, None),
            (641, 880, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_checkpoint_split': False,
             'fused_conv_defer_wrap': True, 'fused_conv_row_mask': False, 'fused_conv_weight_lane_offset': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_pingpong': False, 'fused_kq_conv_rolled_partial': True,
             'fused_kq_conv_tap_major': 1, 'fused_kq_conv_unmasked_full_window': None, 'fused_kq_conv_unroll': True,
             'fused_math_single_item': True, 'fused_next_item_tap_l2_prefetch': False,
             'fused_prewait_history_max_waves': 0, 'fused_u_pad_constant_copy': True,
             'fused_unified_history_staging': True, 'fused_v_addr': 'solve', 'fused_v_conv_unmasked_store': True},
             None),
            (881, 960, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_next_item_tap_l2_prefetch': False}
             | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_math_single_item': True,
             'fused_unified_history_staging': True, 'fused_v_addr': 'solve'}, None),
            (961, 1040, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, {'conv': {'min_blocks': 8}}),
            (1041, _UNBOUNDED, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
        ),
        20: (
            (1, 440, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_tap_major': 2, 'fused_v_addr': 'warp_uniform'}, None),
            (441, 460, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_gate_tables_on_math_warp': False,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2,
             'fused_math_single_item': True, 'fused_v_addr': 'warp_uniform'}, None),
            (461, 480, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_gate_tables_on_math_warp': False}
             | {'fused_conv_defer_wrap': True, 'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2, 'fused_math_single_item': True,
             'fused_v_addr': 'warp_uniform'}, None),
            (481, 521, 'epilogue_smem_rows', 'epilogue_lanes', None, None, None),
            (522, 582, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_row_mask': False,
             'fused_first_item_early': True, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_unmasked_full_window': None, 'fused_math_single_item': False, 'fused_v_addr': 'item_start',
             'fused_v_conv_32_lanes': True}, None),
            (583, 960, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_checkpoint_split': False,
             'fused_conv_defer_wrap': False, 'fused_v_conv_32_lanes': False}, None),
            (961, 1120, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True,
             'fused_next_item_tap_l2_prefetch': False, 'fused_v_addr': 'solve', 'fused_v_conv_32_lanes': False,
             'fused_v_weights_wait_late': False}, None),
            (1121, 4160, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
            (4161, 6080, 'epilogue_smem_rows', 'standalone', None, None, None),
            (6081, 6400, 'epilogue_smem_rows', 'standalone', None, None, {'conv': {'l2_prefetch_ahead': None}}),
            (6401, _UNBOUNDED, 'epilogue_smem_rows', 'standalone', False, None,
             {'conv': {'codegen_options': ('hoisted_path', 'unsigned_ring_mod', 'incremental_row_addr')}}),
        ),
        24: (
            (1, 480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_tap_major': 2, 'fused_prewait_history_on_math_warp': False, 'fused_v_addr': 'warp_uniform'},
             None),
            (481, 504, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': True,
             'fused_math_single_item': True, 'fused_state_evict_first': 'always', 'fused_v_addr': 'solve',
             'fused_v_weights_wait_late': True}, None),
            (505, 523, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': False,
             'fused_v_addr': 'item_start'}, None),
            (524, 552, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_row_mask': False,
             'fused_first_item_early': True, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_unmasked_full_window': None, 'fused_math_single_item': False, 'fused_v_addr': 'item_start',
             'fused_v_conv_32_lanes': True}, None),
            (553, 568, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_kq_conv_pingpong': True}
             | {'fused_conv_row_mask': False, 'fused_first_item_early': True, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_unmasked_full_window': None, 'fused_math_single_item': False, 'fused_v_addr': 'item_start',
             'fused_v_conv_32_lanes': True}, None),
            (569, 571, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_kq_conv_pingpong': True}
             | {'fused_checkpoint_split': False, 'fused_conv_defer_wrap': False}, None),
            (572, 576, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_kq_conv_pingpong': True}
             | {'fused_conv_row_mask': False, 'fused_first_item_early': True, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_unmasked_full_window': None, 'fused_math_single_item': False, 'fused_v_addr': 'item_start',
             'fused_v_conv_32_lanes': True}, None),
            (577, 686, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_checkpoint_split': False,
             'fused_conv_defer_wrap': False, 'fused_v_conv_32_lanes': False}, None),
            (687, 768, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_checkpoint_split': False,
             'fused_conv_defer_wrap': False, 'fused_kq_conv_pingpong': False}, None),
            (769, 960, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_next_item_tap_l2_prefetch': False}
             | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_math_single_item': True,
             'fused_unified_history_staging': True, 'fused_v_addr': 'solve'}, None),
            (961, 1344, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': False, 'fused_conv_weight_lane_offset': True, 'fused_first_item_early': True,
             'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_pingpong': False, 'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 1,
             'fused_kq_conv_unmasked_full_window': None, 'fused_kq_conv_unroll': True, 'fused_math_single_item': True,
             'fused_next_item_tap_l2_prefetch': False, 'fused_prewait_history_max_waves': 0,
             'fused_u_pad_constant_copy': True, 'fused_unified_history_staging': True, 'fused_v_addr': 'solve',
             'fused_v_conv_32_lanes': False, 'fused_v_conv_unmasked_store': True, 'fused_v_weights_wait_late': False},
             None),
            (1345, 1728, 'epilogue_smem_rows', 'epilogue_lanes', True, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': False, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True,
             'fused_kq_conv_tap_major': 1, 'fused_kq_conv_unmasked_full_window': None, 'fused_math_single_item': True,
             'fused_unified_history_staging': True, 'fused_v_addr': 'solve', 'fused_v_weights_wait_late': True}, None),
            (1729, 2880, 'epilogue_smem_rows', 'epilogue_lanes', None, None, None),
            (2881, 3456, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, {'conv': {'token_chain_group': 1}}),
            (3457, 5952, 'epilogue_smem_rows', 'standalone', None, None, None),
            (5953, 6144, 'epilogue_smem_rows', 'standalone', None, None,
             {'conv': {'codegen_options': ('hoisted_path', 'unsigned_ring_mod', 'incremental_row_addr')}}),
            (6145, _UNBOUNDED, 'epilogue_smem_rows', 'standalone', None, None, None),
        ),
        40: (
            (1, 120, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_math_single_item': True, 'fused_v_addr': 'solve',
             'fused_v_weights_wait_late': True}, None),
            (121, 200, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_kq_conv_unmasked_full_window': False,
             'fused_v_conv_unmasked_store': True}, None),
            (201, 480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_math_single_item': True,
             'fused_prewait_history_on_math_warp': False, 'fused_v_addr': 'solve'}, None),
            (481, 600, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (601, 640, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_kq_conv_unmasked_full_window': False,
             'fused_next_item_tap_l2_prefetch': False} | _FORM_WL | {'fused_checkpoint_split': False,
             'fused_conv_defer_wrap': False} | {'fused_conv_row_mask': True, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_tap_major': 2, 'fused_math_single_item': True, 'fused_v_addr': 'solve'}, None),
            (641, 681, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_checkpoint_split': False,
             'fused_conv_defer_wrap': False}, None),
            (682, 920, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_checkpoint_split': False,
             'fused_conv_defer_wrap': False, 'fused_kq_conv_pingpong': False}, None),
            (921, 1120, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_next_item_tap_l2_prefetch': False}
             | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_math_single_item': True,
             'fused_unified_history_staging': True, 'fused_v_addr': 'solve'}, None),
            (1121, 1200, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': False, 'fused_conv_weight_lane_offset': True, 'fused_first_item_early': True,
             'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_pingpong': False, 'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 1,
             'fused_kq_conv_unmasked_full_window': None, 'fused_kq_conv_unroll': True, 'fused_math_single_item': True,
             'fused_next_item_tap_l2_prefetch': False, 'fused_prewait_history_max_waves': 0,
             'fused_u_pad_constant_copy': True, 'fused_unified_history_staging': True, 'fused_v_addr': 'solve',
             'fused_v_conv_unmasked_store': True}, None),
            (1201, 3840, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
            (3841, 12800, 'epilogue_smem_rows', 'standalone', None, None, None),
            (12801, 17924, 'standalone', 'standalone', None, {'fused_conv_defer_wrap': False,
             'fused_first_item_early': True, 'fused_gate_tables_on_math_warp': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start', 'fused_v_conv_32_lanes': False},
             None),
            (17925, _UNBOUNDED, 'standalone', 'standalone', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_kq_conv_pingpong': True, 'fused_kq_conv_unroll': False,
             'fused_unified_history_staging': None, 'fused_v_addr': 'item_start'}, None),
        ),
        80: (
            (1, 160, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_kq_conv_unmasked_full_window': False}, None),
            (161, 400, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_gate_tables_on_math_warp': True, 'fused_inverse_branchless_select': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2, 'fused_next_item_tap_l2_prefetch': True,
             'fused_u_pad_constant_copy': True, 'fused_v_addr': 'warp_uniform', 'fused_v_conv_32_lanes': True,
             'fused_v_conv_unmasked_store': True}, None),
            (401, 480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2, 'fused_v_addr': 'warp_uniform'}, None),
            (481, 562, 'epilogue_smem_rows', 'epilogue_lanes', None, _FORM_WL | {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1, 'fused_v_addr': 'item_start'}, None),
            (563, 880, 'epilogue_smem_rows', 'epilogue_lanes', None, _FORM_WL | {'fused_checkpoint_split': False,
             'fused_conv_defer_wrap': False, 'fused_v_conv_32_lanes': False}, None),
            (881, 960, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_next_item_tap_l2_prefetch': False}, None),
            (961, 2560, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_row_mask': False,
             'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1,
             'fused_kq_conv_unmasked_full_window': None, 'fused_math_single_item': False, 'fused_v_addr': 'item_start'},
             None),
            (2561, 3840, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
            (3841, 10240, 'epilogue_smem_rows', 'standalone', None, None, None),
            (10241, 14084, 'standalone', 'standalone', True, {'fused_conv_defer_wrap': False,
             'fused_conv_row_mask': False, 'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1,
             'fused_v_addr': 'item_start'}, None),
            (14085, 15360, 'standalone', 'standalone', True, {'fused_conv_defer_wrap': False,
             'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_tap_major': 1, 'fused_v_addr': 'item_start', 'fused_v_conv_32_lanes': False}, None),
            (15361, 30721, 'standalone', 'standalone', None, {'fused_conv_defer_wrap': False,
             'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_tap_major': 1, 'fused_v_addr': 'item_start', 'fused_v_conv_32_lanes': False}, None),
            (30722, _UNBOUNDED, 'standalone', 'standalone', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1, 'fused_unified_history_staging': None,
             'fused_v_addr': 'item_start'}, None),
        ),
    },
    5: {
        6: (
            (1, 80, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (81, 90, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_first_item_early': True, 'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1,
             'fused_v_addr': 'item_start'}, None),
            (91, 96, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1,
             'fused_v_addr': 'item_start'}, None),
            (97, 100, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_first_item_early': True, 'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1,
             'fused_v_addr': 'item_start'}, None),
            (101, 186, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (187, 192, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_unroll': False,
             'fused_math_single_item': True, 'fused_unified_history_staging': True, 'fused_v_addr': 'solve'}, None),
            (193, 480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_math_single_item': True,
             'fused_next_item_tap_l2_prefetch': True, 'fused_state_evict_first': 'always',
             'fused_unified_history_staging': True, 'fused_v_addr': 'solve', 'fused_v_conv_32_lanes': False}, None),
            (481, 528, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_math_single_item': True,
             'fused_state_evict_first': 'always', 'fused_unified_history_staging': True, 'fused_v_addr': 'solve'},
             None),
            (529, 576, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': False,
             'fused_conv_defer_wrap': True, 'fused_conv_weight_lane_offset': True, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 1, 'fused_kq_conv_unroll': True,
             'fused_math_single_item': True, 'fused_next_item_tap_l2_prefetch': True,
             'fused_prewait_history_max_waves': 0, 'fused_state_evict_first': 'always',
             'fused_u_pad_constant_copy': True, 'fused_unified_history_staging': True, 'fused_v_addr': 'solve',
             'fused_v_conv_unmasked_store': True}, None),
            (577, 624, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2,
             'fused_math_single_item': True, 'fused_next_item_tap_l2_prefetch': True,
             'fused_unified_history_staging': False, 'fused_v_addr': 'warp_uniform'}, None),
            (625, 641, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'always',
             'fused_kq_conv_pingpong': None} | {'fused_checkpoint_split': False, 'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1, 'fused_math_single_item': False,
             'fused_unified_history_staging': False, 'fused_v_addr': 'item_start'}, None),
            (642, 672, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'always',
             'fused_kq_conv_pingpong': None} | {'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (673, 720, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_pingpong': False, 'fused_kq_conv_rolled_partial': True,
             'fused_kq_conv_tap_major': 2, 'fused_next_item_tap_l2_prefetch': True, 'fused_state_evict_first': 'always',
             'fused_unified_history_staging': False, 'fused_v_addr': 'warp_uniform', 'fused_v_conv_32_lanes': False},
             None),
            (721, 960, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2,
             'fused_state_evict_first': 'always', 'fused_v_addr': 'warp_uniform'}, None),
            (961, 972, 'epilogue_smem_rows', 'epilogue_lanes', True, None,
             {'conv': {'l2_prefetch_ahead': 592,
                       'codegen_options': ('hoisted_path', 'state_rows_from_window', 'unsigned_ring_mod')}}),
            (973, 1008, 'epilogue_smem_rows', 'epilogue_lanes', False, None,
             {'conv': {'l2_prefetch_ahead': 592,
                       'codegen_options': ('hoisted_path', 'state_rows_from_window', 'unsigned_ring_mod')}}),
            (1009, _UNBOUNDED, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_inverse_branchless_select': True, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_pingpong': False, 'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2,
             'fused_kq_conv_unroll': True, 'fused_next_item_tap_l2_prefetch': True, 'fused_state_evict_first': 'always',
             'fused_unified_history_staging': False, 'fused_v_addr': 'warp_uniform', 'fused_v_conv_32_lanes': False},
             None),
        ),
        10: (
            (1, 80, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (81, 102, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_first_item_early': True, 'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1,
             'fused_v_addr': 'item_start'}, None),
            (103, 230, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (231, 240, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_pingpong': False,
             'fused_kq_conv_rolled_partial': True, 'fused_math_single_item': True,
             'fused_unified_history_staging': True, 'fused_v_addr': 'solve'}, None),
            (241, 560, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': False} | _FORM_KSSADW, None),
            (561, 640, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': False} | _FORM_KSSADW
             | {'fused_checkpoint_split': False, 'fused_kq_conv_tap_major': 1, 'fused_unified_history_staging': False},
             None),
            (641, 720, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_gate_tables_on_math_warp': False,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_pingpong': None, 'fused_kq_conv_rolled_partial': True,
             'fused_math_single_item': True, 'fused_prewait_history_max_waves': 2, 'fused_state_evict_first': 'always',
             'fused_unified_history_staging': False, 'fused_v_addr': 'warp_uniform', 'fused_v_conv_32_lanes': False},
             None),
            (721, 880, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True,
             'fused_kq_conv_tap_major': 2, 'fused_math_single_item': True, 'fused_state_evict_first': 'always',
             'fused_unified_history_staging': True, 'fused_v_addr': 'warp_uniform'}, None),
            (881, 960, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_weight_lane_offset': True, 'fused_first_item_early': False,
             'fused_k_ring_addr_per_store': True, 'fused_k_ring_store_after_inverse': True,
             'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2, 'fused_math_single_item': True,
             'fused_next_item_tap_l2_prefetch': True, 'fused_state_evict_first': 'always',
             'fused_u_pad_constant_copy': True, 'fused_unified_history_staging': True, 'fused_v_addr': 'warp_uniform',
             'fused_v_conv_unmasked_store': True}, None),
            (961, 1040, 'epilogue_smem_rows', 'epilogue_lanes', False, None,
             {'conv': {'codegen_options': ('hoisted_path', 'state_rows_from_window', 'unsigned_ring_mod')}}),
            (1041, _UNBOUNDED, 'epilogue_smem_rows', 'epilogue_lanes', None, None, None),
        ),
        20: (
            (1, 101, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (102, 123, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_conv_weight_lane_offset': False, 'fused_first_item_early': True,
             'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': False,
             'fused_k_ring_store_after_inverse': False, 'fused_v_addr': 'item_start'}, None),
            (124, 140, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_first_item_early': True, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (141, 160, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True,
             'fused_math_single_item': True, 'fused_unified_history_staging': False, 'fused_v_addr': 'item_start'},
             None),
            (161, 202, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_first_item_early': True, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (203, 502, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_first_item_early': True, 'fused_gate_tables_on_math_warp': False,
             'fused_k_ring_addr_per_store': False, 'fused_math_single_item': False, 'fused_v_addr': 'item_start'},
             None),
            (503, 580, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_kq_conv_pingpong': None, 'fused_kq_conv_unroll': False,
             'fused_next_item_tap_l2_prefetch': True, 'fused_unified_history_staging': None,
             'fused_v_addr': 'item_start', 'fused_v_conv_32_lanes': True}, None),
            (581, 640, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2,
             'fused_next_item_tap_l2_prefetch': True, 'fused_v_addr': 'warp_uniform',
             'fused_v_weights_wait_late': False}, None),
            (641, 960, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True,
             'fused_kq_conv_tap_major': 2, 'fused_next_item_tap_l2_prefetch': True, 'fused_state_evict_first': 'always',
             'fused_unified_history_staging': False, 'fused_v_addr': 'warp_uniform'}, None),
            (961, 980, 'epilogue_smem_rows', 'epilogue_lanes', True, None, None),
            (981, 1120, 'epilogue_smem_rows', 'epilogue_lanes', False, None, None),
            (1121, 4640, 'epilogue_smem_rows', 'epilogue_lanes', None, None, None),
            (4641, 5120, 'epilogue_smem_rows', 'standalone', None, None, None),
            (5121, 8000, 'standalone', 'standalone', False, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_k_ring_store_after_inverse': False,
             'fused_prewait_history_max_waves': 2, 'fused_v_addr': 'item_start'}, None),
            (8001, 8962, 'standalone', 'standalone', False, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (8963, 10240, 'standalone', 'standalone', False, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_k_ring_store_after_inverse': False,
             'fused_prewait_history_max_waves': 2, 'fused_v_addr': 'item_start'}, None),
            (10241, _UNBOUNDED, 'standalone', 'standalone', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_k_ring_store_after_inverse': False,
             'fused_prewait_history_max_waves': 2, 'fused_v_addr': 'item_start'}, None),
        ),
        24: (
            (1, 120, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
            (121, 144, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True,
             'fused_math_single_item': True, 'fused_v_addr': 'solve'}, None),
            (145, 552, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
            (553, 568, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_kq_conv_pingpong': None,
             'fused_kq_conv_unroll': False, 'fused_next_item_tap_l2_prefetch': True,
             'fused_unified_history_staging': None, 'fused_v_addr': 'item_start', 'fused_v_conv_32_lanes': True},
             None),
            (569, 576, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False}, None),
            (577, 641, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': True}
             | {'fused_checkpoint_split': False, 'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_tap_major': 1, 'fused_next_item_tap_l2_prefetch': False, 'fused_v_addr': 'item_start'},
             None),
            (642, 648, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': True}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False,
             'fused_next_item_tap_l2_prefetch': True, 'fused_unified_history_staging': False,
             'fused_v_addr': 'item_start'}, None),
            (649, 672, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_inverse_branchless_select': False,
             'fused_ptxas_o2': True} | {'fused_kq_conv_rolled_partial': True, 'fused_prewait_history_max_waves': 2,
             'fused_v_addr': 'solve'}, None),
            (673, 696, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'always',
             'fused_kq_conv_pingpong': True} | {'fused_conv_defer_wrap': True, 'fused_first_item_early': False,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2,
             'fused_v_addr': 'warp_uniform'}, None),
            (697, 4224, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_inverse_branchless_select': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_pingpong': True, 'fused_kq_conv_rolled_partial': True,
             'fused_kq_conv_tap_major': 2, 'fused_kq_conv_unroll': True, 'fused_next_item_tap_l2_prefetch': True,
             'fused_state_evict_first': 'always', 'fused_unified_history_staging': False,
             'fused_v_addr': 'warp_uniform', 'fused_v_conv_32_lanes': False}, None),
            (4225, 5376, 'epilogue_smem_rows', 'standalone', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (5377, 7632, 'standalone', 'standalone', False, None, None),
            (7633, _UNBOUNDED, 'standalone', 'standalone', None, None, None),
        ),
        40: (
            (1, 161, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (162, 440, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_first_item_early': True, 'fused_k_ring_addr_per_store': False, 'fused_math_single_item': False,
             'fused_v_addr': 'item_start'}, None),
            (441, 480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_math_single_item': True,
             'fused_unified_history_staging': True, 'fused_v_addr': 'solve', 'fused_v_conv_32_lanes': False}, None),
            (481, 580, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_v_weights_wait_late': False}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_math_single_item': False,
             'fused_v_addr': 'item_start'}, None),
            (581, 600, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_v_weights_wait_late': False}
             | {'fused_checkpoint_split': False, 'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_tap_major': 1, 'fused_next_item_tap_l2_prefetch': False, 'fused_v_addr': 'item_start'},
             None),
            (601, 640, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_conv_row_mask': True, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_pingpong': False, 'fused_kq_conv_tap_major': 2, 'fused_math_single_item': True,
             'fused_next_item_tap_l2_prefetch': True, 'fused_v_addr': 'warp_uniform', 'fused_v_conv_32_lanes': True},
             None),
            (641, 720, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 1,
             'fused_next_item_tap_l2_prefetch': False, 'fused_v_addr': 'solve'}, None),
            (721, 760, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': True, 'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2,
             'fused_kq_conv_unmasked_full_window': False, 'fused_math_single_item': True, 'fused_ptxas_o2': False,
             'fused_v_addr': 'warp_uniform'}, None),
            (761, 920, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2,
             'fused_v_addr': 'warp_uniform', 'fused_v_conv_32_lanes': False}, None),
            (921, 960, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_v_conv_32_lanes': False}
             | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2, 'fused_v_addr': 'warp_uniform'},
             None),
            (961, 1040, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_inverse_branchless_select': False, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_pingpong': None, 'fused_kq_conv_unroll': False, 'fused_next_item_tap_l2_prefetch': False,
             'fused_unified_history_staging': None, 'fused_v_addr': 'item_start', 'fused_v_conv_32_lanes': True},
             None),
            (1041, 1160, 'epilogue_lanes', 'epilogue_lanes', False, {'fused_conv_defer_wrap': False,
             'fused_inverse_branchless_select': False, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_pingpong': None, 'fused_kq_conv_unroll': False, 'fused_next_item_tap_l2_prefetch': False,
             'fused_unified_history_staging': None, 'fused_v_addr': 'item_start', 'fused_v_conv_32_lanes': True},
             None),
            (1161, 1240, 'epilogue_lanes', 'epilogue_lanes', False, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_kq_conv_unroll': False,
             'fused_next_item_tap_l2_prefetch': True, 'fused_v_addr': 'item_start'}, None),
            (1241, 1280, 'epilogue_lanes', 'epilogue_lanes', None, None,
             {'conv': {'codegen_options': ('hoisted_path', 'state_rows_from_window', 'unsigned_ring_mod')}}),
            (1281, 1600, 'epilogue_lanes', 'epilogue_lanes', False, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_ptxas_o2': False, 'fused_v_addr': 'solve'}, None),
            (1601, 4480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_ptxas_o2': False, 'fused_v_addr': 'solve'}, None),
            (4481, 5120, 'epilogue_lanes', 'standalone', None, None, None),
            (5121, 6082, 'standalone', 'standalone', False, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (6083, 7800, 'standalone', 'standalone', False, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_k_ring_store_after_inverse': False,
             'fused_prewait_history_max_waves': 2, 'fused_v_addr': 'item_start'}, None),
            (7801, 14082, 'standalone', 'standalone', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_k_ring_store_after_inverse': False,
             'fused_prewait_history_max_waves': 2, 'fused_v_addr': 'item_start'}, None),
            (14083, 17924, 'standalone', 'standalone', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (17925, _UNBOUNDED, 'standalone', 'standalone', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_k_ring_store_after_inverse': False,
             'fused_prewait_history_max_waves': 2, 'fused_v_addr': 'item_start'}, None),
        ),
        80: (
            (1, 161, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_math_single_item': False, 'fused_v_addr': 'item_start'},
             None),
            (162, 320, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_first_item_early': True, 'fused_k_ring_addr_per_store': False, 'fused_math_single_item': False,
             'fused_next_item_tap_l2_prefetch': False, 'fused_v_addr': 'item_start'}, None),
            (321, 400, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': False,
             'fused_math_single_item': False, 'fused_v_addr': 'item_start'}, None),
            (401, 480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_math_single_item': False,
             'fused_v_addr': 'warp_uniform', 'fused_v_conv_unmasked_store': False}, None),
            (481, 560, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True,
             'fused_math_single_item': True, 'fused_v_addr': 'warp_uniform'}, None),
            (561, 640, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': True, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_pingpong': False,
             'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2, 'fused_math_single_item': False,
             'fused_v_addr': 'warp_uniform'}, None),
            (641, 720, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': False} | _FORM_K
             | {'fused_math_single_item': False, 'fused_v_addr': 'item_start'}, None),
            (721, 880, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': False} | _FORM_K
             | {'fused_conv_defer_wrap': False, 'fused_inverse_branchless_select': False,
             'fused_kq_conv_pingpong': None, 'fused_kq_conv_unroll': False, 'fused_next_item_tap_l2_prefetch': False,
             'fused_unified_history_staging': None, 'fused_v_addr': 'item_start', 'fused_v_conv_32_lanes': True},
             None),
            (881, 960, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_inverse_branchless_select': False, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_pingpong': None, 'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2,
             'fused_kq_conv_unroll': False, 'fused_next_item_tap_l2_prefetch': False,
             'fused_unified_history_staging': None, 'fused_v_addr': 'warp_uniform', 'fused_v_conv_32_lanes': False},
             None),
            (961, 1120, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_inverse_branchless_select': False, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_pingpong': None, 'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2,
             'fused_kq_conv_unroll': False, 'fused_next_item_tap_l2_prefetch': False,
             'fused_unified_history_staging': None, 'fused_v_addr': 'warp_uniform', 'fused_v_conv_32_lanes': False},
             None),
            (1121, 1200, 'epilogue_lanes', 'epilogue_lanes', False, {'fused_conv_defer_wrap': True,
             'fused_inverse_branchless_select': False, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_pingpong': None, 'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2,
             'fused_kq_conv_unroll': False, 'fused_next_item_tap_l2_prefetch': False,
             'fused_unified_history_staging': None, 'fused_v_addr': 'warp_uniform', 'fused_v_conv_32_lanes': False},
             None),
            (1201, 1280, 'epilogue_lanes', 'epilogue_lanes', None, None, {'conv': {'l2_prefetch_ahead': 592}}),
            (1281, 1760, 'epilogue_lanes', 'epilogue_lanes', False, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_pingpong': True,
             'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2,
             'fused_next_item_tap_l2_prefetch': True, 'fused_ptxas_o2': False, 'fused_v_addr': 'warp_uniform'}, None),
            (1761, 2000, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_pingpong': True,
             'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2, 'fused_kq_conv_unroll': False,
             'fused_next_item_tap_l2_prefetch': True, 'fused_v_addr': 'warp_uniform'}, None),
            (2001, 3840, 'epilogue_lanes', 'epilogue_lanes', False, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_pingpong': True,
             'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2, 'fused_kq_conv_unroll': False,
             'fused_next_item_tap_l2_prefetch': True, 'fused_v_addr': 'warp_uniform'}, None),
            (3841, 6400, 'epilogue_lanes', 'standalone', None, None, None),
            (6401, 10240, 'standalone', 'standalone', None, None, None),
            (10241, 12160, 'standalone', 'standalone', True, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': False, 'fused_k_ring_store_after_inverse': False,
             'fused_prewait_history_max_waves': 2, 'fused_v_addr': 'item_start'}, None),
            (12161, 25601, 'standalone', 'standalone', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_k_ring_store_after_inverse': False,
             'fused_prewait_history_max_waves': 2, 'fused_v_addr': 'item_start'}, None),
            (25602, _UNBOUNDED, 'standalone', 'standalone', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
        ),
    },
    6: {
        6: (
            (1, 18, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True, 'fused_v_addr': 'solve'}, None),
            (19, 20, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_weight_lane_offset': True,
             'fused_next_item_tap_l2_prefetch': True,
              'fused_k_ring_store_after_inverse': True, 'fused_v_conv_unmasked_store': True,
              'fused_u_pad_constant_copy': True, 'fused_v_conv_32_lanes': True,
               'fused_v_weights_wait_late': False} | {'fused_conv_defer_wrap': False,
               'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (21, 48, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_conv_row_mask': False, 'fused_conv_weight_lane_offset': True,
             'fused_inverse_branchless_select': True, 'fused_k_ring_addr_per_store': True,
             'fused_k_ring_store_after_inverse': True, 'fused_kq_conv_pingpong': None, 'fused_kq_conv_unroll': False,
             'fused_next_item_tap_l2_prefetch': True, 'fused_state_evict_first': None,
             'fused_u_pad_constant_copy': True, 'fused_v_addr': 'solve', 'fused_v_conv_32_lanes': True,
             'fused_v_conv_unmasked_store': True, 'fused_v_weights_wait_late': True}, None),
            (49, 138, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': True, 'fused_conv_weight_lane_offset': True,
             'fused_inverse_branchless_select': True, 'fused_k_ring_addr_per_store': True,
             'fused_k_ring_store_after_inverse': True, 'fused_kq_conv_pingpong': False, 'fused_kq_conv_unroll': True,
             'fused_state_evict_first': 'waves', 'fused_u_pad_constant_copy': True, 'fused_v_addr': 'solve',
             'fused_v_conv_32_lanes': True, 'fused_v_conv_unmasked_store': True}, None),
            (139, 140, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_first_item_early': False} | {'fused_conv_defer_wrap': False, 'fused_conv_row_mask': False,
             'fused_conv_weight_lane_offset': False, 'fused_inverse_branchless_select': False,
             'fused_k_ring_addr_per_store': False, 'fused_k_ring_store_after_inverse': False,
             'fused_kq_conv_pingpong': None, 'fused_kq_conv_unroll': False, 'fused_state_evict_first': None,
             'fused_u_pad_constant_copy': False, 'fused_v_addr': 'item_start', 'fused_v_conv_32_lanes': False,
             'fused_v_conv_unmasked_store': False}, None),
            (141, 144, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': True, 'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True,
             'fused_v_addr': 'solve'}, None),
            (145, 150, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': True, 'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True,
             'fused_v_addr': 'solve'}, None),
            (151, 320, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': True, 'fused_first_item_early': True, 'fused_gate_tables_on_math_warp': False,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_pingpong': None, 'fused_kq_conv_rolled_partial': True,
             'fused_kq_conv_unroll': False, 'fused_math_single_item': True, 'fused_next_item_tap_l2_prefetch': True,
             'fused_state_evict_first': None, 'fused_v_addr': 'warp_uniform'}, None),
            (321, 336, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_math_single_item': True, 'fused_v_addr': 'solve'}, None),
            (337, 384, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_math_single_item': True, 'fused_v_addr': 'solve'}, None),
            (385, 480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_math_single_item': True, 'fused_v_addr': 'solve'}, None),
            (481, 560, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2, 'fused_math_single_item': False,
             'fused_v_addr': 'warp_uniform'}, None),
            (561, 641, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_math_single_item': False,
             'fused_next_item_tap_l2_prefetch': True, 'fused_v_addr': 'solve', 'fused_v_conv_32_lanes': True}, None),
            (642, 720, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_gate_tables_on_math_warp': False,
             'fused_k_ring_addr_per_store': True, 'fused_state_evict_first': 'always', 'fused_v_addr': 'solve'}, None),
            (721, 768, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_gate_tables_on_math_warp': False,
             'fused_k_ring_addr_per_store': True, 'fused_state_evict_first': 'always', 'fused_v_addr': 'solve'}, None),
            (769, 1488, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_first_item_early': False, 'fused_gate_tables_on_math_warp': False,
             'fused_k_ring_addr_per_store': True, 'fused_v_addr': 'solve'}, None),
            (1489, _UNBOUNDED, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_first_item_early': False, 'fused_gate_tables_on_math_warp': False,
             'fused_k_ring_addr_per_store': True, 'fused_v_addr': 'solve'}, None),
        ),
        10: (
            (1, 20, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2,
             'fused_v_addr': 'solve'}, None),
            (21, 120, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': False, 'fused_conv_weight_lane_offset': True,
             'fused_inverse_branchless_select': False, 'fused_k_ring_addr_per_store': True,
             'fused_k_ring_store_after_inverse': True, 'fused_kq_conv_pingpong': None, 'fused_kq_conv_unroll': False,
             'fused_next_item_tap_l2_prefetch': True, 'fused_state_evict_first': None,
             'fused_u_pad_constant_copy': True, 'fused_v_addr': 'solve', 'fused_v_conv_32_lanes': True,
             'fused_v_conv_unmasked_store': True}, None),
            (121, 141, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': False, 'fused_conv_weight_lane_offset': True,
             'fused_inverse_branchless_select': False, 'fused_k_ring_addr_per_store': True,
             'fused_k_ring_store_after_inverse': True, 'fused_kq_conv_pingpong': None, 'fused_kq_conv_unroll': False,
             'fused_next_item_tap_l2_prefetch': True, 'fused_state_evict_first': None,
             'fused_u_pad_constant_copy': True, 'fused_v_addr': 'solve', 'fused_v_conv_32_lanes': True,
             'fused_v_conv_unmasked_store': True}, None),
            (142, 151, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': False, 'fused_first_item_early': False, 'fused_k_ring_addr_per_store': False,
             'fused_v_addr': 'item_start'}, None),
            (152, 321, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': False, 'fused_first_item_early': True, 'fused_gate_tables_on_math_warp': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_pingpong': False, 'fused_kq_conv_unroll': True,
             'fused_next_item_tap_l2_prefetch': False, 'fused_state_evict_first': 'waves', 'fused_v_addr': 'solve'},
             None),
            (322, 480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_gate_tables_on_math_warp': True, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': False, 'fused_v_addr': 'solve'}, None),
            (481, 560, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2, 'fused_math_single_item': True,
             'fused_v_addr': 'warp_uniform'}, None),
            (561, 640, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2,
             'fused_math_single_item': True, 'fused_next_item_tap_l2_prefetch': True,
             'fused_state_evict_first': 'always', 'fused_v_addr': 'warp_uniform', 'fused_v_conv_32_lanes': True},
             None),
            (641, 800, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': True, 'fused_v_addr': 'solve'},
             None),
            (801, 880, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': True, 'fused_v_addr': 'solve'},
             None),
            (881, 1040, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': True, 'fused_k_ring_addr_per_store': True, 'fused_v_addr': 'solve'}, None),
            (1041, 1120, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': True, 'fused_gate_tables_on_math_warp': True, 'fused_k_ring_addr_per_store': True,
             'fused_v_addr': 'solve'}, None),
            (1121, 3130, 'epilogue_lanes', 'epilogue_lanes', True, None, None),
            (3131, 3135, 'epilogue_lanes', 'epilogue_lanes', True, None, None),
            (3136, _UNBOUNDED, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': True, 'fused_k_ring_addr_per_store': True, 'fused_next_item_tap_l2_prefetch': True,
             'fused_v_addr': 'solve'}, None),
        ),
        20: (
            (1, 80, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_pingpong': None,
             'fused_kq_conv_unroll': False, 'fused_next_item_tap_l2_prefetch': True, 'fused_state_evict_first': None,
             'fused_v_addr': 'solve'}, None),
            (81, 140, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_pingpong': None,
             'fused_kq_conv_unroll': False, 'fused_next_item_tap_l2_prefetch': True, 'fused_state_evict_first': None,
             'fused_v_addr': 'solve', 'fused_v_weights_wait_late': True}, None),
            (141, 220, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True, 'fused_v_addr': 'solve'}, None),
            (221, 582, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_gate_tables_on_math_warp': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_unroll': True,
             'fused_next_item_tap_l2_prefetch': False, 'fused_state_evict_first': 'waves', 'fused_v_addr': 'solve'},
             None),
            (583, 642, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2,
             'fused_math_single_item': False, 'fused_next_item_tap_l2_prefetch': True, 'fused_v_addr': 'warp_uniform',
             'fused_v_conv_32_lanes': False}, None),
            (643, 800, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': True, 'fused_v_addr': 'solve'},
             None),
            (801, 1120, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': True, 'fused_v_addr': 'solve'},
             None),
            (1121, 3060, 'epilogue_lanes', 'epilogue_lanes', True, None, None),
            (3061, 3200, 'epilogue_lanes', 'epilogue_lanes', False, None, None),
            (3201, 5122, 'standalone', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_math_single_item': True,
             'fused_next_item_tap_l2_prefetch': True, 'fused_v_addr': 'solve', 'fused_v_weights_wait_late': True},
             None),
            (5123, 8962, 'standalone', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_kq_conv_unroll': False, 'fused_v_addr': 'item_start'}
              | {'fused_conv_row_mask': True, 'fused_kq_conv_unmasked_full_window': False}, None),
            (8963, _UNBOUNDED, 'standalone', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_conv_row_mask': True, 'fused_k_ring_addr_per_store': False,
             'fused_k_ring_store_after_inverse': True, 'fused_kq_conv_unmasked_full_window': False,
             'fused_kq_conv_unroll': False, 'fused_v_addr': 'item_start'}, None),
        ),
        24: (
            (1, 144, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False}, None),
            (145, 552, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
            (553, 568, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'always',
             'fused_first_item_early': False} | {'fused_conv_defer_wrap': False,
             'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_unroll': False, 'fused_next_item_tap_l2_prefetch': True, 'fused_v_addr': 'item_start'},
             None),
            (569, 571, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'always',
             'fused_first_item_early': False} | {'fused_checkpoint_split': False, 'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_math_single_item': False,
             'fused_next_item_tap_l2_prefetch': False, 'fused_v_addr': 'item_start', 'fused_v_conv_32_lanes': False},
             None),
            (572, 576, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_gate_tables_on_math_warp': False,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2, 'fused_kq_conv_unroll': False,
             'fused_math_single_item': True, 'fused_next_item_tap_l2_prefetch': True,
             'fused_state_evict_first': 'always', 'fused_v_addr': 'warp_uniform'}, None),
            (577, 744, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
            (745, 768, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_first_item_early': False, 'fused_gate_tables_on_math_warp': False,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_unroll': False, 'fused_v_addr': 'solve'}, None),
            (769, 1344, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_gate_tables_on_math_warp': False,
             'fused_next_item_tap_l2_prefetch': False, 'fused_state_evict_first': 'waves'}, None),
            (1345, 1728, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': True, 'fused_v_addr': 'solve'},
             None),
            (1729, 1920, 'epilogue_lanes', 'epilogue_lanes', True, None, None),
            (1921, 2112, 'epilogue_lanes', 'epilogue_lanes', True, None, {'conv': {'min_blocks': 8}}),
            (2113, 2400, 'epilogue_lanes', 'epilogue_lanes', True, None, None),
            (2401, 2496, 'epilogue_lanes', 'epilogue_lanes', False, None, None),
            (2497, 4320, 'standalone', 'epilogue_lanes', False, None, None),
            (4321, _UNBOUNDED, 'standalone', 'epilogue_lanes', None, None, None),
        ),
        40: (
            (1, 120, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': True, 'fused_gate_tables_on_math_warp': False,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2, 'fused_kq_conv_unroll': False,
             'fused_math_single_item': True, 'fused_next_item_tap_l2_prefetch': True, 'fused_state_evict_first': None,
             'fused_v_addr': 'warp_uniform', 'fused_v_weights_wait_late': False}, None),
            (121, 160, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2,
             'fused_kq_conv_unroll': False, 'fused_math_single_item': True, 'fused_next_item_tap_l2_prefetch': True,
             'fused_state_evict_first': None, 'fused_v_addr': 'warp_uniform', 'fused_v_weights_wait_late': False},
             None),
            (161, 560, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': False, 'fused_kq_conv_tap_major': 2, 'fused_kq_conv_unroll': False,
             'fused_math_single_item': True, 'fused_next_item_tap_l2_prefetch': True, 'fused_state_evict_first': None,
             'fused_v_addr': 'warp_uniform'}, None),
            (561, 640, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': False, 'fused_math_single_item': False,
             'fused_next_item_tap_l2_prefetch': True, 'fused_v_addr': 'item_start', 'fused_v_conv_32_lanes': False,
             'fused_v_weights_wait_late': False}, None),
            (641, 721, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_next_item_tap_l2_prefetch': True}, None),
            (722, 843, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': False, 'fused_kq_conv_unroll': False,
             'fused_v_addr': 'item_start'}, None),
            (844, 920, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': True, 'fused_v_addr': 'solve'},
             None),
            (921, 1160, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': True, 'fused_v_addr': 'solve'},
             None),
            (1161, 1240, 'epilogue_lanes', 'epilogue_lanes', False, None, None),
            (1241, 1280, 'epilogue_lanes', 'epilogue_lanes', False, None, {'conv': {'l2_prefetch_ahead': 592}}),
            (1281, 2560, 'epilogue_lanes', 'epilogue_lanes', False, None, None),
            (2561, 3680, 'standalone', 'epilogue_lanes', False, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_math_single_item': True,
             'fused_next_item_tap_l2_prefetch': True, 'fused_v_addr': 'warp_uniform',
             'fused_v_weights_wait_late': True}, None),
            (3681, 4481, 'standalone', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_math_single_item': True,
             'fused_next_item_tap_l2_prefetch': True, 'fused_v_addr': 'warp_uniform',
             'fused_v_weights_wait_late': True}, None),
            (4482, 8962, 'standalone', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_k_ring_store_after_inverse': False,
             'fused_kq_conv_pingpong': True, 'fused_kq_conv_unroll': False, 'fused_v_addr': 'solve'}, None),
            (8963, _UNBOUNDED, 'standalone', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_k_ring_store_after_inverse': False,
             'fused_kq_conv_pingpong': True, 'fused_kq_conv_unroll': False, 'fused_v_addr': 'solve'}, None),
        ),
        80: (
            (1, 160, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_unroll': False, 'fused_math_single_item': True, 'fused_next_item_tap_l2_prefetch': True,
             'fused_state_evict_first': None, 'fused_v_addr': 'warp_uniform', 'fused_v_weights_wait_late': True},
             None),
            (161, 401, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_gate_tables_on_math_warp': True, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': False, 'fused_math_single_item': False,
             'fused_next_item_tap_l2_prefetch': True, 'fused_v_addr': 'solve'}, None),
            (402, 1840, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_k_ring_store_after_inverse': True,
             'fused_kq_conv_tap_major': 1, 'fused_math_single_item': False, 'fused_v_addr': 'solve'}, None),
            (1841, 2560, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_k_ring_store_after_inverse': True,
             'fused_math_single_item': True, 'fused_state_evict_first': 'waves', 'fused_v_addr': 'solve',
             'fused_v_weights_wait_late': True}, None),
            (2561, 5121, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_k_ring_store_after_inverse': True,
             'fused_math_single_item': True, 'fused_v_addr': 'solve', 'fused_v_weights_wait_late': True}, None),
            (5122, 25601, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_k_ring_store_after_inverse': True,
             'fused_kq_conv_unroll': False, 'fused_math_single_item': True, 'fused_v_addr': 'solve',
             'fused_v_weights_wait_late': True}, None),
            (25602, 28160, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_k_ring_store_after_inverse': True,
             'fused_prewait_history_max_waves': 2, 'fused_v_addr': 'item_start', 'fused_v_conv_32_lanes': False},
             None),
            (28161, _UNBOUNDED, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_k_ring_store_after_inverse': True,
             'fused_kq_conv_unroll': False, 'fused_prewait_history_max_waves': 2, 'fused_v_addr': 'item_start',
             'fused_v_conv_32_lanes': False}, None),
        ),
    },
    7: {
        6: (
            (1, 6, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_unmasked_full_window': False, 'fused_v_addr': 'solve'}, None),
            (7, 12, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_unroll': True,
             'fused_math_single_item': False, 'fused_ptxas_o2': False, 'fused_v_addr': 'solve'}, None),
            (13, 40, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False,
             'fused_k_ring_addr_per_store': False, 'fused_kq_conv_rolled_partial': True, 'fused_ptxas_o2': False,
             'fused_v_addr': 'item_start'}, None),
            (41, 48, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False,
             'fused_ptxas_o2': False} | {'fused_k_ring_addr_per_store': False, 'fused_kq_conv_pingpong': None,
             'fused_v_addr': 'item_start', 'fused_v_weights_wait_late': True}, None),
            (49, 80, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': False} | {'fused_kq_conv_pingpong': None, 'fused_v_addr': 'solve'}, None),
            (81, 186, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': False} | _FORM_KUSADW | {'fused_kq_conv_rolled_partial': False}, None),
            (187, 192, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_next_item_tap_l2_prefetch': False,
             'fused_ptxas_o2': False} | _FORM_KUSADW | {'fused_kq_conv_rolled_partial': False}, None),
            (193, 290, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': False} | _FORM_USADW | {'fused_kq_conv_rolled_partial': False}, None),
            (291, 320, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': False} | {'fused_kq_conv_pingpong': False, 'fused_v_addr': 'solve'}, None),
            (321, 400, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': False, 'fused_v_addr': 'solve'}, None),
            (401, 560, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_math_single_item': True, 'fused_ptxas_o2': False,
             'fused_v_addr': 'solve'}, None),
            (561, 720, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': True,
             'fused_ptxas_o2': False, 'fused_v_addr': 'warp_uniform'}, None),
            (721, 800, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_kq_conv_pingpong': False, 'fused_kq_conv_tap_major': 2,
             'fused_kq_conv_unroll': True, 'fused_next_item_tap_l2_prefetch': True,
             'fused_prewait_history_max_waves': 2, 'fused_prewait_history_on_math_warp': True, 'fused_ptxas_o2': True,
             'fused_unified_history_staging': False, 'fused_v_addr': 'warp_uniform'}, None),
            (801, 1116, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': True,
             'fused_ptxas_o2': True, 'fused_v_addr': 'warp_uniform'}, None),
            (1117, 1121, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_pingpong': True, 'fused_kq_conv_tap_major': 2, 'fused_prewait_history_max_waves': 0,
             'fused_ptxas_o2': False, 'fused_v_addr': 'warp_uniform', 'fused_v_conv_32_lanes': False}, None),
            (1122, 1488, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_pingpong': True, 'fused_ptxas_o2': False, 'fused_v_addr': 'warp_uniform'}, None),
            (1489, 1794, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_pingpong': None, 'fused_prewait_history_max_waves': 2, 'fused_ptxas_o2': False,
             'fused_state_evict_first': 'always', 'fused_v_addr': 'warp_uniform'}, None),
            (1795, 2560, 'epilogue_lanes', 'epilogue_lanes', False, {'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_pingpong': None, 'fused_prewait_history_max_waves': 2, 'fused_ptxas_o2': False,
             'fused_state_evict_first': 'always', 'fused_v_addr': 'warp_uniform'}, None),
            (2561, 8960, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'always',
             'fused_kq_conv_pingpong': None, 'fused_ptxas_o2': True,
              'fused_math_single_item': False, 'fused_conv_defer_wrap': False} | {'fused_first_item_early': True,
               'fused_k_ring_store_after_inverse': True, 'fused_kq_conv_rolled_partial': False,
               'fused_v_addr': 'solve'}, None),
            (8961, _UNBOUNDED, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_state_evict_first': 'always', 'fused_kq_conv_pingpong': None, 'fused_ptxas_o2': True} | _FORM_KS,
             None),
        ),
        10: (
            (1, 10, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_kq_conv_unmasked_full_window': False} | {'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_rolled_partial': True, 'fused_v_addr': 'item_start'}, None),
            (11, 20, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_unroll': True, 'fused_ptxas_o2': False,
             'fused_v_addr': 'item_start'}, None),
            (21, 30, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': True,
             'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_unroll': True, 'fused_ptxas_o2': False}, None),
            (31, 40, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_ptxas_o2': False,
             'fused_v_addr': 'solve'}, None),
            (41, 70, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_pingpong': None, 'fused_math_single_item': True,
             'fused_ptxas_o2': False, 'fused_v_addr': 'solve', 'fused_v_weights_wait_late': True}, None),
            (71, 80, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': False} | {'fused_kq_conv_tap_major': 2}, None),
            (81, 290, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2, 'fused_math_single_item': True,
             'fused_ptxas_o2': False, 'fused_v_addr': 'warp_uniform'}, None),
            (291, 320, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_pingpong': False, 'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2,
             'fused_ptxas_o2': False, 'fused_v_addr': 'warp_uniform'}, None),
            (321, 400, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': False} | _FORM_KU, None),
            (401, 560, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': False}, None),
            (561, 640, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_state_evict_first': 'always', 'fused_prewait_history_max_waves': 2,
              'fused_ptxas_o2': False} | _FORM_KUG2DWCSRP,
             None),
            (641, 723, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': True} | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_rolled_partial': False, 'fused_kq_conv_tap_major': 1, 'fused_math_single_item': False,
             'fused_v_addr': 'item_start'}, None),
            (724, 800, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': True} | {'fused_conv_defer_wrap': False, 'fused_next_item_tap_l2_prefetch': True,
             'fused_v_addr': 'solve'}, None),
            (801, 1120, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': True} | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False,
             'fused_v_addr': 'item_start', 'fused_v_conv_32_lanes': False}, None),
            (1121, 1200, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': False} | {'fused_kq_conv_tap_major': 1, 'fused_v_addr': 'solve'}, None),
            (1201, 1280, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_kq_conv_pingpong': None,
             'fused_ptxas_o2': False} | _FORM_KUSADW | {'fused_kq_conv_tap_major': 1,
             'fused_prewait_history_max_waves': 2}, None),
            (1281, 1520, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_kq_conv_pingpong': None,
             'fused_kq_conv_tap_major': 1, 'fused_math_single_item': True, 'fused_prewait_history_max_waves': 2},
             None),
            (1521, 1600, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_kq_conv_pingpong': True,
             'fused_ptxas_o2': False} | _FORM_KUSADW | {'fused_kq_conv_tap_major': 1,
             'fused_prewait_history_max_waves': 2}, None),
            (1601, 1680, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_kq_conv_pingpong': True,
             'fused_kq_conv_tap_major': 1, 'fused_math_single_item': True, 'fused_prewait_history_max_waves': 2,
             'fused_state_evict_first': 'waves'}, None),
            (1681, 1760, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'waves',
             'fused_kq_conv_pingpong': True,
              'fused_ptxas_o2': False} | _FORM_KUSADW | {'fused_kq_conv_tap_major': 1,
               'fused_prewait_history_max_waves': 2}, None),
            (1761, 1840, 'epilogue_lanes', 'epilogue_lanes', False, None,
             {'conv': {'codegen_options': ('hoisted_path', 'unsigned_ring_mod', 'incremental_row_addr')}}),
            (1841, 1920, 'epilogue_lanes', 'epilogue_lanes', False, None, None),
            (1921, 2560, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
            (2561, 3200, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': True, 'fused_math_single_item': False, 'fused_conv_defer_wrap': False}, None),
            (3201, 8960, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_store_after_inverse': True, 'fused_kq_conv_tap_major': 2, 'fused_math_single_item': False,
             'fused_ptxas_o2': False, 'fused_state_evict_first': 'always'}, None),
            (8961, _UNBOUNDED, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_state_evict_first': 'always', 'fused_ptxas_o2': False} | _FORM_KS, None),
        ),
        20: (
            (1, 20, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2,
             'fused_kq_conv_unroll': True, 'fused_math_single_item': False, 'fused_v_addr': 'warp_uniform'}, None),
            (21, 40, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False,
             'fused_ptxas_o2': False} | {'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2,
             'fused_math_single_item': False, 'fused_v_addr': 'warp_uniform'}, None),
            (41, 60, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_kq_conv_unmasked_full_window': False,
             'fused_ptxas_o2': False} | _FORM_KUSADW | {'fused_first_item_early': False, 'fused_kq_conv_tap_major': 2,
             'fused_v_weights_wait_late': True}, None),
            (61, 80, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_math_single_item': True, 'fused_ptxas_o2': False, 'fused_v_addr': 'warp_uniform',
             'fused_v_conv_32_lanes': True}, None),
            (81, 280, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_kq_conv_rolled_partial': True,
             'fused_ptxas_o2': False, 'fused_v_addr': 'warp_uniform'}, None),
            (281, 340, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_pingpong': False, 'fused_kq_conv_rolled_partial': True,
             'fused_math_single_item': True, 'fused_ptxas_o2': False, 'fused_v_addr': 'warp_uniform'}, None),
            (341, 400, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_kq_conv_tap_major': 2, 'fused_ptxas_o2': False,
             'fused_v_addr': 'warp_uniform'}, None),
            (401, 560, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_math_single_item': True, 'fused_ptxas_o2': False,
             'fused_v_addr': 'solve'}, None),
            (561, 580, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_inverse_branchless_select': False, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_pingpong': None, 'fused_kq_conv_rolled_partial': False, 'fused_math_single_item': True,
             'fused_ptxas_o2': False, 'fused_v_addr': 'solve', 'fused_v_conv_unmasked_store': False}, None),
            (581, 1120, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': True} | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_rolled_partial': False, 'fused_kq_conv_tap_major': 1, 'fused_math_single_item': False,
             'fused_v_addr': 'item_start'}, None),
            (1121, 1280, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_kq_conv_pingpong': True,
             'fused_ptxas_o2': True} | _FORM_KS | {'fused_conv_defer_wrap': False, 'fused_kq_conv_tap_major': 1,
             'fused_prewait_history_max_waves': 2}, None),
            (1281, 1440, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': False} | {'fused_prewait_history_max_waves': 2, 'fused_v_addr': 'solve'}, None),
            (1441, 1600, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2, 'fused_math_single_item': False,
             'fused_ptxas_o2': False, 'fused_v_addr': 'warp_uniform', 'fused_v_conv_32_lanes': False}, None),
            (1601, 1760, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False,
             'fused_math_single_item': False, 'fused_prewait_history_max_waves': 0, 'fused_ptxas_o2': False,
             'fused_state_evict_first': 'waves', 'fused_v_conv_32_lanes': False}, None),
            (1761, 2560, 'epilogue_lanes', 'epilogue_lanes', None, None, {'conv': {'static_shape': False}}),
            (2561, 3360, 'epilogue_lanes', 'epilogue_lanes', False,
             {'fused_ptxas_o2': True, 'fused_math_single_item': False, 'fused_conv_defer_wrap': False}, None),
            (3361, 3520, 'epilogue_lanes', 'epilogue_lanes', False,
             {'fused_ptxas_o2': True, 'fused_math_single_item': False, 'fused_conv_defer_wrap': False},
             {'conv': {'conv_state_store_hint': 'evict_first'}}),
            (3521, 3940, 'standalone', 'epilogue_lanes', False, {'fused_conv_defer_wrap': True,
             'fused_k_ring_store_after_inverse': True, 'fused_math_single_item': False, 'fused_ptxas_o2': False},
             None),
            (3941, 8960, 'standalone', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_store_after_inverse': True, 'fused_math_single_item': False, 'fused_ptxas_o2': False},
             None),
            (8961, _UNBOUNDED, 'standalone', 'epilogue_lanes', None,
             {'fused_ptxas_o2': False} | {'fused_k_ring_store_after_inverse': True}, None),
        ),
        24: (
            (1, 24, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_kq_conv_unroll': False} | {'fused_v_addr': 'warp_uniform'}, None),
            (25, 48, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_kq_conv_unmasked_full_window': False} | {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': False, 'fused_kq_conv_tap_major': 2,
             'fused_v_addr': 'warp_uniform', 'fused_v_weights_wait_late': False}, None),
            (49, 96, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_v_conv_32_lanes': False,
             'fused_ptxas_o2': True} | {'fused_kq_conv_pingpong': True, 'fused_kq_conv_rolled_partial': True,
             'fused_kq_conv_tap_major': 2, 'fused_kq_conv_unroll': False, 'fused_v_addr': 'warp_uniform',
             'fused_v_weights_wait_late': False}, None),
            (97, 160, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_pingpong': True, 'fused_kq_conv_rolled_partial': True,
             'fused_kq_conv_tap_major': 2, 'fused_kq_conv_unroll': False, 'fused_math_single_item': True,
             'fused_ptxas_o2': False, 'fused_v_addr': 'warp_uniform', 'fused_v_conv_32_lanes': False}, None),
            (161, 580, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_math_single_item': True, 'fused_ptxas_o2': False,
             'fused_v_addr': 'warp_uniform'}, None),
            (581, 840, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_ptxas_o2': False,
             'fused_unified_history_staging': True, 'fused_v_addr': 'solve'}, None),
            (841, 880, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': False,
             'fused_conv_defer_wrap': True, 'fused_inverse_branchless_select': False,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2, 'fused_math_single_item': False,
             'fused_next_item_tap_l2_prefetch': False, 'fused_ptxas_o2': False, 'fused_state_evict_first': None,
             'fused_v_addr': 'warp_uniform'}, None),
            (881, 1104, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': True}, None),
            (1105, 1108, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': False} | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_pingpong': True, 'fused_kq_conv_tap_major': 2, 'fused_v_addr': 'warp_uniform'}, None),
            (1109, 1114, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': False} | {'fused_first_item_early': True, 'fused_k_ring_store_after_inverse': True,
             'fused_kq_conv_pingpong': True, 'fused_kq_conv_rolled_partial': False, 'fused_kq_conv_tap_major': 2,
             'fused_next_item_tap_l2_prefetch': False}, None),
            (1115, 1129, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': False} | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_pingpong': True, 'fused_kq_conv_tap_major': 2, 'fused_v_addr': 'warp_uniform'}, None),
            (1130, 1344, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': False} | {'fused_first_item_early': True, 'fused_k_ring_store_after_inverse': True,
             'fused_kq_conv_pingpong': True, 'fused_kq_conv_rolled_partial': False, 'fused_kq_conv_tap_major': 2,
             'fused_next_item_tap_l2_prefetch': False}, None),
            (1345, 1440, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'always',
             'fused_ptxas_o2': False} | {'fused_kq_conv_pingpong': True}, None),
            (1441, 1536, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True,
             'fused_ptxas_o2': False, 'fused_state_evict_first': 'always', 'fused_v_addr': 'warp_uniform'}, None),
            (1537, 1728, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 1,
             'fused_kq_conv_unroll': True, 'fused_math_single_item': False, 'fused_next_item_tap_l2_prefetch': True,
             'fused_prewait_history_max_waves': 0, 'fused_prewait_history_on_math_warp': True, 'fused_ptxas_o2': False,
             'fused_state_evict_first': 'always', 'fused_unified_history_staging': False,
             'fused_v_addr': 'warp_uniform', 'fused_v_conv_32_lanes': False}, None),
            (1729, 1760, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 1,
             'fused_kq_conv_unroll': True, 'fused_math_single_item': False, 'fused_next_item_tap_l2_prefetch': True,
             'fused_ptxas_o2': False, 'fused_state_evict_first': 'always', 'fused_unified_history_staging': False,
             'fused_v_addr': 'warp_uniform', 'fused_v_conv_32_lanes': False}, {'conv': {'static_shape': False}}),
            (1761, 1920, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': False} | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_tap_major': 1, 'fused_prewait_history_max_waves': 2, 'fused_v_addr': 'item_start'},
             {'conv': {'static_shape': False}}),
            (1921, 2400, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': False} | _FORM_OFF_KS | {'fused_conv_defer_wrap': False, 'fused_first_item_early': True,
             'fused_kq_conv_rolled_partial': False}, {'conv': {'static_shape': False}}),
            (2401, 2496, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': False}, {'conv': {'static_shape': False}}),
            (2497, 2560, 'epilogue_lanes', 'epilogue_lanes', False, None, None),
            (2561, 3072, 'epilogue_lanes', 'epilogue_lanes', False,
             {'fused_ptxas_o2': True, 'fused_math_single_item': False, 'fused_conv_defer_wrap': False}, None),
            (3073, 3264, 'epilogue_lanes', 'epilogue_lanes', False, {'fused_conv_defer_wrap': True,
             'fused_k_ring_store_after_inverse': True, 'fused_math_single_item': False, 'fused_ptxas_o2': False,
             'fused_state_evict_first': 'always'}, None),
            (3265, 3648, 'standalone', 'epilogue_lanes', False, {'fused_conv_defer_wrap': True,
             'fused_k_ring_store_after_inverse': True, 'fused_math_single_item': False, 'fused_ptxas_o2': False,
             'fused_state_evict_first': 'always'}, None),
            (3649, 8960, 'standalone', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_store_after_inverse': True, 'fused_math_single_item': False, 'fused_ptxas_o2': False,
             'fused_state_evict_first': 'always'}, None),
            (8961, _UNBOUNDED, 'standalone', 'epilogue_lanes', None, {'fused_first_item_early': True,
             'fused_ptxas_o2': False, 'fused_v_addr': 'solve'}, None),
        ),
        40: (
            (1, 160, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': False} | _FORM_KUSADW | {'fused_inverse_branchless_select': False,
             'fused_kq_conv_unroll': False, 'fused_v_weights_wait_late': False}, None),
            (161, 200, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': False} | {'fused_checkpoint_split': False, 'fused_inverse_branchless_select': False,
             'fused_kq_conv_rolled_partial': False, 'fused_unified_history_staging': True,
             'fused_v_addr': 'warp_uniform', 'fused_v_weights_wait_late': False}, None),
            (201, 240, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_unified_history_staging': True,
             'fused_ptxas_o2': False} | {'fused_checkpoint_split': False, 'fused_inverse_branchless_select': False,
             'fused_kq_conv_rolled_partial': False, 'fused_v_addr': 'warp_uniform', 'fused_v_weights_wait_late': False},
             None),
            (241, 401, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': False,
             'fused_conv_defer_wrap': True, 'fused_inverse_branchless_select': False,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': False, 'fused_math_single_item': True,
             'fused_ptxas_o2': False, 'fused_unified_history_staging': True, 'fused_v_addr': 'warp_uniform',
             'fused_v_conv_unmasked_store': False, 'fused_v_weights_wait_late': False}, None),
            (402, 560, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_math_single_item': True, 'fused_ptxas_o2': False,
             'fused_unified_history_staging': True, 'fused_v_addr': 'warp_uniform',
             'fused_v_conv_unmasked_store': False}, None),
            (561, 802, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': True} | {'fused_checkpoint_split': False, 'fused_kq_conv_tap_major': 1,
             'fused_math_single_item': False, 'fused_v_addr': 'warp_uniform', 'fused_v_weights_wait_late': False},
             None),
            (803, 840, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': True} | {'fused_checkpoint_split': False, 'fused_gate_params_with_logits': False,
             'fused_state_evict_first': None}, None),
            (841, 880, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': False,
             'fused_conv_defer_wrap': True, 'fused_inverse_branchless_select': False,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2, 'fused_math_single_item': False,
             'fused_ptxas_o2': False, 'fused_state_evict_first': None, 'fused_v_addr': 'warp_uniform'}, None),
            (881, 1003, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': True} | {'fused_math_single_item': False, 'fused_unified_history_staging': True},
             None),
            (1004, 1160, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': True} | {'fused_first_item_early': True, 'fused_k_ring_store_after_inverse': True,
             'fused_kq_conv_tap_major': 2, 'fused_next_item_tap_l2_prefetch': False,
             'fused_prewait_history_max_waves': 2, 'fused_unified_history_staging': True}, None),
            (1161, 1240, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': False} | {'fused_kq_conv_pingpong': True, 'fused_kq_conv_tap_major': 1,
             'fused_math_single_item': True, 'fused_prewait_history_max_waves': 2}, None),
            (1241, 1280, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_kq_conv_pingpong': True,
             'fused_ptxas_o2': False} | _FORM_KUSADW | {'fused_kq_conv_tap_major': 1,
             'fused_prewait_history_max_waves': 2}, None),
            (1281, 1920, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': False} | {'fused_kq_conv_pingpong': True, 'fused_kq_conv_tap_major': 1,
             'fused_math_single_item': True, 'fused_prewait_history_max_waves': 2}, None),
            (1921, 2240, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': True,
             'fused_k_ring_store_after_inverse': True, 'fused_ptxas_o2': False, 'fused_v_addr': 'warp_uniform'}, None),
            (2241, 2400, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': True} | _FORM_OFF_KS, {'conv': {'static_shape': False}}),
            (2401, 2560, 'epilogue_lanes', 'epilogue_lanes', None, None, {'conv': {'static_shape': False}}),
            (2561, 2880, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': True, 'fused_math_single_item': False, 'fused_conv_defer_wrap': False},
             {'conv': {'static_shape': False}}),
            (2881, 3200, 'epilogue_lanes', 'epilogue_lanes', False,
             {'fused_ptxas_o2': True, 'fused_math_single_item': False, 'fused_conv_defer_wrap': False},
             {'conv': {'static_shape': False}}),
            (3201, 3520, 'epilogue_lanes', 'epilogue_lanes', False,
             {'fused_ptxas_o2': True, 'fused_math_single_item': False, 'fused_conv_defer_wrap': False},
             {'conv': {'taps_before_pdl_wait': False}}),
            (3521, 3560, 'epilogue_lanes', 'epilogue_lanes', False, {'fused_conv_defer_wrap': True,
             'fused_k_ring_store_after_inverse': True, 'fused_math_single_item': False, 'fused_ptxas_o2': False},
             None),
            (3561, 5120, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_store_after_inverse': True, 'fused_math_single_item': False, 'fused_ptxas_o2': False},
             None),
            (5121, _UNBOUNDED, 'standalone', 'epilogue_lanes', None,
             {'fused_ptxas_o2': False} | {'fused_k_ring_store_after_inverse': True}, None),
        ),
        80: (
            (1, 160, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': False} | _FORM_KUSADW | {'fused_inverse_branchless_select': False,
             'fused_kq_conv_unroll': False, 'fused_v_weights_wait_late': False}, None),
            (161, 240, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_weight_lane_offset': False,
             'fused_gate_tables_on_math_warp': True, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_ptxas_o2': False, 'fused_v_addr': 'item_start'}, None),
            (241, 560, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_inverse_branchless_select': False, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_pingpong': None, 'fused_kq_conv_tap_major': 1, 'fused_math_single_item': True,
             'fused_next_item_tap_l2_prefetch': True, 'fused_ptxas_o2': False, 'fused_state_evict_first': None,
             'fused_v_addr': 'warp_uniform'}, None),
            (561, 1042, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_tap_major': 1, 'fused_math_single_item': False, 'fused_ptxas_o2': True,
             'fused_v_addr': 'warp_uniform'}, None),
            (1043, 1120, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_tap_major': 1, 'fused_math_single_item': False, 'fused_next_item_tap_l2_prefetch': False,
             'fused_prewait_history_max_waves': 2, 'fused_ptxas_o2': True, 'fused_v_addr': 'warp_uniform',
             'fused_v_conv_32_lanes': False, 'fused_v_conv_unmasked_store': True}, None),
            (1121, 1200, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 1, 'fused_prewait_history_max_waves': 2,
             'fused_ptxas_o2': True, 'fused_v_addr': 'warp_uniform'}, None),
            (1201, 1600, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_kq_conv_pingpong': None,
             'fused_ptxas_o2': False} | _FORM_KUSADW | {'fused_kq_conv_tap_major': 1,
             'fused_prewait_history_max_waves': 2}, None),
            (1601, 1680, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': False} | _FORM_KS | {'fused_kq_conv_unroll': True,
             'fused_prewait_history_max_waves': 2}, None),
            (1681, 1760, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_kq_conv_pingpong': True,
             'fused_ptxas_o2': False} | _FORM_KU | {'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 1,
             'fused_prewait_history_max_waves': 2, 'fused_state_evict_first': 'waves'}, None),
            (1761, 1840, 'epilogue_lanes', 'epilogue_lanes', False, None, {'conv': {'static_shape': False}}),
            (1841, 1920, 'epilogue_lanes', 'epilogue_lanes', False, None,
             {'conv': {'codegen_options': ('hoisted_path', 'state_rows_from_window', 'unsigned_ring_mod')}}),
            (1921, 2000, 'epilogue_lanes', 'epilogue_lanes', False, None, None),
            (2001, 2080, 'epilogue_lanes', 'epilogue_lanes', True,
             {'fused_ptxas_o2': True} | _FORM_OFF_KS,
             {'conv': {'conv_state_store_hint': 'none', 'token_chain_group': 4,
                       'codegen_options': ('hoisted_path', 'state_rows_from_window', 'unsigned_ring_mod')}}),
            (2081, 2160, 'epilogue_lanes', 'epilogue_lanes', True,
             {'fused_ptxas_o2': True} | _FORM_OFF_KS,
             {'conv': {'token_chain_group': None,
                       'codegen_options': ('hoisted_path', 'state_rows_from_window', 'unsigned_ring_mod')}}),
            (2161, 2240, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 1, 'fused_ptxas_o2': False,
             'fused_state_evict_first': None, 'fused_unified_history_staging': False, 'fused_v_addr': 'warp_uniform'},
             None),
            (2241, 2400, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': True} | _FORM_OFF_KS, None),
            (2401, 2480, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
            (2481, 2560, 'epilogue_lanes', 'epilogue_lanes', None, None, {'conv': {'taps_before_pdl_wait': False}}),
            (2561, 5120, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': False}, None),
            (5121, _UNBOUNDED, 'standalone', 'epilogue_lanes', None, {'fused_ptxas_o2': False,
             'fused_v_addr': 'warp_uniform'}, None),
        ),
    },
    8: {
        6: (
            (1, 280, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': False} | _FORM_KS, None),
            (281, 400, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_math_single_item': True, 'fused_ptxas_o2': False, 'fused_unified_history_staging': None,
             'fused_v_addr': 'warp_uniform'}, None),
            (401, 720, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': False,
             'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2,
             'fused_math_single_item': True, 'fused_next_item_tap_l2_prefetch': True, 'fused_ptxas_o2': False,
             'fused_unified_history_staging': None, 'fused_v_addr': 'warp_uniform'}, None),
            (721, 768, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True, 'fused_state_evict_first': 'always',
             'fused_v_addr': 'warp_uniform'}, None),
            (769, 1201, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2,
             'fused_math_single_item': True, 'fused_next_item_tap_l2_prefetch': False,
             'fused_unified_history_staging': True, 'fused_v_addr': 'warp_uniform'}, None),
            (1202, _UNBOUNDED, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': False,
             'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True,
             'fused_next_item_tap_l2_prefetch': True, 'fused_unified_history_staging': True, 'fused_v_addr': 'solve',
             'fused_v_conv_unmasked_store': False}, None),
        ),
        10: (
            (1, 280, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2,
             'fused_math_single_item': True, 'fused_ptxas_o2': False, 'fused_v_addr': 'warp_uniform'}, None),
            (281, 400, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': False} | {'fused_kq_conv_tap_major': 2, 'fused_v_addr': 'warp_uniform'}, None),
            (401, 560, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': False,
             'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True,
             'fused_math_single_item': True, 'fused_next_item_tap_l2_prefetch': True, 'fused_ptxas_o2': False,
             'fused_unified_history_staging': None, 'fused_v_addr': 'solve'}, None),
            (561, 640, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2,
             'fused_math_single_item': True, 'fused_prewait_history_max_waves': 4,
             'fused_unified_history_staging': True, 'fused_v_addr': 'warp_uniform', 'fused_v_conv_32_lanes': False},
             None),
            (641, 1200, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True,
             'fused_next_item_tap_l2_prefetch': False, 'fused_prewait_history_max_waves': 2,
             'fused_unified_history_staging': None, 'fused_v_addr': 'solve'}, None),
            (1201, 1280, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': False,
             'fused_k_ring_addr_per_store': True, 'fused_next_item_tap_l2_prefetch': False, 'fused_v_addr': 'solve',
             'fused_v_conv_unmasked_store': False}, None),
            (1281, _UNBOUNDED, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': False,
             'fused_k_ring_addr_per_store': True, 'fused_next_item_tap_l2_prefetch': True, 'fused_v_addr': 'solve',
             'fused_v_conv_unmasked_store': False}, None),
        ),
        20: (
            (1, 260, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': False}, None),
            (261, 280, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_math_single_item': True,
             'fused_ptxas_o2': False, 'fused_unified_history_staging': True, 'fused_v_addr': 'solve'}, None),
            (281, 480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_math_single_item': True, 'fused_ptxas_o2': False,
             'fused_unified_history_staging': True, 'fused_v_addr': 'solve'}, None),
            (481, 580, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_math_single_item': True,
             'fused_ptxas_o2': False, 'fused_unified_history_staging': True, 'fused_v_addr': 'solve'}, None),
            (581, 620, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_ptxas_o2': False,
             'fused_v_addr': 'solve'}, None),
            (621, 640, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_unified_history_staging': True,
             'fused_v_addr': 'solve', 'fused_v_conv_32_lanes': False}, None),
            (641, 1120, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2,
             'fused_next_item_tap_l2_prefetch': False, 'fused_v_addr': 'warp_uniform'}, None),
            (1121, 2884, 'epilogue_lanes', 'epilogue_lanes', None, _FORM_KU | {'fused_conv_defer_wrap': False,
             'fused_k_ring_store_after_inverse': True, 'fused_kq_conv_rolled_partial': False,
             'fused_next_item_tap_l2_prefetch': True, 'fused_prewait_history_max_waves': 2,
             'fused_unified_history_staging': None}, None),
            (2885, _UNBOUNDED, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': False,
             'fused_next_item_tap_l2_prefetch': True, 'fused_prewait_history_on_math_warp': False,
             'fused_state_evict_first': None, 'fused_unified_history_staging': None, 'fused_v_addr': 'solve',
             'fused_v_conv_unmasked_store': False}, None),
        ),
        24: (
            (1, 260, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': False}, None),
            (261, 280, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_math_single_item': True,
             'fused_ptxas_o2': False, 'fused_unified_history_staging': True, 'fused_v_addr': 'warp_uniform'}, None),
            (281, 480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_kq_conv_rolled_partial': True, 'fused_math_single_item': True, 'fused_ptxas_o2': False,
             'fused_unified_history_staging': True}, None),
            (481, 560, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_math_single_item': True,
             'fused_ptxas_o2': False, 'fused_unified_history_staging': True, 'fused_v_addr': 'solve'}, None),
            (561, 1344, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': False}, None),
            (1345, 1536, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_next_item_tap_l2_prefetch': False}, None),
            (1537, _UNBOUNDED, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
        ),
        40: (
            (1, 120, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False}, None),
            (121, 160, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_unified_history_staging': True}, None),
            (161, 280, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': False}, None),
            (281, 480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': False, 'fused_math_single_item': True, 'fused_ptxas_o2': False,
             'fused_unified_history_staging': None, 'fused_v_addr': 'item_start'}, None),
            (481, 560, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_math_single_item': True, 'fused_ptxas_o2': False,
             'fused_unified_history_staging': True, 'fused_v_addr': 'solve'}, None),
            (561, 960, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_ptxas_o2': False,
             'fused_v_addr': 'solve', 'fused_v_weights_wait_late': False}, None),
            (961, 1080, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': False} | _FORM_KSG2DWRT, None),
            (1081, 2241, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_next_item_tap_l2_prefetch': False,
             'fused_prewait_history_on_math_warp': False, 'fused_state_evict_first': None,
             'fused_unified_history_staging': None, 'fused_v_addr': 'solve'}, None),
            (2242, _UNBOUNDED, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_v_addr': 'solve', 'fused_v_conv_unmasked_store': False},
             None),
        ),
        80: (
            (1, 280, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_tap_major': 2, 'fused_math_single_item': True, 'fused_ptxas_o2': False,
             'fused_v_addr': 'warp_uniform', 'fused_v_weights_wait_late': True}, None),
            (281, 480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_math_single_item': True, 'fused_ptxas_o2': False, 'fused_unified_history_staging': None}, None),
            (481, 1040, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2, 'fused_math_single_item': True,
             'fused_ptxas_o2': False, 'fused_v_addr': 'warp_uniform'}, None),
            (1041, 1120, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_ptxas_o2': False} | _FORM_KSG2DWRT | {'fused_conv_weight_lane_offset': False,
             'fused_u_pad_constant_copy': False, 'fused_unified_history_staging': None, 'fused_v_conv_32_lanes': False,
             'fused_v_weights_wait_late': False}, None),
            (1121, 35841, 'epilogue_lanes', 'epilogue_lanes', None, _FORM_KU | {'fused_conv_defer_wrap': False,
             'fused_next_item_tap_l2_prefetch': True, 'fused_prewait_history_on_math_warp': False,
             'fused_state_evict_first': None, 'fused_unified_history_staging': None,
             'fused_v_conv_unmasked_store': False, 'fused_v_weights_wait_late': False}, None),
            (35842, _UNBOUNDED, 'epilogue_lanes', 'epilogue_lanes', None, _FORM_KU | {'fused_conv_defer_wrap': False},
             None),
        ),
    },
}
# sm_103 (B300). Retuned 12-17 norm on, T3-T8 and some T1-T2 rows (DSL 4.8, B at run time, 12 fresh seed
# sets per decision): deltas ending in "| {...}" add the adopted set; fused_ptxas_o2 False where the row's set at -O3
# is at most 1 % slower at every timed cell, or the adopted set is -O3. Rows without a decision of their own carry
# the old knobs of the norm-off rows they read (compensating entries).
# B300 rows that run -O2 after it: 8 norm-off, 11 norm-on including gated_norm_row (31 and 33 before).
GATED_NORM_TABLE_SM103 = {
    1: {
        6: (
            (1, 720, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
            (721, 768, 'epilogue_smem_rows', 'epilogue_smem_rows', None,
             {'fused_state_evict_first': 'always', 'fused_conv_engine': 'registers'}, None),
            (769, 1488, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
            (1489, _UNBOUNDED, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_engine': 'registers'}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1,
             'fused_v_addr': 'item_start'}, None),
        ),
        10: (
            (1, 1200, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
            (1201, 4800, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_engine': 'registers'}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1,
             'fused_v_addr': 'item_start'}, None),
            (4801, _UNBOUNDED, 'standalone', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1, 'fused_v_addr': 'item_start'}, None),
        ),
        20: (
            (1, 1120, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
            (1121, 4640, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_engine': 'registers'}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1,
             'fused_v_addr': 'item_start'}, None),
            (4641, _UNBOUNDED, 'standalone', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1, 'fused_v_addr': 'item_start'}, None),
        ),
        24: (
            (1, 744, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
            (745, 768, 'epilogue_smem_rows', 'epilogue_smem_rows', None,
             {'fused_state_evict_first': 'always', 'fused_conv_engine': 'registers'}, None),
            (769, 1344, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
            (1345, 3840, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_engine': 'registers'}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1,
             'fused_v_addr': 'item_start'}, None),
            (3841, _UNBOUNDED, 'standalone', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1, 'fused_v_addr': 'item_start'}, None),
        ),
        40: (
            (1, 920, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
            (921, 960, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_first_item_early': False}, None),
            (961, 1240, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
            (1241, 3200, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_engine': 'registers'}, None),
            (3201, 5120, 'epilogue_smem_rows', 'epilogue_smem_rows', False, None, {'conv': {'min_blocks': 4}}),
            (5121, _UNBOUNDED, 'standalone', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2, 'fused_v_addr': 'warp_uniform'}, None),
        ),
        80: (
            (1, 1200, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
            (1201, 3200, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_engine': 'registers'}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1,
             'fused_v_addr': 'item_start'}, None),
            (3201, 3840, 'epilogue_smem_rows', 'epilogue_smem_rows', False, None, {'conv': {'min_blocks': 4}}),
            (3841, 10240, 'epilogue_smem_rows', 'epilogue_smem_rows', False, None, None),
            (10241, _UNBOUNDED, 'standalone', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2, 'fused_v_addr': 'warp_uniform'}, None),
        ),
    },
    2: {
        6: (
            (1, 1056, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
            (1057, 1104, 'epilogue_smem_rows', 'epilogue_smem_rows', None,
             {'fused_state_evict_first': 'always', 'fused_next_item_tap_l2_prefetch': False}, None),
            (1105, 1152, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
            (1153, 1200, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_next_item_tap_l2_prefetch': False},
             None),
            (1201, 1536, 'epilogue_smem_rows', 'epilogue_smem_rows', False, None, None),
            (1537, 1632, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
            (1633, 1920, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_next_item_tap_l2_prefetch': False},
             None),
            (1921, _UNBOUNDED, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
        ),
        10: (
            (1, 560, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
            (561, 640, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_state_evict_first': 'always'}, None),
            (641, 4640, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_v_addr': 'warp_uniform'}, None),
            (4641, _UNBOUNDED, 'standalone', 'epilogue_smem_rows', None, None, None),
        ),
        20: (
            (1, _UNBOUNDED, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
        ),
        24: (
            (1, 2880, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
            (2881, 3072, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_next_item_tap_l2_prefetch': False},
             None),
            (3073, 4416, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
            (4417, _UNBOUNDED, 'standalone', 'epilogue_smem_rows', None, None, None),
        ),
        40: (
            (1, 7040, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
            (7041, _UNBOUNDED, 'standalone', 'epilogue_smem_rows', None, None, None),
        ),
        80: (
            (1, 4480, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
            (4481, 5120, 'epilogue_smem_rows', 'epilogue_smem_rows', False, None, None),
            (5121, 10880, 'epilogue_smem_rows', 'epilogue_smem_rows', None, None, None),
            (10881, 11520, 'standalone', 'epilogue_smem_rows', None, {'fused_state_evict_first': 'always'}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (11521, _UNBOUNDED, 'standalone', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
        ),
    },
    3: {
        6: (
            (1, 36, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (37, 138, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (139, 144, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (145, 480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (481, 528, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'always'}
             | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2,
             'fused_v_addr': 'warp_uniform'}, None),
            (529, 576, 'epilogue_lanes', 'epilogue_lanes', True, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (577, 624, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
            (625, 960, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'always'}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (961, 1008, 'epilogue_lanes', 'epilogue_lanes', False, None, None),
            (1009, 1056, 'epilogue_lanes', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             {'conv': {'taps_evict_first': True}}),
            (1057, 1200, 'epilogue_lanes', 'epilogue_smem_rows', None, None, None),
            (1201, 1248, 'epilogue_lanes', 'epilogue_smem_rows', None, None, {'conv': {'taps_before_pdl_wait': False}}),
            (1249, 1632, 'epilogue_lanes', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_next_item_tap_l2_prefetch': True,
             'fused_v_addr': 'item_start'}, None),
            (1633, 1728, 'epilogue_lanes', 'epilogue_smem_rows', None, {'fused_state_evict_first': 'waves',
             'fused_next_item_tap_l2_prefetch': False} | {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (1729, 1824, 'epilogue_lanes', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_next_item_tap_l2_prefetch': True,
             'fused_v_addr': 'item_start'}, {'conv': {'channels_per_thread': 4, 'token_chain_group': 4}}),
            (1825, 2400, 'epilogue_lanes', 'epilogue_smem_rows', None, None, None),
            (2401, 2496, 'epilogue_lanes', 'epilogue_smem_rows', None, None, {'conv': {'token_chain_group': 4}}),
            (2497, _UNBOUNDED, 'epilogue_lanes', 'epilogue_smem_rows', False, None,
             {'conv': {'taps_before_pdl_wait': False}}),
        ),
        10: (
            (1, 60, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False}, None),
            (61, 640, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (641, 880, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'always'}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (881, 960, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'always',
             'fused_next_item_tap_l2_prefetch': False} | {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (961, 1040, 'epilogue_lanes', 'epilogue_smem_rows', False, None, {'conv': {'l2_prefetch_ahead': 148}}),
            (1041, 1280, 'epilogue_lanes', 'epilogue_smem_rows', None, None, None),
            (1281, 1360, 'epilogue_lanes', 'epilogue_smem_rows', False, None,
             {'conv': {'input_staging': 'smem', 'taps_before_pdl_wait': False, 'l2_prefetch_ahead': 148}}),
            (1361, 1440, 'epilogue_lanes', 'epilogue_smem_rows', False, None,
             {'conv': {'input_staging': 'smem', 'l2_prefetch_ahead': 148}}),
            (1441, 1520, 'epilogue_lanes', 'epilogue_smem_rows', None, {'fused_state_evict_first': 'waves',
             'fused_v_conv_unmasked_store': True} | {'fused_conv_defer_wrap': False, 'fused_kq_conv_tap_major': 2,
             'fused_next_item_tap_l2_prefetch': True, 'fused_v_addr': 'warp_uniform'}, None),
            (1521, 1680, 'epilogue_lanes', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_next_item_tap_l2_prefetch': True,
             'fused_v_addr': 'item_start'}, None),
            (1681, 1760, 'epilogue_lanes', 'epilogue_smem_rows', None, {'fused_state_evict_first': 'waves',
             'fused_next_item_tap_l2_prefetch': False} | {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (1761, 2480, 'epilogue_lanes', 'epilogue_smem_rows', None, None, None),
            (2481, 2560, 'epilogue_lanes', 'epilogue_smem_rows', None, None, {'conv': {'token_chain_group': 4}}),
            (2561, 3360, 'epilogue_lanes', 'epilogue_smem_rows', None, {'fused_conv_row_mask': False,
             'fused_kq_conv_tap_major': 2, 'fused_v_addr': 'warp_uniform'}, None),
            (3361, 3680, 'epilogue_lanes', 'epilogue_smem_rows', None, None,
             {'conv': {'codegen_options': ('unsigned_ring_mod',)}}),
            (3681, 3840, 'standalone', 'epilogue_smem_rows', None, None,
             {'conv': {'codegen_options': ('unsigned_ring_mod',)}}),
            (3841, 4000, 'standalone', 'standalone', None, None,
             {'conv': {'codegen_options': ('incremental_row_addr',)}}),
            (4001, 4160, 'standalone', 'standalone', None, None, None),
            (4161, 4320, 'standalone', 'standalone', None, None,
             {'conv': {'token_chain_group': 1, 'taps_evict_first': True, 'min_blocks': 4}}),
            (4321, _UNBOUNDED, 'standalone', 'standalone', None, {'fused_state_evict_first': 'waves'}
             | {'fused_checkpoint_split': False, 'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False,
             'fused_v_addr': 'item_start', 'fused_v_weights_wait_late': False}, None),
        ),
        20: (
            (1, 120, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (121, 640, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_conv_row_mask': False, 'fused_k_ring_addr_per_store': False, 'fused_kq_conv_pingpong': None,
             'fused_kq_conv_tap_major': 1, 'fused_kq_conv_unmasked_full_window': True, 'fused_math_single_item': False,
             'fused_v_addr': 'item_start'}, None),
            (641, 960, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'always'}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (961, 1280, 'epilogue_lanes', 'epilogue_smem_rows', None, None, None),
            (1281, 1600, 'epilogue_smem_rows', 'epilogue_smem_rows', None, {'fused_next_item_tap_l2_prefetch': False}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (1601, 1760, 'epilogue_lanes', 'epilogue_smem_rows', None, {'fused_state_evict_first': 'always',
             'fused_next_item_tap_l2_prefetch': False} | {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (1761, 3040, 'epilogue_lanes', 'epilogue_smem_rows', None, None, None),
            (3041, _UNBOUNDED, 'standalone', 'epilogue_smem_rows', None, {'fused_conv_row_mask': False,
             'fused_v_weights_wait_late': False}, None),
        ),
        24: (
            (1, 24, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_engine': 'registers'}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (25, 72, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (73, 744, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_conv_row_mask': False, 'fused_k_ring_addr_per_store': False, 'fused_kq_conv_pingpong': None,
             'fused_kq_conv_tap_major': 1, 'fused_kq_conv_unmasked_full_window': True, 'fused_math_single_item': False,
             'fused_v_addr': 'item_start'}, None),
            (745, 960, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'always'}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (961, 1152, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (1153, 1536, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_state_evict_first': 'always',
             'fused_next_item_tap_l2_prefetch': False} | {'fused_v_addr': 'warp_uniform'}, None),
            (1537, 1728, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_next_item_tap_l2_prefetch': False}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (1729, 1920, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_next_item_tap_l2_prefetch': True,
             'fused_v_addr': 'item_start'}, None),
            (1921, 3072, 'epilogue_lanes', 'epilogue_smem_rows', None, None, None),
            (3073, _UNBOUNDED, 'standalone', 'epilogue_smem_rows', None, {'fused_conv_row_mask': False,
             'fused_v_weights_wait_late': False}, None),
        ),
        40: (
            (1, 40, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_engine': 'registers'}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (41, 600, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (601, 640, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (641, 1080, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (1081, 1120, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_weight_lane_offset': False,
             'fused_next_item_tap_l2_prefetch': False,
              'fused_k_ring_store_after_inverse': False, 'fused_v_conv_unmasked_store': False,
              'fused_u_pad_constant_copy': False} | {'fused_conv_defer_wrap': False,
               'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (1121, 1200, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (1201, 1240, 'epilogue_lanes', 'epilogue_lanes', None, None, {'conv': {'l2_prefetch_ahead': 148}}),
            (1241, 1280, 'epilogue_lanes', 'epilogue_smem_rows', None, None, {'conv': {'l2_prefetch_ahead': 148}}),
            (1281, 1600, 'epilogue_lanes', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_next_item_tap_l2_prefetch': True,
             'fused_v_addr': 'item_start'}, None),
            (1601, 1920, 'epilogue_lanes', 'epilogue_smem_rows', False, None, {'conv': {'min_blocks': 4}}),
            (1921, 3520, 'standalone', 'epilogue_smem_rows', True, {'fused_conv_defer_wrap': False,
             'fused_conv_row_mask': False, 'fused_k_ring_addr_per_store': False,
             'fused_next_item_tap_l2_prefetch': True, 'fused_v_addr': 'item_start'}, None),
            (3521, 3840, 'standalone', 'epilogue_smem_rows', None, {'fused_state_evict_first': 'waves'}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start',
             'fused_v_weights_wait_late': False}, None),
            (3841, 4800, 'standalone', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start', 'fused_v_weights_wait_late': False},
             None),
            (4801, 5120, 'standalone', 'epilogue_smem_rows', None, {'fused_state_evict_first': 'always'}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start',
             'fused_v_weights_wait_late': False}, None),
            (5121, _UNBOUNDED, 'standalone', 'epilogue_smem_rows', None, {'fused_v_weights_wait_late': False}, None),
        ),
        80: (
            (1, 160, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_gate_tables_on_math_warp': False}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (161, 1040, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (1041, 1120, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_unified_history_staging': False}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start',
             'fused_v_conv_32_lanes': False}, None),
            (1121, 1200, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (1201, 1280, 'epilogue_lanes', 'epilogue_smem_rows', None, None, {'conv': {'l2_prefetch_ahead': 148}}),
            (1281, 1840, 'epilogue_lanes', 'epilogue_smem_rows', None, {'fused_conv_defer_wrap': False,
             'fused_conv_row_mask': False, 'fused_k_ring_addr_per_store': False, 'fused_kq_conv_pingpong': None,
             'fused_kq_conv_tap_major': 1, 'fused_kq_conv_unmasked_full_window': True, 'fused_math_single_item': False,
             'fused_next_item_tap_l2_prefetch': True, 'fused_v_addr': 'item_start'}, None),
            (1841, 2560, 'epilogue_lanes', 'epilogue_smem_rows', None, None,
             {'conv': {'codegen_options': ('hoisted_path', 'state_rows_from_window', 'unsigned_ring_mod')}}),
            (2561, 5120, 'standalone', 'epilogue_smem_rows', True, {'fused_conv_defer_wrap': False,
             'fused_conv_row_mask': False, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (5121, 5760, 'standalone', 'epilogue_smem_rows', True, {'fused_state_evict_first': 'always'}
             | {'fused_conv_defer_wrap': False, 'fused_conv_row_mask': False, 'fused_k_ring_addr_per_store': False,
             'fused_v_addr': 'item_start', 'fused_v_weights_wait_late': False}, None),
            (5761, 6400, 'standalone', 'epilogue_smem_rows', True, {'fused_state_evict_first': 'waves'}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start',
             'fused_v_weights_wait_late': False}, None),
            (6401, 7040, 'standalone', 'standalone', None, None,
             {'conv': {'conv_state_store_hint': 'none',
                       'codegen_options': ('hoisted_path', 'state_rows_from_window', 'incremental_row_addr')}}),
            (7041, 7680, 'standalone', 'standalone', None, {'fused_state_evict_first': 'waves'}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start',
             'fused_v_weights_wait_late': False}, None),
            (7681, _UNBOUNDED, 'standalone', 'standalone', None, None, None),
        ),
    },
    4: {
        6: (
            (1, 138, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
            (139, 144, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False}, None),
            (145, 240, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
            (241, 336, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_conv_row_mask': False, 'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1,
             'fused_kq_conv_unmasked_full_window': None, 'fused_math_single_item': False, 'fused_v_addr': 'item_start'},
             None),
            (337, 384, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_prewait_history_max_waves': 0}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (385, 558, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (559, 720, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_ptxas_o2': False}
             | {'fused_checkpoint_split': False, 'fused_conv_defer_wrap': False, 'fused_conv_row_mask': False,
             'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1,
             'fused_kq_conv_unmasked_full_window': None, 'fused_unified_history_staging': False,
             'fused_v_addr': 'item_start'}, None),
            (721, 768, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_state_evict_first': 'always',
             'fused_first_item_early': False,
              'fused_unified_history_staging': True, 'fused_ptxas_o2': False} | {'fused_conv_row_mask': False,
               'fused_kq_conv_unmasked_full_window': None}, None),
            (769, 961, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_ptxas_o2': False}
             | {'fused_conv_row_mask': False, 'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1,
             'fused_kq_conv_unmasked_full_window': None, 'fused_math_single_item': False,
             'fused_unified_history_staging': False, 'fused_v_addr': 'item_start'}, None),
            (962, 1121, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_ptxas_o2': False}
             | {'fused_conv_row_mask': False, 'fused_first_item_early': True,
             'fused_kq_conv_unmasked_full_window': None, 'fused_v_conv_32_lanes': True}, None),
            (1122, 1488, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_ptxas_o2': False}
             | {'fused_v_weights_wait_late': False}, None),
            (1489, 3840, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_unified_history_staging': True,
             'fused_next_item_tap_l2_prefetch': False, 'fused_ptxas_o2': False} | {'fused_conv_row_mask': True,
             'fused_kq_conv_unmasked_full_window': False}, None),
            (3841, _UNBOUNDED, 'epilogue_smem_rows', 'epilogue_lanes', None,
             {'fused_unified_history_staging': True, 'fused_next_item_tap_l2_prefetch': False}, None),
        ),
        10: (
            (1, 280, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
            (281, 560, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_conv_row_mask': False, 'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1,
             'fused_kq_conv_unmasked_full_window': None, 'fused_math_single_item': False, 'fused_v_addr': 'item_start'},
             None),
            (561, 640, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_weight_lane_offset': False,
             'fused_next_item_tap_l2_prefetch': False,
              'fused_k_ring_store_after_inverse': False, 'fused_v_conv_unmasked_store': False,
              'fused_u_pad_constant_copy': False, 'fused_ptxas_o2': False} | {'fused_checkpoint_split': False,
               'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1,
               'fused_unified_history_staging': False, 'fused_v_addr': 'item_start'}, None),
            (641, 961, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_ptxas_o2': False}
             | {'fused_conv_row_mask': False, 'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1,
             'fused_kq_conv_unmasked_full_window': None, 'fused_math_single_item': False,
             'fused_unified_history_staging': False, 'fused_v_addr': 'item_start'}, None),
            (962, 1121, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_ptxas_o2': False}
             | {'fused_conv_row_mask': False, 'fused_first_item_early': True,
             'fused_kq_conv_unmasked_full_window': None, 'fused_v_conv_32_lanes': True}, None),
            (1122, 1200, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_ptxas_o2': False}
             | {'fused_v_weights_wait_late': False}, None),
            (1201, 1280, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_unified_history_staging': True,
             'fused_next_item_tap_l2_prefetch': False,
              'fused_kq_conv_pingpong': True, 'fused_ptxas_o2': False} | {'fused_v_weights_wait_late': False}, None),
            (1281, 2480, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_ptxas_o2': False}
             | {'fused_v_weights_wait_late': False}, None),
            (2481, 3840, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_kq_conv_pingpong': True,
             'fused_ptxas_o2': False} | {'fused_v_weights_wait_late': False}, None),
            (3841, _UNBOUNDED, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_kq_conv_pingpong': True}
             | {'fused_checkpoint_split': False, 'fused_conv_defer_wrap': False, 'fused_first_item_early': True,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
        ),
        20: (
            (1, 280, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
            (281, 620, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_row_mask': False,
             'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1,
             'fused_kq_conv_unmasked_full_window': None, 'fused_math_single_item': False, 'fused_v_addr': 'item_start'},
             None),
            (621, 640, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_weight_lane_offset': False,
             'fused_next_item_tap_l2_prefetch': False,
              'fused_k_ring_store_after_inverse': False, 'fused_v_conv_unmasked_store': False,
              'fused_u_pad_constant_copy': False} | {'fused_conv_row_mask': False,
               'fused_kq_conv_unmasked_full_window': None}, None),
            (641, 1120, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_ptxas_o2': False}
             | {'fused_conv_row_mask': False, 'fused_first_item_early': True,
             'fused_kq_conv_unmasked_full_window': None, 'fused_prewait_history_max_waves': 0,
             'fused_v_conv_32_lanes': True}, None),
            (1121, 1280, 'epilogue_smem_rows', 'epilogue_lanes', None,
             {'fused_unified_history_staging': None, 'fused_next_item_tap_l2_prefetch': False}, None),
            (1281, 3520, 'epilogue_smem_rows', 'epilogue_lanes', None, None, None),
            (3521, 3680, 'epilogue_smem_rows', 'epilogue_lanes', None,
             {'fused_first_item_early': False, 'fused_kq_conv_pingpong': True}, None),
            (3681, 4160, 'epilogue_smem_rows', 'epilogue_lanes', None, None, None),
            (4161, 4320, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_kq_conv_pingpong': True}, None),
            (4321, 4640, 'epilogue_smem_rows', 'epilogue_lanes', None, None, None),
            (4641, _UNBOUNDED, 'standalone', 'epilogue_lanes', None, {'fused_first_item_early': True,
             'fused_v_addr': 'warp_uniform', 'fused_v_weights_wait_late': True}, None),
        ),
        24: (
            (1, 264, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
            (265, 604, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_row_mask': False,
             'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1,
             'fused_kq_conv_unmasked_full_window': None, 'fused_math_single_item': False, 'fused_v_addr': 'item_start'},
             None),
            (605, 612, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_row_mask': False,
             'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1,
             'fused_kq_conv_unmasked_full_window': None, 'fused_math_single_item': False,
             'fused_prewait_history_max_waves': 0, 'fused_ptxas_o2': True, 'fused_v_addr': 'item_start'}, None),
            (613, 624, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_row_mask': False,
             'fused_kq_conv_unmasked_full_window': None}, None),
            (625, 1104, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_ptxas_o2': False}, None),
            (1105, 1344, 'epilogue_smem_rows', 'epilogue_lanes', None, None, None),
            (1345, 1536, 'epilogue_smem_rows', 'epilogue_lanes', None,
             {'fused_unified_history_staging': True, 'fused_kq_conv_pingpong': True}, None),
            (1537, 2880, 'epilogue_smem_rows', 'epilogue_lanes', None, None, None),
            (2881, 4608, 'epilogue_smem_rows', 'epilogue_lanes', None,
             {'fused_first_item_early': False, 'fused_kq_conv_pingpong': True}, None),
            (4609, 4632, 'standalone', 'epilogue_lanes', None, {'fused_first_item_early': False,
             'fused_ptxas_o2': True} | {'fused_conv_row_mask': True, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_tap_major': 2, 'fused_kq_conv_unmasked_full_window': False, 'fused_math_single_item': True,
             'fused_v_addr': 'solve'}, None),
            (4633, _UNBOUNDED, 'standalone', 'epilogue_lanes', None, {'fused_first_item_early': False}
             | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_v_addr': 'solve'}, None),
        ),
        40: (
            (1, 400, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
            (401, 480, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_gate_tables_on_math_warp': False}, None),
            (481, 600, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_row_mask': False,
             'fused_kq_conv_unmasked_full_window': None}, None),
            (601, 680, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_prewait_history_max_waves': 4,
             'fused_ptxas_o2': False} | {'fused_conv_row_mask': False, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_tap_major': 1, 'fused_kq_conv_unmasked_full_window': None, 'fused_math_single_item': False,
             'fused_v_addr': 'item_start'}, None),
            (681, 920, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_ptxas_o2': False}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1,
             'fused_v_addr': 'item_start'}, None),
            (921, 960, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_kq_conv_pingpong': True,
             'fused_ptxas_o2': False} | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_tap_major': 1, 'fused_v_addr': 'item_start'}, None),
            (961, 1240, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_ptxas_o2': False}
             | {'fused_conv_defer_wrap': False, 'fused_conv_row_mask': False, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_tap_major': 1, 'fused_kq_conv_unmasked_full_window': None, 'fused_v_addr': 'item_start'},
             None),
            (1241, 1280, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_next_item_tap_l2_prefetch': False,
             'fused_ptxas_o2': False} | {'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1,
             'fused_v_addr': 'item_start'}, None),
            (1281, 5120, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_ptxas_o2': False}
             | {'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1, 'fused_v_addr': 'item_start'},
             None),
            (5121, _UNBOUNDED, 'standalone', 'epilogue_lanes', None, {'fused_kq_conv_tap_major': 1,
             'fused_v_addr': 'solve'}, None),
        ),
        80: (
            (1, 80, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
            (81, 160, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_kq_conv_unmasked_full_window': False},
             None),
            (161, 240, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
            (241, 320, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_gate_tables_on_math_warp': False}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1,
             'fused_v_addr': 'item_start'}, None),
            (321, 400, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1, 'fused_v_addr': 'item_start'}, None),
            (401, 1200, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_ptxas_o2': False}
             | {'fused_conv_defer_wrap': False, 'fused_conv_row_mask': False, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_tap_major': 1, 'fused_kq_conv_unmasked_full_window': None, 'fused_math_single_item': False,
             'fused_v_addr': 'item_start'}, None),
            (1201, 1280, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_k_ring_store_after_inverse': True}
             | {'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1, 'fused_math_single_item': False,
             'fused_v_addr': 'item_start'}, None),
            (1281, 1840, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_ptxas_o2': False}
             | {'fused_conv_row_mask': False, 'fused_kq_conv_unmasked_full_window': None}, None),
            (1841, 1920, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_next_item_tap_l2_prefetch': False,
             'fused_ptxas_o2': False} | {'fused_conv_row_mask': False, 'fused_kq_conv_unmasked_full_window': None},
             None),
            (1921, 5120, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_ptxas_o2': False}
             | {'fused_conv_row_mask': False, 'fused_kq_conv_unmasked_full_window': None}, None),
            (5121, _UNBOUNDED, 'standalone', 'standalone', None, {'fused_kq_conv_tap_major': 2}, None),
        ),
    },
    5: {
        6: (
            (1, 6, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_prewait_history_max_waves': 0,
             'fused_first_item_early': False} | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False,
             'fused_math_single_item': False, 'fused_v_addr': 'item_start'}, None),
            (7, 24, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_prewait_history_max_waves': 0}
             | {'fused_v_addr': 'warp_uniform'}, None),
            (25, 66, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_first_item_early': True, 'fused_k_ring_addr_per_store': False, 'fused_math_single_item': False,
             'fused_v_addr': 'item_start'}, None),
            (67, 72, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_weight_lane_offset': True,
             'fused_next_item_tap_l2_prefetch': True,
              'fused_k_ring_store_after_inverse': True, 'fused_v_conv_unmasked_store': True,
              'fused_u_pad_constant_copy': True, 'fused_v_conv_32_lanes': True} | {'fused_conv_defer_wrap': False,
               'fused_first_item_early': True, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
               None),
            (73, 90, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_first_item_early': True, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (91, 96, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (97, 138, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': True,
             'fused_k_ring_addr_per_store': False, 'fused_math_single_item': True, 'fused_v_addr': 'item_start'},
             None),
            (139, 144, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False,
             'fused_gate_tables_on_math_warp': True} | {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': True, 'fused_math_single_item': True, 'fused_v_addr': 'solve'}, None),
            (145, 320, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_math_single_item': True}, None),
            (321, 336, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_k_ring_addr_per_store': False, 'fused_prewait_history_max_waves': 2, 'fused_ptxas_o2': False,
             'fused_v_addr': 'item_start', 'fused_v_conv_32_lanes': True}, None),
            (337, 384, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'always',
             'fused_prewait_history_max_waves': 0, 'fused_ptxas_o2': False} | {'fused_conv_defer_wrap': False,
             'fused_v_conv_32_lanes': True}, None),
            (385, 560, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_math_single_item': False, 'fused_next_item_tap_l2_prefetch': False,
             'fused_prewait_history_max_waves': 2, 'fused_unified_history_staging': True, 'fused_v_addr': 'solve',
             'fused_v_conv_32_lanes': True}, None),
            (561, 720, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True,
             'fused_next_item_tap_l2_prefetch': False, 'fused_unified_history_staging': True, 'fused_v_addr': 'solve'},
             None),
            (721, 768, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'always'}
             | {'fused_conv_row_mask': True, 'fused_v_addr': 'solve'}, None),
            (769, _UNBOUNDED, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_conv_row_mask': False, 'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 1,
             'fused_kq_conv_unmasked_full_window': None, 'fused_math_single_item': False, 'fused_v_addr': 'solve'},
             None),
        ),
        10: (
            (1, 10, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_prewait_history_max_waves': 0,
             'fused_first_item_early': False} | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False,
             'fused_math_single_item': False, 'fused_v_addr': 'item_start'}, None),
            (11, 40, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_prewait_history_max_waves': 0}
             | {'fused_v_addr': 'warp_uniform'}, None),
            (41, 70, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_first_item_early': True, 'fused_k_ring_addr_per_store': False, 'fused_math_single_item': False,
             'fused_v_addr': 'item_start'}, None),
            (71, 120, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (121, 321, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': True, 'fused_k_ring_addr_per_store': True, 'fused_math_single_item': True,
             'fused_v_addr': 'warp_uniform'}, None),
            (322, 560, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_prewait_history_max_waves': 2,
             'fused_ptxas_o2': False, 'fused_v_conv_32_lanes': True}, None),
            (561, 640, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'always'}
             | {'fused_checkpoint_split': True, 'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_tap_major': 2, 'fused_math_single_item': True, 'fused_v_addr': 'warp_uniform'}, None),
            (641, 723, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_pingpong': True,
             'fused_kq_conv_rolled_partial': True, 'fused_v_addr': 'solve'}, None),
            (724, 1202, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_kq_conv_pingpong': True, 'fused_kq_conv_rolled_partial': True, 'fused_v_addr': 'solve',
             'fused_v_conv_32_lanes': True}, None),
            (1203, _UNBOUNDED, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_conv_row_mask': False, 'fused_kq_conv_pingpong': True,
             'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 1,
             'fused_kq_conv_unmasked_full_window': None, 'fused_math_single_item': False}, None),
        ),
        20: (
            (1, 20, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_prewait_history_max_waves': 0,
             'fused_first_item_early': False} | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False,
             'fused_math_single_item': False, 'fused_v_addr': 'item_start'}, None),
            (21, 40, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_kq_conv_tap_major': 2,
             'fused_v_addr': 'warp_uniform'}, None),
            (41, 60, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_prewait_history_max_waves': 0}
             | {'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (61, 243, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_math_single_item': True, 'fused_v_addr': 'warp_uniform'},
             None),
            (244, 460, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_math_single_item': True,
             'fused_v_addr': 'warp_uniform', 'fused_v_conv_32_lanes': True}, None),
            (461, 480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False}
             | {'fused_conv_defer_wrap': False, 'fused_kq_conv_rolled_partial': True, 'fused_v_addr': 'warp_uniform'},
             None),
            (481, 620, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_first_item_early': False, 'fused_kq_conv_tap_major': 2, 'fused_math_single_item': True,
             'fused_v_addr': 'solve', 'fused_v_conv_32_lanes': False, 'fused_v_weights_wait_late': False}, None),
            (621, 640, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_gate_tables_on_math_warp': False}
             | {'fused_kq_conv_rolled_partial': True, 'fused_next_item_tap_l2_prefetch': True,
             'fused_v_conv_32_lanes': True, 'fused_v_weights_wait_late': False}, None),
            (641, 1120, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_math_single_item': True, 'fused_prewait_history_max_waves': 2, 'fused_v_addr': 'solve',
             'fused_v_weights_wait_late': False}, None),
            (1121, 4480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_conv_row_mask': False, 'fused_kq_conv_tap_major': 1,
             'fused_kq_conv_unmasked_full_window': None, 'fused_math_single_item': True,
             'fused_next_item_tap_l2_prefetch': True, 'fused_unified_history_staging': False}, None),
            (4481, _UNBOUNDED, 'standalone', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': False, 'fused_first_item_early': False, 'fused_kq_conv_tap_major': 1,
             'fused_kq_conv_unmasked_full_window': None, 'fused_math_single_item': False}, None),
        ),
        24: (
            (1, 24, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_prewait_history_max_waves': 0,
             'fused_first_item_early': False} | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False,
             'fused_math_single_item': False, 'fused_v_addr': 'item_start'}, None),
            (25, 48, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
            (49, 72, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False}
             | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2,
             'fused_math_single_item': True, 'fused_v_addr': 'warp_uniform'}, None),
            (73, 120, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_math_single_item': True, 'fused_v_addr': 'warp_uniform'},
             None),
            (121, 144, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_kq_conv_pingpong': False}, None),
            (145, 552, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_pingpong': False, 'fused_kq_conv_tap_major': 2,
             'fused_math_single_item': True, 'fused_v_addr': 'warp_uniform'}, None),
            (553, 576, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False,
             'fused_unified_history_staging': False} | {'fused_checkpoint_split': False, 'fused_conv_defer_wrap': False,
             'fused_math_single_item': True}, None),
            (577, 3840, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_pingpong': True,
             'fused_kq_conv_rolled_partial': True, 'fused_prewait_history_max_waves': 2, 'fused_v_addr': 'solve'},
             None),
            (3841, _UNBOUNDED, 'standalone', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': False, 'fused_first_item_early': False, 'fused_kq_conv_tap_major': 1,
             'fused_kq_conv_unmasked_full_window': None, 'fused_math_single_item': False}, None),
        ),
        40: (
            (1, 40, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_prewait_history_max_waves': 0}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_math_single_item': False,
             'fused_v_addr': 'item_start'}, None),
            (41, 80, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False}
             | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2,
             'fused_math_single_item': True, 'fused_v_addr': 'warp_uniform'}, None),
            (81, 280, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2, 'fused_math_single_item': True,
             'fused_v_addr': 'warp_uniform'}, None),
            (281, 601, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': False}
             | {'fused_checkpoint_split': False, 'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False,
             'fused_v_addr': 'item_start'}, None),
            (602, 642, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': False}
             | {'fused_checkpoint_split': False, 'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False,
             'fused_unified_history_staging': False, 'fused_v_addr': 'item_start'}, None),
            (643, 760, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': False}
             | {'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'},
             None),
            (761, 1202, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_v_addr': 'solve',
             'fused_v_conv_32_lanes': True}, None),
            (1203, 2240, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
            (2241, 2560, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'always'}
             | {'fused_first_item_early': False}, None),
            (2561, 4160, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': False, 'fused_kq_conv_tap_major': 1, 'fused_kq_conv_unmasked_full_window': None,
             'fused_math_single_item': False}, None),
            (4161, _UNBOUNDED, 'standalone', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': False, 'fused_kq_conv_tap_major': 1, 'fused_kq_conv_unmasked_full_window': None,
             'fused_math_single_item': False}, None),
        ),
        80: (
            (1, 80, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False}
             | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_math_single_item': True,
             'fused_v_addr': 'solve'}, None),
            (81, 4480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_conv_row_mask': False, 'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1,
             'fused_kq_conv_unmasked_full_window': None, 'fused_math_single_item': False, 'fused_v_addr': 'item_start'},
             None),
            (4481, _UNBOUNDED, 'standalone', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': False, 'fused_kq_conv_tap_major': 1, 'fused_kq_conv_unmasked_full_window': None,
             'fused_math_single_item': False}, None),
        ),
    },
    6: {
        6: (
            (1, 6, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2, 'fused_v_addr': 'warp_uniform'}, None),
            (7, 24, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_prewait_history_max_waves': 0,
             'fused_kq_conv_pingpong': False} | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_tap_major': 1, 'fused_math_single_item': True, 'fused_v_addr': 'item_start'}, None),
            (25, 720, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 1,
             'fused_math_single_item': True, 'fused_v_addr': 'warp_uniform'}, None),
            (721, 768, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'always'}
             | {'fused_first_item_early': False, 'fused_gate_tables_on_math_warp': False}, None),
            (769, _UNBOUNDED, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_conv_row_mask': True, 'fused_math_refresh_tid': False}, None),
        ),
        10: (
            (1, 10, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True}, None),
            (11, 30, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_prewait_history_max_waves': 0, 'fused_kq_conv_pingpong': False}, None),
            (31, 560, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_math_single_item': False, 'fused_v_addr': 'item_start'},
             None),
            (561, 640, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_weight_lane_offset': False,
             'fused_k_ring_store_after_inverse': False, 'fused_kq_conv_tap_major': 2,
             'fused_next_item_tap_l2_prefetch': True, 'fused_state_evict_first': 'always',
             'fused_u_pad_constant_copy': False, 'fused_v_addr': 'warp_uniform', 'fused_v_conv_32_lanes': True,
             'fused_v_conv_unmasked_store': False}, None),
            (641, 2480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_math_refresh_tid': False,
             'fused_v_addr': 'warp_uniform'}, None),
            (2481, _UNBOUNDED, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_gate_tables_on_math_warp': False}
             | {'fused_conv_defer_wrap': True}, None),
        ),
        20: (
            (1, 460, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': False, 'fused_math_single_item': True, 'fused_v_addr': 'item_start'},
             None),
            (461, 480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'always'}
             | {'fused_math_single_item': True}, None),
            (481, 642, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_kq_conv_pingpong': False, 'fused_unified_history_staging': None}, None),
            (643, 2400, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_row_mask': False, 'fused_gate_tables_on_math_warp': True, 'fused_math_refresh_tid': False,
             'fused_next_item_tap_l2_prefetch': False, 'fused_prewait_history_max_waves': 0}, None),
            (2401, 2560, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_gate_tables_on_math_warp': False}, None),
            (2561, _UNBOUNDED, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_kq_conv_tap_major': 1,
             'fused_v_addr': 'solve'}, None),
        ),
        24: (
            (1, 744, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_math_single_item': True,
             'fused_v_addr': 'solve'}, None),
            (745, 768, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_next_item_tap_l2_prefetch': True}
             | {'fused_checkpoint_split': False, 'fused_conv_defer_wrap': True, 'fused_conv_row_mask': False,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True, 'fused_math_refresh_tid': False,
             'fused_prewait_history_max_waves': 0, 'fused_v_addr': 'warp_uniform'}, None),
            (769, 2880, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_v_addr': 'warp_uniform'}, None),
            (2881, 3072, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_next_item_tap_l2_prefetch': True}
             | {'fused_conv_defer_wrap': True, 'fused_conv_row_mask': True, 'fused_k_ring_addr_per_store': True,
             'fused_v_addr': 'solve'}, None),
            (3073, 4416, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': False, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 1,
             'fused_v_addr': 'solve'}, None),
            (4417, _UNBOUNDED, 'standalone', 'epilogue_lanes', None, None, None),
        ),
        40: (
            (1, 80, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_v_addr': 'warp_uniform'}, None),
            (81, 120, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_first_item_early': False, 'fused_kq_conv_pingpong': False}, None),
            (121, 843, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_math_single_item': True,
             'fused_v_addr': 'solve'}, None),
            (844, 2240, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_gate_tables_on_math_warp': True, 'fused_math_single_item': True,
             'fused_v_weights_wait_late': False}, None),
            (2241, 2560, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_next_item_tap_l2_prefetch': True}
             | {'fused_v_weights_wait_late': False}, None),
            (2561, 3200, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
            (3201, 3520, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_unified_history_staging': False}
             | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_v_addr': 'solve'}, None),
            (3521, 4480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_row_mask': False, 'fused_k_ring_addr_per_store': True, 'fused_v_addr': 'warp_uniform'}, None),
            (4481, _UNBOUNDED, 'standalone', 'epilogue_lanes', None, None, None),
        ),
        80: (
            (1, 1200, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_v_addr': 'warp_uniform'}, None),
            (1201, 1280, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_unified_history_staging': False}
             | {'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2, 'fused_v_addr': 'warp_uniform'},
             None),
            (1281, 2480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_unified_history_staging': False, 'fused_v_addr': 'solve'},
             None),
            (2481, 5120, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_v_conv_32_lanes': True}, None),
            (5121, _UNBOUNDED, 'standalone', 'epilogue_lanes', None, None, None),
        ),
    },
    7: {
        6: (
            (1, 6, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False,
             'fused_kq_conv_unmasked_full_window': False,
              'fused_conv_weight_lane_offset': True, 'fused_next_item_tap_l2_prefetch': True,
              'fused_k_ring_store_after_inverse': True, 'fused_v_conv_unmasked_store': True,
              'fused_u_pad_constant_copy': True, 'fused_v_conv_32_lanes': True} | {'fused_conv_defer_wrap': True},
               None),
            (7, 12, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_weight_lane_offset': True, 'fused_first_item_early': False,
             'fused_k_ring_addr_per_store': False, 'fused_k_ring_store_after_inverse': True,
             'fused_kq_conv_unroll': False, 'fused_next_item_tap_l2_prefetch': True, 'fused_ptxas_o2': False,
             'fused_u_pad_constant_copy': True, 'fused_v_addr': 'item_start', 'fused_v_conv_32_lanes': True,
             'fused_v_conv_unmasked_store': True}, None),
            (13, 18, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False,
             'fused_conv_weight_lane_offset': True,
              'fused_next_item_tap_l2_prefetch': True, 'fused_k_ring_store_after_inverse': True,
              'fused_v_conv_unmasked_store': True, 'fused_u_pad_constant_copy': True, 'fused_v_conv_32_lanes': True}
               | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': False,
               'fused_kq_conv_rolled_partial': True, 'fused_math_single_item': False, 'fused_v_addr': 'item_start'},
               None),
            (19, 72, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False}
             | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_rolled_partial': True, 'fused_math_single_item': False, 'fused_v_addr': 'item_start'},
             None),
            (73, 90, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2, 'fused_v_addr': 'warp_uniform'},
             None),
            (91, 144, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_unroll': False, 'fused_ptxas_o2': False, 'fused_v_addr': 'solve'}, None),
            (145, 216, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2, 'fused_kq_conv_unroll': False,
             'fused_v_addr': 'warp_uniform'}, None),
            (217, 240, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': False}
             | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2, 'fused_math_single_item': True,
             'fused_v_addr': 'warp_uniform'}, None),
            (241, 720, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2, 'fused_math_single_item': True,
             'fused_v_addr': 'warp_uniform'}, None),
            (721, 768, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'always'}
             | {'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_next_item_tap_l2_prefetch': True,
             'fused_v_addr': 'warp_uniform'}, None),
            (769, _UNBOUNDED, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_gate_tables_on_math_warp': True, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_rolled_partial': False, 'fused_kq_conv_unroll': True, 'fused_v_addr': 'item_start'}, None),
        ),
        10: (
            (1, 10, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_kq_conv_unmasked_full_window': False,
             'fused_conv_weight_lane_offset': True,
              'fused_next_item_tap_l2_prefetch': True, 'fused_k_ring_store_after_inverse': True,
              'fused_v_conv_unmasked_store': True, 'fused_u_pad_constant_copy': True, 'fused_v_conv_32_lanes': True}
               | {'fused_conv_defer_wrap': True, 'fused_v_addr': 'warp_uniform'}, None),
            (11, 20, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_conv_weight_lane_offset': True, 'fused_first_item_early': False,
             'fused_k_ring_store_after_inverse': True, 'fused_kq_conv_rolled_partial': True,
             'fused_kq_conv_tap_major': 2, 'fused_kq_conv_unroll': False, 'fused_next_item_tap_l2_prefetch': True,
             'fused_ptxas_o2': False, 'fused_u_pad_constant_copy': True, 'fused_v_addr': 'warp_uniform',
             'fused_v_conv_32_lanes': True, 'fused_v_conv_unmasked_store': True}, None),
            (21, 80, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False}
             | {'fused_k_ring_addr_per_store': False, 'fused_kq_conv_rolled_partial': True,
             'fused_math_single_item': False, 'fused_v_addr': 'item_start'}, None),
            (81, 220, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_v_addr': 'solve'}, None),
            (221, 240, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': False}
             | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_v_addr': 'solve'}, None),
            (241, 560, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_unroll': False, 'fused_v_addr': 'warp_uniform'},
             None),
            (561, 640, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'always',
             'fused_first_item_early': False} | {'fused_gate_tables_on_math_warp': True}, None),
            (641, 2480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_gate_tables_on_math_warp': True, 'fused_k_ring_addr_per_store': False,
             'fused_kq_conv_rolled_partial': False, 'fused_kq_conv_unroll': True, 'fused_v_addr': 'item_start'}, None),
            (2481, _UNBOUNDED, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_next_item_tap_l2_prefetch': True}
             | {'fused_conv_defer_wrap': True, 'fused_gate_tables_on_math_warp': False,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_unroll': True,
             'fused_v_addr': 'solve'}, None),
        ),
        20: (
            (1, 40, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_kq_conv_tap_major': 2, 'fused_v_addr': 'warp_uniform'}, None),
            (41, 80, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False}
             | {'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2,
             'fused_v_addr': 'warp_uniform'}, None),
            (81, 100, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2, 'fused_v_addr': 'warp_uniform'},
             None),
            (101, 120, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_kq_conv_unroll': False}, None),
            (121, 642, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': False,
             'fused_first_item_early': True, 'fused_gate_tables_on_math_warp': False,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2,
             'fused_math_single_item': True, 'fused_prewait_history_max_waves': 0, 'fused_v_addr': 'warp_uniform'},
             None),
            (643, 1120, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_gate_tables_on_math_warp': True, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2, 'fused_math_single_item': True,
             'fused_v_addr': 'warp_uniform'}, None),
            (1121, 1280, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'waves'}
             | {'fused_conv_defer_wrap': True, 'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_v_addr': 'solve'}, None),
            (1281, 2400, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_kq_conv_tap_major': 2}, None),
            (2401, 2560, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_next_item_tap_l2_prefetch': True}
             | {'fused_kq_conv_unroll': True, 'fused_v_addr': 'solve'}, None),
            (2561, _UNBOUNDED, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_kq_conv_tap_major': 2}, None),
        ),
        24: (
            (1, 24, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (25, 48, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_first_item_early': False, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True,
             'fused_kq_conv_unroll': False, 'fused_ptxas_o2': False, 'fused_v_addr': 'solve'}, None),
            (49, 96, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False}
             | {'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 1,
             'fused_math_single_item': False, 'fused_v_addr': 'solve'}, None),
            (97, 120, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2, 'fused_v_addr': 'warp_uniform'},
             None),
            (121, 144, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_kq_conv_unroll': False}
             | {'fused_kq_conv_rolled_partial': True, 'fused_math_single_item': False}, None),
            (145, 5760, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_conv_defer_wrap': True, 'fused_gate_tables_on_math_warp': False,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': True, 'fused_math_single_item': True,
             'fused_ptxas_o2': False, 'fused_v_addr': 'solve'}, None),
            (5761, _UNBOUNDED, 'standalone', 'epilogue_lanes', None, None, None),
        ),
        40: (
            (1, 40, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (41, 80, 'epilogue_smem_rows', 'epilogue_lanes', None, {'fused_k_ring_store_after_inverse': True}
             | {'fused_k_ring_addr_per_store': False, 'fused_kq_conv_tap_major': 1, 'fused_v_addr': 'item_start'},
             None),
            (81, 200, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2, 'fused_math_single_item': True,
             'fused_ptxas_o2': False, 'fused_v_addr': 'warp_uniform'}, None),
            (201, 240, 'epilogue_lanes', 'epilogue_lanes', None,
             {'fused_unified_history_staging': True, 'fused_ptxas_o2': True}, None),
            (241, 400, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': False}, None),
            (401, 440, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_tap_major': 1, 'fused_ptxas_o2': False, 'fused_v_addr': 'warp_uniform'}, None),
            (441, 480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_store_after_inverse': False}
             | {'fused_kq_conv_tap_major': 1}, None),
            (481, 560, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_tap_major': 1, 'fused_ptxas_o2': False, 'fused_v_addr': 'warp_uniform'}, None),
            (561, 600, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
            (601, 680, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_kq_conv_tap_major': 2, 'fused_ptxas_o2': False,
             'fused_v_addr': 'warp_uniform'}, None),
            (681, 4800, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_gate_tables_on_math_warp': False, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2, 'fused_math_single_item': False,
             'fused_unified_history_staging': False, 'fused_v_addr': 'warp_uniform'}, None),
            (4801, 6080, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_kq_conv_unroll': False,
             'fused_ptxas_o2': True} | {'fused_kq_conv_rolled_partial': False, 'fused_kq_conv_tap_major': 1,
             'fused_v_addr': 'solve', 'fused_v_weights_wait_late': True}, None),
            (6081, _UNBOUNDED, 'standalone', 'epilogue_lanes', None, None, None),
        ),
        80: (
            (1, 160, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_kq_conv_tap_major': 2, 'fused_ptxas_o2': False,
             'fused_v_weights_wait_late': True}, None),
            (161, 240, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_kq_conv_pingpong': True,
             'fused_kq_conv_rolled_partial': False, 'fused_v_addr': 'item_start'}, None),
            (241, 320, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_unified_history_staging': False,
             'fused_ptxas_o2': False} | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True,
             'fused_math_single_item': True, 'fused_v_addr': 'warp_uniform'}, None),
            (321, 400, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': False}
             | {'fused_conv_defer_wrap': True, 'fused_math_single_item': True}, None),
            (401, 480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_store_after_inverse': False,
             'fused_ptxas_o2': False} | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True,
             'fused_math_single_item': True, 'fused_v_addr': 'warp_uniform'}, None),
            (481, 560, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': False}
             | {'fused_conv_defer_wrap': True, 'fused_math_single_item': True}, None),
            (561, 2160, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_math_single_item': False,
             'fused_v_addr': 'solve'}, None),
            (2161, 2320, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2, 'fused_ptxas_o2': False,
             'fused_v_addr': 'warp_uniform'}, None),
            (2321, 2480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_unified_history_staging': True}, None),
            (2481, 5120, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_kq_conv_rolled_partial': False,
             'fused_kq_conv_unroll': False, 'fused_ptxas_o2': False, 'fused_unified_history_staging': False}, None),
            (5121, _UNBOUNDED, 'standalone', 'epilogue_lanes', None, {'fused_kq_conv_tap_major': 2,
             'fused_unified_history_staging': False}, None),
        ),
    },
    8: {
        6: (
            (1, 6, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_kq_conv_unroll': False,
             'fused_first_item_early': False, 'fused_ptxas_o2': False} | {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_math_single_item': False, 'fused_v_addr': 'item_start'},
             None),
            (7, 48, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False,
             'fused_ptxas_o2': False} | {'fused_kq_conv_rolled_partial': True, 'fused_math_single_item': False,
             'fused_v_addr': 'warp_uniform', 'fused_v_weights_wait_late': True}, None),
            (49, 336, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': False}
             | {'fused_kq_conv_rolled_partial': True, 'fused_v_addr': 'solve'}, None),
            (337, 396, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'always',
             'fused_ptxas_o2': False} | {'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start',
             'fused_v_conv_32_lanes': False}, None),
            (397, 768, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_state_evict_first': 'always'}
             | {'fused_checkpoint_split': True, 'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_tap_major': 2, 'fused_math_refresh_tid': False, 'fused_math_single_item': True,
             'fused_v_addr': 'warp_uniform', 'fused_v_weights_wait_late': False}, None),
            (769, _UNBOUNDED, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': False,
             'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2,
             'fused_next_item_tap_l2_prefetch': True, 'fused_unified_history_staging': True,
             'fused_v_addr': 'warp_uniform'}, None),
        ),
        10: (
            (1, 80, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False,
             'fused_ptxas_o2': False} | {'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2,
             'fused_math_single_item': False, 'fused_v_addr': 'warp_uniform', 'fused_v_weights_wait_late': True},
             None),
            (81, 400, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': False}, None),
            (401, 560, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
            (561, 640, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_weight_lane_offset': False,
             'fused_k_ring_store_after_inverse': False, 'fused_kq_conv_tap_major': 2, 'fused_math_refresh_tid': False,
             'fused_next_item_tap_l2_prefetch': True, 'fused_u_pad_constant_copy': False,
             'fused_unified_history_staging': True, 'fused_v_addr': 'warp_uniform', 'fused_v_conv_32_lanes': False,
             'fused_v_conv_unmasked_store': False, 'fused_v_weights_wait_late': False}, None),
            (641, _UNBOUNDED, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': False,
             'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2,
             'fused_next_item_tap_l2_prefetch': True, 'fused_unified_history_staging': None,
             'fused_v_addr': 'warp_uniform'}, None),
        ),
        20: (
            (1, 40, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
            (41, 80, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False,
             'fused_ptxas_o2': False} | {'fused_kq_conv_rolled_partial': True, 'fused_kq_conv_tap_major': 2,
             'fused_v_addr': 'warp_uniform'}, None),
            (81, 480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': False}
             | {'fused_unified_history_staging': True, 'fused_v_addr': 'solve'}, None),
            (481, 642, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_k_ring_addr_per_store': False,
             'fused_math_single_item': True, 'fused_ptxas_o2': True, 'fused_unified_history_staging': True,
             'fused_v_addr': 'item_start'}, None),
            (643, _UNBOUNDED, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': False,
             'fused_conv_defer_wrap': True, 'fused_math_single_item': True, 'fused_next_item_tap_l2_prefetch': True,
             'fused_unified_history_staging': True}, None),
        ),
        24: (
            (1, 24, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
            (25, 96, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_first_item_early': False,
             'fused_ptxas_o2': False} | {'fused_conv_defer_wrap': True, 'fused_k_ring_addr_per_store': True,
             'fused_kq_conv_rolled_partial': True, 'fused_math_single_item': False, 'fused_v_addr': 'warp_uniform',
             'fused_v_weights_wait_late': True}, None),
            (97, 480, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': False}
             | {'fused_k_ring_addr_per_store': True, 'fused_kq_conv_rolled_partial': False,
             'fused_kq_conv_tap_major': 2, 'fused_v_addr': 'warp_uniform'}, None),
            (481, _UNBOUNDED, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': True,
             'fused_k_ring_addr_per_store': True, 'fused_math_single_item': True, 'fused_v_addr': 'solve'}, None),
        ),
        40: (
            (1, 80, 'epilogue_lanes', 'epilogue_lanes', None, None, None),
            (81, 120, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_kq_conv_unroll': False,
             'fused_ptxas_o2': False} | {'fused_conv_defer_wrap': False, 'fused_kq_conv_rolled_partial': False,
             'fused_math_single_item': False}, None),
            (121, 240, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_kq_conv_rolled_partial': False, 'fused_math_single_item': False, 'fused_ptxas_o2': True}, None),
            (241, 400, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': False}
             | {'fused_k_ring_addr_per_store': False, 'fused_v_addr': 'item_start'}, None),
            (401, 600, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': True,
             'fused_k_ring_addr_per_store': True, 'fused_kq_conv_tap_major': 2, 'fused_math_single_item': True,
             'fused_v_addr': 'warp_uniform'}, None),
            (601, 720, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_ptxas_o2': False}, None),
            (721, _UNBOUNDED, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': False,
             'fused_conv_defer_wrap': False, 'fused_next_item_tap_l2_prefetch': True,
             'fused_unified_history_staging': None}, None),
        ),
        80: (
            (1, 562, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_math_single_item': False, 'fused_v_addr': 'item_start',
             'fused_v_weights_wait_late': True}, None),
            (563, 881, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_kq_conv_rolled_partial': False, 'fused_ptxas_o2': True,
             'fused_v_addr': 'item_start', 'fused_v_weights_wait_late': True}, None),
            (882, 34560, 'epilogue_lanes', 'epilogue_lanes', None, {'fused_checkpoint_split': False,
             'fused_conv_defer_wrap': False, 'fused_next_item_tap_l2_prefetch': True,
             'fused_unified_history_staging': None, 'fused_v_weights_wait_late': True}, None),
            (34561, _UNBOUNDED, 'standalone', 'epilogue_lanes', None, None, None),
        ),
    },
}
GATED_NORM_TABLE = {
    "sm_100": GATED_NORM_TABLE_SM100,
    "sm_103": GATED_NORM_TABLE_SM103,
}

# A history layout listed here replaces the fused knob delta of the norm-on rows at the listed (GN H, lo .. hi item)
# ranges, first match wins (None = no delta): the layout's own knob sets (FUSED_KNOBS_LAYOUT) want other deltas than
# the banked ones the rows above were tuned on. B200 T8 canonical, 12-16 (DSL 4.8, 12 seed sets vs the banked delta):
# H40 961-1080 runs without the delta (-0.75 .. -1.14 % at H32-H40); the rest keeps the delta its rows had before the
# 12-16 retune.
GATED_NORM_DELTA_LAYOUT = {
    "canonical": {"sm_100": {8: (
        (80, 1, 280, {'fused_ptxas_o2': False} | _FORM_KS),
        (80, 481, 1040, {'fused_ptxas_o2': False} | {'fused_conv_defer_wrap': False}),
        (10, 1, 280, {'fused_ptxas_o2': False} | _FORM_KS),
        (10, 401, 560, {'fused_ptxas_o2': False} | {'fused_checkpoint_split': False, 'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_next_item_tap_l2_prefetch': True,
             'fused_unified_history_staging': None, 'fused_v_addr': 'item_start'}),
        (10, 561, 640, {'fused_prewait_history_max_waves': 4,
             'fused_v_conv_32_lanes': False} | _FORM_KU | {'fused_conv_defer_wrap': False}),
        (10, 641, 1200, {'fused_checkpoint_split': False,
             'fused_conv_defer_wrap': False, 'fused_k_ring_addr_per_store': False,
             'fused_next_item_tap_l2_prefetch': True, 'fused_unified_history_staging': None,
             'fused_v_addr': 'item_start'}),
        (20, 261, 280, {'fused_ptxas_o2': False,
             'fused_math_single_item': False,
             'fused_conv_defer_wrap': False} | _FORM_OFF_KS | {'fused_kq_conv_rolled_partial': False,
             'fused_unified_history_staging': None}),
        (20, 281, 480, {'fused_ptxas_o2': False} | _FORM_OFF_KS | {'fused_conv_defer_wrap': False,
             'fused_math_single_item': False, 'fused_unified_history_staging': None}),
        (20, 481, 580, {'fused_ptxas_o2': False} | {'fused_conv_defer_wrap': False}),
        (20, 581, 620, {'fused_ptxas_o2': False} | _FORM_OFF_KS | {'fused_checkpoint_split': False,
             'fused_conv_defer_wrap': False}),
        (20, 621, 640, {'fused_v_conv_32_lanes': False} | _FORM_OFF_KS | {'fused_checkpoint_split': False,
             'fused_conv_defer_wrap': False}),
        (24, 261, 280, {'fused_ptxas_o2': False,
             'fused_math_single_item': False,
             'fused_conv_defer_wrap': False} | _FORM_OFF_KS | {'fused_kq_conv_rolled_partial': False,
             'fused_unified_history_staging': None}),
        (24, 281, 480, {'fused_ptxas_o2': False} | {'fused_conv_defer_wrap': False, 'fused_math_single_item': False,
             'fused_unified_history_staging': None}),
        (24, 481, 560, {'fused_ptxas_o2': False, 'fused_math_single_item': False, 'fused_conv_defer_wrap': False}
         | _FORM_OFF_KS),
        (40, 281, 480, {'fused_ptxas_o2': False} | _FORM_OFF_KS | {'fused_conv_defer_wrap': False,
             'fused_math_single_item': False, 'fused_unified_history_staging': None}),
        (40, 481, 560, {'fused_ptxas_o2': False, 'fused_math_single_item': False, 'fused_conv_defer_wrap': False}
         | _FORM_OFF_KS),
        (40, 561, 960, {'fused_ptxas_o2': False} | {'fused_checkpoint_split': False, 'fused_conv_defer_wrap': False,
             'fused_v_weights_wait_late': False}),
        (6, 281, 400, {'fused_ptxas_o2': False} | {'fused_conv_defer_wrap': False, 'fused_math_single_item': False,
             'fused_unified_history_staging': None}),
        (6, 401, 720, {'fused_ptxas_o2': False} | {'fused_checkpoint_split': False, 'fused_conv_defer_wrap': False,
             'fused_k_ring_addr_per_store': False, 'fused_next_item_tap_l2_prefetch': True,
             'fused_unified_history_staging': None, 'fused_v_addr': 'item_start'}),
        (6, 721, 768, {'fused_state_evict_first': 'always'} | _FORM_KU | {'fused_conv_defer_wrap': False}),
        (80, 281, 480, {'fused_ptxas_o2': False} | {'fused_conv_defer_wrap': False, 'fused_math_single_item': False,
             'fused_unified_history_staging': None}),
        (10, 1201, 1280, {'fused_next_item_tap_l2_prefetch': False} | _FORM_KU),
        (10, 1281, _UNBOUNDED, _FORM_KU),
        (10, 281, 400, {'fused_ptxas_o2': False}),
        (20, 641, _UNBOUNDED, _FORM_KU),
        (40, 1081, _UNBOUNDED, _FORM_KU),
        (6, 769, _UNBOUNDED, _FORM_KU),
        (80, 1041, 1120, {'fused_ptxas_o2': False} | _FORM_KSG2DWRT),
        (80, 1121, _UNBOUNDED, _FORM_KU),
        (40, 961, 1080, None),
    )}},
}


# The head counts the norm-on rows are kept for (every measured H: H 6 / 24 differ from H 10 / 20 by up to 4 % of
# post, the time from the in_proj GEMM's end to the op's end, in their best norm-on choice); a call takes the nearest
# on a log scale.
GATED_NORM_HEADS = (6, 10, 20, 24, 40, 80)


def gated_norm_heads(heads):
    """The GATED_NORM_TABLE head count that serves `heads` (nearest on a log scale)."""
    return min(GATED_NORM_HEADS, key=lambda h: abs(math.log(heads / h)))


class GatedNormRow(NamedTuple):
    """A GATED_NORM_TABLE row (the table literals are plain 7-tuples in this order)."""
    lo: int                 # item range lo .. hi
    hi: int
    fused_placement: str    # the placement if the call runs fused
    separate_placement: str     # the placement if it runs the separate pair
    family: bool | None     # the family override (True fused, False separate), or None: the norm-off decision
    knob_delta: dict | None     # fused knob changes
    separate_delta: dict | None     # separate-pair changes, {"conv": {...}, "gdp": {...}}


def gated_norm_row(arch, tokens, heads, items):
    """The GatedNormRow of a norm-on call (GATED_NORM_TABLE)."""
    table = GATED_NORM_TABLE[arch][tokens]
    norm_heads = gated_norm_heads(heads)
    rows = table[norm_heads]
    row = GatedNormRow(*next(r for r in rows if r[0] <= items <= r[1]))
    # The B300 T8 H24 gated-norm -O2 choice depends on the norm-off head bucket.
    # At 600 items, H24 B25 reads the H20 base and H30 B20 reads H40. Only the former uses -O2.
    if arch == "sm_103" and tokens == 8 and norm_heads == 24 and 481 <= items <= 720:
        base_heads = tuned_heads(heads)
        if ((base_heads == 20 and items <= 640)
                or (base_heads == 40 and (items <= 560 or items >= 601))):
            row = row._replace(knob_delta=(row.knob_delta or {}) | _PTXAS_O2)
    return row


def tuned_heads(heads):
    """The tuned head count whose per-H entries serve `heads`: the nearest on a log scale (H <= 14 -> 10, 15-28 -> 20,
    29-56 -> 40, 57+ -> 80; no integer H is equidistant from two tuned ones)."""
    return min(TUNED_HEADS, key=lambda h: abs(math.log(heads / h)))


def fused_items(arch, tokens, heads, hist_layout="banked"):
    """((lo, hi, fused), ...) of `arch` at T and `heads`, first match wins: the H's own decisions, then fused at the
    shared ranges (or the history layout's replacement) and separate elsewhere."""
    layout = FUSED_ITEMS_LAYOUT.get(hist_layout, {}).get(arch, {}).get(tokens)
    if layout is not None:
        return tuple((lo, hi, True) for lo, hi in layout)
    own = FUSED_ITEMS_BY_H[arch].get(tokens, {}).get(tuned_heads(heads), ())
    return own + tuple((lo, hi, True) for lo, hi in FUSED_ITEMS_BY_ARCH[arch][tokens])


def fused_knobs(arch, tokens, heads, hist_layout="banked"):
    """((lo, hi, knobs), ...) of `arch` at T and `heads`, first match wins: the H's own knob sets, then the shared
    ones (or the history layout's replacement); together they cover every item count."""
    layout = FUSED_KNOBS_LAYOUT.get(hist_layout, {}).get(arch, {}).get(tokens)
    if layout is not None:
        return layout
    own = FUSED_KNOBS_BY_H[arch].get(tokens, {}).get(tuned_heads(heads), ())
    return own + FUSED_KNOBS_BY_ARCH[arch][tokens]


def separate_rows(arch, tokens, heads):
    """((first item, Row), ...) of `arch` at T and `heads`, first match wins: the H's own rows, then the shared ones
    (which cover every item count)."""
    own = SEPARATE_ROWS_BY_H[arch].get(tokens, {}).get(tuned_heads(heads), ())
    rows = SEPARATE_ROWS[arch][tokens]
    return own + tuple((1 if i == 0 else rows[i - 1].max_items + 1, r) for i, r in enumerate(rows))


def device_arch(device):
    """The table key of `device`: "sm_103" for compute capability 10.3 (B300), else "sm_100" (B200, any other
    device, or no CUDA device). Cached per device index."""
    if not torch.cuda.is_available():
        return "sm_100"
    index = torch.cuda._utils._get_device_index(device, optional=True, allow_cpu=True)
    return "sm_100" if index < 0 else _arch_of_index(index)


@functools.cache
def _arch_of_index(index):
    return "sm_103" if tuple(torch.cuda.get_device_capability(index)) == (10, 3) else "sm_100"


@dataclass(frozen=True)
class Plan:
    fused: bool                # the fused conv + GDP kernel (fused.py), else the separate conv -> GDP pair
    conv: Mapping              # separate: run_conv keywords (read-only)
    gdp: Mapping               # separate: run_gdp options (read-only)
    knobs: tuple = ()          # fused: tuning knobs ((name, value), ...; FUSED_KNOBS_*)
    gated_norm: str | None = None   # norm-on calls: "standalone" or the epilogue implementation (gated_norm.PLACEMENTS)


_PLANS = {}     # (T, B, H, arch, fused, hist_layout, gated_norm) -> Plan; one entry per distinct call shape


def select_kernels(tokens, batch_size, heads, device, *, fused=None, hist_layout="banked", gated_norm=None):
    """The kernels for one call on `device`'s tables. fused: None = the tables' choice (fused_items); False =
    the separate pair (separate_rows); True = the fused kernel at any T and batch (fused_knobs). gated_norm: None
    (no norm), True (the norm-off plan plus the GATED_NORM_TABLE row: its family override unless `fused` is given, the
    running family's placement, its fused knob delta) or a placement name forcing the placement (family and knobs as
    with True).
    Plans are memoized per (T, B, H, arch, fused, hist_layout, gated_norm) and read-only."""
    arch = device_arch(device)
    key = (tokens, batch_size, heads, arch, fused, hist_layout, gated_norm)
    plan = _PLANS.get(key)
    if plan is None:
        plan = _PLANS[key] = _select(arch, tokens, batch_size, heads, fused, hist_layout, gated_norm)
    return plan


def _select(arch, tokens, batch_size, heads, fused, hist_layout, gated_norm=None):
    if tokens not in SEPARATE_ROWS[arch]:
        raise ValueError(f"tokens (T) must be one of {sorted(SEPARATE_ROWS[arch])}, got {tokens}")
    items = batch_size * heads
    row = None
    if gated_norm is not None:
        row = gated_norm_row(arch, tokens, heads, items)
        if fused is None:
            fused = row.family      # the family override, or None: the norm-off decision below
    if fused is None:
        fused = next((f for lo, hi, f in fused_items(arch, tokens, heads, hist_layout) if lo <= items <= hi),
                     False)
    placement = None
    if gated_norm is not None:
        placement = (row.fused_placement if fused else row.separate_placement) if gated_norm is True else gated_norm
    if fused:
        ranges = fused_knobs(arch, tokens, heads, hist_layout)
        knobs = next((k for lo, hi, k in ranges if lo <= items <= hi), None)
        if knobs is None:
            raise LookupError(f"no fused knob set for {arch} T{tokens} B{batch_size} H{heads}")
        if row is not None:
            delta = row.knob_delta
            for gh, lo, hi, d in GATED_NORM_DELTA_LAYOUT.get(hist_layout, {}).get(arch, {}).get(tokens, ()):
                if gh == gated_norm_heads(heads) and lo <= items <= hi:
                    delta = d                           # the history layout's own delta
                    break
            if delta:
                knobs = {**knobs, **delta}              # the norm-on knob changes (GATED_NORM_TABLE)
        return Plan(True, MappingProxyType({}), MappingProxyType({}), tuple(sorted(knobs.items())), placement)
    srow = next((r for lo, r in separate_rows(arch, tokens, heads) if lo <= items <= r.max_items), None)
    if srow is None:
        raise LookupError(f"no separate row for {arch} T{tokens} B{batch_size} H{heads}")
    conv, gdp = dict(srow.conv), dict(srow.gdp)
    if row is not None and row.separate_delta:
        conv.update(row.separate_delta.get("conv", {}))     # the norm-on separate delta (GATED_NORM_TABLE)
        gdp.update(row.separate_delta.get("gdp", {}))
    return Plan(False, MappingProxyType(conv), MappingProxyType(gdp), (), placement)
