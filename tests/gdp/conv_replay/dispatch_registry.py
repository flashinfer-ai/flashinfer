# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dispatch tables of gdp_conv_replay_kernels/dispatch.py, written out independently in a compact text form.
test_contract.py (this directory) checks dispatch.select_kernels against them on CPU, so a table change has to be made
both here and in dispatch.py. The knob and option meanings are defined at their definitions
(fused.FusedConvGdpKernel.KNOBS, gdp.prepare_gdp, conv.run_conv) and in the package docs.

Layout as in dispatch.py: per arch and T a part shared by every H and per-(T, H) entries for the tuned H (10, 20, 40,
80) that take precedence at their items; other H use the nearest tuned H on a log scale (tuned_h). Item ranges are
inclusive B * H ranges ("lo-hi NAME", "lo+ NAME" open-ended).

Knob sets (letters; dispatch.py's _FUSED_* names in brackets): D = the defaults; G = the gate parameters with the
logits + the first item early [EARLY]; N = G + no pre-wait history loads [EARLY_NOHIST]; NM = N + the gate tables on
math warp 2 [EARLY_NOHIST_MATHTAB]; GK1 = G + math warp 2 stages the pre-wait old K [EARLY_HISTMATH].
Suffixes: "s" = + the branchless W0 inverse select [BRANCHLESS_INV], "c" = + the latency stack [LATENCY_STACK]:
next-item tap L2 prefetch, K-ring store after the inverse, unmasked V conv store, constant U pad copy, the V conv on
32 lanes x 6 channels, conv weight lane offset. Then optional "+knob=v" modifiers ("Nsc+kq_conv_unroll=T+
kq_conv_pingpong=F"; knob = fused_<knob>; v T / F / N / an integer / a string).

Separate rows: "CONV/GDP". CONV = a base set (SEP_CONV; dispatch.py's _CONV_* names in brackets: SMALL [EARLY_TAPS],
SMALL_V4 [EARLY_TAPS_VEC4], SMALL_LA [EARLY_TAPS_PREFETCH], NT [NOHINT_EARLY_TAPS], SD [STATIC_CODEGEN], NTSD
[NOHINT_EARLY_TAPS_STATIC], MID [SMEM_STATIC], MIDT [SMEM_STATIC_EARLY_TAPS], SN [SMEM_NOHINT], TEF
[TAPS_EVICT_FIRST]) + optional "+option=v" modifiers (codegen_options=v: letters of h hoisted_path,
i incremental_row_addr, u unsigned_ring_mod, s state_rows_from_window, in order); GDP = a SEP_GDP name (C column
inverse, I packed f32x2, E state EVICT_FIRST, S branchless select; G0 none)."""

from __future__ import annotations

OPEN = 1 << 40
TUNED_HEADS = (10, 20, 40, 80)

KN_G = {"fused_first_item_early": True, "fused_gate_params_with_logits": True}
KN_N = dict(KN_G, fused_prewait_history_max_waves=0)
KN_NM = dict(KN_N, fused_gate_tables_on_math_warp=True)
KN_GK1 = dict(KN_G, fused_prewait_history_on_math_warp=True)
KN_S = {"fused_inverse_branchless_select": True}
KN_C = {
    "fused_next_item_tap_l2_prefetch": True,
    "fused_k_ring_store_after_inverse": True,
    "fused_v_conv_unmasked_store": True,
    "fused_u_pad_constant_copy": True,
    "fused_v_conv_32_lanes": True,
    "fused_conv_weight_lane_offset": True,
}
KN_BASE = {"D": {}, "G": KN_G, "N": KN_N, "NM": KN_NM, "GK1": KN_GK1}


def _value(v):
    return {"T": True, "F": False, "N": None}.get(
        v, int(v) if v.lstrip("-").isdigit() else v
    )


def knob_set(name):
    """A knob-set name (module docstring) -> its knobs as a dict."""
    name, *mods = name.split("+")
    base = name.rstrip("sc")
    sfx = name[len(base) :]
    assert base in KN_BASE and sfx in ("", "s", "c", "sc"), name
    knobs = dict(
        KN_BASE[base], **(KN_S if "s" in sfx else {}), **(KN_C if "c" in sfx else {})
    )
    for m in mods:
        k, v = m.split("=", 1)
        knobs["fused_" + k] = _value(v)
    return knobs


def knob_tuple(name):
    """knob_set(name) as dispatch.Plan.knobs holds it: a sorted (name, value) tuple."""
    return tuple(sorted(knob_set(name).items()))


# The separate conv / GDP option sets (dispatch.Plan.conv / .gdp).
CODEGEN_ALL = (
    "hoisted_path",
    "incremental_row_addr",
    "unsigned_ring_mod",
    "state_rows_from_window",
)
_CODEGEN_LETTER = {
    "h": "hoisted_path",
    "i": "incremental_row_addr",
    "u": "unsigned_ring_mod",
    "s": "state_rows_from_window",
}
_SMALL = dict(
    taps_before_pdl_wait=True,
    static_shape=True,
    codegen_options=CODEGEN_ALL,
    l2_store_hints=True,
)
_MID = dict(
    input_staging="smem",
    conv_state_store_hint="none",
    static_shape=True,
    l2_prefetch_ahead=0,
    codegen_options=CODEGEN_ALL,
    l2_store_hints=True,
)
SEP_CONV = {
    "NONE": {},
    "SMALL": _SMALL,
    "SMALL_V4": dict(_SMALL, channels_per_thread=4),
    "SMALL_LA": dict(_SMALL, l2_prefetch_ahead=296),
    "NT": dict(conv_state_store_hint="none", taps_before_pdl_wait=True),
    "SD": dict(static_shape=True, codegen_options=CODEGEN_ALL),
    "NTSD": dict(
        conv_state_store_hint="none",
        taps_before_pdl_wait=True,
        static_shape=True,
        codegen_options=CODEGEN_ALL,
    ),
    "MID": _MID,
    "MIDT": dict(_MID, taps_before_pdl_wait=True),
    "SN": dict(input_staging="smem", conv_state_store_hint="none", l2_store_hints=True),
    "TEF": dict(static_shape=True, l2_store_hints=True, taps_evict_first=True),
}
_CI = dict(column_inverse=True, inverse_packed_f32x2=True)
SEP_GDP = {
    "G0": {},
    "C": dict(column_inverse=True),
    "CS": dict(column_inverse=True, inverse_branchless_select=True),
    "CI": _CI,
    "CIS": dict(_CI, inverse_branchless_select=True),
    "CIE": dict(_CI, state_evict_first=True),
    "CIES": dict(_CI, state_evict_first=True, inverse_branchless_select=True),
}


def conv_set(name):
    """A conv-set name (module docstring) -> run_conv keywords."""
    name, *mods = name.split("+")
    conv = dict(SEP_CONV[name])
    for m in mods:
        k, v = m.split("=", 1)
        conv[k] = (
            tuple(_CODEGEN_LETTER[c] for c in v)
            if k == "codegen_options"
            else _value(v)
        )
    return conv


def separate_set(name):
    """ "CONV/GDP" -> (conv options, GDP options) as dispatch.Plan holds them."""
    c, g = name.split("/")
    return conv_set(c), SEP_GDP[g]


def _table(text):
    """ "lo-hi NAME, lo+ NAME, ..." -> ((lo, hi, NAME), ...) (lo+: hi = OPEN)."""
    out = []
    for part in text.split(","):
        span, name = part.split()
        lo, hi = (span[:-1], OPEN) if span.endswith("+") else span.split("-")
        out.append((int(lo), int(hi), name))
    return tuple(out)


def merge_spans(spans):
    """Adjacent inclusive (lo, hi) spans merged."""
    out = []
    for lo, hi in sorted(spans):
        if out and lo == out[-1][1] + 1:
            out[-1] = (out[-1][0], hi)
        else:
            out.append((lo, hi))
    return tuple(out)


# ----------------------------------------------------------------------------------------------------------- tables
# arch -> T -> ((lo, hi, NAME), ...) shared by every H; *_BY_H: arch -> T -> H -> the H's own entries.
# SEPARATE: "CONV/GDP" rows; FUSED_ITEMS: the shared fused ranges ((lo, hi), ...), separate elsewhere;
# FUSED_ITEMS_BY_H: "fused" / "separate"; KNOBS: knob-set names (the shared ranges cover every item count).
SEPARATE = {
    "sm_100": {
        1: _table(
            "1-36 NT/CIE, 37-64 NTSD/CIE, 65-239 NT/CIE, 240-760 NT/CIES, 761-840 TEF/CIES, 841-920 NT/CIES, "
            "921-1000 SMALL_V4/CIES, 1001-1120 NT/CIES, 1121-5040 MIDT/CIES, 5041-5120 MID/CIES, "
            "5121-10240 TEF/CIES, 10241-12800 NONE+l2_store_hints=T+conv_state_store_hint=none+"
            "static_shape=T/CIES, 12801-15360 SMALL+codegen_options=h+conv_state_store_hint=none/C, "
            "15361-25600 SMALL+codegen_options=h+conv_state_store_hint=none/CS, 25601-35840 SD+"
            "codegen_options=h+l2_store_hints=T+conv_state_store_hint=none/C, 35841+ SD+codegen_options=h+"
            "l2_store_hints=T+conv_state_store_hint=none/CIES"
        ),
        2: _table(
            "1-36 MID/CIE, 37-64 NT/CIE, 65-399 SMALL/CIE, 400-619 NT/CIE, 620-680 NONE+l2_store_hints=T+"
            "conv_state_store_hint=none+static_shape=T/CIE, 681-760 SMALL/G0, 761-840 SMALL/CIE, "
            "841-919 SMALL_LA/CIE, 920-1000 NT/CIES, 1001-1080 SMALL_LA/CIE, 1081-1159 NT/CIE, "
            "1160-5040 MIDT/CIES, 5041-7680 MID/CIES, 7681-8960 TEF/CIE, 8961-12800 SMALL+codegen_options=hus+"
            "l2_prefetch_ahead=0+input_staging=smem/CIES, 12801-17920 SMALL+codegen_options=hus+"
            "l2_prefetch_ahead=0+input_staging=smem/CIE, 17921-25600 MIDT+l2_prefetch_ahead=592/CIES, "
            "25601-35840 SMALL_LA+input_staging=smem/CIE, 35841+ MIDT+codegen_options=hus+"
            "l2_prefetch_ahead=592/CIE"
        ),
        3: _table(
            "1-36 NT/CIE, 37-64 SMALL/CIE, 65-119 TEF/CIE, 120-560 SMALL/CIE, 561-640 TEF/CIE, "
            "641-759 SMALL/CIE, 760-839 SMALL_LA/CIE, 840-960 SMALL/CIE, 961-1440 MIDT+"
            "token_chain_group=4/CIE, 1441-6080 MIDT+token_chain_group=1/CIES, 6081-8960 MIDT+"
            "token_chain_group=1/CIE, 8961-10240 SMALL+token_chain_group=1+l2_prefetch_ahead=0+"
            "input_staging=smem/CIES, 10241-13440 MIDT+codegen_options=his+token_chain_group=1+"
            "l2_prefetch_ahead=148/CIES, 13441-20480 MIDT+token_chain_group=1/CIES, 20481+ MIDT+"
            "codegen_options=his+token_chain_group=1+l2_prefetch_ahead=148/CIES"
        ),
        4: _table(
            "1-63 NT/CIE, 64-119 NONE+l2_store_hints=T+conv_state_store_hint=none+static_shape=T/CIE, "
            "120-399 NT/CIE, 400-519 SMALL/CIE, 520-579 SMALL_LA/CIE, 580-619 NT/CIE, 620-759 SMALL/CIE, "
            "760-839 MIDT/CIE, 840-960 SMALL/CIE, 961-1040 MIDT+token_chain_group=4/CIE, 1041-2560 SMALL+"
            "token_chain_group=4+l2_prefetch_ahead=0+input_staging=smem/CIES, 2561-4480 MIDT+"
            "token_chain_group=4/CIE, 4481-5760 SMALL+token_chain_group=4+l2_prefetch_ahead=0+"
            "input_staging=smem/CIES, 5761-12800 MIDT+token_chain_group=4/CIES, 12801-15360 SMALL_LA/CIES, "
            "15361+ SMALL+token_chain_group=4+l2_prefetch_ahead=0+input_staging=smem/CIES"
        ),
        5: _table(
            "1-36 SMALL/CI, 37-64 SD/CI, 65-120 NTSD/CI, 121-720 SMALL/CI, 721-1040 MIDT/CIS, 1041-6080 SMALL+"
            "token_chain_group=4+l2_prefetch_ahead=0+input_staging=smem/CIES, 6081-6240 MID/CIES, "
            "6241-8960 MID+codegen_options=his/CIES, 8961-10240 MID/CIES, 10241-12160 SN/CIES, 12161+ SMALL+"
            "token_chain_group=4+l2_prefetch_ahead=0+input_staging=smem/CIES"
        ),
        6: _table(
            "1-759 SMALL/CI, 760-1000 MIDT/CI, 1001-1080 MID/CI, 1081-1159 MIDT/CI, 1160-4200 MIDT/CIES, "
            "4201-5040 MIDT/CIE, 5041-10240 MID/CIES, 10241-12799 SN/CIES, 12800-25599 MID/CIS, 25600+ SN/CIS"
        ),
        7: _table(
            "1-64 NTSD/CI, 65-759 SMALL/CI, 760-919 MIDT/CI, 920-1760 SMALL_V4/CIES, 1761-3200 SMALL+"
            "token_chain_group=1+l2_prefetch_ahead=0+input_staging=smem/CIES, 3201-4200 SN+"
            "codegen_options=hius+token_chain_group=1+l2_prefetch_ahead=0+taps_before_pdl_wait=T/CIES, "
            "4201-6239 SMALL_LA/CIES, 6240-8959 SMALL_LA/CIE, 8960+ SMALL/CIE"
        ),
        8: _table(
            "1-63 SD/G0, 64-120 TEF/G0, 121-579 SMALL/G0, 580-619 NTSD/G0, 620-679 SMALL/G0, "
            "680-720 SMALL_V4/G0, 721-840 MIDT/CIES, 841-920 NTSD/CIES, 921-5280 MIDT/CIES, 5281+ MID/CIES"
        ),
    },
    "sm_103": {
        1: _table(
            "1-80 SD/CIE, 81-560 SMALL/CIE, 561-640 NTSD/CIE, 641-1200 NT/CIE, 1201-2000 SMALL/CIE, "
            "2001-4640 NONE+l2_store_hints=T+static_shape=T/CIE, 4641+ SMALL/CIE"
        ),
        2: _table(
            "1-80 SD/CIE, 81-560 SMALL/CIE, 561-640 NTSD/CIE, 641-1200 NT/CIE, 1201-2000 SMALL/CIE, "
            "2001-4640 NONE+l2_store_hints=T+static_shape=T/CIE, 4641+ SMALL/CIE"
        ),
        3: _table(
            "1-80 SD/CIE, 81-560 SMALL/CIE, 561-640 NONE+l2_store_hints=T+static_shape=T/CIE, 641-960 NT/CIE, "
            "961-1120 NONE+l2_store_hints=T+static_shape=T/CIE, 1121-1200 NT/CIE, 1201-1280 NONE+"
            "l2_store_hints=T+static_shape=T/CIE, 1281-1920 SMALL/CIE, 1921-4320 SMALL_LA/CIE, "
            "4321-12800 SMALL/CIE, 12801-17920 SMALL+codegen_options=his+conv_state_store_hint=none+"
            "l2_prefetch_ahead=592/CIS, 17921+ SMALL+conv_state_store_hint=none+l2_prefetch_ahead=592/CIE"
        ),
        4: _table(
            "1-80 SD/CIE, 81-560 SMALL/CIE, 561-640 NTSD/CIE, 641-1200 NT/CIE, 1201-2000 SMALL/CIE, "
            "2001-4640 NONE+l2_store_hints=T+static_shape=T/CIE, 4641+ SMALL/CIE"
        ),
        5: _table(
            "1-640 SMALL/CI, 641-720 SMALL_LA/CI, 721-1280 SMALL_V4/CI, 1281-5040 SN/CI, 5041-15200 NONE+"
            "l2_store_hints=T/CI, 15201+ SMALL/CI"
        ),
        6: _table(
            "1-640 SMALL/CI, 641-720 SMALL_LA/CI, 721-1280 SMALL_V4/CI, 1281-5040 SN/CI, 5041-15200 NONE+"
            "l2_store_hints=T/CI, 15201+ SMALL/CI"
        ),
        7: _table(
            "1-640 SMALL/CI, 641-720 SMALL_LA/CI, 721-1280 SMALL_V4/CI, 1281-5040 SN/CI, 5041-15200 NONE+"
            "l2_store_hints=T/CI, 15201+ SMALL/CI"
        ),
        8: _table(
            "1-640 SMALL/G0, 641-720 SMALL_LA/G0, 721-1280 SMALL_V4/CIE, 1281-5040 SN/CIE, 5041-15200 NONE+"
            "l2_store_hints=T/CIE, 15201+ SMALL/CIE"
        ),
    },
}
SEPARATE_BY_H = {
    "sm_100": {
        3: {
            80: _table(
                "1201-1440 MIDT+token_chain_group=1/CIES, 5761-6080 MIDT+token_chain_group=1/CIE, "
                "7681-12800 SMALL+token_chain_group=1+l2_prefetch_ahead=0+input_staging=smem/CIES, "
                "12801-13440 MIDT+token_chain_group=1/CIES, 26881-30720 MIDT+token_chain_group=1/CIES"
            ),
            40: _table(
                "1441-2560 MIDT+token_chain_group=4/CIE, 17281-20480 MIDT+codegen_options=his+"
                "token_chain_group=1+l2_prefetch_ahead=148/CIES"
            ),
            20: _table(
                "1441-1600 SMALL/CIES, 6081-7680 SMALL+token_chain_group=1+input_staging=smem/CIES, "
                "7681-20480 MIDT+codegen_options=his+token_chain_group=1+l2_prefetch_ahead=148/CIES"
            ),
            10: _table(
                "1281-1320 MIDT/CIES, 1321-1360 SMALL/CIES, 1361-1440 SMALL+token_chain_group=4+"
                "l2_prefetch_ahead=0+input_staging=smem/CIES, 6081+ MIDT+token_chain_group=1/CIES"
            ),
        },
        4: {
            80: _table(
                "1201-1760 MIDT/CIE, 1761-2080 MIDT+token_chain_group=4/CIES, 2081-2560 MIDT+"
                "token_chain_group=4/CIE, 4481-15360 MIDT+token_chain_group=4/CIES"
            ),
            40: _table(
                "1201-2560 MIDT+token_chain_group=4/CIE, 3841-4480 SMALL+token_chain_group=4+"
                "l2_prefetch_ahead=0+input_staging=smem/CIES, 5121-5760 MIDT+token_chain_group=4/CIES"
            ),
            20: _table(
                "5761-7680 MID/CIES, 7681-8959 TEF/CIE, 8960-10240 SMALL/CIE, 10241-12799 NONE+"
                "l2_store_hints=T+conv_state_store_hint=none+static_shape=T/CIES, 12800-12800 SMALL_LA/CIES"
            ),
            10: _table(
                "2561-4160 SMALL+token_chain_group=4+l2_prefetch_ahead=0+input_staging=smem/CIES, "
                "4161-4320 MIDT/CIE, 4321-15360 SMALL+token_chain_group=4+l2_prefetch_ahead=0+"
                "input_staging=smem/CIES"
            ),
        },
        5: {
            80: _table(
                "1761-1840 MIDT/CIES, 2561-5760 MID/CIES, 5761-6240 MID+codegen_options=his/CIES, "
                "10241-12160 MID/CIES"
            ),
            40: _table("1241-1280 MIDT/CIES, 5121-6080 MID/CIES"),
            10: _table(
                "2561-2880 MID+codegen_options=his/CIES, 6081-12160 SMALL+token_chain_group=4+"
                "l2_prefetch_ahead=0+input_staging=smem/CIES"
            ),
        },
        7: {
            80: _table(
                "2241-2560 SN+codegen_options=hius+token_chain_group=1+l2_prefetch_ahead=0+"
                "taps_before_pdl_wait=T/CIES"
            ),
        },
    },
    "sm_103": {
        3: {
            80: _table("1761-1920 SMALL_LA/CIE, 3841-4320 SMALL/CIE"),
            20: _table(
                "1121-1200 NONE+l2_store_hints=T+static_shape=T/CIE, 1761-3200 SMALL_LA+"
                "token_chain_group=1/CIE"
            ),
            10: _table(
                "1121-1280 SMALL_LA+token_chain_group=1/CIE, 1761-2560 NONE+l2_store_hints=T+"
                "static_shape=T/CIE, 3361-3520 NONE+l2_store_hints=T+l2_prefetch_ahead=296+static_shape=T+"
                "taps_before_pdl_wait=T/CIE, 3521-4320 NONE+l2_store_hints=T+l2_prefetch_ahead=296+"
                "static_shape=T/CIE"
            ),
        },
    },
}
FUSED_ITEMS = {
    "sm_100": {
        1: ((1, OPEN),),
        2: ((1, OPEN),),
        3: ((1, 1200),),
        4: ((1, 1200), (15361, OPEN)),
        5: ((1, 1200), (12161, OPEN)),
        6: ((1, OPEN),),
        7: ((1, 2240), (2881, OPEN)),
        8: ((1, OPEN),),
    },
    "sm_103": {
        1: ((1, OPEN),),
        2: ((1, OPEN),),
        3: ((1, 1200), (1281, 1760), (4321, OPEN)),
        4: ((1, OPEN),),
        5: ((1, OPEN),),
        6: ((1, OPEN),),
        7: ((1, OPEN),),
        8: ((1, OPEN),),
    },
}
FUSED_ITEMS_BY_H = {
    "sm_100": {
        1: {
            80: _table("5121-10240 separate, 15361+ separate"),
        },
        3: {
            20: _table("601-640 separate, 1121-1200 separate, 1441-1600 fused"),
            10: _table("561-640 separate, 961-1200 separate, 1281-1360 fused"),
        },
        4: {
            80: _table("1201-1760 fused"),
            40: _table("12801-15360 fused"),
            20: _table("1121-1200 separate, 6401-15360 fused"),
            10: _table("961+ separate"),
        },
        5: {
            80: _table("1281-1760 fused, 2001-2080 fused"),
            40: _table(
                "1201-1240 fused, 1281-1600 fused, 5121-8000 fused, 10241-12160 fused"
            ),
            20: _table("1121-1200 separate, 6081-12160 fused"),
            10: _table("1041+ separate"),
        },
        7: {
            80: _table("2561-2880 fused"),
            20: _table("1761-2240 separate, 2561-2880 fused"),
            10: _table("1921-3200 separate"),
        },
    },
    "sm_103": {
        3: {
            80: _table("4321-7040 separate"),
            40: _table("1761-1920 fused, 3521-4320 fused"),
            20: _table("581-640 separate, 961-1200 separate, 3201-4320 fused"),
            10: _table("561-640 separate, 1041-1200 separate, 2561-3360 fused"),
        },
    },
}
KNOBS = {
    "sm_100": {
        1: _table(
            "1-320 NMsc+v_conv_32_lanes=F, 321-1120 NMsc+kq_conv_unmasked_full_window=T+first_item_early=F+"
            "conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_tap_major=2+v_addr=warp_uniform, 1121-1280 NMsc+"
            "first_item_early=F+conv_defer_wrap=T+k_ring_addr_per_store=T+math_single_item=T+v_addr=solve+"
            "v_weights_wait_late=T, 1281-7680 NMsc+state_evict_first=waves+first_item_early=F+"
            "v_conv_unmasked_store=F, 7681+ NMsc+state_evict_first=waves+first_item_early=F+conv_defer_wrap=T+"
            "k_ring_addr_per_store=T+math_single_item=T+v_addr=solve+v_weights_wait_late=T"
        ),
        2: _table(
            "1-160 NMsc+v_conv_32_lanes=F, 161-640 NMsc+first_item_early=F, 641+ NMsc+"
            "kq_conv_unmasked_full_window=F+state_evict_first=waves+first_item_early=F"
        ),
        3: _table(
            "1-200 NMsc+kq_conv_unmasked_full_window=T+first_item_early=F+conv_defer_wrap=T+"
            "k_ring_addr_per_store=T+v_addr=solve, 201-520 NMsc+kq_conv_unmasked_full_window=T+conv_defer_wrap=T+"
            "first_item_early=F+k_ring_addr_per_store=T+v_addr=solve, 521-720 NMsc+"
            "kq_conv_unmasked_full_window=T+first_item_early=F+conv_defer_wrap=T+conv_row_mask=T+"
            "k_ring_addr_per_store=T+math_single_item=T+v_addr=warp_uniform, 721-960 NMsc+"
            "kq_conv_unmasked_full_window=T+conv_defer_wrap=T+conv_row_mask=T+first_item_early=F+"
            "k_ring_addr_per_store=T+math_single_item=T+v_addr=warp_uniform, 961-1200 Nc+"
            "kq_conv_unmasked_full_window=T+next_item_tap_l2_prefetch=F+conv_defer_wrap=T+"
            "gate_tables_on_math_warp=T+k_ring_addr_per_store=T+kq_conv_tap_major=2+v_addr=warp_uniform, 1201+"
            " NMc+kq_conv_unmasked_full_window=T+next_item_tap_l2_prefetch=F+conv_defer_wrap=T+"
            "k_ring_addr_per_store=T+kq_conv_tap_major=2+v_addr=warp_uniform"
        ),
        4: _table(
            "1-560 NM+k_ring_store_after_inverse=T+conv_weight_lane_offset=T, 561-640 Gs+"
            "k_ring_store_after_inverse=T+unified_history_staging=F+checkpoint_split=T+conv_defer_wrap=T+"
            "v_conv_32_lanes=T, 641-1120 Nsc+kq_conv_pingpong=F+kq_conv_unroll=T+unified_history_staging=F+"
            "v_conv_32_lanes=F, 1121-4080 Gs+k_ring_store_after_inverse=T+unified_history_staging=F+"
            "conv_row_mask=T+k_ring_addr_per_store=T+kq_conv_tap_major=2+kq_conv_unmasked_full_window=F+"
            "math_single_item=T+v_addr=solve, 4081-8960 Nsc+kq_conv_pingpong=F+kq_conv_unroll=T+"
            "unified_history_staging=F+v_conv_32_lanes=F+conv_defer_wrap=T+conv_row_mask=T+"
            "gate_tables_on_math_warp=T+k_ring_addr_per_store=T+kq_conv_tap_major=2+v_addr=warp_uniform, 8961+"
            " NMsc+unified_history_staging=F+v_conv_32_lanes=F+conv_defer_wrap=T+conv_row_mask=T+"
            "k_ring_addr_per_store=T+kq_conv_tap_major=2+v_addr=warp_uniform"
        ),
        5: _table(
            "1-160 NM+first_item_early=F+conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=solve, 161-240 NM+"
            "k_ring_store_after_inverse=T+conv_weight_lane_offset=T+conv_defer_wrap=T+first_item_early=F+"
            "k_ring_addr_per_store=T+v_addr=solve, 241-560 Nsc+kq_conv_pingpong=F+kq_conv_unroll=T+"
            "unified_history_staging=F+v_conv_32_lanes=F+conv_defer_wrap=T+k_ring_addr_per_store=T+"
            "math_single_item=T+v_addr=warp_uniform, 561-580 Nsc, 581-680 Gs+k_ring_store_after_inverse=T+"
            "unified_history_staging=F+v_weights_wait_late=T+checkpoint_split=T+conv_defer_wrap=T+"
            "k_ring_addr_per_store=T+kq_conv_tap_major=2+next_item_tap_l2_prefetch=T+v_addr=warp_uniform, "
            "681-720 NMsc+state_evict_first=waves+kq_conv_pingpong=F+kq_conv_unroll=T+"
            "next_item_tap_l2_prefetch=F, 721-960 Nsc+kq_conv_pingpong=F+kq_conv_unroll=T+"
            "unified_history_staging=F+v_conv_32_lanes=F+conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=solve, "
            "961-1180 Nc+next_item_tap_l2_prefetch=T+conv_defer_wrap=T+inverse_branchless_select=T+"
            "k_ring_addr_per_store=T+kq_conv_pingpong=F+kq_conv_unroll=T+unified_history_staging=F+v_addr=solve+"
            "v_conv_32_lanes=F, 1181-1260 Nsc+kq_conv_pingpong=F+unified_history_staging=F+v_conv_32_lanes=F+"
            "conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_unroll=T+next_item_tap_l2_prefetch=F+"
            "v_addr=solve, 1261-1880 Nsc+kq_conv_pingpong=F+kq_conv_unroll=T+next_item_tap_l2_prefetch=F+"
            "unified_history_staging=F+v_conv_32_lanes=F+conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=solve, "
            "1881-3600 Nsc+kq_conv_pingpong=F+unified_history_staging=F+v_conv_32_lanes=F+conv_defer_wrap=T+"
            "k_ring_addr_per_store=T+kq_conv_unroll=T+next_item_tap_l2_prefetch=F+v_addr=solve, 3601-6080 Nsc+"
            "kq_conv_pingpong=F+kq_conv_unroll=T+unified_history_staging=F+v_conv_32_lanes=F+conv_defer_wrap=T+"
            "k_ring_addr_per_store=T+v_addr=solve, 6081-8000 Gsc+k_ring_store_after_inverse=T+kq_conv_pingpong=F+"
            "kq_conv_unroll=T+unified_history_staging=F+v_conv_32_lanes=F+conv_defer_wrap=T+"
            "k_ring_addr_per_store=T+prewait_history_max_waves=0+v_addr=solve, 8001-8960 Nsc+kq_conv_pingpong=F+"
            "kq_conv_unroll=T+unified_history_staging=F+v_conv_32_lanes=F+conv_defer_wrap=T+"
            "k_ring_addr_per_store=T+v_addr=solve, 8961+ Gsc+k_ring_store_after_inverse=T+kq_conv_pingpong=F+"
            "kq_conv_unroll=T+unified_history_staging=F+v_conv_32_lanes=F+conv_defer_wrap=T+"
            "k_ring_addr_per_store=T+prewait_history_max_waves=0+v_addr=solve"
        ),
        6: _table(
            "1-160 Nsc+kq_conv_pingpong=F+v_weights_wait_late=T+conv_defer_wrap=T+gate_tables_on_math_warp=T+"
            "k_ring_addr_per_store=T+kq_conv_unroll=T+next_item_tap_l2_prefetch=F+state_evict_first=waves+"
            "v_addr=solve, 161-220 NMsc+state_evict_first=waves+kq_conv_pingpong=F+kq_conv_unroll=T+"
            "next_item_tap_l2_prefetch=F+conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=solve, 221-360 Nsc+"
            "kq_conv_pingpong=F+conv_defer_wrap=T+gate_tables_on_math_warp=T+k_ring_addr_per_store=T+"
            "kq_conv_unroll=T+next_item_tap_l2_prefetch=F+state_evict_first=waves+v_addr=solve, 361-400 NMsc+"
            "state_evict_first=waves+kq_conv_pingpong=F+kq_conv_unroll=T+next_item_tap_l2_prefetch=F+"
            "conv_defer_wrap=T+gate_tables_on_math_warp=F+kq_conv_rolled_partial=T+math_single_item=T, "
            "401-560 Nsc+kq_conv_pingpong=F+conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_tap_major=2+"
            "math_single_item=T+v_addr=warp_uniform, 561-640 Gs+k_ring_store_after_inverse=T+kq_conv_pingpong=F+"
            "unified_history_staging=F+v_weights_wait_late=T+checkpoint_split=T+conv_defer_wrap=T+"
            "k_ring_addr_per_store=T+math_single_item=T+next_item_tap_l2_prefetch=T+v_addr=warp_uniform+"
            "v_conv_32_lanes=T, 641-5120 NMsc+state_evict_first=waves+kq_conv_pingpong=F+kq_conv_unroll=T+"
            "next_item_tap_l2_prefetch=F+conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=solve, 5121-8960 Nsc+"
            "kq_conv_pingpong=F+unified_history_staging=F+conv_defer_wrap=T+k_ring_addr_per_store=T+"
            "kq_conv_unroll=T+v_addr=solve, 8961+ Nsc+k_ring_store_after_inverse=T+kq_conv_pingpong=F+"
            "unified_history_staging=F+conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_unroll=T+v_addr=solve"
        ),
        7: _table(
            "1-40 Nsc+kq_conv_unroll=T+k_ring_addr_per_store=T+v_addr=solve+conv_defer_wrap=T+math_single_item=T+"
            "v_weights_wait_late=T, 41-160 Nc+conv_defer_wrap=T+inverse_branchless_select=T+"
            "k_ring_addr_per_store=T+kq_conv_unroll=T+math_single_item=T+v_addr=solve+v_weights_wait_late=T, "
            "161-280 Nsc+kq_conv_pingpong=F+kq_conv_unroll=T+conv_defer_wrap=T+k_ring_addr_per_store=T+"
            "math_single_item=T+v_addr=solve, 281-400 Nc+kq_conv_unroll=T+unified_history_staging=F+"
            "v_conv_unmasked_store=T+conv_defer_wrap=T+k_ring_addr_per_store=T+math_single_item=T+"
            "v_addr=warp_uniform+inverse_branchless_select=T, 401-560 Nsc+kq_conv_unroll=T+conv_defer_wrap=T+"
            "k_ring_addr_per_store=T+math_single_item=T+v_addr=warp_uniform, 561-1040 Nc+kq_conv_unroll=T+"
            "ptxas_o2=T+unified_history_staging=F+v_conv_unmasked_store=F+conv_defer_wrap=T+"
            "k_ring_addr_per_store=T+kq_conv_rolled_partial=T+kq_conv_tap_major=2+math_single_item=T+"
            "v_addr=warp_uniform, 1041-1120 GK1sc+kq_conv_pingpong=F+kq_conv_unroll=T+"
            "next_item_tap_l2_prefetch=T+unified_history_staging=F+v_conv_32_lanes=T+conv_defer_wrap=T+"
            "k_ring_addr_per_store=T+kq_conv_rolled_partial=T+kq_conv_tap_major=2+math_single_item=T+"
            "prewait_history_max_waves=0+ptxas_o2=T+v_addr=warp_uniform+v_conv_unmasked_store=F, 1121-2400 GK1sc+"
            "kq_conv_pingpong=F+next_item_tap_l2_prefetch=F+conv_defer_wrap=T+k_ring_addr_per_store=T+"
            "kq_conv_tap_major=2+prewait_history_max_waves=0+v_addr=warp_uniform, 2401-2560 Nsc+"
            "k_ring_store_after_inverse=F+kq_conv_pingpong=F+kq_conv_unroll=T+unified_history_staging=F+"
            "v_conv_32_lanes=F, 2561-8960 Nsc+kq_conv_pingpong=F+kq_conv_unroll=T+unified_history_staging=F+"
            "v_conv_32_lanes=F+k_ring_addr_per_store=T+v_addr=warp_uniform+conv_defer_wrap=T+math_single_item=T+"
            "first_item_early=F+k_ring_store_after_inverse=F+kq_conv_rolled_partial=T, 8961+ Nsc+"
            "k_ring_store_after_inverse=F+kq_conv_pingpong=F+kq_conv_unroll=T+unified_history_staging=F+"
            "v_conv_32_lanes=F+k_ring_addr_per_store=T+v_addr=warp_uniform+conv_defer_wrap=T+first_item_early=F+"
            "kq_conv_rolled_partial=T"
        ),
        8: _table(
            "1-280 Nsc, 281-480 Nc+kq_conv_pingpong=F+kq_conv_unroll=T+k_ring_addr_per_store=T+v_addr=solve+"
            "conv_defer_wrap=T+math_single_item=T+unified_history_staging=T, 481-1160 Nsc+conv_defer_wrap=T, "
            "1161-2240 Gsc+v_conv_unmasked_store=F+conv_defer_wrap=T+k_ring_addr_per_store=T+"
            "next_item_tap_l2_prefetch=F+prewait_history_on_math_warp=T+state_evict_first=waves+"
            "unified_history_staging=T+v_addr=solve, 2241-2880 GK1sc+state_evict_first=waves+"
            "v_conv_unmasked_store=F+conv_defer_wrap=T+k_ring_addr_per_store=T+next_item_tap_l2_prefetch=F+"
            "unified_history_staging=T+v_addr=solve, 2881-8960 Nsc+v_conv_unmasked_store=F+conv_defer_wrap=T+"
            "k_ring_addr_per_store=T+next_item_tap_l2_prefetch=F+prewait_history_on_math_warp=T+"
            "state_evict_first=waves+unified_history_staging=T+v_addr=solve, 8961+ Nsc+"
            "k_ring_store_after_inverse=F+v_conv_unmasked_store=T+conv_defer_wrap=T"
        ),
    },
    "sm_103": {
        1: _table(
            "1-560 NMsc+first_item_early=F+v_conv_32_lanes=F, 561-960 NMsc, 961-1920 NMsc+"
            "kq_conv_unmasked_full_window=F+state_evict_first=waves+first_item_early=F, 1921+ NMsc+"
            "state_evict_first=waves+conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_tap_major=2+"
            "v_addr=warp_uniform"
        ),
        2: _table(
            "1-120 NMsc+first_item_early=F+v_conv_32_lanes=F, 121-200 NMsc+first_item_early=F, 201-240 NMsc+"
            "kq_conv_unmasked_full_window=T, 241-480 NMsc, 481+ NMsc+kq_conv_unmasked_full_window=F+"
            "state_evict_first=waves+first_item_early=F"
        ),
        3: _table(
            "1-1240 NMsc+kq_conv_unmasked_full_window=T+conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=solve, "
            "1241-2240 NMsc+kq_conv_unmasked_full_window=T+v_conv_unmasked_store=F+conv_defer_wrap=T+"
            "k_ring_addr_per_store=T+next_item_tap_l2_prefetch=F+v_addr=solve, 2241-5280 NMsc+"
            "kq_conv_unmasked_full_window=T+state_evict_first=waves+conv_defer_wrap=T+conv_row_mask=T+"
            "k_ring_addr_per_store=T+v_addr=solve, 5281+ NMsc+kq_conv_unmasked_full_window=T+conv_defer_wrap=T+"
            "k_ring_addr_per_store=T+v_addr=solve+v_weights_wait_late=T"
        ),
        4: _table(
            "1-280 NM, 281-360 Nsc+v_conv_32_lanes=F+conv_row_mask=T+k_ring_addr_per_store=T+kq_conv_tap_major=2+"
            "kq_conv_unmasked_full_window=F+math_single_item=T+v_addr=solve, 361-580 NMsc, 581-640 Gsc+"
            "state_evict_first=waves+unified_history_staging=F+v_conv_32_lanes=F+conv_row_mask=T+"
            "kq_conv_unmasked_full_window=F, 641-1080 Ns+unified_history_staging=F+conv_row_mask=T+"
            "kq_conv_unmasked_full_window=F, 1081-1120 Nsc+next_item_tap_l2_prefetch=F+conv_row_mask=T+"
            "first_item_early=F+kq_conv_unmasked_full_window=F+v_conv_32_lanes=F, 1121-5120 Gsc+"
            "state_evict_first=waves+unified_history_staging=F+v_conv_32_lanes=F, 5121-8960 NMsc+"
            "state_evict_first=waves+conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=warp_uniform, 8961+ Gsc+"
            "state_evict_first=waves+kq_conv_pingpong=F+gate_tables_on_math_warp=T+unified_history_staging=F+"
            "v_conv_32_lanes=F+conv_defer_wrap=T+first_item_early=F+k_ring_addr_per_store=T+v_addr=warp_uniform"
        ),
        5: _table(
            "1-60 GK1sc+v_conv_32_lanes=F+conv_defer_wrap=T+k_ring_addr_per_store=T+math_single_item=T+"
            "v_addr=solve, 61-280 N, 281-600 Nsc+conv_defer_wrap=T+k_ring_addr_per_store=T+math_single_item=T+"
            "v_addr=solve, 601-640 Gsc+state_evict_first=waves+kq_conv_pingpong=F+unified_history_staging=T+"
            "v_conv_32_lanes=F+checkpoint_split=T+conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=solve, "
            "641-760 Nsc+conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=solve, 761-1200 NMsc+"
            "next_item_tap_l2_prefetch=F+conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=warp_uniform+"
            "v_conv_32_lanes=F, 1201+ Gsc+state_evict_first=waves+kq_conv_pingpong=F+unified_history_staging=F+"
            "v_conv_32_lanes=F+conv_row_mask=T+k_ring_addr_per_store=T+kq_conv_tap_major=2+"
            "kq_conv_unmasked_full_window=F+math_single_item=T+v_addr=solve"
        ),
        6: _table(
            "1-10 Ns+kq_conv_pingpong=F, 11-80 N+kq_conv_pingpong=F, 81-400 Nc, 401-560 Nsc+kq_conv_pingpong=F+"
            "conv_defer_wrap=T+k_ring_addr_per_store=T+math_single_item=T+v_addr=solve, 561-840 Gsc+"
            "state_evict_first=waves+kq_conv_pingpong=F+unified_history_staging=F+v_conv_32_lanes=F+"
            "checkpoint_split=T+conv_defer_wrap=T+k_ring_addr_per_store=T+math_single_item=T+v_addr=solve, "
            "841-960 NMsc+kq_conv_unroll=T+next_item_tap_l2_prefetch=F+conv_defer_wrap=T+"
            "gate_tables_on_math_warp=F+k_ring_addr_per_store=T+v_addr=solve, 961-1040 NMsc+"
            "state_evict_first=waves+kq_conv_pingpong=F+kq_conv_unroll=T+next_item_tap_l2_prefetch=F+"
            "conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=solve, 1041-1200 NMsc+kq_conv_unroll=T+"
            "next_item_tap_l2_prefetch=F+conv_defer_wrap=T+k_ring_addr_per_store=T+math_refresh_tid=T+"
            "v_addr=solve, 1201-3200 NMsc+state_evict_first=waves+kq_conv_pingpong=F+kq_conv_unroll=T+"
            "next_item_tap_l2_prefetch=F+conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=solve, 3201-4320 Gsc+"
            "state_evict_first=waves+kq_conv_pingpong=F+unified_history_staging=F+v_conv_32_lanes=F+"
            "conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_tap_major=2+v_addr=warp_uniform, 4321+ NMsc+"
            "first_item_early=F+conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=solve"
        ),
        7: _table(
            "1-40 N+kq_conv_unroll=T+k_ring_addr_per_store=T+math_single_item=T+v_addr=solve, 41-560 Nc+"
            "kq_conv_unroll=T+conv_defer_wrap=T+math_single_item=T, 561-960 NMsc+kq_conv_pingpong=F+"
            "kq_conv_unroll=T+conv_defer_wrap=T+gate_tables_on_math_warp=F+k_ring_addr_per_store=T+"
            "kq_conv_rolled_partial=T+math_single_item=T+v_addr=warp_uniform, 961-1280 NMsc+kq_conv_unroll=T+"
            "next_item_tap_l2_prefetch=F, 1281-2560 NMsc+state_evict_first=waves+kq_conv_pingpong=F+"
            "kq_conv_unroll=F+next_item_tap_l2_prefetch=F+conv_defer_wrap=T+gate_tables_on_math_warp=F+"
            "k_ring_addr_per_store=T+kq_conv_rolled_partial=T+v_addr=warp_uniform, 2561-5760 NMsc+"
            "kq_conv_pingpong=F+kq_conv_unroll=T+conv_defer_wrap=T+gate_tables_on_math_warp=F+"
            "k_ring_addr_per_store=T+kq_conv_rolled_partial=T+v_addr=warp_uniform, 5761+ Nsc+kq_conv_unroll=T+"
            "unified_history_staging=F+conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_rolled_partial=T+"
            "kq_conv_tap_major=2+v_addr=warp_uniform"
        ),
        8: _table(
            "1-80 Nc+kq_conv_pingpong=F, 81-480 Nsc+kq_conv_unroll=T+ptxas_o2=T+conv_defer_wrap=T+"
            "k_ring_addr_per_store=T+math_single_item=T+v_addr=warp_uniform, 481-1160 Nsc, 1161-4320 Gsc+"
            "state_evict_first=waves+checkpoint_split=T+conv_defer_wrap=T+next_item_tap_l2_prefetch=F+"
            "unified_history_staging=T, 4321-7680 Nsc+u_pad_constant_copy=F, 7681+ Nsc+first_item_early=F"
        ),
    },
}
KNOBS_BY_H = {
    "sm_100": {
        1: {
            80: _table(
                "241-320 NMsc+kq_conv_unmasked_full_window=T+first_item_early=F, 1041-1120 NMsc, "
                "1281-1680 NMsc+first_item_early=F, 1681-2320 NMsc"
            ),
            40: _table(
                "961-1120 NMsc+first_item_early=F+conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=solve, "
                "3841-7680 NMsc+state_evict_first=waves+first_item_early=F+conv_defer_wrap=T+"
                "k_ring_addr_per_store=T+math_single_item=T+v_addr=warp_uniform+v_weights_wait_late=T"
            ),
            20: _table(
                "321-580 NMsc+v_conv_32_lanes=F, 581-1600 NMsc+kq_conv_unmasked_full_window=F+"
                "state_evict_first=waves+first_item_early=F, 5761-7680 NMsc+state_evict_first=waves+"
                "first_item_early=F"
            ),
            10: _table(
                "281-320 NMsc+kq_conv_unmasked_full_window=T+first_item_early=F, 801-960 NMsc+"
                "kq_conv_unmasked_full_window=F+state_evict_first=waves+first_item_early=F, 961+ NMsc+"
                "state_evict_first=waves+first_item_early=F+v_conv_unmasked_store=F"
            ),
        },
        2: {
            80: _table(
                "81-160 NMsc+first_item_early=F+conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_tap_major=2+"
                "v_addr=warp_uniform, 10881-30720 Nsc+kq_conv_unmasked_full_window=T+state_evict_first=waves+"
                "first_item_early=F+next_item_tap_l2_prefetch=T+conv_defer_wrap=T+gate_tables_on_math_warp=T+"
                "k_ring_addr_per_store=T+math_single_item=T+v_addr=warp_uniform+v_weights_wait_late=T"
            ),
            40: _table(
                "121-160 NMsc+first_item_early=F+conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_tap_major=2+"
                "v_addr=warp_uniform, 521-600 NMsc+conv_defer_wrap=T+first_item_early=F+k_ring_addr_per_store=T+"
                "kq_conv_rolled_partial=T+kq_conv_tap_major=2+v_addr=warp_uniform, 601-640 NMsc+"
                "kq_conv_unmasked_full_window=F+state_evict_first=waves+first_item_early=F+conv_defer_wrap=T+"
                "k_ring_addr_per_store=T+math_single_item=T+v_addr=solve+v_weights_wait_late=T, 3201-4160 Nsc+"
                "kq_conv_unmasked_full_window=T+state_evict_first=waves+first_item_early=F+"
                "next_item_tap_l2_prefetch=F"
            ),
            20: _table(
                "161-220 NMsc+v_conv_32_lanes=T+conv_defer_wrap=T+first_item_early=F+k_ring_addr_per_store=T+"
                "kq_conv_rolled_partial=T+kq_conv_tap_major=2+v_addr=warp_uniform"
            ),
            10: _table(
                "1-40 NM+k_ring_store_after_inverse=T+conv_weight_lane_offset=T+v_weights_wait_late=T+"
                "conv_defer_wrap=T+first_item_early=F+k_ring_addr_per_store=T+kq_conv_rolled_partial=T+"
                "kq_conv_tap_major=2+v_addr=warp_uniform+v_conv_32_lanes=T, 161-280 NMsc+"
                "kq_conv_unmasked_full_window=T+conv_defer_wrap=T+first_item_early=F+k_ring_addr_per_store=T+"
                "kq_conv_rolled_partial=T+kq_conv_tap_major=2+v_addr=warp_uniform, 561-640 NMsc+"
                "kq_conv_unmasked_full_window=F+state_evict_first=waves+first_item_early=F+conv_row_mask=T"
            ),
        },
        3: {
            80: _table(
                "1-80 GK1sc+conv_engine=registers, 201-240 NMsc+kq_conv_unmasked_full_window=T+"
                "first_item_early=F, 481-800 NMsc+kq_conv_unmasked_full_window=T+first_item_early=F+"
                "conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_tap_major=2+math_single_item=T+"
                "v_addr=warp_uniform, 1121-1240 GK1sc+kq_conv_unmasked_full_window=T+first_item_early=F+"
                "gate_tables_on_math_warp=T+conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_tap_major=2+"
                "next_item_tap_l2_prefetch=F+v_addr=warp_uniform+v_weights_wait_late=T"
            ),
            40: _table(
                "521-720 NMsc+kq_conv_unmasked_full_window=T+conv_defer_wrap=T+first_item_early=F+"
                "k_ring_addr_per_store=T+kq_conv_pingpong=T+v_addr=solve, 1201-1240 Nc+"
                "kq_conv_unmasked_full_window=T+next_item_tap_l2_prefetch=F"
            ),
            20: _table(
                "121-200 NMsc+kq_conv_unmasked_full_window=F+conv_row_mask=T+first_item_early=F+"
                "k_ring_addr_per_store=T+kq_conv_pingpong=T+kq_conv_tap_major=2+math_single_item=T+"
                "v_addr=warp_uniform, 541-580 NMsc+kq_conv_unmasked_full_window=F+conv_row_mask=T+"
                "first_item_early=F+k_ring_addr_per_store=T+kq_conv_pingpong=T+kq_conv_tap_major=2+"
                "math_single_item=T+v_addr=warp_uniform, 581-620 Gs+k_ring_store_after_inverse=T+"
                "unified_history_staging=F+v_conv_32_lanes=T+checkpoint_split=T+conv_defer_wrap=T+"
                "k_ring_addr_per_store=T+v_addr=warp_uniform, 621-800 NMsc+kq_conv_unmasked_full_window=T+"
                "state_evict_first=always+first_item_early=F+conv_defer_wrap=T+k_ring_addr_per_store=T+"
                "kq_conv_tap_major=2+next_item_tap_l2_prefetch=F+v_addr=warp_uniform+v_weights_wait_late=T"
            ),
            10: _table(
                "101-200 NMsc+kq_conv_unmasked_full_window=T+first_item_early=F+k_ring_addr_per_store=T+"
                "v_addr=solve, 321-520 NMsc+kq_conv_unmasked_full_window=T+first_item_early=F+"
                "k_ring_addr_per_store=T+v_addr=solve"
            ),
        },
        4: {
            80: _table(
                "1-160 NM+first_item_early=F, 241-560 NMsc+conv_defer_wrap=T+k_ring_addr_per_store=T+"
                "kq_conv_tap_major=2+v_addr=warp_uniform, 14081-30720 Nsc+unified_history_staging=F+"
                "v_conv_32_lanes=T+conv_defer_wrap=T+gate_tables_on_math_warp=T+k_ring_addr_per_store=T+"
                "kq_conv_tap_major=2+v_addr=warp_uniform, 30721+ NMsc+kq_conv_pingpong=T+conv_defer_wrap=T+"
                "k_ring_addr_per_store=T+kq_conv_tap_major=2+unified_history_staging=F+v_addr=warp_uniform"
            ),
            40: _table(
                "361-480 NMsc+k_ring_addr_per_store=T+prewait_history_on_math_warp=T+v_addr=warp_uniform, "
                "481-560 NMsc+prewait_history_on_math_warp=T+k_ring_addr_per_store=T+v_addr=warp_uniform, "
                "561-680 Gsc+kq_conv_pingpong=T+unified_history_staging=F+v_conv_32_lanes=F+checkpoint_split=T+"
                "conv_defer_wrap=T, 681-760 Nsc+kq_conv_pingpong=T+unified_history_staging=F+v_conv_32_lanes=F+"
                "checkpoint_split=T+conv_defer_wrap=T, 1121-1160 Nsc+kq_conv_pingpong=F+kq_conv_unroll=T+"
                "unified_history_staging=F+v_conv_32_lanes=F+conv_defer_wrap=T+first_item_early=F+"
                "gate_tables_on_math_warp=T+k_ring_addr_per_store=T+v_addr=solve, 12801-14080 Nsc+"
                "unified_history_staging=F+v_conv_32_lanes=F+conv_defer_wrap=T+first_item_early=F+"
                "gate_tables_on_math_warp=T+k_ring_addr_per_store=T+v_addr=solve, 14081-17920 Nsc+"
                "kq_conv_pingpong=F+kq_conv_unroll=T+unified_history_staging=F+v_conv_32_lanes=T+"
                "conv_defer_wrap=T+gate_tables_on_math_warp=T+k_ring_addr_per_store=T+v_addr=solve, 17921+ NMsc+"
                "kq_conv_pingpong=F+conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_unroll=T+"
                "unified_history_staging=F+v_addr=solve"
            ),
            20: _table(
                "521-580 Nsc+prewait_history_on_math_warp=T+conv_row_mask=T+first_item_early=F+"
                "k_ring_addr_per_store=T+kq_conv_unmasked_full_window=F+math_single_item=T+v_addr=solve+"
                "v_conv_32_lanes=F, 961-1140 Nsc+conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=solve+"
                "v_weights_wait_late=T"
            ),
            10: _table(
                "561-640 Gs+k_ring_store_after_inverse=T+unified_history_staging=F+conv_row_mask=T+"
                "kq_conv_unmasked_full_window=F+checkpoint_split=T+conv_defer_wrap=T+k_ring_addr_per_store=T+"
                "kq_conv_tap_major=2+v_addr=solve, 641-720 Gs+k_ring_store_after_inverse=T+"
                "unified_history_staging=F+checkpoint_split=T+conv_defer_wrap=T+conv_row_mask=T+"
                "k_ring_addr_per_store=T+kq_conv_tap_major=2+kq_conv_unmasked_full_window=F+v_addr=solve, "
                "1061-1120 Gs+k_ring_store_after_inverse=T+unified_history_staging=F"
            ),
        },
        5: {
            80: _table(
                "81-160 Nsc+kq_conv_pingpong=F+conv_defer_wrap=T+math_single_item=T, 241-320 NMsc+"
                "state_evict_first=waves+kq_conv_pingpong=F+kq_conv_unroll=T+next_item_tap_l2_prefetch=T+"
                "conv_defer_wrap=T+math_single_item=T, 321-480 Nsc+k_ring_addr_per_store=T+math_single_item=T+"
                "v_addr=warp_uniform, 481-560 Nc+k_ring_addr_per_store=T+math_single_item=T+"
                "v_addr=warp_uniform, 581-720 Nsc+k_ring_addr_per_store=T+math_single_item=T+"
                "v_addr=warp_uniform, 721-1200 Nc+next_item_tap_l2_prefetch=T+conv_defer_wrap=T+"
                "inverse_branchless_select=T+k_ring_addr_per_store=T+kq_conv_pingpong=F+kq_conv_unroll=T+"
                "unified_history_staging=F+v_addr=solve+v_conv_32_lanes=F, 25601+ Nsc+kq_conv_pingpong=F+"
                "kq_conv_unroll=T+unified_history_staging=F+v_conv_32_lanes=F+conv_defer_wrap=T+"
                "k_ring_addr_per_store=T+v_addr=solve"
            ),
            40: _table(
                "241-280 NM+k_ring_store_after_inverse=T+conv_weight_lane_offset=T+conv_defer_wrap=T+"
                "k_ring_addr_per_store=T+v_addr=warp_uniform, 561-580 Gs+k_ring_store_after_inverse=T+"
                "unified_history_staging=F, 761-960 Nc+next_item_tap_l2_prefetch=F, 1161-1180 Nsc+"
                "kq_conv_pingpong=F+unified_history_staging=F+v_conv_32_lanes=F, 14081-17920 Nsc+"
                "kq_conv_pingpong=F+kq_conv_unroll=T+unified_history_staging=F+v_conv_32_lanes=F+"
                "conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=solve"
            ),
            20: _table(
                "101-120 N+conv_defer_wrap=T+conv_weight_lane_offset=T+first_item_early=F+"
                "gate_tables_on_math_warp=T+k_ring_addr_per_store=T+k_ring_store_after_inverse=T+v_addr=solve, "
                "121-160 NM+k_ring_store_after_inverse=T+conv_weight_lane_offset=T+conv_defer_wrap=T+"
                "first_item_early=F+k_ring_addr_per_store=T+v_addr=solve, 201-240 Nsc+kq_conv_pingpong=F+"
                "kq_conv_unroll=T+unified_history_staging=F+v_conv_32_lanes=F+conv_defer_wrap=T+"
                "first_item_early=F+gate_tables_on_math_warp=T+k_ring_addr_per_store=T+v_addr=solve, "
                "501-560 Nsc+conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_pingpong=F+kq_conv_unroll=T+"
                "next_item_tap_l2_prefetch=F+unified_history_staging=T+v_addr=solve+v_conv_32_lanes=F, "
                "641-1120 Nsc+kq_conv_pingpong=F+kq_conv_unroll=T+unified_history_staging=T+v_conv_32_lanes=F+"
                "conv_defer_wrap=T+k_ring_addr_per_store=T+next_item_tap_l2_prefetch=F+v_addr=solve"
            ),
            10: _table(
                "81-100 NM+k_ring_store_after_inverse=T+conv_weight_lane_offset=T+conv_defer_wrap=T+"
                "first_item_early=F+k_ring_addr_per_store=T+kq_conv_tap_major=2+v_addr=warp_uniform, "
                "151-240 Nsc+kq_conv_pingpong=F+kq_conv_unroll=T+unified_history_staging=F+v_conv_32_lanes=F+"
                "conv_defer_wrap=T, 321-480 NMsc+state_evict_first=waves+kq_conv_pingpong=F+kq_conv_unroll=T+"
                "next_item_tap_l2_prefetch=F, 561-640 Gs+k_ring_store_after_inverse=T+kq_conv_pingpong=F+"
                "unified_history_staging=T+checkpoint_split=T+conv_defer_wrap=T+k_ring_addr_per_store=T+"
                "kq_conv_tap_major=2+math_single_item=T+v_addr=warp_uniform, 641-680 NMsc+"
                "state_evict_first=waves+kq_conv_pingpong=F+kq_conv_unroll=T+next_item_tap_l2_prefetch=F+"
                "k_ring_addr_per_store=T+v_addr=solve"
            ),
        },
        6: {
            80: _table(
                "221-360 NMsc+state_evict_first=waves+kq_conv_pingpong=F+kq_conv_unroll=T+"
                "next_item_tap_l2_prefetch=F+conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=warp_uniform, "
                "561-5120 Nsc+kq_conv_pingpong=F+unified_history_staging=F+conv_defer_wrap=T+"
                "k_ring_addr_per_store=T+k_ring_store_after_inverse=F+v_addr=solve, 5121-8960 Nsc+"
                "k_ring_store_after_inverse=F+kq_conv_pingpong=F+unified_history_staging=F+conv_defer_wrap=T+"
                "k_ring_addr_per_store=T+v_addr=solve, 25601-28160 Gsc+kq_conv_pingpong=F+"
                "unified_history_staging=F+v_conv_32_lanes=T+conv_defer_wrap=T+k_ring_addr_per_store=T+"
                "k_ring_store_after_inverse=F+prewait_history_max_waves=0+v_addr=solve"
            ),
            40: _table(
                "161-220 Nsc+kq_conv_pingpong=F+conv_defer_wrap=T+math_single_item=T, 361-400 Nsc+"
                "conv_defer_wrap=T+kq_conv_rolled_partial=T+math_single_item=T, 641-720 Gs+"
                "k_ring_store_after_inverse=T+kq_conv_pingpong=F+unified_history_staging=F+checkpoint_split=T+"
                "conv_defer_wrap=T+next_item_tap_l2_prefetch=T, 721-840 Nsc+kq_conv_pingpong=F+"
                "unified_history_staging=F+conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_unroll=T+"
                "v_addr=solve, 4481-5120 Nsc+kq_conv_pingpong=F+unified_history_staging=F+conv_defer_wrap=T+"
                "k_ring_addr_per_store=T+kq_conv_unroll=T+v_addr=solve"
            ),
            20: _table(
                "1-140 NMsc+v_weights_wait_late=T+conv_defer_wrap=T+first_item_early=F+k_ring_addr_per_store=T+"
                "kq_conv_pingpong=F+kq_conv_unroll=T+next_item_tap_l2_prefetch=F+state_evict_first=waves+"
                "v_addr=warp_uniform, 141-160 NMsc+state_evict_first=waves+kq_conv_pingpong=F+kq_conv_unroll=T+"
                "next_item_tap_l2_prefetch=F+conv_defer_wrap=T+first_item_early=F+k_ring_addr_per_store=T+"
                "v_addr=warp_uniform, 361-580 Nsc+kq_conv_pingpong=F+conv_defer_wrap=T+first_item_early=F+"
                "gate_tables_on_math_warp=T+k_ring_addr_per_store=T+kq_conv_unroll=T+"
                "next_item_tap_l2_prefetch=F+state_evict_first=waves+v_addr=warp_uniform"
            ),
            10: _table(
                "1-20 NMsc+v_weights_wait_late=T+conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=solve, "
                "21-140 NM+first_item_early=F+conv_defer_wrap=T+conv_row_mask=T+conv_weight_lane_offset=T+"
                "inverse_branchless_select=T+k_ring_addr_per_store=T+k_ring_store_after_inverse=T+"
                "kq_conv_pingpong=F+kq_conv_unroll=T+next_item_tap_l2_prefetch=F+state_evict_first=waves+"
                "u_pad_constant_copy=T+v_addr=solve+v_conv_32_lanes=T+v_conv_unmasked_store=T, 141-150 NMsc+"
                "state_evict_first=waves+kq_conv_pingpong=F+kq_conv_unroll=T+next_item_tap_l2_prefetch=F+"
                "conv_defer_wrap=T+conv_row_mask=T+first_item_early=F+k_ring_addr_per_store=T+v_addr=solve, "
                "151-320 Nsc+conv_defer_wrap=T+conv_row_mask=T+first_item_early=F+gate_tables_on_math_warp=T+"
                "k_ring_addr_per_store=T+kq_conv_pingpong=F+kq_conv_unroll=T+next_item_tap_l2_prefetch=F+"
                "state_evict_first=waves+v_addr=solve, 321-480 NMsc+state_evict_first=waves+kq_conv_pingpong=F+"
                "kq_conv_unroll=T+next_item_tap_l2_prefetch=F+conv_defer_wrap=T+gate_tables_on_math_warp=F+"
                "k_ring_addr_per_store=T+kq_conv_rolled_partial=T+v_addr=warp_uniform, 5121+ NMsc+"
                "state_evict_first=waves+kq_conv_pingpong=F+kq_conv_unroll=T+next_item_tap_l2_prefetch=F"
            ),
        },
        7: {
            80: _table(
                "1-40 Nc, 241-560 Nc+kq_conv_unroll=T+unified_history_staging=F+v_conv_unmasked_store=T+"
                "conv_defer_wrap=T+k_ring_addr_per_store=T+math_single_item=T+v_addr=solve+"
                "inverse_branchless_select=T+kq_conv_pingpong=F+kq_conv_tap_major=2+next_item_tap_l2_prefetch=F+"
                "state_evict_first=always, 2001-2400 Nsc+kq_conv_pingpong=F+kq_conv_unroll=T+"
                "next_item_tap_l2_prefetch=F+k_ring_addr_per_store=T+v_addr=solve+conv_defer_wrap=T+"
                "kq_conv_tap_major=2+state_evict_first=always, 2561-8960 Nsc+k_ring_store_after_inverse=F+"
                "kq_conv_pingpong=F+kq_conv_unroll=T+unified_history_staging=F+v_conv_32_lanes=F+"
                "k_ring_addr_per_store=T+v_addr=warp_uniform+conv_defer_wrap=T+first_item_early=F+"
                "kq_conv_rolled_partial=T"
            ),
            40: _table(
                "1-40 Nc+conv_defer_wrap=T+math_single_item=T+v_weights_wait_late=T, 161-280 Nc+"
                "kq_conv_unroll=T+unified_history_staging=F+v_conv_unmasked_store=F+conv_defer_wrap=T+"
                "k_ring_addr_per_store=T+math_single_item=T+v_addr=solve+checkpoint_split=T+"
                "inverse_branchless_select=T+kq_conv_rolled_partial=T+v_weights_wait_late=T, 561-640 Gsc+"
                "kq_conv_unroll=T+v_conv_unmasked_store=F+checkpoint_split=T+conv_defer_wrap=T+"
                "k_ring_addr_per_store=T+kq_conv_rolled_partial=T+math_single_item=T+v_addr=solve+"
                "v_weights_wait_late=T, 801-840 Dsc+first_item_early=T+kq_conv_unroll=T+checkpoint_split=T+"
                "conv_defer_wrap=T+gate_params_with_logits=T+k_ring_addr_per_store=T+kq_conv_rolled_partial=T+"
                "state_evict_first=always+v_addr=warp_uniform, 841-880 Nc+kq_conv_pingpong=F+kq_conv_unroll=T+"
                "next_item_tap_l2_prefetch=T+conv_defer_wrap=T+k_ring_addr_per_store=T+math_single_item=T+"
                "v_addr=warp_uniform+checkpoint_split=T+inverse_branchless_select=T+kq_conv_rolled_partial=T+"
                "state_evict_first=always, 1001-1160 GK1sc+kq_conv_pingpong=F+kq_conv_unroll=T+"
                "next_item_tap_l2_prefetch=T+unified_history_staging=F+v_conv_32_lanes=F+conv_defer_wrap=T+"
                "first_item_early=F+k_ring_addr_per_store=T+k_ring_store_after_inverse=F+"
                "kq_conv_rolled_partial=T+prewait_history_max_waves=0+v_addr=warp_uniform, 1921-2400 Nsc+"
                "k_ring_store_after_inverse=F+kq_conv_pingpong=F+kq_conv_unroll=T+unified_history_staging=F+"
                "v_conv_32_lanes=F+k_ring_addr_per_store=T+v_addr=warp_uniform+conv_defer_wrap=T+"
                "first_item_early=F+kq_conv_rolled_partial=T, 5121-8960 Nsc+k_ring_store_after_inverse=F+"
                "kq_conv_pingpong=F+kq_conv_unroll=T+unified_history_staging=F+v_conv_32_lanes=F+"
                "k_ring_addr_per_store=T+v_addr=warp_uniform+conv_defer_wrap=T+first_item_early=F+"
                "kq_conv_rolled_partial=T"
            ),
            20: _table(
                "41-160 Nsc+kq_conv_pingpong=F+kq_conv_unroll=T+conv_defer_wrap=T+k_ring_addr_per_store=T+"
                "kq_conv_rolled_partial=T+math_single_item=T+v_addr=solve, 341-400 Nsc+kq_conv_pingpong=F+"
                "kq_conv_unroll=T+conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_rolled_partial=T+"
                "math_single_item=T+v_addr=solve, 561-580 Nc+kq_conv_unroll=T+v_conv_unmasked_store=T+"
                "conv_defer_wrap=T+k_ring_addr_per_store=T+math_single_item=T+v_addr=solve+"
                "inverse_branchless_select=T+kq_conv_pingpong=F+kq_conv_rolled_partial=T, 1041-1120 Nc+"
                "kq_conv_unroll=T+ptxas_o2=T+unified_history_staging=F+v_conv_unmasked_store=F, 1441-1760 Nsc+"
                "kq_conv_pingpong=F+kq_conv_unroll=T+unified_history_staging=F+v_conv_32_lanes=T+"
                "k_ring_addr_per_store=T+v_addr=warp_uniform+conv_defer_wrap=T+kq_conv_rolled_partial=T+"
                "math_single_item=T, 2241-2560 Nsc+kq_conv_pingpong=F+kq_conv_unroll=T+"
                "unified_history_staging=F+v_conv_32_lanes=F"
            ),
            10: _table(
                "41-80 Nsc+kq_conv_unroll=T+conv_defer_wrap=T+k_ring_addr_per_store=T+math_single_item=T+"
                "v_addr=warp_uniform+kq_conv_pingpong=F+kq_conv_rolled_partial=T, 81-290 Nsc+kq_conv_pingpong=F+"
                "kq_conv_unroll=T+k_ring_addr_per_store=T+v_addr=warp_uniform+conv_defer_wrap=T+"
                "kq_conv_rolled_partial=T+math_single_item=T, 321-400 Nsc+kq_conv_pingpong=F+kq_conv_unroll=T+"
                "k_ring_addr_per_store=T+v_addr=warp_uniform+conv_defer_wrap=T+math_single_item=T, 401-560 Nc+"
                "kq_conv_unroll=T+v_conv_unmasked_store=T+conv_defer_wrap=T+k_ring_addr_per_store=T+"
                "math_single_item=T+v_addr=warp_uniform+inverse_branchless_select=T+kq_conv_pingpong=F, "
                "721-800 Nsc+k_ring_addr_per_store=T+v_addr=warp_uniform+conv_defer_wrap=T+"
                "next_item_tap_l2_prefetch=F, 801-1120 GK1sc+kq_conv_pingpong=F+kq_conv_unroll=T+ptxas_o2=T+"
                "unified_history_staging=F+v_conv_32_lanes=T+conv_defer_wrap=T+k_ring_addr_per_store=T+"
                "v_addr=solve, 2401-2560 GK1sc+kq_conv_pingpong=F+next_item_tap_l2_prefetch=F, 8961+ Nsc+"
                "kq_conv_pingpong=F+kq_conv_unroll=T+ptxas_o2=T+unified_history_staging=F+v_conv_32_lanes=F"
            ),
        },
        8: {
            80: _table(
                "241-280 Nc+kq_conv_pingpong=F+kq_conv_unroll=T, 1041-1120 Ns+k_ring_store_after_inverse=T+"
                "kq_conv_unroll=T+conv_defer_wrap=T+conv_weight_lane_offset=T+k_ring_addr_per_store=T+"
                "next_item_tap_l2_prefetch=F+u_pad_constant_copy=T+unified_history_staging=T+v_addr=solve+"
                "v_conv_32_lanes=T+v_conv_unmasked_store=F+v_weights_wait_late=T, 1121-2560 Gsc+"
                "v_conv_unmasked_store=F+conv_defer_wrap=T+k_ring_addr_per_store=T+next_item_tap_l2_prefetch=F+"
                "unified_history_staging=T+v_addr=solve+v_weights_wait_late=T, 2561-2880 Nsc+"
                "v_conv_unmasked_store=F+conv_defer_wrap=T+k_ring_addr_per_store=T+next_item_tap_l2_prefetch=F+"
                "unified_history_staging=T+v_addr=solve+v_weights_wait_late=T, 35841+ Nsc+"
                "k_ring_store_after_inverse=F+conv_defer_wrap=T"
            ),
            40: _table(
                "481-560 Nc+kq_conv_pingpong=F+kq_conv_unroll=T+conv_defer_wrap=T+k_ring_addr_per_store=T+"
                "math_single_item=T+v_addr=warp_uniform, 561-640 Gsc+checkpoint_split=T+conv_defer_wrap=T+"
                "v_weights_wait_late=T, 961-1080 Ns+kq_conv_unroll=T+conv_defer_wrap=T+k_ring_addr_per_store=T+"
                "v_addr=solve, 2241-9280 Nsc+v_conv_unmasked_store=T+conv_defer_wrap=T"
            ),
            20: _table(
                "261-280 Nc+kq_conv_pingpong=F+kq_conv_unroll=T+conv_defer_wrap=T+k_ring_addr_per_store=T+"
                "math_single_item=T+v_addr=solve+kq_conv_rolled_partial=T+unified_history_staging=T, "
                "581-640 Gsc+checkpoint_split=T+conv_defer_wrap=T, 1121-2240 GK1sc+state_evict_first=waves+"
                "v_conv_unmasked_store=F+conv_defer_wrap=T+k_ring_addr_per_store=T+k_ring_store_after_inverse=F+"
                "kq_conv_rolled_partial=T+prewait_history_max_waves=0+unified_history_staging=T+v_addr=solve, "
                "4481-5760 Nsc+k_ring_store_after_inverse=F+v_conv_unmasked_store=F+conv_defer_wrap=T+"
                "k_ring_addr_per_store=T+kq_conv_rolled_partial=T+unified_history_staging=T+v_addr=solve"
            ),
            10: _table(
                "401-480 Nsc+checkpoint_split=T+conv_defer_wrap=T+k_ring_addr_per_store=T+"
                "next_item_tap_l2_prefetch=F+unified_history_staging=T+v_addr=solve, 1121-1200 Gsc+"
                "checkpoint_split=T+conv_defer_wrap=T+k_ring_addr_per_store=T+next_item_tap_l2_prefetch=F+"
                "unified_history_staging=T+v_addr=solve, 1201+ GK1sc+state_evict_first=waves+"
                "v_conv_unmasked_store=T+checkpoint_split=T+conv_defer_wrap=T+k_ring_addr_per_store=T+"
                "next_item_tap_l2_prefetch=F+unified_history_staging=T+v_addr=solve"
            ),
        },
    },
    "sm_103": {
        1: {
            80: _table(
                "961-2080 NMsc, 2561-20480 NMsc+state_evict_first=waves+first_item_early=F"
            ),
            40: _table("961-12800 NMsc+state_evict_first=waves+first_item_early=F"),
            20: _table(
                "181-240 NMsc, 241-280 NMsc+first_item_early=F, 301-640 NMsc+first_item_early=F, "
                "641-960 NMsc+kq_conv_unmasked_full_window=F+state_evict_first=waves+first_item_early=F"
            ),
            10: _table(
                "151-280 NMsc, 281-560 NMsc+first_item_early=F, 561-960 NMsc+kq_conv_unmasked_full_window=F+"
                "state_evict_first=waves+first_item_early=F"
            ),
        },
        2: {
            80: _table(
                "81-240 NMsc+first_item_early=F, 401-560 Nc, 10881+ NMsc+kq_conv_unmasked_full_window=F+"
                "k_ring_store_after_inverse=F+conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=warp_uniform"
            ),
            40: _table(
                "481-560 NMsc+first_item_early=F+v_conv_32_lanes=F, 561-600 NMsc"
            ),
            20: _table(
                "121-140 NMsc+first_item_early=F+v_conv_32_lanes=F, 141-240 NMsc, 401-460 NMsc+"
                "first_item_early=F, 461-480 NMsc+kq_conv_unmasked_full_window=F+state_evict_first=waves+"
                "first_item_early=F"
            ),
            10: _table(
                "151-200 NMsc+kq_conv_unmasked_full_window=T, 241-400 NMsc+kq_conv_unmasked_full_window=T+"
                "first_item_early=F, 401-480 NMsc+first_item_early=F+v_conv_32_lanes=F"
            ),
        },
        3: {
            80: _table(
                "1041-1120 Ns+kq_conv_unmasked_full_window=T+conv_defer_wrap=T+k_ring_addr_per_store=T+"
                "v_addr=solve+v_conv_32_lanes=T, 1441-1760 Gsc+kq_conv_unmasked_full_window=F+conv_row_mask=T+"
                "k_ring_addr_per_store=T+kq_conv_pingpong=T+kq_conv_tap_major=2+math_single_item=T+"
                "next_item_tap_l2_prefetch=F+v_addr=solve"
            ),
            40: _table(
                "3521-5280 NMsc+kq_conv_unmasked_full_window=T+conv_defer_wrap=T+k_ring_addr_per_store=T+"
                "v_addr=solve+v_weights_wait_late=T"
            ),
            20: _table(
                "561-580 NMsc+kq_conv_unmasked_full_window=F+first_item_early=F+conv_row_mask=T+"
                "k_ring_addr_per_store=T+kq_conv_pingpong=T+kq_conv_tap_major=2+math_single_item=T+"
                "v_addr=solve, 1241-1600 Gsc+kq_conv_unmasked_full_window=T+conv_defer_wrap=T+"
                "k_ring_addr_per_store=T+next_item_tap_l2_prefetch=F+v_addr=warp_uniform, 1601-1760 NMsc+"
                "kq_conv_unmasked_full_window=T+conv_defer_wrap=T+k_ring_addr_per_store=T+"
                "next_item_tap_l2_prefetch=F+v_addr=solve, 5281-7680 NMsc+kq_conv_unmasked_full_window=T+"
                "state_evict_first=waves+conv_defer_wrap=T+conv_row_mask=T+k_ring_addr_per_store=T+"
                "v_addr=solve"
            ),
            10: _table(
                "321-570 NMsc+kq_conv_unmasked_full_window=T+first_item_early=F, 3921-5280 NMsc+"
                "kq_conv_unmasked_full_window=T+checkpoint_split=T+conv_defer_wrap=T+k_ring_addr_per_store=T+"
                "v_addr=solve+v_weights_wait_late=T"
            ),
        },
        4: {
            80: _table(
                "1-160 NM+first_item_early=F, 241-360 NMsc+conv_defer_wrap=T+k_ring_addr_per_store=T+"
                "kq_conv_tap_major=2+v_addr=warp_uniform, 401-960 Nsc+ptxas_o2=T, 1081-1120 Ns+"
                "unified_history_staging=F+conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=solve, 1121-1280 Gs+"
                "ptxas_o2=T+unified_history_staging=F+conv_row_mask=T+k_ring_addr_per_store=T+"
                "kq_conv_tap_major=2+kq_conv_unmasked_full_window=F+math_single_item=T+v_addr=solve, "
                "1281-5120 Gsc+state_evict_first=waves+unified_history_staging=F+v_conv_32_lanes=F+"
                "conv_row_mask=T+kq_conv_unmasked_full_window=F, 8961+ NMsc+kq_conv_pingpong=T+"
                "conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_tap_major=2+v_addr=warp_uniform"
            ),
            40: _table(
                "281-360 NM, 561-600 Gsc+state_evict_first=waves+kq_conv_pingpong=F+unified_history_staging=F+"
                "v_conv_32_lanes=F+conv_row_mask=T+kq_conv_unmasked_full_window=F, 601-640 Ns+"
                "unified_history_staging=F+conv_row_mask=T+k_ring_addr_per_store=T+kq_conv_tap_major=2+"
                "kq_conv_unmasked_full_window=F+math_single_item=T+prewait_history_max_waves=2+v_addr=solve, "
                "681-960 Ns+next_item_tap_l2_prefetch=T+ptxas_o2=T+unified_history_staging=F+conv_defer_wrap=T+"
                "k_ring_addr_per_store=T+kq_conv_tap_major=2+v_addr=warp_uniform, 1081-1160 NMsc+"
                "next_item_tap_l2_prefetch=F+conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=warp_uniform, "
                "1161-5120 Gsc+state_evict_first=waves+unified_history_staging=F+v_conv_32_lanes=F+"
                "k_ring_addr_per_store=T+kq_conv_tap_major=2+v_addr=warp_uniform, 8961+ NMsc+kq_conv_pingpong=T+"
                "conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_tap_major=2+v_addr=warp_uniform"
            ),
            20: _table(
                "361-580 Nsc+v_conv_32_lanes=F+conv_row_mask=T+k_ring_addr_per_store=T+kq_conv_tap_major=2+"
                "kq_conv_unmasked_full_window=F+math_single_item=T+v_addr=solve, 641-1080 Nsc+"
                "next_item_tap_l2_prefetch=F+conv_row_mask=T+kq_conv_unmasked_full_window=F+"
                "prewait_history_max_waves=2+v_conv_32_lanes=F, 4641-8960 Gsc+state_evict_first=waves+"
                "kq_conv_pingpong=F+gate_tables_on_math_warp=T+unified_history_staging=F+v_conv_32_lanes=F+"
                "conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=solve+v_weights_wait_late=T"
            ),
            10: _table(
                "1-30 NM+conv_weight_lane_offset=T, 321-560 GK1sc+first_item_early=F+unified_history_staging=F+"
                "conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=warp_uniform, 561-580 Gsc+"
                "state_evict_first=waves+unified_history_staging=T+v_conv_32_lanes=F+checkpoint_split=T+"
                "conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_tap_major=2+v_addr=warp_uniform, 581-640 Gsc+"
                "state_evict_first=waves+unified_history_staging=F+v_conv_32_lanes=F+checkpoint_split=T+"
                "conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=solve, 801-960 Ns+"
                "k_ring_store_after_inverse=T+unified_history_staging=T+conv_row_mask=T+k_ring_addr_per_store=T+"
                "kq_conv_tap_major=2+kq_conv_unmasked_full_window=F+math_single_item=T+v_addr=solve, "
                "961-1080 Nsc+next_item_tap_l2_prefetch=F+conv_row_mask=T+kq_conv_unmasked_full_window=F+"
                "v_conv_32_lanes=F, 1121-3840 Gsc+ptxas_o2=T+state_evict_first=waves+unified_history_staging=F+"
                "v_conv_32_lanes=F+v_weights_wait_late=T, 3841-8960 Gsc+state_evict_first=waves+"
                "kq_conv_pingpong=F+gate_tables_on_math_warp=T+unified_history_staging=F+v_conv_32_lanes=F+"
                "checkpoint_split=T+conv_defer_wrap=T+first_item_early=F+k_ring_addr_per_store=T+v_addr=solve"
            ),
        },
        5: {
            80: _table(
                "1-60 N, 161-240 NM, 241-800 Nsc+k_ring_addr_per_store=T+math_single_item=T+v_addr=solve, "
                "801-960 Ns+unified_history_staging=F, 961-1200 Nsc+next_item_tap_l2_prefetch=F+"
                "conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=solve, 1521-1760 Ns+"
                "k_ring_store_after_inverse=T+unified_history_staging=F+conv_defer_wrap=T+"
                "k_ring_addr_per_store=T+v_addr=solve"
            ),
            40: _table(
                "41-60 N, 281-560 Nsc+conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=solve, 561-600 Gsc+"
                "state_evict_first=waves+kq_conv_pingpong=F+unified_history_staging=F+v_conv_32_lanes=F+"
                "checkpoint_split=T+conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=solve, 1201-2560 Gsc+"
                "kq_conv_pingpong=F+unified_history_staging=F+v_conv_32_lanes=F+conv_defer_wrap=T+"
                "k_ring_addr_per_store=T+v_addr=solve"
            ),
            20: _table(
                "241-300 Nc+conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=solve+v_conv_32_lanes=F, "
                "601-760 NMsc+next_item_tap_l2_prefetch=F+conv_defer_wrap=T+k_ring_addr_per_store=T+"
                "v_addr=warp_uniform+v_conv_32_lanes=F+v_weights_wait_late=T, 1121-1200 Gsc+"
                "state_evict_first=waves+kq_conv_pingpong=F+unified_history_staging=T+v_conv_32_lanes=F+"
                "checkpoint_split=T+conv_defer_wrap=T+k_ring_addr_per_store=T+next_item_tap_l2_prefetch=F+"
                "v_addr=solve"
            ),
            10: _table(
                "61-140 NM+conv_defer_wrap=T+first_item_early=F+k_ring_addr_per_store=T+v_addr=solve, "
                "141-290 Nsc+v_conv_32_lanes=F+conv_defer_wrap=T+math_single_item=T, 291-320 Nc, 321-560 GK1sc+"
                "ptxas_o2=T+conv_defer_wrap=T+k_ring_addr_per_store=T+math_single_item=T+"
                "prewait_history_max_waves=0+v_addr=warp_uniform+v_conv_32_lanes=F, 561-720 Gsc+"
                "state_evict_first=waves+kq_conv_pingpong=F+unified_history_staging=F+v_conv_32_lanes=F, "
                "721-760 NMsc+next_item_tap_l2_prefetch=F+conv_defer_wrap=T+k_ring_addr_per_store=T+"
                "v_addr=warp_uniform+v_conv_32_lanes=F"
            ),
        },
        6: {
            80: _table(
                "1-10 N+kq_conv_pingpong=F, 161-960 NMsc+kq_conv_pingpong=F+kq_conv_unroll=T, 961-1120 Nsc+"
                "next_item_tap_l2_prefetch=F+conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=solve, "
                "1121-1920 Nsc+kq_conv_pingpong=F, 1921-7680 Gsc+state_evict_first=waves+kq_conv_pingpong=F+"
                "unified_history_staging=F+v_conv_32_lanes=F+conv_defer_wrap=T+k_ring_addr_per_store=T+"
                "v_addr=solve"
            ),
            40: _table(
                "1-10 N+kq_conv_pingpong=F, 321-400 Nsc, 641-840 Nc+kq_conv_pingpong=F+"
                "unified_history_staging=F, 961-1280 NMsc+kq_conv_unroll=T+next_item_tap_l2_prefetch=F+"
                "conv_defer_wrap=T+gate_tables_on_math_warp=F+k_ring_addr_per_store=T+v_addr=solve, "
                "1281-2560 NMsc+state_evict_first=waves+kq_conv_unroll=T+next_item_tap_l2_prefetch=F+"
                "conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=solve+v_weights_wait_late=T, 2561-3840 Nsc+"
                "state_evict_first=waves+kq_conv_pingpong=F, 3841-4320 NMsc+first_item_early=F+"
                "conv_defer_wrap=T+conv_row_mask=T+k_ring_addr_per_store=T+v_addr=solve"
            ),
            20: _table(
                "11-100 Ns+kq_conv_pingpong=F, 101-160 Nsc, 161-580 Nsc+kq_conv_pingpong=F+conv_defer_wrap=T+"
                "k_ring_addr_per_store=T+v_addr=solve, 581-640 Gsc+kq_conv_pingpong=T+checkpoint_split=T+"
                "conv_defer_wrap=T+k_ring_addr_per_store=T+unified_history_staging=F+v_addr=solve, 641-840 NMsc+"
                "kq_conv_unroll=T+next_item_tap_l2_prefetch=T+checkpoint_split=T+conv_defer_wrap=T+"
                "conv_row_mask=T+k_ring_addr_per_store=T+math_refresh_tid=T+prewait_history_max_waves=2+"
                "v_addr=solve, 1041-1200 NMsc+state_evict_first=waves+kq_conv_pingpong=F+kq_conv_unroll=T+"
                "next_item_tap_l2_prefetch=F+conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=solve"
            ),
            10: _table(
                "11-30 GK1sc+v_conv_32_lanes=F+conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_tap_major=2+"
                "math_single_item=T+v_addr=warp_uniform, 31-80 Ns+kq_conv_pingpong=F, 241-320 Nsc, 321-400 NMsc+"
                "kq_conv_unroll=T+next_item_tap_l2_prefetch=F+conv_defer_wrap=T+k_ring_addr_per_store=T+"
                "v_addr=solve, 641-960 NMsc+state_evict_first=waves+kq_conv_pingpong=F+kq_conv_unroll=T+"
                "next_item_tap_l2_prefetch=F+conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=solve, "
                "3201-4000 NMsc+state_evict_first=waves+kq_conv_pingpong=F+kq_conv_unroll=T+"
                "next_item_tap_l2_prefetch=F+k_ring_addr_per_store=T+v_addr=solve, 4001+ NMsc+conv_defer_wrap=T+"
                "k_ring_addr_per_store=T+v_addr=solve"
            ),
        },
        7: {
            80: _table(
                "1-160 Nsc+conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_rolled_partial=T+"
                "math_single_item=T+v_addr=warp_uniform, 161-240 NMsc+kq_conv_pingpong=F+kq_conv_unroll=T+"
                "conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_rolled_partial=T+math_single_item=T+"
                "v_addr=solve, 241-560 Nsc+kq_conv_unroll=T+ptxas_o2=T, 961-2000 NMsc+kq_conv_pingpong=F+"
                "kq_conv_unroll=T+conv_defer_wrap=T+gate_tables_on_math_warp=F+k_ring_addr_per_store=T+"
                "kq_conv_rolled_partial=T+v_addr=warp_uniform, 2001-2160 NMsc+state_evict_first=waves+"
                "kq_conv_pingpong=F+kq_conv_unroll=T+conv_defer_wrap=T+gate_tables_on_math_warp=F+"
                "k_ring_addr_per_store=T+kq_conv_rolled_partial=T+v_addr=warp_uniform, 2161-2320 Nsc+"
                "state_evict_first=waves+kq_conv_unroll=T+next_item_tap_l2_prefetch=F+conv_defer_wrap=T, "
                "2321-2560 Nsc+state_evict_first=waves+kq_conv_unroll=T+unified_history_staging=F+"
                "conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_rolled_partial=T+v_addr=warp_uniform, "
                "2561-5760 Nsc+kq_conv_unroll=T+unified_history_staging=T+conv_defer_wrap=T+"
                "k_ring_addr_per_store=T+kq_conv_rolled_partial=T+v_addr=warp_uniform, 25601-35840 Nc+"
                "first_item_early=F+kq_conv_unroll=T+unified_history_staging=F+conv_defer_wrap=T+"
                "k_ring_addr_per_store=T+kq_conv_rolled_partial=T+v_addr=warp_uniform, 35841+ Nsc+"
                "first_item_early=F+kq_conv_unroll=T+unified_history_staging=F+v_conv_32_lanes=F+"
                "conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_rolled_partial=T+kq_conv_tap_major=2+"
                "v_addr=warp_uniform"
            ),
            40: _table(
                "41-80 N+kq_conv_unroll=T+conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_tap_major=2+"
                "math_single_item=T+v_addr=warp_uniform, 81-160 Nsc+conv_defer_wrap=T+k_ring_addr_per_store=T+"
                "math_single_item=T+v_addr=solve, 161-240 Nsc+kq_conv_pingpong=F+kq_conv_unroll=T, 241-400 Nc+"
                "kq_conv_unroll=T+conv_defer_wrap=T+math_single_item=T, 401-560 Nsc+kq_conv_unroll=T+"
                "conv_defer_wrap=T+kq_conv_tap_major=2+math_single_item=T, 561-600 Gsc+state_evict_first=waves+"
                "kq_conv_pingpong=F+unified_history_staging=F+v_conv_32_lanes=F+checkpoint_split=T+"
                "conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_tap_major=2+v_addr=warp_uniform, 601-680 Nsc+"
                "kq_conv_unroll=T+conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_rolled_partial=T+"
                "v_addr=solve, 1081-1920 NMsc+kq_conv_pingpong=F+kq_conv_unroll=T+next_item_tap_l2_prefetch=F, "
                "1921-3520 NMsc+state_evict_first=waves+kq_conv_pingpong=F+kq_conv_unroll=T+conv_defer_wrap=T+"
                "gate_tables_on_math_warp=F+k_ring_addr_per_store=T+kq_conv_rolled_partial=T+"
                "v_addr=warp_uniform, 3521-5760 Nsc+kq_conv_unroll=T+unified_history_staging=F+"
                "conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_rolled_partial=T+v_addr=warp_uniform"
            ),
            20: _table(
                "561-580 Nc+kq_conv_unroll=T+conv_defer_wrap=T+first_item_early=F+gate_tables_on_math_warp=T+"
                "k_ring_addr_per_store=T+kq_conv_rolled_partial=T+v_addr=solve, 581-640 Nsc+kq_conv_pingpong=F+"
                "kq_conv_unroll=T+unified_history_staging=F+checkpoint_split=T+conv_defer_wrap=T+"
                "k_ring_addr_per_store=T+kq_conv_rolled_partial=T+prewait_history_max_waves=2+v_addr=solve, "
                "5761-8640 Nc+first_item_early=F+kq_conv_unroll=T+unified_history_staging=F+conv_defer_wrap=T+"
                "k_ring_addr_per_store=T+kq_conv_rolled_partial=T+kq_conv_tap_major=2+v_addr=warp_uniform"
            ),
            10: _table(
                "21-40 Nc+kq_conv_unroll=T+conv_defer_wrap=T+k_ring_addr_per_store=T+math_single_item=T+"
                "v_addr=solve, 221-240 Nsc+kq_conv_unroll=T+ptxas_o2=T, 641-1280 NMsc+state_evict_first=waves+"
                "kq_conv_pingpong=F+kq_conv_unroll=T+next_item_tap_l2_prefetch=F, 5761+ NMsc+kq_conv_pingpong=F+"
                "kq_conv_unroll=T"
            ),
        },
        8: {
            80: _table(
                "81-160 Nc+kq_conv_pingpong=F, 561-720 Nsc+kq_conv_pingpong=F+kq_conv_unroll=T+"
                "conv_defer_wrap=T+k_ring_addr_per_store=T+kq_conv_rolled_partial=T+v_addr=warp_uniform, "
                "721-880 Nc+kq_conv_pingpong=F+kq_conv_unroll=T+next_item_tap_l2_prefetch=F+conv_defer_wrap=T+"
                "k_ring_addr_per_store=T+v_addr=solve, 1121-1160 Gsc+state_evict_first=waves, 3841-4320 Nsc+"
                "u_pad_constant_copy=F"
            ),
            40: _table(
                "81-240 Nsc+kq_conv_pingpong=F+kq_conv_unroll=T+conv_defer_wrap=T+kq_conv_rolled_partial=T+"
                "math_single_item=T, 401-560 Nsc+kq_conv_pingpong=F+kq_conv_unroll=T+conv_defer_wrap=T+"
                "math_single_item=T, 561-600 Gsc+state_evict_first=waves+kq_conv_pingpong=F+"
                "unified_history_staging=F+v_conv_32_lanes=F+checkpoint_split=T+conv_defer_wrap=T+"
                "k_ring_addr_per_store=T+v_addr=warp_uniform, 601-720 Nsc+kq_conv_unroll=T+conv_defer_wrap=T+"
                "k_ring_addr_per_store=T+kq_conv_rolled_partial=T+kq_conv_tap_major=2+v_addr=warp_uniform, "
                "4161-7680 Nsc+first_item_early=F"
            ),
            20: _table(
                "41-80 Nsc+kq_conv_unroll=T+conv_defer_wrap=T+k_ring_addr_per_store=T+math_single_item=T+"
                "v_addr=solve+v_weights_wait_late=T, 481-640 Nsc+kq_conv_pingpong=F+kq_conv_unroll=T+"
                "unified_history_staging=F+conv_defer_wrap=T+k_ring_addr_per_store=T+v_addr=solve, "
                "1121-1160 Gsc+state_evict_first=waves+checkpoint_split=T+conv_defer_wrap=T+"
                "next_item_tap_l2_prefetch=F, 7681+ Nsc+u_pad_constant_copy=F"
            ),
            10: _table(
                "1-80 Nsc+kq_conv_unroll=T+conv_defer_wrap=T+k_ring_addr_per_store=T+math_single_item=T+"
                "v_addr=solve, 401-480 Nsc, 561-640 Gsc+state_evict_first=waves+checkpoint_split=T+"
                "conv_defer_wrap=T+k_ring_addr_per_store=T+math_refresh_tid=T+math_single_item=T+"
                "v_addr=item_start+v_weights_wait_late=T, 1161-1280 Nsc, 4321+ Gsc+state_evict_first=waves"
            ),
        },
    },
}

# The canonical ring layout replaces B200 T8's fused entries (shared and per-H).
CANONICAL_ITEMS = {"sm_100": {8: ((1, 2240), (25601, OPEN))}}
CANONICAL_KNOBS = {
    "sm_100": {
        8: _table(
            "1-240 Nsc, 241-400 Nc, 401-580 Nsc, 581-680 Dsc, 681-920 Gsc, "
            "921-1160 Nc, 1161-16400 Gsc, 16401+ Nsc"
        )
    }
}

for _arch in ("sm_100", "sm_103"):
    for _T in range(1, 9):
        assert merge_spans((lo, hi) for lo, hi, _ in SEPARATE[_arch][_T]) == (
            (1, OPEN),
        ), (_arch, _T)
        assert merge_spans((lo, hi) for lo, hi, _ in KNOBS[_arch][_T]) == (
            (1, OPEN),
        ), (_arch, _T)
assert merge_spans((lo, hi) for lo, hi, _ in CANONICAL_KNOBS["sm_100"][8]) == (
    (1, OPEN),
)


def tuned_h(heads):
    """The tuned H whose entries serve `heads` (nearest on a log scale; the boundaries 14 / 28 / 56 sit below the
    geometric means 14.1 / 28.3 / 56.6)."""
    return 10 if heads <= 14 else 20 if heads <= 28 else 40 if heads <= 56 else 80


def _find(entries, items):
    return next((name for lo, hi, name in entries if lo <= items <= hi), None)


def fused_decision(arch, T, items, heads, layout="banked"):
    """The default fused / separate decision at (T, B * H = items) and `heads`."""
    if layout == "canonical" and T in CANONICAL_ITEMS.get(arch, {}):
        return any(lo <= items <= hi for lo, hi in CANONICAL_ITEMS[arch][T])
    own = _find(FUSED_ITEMS_BY_H[arch].get(T, {}).get(tuned_h(heads), ()), items)
    if own is not None:
        return own == "fused"
    return any(lo <= items <= hi for lo, hi in FUSED_ITEMS[arch][T])


def knob_name(arch, T, items, heads, layout="banked"):
    """The knob-set name a fused launch runs at (T, items) and `heads` (every item count)."""
    if layout == "canonical" and T in CANONICAL_KNOBS.get(arch, {}):
        return _find(CANONICAL_KNOBS[arch][T], items)
    return _find(KNOBS_BY_H[arch].get(T, {}).get(tuned_h(heads), ()), items) or _find(
        KNOBS[arch][T], items
    )


def separate_name(arch, T, items, heads):
    """The "CONV/GDP" name of the separate row at (T, items) and `heads` (every item count)."""
    return _find(
        SEPARATE_BY_H[arch].get(T, {}).get(tuned_h(heads), ()), items
    ) or _find(SEPARATE[arch][T], items)


def plan(arch, T, B, H, fused=None, layout="banked"):
    """(True, knobs dict) or (False, conv options, GDP options): the registry's plan for one call."""
    items = B * H
    if fused is None:
        fused = fused_decision(arch, T, items, H, layout)
    if fused:
        return True, knob_set(knob_name(arch, T, items, H, layout))
    return (False, *separate_set(separate_name(arch, T, items, H)))
