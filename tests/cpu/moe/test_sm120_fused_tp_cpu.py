# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU-only unit tests for SM120 Fused-TP MoE."""

from __future__ import annotations

import types
from unittest import mock
from typing import Any

import pytest

from flashinfer.megamoe.sm120_fused_tp import (
    ActDtype,
    ReturnCodec,
    Sm120FusedTpMoELayer,
    TopologyInfo,
    buffer_layout_hier_8g,
    parse_act_dtype,
    parse_return_codec,
    select_tp_mode,
    tp_split,
)

pytestmark = pytest.mark.cpu_only


def test_tp_split_32col_alignment() -> None:
    for inter in (1536, 2048, 2304, 3072):
        for world in (4, 8):
            slices = tp_split(inter, world)
            assert len(slices) == world
            lengths = [end - start for start, end in slices]
            assert slices[0][0] == 0 and slices[-1][1] == inter
            assert sum(lengths) == inter
            assert all(length % 32 == 0 and length > 0 for length in lengths)
            if (inter // 32) % world == 0:
                assert len(set(lengths)) == 1


def test_parse_dtypes_and_return_codec() -> None:
    assert parse_act_dtype("w4a4") == ActDtype.kMXFP4
    assert parse_act_dtype("mxfp4") == ActDtype.kMXFP4
    assert parse_act_dtype("w4a8") == ActDtype.kFP8
    assert parse_act_dtype("mxfp8") == ActDtype.kFP8
    with pytest.raises(ValueError):
        parse_act_dtype("int4")

    assert parse_return_codec("bf16") == ReturnCodec.kLosslessBf16
    assert parse_return_codec("int8") == ReturnCodec.kLosslessInt8
    with pytest.raises(ValueError):
        parse_return_codec("fp6")


def test_lsa_schedule_promotes_width_for_large_hidden_w4a8() -> None:
    # Regression test for P0-1: H=8192, E=512, K=4, W=4, B=33 (MXFP8) requires
    # 8192 + 256 = 8448 bytes > s_tile[8][256] (8192 bytes), so width must promote to >= 16.
    dummy: Any = types.SimpleNamespace(
        world=4, K=4, E=512, H=8192, I_real=512, I_pad=512, grid_sms=156
    )
    width_fp8, *_ = Sm120FusedTpMoELayer._pick_lsa_schedule(dummy, 33, is_w4a8=True)
    assert width_fp8 >= 16
    assert width_fp8 * 256 * 4 >= 8192 + 8192 // 32

    width_fp4, *_ = Sm120FusedTpMoELayer._pick_lsa_schedule(dummy, 33, is_w4a8=False)
    assert width_fp4 == 8


def test_hier_8g_buffer_layout_accounts_for_kmax_small_p2p_16() -> None:
    layout = buffer_layout_hier_8g(world=8, hidden=5120, capacity=64)
    # 2 double-buffers * kMaxSmallP2P(16) * (5120 * 2 bytes BF16) = 327,680 bytes minimum
    assert layout["p2p_total_bytes"] >= (1 << 20) + 2 * 16 * (5120 * 2)


def test_select_tp_mode_heterogeneous_topologies() -> None:
    assert (
        select_tp_mode(
            world=4, lsa_mask=0xF, lsa_domain_size=4, has_gin=False, fast_8g_bar1=False
        )
        == "4g_lsa"
    )
    assert (
        select_tp_mode(
            world=8,
            lsa_mask=0xFF,
            lsa_domain_size=8,
            has_gin=False,
            fast_8g_bar1=True,
            bar1_min_gbps=33.5,
        )
        == "8g_direct_bar1"
    )
    assert (
        select_tp_mode(
            world=8,
            lsa_mask=0x0F,
            lsa_domain_size=4,
            has_gin=True,
            fast_8g_bar1=False,
            partner_p2p_enabled=True,
        )
        == "8g_hier_lsa_gin"
    )
    assert (
        select_tp_mode(
            world=8, lsa_mask=0x03, lsa_domain_size=2, has_gin=True, fast_8g_bar1=False
        )
        == "8g_gin_direct"
    )
    info = TopologyInfo(
        world=8,
        rank=0,
        lsa_mask=0x0F,
        lsa_domain_size=4,
        has_gin=True,
        partner_p2p_enabled=True,
        selected_mode="8g_hier_lsa_gin",
    )
    assert info.to_dict()["selected_mode"] == "8g_hier_lsa_gin"

    with pytest.raises(RuntimeError, match="4g_lsa"):
        select_tp_mode(
            world=8,
            lsa_mask=0xFF,
            lsa_domain_size=8,
            has_gin=True,
            fast_8g_bar1=True,
            mode_override="4g_lsa",
        )


def test_tp_destroy_state_machine_and_w4a8_fastpath_agreement() -> None:
    layer: Any = Sm120FusedTpMoELayer.__new__(Sm120FusedTpMoELayer)
    layer._closed = False
    layer._closing = False
    layer._hier_handle = None
    layer._lsa_hdl = None
    layer._lsa_buf = None
    layer._w4a8_hdl = None
    layer._w4a8_buf = object()
    layer.prefer_w4a8_fastpath = True
    layer.world = 8
    layer.I_full = 2304
    layer.I_real = 288
    layer.I_pad = 320
    layer.w = types.SimpleNamespace(w2_unpadded=object(), w2_scale_unpadded=object())
    layer._w4a8_weights_ok = False
    layer._any_rank_padded = True

    assert layer._local_weights_support_w4a8_fastpath(None) is True
    assert layer._local_weights_support_w4a8_fastpath(layer.w) is True
    bad_w = types.SimpleNamespace(w2_unpadded=None, w2_scale_unpadded=None)
    assert layer._local_weights_support_w4a8_fastpath(bad_w) is False
    # Bound weights path respects collectively agreed _w4a8_weights_ok
    assert layer._use_w4a8_fastpath(ActDtype.kFP8, 16) is False
    layer._w4a8_weights_ok = True
    assert layer._use_w4a8_fastpath(ActDtype.kFP8, 16) is True
    # Per-call override with non-64*world-aligned I_full disables fastpath uniformly
    override_w = types.SimpleNamespace(w2_unpadded=object(), w2_scale_unpadded=object())
    assert layer._use_w4a8_fastpath(ActDtype.kFP8, 16, weights=override_w) is False

    # Closing/closed guards on forward(), forward_bf16(), and reset()
    layer._closing = True
    with pytest.raises(RuntimeError, match="closed or closing"):
        layer.forward(None, None, None, None)
    with pytest.raises(RuntimeError, match="closed or closing"):
        layer.forward_bf16(None, None, None)
    with pytest.raises(RuntimeError, match="closed or closing"):
        layer.reset()

    # Successful destroy transitions _closing -> False and _closed -> True
    layer._closing = False
    layer.device = None
    # Simulate a failed teardown: _closing stays True, _closed stays False so retry works
    destroyed_handles: list[int] = []
    should_fail = True

    def _disable_p2p(h: int) -> int:
        if should_fail:
            raise RuntimeError("simulated ipc close failure")
        return 1

    layer._hier_handle = 7
    layer._hier_ext = types.SimpleNamespace(
        disable_partner_p2p=_disable_p2p,
        destroy_session=lambda h: destroyed_handles.append(h),
    )
    with mock.patch("torch.cuda.synchronize", lambda _dev=None: None):
        with pytest.raises(RuntimeError, match="simulated ipc close failure"):
            layer.destroy()
        assert layer._closed is False and layer._closing is True
        assert destroyed_handles == []
        with pytest.raises(RuntimeError, match="closed or closing"):
            layer.forward(None, None, None, None)

        # Retry destroy with the same live handle completes native teardown cleanly
        should_fail = False
        layer.destroy()
    assert destroyed_handles == [7]
    assert layer._hier_handle is None
    assert layer._closed is True and layer._closing is False
    with pytest.raises(RuntimeError, match="closed or closing"):
        layer.forward(None, None, None, None)


def test_w4a8_fastpath_no_object_identity_divergence() -> None:
    import copy

    w: Any = types.SimpleNamespace(w2_unpadded=object(), w2_scale_unpadded=object())
    dummy: Any = types.SimpleNamespace(
        world=4,
        w=w,
        I_full=1152,
        I_real=288,
        I_pad=320,
        _w4a8_buf=object(),
        prefer_w4a8_fastpath=True,
        _any_rank_padded=True,
        _w4a8_weights_ok=True,
        _local_weights_support_w4a8_fastpath=lambda _w: True,
    )
    # Default bound weights (weights=None) uses collectively agreed _w4a8_weights_ok.
    assert (
        Sm120FusedTpMoELayer._use_w4a8_fastpath(dummy, ActDtype.kFP8, 16, weights=None)
        is True
    )
    # Explicit per-call weight overrides on padded splits must be identical regardless of object identity.
    r_same = Sm120FusedTpMoELayer._use_w4a8_fastpath(
        dummy, ActDtype.kFP8, 16, weights=w
    )
    r_copy = Sm120FusedTpMoELayer._use_w4a8_fastpath(
        dummy, ActDtype.kFP8, 16, weights=copy.copy(w)
    )
    assert r_same is False and r_copy is False
