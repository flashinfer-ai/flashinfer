"""CPU unit tests for fused NVFP4 sentinel dispatch/routing and finalize/combine APIs."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from flashinfer.fused_moe.cute_dsl.moe_utils import (
    CuteDslPrecomputedRouting,
    CuteDslUnfinalizedMoEOutput,
)
from flashinfer.moe_ep.backends.split.comm.nvlink_one_sided.communication import (
    NVLinkOneSidedAlltoAll,
    _FusedNvfp4Workspace,
    _SentinelRow,
    join_nvlink_one_sided_pending,
)
from flashinfer.moe_ep.backends.split.comm.nvlink_one_sided.config import (
    FUSED_DISPATCH_NUM_BUFFERS,
    NVLinkOneSidedConfig,
    assign_fused_dispatch_slots,
    select_fused_dispatch_route_ctas,
    select_fused_finalize_source_lanes,
)
from flashinfer.moe_ep.core.comm.communication import (
    MoEEpCommParams,
    MoEEpDispatchResult,
)


def _make_stub_comm(
    *,
    ep_rank: int = 0,
    ep_size: int = 8,
    max_tokens: int = 128,
    hidden_size: int = 4096,
    top_k: int = 8,
    num_experts: int = 256,
    fused_dispatch: bool = True,
    sentinel_enabled: bool = True,
) -> NVLinkOneSidedAlltoAll:
    comm = object.__new__(NVLinkOneSidedAlltoAll)
    comm.ep_rank = ep_rank
    comm.ep_size = ep_size
    comm.params = MoEEpCommParams(
        num_experts=num_experts,
        top_k=top_k,
        hidden_size=hidden_size,
        max_tokens_per_rank=max_tokens,
        dtype=torch.bfloat16,
    )
    comm.config = NVLinkOneSidedConfig(
        fused_nvfp4_dispatch=fused_dispatch,
        fused_nvfp4_dispatch_max_tokens=max_tokens,
    )
    comm._enable_pdl = True
    comm._index = SimpleNamespace(
        COMBINE_INPUT_SIZE_INDEX=0,
        SENTINEL_FUSED_SCRATCH_WORDS=320,
    )
    comm._sentinel_max_tokens = max_tokens if sentinel_enabled else 0
    comm._sentinel_format = "NVFP4" if sentinel_enabled else None
    comm._sentinel_row = (
        _SentinelRow(
            hidden_bytes=hidden_size // 2,
            scale_bytes=hidden_size // 16,
            blocks_per_token=1,
            bytes_per_row=(hidden_size // 2) + (hidden_size // 16),
        )
        if sentinel_enabled
        else None
    )
    comm._sentinel_workspace_bytes = 0
    comm.metainfo = torch.tensor(
        [ep_size * max_tokens * hidden_size * 2], dtype=torch.int64
    )
    comm.workspace = torch.zeros(
        (ep_size, ep_size * max_tokens * hidden_size * 2), dtype=torch.uint8
    )
    comm._rank_bytes = comm.workspace[ep_rank]
    comm._state = {
        "key": ("test", ep_rank, ep_size),
        "workspace": comm.workspace,
        "metainfo": comm.metainfo,
        "views": {},
        "refcount": 1,
        "round_owner": None,
        "pending_closes": [],
        "pending_close_events": [],
    }
    comm._round = None
    comm._module = MagicMock()
    comm._module.moe_a2a_sentinel_fused_dispatch.return_value = 0

    if fused_dispatch and sentinel_enabled:
        nbytes = _FusedNvfp4Workspace.nbytes(ep_size, max_tokens, hidden_size)
        ws_tensor = torch.zeros((ep_size, nbytes), dtype=torch.uint8)
        fws = _FusedNvfp4Workspace(
            key=("fused", ep_rank, ep_size),
            mnnvl_mem=None,
            workspace=ws_tensor,
            ep_size=ep_size,
            ep_rank=ep_rank,
            max_tokens=max_tokens,
            hidden_size=hidden_size,
            top_k=top_k,
            num_experts=num_experts,
            scratch_words=320,
        )
        fws.arm()
        fws.register_owner(id(comm))
        comm._fused_nvfp4_ws = fws
    else:
        comm._fused_nvfp4_ws = None
    return comm


class TestFusedConfigAndHeuristics:
    def test_config_defaults_preserve_opt_in(self):
        cfg = NVLinkOneSidedConfig()
        assert cfg.fused_nvfp4_dispatch is False
        assert cfg.fused_nvfp4_dispatch_max_tokens == 256
        assert cfg.fused_nvfp4_dispatch_route_ctas == 0
        assert cfg.fused_nvfp4_dispatch_threads == 256
        assert cfg.fused_finalize_source_lanes == 0

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"fused_nvfp4_dispatch_max_tokens": -1},
            {"fused_nvfp4_dispatch_route_ctas": -1},
            {"fused_nvfp4_dispatch_threads": 64},
            {"fused_finalize_source_lanes": 3},
        ],
    )
    def test_config_validation_rejects_invalid_values(self, kwargs):
        with pytest.raises(ValueError):
            NVLinkOneSidedConfig(**kwargs)

    @pytest.mark.parametrize(
        ("ep_size", "override", "expected"),
        [
            (4, 0, 4),
            (8, 0, 8),
            (16, 0, 8),
            (32, 0, 8),
            (16, 16, 16),
            (8, 4, 4),
        ],
    )
    def test_select_fused_dispatch_route_ctas(self, ep_size, override, expected):
        assert select_fused_dispatch_route_ctas(ep_size, override) == expected

    def test_select_fused_dispatch_route_ctas_requires_divisor(self):
        with pytest.raises(ValueError, match="must divide"):
            select_fused_dispatch_route_ctas(8, override=3)

    @pytest.mark.parametrize(
        ("ep_size", "tokens", "hidden", "override", "expected"),
        [
            (4, 32, 4096, 0, 1),
            (8, 32, 4096, 0, 2),
            (32, 32, 4096, 0, 4),
            (32, 128, 4096, 0, 1),
            (32, 256, 6144, 4, 1),  # clamped by wave-0 residency (1216 CTAs)
            (16, 16, 4096, 4, 4),
        ],
    )
    def test_select_fused_finalize_source_lanes(
        self, ep_size, tokens, hidden, override, expected
    ):
        assert (
            select_fused_finalize_source_lanes(ep_size, tokens, hidden, override)
            == expected
        )

    @pytest.mark.parametrize("count", [1, 2, 3, 4, 5, 6, 7, 10, 61])
    def test_assign_fused_dispatch_slots_no_adjacent_or_wraparound_collision(
        self, count
    ):
        slots = assign_fused_dispatch_slots(FUSED_DISPATCH_NUM_BUFFERS, count)
        assert len(slots) == count
        assert all(0 <= s < FUSED_DISPATCH_NUM_BUFFERS for s in slots)
        for i in range(1, count):
            assert slots[i] != slots[i - 1]
        if count >= 2:
            assert slots[-1] != slots[0]


def _make_nvfp4_inputs(
    n_local: int = 8, hidden_size: int = 1024, top_k: int = 8
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.zeros((n_local, hidden_size // 2), dtype=torch.uint8),
        torch.zeros((n_local, hidden_size // 16), dtype=torch.uint8),
        torch.zeros((n_local, top_k), dtype=torch.int32),
        torch.ones((n_local, top_k), dtype=torch.float32),
    )


class TestFusedWorkspaceAndCommunication:
    def test_workspace_arm_fills_distinct_payload_and_scale_sentinels(self):
        comm = _make_stub_comm(
            ep_size=4, max_tokens=16, hidden_size=1024, num_experts=32
        )
        fws = comm._fused_nvfp4_ws
        assert fws is not None
        rank_slice = fws.workspace[0]
        for b in range(FUSED_DISPATCH_NUM_BUFFERS):
            pay = rank_slice.narrow(0, fws.pay_offsets[b], fws.payload_region_bytes)
            sc = rank_slice.narrow(0, fws.scale_offsets[b], fws.scale_region_bytes)
            assert bool((pay == 0x88).all())
            assert bool((sc == 0xFF).all())

    def test_dispatch_fused_nvfp4_routed_emits_precomputed_routing(self):
        comm = _make_stub_comm(
            ep_size=4, max_tokens=16, hidden_size=1024, num_experts=32
        )
        hs, hs_sf, ids, weights = _make_nvfp4_inputs()

        res = comm.dispatch_fused_nvfp4_routed(
            hs,
            ids,
            weights,
            hidden_states_scale=hs_sf,
            runtime_max_tokens_per_rank=16,
            tile_size=128,
        )
        assert isinstance(res, MoEEpDispatchResult)
        assert res.tokens_per_rank == 16
        assert res.hidden_states.shape == (64, 512)
        assert res.hidden_states_scale is not None
        assert res.hidden_states_scale.shape == (64, 64)
        assert isinstance(res.precomputed_routing, CuteDslPrecomputedRouting)
        assert res.precomputed_routing.tile_size == 128
        assert len(res.precomputed_routing.as_routing_tuple()) == 6
        comm._module.moe_a2a_sentinel_fused_dispatch.assert_called_once()
        assert comm._round is not None and "fused_nvfp4" in comm._round

    def test_dispatch_fused_nvfp4_routed_falls_back_when_ineligible(self):
        comm = _make_stub_comm(
            ep_size=4,
            max_tokens=16,
            hidden_size=1024,
            num_experts=32,
            fused_dispatch=False,
        )
        sentinel_result = MagicMock(spec=MoEEpDispatchResult)
        comm.dispatch = MagicMock(return_value=sentinel_result)
        hs, hs_sf, ids, weights = _make_nvfp4_inputs()

        out = comm.dispatch_fused_nvfp4_routed(
            hs,
            ids,
            weights,
            hidden_states_scale=hs_sf,
            runtime_max_tokens_per_rank=16,
            tile_size=128,
        )
        assert out is sentinel_result
        comm.dispatch.assert_called_once()

    def test_standard_combine_after_fused_dispatch_rearms_nvfp4_rows(self):
        comm = _make_stub_comm(
            ep_size=4, max_tokens=16, hidden_size=1024, num_experts=32
        )
        hs, hs_sf, ids, weights = _make_nvfp4_inputs()

        comm.dispatch_fused_nvfp4_routed(
            hs,
            ids,
            weights,
            hidden_states_scale=hs_sf,
            runtime_max_tokens_per_rank=16,
        )
        expert_out = torch.zeros((64, 1024), dtype=torch.bfloat16)
        out = comm.combine(expert_out)
        assert out.shape == (8, 1024)
        comm._module.moe_a2a_combine.assert_called_once()
        comm._module.moe_a2a_sentinel_fused_dispatch_close.assert_called_once()
        close_args = comm._module.moe_a2a_sentinel_fused_dispatch_close.call_args.args
        assert close_args[11] is True  # rearm_only=True
        assert comm._round is None

    def test_finalize_and_combine_permuted_with_residual_and_inline_close(self):
        comm = _make_stub_comm(
            ep_size=4, max_tokens=16, hidden_size=1024, num_experts=32
        )
        hs, hs_sf, ids, weights = _make_nvfp4_inputs()
        comm.dispatch_fused_nvfp4_routed(
            hs,
            ids,
            weights,
            hidden_states_scale=hs_sf,
            runtime_max_tokens_per_rank=16,
            tile_size=128,
        )

        permuted = torch.zeros((64 * 8, 1024), dtype=torch.bfloat16)
        e2p = torch.zeros((64, 8), dtype=torch.int32)
        scales = torch.ones((64, 8), dtype=torch.float32)
        residual = torch.ones((8, 1024), dtype=torch.bfloat16)

        assert comm.can_finalize_and_combine_permuted(
            permuted, e2p, scales, residual=residual
        )
        assert not comm.can_finalize_and_combine_permuted(
            permuted, e2p, scales, input_is_expanded=True
        )

        with patch.object(
            NVLinkOneSidedAlltoAll,
            "_finalize_counters_for",
            return_value=torch.zeros(512, dtype=torch.int32),
        ):
            out = comm.finalize_and_combine_permuted(
                permuted,
                e2p,
                scales,
                residual=residual,
                allow_side_close=False,
            )

        assert out.shape == (8, 1024)
        comm._module.moe_a2a_sentinel_fused_finalize_combine.assert_called_once()
        call_args = comm._module.moe_a2a_sentinel_fused_finalize_combine.call_args.args
        assert call_args[8] is residual
        comm._module.moe_a2a_sentinel_fused_dispatch_close.assert_called_once()
        close_args = comm._module.moe_a2a_sentinel_fused_dispatch_close.call_args.args
        assert close_args[11] is False  # full close (ids + rearm + epoch)
        assert comm._round is None

    def test_join_pending_runs_deferred_closes(self):
        comm = _make_stub_comm(
            ep_size=4, max_tokens=16, hidden_size=1024, num_experts=32
        )
        ran: list[int] = []
        comm._state["pending_closes"].append(lambda: ran.append(1))
        NVLinkOneSidedAlltoAll._WORKSPACES[comm._state["key"]] = comm._state
        try:
            join_nvlink_one_sided_pending()
            assert ran == [1]
            assert comm._state["pending_closes"] == []
        finally:
            NVLinkOneSidedAlltoAll._WORKSPACES.pop(comm._state["key"], None)


class TestCuteDslPrecomputedRoutingAndUnfinalizedContract:
    def test_dataclasses_preserve_routing_and_unfinalized_fields(self):
        tensors = tuple(torch.zeros(4, dtype=torch.int32) for _ in range(6))
        routing = CuteDslPrecomputedRouting(128, *tensors)
        assert routing.tile_size == 128
        assert routing.as_routing_tuple() == tensors

        unfin = CuteDslUnfinalizedMoEOutput(
            gemm2_output=torch.zeros((8, 1024), dtype=torch.bfloat16),
            expanded_idx_to_permuted_idx=torch.zeros((4, 2), dtype=torch.int32),
            topk_scales=torch.ones((4, 2), dtype=torch.float32),
            num_tokens=4,
            top_k=2,
            input_is_expanded=False,
            enable_pdl=True,
        )
        assert unfin.num_tokens == 4
        assert unfin.input_is_expanded is False

    def test_wrapper_run_forwards_precomputed_routing_and_caches_tile_size(self):
        pytest.importorskip("cutlass")
        from flashinfer.fused_moe.cute_dsl.fused_moe import CuteDslMoEWrapper

        wrapper = object.__new__(CuteDslMoEWrapper)
        wrapper.quant_mode = "w4a4"
        wrapper.num_experts = 8
        wrapper.top_k = 2
        wrapper.num_local_experts = 2
        wrapper.local_expert_offset = 0
        wrapper.use_fused_finalize = False
        wrapper.routing_weights_before_fc2 = False
        wrapper.swap_ab = True
        wrapper._cached_tile_sizes = {}
        wrapper._last_tile_size = None
        wrapper._per_token_runner = None

        captured: dict = {}

        def fake_runner(inputs, *, tactic=None, **kwargs):
            captured["tactic"] = tactic
            captured["kwargs"] = kwargs
            return "sentinel_output"

        wrapper._runner = fake_runner
        routing = CuteDslPrecomputedRouting(
            tile_size=128,
            tile_idx_to_expert_idx=torch.zeros(2, dtype=torch.int32),
            tile_idx_to_mn_limit=torch.zeros(2, dtype=torch.int32),
            expanded_idx_to_permuted_idx=torch.zeros((4, 2), dtype=torch.int32),
            permuted_idx_to_expanded_idx=torch.zeros(256, dtype=torch.int32),
            total_num_padded_tokens=torch.zeros(1, dtype=torch.int32),
            num_non_exiting_tiles=torch.zeros(1, dtype=torch.int32),
        )
        dummy = torch.zeros((4, 64), dtype=torch.uint8)
        out = wrapper.run(
            x=dummy,
            x_sf=dummy,
            token_selected_experts=torch.zeros((4, 2), dtype=torch.int32),
            token_final_scales=torch.ones((4, 2), dtype=torch.float32),
            w1_weight=dummy,
            w1_weight_sf=dummy,
            w1_alpha=torch.ones(2),
            fc2_input_scale=torch.ones(2),
            w2_weight=dummy,
            w2_weight_sf=dummy,
            w2_alpha=torch.ones(2),
            tactic=(128, (128, 128), (128, 128)),
            precomputed_routing=routing,
            return_unfinalized=True,
        )
        assert out == "sentinel_output"
        assert captured["kwargs"]["precomputed_routing"] is routing
        assert captured["kwargs"]["return_unfinalized"] is True
        assert wrapper.get_cached_tile_size(4) == 128
