"""Check FP4 dispatch through both public APIs with only the native module mocked."""

from unittest.mock import MagicMock

import pytest
import torch

import flashinfer.fused_moe.core as core
from flashinfer.tllm_enums import SfLayout


@pytest.fixture
def fp4(monkeypatch):
    module = MagicMock()
    namespace = core._build_trtllm_moe_namespace(module)
    monkeypatch.setattr(core, "get_trtllm_moe_sm100_module", lambda: namespace)
    op = module.build_and_load.return_value.trtllm_fp4_block_scale_moe
    op.return_value = [None]  # finalized output borrows the caller's tensor
    n, e, k, h = 2, 8, 2, 256
    scales = torch.ones(e)
    kw = dict(
        routing_bias=None,
        hidden_states=torch.empty(n, h // 2, dtype=torch.uint8),
        hidden_states_scale=torch.empty(n, h // 16, dtype=torch.float8_e4m3fn),
        hidden_states_scale_layout=SfLayout.layout_linear,
        gemm1_weights=torch.empty(e, 2 * h, h // 2, dtype=torch.uint8),
        gemm1_weights_scale=torch.empty(e, 2 * h, h // 16, dtype=torch.float8_e4m3fn),
        gemm1_bias=None,
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=None,
        gemm2_weights=torch.empty(e, h, h // 2, dtype=torch.uint8),
        gemm2_weights_scale=torch.empty(e, h, h // 16, dtype=torch.float8_e4m3fn),
        gemm2_bias=None,
        output1_scale_scalar=scales,
        output1_scale_gate_scalar=scales,
        output2_scale_scalar=scales,
        num_experts=e,
        top_k=k,
        n_group=None,
        topk_group=None,
        intermediate_size=h,
        local_expert_offset=0,
        local_num_experts=e,
        routed_scaling_factor=None,
        enable_pdl=False,
    )
    return op, kw


@pytest.mark.parametrize("routing", ["logits", "packed", "unpacked"])
def test_fp4_override_is_per_call(fp4, monkeypatch, routing):
    op, kw = fp4
    call = core.trtllm_fp4_block_scale_routed_moe
    ids = torch.zeros(2, 2, dtype=torch.int32)
    if routing == "logits":
        call = core.trtllm_fp4_block_scale_moe
        kw["routing_logits"] = torch.zeros(2, 8)
    elif routing == "packed":
        kw["topk_ids"] = ids
    else:
        kw["topk_ids"] = (ids, torch.ones(2, 2, dtype=torch.bfloat16))

    choose = MagicMock(return_value=(None, [32, 1]))
    monkeypatch.setattr(core.AutoTuner.get(), "choose_one", choose)
    da = MagicMock(return_value=None)
    monkeypatch.setattr(core, "_enabled_trtllm_da_config", da)
    call(**kw, tactic_override=(16, 0))
    choose.assert_not_called()
    da.assert_not_called()
    # Native FP4 argument 35 is the [tile_n, config_index] pair.
    assert op.call_args.args[35] == [16, 0]
    call(**kw)
    choose.assert_called_once()
    assert op.call_args.args[35] == [32, 1]


@pytest.mark.parametrize(
    "bad",
    [
        (),
        (16,),
        (16, 1, 2),
        [16, 1],
        (0, 1),
        (-1, -1),
        (16, -1),
        (True, 1),
        (16, False),
        (16, 0.5),
        (2**32 + 16, 0),
        (16, 2**63),
    ],
)
def test_invalid_fp4_override(fp4, bad):
    op, kw = fp4
    with pytest.raises(ValueError, match="tactic_override"):
        core.trtllm_fp4_block_scale_moe(torch.zeros(2, 8), **kw, tactic_override=bad)
    op.assert_not_called()


def test_blocklisted_fp4_override(fp4, monkeypatch):
    op, kw = fp4
    monkeypatch.setattr(
        core.AutoTuner.get()._blocklist,
        "_invalid",
        {"flashinfer::trtllm_fp4_block_scale_moe::MoERunner": {(16, 1)}},
    )
    with pytest.raises(ValueError, match="blocklisted"):
        core.trtllm_fp4_block_scale_moe(
            torch.zeros(2, 8), **kw, tactic_override=(16, 1)
        )
    op.assert_not_called()


def test_fp4_override_with_routing_metadata(fp4):
    op, kw = fp4
    ids = torch.zeros(2, 2, dtype=torch.int32)
    kw["routing_metadata"] = core.TrtllmMoERoutingMetadataSlot(
        16, *[torch.empty(1)] * 9
    )
    call = core.trtllm_fp4_block_scale_routed_moe
    with pytest.raises(ValueError, match="routing_metadata.tile_n"):
        call(ids, **kw, tactic_override=(32, 1))
    op.assert_not_called()
    call(ids, **kw, tactic_override=(16, 1))
    # Both body preparation and execution must use the requested configuration.
    assert [c.args[35] for c in op.call_args_list] == [[16, 1], [16, 1]]
