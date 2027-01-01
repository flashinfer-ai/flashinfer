"""Host-side contracts for the CuTe DSL W4A4 wrapper workspace."""

import weakref

import pytest
import torch

pytest.importorskip("cutlass")
from flashinfer.fused_moe.cute_dsl import fused_moe as moe
from flashinfer.fused_moe.cute_dsl.moe_utils import allocate_moe_sort_buffers
from flashinfer.fused_moe.cute_dsl.tuner import DEFAULT_BLACKWELL_MOE_TACTIC


def _wrapper(**options):
    return moe.CuteDslMoEWrapper(
        num_experts=16,
        num_local_experts=4,
        local_expert_offset=8,
        top_k=2,
        hidden_size=256,
        intermediate_size=512,
        device="cpu",
        **options,
    )


def _inputs(n):
    return dict(
        x=torch.empty(n, 128, dtype=torch.uint8),
        x_sf=None,
        token_selected_experts=torch.empty(n, 2, dtype=torch.int32),
        token_final_scales=torch.empty(n, 2),
        w1_weight=torch.empty(4, 1024, 128, dtype=torch.uint8),
        w1_weight_sf=None,
        w1_alpha=None,
        fc2_input_scale=None,
        w2_weight=torch.empty(4, 256, 256, dtype=torch.uint8),
        w2_weight_sf=None,
        w2_alpha=None,
    )


def test_workspace_tracks_batch_and_tile_without_reallocation():
    workspace = _wrapper(workspace_max_tokens=513)._workspace
    for n, tile in [(1, 128), (513, 256), (513, 128), (3, 256), (1, 128)]:
        routing, packed, scales = workspace.views(n, tile, per_token=False)
        expected = allocate_moe_sort_buffers(n, 16, 2, 4, tile, "cpu")
        assert routing.keys() == expected.keys()
        for key, buf in routing.items():
            assert buf.shape == expected[key].shape
            assert buf.data_ptr() == workspace.routing[key].data_ptr()
        rows = expected["out_permuted_idx_to_expanded_idx"].numel()
        assert packed.shape == (rows, 256)
        assert scales.shape == (32, 4, rows // 128, 4, 8, 1)
        assert packed.data_ptr() == workspace.packed.data_ptr()
        assert scales.data_ptr() == workspace.scales.data_ptr()
        assert packed.is_contiguous() and scales.is_contiguous()


@pytest.mark.parametrize("capacity", [0, -1, 1.5, True])
def test_invalid_workspace_capacity(capacity):
    with pytest.raises(ValueError, match="positive integer"):
        _wrapper(workspace_max_tokens=capacity)


@pytest.mark.parametrize(
    "options",
    [
        {"quant_mode": "w4a8"},
        {"quant_mode": "w4a16"},
        {"quant_mode": "mxfp8"},
        {"swap_ab": True},
        {"sf_vec_size": 32},
    ],
)
def test_unsupported_workspace_config(options):
    with pytest.raises(ValueError, match="workspace"):
        _wrapper(workspace_max_tokens=8, **options)


def test_workspace_bounds_before_dispatch():
    with pytest.raises(ValueError, match="int32"):
        _wrapper(workspace_max_tokens=2**30)
    wrapper = _wrapper(workspace_max_tokens=8)
    with pytest.raises(ValueError, match="exceed"):
        wrapper.run(**_inputs(9))
    inputs = _inputs(8)
    inputs["w1_weight"] = inputs["w1_weight"][:, :512]
    with pytest.raises(ValueError, match="weight dimensions"):
        wrapper.run(**inputs)
    inputs = _inputs(8)
    inputs["token_selected_experts"] = torch.empty(8, 2, device="meta")
    with pytest.raises(ValueError, match="same device"):
        wrapper.run(**inputs)
    inputs = _inputs(8)
    inputs["token_final_scales"] = torch.empty(8, 3)
    with pytest.raises(ValueError, match="routing tensors"):
        wrapper.run(**inputs)
    with pytest.raises(ValueError, match="tile size"):
        wrapper._workspace.views(8, 512, False)


def test_workspace_only_for_selected_execution(monkeypatch):
    calls = []

    def core(**kwargs):
        calls.append(kwargs)
        return kwargs["moe_output"]

    def choose(op, runners, config, inputs, **kwargs):
        runners[0](inputs, tactic=DEFAULT_BLACKWELL_MOE_TACTIC, **kwargs)
        return runners[0], DEFAULT_BLACKWELL_MOE_TACTIC

    monkeypatch.setattr(moe, "_moe_core_impl", core)
    monkeypatch.setattr(moe.AutoTuner.get(), "choose_one", choose)
    wrapper = _wrapper(workspace_max_tokens=8)
    first = wrapper.run(**_inputs(8))
    profile, selected = calls
    assert profile["moe_sort_buffers"] is None and profile["gemm1_out"] is None
    assert selected["gemm1_out"].data_ptr() == wrapper._workspace.packed.data_ptr()
    second = wrapper.run(
        **_inputs(4), tactic=DEFAULT_BLACKWELL_MOE_TACTIC, per_token_scale=torch.ones(4)
    )
    assert first.data_ptr() != second.data_ptr()
    assert calls[-1]["moe_sort_buffers"] is not None
    assert calls[-1]["gemm1_out"] is None and calls[-1]["gemm1_out_scale"] is None
    legacy = _wrapper(max_num_tokens=1)
    assert legacy._workspace is None
    legacy.run(**_inputs(8), tactic=DEFAULT_BLACKWELL_MOE_TACTIC)
    assert calls[-1]["moe_sort_buffers"] is None and calls[-1]["gemm1_out"] is None


def test_workspaces_are_independent_and_released_with_wrapper():
    first = _wrapper(workspace_max_tokens=16)
    second = _wrapper(workspace_max_tokens=16)
    assert first._workspace.packed.data_ptr() != second._workspace.packed.data_ptr()
    storage = weakref.ref(first._workspace.packed)
    runner = first._runner
    del first
    assert runner is not None and storage() is None


def test_partial_workspace_allocation_is_released(monkeypatch):
    allocated = []
    empty = torch.empty

    def allocate(*args, **kwargs):
        if kwargs.get("dtype") == torch.uint8:
            raise torch.OutOfMemoryError("simulated GEMM1 allocation failure")
        tensor = empty(*args, **kwargs)
        allocated.append(weakref.ref(tensor))
        return tensor

    monkeypatch.setattr(torch, "empty", allocate)
    with pytest.raises(torch.OutOfMemoryError, match="simulated"):
        _wrapper(workspace_max_tokens=16)
    assert allocated and all(ref() is None for ref in allocated)
