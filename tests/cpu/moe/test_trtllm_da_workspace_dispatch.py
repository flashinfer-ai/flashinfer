"""CPU coverage for workspace selection by the routed FP4 MoE API."""

import pytest
import torch

from flashinfer.fused_moe import core, da_runtime


class _DistributionAwareSelected(Exception):
    """DA went past dispatch and started resolving its own workspace."""


class _NativeModule:
    """Replace the CUDA binding while keeping the public Python launch path."""

    workspace = None

    def build_and_load(self):
        return self

    def get_library_paths(self):
        return ()

    def trtllm_fp4_block_scale_moe(self, *args):
        # The workspace precedes the query flag and five FP4-specific fields.
        self.workspace = args[-7]
        return []

    def __getattr__(self, name):
        def unexpected_native_call(*args, **kwargs):
            pytest.fail(f"unexpected native call: {name}")

        return unexpected_native_call


@pytest.fixture
def native_module(monkeypatch):
    native = _NativeModule()

    def unexpected_da_workspace(*args, **kwargs):
        raise _DistributionAwareSelected

    monkeypatch.setenv("FLASHINFER_DIST_AWARE_AUTOTUNE", "1")
    namespace = core._build_trtllm_moe_namespace(native)
    monkeypatch.setattr(core, "get_trtllm_moe_sm100_module", lambda: namespace)
    monkeypatch.setattr(core.AutoTuner, "choose_one", lambda *a, **kw: (None, -1))
    monkeypatch.setattr(
        da_runtime, "make_trtllm_da_operation_key", unexpected_da_workspace
    )
    return native


def _call(workspace, *, packed=False):
    hidden = torch.empty(4, 256, dtype=torch.bfloat16)
    expert_ids = torch.zeros(4, 2, dtype=torch.int32)
    expert_weights = torch.ones(4, 2, dtype=torch.float32)
    routing = (expert_ids, expert_weights)
    if packed:
        weight_bits = expert_weights.bfloat16().view(torch.int16).to(torch.int32)
        routing = (expert_ids << 16) | (weight_bits & 0xFFFF)
    return core.trtllm_fp4_block_scale_routed_moe(
        topk_ids=routing,
        routing_bias=None,
        hidden_states=hidden,
        hidden_states_scale=None,
        gemm1_weights=torch.empty(8, 512, 128, dtype=torch.uint8),
        gemm1_weights_scale=torch.empty(8, 512, 8, dtype=torch.uint8),
        gemm1_bias=None,
        gemm1_alpha=torch.ones(8, dtype=torch.float32),
        gemm1_beta=torch.ones(8, dtype=torch.float32),
        gemm1_clamp_limit=None,
        gemm2_weights=torch.empty(8, 256, 128, dtype=torch.uint8),
        gemm2_weights_scale=torch.empty(8, 256, 8, dtype=torch.uint8),
        gemm2_bias=None,
        output1_scale_scalar=None,
        output1_scale_gate_scalar=None,
        output2_scale_scalar=None,
        num_experts=8,
        top_k=2,
        n_group=None,
        topk_group=None,
        intermediate_size=256,
        local_expert_offset=0,
        local_num_experts=8,
        routed_scaling_factor=None,
        activation_type=core.ActivationType.Situ.value,
        workspace_buffer=workspace,
    )


@pytest.mark.parametrize("packed", [False, True])
def test_da_uses_ordinary_launch_with_caller_workspace(native_module, packed):
    workspace = torch.empty(4096, dtype=torch.uint8)
    _call(workspace, packed=packed)
    assert native_module.workspace is workspace


def test_da_is_still_selected_without_caller_workspace(native_module):
    with pytest.raises(_DistributionAwareSelected):
        _call(None)
