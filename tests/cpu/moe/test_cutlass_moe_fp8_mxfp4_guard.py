"""SM100 CUTLASS MoE: reject FP8 x MXFP4 without MXFP8 activation scaling.

``isWMxfp4AFp8Quant()`` selects the SM100 block-scaled grouped GEMM, but this
mode has no activation scale factors: ``computeStridesTmaWarpSpecializedKernel``
only fills the per-expert scale pointers for ``fp4``, ``mxfp8_mxfp4`` and
``mxfp8_mxfp8``, and the ``int4_groupwise_params`` fallback is SM90-only.  The
GEMM therefore dereferences uninitialized workspace pointers: a fresh workspace
faults, a reused one silently reads stale scales.  The public wrapper now
rejects the combination before any device work and points at the supported
MXFP8 path.
"""

from contextlib import contextmanager

import pytest
import torch

import flashinfer.fused_moe.core as core
from flashinfer.fused_moe import cutlass_fused_moe

NUM_EXPERTS = 2
HIDDEN = 128
INTER = 128


class _RecordingModule:
    def __init__(self):
        self.calls = 0

    def cutlass_fused_moe(self, *args, **kwargs):
        self.calls += 1
        return torch.empty(0)


def _args(**overrides):
    args = dict(
        input=torch.empty(4, HIDDEN, dtype=torch.float8_e4m3fn),
        token_selected_experts=torch.zeros(4, 1, dtype=torch.int32),
        token_final_scales=torch.ones(4, 1),
        fc1_expert_weights=torch.zeros(
            NUM_EXPERTS, 2 * INTER, HIDDEN // 16, dtype=torch.int64
        ),
        fc2_expert_weights=torch.zeros(
            NUM_EXPERTS, HIDDEN, INTER // 16, dtype=torch.int64
        ),
        output_dtype=torch.bfloat16,
        quant_scales=[
            torch.ones(NUM_EXPERTS, dtype=torch.int32),
            torch.ones(NUM_EXPERTS),
            torch.ones(1),
            torch.ones(NUM_EXPERTS, dtype=torch.int32),
            torch.ones(NUM_EXPERTS),
        ],
    )
    args.update(overrides)
    return args


@pytest.fixture
def module(monkeypatch):
    recorder = _RecordingModule()
    monkeypatch.setattr(core, "get_compute_capability", lambda device: (10, 0))
    monkeypatch.setattr(core, "device_support_pdl", lambda device: False)
    monkeypatch.setattr(core, "get_cutlass_fused_moe_module", lambda *a, **k: recorder)

    @contextmanager
    def _device(device):
        yield

    monkeypatch.setattr(core.torch.cuda, "device", _device)
    return recorder


def test_rejects_fp8_mxfp4_without_mxfp8_activation_scaling(module):
    with pytest.raises(NotImplementedError, match="use_mxfp8_act_scaling=True"):
        cutlass_fused_moe(**_args())
    assert module.calls == 0


def test_keeps_mxfp8_mxfp4_on_sm100(module):
    cutlass_fused_moe(**_args(), use_mxfp8_act_scaling=True)
    assert module.calls == 1


def test_keeps_fp8_mxfp4_on_sm120(module, monkeypatch):
    monkeypatch.setattr(core, "get_compute_capability", lambda device: (12, 0))
    cutlass_fused_moe(**_args())
    assert module.calls == 1
