"""CPU checks of the block-scale layout accepted by the SM100 cute-dsl W4A16 path."""

import pytest
import torch

pytest.importorskip("cutlass")

import flashinfer.gemm.gemm_bf16_fp4_cute_dsl as mod
from flashinfer.autotuner import AutoTuner

M, N, K = 4, 256, 128


@pytest.fixture
def launched(monkeypatch):
    """Stub the runner and the autotuner so an accepted call returns without a GPU."""
    calls = []
    monkeypatch.setattr(
        mod,
        "_cute_dsl_sm100_bf16_fp4_runner",
        lambda enable_pdl: lambda inputs, tactic: calls.append(inputs),
    )

    class _Tuner:
        def choose_one(self, op, runners, config, inputs):
            return runners[0], -1

    monkeypatch.setattr(AutoTuner, "get", classmethod(lambda cls: _Tuner()))
    return calls


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "layout,accepted",
    [
        ("prepared", True),
        ("flat", False),
        ("storage_view", False),
        ("logical_copy", False),
        ("strided", False),
    ],
)
def test_sm100_reads_b_descale_in_128x4_order(launched, layout, accepted):
    """Only the prepared view is accepted.

    Its .contiguous() and strided copies, the flat buffer and a 6-D view of the
    packed storage are refused.
    """
    a = torch.zeros((M, K), dtype=torch.bfloat16)
    flat = torch.arange(N * K // 16).to(torch.uint8)
    b, prepared, alpha = mod._prepare_cute_dsl_sm100(
        torch.zeros((N, K // 2), dtype=torch.uint8), flat, torch.ones(1), 16
    )
    # A .contiguous() copy must hold the bytes in another order, or the copy cases test nothing.
    assert not torch.equal(prepared.contiguous().flatten(), flat)
    sf = {
        "prepared": prepared,
        "flat": flat,
        "storage_view": flat.view(1, N // 128, K // 64, 32, 4, 4),
        "logical_copy": prepared.contiguous(),
        "strided": torch.stack([prepared, prepared], dim=-1)[..., 0],
    }[layout]
    args = (a, b, sf, alpha, torch.bfloat16, None, 16, False)
    if accepted:
        mod._compute_cute_dsl_sm100(*args)
        assert launched[0][2] is sf
    else:
        with pytest.raises(ValueError):
            mod._compute_cute_dsl_sm100(*args)
        assert not launched
