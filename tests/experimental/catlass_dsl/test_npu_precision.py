"""NPU precision and determinism checks for indexer_prologue_qw_new_optim."""

from __future__ import annotations

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")
pytest.importorskip("catlass")

from flashinfer.catlass_dsl.indexer_prologue_qw_new_optim import (  # noqa: E402
    clear_caches,
    run,
)
from golden import indexer_prologue_qw_golden, make_inputs  # noqa: E402


DIM = 5120
Q_LORA = 1280
N_HEADS = 32
HEAD_DIM = 128
ROPE_DIM = 64


def _require_npu():
    if not torch.npu.is_available():
        pytest.skip("no NPU visible")
    torch.npu.set_device(0)


def _device_inputs(t):
    inputs = make_inputs(
        t,
        DIM,
        Q_LORA,
        N_HEADS,
        HEAD_DIM,
        ROPE_DIM,
        softmax_scale=1.0,
        seed=0,
    )
    expected = indexer_prologue_qw_golden(inputs)
    args = (
        inputs.x.npu(),
        inputs.qr.npu(),
        torch_npu.npu_format_cast(inputs.wqb.npu(), 29),
        torch_npu.npu_format_cast(inputs.ww.npu(), 29),
        inputs.descale_qr.npu(),
        inputs.descale_wqb.npu(),
        inputs.rope_sin.npu(),
        inputs.rope_cos.npu(),
    )
    return args, expected


@pytest.mark.parametrize("t", (72, 96))
def test_matches_golden_and_is_repeatable(t):
    _require_npu()
    args, expected = _device_inputs(t)
    try:
        q, descale_q, w = run(*args, 1.0)
        torch.npu.synchronize()
        q = q.cpu()
        descale_q = descale_q.cpu()
        w = w.cpu()
        assert torch.equal(q, expected.q)
        assert torch.equal(descale_q, expected.descale_q)
        torch.testing.assert_close(w, expected.w, rtol=2e-2, atol=2e-2)

        q_ref = q.clone()
        descale_ref = descale_q.clone()
        w_ref = w.clone()
        q2, descale_q2, w2 = run(*args, 1.0)
        torch.npu.synchronize()
        assert torch.equal(q2.cpu(), q_ref)
        assert torch.equal(descale_q2.cpu(), descale_ref)
        assert torch.equal(w2.cpu(), w_ref)
    finally:
        clear_caches()
