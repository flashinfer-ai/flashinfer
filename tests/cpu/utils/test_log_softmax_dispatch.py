# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for ``flashinfer.sampling.log_softmax`` non-SM100 fallback dispatch (#10091)."""

import pytest
import torch

import flashinfer
import flashinfer.batch_invariant as bi
from flashinfer.sampling import _log_softmax_regular


@pytest.mark.cpu_only
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_log_softmax_regular_numerics_and_options(dtype):
    torch.manual_seed(0)
    x = torch.randn(4, 33, dtype=dtype)
    expected = torch.log_softmax(x.float(), dim=-1)

    out = _log_softmax_regular(x)
    assert out.dtype == torch.float32
    assert out.shape == (4, 33)
    torch.testing.assert_close(out, expected)

    # Scalar temperature and per-row temperature tensor (including 3-D logits).
    out_scalar = _log_softmax_regular(x, temperature=0.7)
    torch.testing.assert_close(out_scalar, torch.log_softmax(x.float() / 0.7, dim=-1))

    x3 = torch.randn(2, 3, 64, dtype=dtype)
    temps = torch.tensor([[0.5, 1.0, 1.5], [2.0, 0.8, 1.2]], dtype=torch.float32)
    out_3d = _log_softmax_regular(x3, temperature=temps)
    torch.testing.assert_close(
        out_3d,
        torch.log_softmax(x3.float() / temps.unsqueeze(-1), dim=-1),
    )

    # 16-bit out_dtype and preallocated out buffer (including exact in-place alias).
    if dtype != torch.float32:
        out_16 = _log_softmax_regular(x, out_dtype=dtype)
        assert out_16.dtype == dtype
        assert torch.equal(out_16, expected.to(dtype))

        x_inplace = torch.randn(4, 32, dtype=dtype)
        ref_inplace = torch.log_softmax(x_inplace.float(), dim=-1).to(dtype)
        ret = _log_softmax_regular(x_inplace, out_dtype=dtype, out=x_inplace)
        assert ret is x_inplace
        assert torch.equal(x_inplace, ref_inplace)

    # Empty batch returns an empty tensor with matching shape and dtype.
    empty = torch.empty(0, 33, dtype=dtype)
    empty_out = _log_softmax_regular(empty)
    assert empty_out.shape == (0, 33) and empty_out.dtype == torch.float32


@pytest.mark.cpu_only
def test_log_softmax_regular_validation():
    x = torch.randn(4, 32, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="out_dtype"):
        _log_softmax_regular(x, out_dtype=torch.float16)
    with pytest.raises(ValueError, match="positive finite"):
        _log_softmax_regular(x, temperature=0.0)
    with pytest.raises(ValueError, match="one value per row"):
        _log_softmax_regular(x, temperature=torch.ones(3))
    with pytest.raises(ValueError, match="shape"):
        _log_softmax_regular(x, out=torch.empty(5, 32, dtype=torch.float32))


@pytest.mark.cpu_only
def test_log_softmax_sm90_dispatch_does_not_raise_batch_invariant_error(monkeypatch):
    """When lse.row is unsupported (e.g., SM90), batch_invariant=False falls back while True raises (#10091)."""
    import flashinfer.batch_invariant.support as bi_support

    x = torch.randn(4, 33, dtype=torch.float32)

    class _FakeCudaProxy:
        """Minimal wrapper simulating an SM90 CUDA tensor on a CPU-only runner."""

        is_cuda = True
        device = torch.device("cuda", 0)

    monkeypatch.setattr(bi_support, "is_supported_device", lambda dev, archs: False)
    monkeypatch.setattr(
        bi_support,
        "_check_device_cached",
        lambda dev, cls, archs: (_ for _ in ()).throw(
            bi_support.unsupported(
                cls, "compute capability 9.0", "SM100 / SM103 / SM107"
            )
        ),
    )

    called_regular = []

    def _spy_regular(logits, temperature=None, *, out_dtype=None, out=None):
        called_regular.append((temperature, out_dtype))
        return torch.log_softmax(x, dim=-1)

    monkeypatch.setattr(flashinfer.sampling, "_log_softmax_regular", _spy_regular)
    proxy = _FakeCudaProxy()
    got = flashinfer.sampling.log_softmax.__wrapped__(proxy, temperature=0.8)
    assert called_regular == [(0.8, None)]
    torch.testing.assert_close(got, torch.log_softmax(x, dim=-1))

    with pytest.raises(
        bi.BatchInvariantUnsupportedError, match="compute capability 9.0"
    ):
        flashinfer.sampling.log_softmax.__wrapped__(proxy, batch_invariant=True)
