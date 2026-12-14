# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for ``flashinfer.sampling.log_softmax`` and ``log_probs`` fallback dispatch (#10091)."""

import pytest
import torch

import flashinfer
import flashinfer.batch_invariant as bi
from flashinfer.sampling import _log_probs_regular, _log_softmax_regular


@pytest.mark.cpu_only
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_log_softmax_regular_numerics_and_buffers(dtype):
    torch.manual_seed(0)
    x = torch.randn(4, 33, dtype=dtype)
    x_orig = x.clone()
    expected = torch.log_softmax(x, dim=-1, dtype=torch.float32)

    out = _log_softmax_regular(x)
    assert out.dtype == torch.float32 and out.shape == (4, 33)
    assert torch.equal(out, expected)

    # Preallocated FP32 out= buffer (written directly in place).
    out_buf = torch.empty(4, 33, dtype=torch.float32)
    ret_buf = _log_softmax_regular(x, out=out_buf)
    assert ret_buf is out_buf
    assert torch.equal(out_buf, expected)

    # Scalar temperature and per-row temperature tensor (must never mutate input x).
    out_scalar = _log_softmax_regular(x, temperature=0.7)
    assert torch.equal(x, x_orig)
    torch.testing.assert_close(out_scalar, torch.log_softmax(x.float() / 0.7, dim=-1))

    out_scalar_buf = torch.empty(4, 33, dtype=torch.float32)
    ret_scalar_buf = _log_softmax_regular(x, temperature=0.7, out=out_scalar_buf)
    assert ret_scalar_buf is out_scalar_buf
    assert torch.equal(x, x_orig)
    torch.testing.assert_close(
        out_scalar_buf, torch.log_softmax(x.float() / 0.7, dim=-1)
    )

    x3 = torch.randn(2, 3, 64, dtype=dtype)
    x3_orig = x3.clone()
    temps = torch.tensor([[0.5, 1.0, 1.5], [2.0, 0.8, 1.2]], dtype=torch.float32)
    out_3d = _log_softmax_regular(x3, temperature=temps)
    assert torch.equal(x3, x3_orig)
    torch.testing.assert_close(
        out_3d,
        torch.log_softmax(x3.float() / temps.unsqueeze(-1), dim=-1),
    )

    # Exact in-place out=x for FP32 and 16-bit out_dtype.
    x_inplace = torch.randn(4, 32, dtype=dtype)
    ref_inplace = torch.log_softmax(x_inplace, dim=-1, dtype=torch.float32).to(dtype)
    ret_ip = _log_softmax_regular(
        x_inplace,
        out_dtype=None if dtype == torch.float32 else dtype,
        out=x_inplace,
    )
    assert ret_ip is x_inplace
    assert torch.equal(x_inplace, ref_inplace)

    if dtype != torch.float32:
        out_16 = _log_softmax_regular(x, out_dtype=dtype)
        assert out_16.dtype == dtype
        assert torch.equal(out_16, expected.to(dtype))

        out_16_buf = torch.empty_like(x)
        ret_16_buf = _log_softmax_regular(x, out_dtype=dtype, out=out_16_buf)
        assert ret_16_buf is out_16_buf
        assert torch.equal(out_16_buf, expected.to(dtype))

    # Empty batch returns an empty tensor with matching shape and dtype.
    empty = torch.empty(0, 33, dtype=dtype)
    empty_out = _log_softmax_regular(empty)
    assert empty_out.shape == (0, 33) and empty_out.dtype == torch.float32


@pytest.mark.cpu_only
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_log_probs_regular_numerics_and_buffers(dtype):
    torch.manual_seed(1)
    x = torch.randn(4, 33, dtype=dtype)
    x_orig = x.clone()
    ids_1d = torch.tensor([0, 17, 32, 5], dtype=torch.int64)
    ref_row = torch.log_softmax(x.float(), dim=-1)
    ref_1d = ref_row.gather(-1, ids_1d.unsqueeze(-1)).squeeze(-1)

    got_1d = _log_probs_regular(x, ids_1d)
    assert isinstance(got_1d, torch.Tensor)
    assert got_1d.dtype == torch.float32 and got_1d.shape == (4,)
    torch.testing.assert_close(got_1d, ref_1d)

    # K ids per row + return_lse + caller-owned out / lse_out + temperature.
    ids_k = torch.tensor(
        [[1, 2, 3], [0, 32, 10], [4, 5, 6], [7, 8, 9]], dtype=torch.int32
    )
    temps = torch.tensor([0.5, 1.0, 1.5, 2.0], dtype=dtype)
    scaled_ref = x.float() / temps.float().unsqueeze(-1)
    ref_lse = torch.logsumexp(scaled_ref, dim=-1)
    ref_k = torch.log_softmax(scaled_ref, dim=-1).gather(-1, ids_k.long())

    out_buf = torch.empty(4, 3, dtype=torch.float32)
    lse_buf = torch.empty(4, dtype=torch.float32)
    got_k, got_lse = _log_probs_regular(
        x,
        ids_k,
        temperature=temps,
        return_lse=True,
        out=out_buf,
        lse_out=lse_buf,
    )
    assert torch.equal(x, x_orig)
    assert got_k is out_buf and got_lse is lse_buf
    torch.testing.assert_close(got_k, ref_k)
    torch.testing.assert_close(got_lse, ref_lse)

    # Out-of-range token ids (< 0 or >= vocab_size) yield NaN without affecting valid ids.
    bad_ids = torch.tensor([-1, 3, 33, 100], dtype=torch.int64)
    got_bad = _log_probs_regular(x, bad_ids)
    assert (
        torch.isnan(got_bad[0]) and torch.isnan(got_bad[2]) and torch.isnan(got_bad[3])
    )
    assert torch.equal(got_bad[1], ref_row[1, 3])

    # Empty batch preserves shapes.
    e_x = torch.empty(0, 33, dtype=dtype)
    e_ids = torch.empty(0, 2, dtype=torch.int64)
    e_lp, e_lse = _log_probs_regular(e_x, e_ids, return_lse=True)
    assert e_lp.shape == (0, 2) and e_lse.shape == (0,)


@pytest.mark.cpu_only
def test_regular_validation():
    x = torch.randn(4, 32, dtype=torch.bfloat16)
    ids = torch.zeros(4, dtype=torch.int64)
    with pytest.raises(ValueError, match="out_dtype"):
        _log_softmax_regular(x, out_dtype=torch.float16)
    with pytest.raises(ValueError, match="positive finite"):
        _log_softmax_regular(x, temperature=0.0)
    with pytest.raises(ValueError, match="one value per row"):
        _log_softmax_regular(x, temperature=torch.ones(3))
    with pytest.raises(ValueError, match="shape"):
        _log_softmax_regular(x, out=torch.empty(5, 32, dtype=torch.float32))
    with pytest.raises(ValueError, match="lse_out needs return_lse=True"):
        _log_probs_regular(x, ids, lse_out=torch.empty(4, dtype=torch.float32))
    with pytest.raises(ValueError, match="int32 or int64"):
        _log_probs_regular(x, ids.to(torch.float32))


@pytest.mark.cpu_only
def test_dispatch_caching_and_fallback(monkeypatch):
    """Verify per-device caching, non-SM100 fallback, and SM100 unsupported-input fallback (#10091)."""
    import flashinfer.batch_invariant.sampling.api as bi_api
    import flashinfer.batch_invariant.support as bi_support
    import flashinfer.sampling as fi_sampling

    cpu_x = torch.randn(4, 33, dtype=torch.bfloat16)
    cpu_ids = torch.tensor([1, 5, 12, 30], dtype=torch.int64)

    class _FakeCudaTensor:
        """Minimal proxy forwarding regular ops to ``cpu_x`` while reporting ``is_cuda=True``."""

        is_cuda = True
        device = torch.device("cuda", 0)
        dtype = cpu_x.dtype
        shape = cpu_x.shape

    proxy = _FakeCudaTensor()
    probe_calls = []

    def _fake_is_supported(dev, archs):
        probe_calls.append(dev)
        return False

    fi_sampling._get_lse_row_entries.cache_clear()
    fi_sampling._lse_row_device_cached.cache_clear()
    bi_support._is_supported_device_cached.cache_clear()

    monkeypatch.setattr(bi_support, "is_supported_device", _fake_is_supported)
    monkeypatch.setattr(
        bi_support,
        "_check_device_cached",
        lambda dev, cls, archs: (_ for _ in ()).throw(
            bi_support.unsupported(
                cls, "compute capability 9.0", "SM100 / SM103 / SM107"
            )
        ),
    )
    monkeypatch.setattr(
        fi_sampling,
        "_log_softmax_regular",
        lambda logits,
        temperature=None,
        *,
        out_dtype=None,
        out=None: _log_softmax_regular(
            cpu_x, temperature, out_dtype=out_dtype, out=out
        ),
    )
    monkeypatch.setattr(
        fi_sampling,
        "_log_probs_regular",
        lambda logits,
        token_ids,
        temperature=None,
        *,
        return_lse=False,
        out=None,
        lse_out=None: _log_probs_regular(
            cpu_x,
            token_ids,
            temperature,
            return_lse=return_lse,
            out=out,
            lse_out=lse_out,
        ),
    )

    # Call public APIs directly (no __wrapped__) multiple times; device check runs once.
    got_lsm1 = flashinfer.sampling.log_softmax(proxy, temperature=0.8)
    got_lsm2 = flashinfer.sampling.log_softmax(proxy, out_dtype=torch.bfloat16)
    got_lp = flashinfer.sampling.log_probs(proxy, cpu_ids, temperature=0.8)
    assert len(probe_calls) == 1
    torch.testing.assert_close(got_lsm1, torch.log_softmax(cpu_x.float() / 0.8, dim=-1))
    assert torch.equal(
        got_lsm2,
        torch.log_softmax(cpu_x, dim=-1, dtype=torch.float32).to(torch.bfloat16),
    )
    torch.testing.assert_close(
        got_lp,
        torch.log_softmax(cpu_x.float() / 0.8, dim=-1)
        .gather(-1, cpu_ids.unsqueeze(-1))
        .squeeze(-1),
    )

    with pytest.raises(
        bi.BatchInvariantUnsupportedError, match="compute capability 9.0"
    ):
        flashinfer.sampling.log_softmax(proxy, batch_invariant=True)
    with pytest.raises(
        bi.BatchInvariantUnsupportedError, match="compute capability 9.0"
    ):
        flashinfer.sampling.log_probs(proxy, cpu_ids, batch_invariant=True)
    with pytest.raises(ValueError, match="pass batch_invariant=True"):
        flashinfer.sampling.log_probs(proxy, cpu_ids, top_k=5)

    # When lse.row is device-supported (SM100) but rejects an input (e.g., odd vocab > 2^21 or bad out_dtype),
    # batch_invariant=False falls back instead of leaking a "batch_invariant=True:" error message.
    fi_sampling._get_lse_row_entries.cache_clear()
    fi_sampling._lse_row_device_cached.cache_clear()
    monkeypatch.setattr(bi_support, "is_supported_device", lambda dev, archs: True)
    monkeypatch.setattr(
        bi_api,
        "log_softmax_batch_invariant",
        lambda *a, **kw: (_ for _ in ()).throw(
            bi_support.unsupported(
                "lse.row", "odd vocab > 2^21", "vocabularies up to 2^21"
            )
        ),
    )
    monkeypatch.setattr(
        bi_api,
        "log_probs_batch_invariant",
        lambda *a, **kw: (_ for _ in ()).throw(
            bi_support.unsupported(
                "lse.row", "odd vocab > 2^21", "vocabularies up to 2^21"
            )
        ),
    )

    got_sm100_fb = flashinfer.sampling.log_softmax(proxy)
    assert torch.equal(
        got_sm100_fb, torch.log_softmax(cpu_x, dim=-1, dtype=torch.float32)
    )
    got_lp_sm100_fb = flashinfer.sampling.log_probs(proxy, cpu_ids)
    torch.testing.assert_close(
        got_lp_sm100_fb,
        torch.log_softmax(cpu_x.float(), dim=-1)
        .gather(-1, cpu_ids.unsqueeze(-1))
        .squeeze(-1),
    )

    with pytest.raises(ValueError) as exc_info:
        flashinfer.sampling.log_softmax(proxy, out_dtype=torch.float16)
    assert "batch_invariant=True" not in str(exc_info.value)

    fi_sampling._get_lse_row_entries.cache_clear()
    fi_sampling._lse_row_device_cached.cache_clear()
    bi_support._is_supported_device_cached.cache_clear()
