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
def test_log_softmax_regular(dtype):
    torch.manual_seed(0)
    x = torch.randn(4, 33, dtype=dtype)
    x_orig = x.clone()
    expected = torch.log_softmax(x, dim=-1, dtype=torch.float32)

    out = _log_softmax_regular(x)
    assert out.dtype == torch.float32 and torch.equal(out, expected)

    out_buf = torch.empty(4, 33, dtype=torch.float32)
    assert _log_softmax_regular(x, out=out_buf) is out_buf
    assert torch.equal(out_buf, expected)

    # In-place out=x (FP32 and 16-bit out_dtype).
    x_ip = torch.randn(4, 32, dtype=dtype)
    ref_ip = torch.log_softmax(x_ip, dim=-1, dtype=torch.float32).to(dtype)
    out_dt = None if dtype == torch.float32 else dtype
    assert _log_softmax_regular(x_ip, out_dtype=out_dt, out=x_ip) is x_ip
    assert torch.equal(x_ip, ref_ip)

    # Transposed 2-D and permuted 3-D logits with scalar and per-row temperatures.
    xt = torch.randn(33, 4, dtype=dtype).t()
    xp = torch.randn(3, 64, 2, dtype=dtype).permute(2, 0, 1)
    temps_2d = torch.tensor([0.5, 1.0, 1.5, 2.0], dtype=dtype)
    temps_3d = torch.tensor([[0.5, 1.0, 1.5], [2.0, 0.8, 1.2]], dtype=dtype)
    for inp, row_t in ((x, temps_2d), (xt, temps_2d), (xp, temps_3d)):
        inp_orig = inp.clone()
        for t in (0.7, row_t):
            ref = torch.log_softmax(
                inp.float() / (t if isinstance(t, float) else t.float().unsqueeze(-1)),
                dim=-1,
            )
            torch.testing.assert_close(_log_softmax_regular(inp, temperature=t), ref)
            buf = torch.empty(inp.shape, dtype=torch.float32)
            assert _log_softmax_regular(inp, temperature=t, out=buf) is buf
            torch.testing.assert_close(buf, ref)
            if dtype != torch.float32:
                got_16 = _log_softmax_regular(inp, temperature=t, out_dtype=dtype)
                assert got_16.dtype == dtype
                torch.testing.assert_close(got_16, ref.to(dtype))
        assert torch.equal(inp, inp_orig)
    assert torch.equal(x, x_orig)

    # Empty batch.
    assert _log_softmax_regular(torch.empty(0, 33, dtype=dtype)).shape == (0, 33)

    # Grad-tracked logits (leaf and non-leaf) match SM100 no-grad semantics.
    xg_leaf = torch.randn(4, 32, dtype=dtype, requires_grad=True)
    xg_nonleaf = (xg_leaf * 1.25)
    t_grad = torch.tensor([0.5, 1.0, 1.5, 2.0], dtype=dtype, requires_grad=True)
    ref_g = torch.log_softmax(xg_nonleaf.detach().float() / 0.7, dim=-1)
    got_g = _log_softmax_regular(xg_nonleaf, temperature=0.7)
    assert not got_g.requires_grad
    torch.testing.assert_close(got_g, ref_g)
    buf_g = torch.empty(4, 32, dtype=torch.float32)
    assert _log_softmax_regular(xg_nonleaf, temperature=t_grad, out=buf_g) is buf_g
    assert not buf_g.requires_grad
    torch.testing.assert_close(
        buf_g,
        torch.log_softmax(xg_nonleaf.detach().float() / t_grad.detach().float().unsqueeze(-1), dim=-1),
    )
    xg_ip = (torch.randn(4, 32, dtype=dtype, requires_grad=True) * 1.25)
    ref_ip_g = torch.log_softmax(xg_ip.detach().float() / 0.7, dim=-1).to(dtype)
    assert _log_softmax_regular(xg_ip, temperature=0.7, out_dtype=out_dt, out=xg_ip) is xg_ip
    torch.testing.assert_close(xg_ip.detach(), ref_ip_g)


@pytest.mark.cpu_only
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_log_probs_regular(dtype):
    torch.manual_seed(1)
    x = torch.randn(4, 33, dtype=dtype)
    xt = torch.randn(33, 4, dtype=dtype).t()
    xp = torch.randn(3, 64, 2, dtype=dtype).permute(2, 0, 1)
    temps_2d = torch.tensor([0.5, 1.0, 1.5, 2.0], dtype=dtype)
    temps_3d = torch.tensor([[0.5, 1.0, 1.5], [2.0, 0.8, 1.2]], dtype=dtype)
    ids_k = torch.tensor([[1, 2], [0, 32], [4, 5], [7, 8]], dtype=torch.int32)
    ids_3d = torch.tensor([[1, 20, 63], [0, 31, 42]], dtype=torch.int64)

    for inp, row_t, ids in (
        (x, temps_2d, ids_k),
        (xt, temps_2d, ids_k),
        (xp, temps_3d, ids_3d),
    ):
        inp_orig = inp.clone()
        for t in (None, 0.7, row_t):
            scaled = inp.float() if t is None else inp.float() / (
                t if isinstance(t, float) else t.float().unsqueeze(-1)
            )
            ref_lse = torch.logsumexp(scaled, dim=-1)
            ref_row = torch.log_softmax(scaled, dim=-1)
            ref_lp = (
                ref_row.gather(-1, ids.long())
                if ids.dim() == inp.dim()
                else ref_row.gather(-1, ids.long().unsqueeze(-1)).squeeze(-1)
            )
            out_buf = torch.empty(ids.shape, dtype=torch.float32)
            lse_buf = torch.empty(inp.shape[:-1], dtype=torch.float32)
            got_lp, got_lse = _log_probs_regular(
                inp,
                ids,
                temperature=t,
                return_lse=True,
                out=out_buf,
                lse_out=lse_buf,
            )
            assert got_lp is out_buf and got_lse is lse_buf
            torch.testing.assert_close(got_lp, ref_lp)
            torch.testing.assert_close(got_lse, ref_lse)
        assert torch.equal(inp, inp_orig)

    # Out-of-range token ids yield NaN; empty batch preserves shapes.
    bad_ids = torch.tensor([-1, 3, 33, 100], dtype=torch.int64)
    got_bad = _log_probs_regular(x, bad_ids)
    assert torch.isnan(got_bad[0]) and torch.isnan(got_bad[2]) and torch.isnan(got_bad[3])
    assert torch.equal(got_bad[1], torch.log_softmax(x.float(), dim=-1)[1, 3])

    e_lp, e_lse = _log_probs_regular(
        torch.empty(0, 33, dtype=dtype), torch.empty(0, 2, dtype=torch.int64), return_lse=True
    )
    assert e_lp.shape == (0, 2) and e_lse.shape == (0,)

    # Grad-tracked logits and temperature.
    xg = (torch.randn(4, 33, dtype=dtype, requires_grad=True) * 1.1)
    t_grad = torch.tensor([0.5, 1.0, 1.5, 2.0], dtype=dtype, requires_grad=True)
    got_lp_g, got_lse_g = _log_probs_regular(xg, ids_k, temperature=t_grad, return_lse=True)
    assert not got_lp_g.requires_grad and not got_lse_g.requires_grad
    scaled_g = xg.detach().float() / t_grad.detach().float().unsqueeze(-1)
    torch.testing.assert_close(got_lp_g, torch.log_softmax(scaled_g, dim=-1).gather(-1, ids_k.long()))
    torch.testing.assert_close(got_lse_g, torch.logsumexp(scaled_g, dim=-1))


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
        is_cuda = True
        device = torch.device("cuda", 0)
        dtype = cpu_x.dtype
        shape = cpu_x.shape

    import flashinfer.utils as fi_utils

    proxy = _FakeCudaTensor()
    probe_calls = []

    def _clear_caches():
        fi_sampling._get_lse_row_entries.cache_clear()
        bi_support._is_supported_device_cached.cache_clear()

    _clear_caches()
    monkeypatch.setattr(
        fi_utils,
        "get_compute_capability",
        lambda dev: (probe_calls.append(dev), (9, 0))[1],
    )
    monkeypatch.setattr(
        bi_support,
        "_check_device_cached",
        lambda dev, cls, archs: (_ for _ in ()).throw(
            bi_support.unsupported(cls, "compute capability 9.0", "SM100 / SM103 / SM107")
        ),
    )
    monkeypatch.setattr(
        fi_sampling,
        "_log_softmax_regular",
        lambda logits, temperature=None, *, out_dtype=None, out=None: _log_softmax_regular(
            cpu_x, temperature, out_dtype=out_dtype, out=out
        ),
    )
    monkeypatch.setattr(
        fi_sampling,
        "_log_probs_regular",
        lambda logits, token_ids, temperature=None, *, return_lse=False, out=None, lse_out=None: _log_probs_regular(
            cpu_x, token_ids, temperature, return_lse=return_lse, out=out, lse_out=lse_out
        ),
    )

    # Non-SM100 fallback caches the device probe; batch_invariant=True still raises.
    torch.testing.assert_close(
        flashinfer.sampling.log_softmax(proxy, temperature=0.8),
        torch.log_softmax(cpu_x.float() / 0.8, dim=-1),
    )
    torch.testing.assert_close(
        flashinfer.sampling.log_probs(proxy, cpu_ids, temperature=0.8),
        torch.log_softmax(cpu_x.float() / 0.8, dim=-1).gather(-1, cpu_ids.unsqueeze(-1)).squeeze(-1),
    )
    assert len(probe_calls) == 1
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="compute capability 9.0"):
        flashinfer.sampling.log_softmax(proxy, batch_invariant=True)
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="compute capability 9.0"):
        flashinfer.sampling.log_probs(proxy, cpu_ids, batch_invariant=True)
    with pytest.raises(ValueError, match="pass batch_invariant=True"):
        flashinfer.sampling.log_probs(proxy, cpu_ids, top_k=5)

    # SM100 supported device but input outside lse.row falls back without leaking batch_invariant=True error.
    _clear_caches()
    monkeypatch.setattr(bi_support, "is_supported_device", lambda dev, archs: True)
    err = bi_support.unsupported("lse.row", "odd vocab > 2^21", "vocabularies up to 2^21")
    monkeypatch.setattr(bi_api, "log_softmax_batch_invariant", lambda *a, **kw: (_ for _ in ()).throw(err))
    monkeypatch.setattr(bi_api, "log_probs_batch_invariant", lambda *a, **kw: (_ for _ in ()).throw(err))

    assert torch.equal(
        flashinfer.sampling.log_softmax(proxy),
        torch.log_softmax(cpu_x, dim=-1, dtype=torch.float32),
    )
    torch.testing.assert_close(
        flashinfer.sampling.log_probs(proxy, cpu_ids),
        torch.log_softmax(cpu_x.float(), dim=-1).gather(-1, cpu_ids.unsqueeze(-1)).squeeze(-1),
    )
    with pytest.raises(ValueError) as exc_info:
        flashinfer.sampling.log_softmax(proxy, out_dtype=torch.float16)
    assert "batch_invariant=True" not in str(exc_info.value)

    _clear_caches()
