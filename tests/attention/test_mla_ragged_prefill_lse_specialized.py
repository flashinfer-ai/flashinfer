"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Tests for the SM103 "specialized" LSE-emitting ragged MLA prefill backend
of trtllm_ragged_attention_deepseek: out + base-2 LSE correctness vs an
fp32 reference at measured non-causal serving classes, backend-dispatch
semantics (auto routes return_lse=True on-allowlist; return_lse=False keeps
stock; causal calls keep stock; explicit never swapped; kill switch), the
uniform CUDA-graph capture bail, and GPU-free host-guard regressions driven
by tensor metadata only (operand devices, non-finite and non-scalar scales,
aliasing, integer arguments).
"""

import contextlib
import math
import os
from unittest import mock

import pytest
import torch

import flashinfer.mla_ragged_prefill_dsr1_cuda as spec_mod
from flashinfer.prefill import (
    ragged_attention_deepseek,
    trtllm_ragged_attention_deepseek,
)

requires_sm103 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="the specialized LSE ragged MLA prefill kernel is SM103-only",
)

HQ, D_QK, D_V = 12, 192, 128
SCALE = float(D_QK) ** -0.5
LOG2E = 1.4426950408889634


def _make_lens(total, n, mx):
    if n == 1:
        return [total]
    rest = total - mx
    base, rem = divmod(rest, n - 1)
    return [mx] + [base + (1 if i < rem else 0) for i in range(n - 1)]


def _cu(lens, dev):
    cu = [0]
    for ln in lens:
        cu.append(cu[-1] + ln)
    return torch.tensor(cu, dtype=torch.int32, device=dev)


def _randn_fp8(shape, g, dev, scale=0.5):
    out = torch.empty(shape, dtype=torch.float8_e4m3fn, device=dev)
    flat = out.view(-1, shape[-1])
    step = max(1, (1 << 22) // max(shape[-1], 1))
    for i in range(0, flat.shape[0], step):
        n = min(step, flat.shape[0] - i)
        flat[i : i + n] = (
            torch.randn((n, shape[-1]), generator=g, device=dev) * scale
        ).to(torch.float8_e4m3fn)
    return out


def _make_inputs(B, TQ, TKV, MAXQ, MAXKV, causal, seed=0):
    dev = torch.device("cuda")
    q_lens = _make_lens(TQ, B, MAXQ)
    kv_lens = q_lens if causal else _make_lens(TKV, B, MAXKV)
    g = torch.Generator(device=dev).manual_seed(seed)
    return dict(
        q=_randn_fp8((TQ, HQ, D_QK), g, dev),
        k=_randn_fp8((TKV, HQ, D_QK), g, dev),
        v=_randn_fp8((TKV, HQ, D_V), g, dev),
        q_lens=torch.tensor(q_lens, dtype=torch.int32, device=dev),
        kv_lens=torch.tensor(kv_lens, dtype=torch.int32, device=dev),
        cu_q=_cu(q_lens, dev),
        cu_kv=_cu(kv_lens, dev),
        max_q_len=MAXQ,
        max_kv_len=MAXKV,
        causal=bool(causal),
        B=B,
    )


def _reference(inp):
    """fp32 ragged MLA prefill; returns (out bf16, lse fp32 base-2 with the
    bmm1 scale in the exponent — the return_lse=True convention)."""
    dev = inp["q"].device
    causal = inp["causal"]
    cuq = inp["cu_q"].to(torch.int64).tolist()
    cuk = inp["cu_kv"].to(torch.int64).tolist()
    outs, lses = [], []
    for r in range(inp["B"]):
        q0, q1 = cuq[r], cuq[r + 1]
        k0, k1 = cuk[r], cuk[r + 1]
        n, L = q1 - q0, k1 - k0
        kf = inp["k"][k0:k1].to(torch.float32)
        vf = inp["v"][k0:k1].to(torch.float32)
        step = max(1, (1 << 22) // max(L, 1))
        for i in range(0, n, step):
            j = min(n, i + step)
            qf = inp["q"][q0 + i : q0 + j].to(torch.float32)
            sc = torch.einsum("qhd,lhd->qhl", qf, kf) * SCALE
            if causal:
                # the n queries are the LAST n positions of the L-key context
                pos = torch.arange(i, j, device=dev) + (L - n)
                l_idx = torch.arange(L, device=dev)
                sc = sc.masked_fill(
                    l_idx.view(1, 1, -1) > pos.view(-1, 1, 1), float("-inf")
                )
            lses.append(torch.logsumexp(sc, dim=-1) * LOG2E)
            outs.append(torch.einsum("qhl,lhd->qhd", torch.softmax(sc, dim=-1), vf))
    return (torch.cat(outs, 0).to(torch.bfloat16), torch.cat(lses, 0).to(torch.float32))


_WS = {}


def _ws():
    if "b" not in _WS:
        _WS["b"] = torch.zeros(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    return _WS["b"]


def _api(inp, backend="auto", return_lse=True, out=None):
    # the generic front is the ONLY surface exposing the specialized
    # backend (the vendor-named entry stays stock)
    return ragged_attention_deepseek(
        query=inp["q"],
        key=inp["k"],
        value=inp["v"],
        workspace_buffer=_ws(),
        seq_lens=inp["kv_lens"],
        max_q_len=inp["max_q_len"],
        max_kv_len=inp["max_kv_len"],
        bmm1_scale=SCALE,
        bmm2_scale=1.0,
        o_sf_scale=1.0,
        batch_size=inp["B"],
        window_left=-1,
        cum_seq_lens_q=inp["cu_q"],
        cum_seq_lens_kv=inp["cu_kv"],
        enable_pdl=False,
        is_causal=inp["causal"],
        return_lse=return_lse,
        out=out,
        backend=backend,
    )


def _check(o, l, gold_o, gold_l, out_atol, out_cap, lse_atol, lse_cap):
    do = (o.float() - gold_o.float()).abs()
    assert (
        float((do <= out_atol + 0.05 * gold_o.float().abs()).float().mean()) >= 0.99
    ), float(do.max())
    assert float(do.max()) <= out_cap
    dl = (l - gold_l).abs()
    assert float((dl <= lse_atol).float().mean()) >= 0.99, float(dl.max())
    assert float(dl.max()) <= lse_cap


# (B, TQ, TKV, MAXQ, MAXKV, causal, out_atol, out_cap, lse_atol, lse_cap) —
# tolerances are the measured-class authored bounds (std-audited).
CASES = [
    (1, 128, 12416, 128, 12416, 0, 0.0016, 0.0048, 0.0019, 0.0057),
    (1, 256, 15872, 256, 15872, 0, 0.0014, 0.0042, 0.0018, 0.0054),
]


@requires_sm103
@pytest.mark.parametrize("B,TQ,TKV,MAXQ,MAXKV,causal,oa,oc,la,lc", CASES)
def test_specialized_correct_and_routed(
    B, TQ, TKV, MAXQ, MAXKV, causal, oa, oc, la, lc
):
    inp = _make_inputs(B, TQ, TKV, MAXQ, MAXKV, causal, seed=21)
    gold_o, gold_l = _reference(inp)
    before = dict(spec_mod.DISPATCH_STATS)
    o, l = _api(inp)
    assert spec_mod.DISPATCH_STATS["specialized"] == before["specialized"] + 1, (
        spec_mod.LAST_FALLBACK_REASONS
    )
    _check(o, l, gold_o, gold_l, oa, oc, la, lc)
    o2, l2 = _api(inp, backend="specialized")
    assert torch.equal(o, o2) and torch.equal(l, l2)


@requires_sm103
def test_dispatch_semantics():
    inp = _make_inputs(1, 128, 12416, 128, 12416, 0, seed=3)
    # return_lse=False keeps the stock path (per-measured-row routing)
    before = dict(spec_mod.DISPATCH_STATS)
    _api(inp, return_lse=False)
    assert spec_mod.DISPATCH_STATS["specialized"] == before["specialized"]
    assert "lse_not_requested" in spec_mod.LAST_FALLBACK_REASONS
    with pytest.raises(ValueError, match="fallback_reasons"):
        _api(inp, backend="specialized", return_lse=False)
    # off-allowlist shape stays stock; explicit raises
    off = _make_inputs(1, 128, 8192, 128, 8192, 0, seed=5)
    before = dict(spec_mod.DISPATCH_STATS)
    _api(off)
    assert spec_mod.DISPATCH_STATS["specialized"] == before["specialized"]
    assert "shape_not_in_measured_allowlist" in spec_mod.LAST_FALLBACK_REASONS
    with pytest.raises(ValueError, match="fallback_reasons"):
        _api(off, backend="specialized")
    # kill switch restores stock on an allowlisted call
    os.environ[spec_mod.KILL_SWITCH_ENV] = "1"
    try:
        before = dict(spec_mod.DISPATCH_STATS)
        o, l = _api(inp)
        assert spec_mod.DISPATCH_STATS["specialized"] == before["specialized"]
        assert spec_mod.LAST_FALLBACK_REASONS[0].startswith("kill_switch")
        gold_o, gold_l = _reference(inp)
        _check(o, l, gold_o, gold_l, 0.0048, 0.02, 0.01, 0.05)  # sanity bound
        with pytest.raises(ValueError, match="fallback_reasons"):
            _api(inp, backend="specialized")
    finally:
        os.environ.pop(spec_mod.KILL_SWITCH_ENV, None)


@requires_sm103
@pytest.mark.parametrize(
    "TQ,TKV",
    [(128, 12416), (256, 15872), (2101, 66304)],
)
@pytest.mark.parametrize("frac", ["half", "17", "128"])
def test_runtime_kv_extent_shorter_than_buffer(TQ, TKV, frac):
    # Capacity-reuse form of an allowlisted class: K/V sized to the class's
    # full capacity while cu_kv/seq_lens describe a shorter active prefix.
    # The specialized route must honor the runtime extent; the inactive tail
    # (poisoned with V=1 here) must not contribute to the output or the LSE.
    dev = torch.device("cuda")
    active = TKV // 2 + 17 if frac == "half" else int(frac)
    q = torch.zeros((TQ, HQ, D_QK), dtype=torch.float8_e4m3fn, device=dev)
    k = torch.zeros((TKV, HQ, D_QK), dtype=torch.float8_e4m3fn, device=dev)
    v = torch.ones((TKV, HQ, D_V), device=dev).to(torch.float8_e4m3fn)
    v[:active] = -0.5
    inp = dict(
        q=q,
        k=k,
        v=v,
        kv_lens=torch.tensor([active], dtype=torch.int32, device=dev),
        cu_q=_cu([TQ], dev),
        cu_kv=_cu([active], dev),
        max_q_len=TQ,
        max_kv_len=TKV,
        B=1,
        causal=0,
    )
    before = dict(spec_mod.DISPATCH_STATS)
    o, l = _api(inp)
    assert spec_mod.DISPATCH_STATS["specialized"] == before["specialized"] + 1, (
        spec_mod.LAST_FALLBACK_REASONS
    )
    # Only inactive V changes. With zero logits the exact prefix mean is
    # -0.5, not an empty-split zero, and base-2 LSE counts active keys.
    gold_lse = torch.log2(torch.tensor(float(active))).item()
    torch.testing.assert_close(
        o.float(), torch.full_like(o.float(), -0.5), atol=0.001, rtol=0
    )
    torch.testing.assert_close(l, torch.full_like(l, gold_lse), atol=0.02, rtol=0)
    v[active:].fill_(float("nan"))
    o_nan, l_nan = _api(inp)
    assert spec_mod.DISPATCH_STATS["specialized"] == before["specialized"] + 2, (
        spec_mod.LAST_FALLBACK_REASONS
    )
    assert torch.equal(o_nan, o) and torch.equal(l_nan, l)


@requires_sm103
@pytest.mark.parametrize(
    "q_live,kv_live",
    [
        (8064, 16128),  # live q shorter than live kv in 16128-row buffers
        (16128, 16128),  # exact-equal, full buffers
        (8000, 8000),  # equal, shorter than the buffers
    ],
)
def test_causal_calls_keep_stock(q_live, kv_live):
    # The specialized kernel has no causal route. Every causal call,
    # whatever its live lengths, is served by the stock path under "auto"
    # (checked against the fp32 reference, where the queries are the last
    # q_live positions of the kv_live-key context) and refused by the
    # explicit backend.
    inp = _make_inputs(1, 16128, 16128, 16128, 16128, 1, seed=9)
    dev = inp["q"].device
    inp["cu_q"] = _cu([q_live], dev)
    inp["cu_kv"] = _cu([kv_live], dev)
    inp["kv_lens"] = torch.tensor([kv_live], dtype=torch.int32, device=dev)
    gold_o, gold_l = _reference(inp)
    before = dict(spec_mod.DISPATCH_STATS)
    o, l = _api(inp)
    assert spec_mod.DISPATCH_STATS["specialized"] == before["specialized"]
    assert spec_mod.DISPATCH_STATS["fallback"] == before["fallback"] + 1
    assert spec_mod.LAST_FALLBACK_REASONS == ["causal_not_supported"]
    o, l = o[:q_live].clone(), l[:q_live].clone()
    # Stock-path bounds. The out cap allows one bf16 output step (0.031) on
    # the rows with a one- or two-key context, whose values exceed 2.
    _check(o, l, gold_o, gold_l, 0.0048, 0.037, 0.01, 0.05)
    so, sl = _api(inp, backend="trtllm")
    assert torch.equal(o, so[:q_live]) and torch.equal(l, sl[:q_live])
    with pytest.raises(ValueError, match="causal_not_supported"):
        _api(inp, backend="specialized")
    assert spec_mod.DISPATCH_STATS["specialized"] == before["specialized"]


def test_allowlist_has_no_causal_class():
    # GPU-free: the allowlist carries (batch, total_q, total_kv, max_q_len,
    # max_kv_len) tuples for non-causal classes only.
    assert len(spec_mod.ALLOWLIST) == 13
    assert all(len(sig) == 5 for sig in spec_mod.ALLOWLIST)


@requires_sm103
def test_auto_falls_back_when_module_unavailable():
    # A failed specialized-module build/load (e.g. a cache-only deployment
    # without the compiled artifact) must be a fallback reason under "auto",
    # not an exception: the stock path serves the same call.  The failure is
    # cached, so the build is attempted once, not per call.  An explicit
    # backend="specialized" call still raises, with the reason included.
    inp = _make_inputs(1, 128, 12416, 128, 12416, 0, seed=11)
    gold_o, gold_l = _reference(inp)

    def _boom():
        raise RuntimeError("specialized module not in the JIT cache")

    before = dict(spec_mod.DISPATCH_STATS)
    saved_failure = spec_mod._MODULE_LOAD_FAILURE
    spec_mod._MODULE_LOAD_FAILURE = None
    try:
        with mock.patch.object(
            spec_mod, "get_mla_ragged_prefill_dsr1_module", side_effect=_boom
        ) as loader:
            o, l = _api(inp)
            assert spec_mod.DISPATCH_STATS["specialized"] == before["specialized"]
            assert any(
                r.startswith("specialized_module_unavailable:")
                for r in spec_mod.LAST_FALLBACK_REASONS
            ), spec_mod.LAST_FALLBACK_REASONS
            _check(o, l, gold_o, gold_l, 0.0048, 0.02, 0.01, 0.05)  # stock served
            _api(inp)
            assert loader.call_count == 1  # cached failure: one build attempt
            with pytest.raises(ValueError, match="specialized_module_unavailable"):
                _api(inp, backend="specialized")
    finally:
        spec_mod._MODULE_LOAD_FAILURE = saved_failure
    # with the real module restored, auto serves specialized again
    before = dict(spec_mod.DISPATCH_STATS)
    _api(inp)
    assert spec_mod.DISPATCH_STATS["specialized"] == before["specialized"] + 1


@requires_sm103
def test_deterministic():
    inp = _make_inputs(1, 256, 15872, 256, 15872, 0, seed=7)
    o1, l1 = _api(inp)
    o2, l2 = _api(inp)
    o3, l3 = _api(inp)
    assert torch.equal(o1, o2) and torch.equal(o2, o3)
    assert torch.equal(l1, l2) and torch.equal(l2, l3)


@requires_sm103
def test_graph_capture_bails_to_stock():
    # The specialized route uniformly bails under CUDA-graph capture (the
    # stock path serves capture); verify the guard reports the bail reason.
    inp = _make_inputs(1, 128, 12416, 128, 12416, 0, seed=9)
    with mock.patch.object(
        torch.cuda, "is_current_stream_capturing", return_value=True
    ):
        reasons = spec_mod.supported_with_reasons(
            inp["q"],
            inp["k"],
            inp["v"],
            _ws(),
            inp["kv_lens"],
            inp["max_q_len"],
            inp["max_kv_len"],
            inp["cu_q"],
            inp["cu_kv"],
            inp["B"],
            None,
            extras=dict(
                is_causal=False,
                return_lse=True,
                lse=None,
                window_left=-1,
                attention_sinks=None,
                skip_softmax_threshold_scale_factor=None,
                sage_attn_sfs=(),
                num_elts_per_sage_attn_blk=(),
                use_fp16_softmax=None,
                uses_spcompress=None,
                q_seq_lens_cpu=None,
                kv_seq_lens_cpu=None,
                bmm1_scale=SCALE,
                bmm2_scale=1.0,
                o_sf_scale=1.0,
            ),
        )
    assert reasons == ["cuda_graph_capture_bail"]


@requires_sm103
def test_generalized_entry_parity_and_dispatch():
    """ragged_attention_deepseek is a front over NAMED real backends:
    "specialized" links directly to the agent-generated kernel, "trtllm"/
    "cute-dsl" are the trtllm-named entry's paths, "auto" only selects
    among names; return_lse semantics preserved."""
    from flashinfer.prefill import (
        RAGGED_DEEPSEEK_BACKENDS,
        ragged_attention_deepseek,
    )

    assert RAGGED_DEEPSEEK_BACKENDS == ("auto", "specialized", "trtllm", "cute-dsl")
    inp = _make_inputs(1, 128, 12416, 128, 12416, 0, seed=17)
    kwargs = dict(
        query=inp["q"],
        key=inp["k"],
        value=inp["v"],
        workspace_buffer=_ws(),
        seq_lens=inp["kv_lens"],
        max_q_len=inp["max_q_len"],
        max_kv_len=inp["max_kv_len"],
        bmm1_scale=SCALE,
        bmm2_scale=1.0,
        o_sf_scale=1.0,
        batch_size=inp["B"],
        window_left=-1,
        cum_seq_lens_q=inp["cu_q"],
        cum_seq_lens_kv=inp["cu_kv"],
        enable_pdl=False,
        is_causal=inp["causal"],
        return_lse=True,
    )
    # "auto" selects "specialized" on its allowlist (dispatch stats move)
    before = dict(spec_mod.DISPATCH_STATS)
    gen_o, gen_l = ragged_attention_deepseek(**kwargs)
    assert spec_mod.DISPATCH_STATS["specialized"] == before["specialized"] + 1
    # the direct specialized name produces the same bits
    spec_o, spec_l = ragged_attention_deepseek(**{**kwargs, "backend": "specialized"})
    assert torch.equal(spec_o, gen_o) and torch.equal(spec_l, gen_l)
    # the named "trtllm" backend equals the entry's trtllm-gen path
    stock_o, stock_l = ragged_attention_deepseek(**{**kwargs, "backend": "trtllm"})
    ds_o, ds_l = _api(inp, backend="trtllm")
    assert torch.equal(stock_o, ds_o) and torch.equal(stock_l, ds_l)
    # the vendor-named entry stays STOCK: it never routes to the
    # specialized kernel. (Stock behavior treats any non-"cute-dsl" name
    # as the trtllm-gen path — unchanged by this PR.)
    before = dict(spec_mod.DISPATCH_STATS)
    ev_o, ev_l = trtllm_ragged_attention_deepseek(
        **{**kwargs, "backend": "specialized"}
    )
    assert spec_mod.DISPATCH_STATS["specialized"] == before["specialized"]
    assert torch.equal(ev_o, ds_o) and torch.equal(ev_l, ds_l)
    # return_lse=False leaves the specialized allowlist: "auto" must select
    # "trtllm" (no behavior of its own) and match the entry at the SAME args
    before = dict(spec_mod.DISPATCH_STATS)
    gen_only = ragged_attention_deepseek(**{**kwargs, "return_lse": False})
    assert spec_mod.DISPATCH_STATS["specialized"] == before["specialized"]
    direct_only = _api(inp, return_lse=False)
    assert torch.equal(gen_only, direct_only)
    # explicit "specialized" off-allowlist raises; invalid name raises
    with pytest.raises(ValueError, match="fallback_reasons"):
        ragged_attention_deepseek(
            **{**kwargs, "backend": "specialized", "return_lse": False}
        )
    with pytest.raises(ValueError, match="backend must be one of"):
        ragged_attention_deepseek(**{**kwargs, "backend": "bogus"})


@requires_sm103
def test_uniform_attention_unbiased():
    """Adversarial uniform-attention construction (the former disclosure):
    constant k, v == 1 exactly, constant q scanned across three octaves of
    the internal weight scale, so every attention weight is identical and
    the exact output is v's row-mean (== 1).  Before the non-causal routes
    normalized by the quantized-weight sum this construction showed a
    systematic PV bias up to ~4.7% (the e4m3 numerator against the exact
    normalizer); with the output normalizer built from the SAME e4m3
    weights the numerator uses, the ratio is exact for uniform rows and the
    worst bias over the scan must collapse to output-rounding level.  The
    LSE keeps the exact sum and must stay within the class bound."""
    dev = torch.device("cuda")
    B, TQ, TKV, MAXQ, MAXKV = 1, 128, 12416, 128, 12416
    inp = _make_inputs(B, TQ, TKV, MAXQ, MAXKV, 0, seed=5)
    worst_bias, worst_lse = 0.0, 0.0
    for i in range(25):
        cq = 0.30 + 0.0125 * i
        inp["q"] = torch.full((TQ, HQ, D_QK), cq, device=dev).to(torch.float8_e4m3fn)
        inp["k"] = torch.full((TKV, HQ, D_QK), 0.5, device=dev).to(torch.float8_e4m3fn)
        inp["v"] = torch.full((TKV, HQ, D_V), 1.0, device=dev).to(torch.float8_e4m3fn)
        gold_o, gold_l = _reference(inp)
        o, l = _api(inp, backend="specialized")
        rel = float(((o.float() - gold_o.float()).abs() / gold_o.float().abs()).max())
        worst_bias = max(worst_bias, rel)
        worst_lse = max(worst_lse, float((l - gold_l).abs().max()))
    assert worst_bias <= 0.01, worst_bias  # was ~4.7% before the fix
    assert worst_lse <= 0.0057, worst_lse  # the class lse cap (unchanged)


# ---------------------------------------------------------------------------
# GPU-free host-guard regressions. The operands are metadata stand-ins (no
# storage, no kernel launch); the SM103 probe, the module load and the launch
# are stubbed, so these run on any machine.
# ---------------------------------------------------------------------------


class _Meta:
    """Tensor metadata as the host guard reads it."""

    def __init__(self, shape, dtype, ptr, device="cuda:0"):
        self.shape = torch.Size(shape)
        self.dtype = dtype
        self.device = torch.device(device)
        self._ptr = ptr

    @property
    def is_cuda(self):
        return self.device.type == "cuda"

    def dim(self):
        return len(self.shape)

    def is_contiguous(self):
        return True

    def data_ptr(self):
        return self._ptr


_META_TQ, _META_TKV = 128, 12416
_OPERANDS = (
    "query",
    "key",
    "value",
    "workspace_buffer",
    "seq_lens",
    "cum_seq_lens_q",
    "cum_seq_lens_kv",
    "out",
    "lse",
)
_SCALE_ARGS = ("bmm1_scale", "bmm2_scale", "o_sf_scale")
_SCALE_GOOD = dict(bmm1_scale=SCALE, bmm2_scale=1.0, o_sf_scale=1.0)


def _meta_call(**over):
    """An admitted call of class (1, 128, 12416, 128, 12416): all operands on
    cuda:0, 16B-aligned, 4 GiB apart. ``over`` replaces operands, scalar
    arguments or extras entries."""
    f8, gib = torch.float8_e4m3fn, 1 << 32
    ops = dict(
        query=_Meta((_META_TQ, HQ, D_QK), f8, 1 * gib),
        key=_Meta((_META_TKV, HQ, D_QK), f8, 2 * gib),
        value=_Meta((_META_TKV, HQ, D_V), f8, 3 * gib),
        workspace_buffer=_Meta((1 << 28,), torch.uint8, 4 * gib),
        seq_lens=_Meta((1,), torch.int32, 5 * gib),
        cum_seq_lens_q=_Meta((2,), torch.int32, 6 * gib),
        cum_seq_lens_kv=_Meta((2,), torch.int32, 7 * gib),
        out=_Meta((_META_TQ, HQ, D_V), torch.bfloat16, 8 * gib),
        lse=_Meta((_META_TQ, HQ), torch.float32, 9 * gib),
    )
    scalars = dict(max_q_len=_META_TQ, max_kv_len=_META_TKV, batch_size=1)
    extras = dict(
        is_causal=False,
        return_lse=True,
        enable_pdl=False,
        window_left=-1,
        attention_sinks=None,
        skip_softmax_threshold_scale_factor=None,
        sage_attn_sfs=(None, None, None, None),
        num_elts_per_sage_attn_blk=(0, 0, 0, 0),
        use_fp16_softmax=None,
        uses_spcompress=None,
        q_seq_lens_cpu=None,
        kv_seq_lens_cpu=None,
        skip_all_rows_active_check=True,
        **_SCALE_GOOD,
    )
    for k, v in over.items():
        (ops if k in ops else scalars if k in scalars else extras)[k] = v
    extras["lse"] = ops.pop("lse")
    return dict(**ops, **scalars, extras=extras)


def _moved(name, device):
    """The admitted call with one operand's metadata on another device."""
    base = _meta_call()
    t = base["extras"]["lse"] if name == "lse" else base[name]
    return _meta_call(**{name: _Meta(t.shape, t.dtype, t.data_ptr(), device)})


@contextlib.contextmanager
def _stubbed_sm103():
    """SM103 host environment without a GPU: no capture, capability (10, 3),
    a loaded module whose size model asks for 1 KiB, and a recorded launch."""
    module = mock.Mock()
    module.mla_ragged_prefill_dsr1_workspace_bytes.return_value = 1024
    with contextlib.ExitStack() as st:
        st.enter_context(mock.patch.dict(os.environ))
        os.environ.pop(spec_mod.KILL_SWITCH_ENV, None)
        for target, name, kw in (
            (torch.cuda, "is_current_stream_capturing", dict(return_value=False)),
            (torch.cuda, "device", dict(side_effect=contextlib.nullcontext)),
            (torch.cuda, "get_device_capability", dict(return_value=(10, 3))),
            (spec_mod, "_module_load_reasons", dict(return_value=[])),
            (spec_mod, "get_mla_ragged_prefill_dsr1_module", dict(return_value=module)),
        ):
            st.enter_context(mock.patch.object(target, name, **kw))
        launch = st.enter_context(
            mock.patch.object(spec_mod, "_run_specialized", return_value="served")
        )
        st.enter_context(mock.patch.dict(spec_mod.DISPATCH_STATS))
        # keep stubbed device facts out of the per-process memo
        st.enter_context(mock.patch.dict(spec_mod._DEVICE_CAPABILITY, clear=True))
        st.enter_context(mock.patch.dict(spec_mod._WORKSPACE_NEED, clear=True))
        yield launch


def _expect_declined(call, reason):
    """Not served: "auto" hands the call to stock with ``reason`` recorded,
    explicit "specialized" raises naming it; nothing is launched."""
    with _stubbed_sm103() as launch:
        reasons = spec_mod.supported_with_reasons(**call)
        assert any(r.startswith(reason) for r in reasons), reasons
        before = dict(spec_mod.DISPATCH_STATS)
        assert spec_mod.maybe_dispatch_specialized(backend="auto", **call) is None
        assert list(spec_mod.LAST_FALLBACK_REASONS) == reasons
        assert spec_mod.DISPATCH_STATS["fallback"] == before["fallback"] + 1
        with pytest.raises(ValueError, match=reason):
            spec_mod.maybe_dispatch_specialized(backend="specialized", **call)
        assert spec_mod.DISPATCH_STATS["specialized"] == before["specialized"]
        launch.assert_not_called()


@pytest.mark.parametrize("backend", ["auto", "specialized"])
def test_guard_metadata_control_is_admitted(backend):
    call = _meta_call()
    with _stubbed_sm103() as launch:
        assert spec_mod.supported_with_reasons(**call) == []
        before = spec_mod.DISPATCH_STATS["specialized"]
        assert spec_mod.maybe_dispatch_specialized(backend=backend, **call) == "served"
        assert spec_mod.DISPATCH_STATS["specialized"] == before + 1
        launch.assert_called_once()


def _expect_off_device(call, *named):
    """Operands off the query device: "auto" declines to stock, the explicit
    backend raises naming each operand and its device; nothing is launched."""
    _expect_declined(call, spec_mod.DEVICE_MISMATCH_REASON)
    with _stubbed_sm103() as launch:
        reasons = spec_mod.supported_with_reasons(**call)
        assert len(reasons) == 1 and all(n in reasons[0] for n in named), reasons
        with pytest.raises(ValueError, match="query tensor's CUDA device") as err:
            spec_mod.maybe_dispatch_specialized(backend="specialized", **call)
        assert all(n in str(err.value) for n in named)
        launch.assert_not_called()


@pytest.mark.parametrize("device", ["cpu", "cuda:1"])
@pytest.mark.parametrize("name", _OPERANDS[1:])
def test_guard_keeps_operand_off_query_device_away_from_kernel(name, device):
    # Every tensor the kernel entry receives is consumed on the query
    # device's stream, so one operand on the host or on a second CUDA
    # ordinal must never reach it: "auto" keeps the stock path (which treats
    # the call as it always did), explicit "specialized" raises.
    _expect_off_device(_moved(name, device), f"{name}({device})")


@pytest.mark.parametrize("device", ["cpu", "cuda:1"])
def test_guard_keeps_query_off_the_operand_device_away_from_kernel(device):
    # The query on the host, or on another ordinal than everything else.
    named = [f"{n}(cuda:0)" for n in _OPERANDS[1:]]
    if device == "cpu":
        named.append("query(cpu)")
    _expect_off_device(_moved("query", device), *named)


def test_guard_declines_all_host_operands_and_kill_switch_wins():
    host = _meta_call()
    for name in _OPERANDS:
        t = host["extras"]["lse"] if name == "lse" else host[name]
        t.device = torch.device("cpu")
    _expect_off_device(host, "query(cpu)")
    # With the kill switch set the only reason is the switch, as before.
    with _stubbed_sm103():
        os.environ[spec_mod.KILL_SWITCH_ENV] = "1"
        reasons = spec_mod.supported_with_reasons(**_moved("key", "cuda:1"))
        assert reasons == [f"kill_switch:{spec_mod.KILL_SWITCH_ENV}=1"]


def _front_kwargs(call):
    kwargs = dict(call, **call["extras"])
    del kwargs["extras"]
    return kwargs


# One stock-accepted input per guard condition added with the device and
# scale checks. Each keeps the stock path under "auto".
_STOCK_ENDING = {
    "key_on_host": lambda: _moved("key", "cpu"),
    "value_on_second_ordinal": lambda: _moved("value", "cuda:1"),
    "seq_lens_on_host": lambda: _moved("seq_lens", "cpu"),
    "cum_seq_lens_q_on_second_ordinal": lambda: _moved("cum_seq_lens_q", "cuda:1"),
    "cum_seq_lens_kv_on_host": lambda: _moved("cum_seq_lens_kv", "cpu"),
    "workspace_on_second_ordinal": lambda: _moved("workspace_buffer", "cuda:1"),
    "out_on_host": lambda: _moved("out", "cpu"),
    "lse_on_second_ordinal": lambda: _moved("lse", "cuda:1"),
    "query_on_host": lambda: _moved("query", "cpu"),
    "nan_bmm1_scale": lambda: _meta_call(bmm1_scale=float("nan")),
    "nan_bmm2_scale": lambda: _meta_call(bmm2_scale=float("nan")),
    "inf_o_sf_scale": lambda: _meta_call(o_sf_scale=float("inf")),
    "out_aliases_query": lambda: _meta_call(
        out=_Meta((_META_TQ, HQ, D_V), torch.bfloat16, 1 << 32)
    ),
    "float_max_kv_len": lambda: _meta_call(max_kv_len=float(_META_TKV)),
    "float_window_left": lambda: _meta_call(window_left=-1.0),
    "row_check_requested": lambda: _meta_call(skip_all_rows_active_check=False),
}


@pytest.mark.parametrize("case", sorted(_STOCK_ENDING))
def test_generic_front_auto_hands_declined_call_to_stock_unchanged(case):
    # Through the public front under "auto": the call is not an error, the
    # kernel is not launched, and the stock entry receives every argument
    # object exactly as the caller passed it; its result is returned as is.
    # Explicit "specialized" raises and reaches no backend.
    import flashinfer.prefill as prefill

    kwargs = _front_kwargs(_STOCK_ENDING[case]())
    with (
        _stubbed_sm103() as launch,
        mock.patch.object(
            prefill, "trtllm_ragged_attention_deepseek", autospec=True
        ) as stock,
    ):
        stock.return_value = "stock result"
        assert ragged_attention_deepseek(backend="auto", **kwargs) == "stock result"
        stock.assert_called_once()
        assert not stock.call_args.args
        passed = dict(stock.call_args.kwargs)
        assert passed.pop("backend") == "trtllm-gen"
        assert passed.keys() == kwargs.keys()
        assert all(passed[k] is kwargs[k] for k in kwargs)
        with pytest.raises(ValueError, match="fallback_reasons"):
            ragged_attention_deepseek(backend="specialized", **kwargs)
        stock.assert_called_once()
        launch.assert_not_called()


@requires_sm103
def test_auto_keeps_stock_for_host_length_tensors_with_cpu_mirrors():
    # A call the stock path has always accepted: CPU length mirrors with an
    # empty row make it rebuild the length tensors on the query device, so
    # seq_lens and the cumulative lengths may live on the host. "auto" must
    # serve it on stock, bit-identical to the named stock backend.
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(13)
    tq, tkv = 256, 4096
    q_lens = torch.tensor([tq, 0], dtype=torch.int32)
    kv_lens = torch.tensor([tkv, 0], dtype=torch.int32)
    kwargs = dict(
        query=_randn_fp8((tq, HQ, D_QK), g, dev),
        key=_randn_fp8((tkv, HQ, D_QK), g, dev),
        value=_randn_fp8((tkv, HQ, D_V), g, dev),
        workspace_buffer=_ws(),
        seq_lens=kv_lens.clone(),  # host
        max_q_len=tq,
        max_kv_len=tkv,
        bmm1_scale=SCALE,
        bmm2_scale=1.0,
        o_sf_scale=1.0,
        batch_size=2,
        window_left=-1,
        cum_seq_lens_q=torch.tensor([0, tq, tq], dtype=torch.int32),  # host
        cum_seq_lens_kv=torch.tensor([0, tkv, tkv], dtype=torch.int32),  # host
        enable_pdl=False,
        is_causal=False,
        return_lse=True,
        q_seq_lens_cpu=q_lens,
        kv_seq_lens_cpu=kv_lens,
    )
    before = dict(spec_mod.DISPATCH_STATS)
    o, l = ragged_attention_deepseek(backend="auto", **kwargs)
    assert spec_mod.DISPATCH_STATS["specialized"] == before["specialized"]
    assert spec_mod.DISPATCH_STATS["fallback"] == before["fallback"] + 1
    assert spec_mod.LAST_FALLBACK_REASONS[0].startswith(spec_mod.DEVICE_MISMATCH_REASON)
    so, sl = ragged_attention_deepseek(backend="trtllm", **kwargs)
    assert torch.equal(o, so) and torch.equal(l, sl)
    inp = dict(
        q=kwargs["query"], k=kwargs["key"], v=kwargs["value"], causal=False, B=1,
        cu_q=_cu([tq], dev), cu_kv=_cu([tkv], dev),
    )  # fmt: skip
    gold_o, gold_l = _reference(inp)
    _check(o, l, gold_o, gold_l, 0.0048, 0.02, 0.01, 0.05)  # stock-path bounds
    with pytest.raises(ValueError, match="query tensor's CUDA device"):
        ragged_attention_deepseek(backend="specialized", **kwargs)


_BAD_SCALES = [
    float("nan"),
    float("inf"),
    float("-inf"),
    None,  # not a number
    "1.0",  # float() would parse it
    True,  # float() would turn it into 1.0
    [1.0],  # not a scalar
]


@pytest.mark.parametrize("bad", _BAD_SCALES, ids=repr)
@pytest.mark.parametrize("name", _SCALE_ARGS)
def test_guard_declines_non_finite_and_non_scalar_scales(name, bad):
    # The kernel is built for fixed scales and takes none at launch, so a
    # scale that is not a finite matching number must never be admitted (it
    # would silently be replaced by the fixed value).
    _expect_declined(_meta_call(**{name: bad}), name + "_mismatch")


@pytest.mark.parametrize("name", _SCALE_ARGS)
def test_guard_scale_tolerance_is_absolute(name):
    good = _SCALE_GOOD[name]
    with _stubbed_sm103():
        for ok in (good + 5e-8, good - 5e-8):
            assert spec_mod.supported_with_reasons(**_meta_call(**{name: ok})) == []
    for off in (good + 2e-7, good - 2e-7, -good, 0.0):
        _expect_declined(_meta_call(**{name: off}), name + "_mismatch")


@pytest.mark.parametrize(
    "over,reason",
    [
        # int() used to truncate these into an allowlisted signature
        (dict(max_kv_len=_META_TKV + 0.5), "batch_size_or_max_len_not_int"),
        (dict(max_q_len=float(_META_TQ)), "batch_size_or_max_len_not_int"),
        (dict(batch_size=True), "batch_size_or_max_len_not_int"),
        (dict(window_left=-1.0), "window_left_not_full"),
        (dict(window_left=None), "window_left_not_full"),
        # the kernel does no empty-row detection
        (dict(skip_all_rows_active_check=False), "all_rows_active_check_requested"),
    ],
    ids=lambda v: v if isinstance(v, str) else "-".join(v),
)
def test_guard_declines_non_integer_arguments_and_row_check(over, reason):
    _expect_declined(_meta_call(**over), reason)


@pytest.mark.parametrize(
    "written,other",
    [
        ("out", "query"),
        ("out", "key"),
        ("out", "value"),
        ("out", "lse"),
        ("lse", "query"),
        ("lse", "seq_lens"),
        ("workspace_buffer", "value"),
        ("workspace_buffer", "out"),
        ("workspace_buffer", "lse"),
        ("workspace_buffer", "cum_seq_lens_q"),
        ("workspace_buffer", "cum_seq_lens_kv"),
    ],
)
def test_guard_declines_written_buffer_overlapping_an_operand(written, other):
    # out, lse and the workspace are written while the inputs are still
    # read: sharing bytes with any other operand is declined. Buffers that
    # only touch end to start are fine.
    base = _meta_call()
    w = base["extras"]["lse"] if written == "lse" else base[written]
    o = base["extras"]["lse"] if other == "lse" else base[other]
    w_bytes = math.prod(w.shape) * w.dtype.itemsize
    o_bytes = math.prod(o.shape) * o.dtype.itemsize
    # `other` starts on the last 16 bytes of `written`
    tail = _Meta(o.shape, o.dtype, w.data_ptr() + w_bytes - 16)
    _expect_declined(
        _meta_call(**{other: tail}), "out_lse_or_workspace_overlaps_another_operand"
    )
    # `written` starts on the last 16 bytes of `other`
    if o_bytes >= 16:
        head = _Meta(w.shape, w.dtype, o.data_ptr() + o_bytes - 16)
        _expect_declined(
            _meta_call(**{written: head}),
            "out_lse_or_workspace_overlaps_another_operand",
        )
    adjacent = _Meta(o.shape, o.dtype, w.data_ptr() + w_bytes)
    with _stubbed_sm103():
        assert spec_mod.supported_with_reasons(**_meta_call(**{other: adjacent})) == []


@pytest.mark.parametrize(
    "enable_pdl,flag", [(None, 1), (True, 1), (False, 0), (0, 0), (1, 1)]
)
def test_launch_enable_pdl_follows_truthiness(enable_pdl, flag):
    # A falsy non-bool (0) disables PDL like False does on the stock path;
    # only None means "unspecified" (enabled).
    module = mock.Mock()
    cu_q = torch.tensor([0, _META_TQ], dtype=torch.int32)
    with mock.patch.object(
        spec_mod, "get_mla_ragged_prefill_dsr1_module", return_value=module
    ):
        spec_mod._run_specialized(
            "q", "k", "v", "ws", "lens", _META_TQ, _META_TKV, cu_q, "cu_kv", "o", "l",
            enable_pdl,
        )  # fmt: skip
    assert module.mla_ragged_prefill_dsr1_run.call_args.args[-1] == flag
