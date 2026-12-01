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
"""

import math

import pytest
import torch

import flashinfer
from flashinfer.prefill import (
    GQA_CTX_FP8Q_SM90_BACKENDS,
    _gqa_ctx_fp8q_sm90_auto_composable,
    _gqa_ctx_fp8q_sm90_backend_order,
    _gqa_ctx_fp8q_sm90_plan_eligibility,
    _gqa_ctx_fp8q_sm90_stats,
    _gqa_fp8q_sm90_dispatch_table,
    _reset_gqa_ctx_fp8q_sm90_stats,
)

DISABLE_ENV = "FLASHINFER_SPECIALIZED_KERNEL_DISABLE"
DISABLE_ENV_LEGACY = "FLASHINFER_DISABLE_GQA_CONTEXT_FP8_PAGED_SM90"
H_QO, H_KV, HEAD_DIM, PAGE = 8, 1, 128, 16
RTOL, ATOL, MATCHED = 0.04, 0.02, 0.98


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(DISABLE_ENV, raising=False)
    monkeypatch.delenv(DISABLE_ENV_LEGACY, raising=False)
    _reset_gqa_ctx_fp8q_sm90_stats()
    yield
    _reset_gqa_ctx_fp8q_sm90_stats()


def _sm90_or_skip():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("SM90 required")


# --------------------------------------------------------------------------
# Plan-time geometry guard (GPU-free)
# --------------------------------------------------------------------------


def _plan_kwargs(**overrides):
    kwargs = dict(
        kv_layout="NHD",
        causal=True,
        has_custom_mask=False,
        pos_encoding_mode="NONE",
        use_fp16_qk_reduction=False,
        window_left=-1,
        logits_soft_cap=0.0,
        sm_scale=None,
        num_qo_heads=H_QO,
        num_kv_heads=H_KV,
        head_dim_qk=HEAD_DIM,
        head_dim_vo=HEAD_DIM,
        page_size=PAGE,
        batch_size=7,
        total_q=5379,
    )
    kwargs.update(overrides)
    return kwargs


def test_plan_guard_accepts_the_measured_contract():
    assert _gqa_ctx_fp8q_sm90_plan_eligibility(**_plan_kwargs()) is None
    assert (
        _gqa_ctx_fp8q_sm90_plan_eligibility(
            **_plan_kwargs(sm_scale=1.0 / math.sqrt(HEAD_DIM))
        )
        is None
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"kv_layout": "HND"},
        {"causal": False},
        {"has_custom_mask": True},
        {"pos_encoding_mode": "ROPE_LLAMA"},
        {"use_fp16_qk_reduction": True},
        {"window_left": 1024},
        {"logits_soft_cap": 30.0},
        {"sm_scale": 1.0},
        {"num_qo_heads": 4},
        {"num_kv_heads": 2},
        {"head_dim_qk": 256},
        {"head_dim_vo": 64},
        {"page_size": 1},
        {"batch_size": 0},
        {"batch_size": 129},
        {"total_q": 0},
        {"total_q": 32769},
    ],
)
def test_plan_guard_rejects_other_geometries(overrides):
    assert _gqa_ctx_fp8q_sm90_plan_eligibility(**_plan_kwargs(**overrides)) is not None


def test_stats_report_build_state_and_counters():
    stats = _gqa_ctx_fp8q_sm90_stats()
    for key in (
        "plans_seen",
        "runs_dispatched",
        "module_loaded",
        "module_error",
        "backends",
        "backend_dispatches",
        "fallback_reasons",
        "dispatch_table_loaded",
    ):
        assert key in stats
    assert stats["backends"] == GQA_CTX_FP8Q_SM90_BACKENDS
    assert set(stats["backend_dispatches"]) == {"specialized", "composable"}


# --------------------------------------------------------------------------
# Backend selection surface (#5667 pattern, GPU-free)
# --------------------------------------------------------------------------


def test_backends_tuple_is_plain_strings_with_specialized():
    assert "specialized" in GQA_CTX_FP8Q_SM90_BACKENDS
    assert "auto" in GQA_CTX_FP8Q_SM90_BACKENDS
    assert all(isinstance(b, str) for b in GQA_CTX_FP8Q_SM90_BACKENDS)


def test_dispatch_table_loads_and_matches_guard_constants():
    table = _gqa_fp8q_sm90_dispatch_table()
    assert table is not None
    assert table["kill_switch"] == DISABLE_ENV
    assert "specialized" in table["backends"]
    op = table["ops"]["context"]
    assert op["auto_admission"] is True
    assert op["num_qo_heads"] == H_QO
    assert op["num_kv_heads"] == H_KV
    assert op["head_dim"] == HEAD_DIM
    assert op["page_size"] == PAGE
    assert op["kv_layout"] == "NHD"
    assert op["causal"] is True
    env = op["envelope"]
    assert env["max_batch_size"] == 128
    assert env["max_total_q"] == 32768
    assert env["max_kv_len"] == 262144
    assert env["max_referenced_pages"] == 131072


def test_auto_composable_requires_plan_time_disable_and_matching_geometry(monkeypatch):
    ok, reason = _gqa_ctx_fp8q_sm90_auto_composable(
        H_QO, H_KV, HEAD_DIM, HEAD_DIM, PAGE, "NHD", True
    )
    assert not ok and "composable fallback not requested" in reason
    monkeypatch.setenv(DISABLE_ENV, "1")
    ok, reason = _gqa_ctx_fp8q_sm90_auto_composable(
        H_QO, H_KV, HEAD_DIM, HEAD_DIM, PAGE, "NHD", True
    )
    assert ok and reason is None
    for bad in (
        dict(num_qo_heads=4),
        dict(num_kv_heads=2),
        dict(head_dim_qk=256),
        dict(head_dim_vo=64),
        dict(page_size=1),
        dict(kv_layout="HND"),
        dict(causal=False),
    ):
        kwargs = dict(
            num_qo_heads=H_QO,
            num_kv_heads=H_KV,
            head_dim_qk=HEAD_DIM,
            head_dim_vo=HEAD_DIM,
            page_size=PAGE,
            kv_layout="NHD",
            causal=True,
        )
        kwargs.update(bad)
        ok, reason = _gqa_ctx_fp8q_sm90_auto_composable(**kwargs)
        assert not ok and reason, bad


def test_backend_order_never_swaps_an_explicit_stock_backend():
    # explicit "specialized" never falls back: it runs the kernel or raises
    assert _gqa_ctx_fp8q_sm90_backend_order("specialized", False) == ("specialized",)
    # Auto either selects the user-disabled fallback or leaves stock untouched.
    assert _gqa_ctx_fp8q_sm90_backend_order("auto", True) == ("composable",)
    assert _gqa_ctx_fp8q_sm90_backend_order("auto", False) == ()
    # an explicitly named stock backend never sees "specialized"
    for stock in ("fa2", "fa3", "cudnn", "trtllm-gen", "cute-dsl"):
        assert "specialized" not in _gqa_ctx_fp8q_sm90_backend_order(stock, True)


# --------------------------------------------------------------------------
# Device tests (SM90): reference equivalence, kill-switch, CUDA graph
# --------------------------------------------------------------------------


def _make_batch(q_lens, kv_lens, device, seed=0):
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    B = len(q_lens)
    pprs = [(k + PAGE - 1) // PAGE for k in kv_lens]
    P = sum(pprs)
    nb = max(pprs)
    bt = torch.zeros((B, nb), dtype=torch.int32, device=device)
    s = 0
    indptr = [0]
    indices = []
    for i, ppr in enumerate(pprs):
        bt[i, :ppr] = torch.arange(s, s + ppr, dtype=torch.int32, device=device)
        indices.extend(range(s, s + ppr))
        indptr.append(indptr[-1] + ppr)
        s += ppr

    def rnd(shape):
        x = torch.randn(shape, generator=g, device=device, dtype=torch.float32)
        return (x * 0.5).to(torch.float8_e4m3fn)

    TQ = sum(q_lens)
    cu = [0]
    for ln in q_lens:
        cu.append(cu[-1] + ln)
    return dict(
        q=rnd((TQ, H_QO, HEAD_DIM)),
        k_cache=rnd((P, PAGE, H_KV, HEAD_DIM)),
        v_cache=rnd((P, PAGE, H_KV, HEAD_DIM)),
        qo_indptr=torch.tensor(cu, dtype=torch.int32, device=device),
        kv_indptr=torch.tensor(indptr, dtype=torch.int32, device=device),
        kv_indices=torch.tensor(indices, dtype=torch.int32, device=device),
        last_page_len=torch.tensor(
            [(k - 1) % PAGE + 1 for k in kv_lens], dtype=torch.int32, device=device
        ),
        seq_lens=torch.tensor(kv_lens, dtype=torch.int32, device=device),
        block_table=bt,
    )


def _reference(batch, qk_descale=1.0, sm_scale=None):
    """fp32 dequant-then-attend chunked-prefill reference (row pos of request
    r sees kv_len_r - q_len_r + pos + 1 keys). ``qk_descale`` folds a
    per-sequence q_descale * k_descale product into the logits: a scalar
    applies uniformly, a sequence applies its r-th value to request r."""
    device = batch["q"].device
    q = batch["q"].float()
    k_flat = batch["k_cache"].float().reshape(-1, HEAD_DIM)
    v_flat = batch["v_cache"].float().reshape(-1, HEAD_DIM)
    cu = batch["qo_indptr"].tolist()
    kv_lens = batch["seq_lens"].tolist()
    bt = batch["block_table"]
    out = torch.empty(q.shape, dtype=torch.bfloat16, device=device)
    base_scale = HEAD_DIM**-0.5 if sm_scale is None else sm_scale
    off = torch.arange(PAGE, device=device)
    for r in range(len(kv_lens)):
        q0, q1 = cu[r], cu[r + 1]
        ql = q1 - q0
        if ql == 0:
            continue
        descale_r = (
            qk_descale[r]
            if isinstance(qk_descale, (list, tuple))
            else (qk_descale[r].item() if torch.is_tensor(qk_descale) else qk_descale)
        )
        scale = base_scale * descale_r
        kvl = kv_lens[r]
        npages = (kvl + PAGE - 1) // PAGE
        flat = (bt[r, :npages].long().unsqueeze(1) * PAGE + off).reshape(-1)[:kvl]
        k = k_flat[flat]
        v = v_flat[flat]
        sc = torch.einsum("nhd,ld->nhl", q[q0:q1], k) * scale
        vis = (kvl - ql) + torch.arange(ql, device=device) + 1
        mask = torch.arange(kvl, device=device).view(1, 1, kvl) >= vis.view(ql, 1, 1)
        sc = sc.masked_fill(mask, float("-inf"))
        out[q0:q1] = torch.einsum("nhl,ld->nhd", torch.softmax(sc, -1), v).to(
            torch.bfloat16
        )
    return out


def _plan_wrapper(
    batch,
    device,
    use_cuda_graph=False,
    backend="specialized",
    q_data_type=torch.float8_e4m3fn,
    num_qo_heads=H_QO,
):
    ws = torch.empty(160 * 1024 * 1024, dtype=torch.uint8, device=device)
    kwargs = {}
    if use_cuda_graph:
        kwargs = dict(
            use_cuda_graph=True,
            qo_indptr_buf=batch["qo_indptr"],
            paged_kv_indptr_buf=batch["kv_indptr"],
            paged_kv_indices_buf=batch["kv_indices"],
            paged_kv_last_page_len_buf=batch["last_page_len"],
        )
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        ws, kv_layout="NHD", backend=backend, **kwargs
    )
    wrapper.plan(
        batch["qo_indptr"],
        batch["kv_indptr"],
        batch["kv_indices"],
        batch["last_page_len"],
        num_qo_heads,
        H_KV,
        HEAD_DIM,
        PAGE,
        causal=True,
        q_data_type=q_data_type,
        kv_data_type=torch.float8_e4m3fn,
        o_data_type=torch.bfloat16,
    )
    return wrapper


def _matched_ratio(y, ref):
    yf, rf = y.float(), ref.float()
    ok = (yf - rf).abs() <= (ATOL + RTOL * rf.abs())
    return float(ok.float().mean().item())


@pytest.mark.parametrize(
    "q_lens,kv_lens",
    [
        ([6, 6, 6, 5, 1, 5, 350], [1500, 658, 76, 341, 341, 863, 2030]),
        ([256], [4096]),
        ([5, 90, 120, 7, 61], [584, 727, 120, 75, 1468]),
    ],
)
def test_specialized_matches_reference_and_stock(q_lens, kv_lens, monkeypatch):
    _sm90_or_skip()
    device = torch.device("cuda:0")
    batch = _make_batch(q_lens, kv_lens, device)
    wrapper = _plan_wrapper(batch, device)
    stats = _gqa_ctx_fp8q_sm90_stats()
    assert stats["plans_prepared"] == 1, stats

    out = wrapper.run(batch["q"], (batch["k_cache"], batch["v_cache"]))
    stats = _gqa_ctx_fp8q_sm90_stats()
    assert stats["runs_dispatched"] == 1, stats
    ref = _reference(batch)
    assert _matched_ratio(out, ref) >= MATCHED

    # determinism: the kernel is atomics-free and bit-stable
    out2 = wrapper.run(batch["q"], (batch["k_cache"], batch["v_cache"]))
    assert torch.equal(out, out2)

    # kill-switch: the explicit plan raises (never falls back), an auto-armed
    # plan serves the same call by dequant + stock fa2
    monkeypatch.setenv(DISABLE_ENV, "1")
    with pytest.raises(NotImplementedError, match="never falls back"):
        wrapper.run(batch["q"], (batch["k_cache"], batch["v_cache"]))
    stats = _gqa_ctx_fp8q_sm90_stats()
    assert stats["runs_disabled"] == 1, stats
    wrapper_auto = _plan_wrapper(batch, device, backend="auto")
    out_stock = wrapper_auto.run(batch["q"], (batch["k_cache"], batch["v_cache"]))
    stats = _gqa_ctx_fp8q_sm90_stats()
    assert stats["runs_dequant_fallback"] == 1, stats
    assert _matched_ratio(out_stock, ref) >= MATCHED
    assert _matched_ratio(out, out_stock) >= MATCHED


def test_legacy_kill_switch_alias_still_disables(monkeypatch):
    _sm90_or_skip()
    device = torch.device("cuda:0")
    batch = _make_batch([5, 90, 7], [584, 727, 75], device)
    explicit = _plan_wrapper(batch, device)
    monkeypatch.setenv(DISABLE_ENV_LEGACY, "1")
    with pytest.raises(NotImplementedError, match="never falls back"):
        explicit.run(batch["q"], (batch["k_cache"], batch["v_cache"]))
    wrapper = _plan_wrapper(batch, device, backend="auto")
    out = wrapper.run(batch["q"], (batch["k_cache"], batch["v_cache"]))
    stats = _gqa_ctx_fp8q_sm90_stats()
    assert stats["runs_disabled"] == 1 and stats["plans_disabled"] == 1
    assert stats["runs_dequant_fallback"] == 1 and stats["runs_dispatched"] == 0
    assert _matched_ratio(out, _reference(batch)) >= MATCHED
    with pytest.raises(NotImplementedError, match="never falls back"):
        _plan_wrapper(batch, device)


def test_explicit_specialized_raises_for_contracts_it_has_no_kernel_for():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda:0")
    batch = _make_batch([5, 7], [584, 75], device)
    with pytest.raises(ValueError, match="specialized"):
        _plan_wrapper(batch, device, backend="specialized", q_data_type=torch.bfloat16)
    stats = _gqa_ctx_fp8q_sm90_stats()
    assert stats["plans_prepared"] == 0 and stats["runs_dispatched"] == 0


def test_explicit_stock_backend_is_never_swapped():
    _sm90_or_skip()
    device = torch.device("cuda:0")
    batch = _make_batch([5, 90, 7], [584, 727, 75], device)
    wrapper = _plan_wrapper(batch, device, backend="fa3")
    assert wrapper._backend == "fa3"
    out = wrapper.run(batch["q"], (batch["k_cache"], batch["v_cache"]))
    assert _matched_ratio(out, _reference(batch)) >= MATCHED
    stats = _gqa_ctx_fp8q_sm90_stats()
    assert stats["plans_prepared"] == stats["runs_dispatched"] == 0
    assert stats["backend_dispatches"]["specialized"] == 0


@pytest.mark.parametrize(
    "q_lens,kv_lens", [([5, 90, 7], [584, 727, 75]), ([8192], [32768])]
)
def test_auto_retains_native_fp8_dispatch(q_lens, kv_lens, monkeypatch):
    _sm90_or_skip()
    device = torch.device("cuda:0")
    batch = _make_batch(q_lens, kv_lens, device)
    q, kv = batch["q"], (batch["k_cache"], batch["v_cache"])
    # Populate the specialized module cache before checking a fresh auto plan.
    explicit = _plan_wrapper(batch, device)
    explicit.run(q, kv)
    _reset_gqa_ctx_fp8q_sm90_stats()
    wrapper = _plan_wrapper(batch, device, backend="auto")
    assert wrapper._backend == "fa3"
    assert wrapper._cached_q_data_type == torch.float8_e4m3fn
    assert not wrapper._gqa_ctx_fp8q_sm90_requested
    assert wrapper._gqa_ctx_fp8q_sm90_state is None
    stock = _plan_wrapper(batch, device, backend="fa3")
    ref = stock.run(q, kv)
    out = torch.empty_like(ref)
    for disabled in (False, True):
        if disabled:
            monkeypatch.setenv(DISABLE_ENV, "1")
        out.fill_(float("nan"))
        result = wrapper.run(q, kv, out=out)
        assert result.data_ptr() == out.data_ptr() and torch.isfinite(out).all()
        assert _matched_ratio(out, ref) >= MATCHED
        assert wrapper._backend == "fa3"
    if sum(q_lens) < 1024:
        assert _matched_ratio(out, _reference(batch)) >= MATCHED
    stats = _gqa_ctx_fp8q_sm90_stats()
    for key in (
        "plans_seen",
        "plans_prepared",
        "workspace_allocs",
        "runs_dispatched",
        "runs_dequant_fallback",
    ):
        assert stats[key] == 0, stats


def test_auto_off_geometry_keeps_stock_dispatch():
    _sm90_or_skip()
    device = torch.device("cuda:0")
    batch = _make_batch([5, 7], [584, 75], device)
    batch["q"] = batch["q"][:, :4, :].contiguous()
    auto = _plan_wrapper(batch, device, backend="auto", num_qo_heads=4)
    stock = _plan_wrapper(batch, device, backend="fa3", num_qo_heads=4)
    kv = (batch["k_cache"], batch["v_cache"])
    assert (
        _matched_ratio(auto.run(batch["q"], kv), stock.run(batch["q"], kv)) >= MATCHED
    )
    stats = _gqa_ctx_fp8q_sm90_stats()
    assert stats["plans_prepared"] == stats["runs_dispatched"] == 0


def test_cached_specialized_state_cannot_opt_auto_into_kernel(monkeypatch):
    from types import SimpleNamespace
    import flashinfer.prefill as prefill

    def unexpected(*args, **kwargs):
        pytest.fail("auto must not enter specialized eligibility")

    monkeypatch.setattr(prefill, "_gqa_ctx_fp8q_sm90_run_eligibility", unexpected)
    wrapper = SimpleNamespace(
        _requested_backend="auto", _gqa_ctx_fp8q_sm90_state=object()
    )
    result = prefill._gqa_ctx_fp8q_sm90_dispatch(
        wrapper,
        q=None,
        k_cache=None,
        v_cache=None,
        out=None,
        q_scale=None,
        k_scale=None,
        v_scale=None,
        return_lse=False,
        window_left=None,
        sinks=None,
        kv_cache_sf=None,
        skip_softmax_threshold_scale_factor=None,
        extra_args=(),
    )
    assert result is None
    stats = _gqa_ctx_fp8q_sm90_stats()
    assert stats["runs_dispatched"] == stats["runs_ineligible"] == 0
    assert stats["fallback_reasons"] == {}


def test_run_guard_declines_on_mismatched_arguments(monkeypatch):
    _sm90_or_skip()
    device = torch.device("cuda:0")
    batch = _make_batch([5, 90, 7], [584, 727, 75], device)
    # return_lse is outside the contract: explicit "specialized" raises
    wrapper = _plan_wrapper(batch, device)
    with pytest.raises(NotImplementedError, match="never falls back"):
        wrapper.run(batch["q"], (batch["k_cache"], batch["v_cache"]), return_lse=True)
    stats = _gqa_ctx_fp8q_sm90_stats()
    assert stats["runs_dispatched"] == 0 and stats["runs_ineligible"] == 1
    # The user-selected fallback retains LSE support.
    monkeypatch.setenv(DISABLE_ENV, "1")
    wrapper_auto = _plan_wrapper(batch, device, backend="auto")
    out, lse = wrapper_auto.run(
        batch["q"], (batch["k_cache"], batch["v_cache"]), return_lse=True
    )
    stats = _gqa_ctx_fp8q_sm90_stats()
    assert stats["runs_dispatched"] == 0
    assert stats["runs_ineligible"] == 1 and stats["runs_dequant_fallback"] == 1
    assert _matched_ratio(out, _reference(batch)) >= MATCHED


def test_graph_capture_replays_bitwise_equal_to_eager():
    _sm90_or_skip()
    device = torch.device("cuda:0")
    batch = _make_batch([6, 6, 120, 70], [700, 76, 341, 1363], device)
    wrapper = _plan_wrapper(batch, device, use_cuda_graph=True)
    q = batch["q"]
    kv = (batch["k_cache"], batch["v_cache"])
    out = torch.empty(q.shape, dtype=torch.bfloat16, device=device)
    eager = wrapper.run(q, kv).clone()
    assert _gqa_ctx_fp8q_sm90_stats()["runs_dispatched"] == 1

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        wrapper.run(q, kv, out=out)  # warmup on the side stream
    torch.cuda.current_stream().wait_stream(stream)
    with torch.cuda.graph(graph):
        wrapper.run(q, kv, out=out)
    stats = _gqa_ctx_fp8q_sm90_stats()
    assert stats["runs_dispatched_capturing"] == 1, stats

    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)

    # new content through the same buffers replays correctly
    q.copy_(_make_batch([6, 6, 120, 70], [700, 76, 341, 1363], device, seed=7)["q"])
    graph.replay()
    torch.cuda.synchronize()
    eager2 = wrapper.run(q, kv)
    assert torch.equal(out, eager2)


# --------------------------------------------------------------------------
# Review regressions: kernel numerics clamps, replan capacity, guard surface
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "q_len,kv_len", [(4, 4096), (12, 4096), (32, 4096), (8192, 8192), (8192, 32768)]
)
def test_raw_score_range_and_unit_pv(q_len, kv_len):
    _sm90_or_skip()
    device = torch.device("cuda:0")
    b = _make_batch([q_len], [kv_len], device)
    for name in ("q", "k_cache"):
        b[name].view(torch.uint8).fill_(0x60)  # 32; raw QK = 131072
    b["v_cache"].view(torch.uint8).fill_(0x38)  # constant 1
    w = _plan_wrapper(b, device)
    if q_len == 8192:
        # Cover both unsplit accumulation and the corrected long-KV split path.
        assert w._gqa_ctx_fp8q_sm90_state.psplit == (1 if kv_len == 8192 else 4)
    scale = torch.tensor([[1 / 32]], device=device)
    out = w.run(b["q"], (b["k_cache"], b["v_cache"]), q_scale=scale, k_scale=scale)
    torch.testing.assert_close(out, torch.ones_like(out), atol=0, rtol=0)
    assert _gqa_ctx_fp8q_sm90_stats()["backend_dispatches"] == {
        "specialized": 1,
        "composable": 0,
    }


def test_refused_captured_replan_preserves_last_plan(monkeypatch):
    _sm90_or_skip()
    device = torch.device("cuda:0")
    b = _make_batch([32], [64], device)
    w = _plan_wrapper(b, device, use_cuda_graph=True)
    q = b["q"]
    kv = (b["k_cache"], b["v_cache"])
    eager = w.run(q, kv)
    out = torch.empty_like(eager)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        w.run(q, kv, out=out)

    # kv_indices is also the wrapper's writable graph buffer. Freeze the
    # requested order before even the injected common-planner refusal.
    replan_indices = b["kv_indices"].clone().flip(0)

    def plan(rows, **opts):
        w.plan(
            b["qo_indptr"].new_tensor([0, rows]),
            b["kv_indptr"],
            replan_indices,
            b["last_page_len"],
            H_QO,
            H_KV,
            HEAD_DIM,
            PAGE,
            causal=True,
            q_data_type=torch.float8_e4m3fn,
            kv_data_type=torch.float8_e4m3fn,
            o_data_type=torch.bfloat16,
            **opts,
        )

    state = w._gqa_ctx_fp8q_sm90_state
    for rows, disabled, opts, reason in (
        (33, False, {}, "query/output capacity"),
        (24, True, {}, "kill switch"),
        (24, False, {"disable_split_kv": True}, "disable_split_kv"),
    ):
        with monkeypatch.context() as patch:
            if disabled:
                patch.setenv(DISABLE_ENV, "1")
            with pytest.raises(NotImplementedError, match=reason):
                plan(rows, **opts)
        assert w._gqa_ctx_fp8q_sm90_state is state
        assert torch.equal(w.run(q, kv), eager)
        out.fill_(17)
        g.replay()
        assert torch.equal(out, eager)

    # Admission succeeds, then the common FA2 planner refuses. Private
    # captured metadata and the last accepted eager plan must both survive.
    from types import SimpleNamespace

    import flashinfer.prefill as prefill

    accepted_module = w._cached_module
    accepted_plan = w._plan_info
    old_cu = b["qo_indptr"].clone()
    old_indices = b["kv_indices"].clone()
    workspaces = (
        w._int_workspace_buffer,
        w._pin_memory_int_workspace_buffer,
    )
    torch.cuda.current_stream(device).synchronize()
    markers = [buf[:16].clone() for buf in workspaces]

    def refuse_common_plan(*args):
        accepted_module.plan(*args)
        # Dirty explicit workspace bytes even if both geometries happened
        # to generate the same native schedule. Queue the DMA before raising.
        args[1][:16].copy_(args[2][:16], non_blocking=True)
        args[1][:16].bitwise_xor_(0x5A)
        args[2][16:32].bitwise_not_()
        raise RuntimeError("injected common planner refusal")

    pin_tail = workspaces[1][16:32].clone()
    with monkeypatch.context() as patch:
        patch.setattr(
            prefill,
            "get_batch_prefill_module",
            lambda *args: SimpleNamespace(plan=refuse_common_plan),
        )
        with pytest.raises(RuntimeError, match="injected common planner refusal"):
            plan(24)
    assert w._cached_module is accepted_module and w._plan_info is accepted_plan
    assert torch.equal(b["qo_indptr"], old_cu)
    assert torch.equal(b["kv_indices"], old_indices)
    assert all(
        torch.equal(buf[:16], mark)
        for buf, mark in zip(workspaces, markers, strict=True)
    )
    assert torch.equal(workspaces[1][16:32], pin_tail)

    # Exercise a failure *after* native plan_info was produced and the first
    # retained specialized metadata copy was enqueued.
    build = prefill._build_block_tables_from_paged_kv_indices

    def refuse_refresh(*args, **kwargs):
        build(*args, **kwargs)
        raise RuntimeError("injected late metadata refusal")

    with monkeypatch.context() as patch:
        patch.setattr(
            prefill, "_build_block_tables_from_paged_kv_indices", refuse_refresh
        )
        with pytest.raises(RuntimeError, match="injected late metadata refusal"):
            plan(24)
    assert w._cached_module is accepted_module and w._plan_info is accepted_plan
    assert w._gqa_ctx_fp8q_sm90_state is state
    assert torch.equal(w.run(q, kv), eager)
    out.fill_(17)
    g.replay()
    assert torch.equal(out, eager)
    before = _gqa_ctx_fp8q_sm90_stats()["backend_dispatches"]
    with monkeypatch.context() as patch:
        patch.setenv(DISABLE_ENV, "1")
        with pytest.raises(NotImplementedError, match="never falls back"):
            w.run(q, kv)
    assert _gqa_ctx_fp8q_sm90_stats()["backend_dispatches"] == before

    plan(24)
    pool = w._fp8_replan_backup_pool
    assert sum(t.nbytes for t in pool if t.device.type == "cpu") == workspaces[1].nbytes
    assert not any(t.is_pinned() for t in pool if t.device.type == "cpu")
    assert sum(t.nbytes for t in pool if t.is_cuda) == workspaces[0].nbytes + 72
    plan(24)
    assert len(w._fp8_replan_backup_pool) == len(pool)
    assert all(a is b for a, b in zip(pool, w._fp8_replan_backup_pool, strict=True))
    ref = dict(
        b,
        q=q[:24],
        qo_indptr=b["qo_indptr"].new_tensor([0, 24]),
        block_table=replan_indices.view(1, -1),
    )
    out.fill_(17)
    g.replay()
    assert torch.equal(out[:24], w.run(q[:24], kv))
    assert _matched_ratio(out[:24], _reference(ref)) >= MATCHED


def test_uniform_large_negative_scores_keep_softmax_weight():
    """Rows whose scores are a constant -16384 must return the value row
    (softmax is uniform), not 0: the renormaliser clamps in scaled units, not
    at a raw -1e4."""
    _sm90_or_skip()
    device = torch.device("cuda:0")
    # covers packed decode (q_len 4), regular decode (q_len 12) and the
    # (possibly split) prefill tiles (q_len 60)
    batch = _make_batch([4, 12, 60], [640, 320, 700], device)
    batch["q"] = torch.full_like(batch["q"].float(), 16.0).to(torch.float8_e4m3fn)
    batch["k_cache"] = torch.full_like(batch["k_cache"].float(), -8.0).to(
        torch.float8_e4m3fn
    )
    batch["v_cache"] = torch.ones_like(batch["v_cache"].float()).to(torch.float8_e4m3fn)
    # every score is 16 * -8 * 128 = -16384 (all partial sums inside f16)
    wrapper = _plan_wrapper(batch, device)
    out = wrapper.run(batch["q"], (batch["k_cache"], batch["v_cache"]))
    assert _gqa_ctx_fp8q_sm90_stats()["runs_dispatched"] == 1
    assert torch.isfinite(out.float()).all()
    # uniform softmax over V == 1 gives exactly 1; allow the disclosed e4m3
    # P-quantisation error
    assert (out.float() - 1.0).abs().max().item() < 0.15


def test_tiny_descales_stay_finite_and_uniform():
    """A pathologically small q/k descale product must not round the packed
    softmax scale to zero (masked -inf * 0 = NaN); the kernel clamps the scale
    at the f16 minimum, the correct uniform-softmax limit."""
    _sm90_or_skip()
    device = torch.device("cuda:0")
    batch = _make_batch([5, 90, 7], [584, 727, 75], device)
    wrapper = _plan_wrapper(batch, device)
    descale = torch.full((3,), 1e-4, dtype=torch.float32, device=device)
    out = wrapper.run(
        batch["q"],
        (batch["k_cache"], batch["v_cache"]),
        q_scale=descale,
        k_scale=descale,
    )
    assert _gqa_ctx_fp8q_sm90_stats()["runs_dispatched"] == 1
    assert torch.isfinite(out.float()).all()
    ref = _reference(batch, qk_descale=1e-8)
    assert _matched_ratio(out, ref) >= MATCHED


def test_replan_to_fewer_pages_keeps_dispatching():
    """After a large plan, a smaller replan must only require the pages it
    references: the V^T scratch is sliced to the plan's coverage, so a small
    v_cache is accepted."""
    _sm90_or_skip()
    device = torch.device("cuda:0")
    big = _make_batch([6, 6, 120], [2030, 1500, 863], device)
    wrapper = _plan_wrapper(big, device)
    out = wrapper.run(big["q"], (big["k_cache"], big["v_cache"]))
    assert _matched_ratio(out, _reference(big)) >= MATCHED

    small = _make_batch([5, 7, 9], [75, 84, 60], device)
    wrapper.plan(
        small["qo_indptr"],
        small["kv_indptr"],
        small["kv_indices"],
        small["last_page_len"],
        H_QO,
        H_KV,
        HEAD_DIM,
        PAGE,
        causal=True,
        q_data_type=torch.float8_e4m3fn,
        kv_data_type=torch.float8_e4m3fn,
        o_data_type=torch.bfloat16,
    )
    # the small caches hold exactly the pages the small plan references
    out = wrapper.run(small["q"], (small["k_cache"], small["v_cache"]))
    stats = _gqa_ctx_fp8q_sm90_stats()
    assert stats["runs_dispatched"] == 2, stats
    assert _matched_ratio(out, _reference(small)) >= MATCHED


def test_graph_mode_replan_never_swaps_buffer_pointers():
    """In CUDA-graph mode a replan must refresh the plan-owned buffers in
    place (a captured graph holds their pointers); a replan that would need
    bigger buffers declines the specialized kernel instead."""
    _sm90_or_skip()
    device = torch.device("cuda:0")
    wide = _make_batch([6, 6, 120], [2030, 1500, 863], device)
    narrow = _make_batch([5, 7, 9], [75, 84, 60], device)

    # wide first: the narrow replan reuses every buffer in place
    wrapper = _plan_wrapper(wide, device, use_cuda_graph=True)
    wrapper.run(wide["q"], (wide["k_cache"], wide["v_cache"]))
    bufs = wrapper._gqa_ctx_fp8q_sm90_bufs
    ptrs = {name: t.data_ptr() for name, t in bufs.items()}
    wrapper.plan(
        narrow["qo_indptr"],
        narrow["kv_indptr"],
        narrow["kv_indices"],
        narrow["last_page_len"],
        H_QO,
        H_KV,
        HEAD_DIM,
        PAGE,
        causal=True,
        q_data_type=torch.float8_e4m3fn,
        kv_data_type=torch.float8_e4m3fn,
        o_data_type=torch.bfloat16,
    )
    assert wrapper._gqa_ctx_fp8q_sm90_state is not None
    # every retained buffer keeps its pointer (new names may be added: a
    # buffer that never existed has no captured pointer to preserve)
    assert {
        name: wrapper._gqa_ctx_fp8q_sm90_bufs[name].data_ptr() for name in ptrs
    } == ptrs
    out = wrapper.run(narrow["q"], (wide["k_cache"], wide["v_cache"]))
    assert _gqa_ctx_fp8q_sm90_stats()["runs_dispatched"] == 2
    small_ref = dict(narrow)
    small_ref["k_cache"], small_ref["v_cache"] = wide["k_cache"], wide["v_cache"]
    assert _matched_ratio(out, _reference(small_ref)) >= MATCHED

    # narrow first: a wider replan would need a pointer swap -> decline
    # (fresh batches: the replan above wrote through the graph-mode metadata
    # buffers, which _plan_wrapper aliases to the batch tensors)
    wide = _make_batch([6, 6, 120], [2030, 1500, 863], device)
    narrow = _make_batch([5, 7, 9], [75, 84, 60], device)
    _reset_gqa_ctx_fp8q_sm90_stats()
    ws = torch.empty(160 * 1024 * 1024, dtype=torch.uint8, device=device)
    wrapper2 = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        ws,
        kv_layout="NHD",
        backend="specialized",
        use_cuda_graph=True,
        max_total_num_rows=int(wide["qo_indptr"][-1]),
        qo_indptr_buf=wide["qo_indptr"].clone(),
        paged_kv_indptr_buf=wide["kv_indptr"].clone(),
        paged_kv_indices_buf=wide["kv_indices"].clone(),
        paged_kv_last_page_len_buf=wide["last_page_len"].clone(),
    )

    def _plan2(b):
        wrapper2.plan(
            b["qo_indptr"],
            b["kv_indptr"],
            b["kv_indices"],
            b["last_page_len"],
            H_QO,
            H_KV,
            HEAD_DIM,
            PAGE,
            causal=True,
            q_data_type=torch.float8_e4m3fn,
            kv_data_type=torch.float8_e4m3fn,
            o_data_type=torch.bfloat16,
        )

    _plan2(narrow)
    assert _gqa_ctx_fp8q_sm90_stats()["plans_prepared"] == 1
    bufs2 = wrapper2._gqa_ctx_fp8q_sm90_bufs
    ptrs2 = {name: t.data_ptr() for name, t in bufs2.items()}
    seq_lens_before = bufs2["seq_lens"].clone()
    block_table_before = bufs2["block_table"].clone()
    # fits the stock graph buffers, not the retained plan buffers: the
    # explicit plan refuses loudly without refreshing the retained buffers
    with pytest.raises(NotImplementedError, match="never falls back"):
        _plan2(wide)
    stats = _gqa_ctx_fp8q_sm90_stats()
    assert stats["plans_prepared"] == 1, stats  # only the narrow plan armed
    # No run was captured on wrapper2: refusal leaves it unarmed.
    assert wrapper2._gqa_ctx_fp8q_sm90_state is None
    assert "plan: graph-retained workspace capacity" in stats["fallback_reasons"]
    assert {
        name: wrapper2._gqa_ctx_fp8q_sm90_bufs[name].data_ptr() for name in ptrs2
    } == ptrs2
    # the refusal happened before any in-place refresh: a capture from the
    # accepted plan still reads a consistent seq_lens / block_table pair
    assert torch.equal(bufs2["seq_lens"], seq_lens_before)
    assert torch.equal(bufs2["block_table"], block_table_before)
    # the narrow contract replans and keeps dispatching
    _plan2(narrow)
    assert _gqa_ctx_fp8q_sm90_stats()["plans_prepared"] == 2
    out2 = wrapper2.run(narrow["q"], (narrow["k_cache"], narrow["v_cache"]))
    assert _gqa_ctx_fp8q_sm90_stats()["runs_dispatched"] == 1
    assert _matched_ratio(out2, _reference(narrow)) >= MATCHED


def test_kill_switch_before_plan_still_serves_tensor_q_scale(monkeypatch):
    """The row->request map must exist for every specialized-requested plan,
    so on an auto-armed plan a per-sequence q_scale tensor is served by the
    dequant fallback even when the kill switch was set before plan(); an
    explicit backend='specialized' plan raises at plan time instead."""
    _sm90_or_skip()
    device = torch.device("cuda:0")
    monkeypatch.setenv(DISABLE_ENV, "1")
    batch = _make_batch([5, 90, 7], [584, 727, 75], device)
    with pytest.raises(NotImplementedError, match="never falls back"):
        _plan_wrapper(batch, device)
    wrapper = _plan_wrapper(batch, device, backend="auto")
    # distinct non-unit per-request descales (exact powers of two): a scale
    # applied to the wrong request, or not at all, fails the comparison
    q_scale = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float32, device=device)
    out = wrapper.run(batch["q"], (batch["k_cache"], batch["v_cache"]), q_scale=q_scale)
    stats = _gqa_ctx_fp8q_sm90_stats()
    assert stats["runs_dispatched"] == 0
    assert stats["runs_dequant_fallback"] == 1, stats
    assert _matched_ratio(out, _reference(batch, qk_descale=[0.5, 1.0, 2.0])) >= MATCHED


def test_mutated_sm_scale_declines_specialization():
    """Stock auto keeps mutable scales; explicit fixed-scale kernels refuse."""
    _sm90_or_skip()
    device = torch.device("cuda:0")
    batch = _make_batch([5, 90, 7], [584, 727, 75], device)
    wrapper = _plan_wrapper(batch, device, backend="auto")
    wrapper._sm_scale = 0.5
    out = wrapper.run(batch["q"], (batch["k_cache"], batch["v_cache"]))
    stats = _gqa_ctx_fp8q_sm90_stats()
    assert stats["runs_dispatched"] == stats["runs_ineligible"] == 0
    assert stats["runs_dequant_fallback"] == 0
    assert _matched_ratio(out, _reference(batch, sm_scale=0.5)) >= MATCHED
    wrapper._sm_scale = None
    out2 = wrapper.run(batch["q"], (batch["k_cache"], batch["v_cache"]))
    assert _gqa_ctx_fp8q_sm90_stats()["runs_dispatched"] == 0
    assert _matched_ratio(out2, _reference(batch)) >= MATCHED
    explicit = _plan_wrapper(batch, device)
    explicit._sm_scale = 0.5
    with pytest.raises(NotImplementedError, match="never falls back"):
        explicit.run(batch["q"], (batch["k_cache"], batch["v_cache"]))
    explicit._sm_scale = None
    out3 = explicit.run(batch["q"], (batch["k_cache"], batch["v_cache"]))
    assert _gqa_ctx_fp8q_sm90_stats()["runs_dispatched"] == 1
    assert _matched_ratio(out3, _reference(batch)) >= MATCHED


def test_workspace_size_matches_the_selected_plan(monkeypatch):
    """Sizing and planning must select the same backend and query dtype."""
    import flashinfer.prefill as prefill

    _sm90_or_skip()
    device = torch.device("cuda:0")
    batch = _make_batch([5, 90, 7], [584, 727, 75], device)
    native_get = prefill.get_batch_prefill_module
    selected = []

    def get_module(backend, q_dtype, *args):
        selected.append((backend, q_dtype))
        return native_get(backend, q_dtype, *args)

    monkeypatch.setattr(prefill, "get_batch_prefill_module", get_module)

    def query(backend, q_dtype, wrapper=None):
        if wrapper is None:
            ws = torch.empty(16 * 1024 * 1024, dtype=torch.uint8, device=device)
            wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                ws, kv_layout="NHD", backend=backend
            )
        selected.clear()
        saved = dict(wrapper.__dict__)
        try:
            result = wrapper.workspace_size(
                batch["qo_indptr"],
                batch["kv_indptr"],
                batch["kv_indices"],
                batch["last_page_len"],
                H_QO,
                H_KV,
                HEAD_DIM,
                PAGE,
                causal=True,
                q_data_type=q_dtype,
                kv_data_type=torch.float8_e4m3fn,
                o_data_type=torch.bfloat16,
            )
        except NotImplementedError as exc:
            assert "workspace_size is not available" in str(exc)
            result = (type(exc).__name__, str(exc))
        assert selected
        assert wrapper.__dict__.keys() == saved.keys()
        assert all(wrapper.__dict__[key] is value for key, value in saved.items())
        return result, selected[-1]

    stock_fa2 = query("fa2", torch.bfloat16)
    assert stock_fa2[1] == ("fa2", torch.bfloat16)
    assert query("specialized", torch.float8_e4m3fn) == stock_fa2
    stock_fa3 = query("fa3", torch.float8_e4m3fn)
    assert stock_fa3[1] == ("fa3", torch.float8_e4m3fn)
    assert query("auto", torch.float8_e4m3fn) == stock_fa3
    graph_wrapper = _plan_wrapper(batch, device, use_cuda_graph=True, backend="auto")
    assert graph_wrapper._cuda_graph_backend == "fa3"
    monkeypatch.setenv(DISABLE_ENV, "1")
    assert query("auto", torch.float8_e4m3fn) == stock_fa2
    assert query("auto", torch.float8_e4m3fn, graph_wrapper) == stock_fa3
    with pytest.raises(ValueError, match="specialized"):
        query("specialized", torch.bfloat16)


def test_batch_invariant_workspace_size_and_plan_keep_original_dtype():
    from flashinfer.batch_invariant import BatchInvariantUnsupportedError

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("batch-invariant attention requires SM100/SM103/SM107")
    device = torch.device("cuda:0")
    b = _make_batch([4], [16], device)
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        torch.empty(16 << 20, device=device, dtype=torch.uint8),
        backend="auto",
        batch_invariant=True,
    )
    args = (
        b["qo_indptr"],
        b["kv_indptr"],
        b["kv_indices"],
        b["last_page_len"],
        H_QO,
        H_KV,
        HEAD_DIM,
        PAGE,
    )
    opts = dict(causal=True, q_data_type=torch.bfloat16, o_data_type=torch.bfloat16)
    size, int_size = w.workspace_size(*args, **opts)
    assert size >= 0 and int_size == 0
    w.plan(*args, **opts)
    # This geometry would arm ordinary auto. Both public calls must refuse
    # rather than quoting bytes for a plan the invariant backend cannot run.
    opts.update(q_data_type=torch.float8_e4m3fn, kv_data_type=torch.float8_e4m3fn)
    for call in (w.workspace_size, w.plan):
        with pytest.raises(BatchInvariantUnsupportedError):
            call(*args, **opts)
    assert not w._gqa_ctx_fp8q_sm90_requested
    assert w._cached_q_data_type == torch.bfloat16


def test_auto_graph_replan_retains_native_fa3(monkeypatch):
    _sm90_or_skip()
    device = torch.device("cuda:0")
    batch = _make_batch([5, 90, 7], [584, 727, 75], device)
    wrapper = _plan_wrapper(batch, device, use_cuda_graph=True, backend="auto")
    assert wrapper._cuda_graph_backend == "fa3"
    assert getattr(wrapper, "_gqa_ctx_fp8q_sm90_capture_rows", None) is None
    kv = (batch["k_cache"], batch["v_cache"])
    expected = wrapper.run(batch["q"], kv)
    out = torch.empty_like(expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.run(batch["q"], kv, out=out)
    original = batch["kv_indices"].clone()
    for disabled, indices in [(False, original.flip(0)), (True, original)]:
        if disabled:
            monkeypatch.setenv(DISABLE_ENV, "1")
        wrapper.plan(
            batch["qo_indptr"],
            batch["kv_indptr"],
            indices,
            batch["last_page_len"],
            H_QO,
            H_KV,
            HEAD_DIM,
            PAGE,
            causal=True,
            q_data_type=torch.float8_e4m3fn,
            kv_data_type=torch.float8_e4m3fn,
            o_data_type=torch.bfloat16,
        )
        assert wrapper._backend == "fa3"
        assert wrapper._cached_q_data_type == torch.float8_e4m3fn
        reference_batch = dict(batch, kv_indices=indices)
        reference_wrapper = _plan_wrapper(reference_batch, device, backend="fa3")
        expected = reference_wrapper.run(batch["q"], kv)
        eager = wrapper.run(batch["q"], kv)
        assert _matched_ratio(eager, expected) >= MATCHED
        for _ in range(3):
            out.fill_(17)
            graph.replay()
            assert torch.equal(out, eager)
    stats = _gqa_ctx_fp8q_sm90_stats()
    assert stats["plans_prepared"] == stats["runs_dispatched"] == 0
    assert stats["runs_dequant_fallback"] == 0


def test_auto_can_leave_composable_plan_without_reusing_specialized_state(monkeypatch):
    _sm90_or_skip()
    device = torch.device("cuda:0")
    batch = _make_batch([5, 90, 7], [584, 727, 75], device)
    kv = (batch["k_cache"], batch["v_cache"])
    monkeypatch.setenv(DISABLE_ENV, "1")
    wrapper = _plan_wrapper(batch, device, backend="auto")
    assert wrapper._backend == "fa2"
    assert wrapper._cached_q_data_type == torch.bfloat16
    monkeypatch.delenv(DISABLE_ENV)
    # Clearing the switch without replanning must retain the accepted FA2 ABI.
    assert _matched_ratio(wrapper.run(batch["q"], kv), _reference(batch)) >= MATCHED
    assert _gqa_ctx_fp8q_sm90_stats()["runs_dequant_fallback"] == 1
    wrapper.plan(
        batch["qo_indptr"],
        batch["kv_indptr"],
        batch["kv_indices"],
        batch["last_page_len"],
        H_QO,
        H_KV,
        HEAD_DIM,
        PAGE,
        causal=True,
        q_data_type=torch.float8_e4m3fn,
        kv_data_type=torch.float8_e4m3fn,
        o_data_type=torch.bfloat16,
    )
    assert wrapper._backend == "fa3"
    assert wrapper._cached_q_data_type == torch.float8_e4m3fn
    assert not wrapper._gqa_ctx_fp8q_sm90_requested
    assert wrapper._gqa_ctx_fp8q_sm90_state is None
    assert wrapper._gqa_ctx_fp8q_sm90_row_seq is None
    assert wrapper._gqa_ctx_fp8q_sm90_row_seq_batch is None
    before = _gqa_ctx_fp8q_sm90_stats()
    assert _matched_ratio(wrapper.run(batch["q"], kv), _reference(batch)) >= MATCHED
    after = _gqa_ctx_fp8q_sm90_stats()
    assert after["runs_dispatched"] == before["runs_dispatched"] == 0
    assert after["runs_dequant_fallback"] == before["runs_dequant_fallback"]


def test_positional_fp8_scale_args_are_rejected_loudly():
    """The stock positional (q_scale, k_scale, v_scale) *args contract is
    consumed by fp8 stock kernels; the specialized-armed route dequantises Q
    to bf16, so silent dropping must be a loud error instead."""
    _sm90_or_skip()
    device = torch.device("cuda:0")
    batch = _make_batch([5, 90, 7], [584, 727, 75], device)
    wrapper = _plan_wrapper(batch, device)
    ones = torch.ones(3, dtype=torch.float32, device=device)
    with pytest.raises(NotImplementedError, match="positional"):
        wrapper.run(batch["q"], (batch["k_cache"], batch["v_cache"]), ones, ones, ones)
    assert _gqa_ctx_fp8q_sm90_stats()["runs_dispatched"] == 0


def test_rejected_replan_does_not_arm_the_wrapper(monkeypatch):
    """A replan that would arm the specialized kernel but is rejected by the
    seq_lens_q validation must leave the previously accepted (unarmed) plan's
    state and run() behavior unchanged: the arming decision is committed to
    the wrapper only after validation."""
    _sm90_or_skip()
    device = torch.device("cuda:0")
    batch = _make_batch([5, 90, 7], [584, 727, 75], device)
    ws = torch.empty(160 * 1024 * 1024, dtype=torch.uint8, device=device)
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        ws, kv_layout="NHD", backend="auto"
    )
    plan_args = (
        batch["qo_indptr"],
        batch["kv_indptr"],
        batch["kv_indices"],
        batch["last_page_len"],
        H_QO,
        H_KV,
        HEAD_DIM,
        PAGE,
    )
    # accepted plan: bf16 query and KV on the stock route — never armed
    wrapper.plan(
        *plan_args,
        causal=True,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        o_data_type=torch.bfloat16,
    )
    assert not wrapper._gqa_ctx_fp8q_sm90_requested
    # an fp8-Q replan that would arm, rejected by the seq_lens_q validation
    monkeypatch.setenv(DISABLE_ENV, "1")
    bad_lens = torch.tensor([6, 90, 7], dtype=torch.int32)  # != qo_indptr diffs
    with pytest.raises(ValueError, match="seq_lens_q"):
        wrapper.plan(
            *plan_args,
            causal=True,
            q_data_type=torch.float8_e4m3fn,
            kv_data_type=torch.float8_e4m3fn,
            o_data_type=torch.bfloat16,
            seq_lens_q=bad_lens,
        )
    # the rejected replan left the accepted plan unarmed: a bf16 run still
    # takes the stock path (a leaked armed flag would send it down the fp8-Q
    # branch and fail the cached-dtype check after dequantisation)
    assert not wrapper._gqa_ctx_fp8q_sm90_requested
    q_bf16 = batch["q"].float().to(torch.bfloat16)
    k_bf16 = batch["k_cache"].float().to(torch.bfloat16)
    v_bf16 = batch["v_cache"].float().to(torch.bfloat16)
    out = wrapper.run(q_bf16, (k_bf16, v_bf16))
    assert out.shape == batch["q"].shape
    assert _gqa_ctx_fp8q_sm90_stats()["runs_dispatched"] == 0


@pytest.mark.parametrize("mode", ["specialized", "auto", "composable"])
def test_armed_plan_rejects_non_fp8_query_at_run(mode, monkeypatch):
    """The fallback's BF16 ABI does not change its caller's FP8 contract."""
    _sm90_or_skip()
    device = torch.device("cuda:0")
    batch = _make_batch([5, 90, 7], [584, 727, 75], device)
    if mode == "composable":
        monkeypatch.setenv(DISABLE_ENV, "1")
    wrapper = _plan_wrapper(
        batch, device, backend="auto" if mode == "composable" else mode
    )
    if mode == "composable":
        assert wrapper._gqa_ctx_fp8q_sm90_requested
        assert wrapper._cached_q_data_type == torch.bfloat16
        monkeypatch.delenv(DISABLE_ENV)
    q_bf16 = batch["q"].float().to(torch.bfloat16)
    error, reason = (
        (NotImplementedError, "never falls back")
        if mode == "specialized"
        else (ValueError, "q_data_type")
    )
    with pytest.raises(error, match=reason):
        wrapper.run(q_bf16, (batch["k_cache"], batch["v_cache"]))
    assert _gqa_ctx_fp8q_sm90_stats()["backend_dispatches"] == {
        "specialized": 0,
        "composable": 0,
    }
    out = wrapper.run(batch["q"], (batch["k_cache"], batch["v_cache"]))
    stats = _gqa_ctx_fp8q_sm90_stats()
    assert stats["runs_dispatched"] == int(mode == "specialized")
    assert stats["runs_dequant_fallback"] == int(mode == "composable")
    assert _matched_ratio(out, _reference(batch)) >= MATCHED


def test_run_guard_requires_k_cache_page_coverage():
    """The kernel reads K and V at the same physical page ids: a K cache with
    fewer pages than the planned coverage is declined (explicit raises), the
    same rule the V^T coverage check applies to v_cache."""
    _sm90_or_skip()
    device = torch.device("cuda:0")
    batch = _make_batch([5, 90, 7], [584, 727, 75], device)
    wrapper = _plan_wrapper(batch, device)
    short_k = batch["k_cache"][:-1].clone()
    with pytest.raises(NotImplementedError, match="never falls back"):
        wrapper.run(batch["q"], (short_k, batch["v_cache"]))
    stats = _gqa_ctx_fp8q_sm90_stats()
    assert stats["runs_dispatched"] == 0, stats
    assert any("k_cache pages" in r for r in stats["fallback_reasons"]), stats


def test_extreme_descales_match_reference():
    """Per-sequence descale products large enough that |max_score * scale|
    crosses any f16-budget clamp still return the exact softmax value: the
    renormaliser subtracts the raw-domain maximum before the scale folds in.
    (Formerly returned 0: the clamped scaled reference left the exponent
    centered thousands of log2 units above zero.)"""
    _sm90_or_skip()
    device = torch.device("cuda:0")
    batch = _make_batch([16], [16], device)
    for name in ("q", "k_cache", "v_cache"):
        batch[name].view(torch.uint8).fill_(0x38)  # e4m3 1.0
    wrapper = _plan_wrapper(batch, device)
    q_scale = torch.full((1,), 256.0, dtype=torch.float32, device=device)
    k_scale = torch.full((1,), 8.0, dtype=torch.float32, device=device)
    out = wrapper.run(
        batch["q"],
        (batch["k_cache"], batch["v_cache"]),
        q_scale=q_scale,
        k_scale=k_scale,
    )
    assert _gqa_ctx_fp8q_sm90_stats()["runs_dispatched"] == 1
    assert _matched_ratio(out, _reference(batch, qk_descale=[2048.0])) >= MATCHED
    # a descale product beyond f16 range saturates to the one-hot argmax
    # limit of softmax: finite output, never NaN/inf
    huge = torch.full((1,), 1e6, dtype=torch.float32, device=device)
    out2 = wrapper.run(
        batch["q"], (batch["k_cache"], batch["v_cache"]), q_scale=huge, k_scale=huge
    )
    assert bool(out2.float().isfinite().all())


def test_seq_lens_past_page_span_declines():
    """An explicit seq_lens that implies more pages than the request's listed
    span is refused at plan time: the kernel derives its page count from the
    kv length and would otherwise walk the block-table row's zero-padded tail
    (attending to page 0's data)."""
    _sm90_or_skip()
    device = torch.device("cuda:0")
    batch = _make_batch([16], [16], device)  # one listed page
    too_long = torch.tensor([32], dtype=torch.int32, device=device)
    with pytest.raises(NotImplementedError, match="page span"):
        ws = torch.empty(160 * 1024 * 1024, dtype=torch.uint8, device=device)
        wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            ws, kv_layout="NHD", backend="specialized"
        )
        wrapper.plan(
            batch["qo_indptr"],
            batch["kv_indptr"],
            batch["kv_indices"],
            batch["last_page_len"],
            H_QO,
            H_KV,
            HEAD_DIM,
            PAGE,
            causal=True,
            q_data_type=torch.float8_e4m3fn,
            kv_data_type=torch.float8_e4m3fn,
            o_data_type=torch.bfloat16,
            seq_lens=too_long,
        )
    stats = _gqa_ctx_fp8q_sm90_stats()
    assert any("page span" in r for r in stats["fallback_reasons"]), stats


def test_disable_split_kv_declines_specialized():
    """disable_split_kv asks for split-free execution; the specialized kernel
    splits KV for short-query rows (and psplit prefill tiles), so it must not
    run: auto falls back to the FA2 plan (which honors the flag), explicit
    raises."""
    _sm90_or_skip()
    device = torch.device("cuda:0")
    batch = _make_batch([5, 90, 7], [584, 727, 75], device)
    ws = torch.empty(160 * 1024 * 1024, dtype=torch.uint8, device=device)
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        ws, kv_layout="NHD", backend="specialized"
    )
    with pytest.raises(NotImplementedError, match="disable_split_kv"):
        wrapper.plan(
            batch["qo_indptr"],
            batch["kv_indptr"],
            batch["kv_indices"],
            batch["last_page_len"],
            H_QO,
            H_KV,
            HEAD_DIM,
            PAGE,
            causal=True,
            q_data_type=torch.float8_e4m3fn,
            kv_data_type=torch.float8_e4m3fn,
            o_data_type=torch.bfloat16,
            disable_split_kv=True,
        )
    stats = _gqa_ctx_fp8q_sm90_stats()
    assert stats["plans_prepared"] == 0, stats
    assert any("disable_split_kv" in r for r in stats["fallback_reasons"]), stats


def test_graph_replan_across_prefill_boundary_preserves_capture():
    """Live metadata can move between prefill and decode within captured capacity."""
    _sm90_or_skip()
    device = torch.device("cuda:0")
    batch = _make_batch([32], [10003], device)
    wrapper = _plan_wrapper(batch, device, use_cuda_graph=True)
    q = batch["q"]
    kv = (batch["k_cache"], batch["v_cache"])
    # Keep original request metadata apart from the writable graph mirrors.
    indices = batch["kv_indices"].clone()
    indptr = batch["kv_indptr"].clone()
    last = batch["last_page_len"].clone()
    wrapper.run(q, kv)
    state = wrapper._gqa_ctx_fp8q_sm90_state
    assert state.psplit == 2
    out = torch.empty_like(q, dtype=torch.bfloat16)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.run(q, kv, out=out)
    captured = wrapper._gqa_ctx_fp8q_sm90_capture_contract
    pointers = {
        name: value.data_ptr()
        for name, value in wrapper._gqa_ctx_fp8q_sm90_bufs.items()
    }

    for rows in (8, 9, 16, 17, 24, 32):
        cu = batch["qo_indptr"].new_tensor([0, rows])
        wrapper.plan(
            cu,
            indptr,
            indices,
            last,
            H_QO,
            H_KV,
            HEAD_DIM,
            PAGE,
            causal=True,
            q_data_type=torch.float8_e4m3fn,
            kv_data_type=torch.float8_e4m3fn,
            o_data_type=torch.bfloat16,
        )
        state = wrapper._gqa_ctx_fp8q_sm90_state
        assert state.psplit == 2
        assert wrapper._gqa_ctx_fp8q_sm90_capture_contract == captured
        assert {
            name: wrapper._gqa_ctx_fp8q_sm90_bufs[name].data_ptr() for name in pointers
        } == pointers
        eager = wrapper.run(q[:rows], kv)
        for field in ("po", "pml", "po2", "pml2"):
            getattr(state, field).fill_(float("nan"))
        state.guard_dec.fill_(255)
        state.guard_pre.fill_(255)
        out.fill_(123)
        graph.replay()
        assert torch.equal(out[:rows], eager)
        assert torch.all(out[rows:] == 123)
        assert torch.any(state.repair_flags[: rows * H_QO] == 0)
        reference_batch = dict(
            batch,
            q=q[:rows],
            qo_indptr=cu,
            kv_indptr=indptr,
            kv_indices=indices,
            last_page_len=last,
        )
        assert _matched_ratio(out[:rows], _reference(reference_batch)) >= MATCHED


def test_fp8_query_flavor_mismatch_raises():
    """An e5m2 query on an e4m3-planned wrapper must not be served silently:
    the dequant fallback would cast it to bf16 before the stock cached-dtype
    check could see it."""
    _sm90_or_skip()
    device = torch.device("cuda:0")
    batch = _make_batch([5, 90, 7], [584, 727, 75], device)
    wrapper = _plan_wrapper(batch, device)
    q_e5m2 = batch["q"].view(torch.float8_e5m2)
    with pytest.raises(ValueError, match="q_data_type"):
        wrapper.run(q_e5m2, (batch["k_cache"], batch["v_cache"]))
    assert _gqa_ctx_fp8q_sm90_stats()["runs_dispatched"] == 0


def test_one_element_q_scale_broadcasts_in_dequant_fallback(monkeypatch):
    """The dequant fallback treats a 1-element q_scale tensor as the
    per-tensor convention and broadcasts it; any other size that is not the
    planned batch size raises instead of gathering out of bounds. The planned
    batch size counts zero-row requests the row map cannot recover."""
    _sm90_or_skip()
    device = torch.device("cuda:0")
    monkeypatch.setenv(DISABLE_ENV, "1")
    batch = _make_batch([5, 90, 7], [584, 727, 75], device)
    wrapper = _plan_wrapper(batch, device, backend="auto")
    monkeypatch.delenv(DISABLE_ENV)
    one = torch.tensor([2.0], dtype=torch.float32, device=device)
    out = wrapper.run(batch["q"], (batch["k_cache"], batch["v_cache"]), q_scale=one)
    assert _matched_ratio(out, _reference(batch, qk_descale=[2.0, 2.0, 2.0])) >= MATCHED
    bad = torch.tensor([1.0, 1.0], dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match="batch_size=3"):
        wrapper.run(batch["q"], (batch["k_cache"], batch["v_cache"]), q_scale=bad)


def test_native_auto_keeps_positional_fp8_scales_during_replay():
    # Hopper's native ABI indexes Q scales by query head and K/V by KV head.
    _sm90_or_skip()
    device = torch.device("cuda:0")
    batch = _make_batch([5, 90, 7], [584, 727, 75], device)
    q, kv = batch["q"], (batch["k_cache"], batch["v_cache"])
    auto = _plan_wrapper(batch, device, use_cuda_graph=True, backend="auto")
    native = _plan_wrapper(batch, device, backend="fa3")
    scales = [
        torch.full((H_QO,), 2.0, device=device),
        torch.full((H_KV,), 0.25, device=device),
        torch.full((H_KV,), 0.5, device=device),
    ]
    out = torch.empty(q.shape, dtype=torch.bfloat16, device=device)
    auto.run(q, kv, *scales, out=out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        auto.run(q, kv, *scales, out=out)
    for qs, ks, vs in [(2.0, 0.25, 0.5), (0.5, 2.0, 2.0)]:
        for scale, value in zip(scales, (qs, ks, vs), strict=True):
            scale.fill_(value)
        expected = (
            _reference(batch, qk_descale=qs * ks).float().mul(vs).to(torch.bfloat16)
        )
        out.fill_(float("nan"))
        graph.replay()
        assert torch.isfinite(out).all()
        assert _matched_ratio(out, expected) >= MATCHED
        assert _matched_ratio(out, native.run(q, kv, *scales)) >= MATCHED
    assert _gqa_ctx_fp8q_sm90_stats()["runs_dispatched"] == 0


@pytest.mark.parametrize("graph_mode", [False, True])
def test_refused_token_scale_replan_keeps_composable_plan(graph_mode, monkeypatch):
    _sm90_or_skip()
    device = torch.device("cuda:0")
    batch = _make_batch([5, 90, 7], [584, 727, 75], device)
    monkeypatch.setenv(DISABLE_ENV, "1")
    wrapper = _plan_wrapper(batch, device, use_cuda_graph=graph_mode, backend="auto")
    kv = (batch["k_cache"], batch["v_cache"])
    qscale = torch.tensor([0.5, 1.0, 2.0], device=device)
    expected = wrapper.run(batch["q"], kv, q_scale=qscale)
    rowmap = wrapper._gqa_ctx_fp8q_sm90_row_seq
    module = wrapper._cached_module
    plan = wrapper._plan_info

    def replan(**kwargs):
        wrapper.plan(
            batch["qo_indptr"],
            batch["kv_indptr"],
            batch["kv_indices"],
            batch["last_page_len"],
            H_QO,
            H_KV,
            HEAD_DIM,
            PAGE,
            causal=True,
            q_data_type=torch.float8_e4m3fn,
            kv_data_type=torch.float8_e4m3fn,
            o_data_type=torch.bfloat16,
            **kwargs,
        )

    with pytest.raises(ValueError, match="fp16/bf16 query"):
        replan(use_token_head_sf=True)
    assert wrapper._gqa_ctx_fp8q_sm90_requested
    assert wrapper._gqa_ctx_fp8q_sm90_row_seq is rowmap
    assert wrapper._cached_module is module and wrapper._plan_info is plan
    assert wrapper._cached_q_data_type == torch.bfloat16
    assert torch.equal(wrapper.run(batch["q"], kv, q_scale=qscale), expected)
    if graph_mode:
        # A graph-mode FA2 plan cannot change to the FP8 FA3 scheduling ABI.
        monkeypatch.delenv(DISABLE_ENV)
        with pytest.raises(ValueError, match="CUDA graph backend"):
            replan()
        assert wrapper._gqa_ctx_fp8q_sm90_requested
        assert wrapper._gqa_ctx_fp8q_sm90_row_seq is rowmap
        assert wrapper._cached_module is module and wrapper._plan_info is plan
        assert torch.equal(wrapper.run(batch["q"], kv, q_scale=qscale), expected)


def test_distinct_large_raw_scores_preserve_attention_weights():
    _sm90_or_skip()
    device = torch.device("cuda:0")
    batch = _make_batch([1], [2], device)
    batch["q"].view(torch.uint8).fill_(0x60)
    batch["k_cache"].view(torch.uint8).zero_()
    batch["v_cache"].view(torch.uint8).zero_()
    batch["k_cache"][0, 0].view(torch.uint8).fill_(0x60)
    batch["k_cache"][0, 1].view(torch.uint8).fill_(0x62)
    batch["v_cache"][0, 0].view(torch.uint8).fill_(0x38)
    batch["v_cache"][0, 1].view(torch.uint8).fill_(0xB8)
    # Both raw scores overflow FP16, but the scaled logits remain distinct.
    scale = torch.tensor([[1 / 32]], device=device)
    wrapper = _plan_wrapper(batch, device)
    out = wrapper.run(
        batch["q"], (batch["k_cache"], batch["v_cache"]), q_scale=scale, k_scale=scale
    )
    expected = _reference(batch, qk_descale=1 / 1024)
    assert expected.abs().min() > 0.5
    assert torch.isfinite(out).all()
    assert _matched_ratio(out, expected) >= MATCHED


@pytest.mark.parametrize("q_len", [1, 9, 17])
@pytest.mark.parametrize("placement", ["within_k32", "between_k32", "equal_dot"])
def test_small_qk_contributions_survive_large_common_score(q_len, placement):
    """Unequal small terms must survive; equal sums must not depend on placement."""
    _sm90_or_skip()
    device = torch.device("cuda:0")
    batch = _make_batch([q_len], [96], device)
    q = torch.zeros((q_len, H_QO, HEAD_DIM), dtype=torch.float32, device=device)
    k = torch.zeros((96, HEAD_DIM), dtype=torch.float32, device=device)
    signs = (1 - 2 * (torch.arange(96, device=device) % 2)).float()
    if placement == "equal_dot":
        q[..., 0] = q[..., 96] = 128
        q[..., 32:64] = 1 / 128
        k[::2, 0] = 1
        k[1::2, 96] = 1
        k[:, 32:64] = 1
        gap = 0.0  # both classes have the exact dyadic dot 128.25
    else:
        indices = list(range(1, 32)) if placement == "within_k32" else [32, 64, 96]
        q[..., 0] = 256
        q[..., indices] = 1 / 128
        k[:, 0] = 1
        k[:, indices] = signs[:, None]
        gap = len(indices) / 128
    batch["q"].copy_(q)
    batch["k_cache"].copy_(k.reshape_as(batch["k_cache"]))
    batch["v_cache"].copy_(
        signs[:, None].expand(-1, HEAD_DIM).reshape_as(batch["v_cache"])
    )
    wrapper = _plan_wrapper(batch, device, use_cuda_graph=True)
    # Use the stored float32 descale in the analytic oracle.
    descale = torch.tensor([math.sqrt(HEAD_DIM)], dtype=torch.float32, device=device)
    stored_descale = float(descale.cpu()[0])
    expected = []
    for visible in range(97 - q_len, 97):
        plus, minus = (visible + 1) // 2, visible // 2
        centered = gap * stored_descale / math.sqrt(HEAD_DIM)
        expected.append(math.tanh(centered + 0.5 * math.log(plus / minus)))
    reference = torch.tensor(expected, device=device, dtype=torch.bfloat16)[
        :, None, None
    ]
    reference = reference.expand(q_len, H_QO, HEAD_DIM)
    out = torch.empty_like(reference)
    wrapper.run(
        batch["q"], (batch["k_cache"], batch["v_cache"]), k_scale=descale, out=out
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.run(
            batch["q"], (batch["k_cache"], batch["v_cache"]), k_scale=descale, out=out
        )
    out.fill_(float("nan"))
    graph.replay()
    match = torch.isfinite(out) & (
        (out.float() - reference.float()).abs() <= ATOL + RTOL * reference.float().abs()
    )
    assert bool((match.float().mean(-1) >= MATCHED).all())


def _replan_contract(w, b, **opts):
    w.plan(
        b["qo_indptr"],
        b["kv_indptr"],
        b["kv_indices"],
        b["last_page_len"],
        H_QO,
        H_KV,
        HEAD_DIM,
        PAGE,
        causal=True,
        q_data_type=torch.float8_e4m3fn,
        kv_data_type=torch.float8_e4m3fn,
        o_data_type=torch.bfloat16,
        **opts,
    )


def test_explicit_wide_metadata_and_wrapper_isolation():
    _sm90_or_skip()
    device = torch.device("cuda:0")
    a = _make_batch([3, 17], [31, 48], device)
    b = _make_batch([17, 3], [48, 31], device, seed=7)
    for batch in (a, b):
        for key in ("qo_indptr", "kv_indptr", "kv_indices", "last_page_len"):
            batch[key] = batch[key].long()
        # Only the live span participates, not the allocator's reserved suffix.
        batch["kv_indices"] = torch.cat(
            (batch["kv_indices"], batch["kv_indices"].new_tensor([2**32]))
        )
    wa = _plan_wrapper(a, device)
    wb = _plan_wrapper(b, device)
    for w, batch in ((wb, b), (wa, a)):
        state = w._gqa_ctx_fp8q_sm90_state
        assert w._qo_indptr_buf.dtype == torch.int64
        assert state.qo_indptr.dtype == torch.int32
        assert state.qo_indptr.data_ptr() != w._qo_indptr_buf.data_ptr()
        assert state.qo_indptr.tolist() == batch["qo_indptr"].tolist()
        y = w.run(batch["q"], (batch["k_cache"], batch["v_cache"]))
        assert _matched_ratio(y, _reference(batch)) >= MATCHED

    def owned_storage(w):
        return {
            t.untyped_storage().data_ptr() for t in w._gqa_ctx_fp8q_sm90_bufs.values()
        }

    assert owned_storage(wa).isdisjoint(owned_storage(wb))


def test_captured_short_b1_replan_refusals_then_long_replay():
    _sm90_or_skip()
    device = torch.device("cuda:0")
    b = _make_batch([32], [64], device)
    # Separate inputs from graph mirrors. Establish capacity 32, but actually
    # capture with a short live request; the earlier crossing test captures long.
    w = _plan_wrapper(
        dict(
            b,
            **{
                k: b[k].clone()
                for k in ("qo_indptr", "kv_indptr", "kv_indices", "last_page_len")
            },
        ),
        device,
        use_cuda_graph=True,
    )
    short = dict(b, qo_indptr=b["qo_indptr"].new_tensor([0, 8]))
    _replan_contract(w, short)
    q, kv = b["q"], (b["k_cache"], b["v_cache"])
    expected = w.run(q[:8], kv).clone()
    out = torch.empty_like(q, dtype=torch.bfloat16)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        w.run(q, kv, out=out)
    assert _gqa_ctx_fp8q_sm90_stats()["runs_dispatched_capturing"] == 1
    state = w._gqa_ctx_fp8q_sm90_state
    module, info = w._cached_module, w._plan_info
    bad_ids = b["kv_indices"].long()
    bad_ids[0] += 2**32  # Would narrow to the valid physical page 0.
    for candidate, opts, error, message in (
        (b, {"fixed_split_size": 1}, NotImplementedError, "fixed_split_size"),
        (dict(b, kv_indices=bad_ids), {}, ValueError, "physical page id"),
        (
            b,
            {"seq_lens": b["seq_lens"].long() + 2**32},
            (ValueError, NotImplementedError),
            None,
        ),
    ):
        with pytest.raises(error, match=message):
            _replan_contract(w, candidate, **opts)
        assert w._cached_module is module and w._plan_info is info
        assert w._gqa_ctx_fp8q_sm90_state is state
        assert w._qo_indptr_buf.tolist() == [0, 8]
        assert torch.equal(w.run(q[:8], kv), expected)
        out.fill_(123)
        g.replay()
        assert torch.equal(out[:8], expected) and bool((out[8:] == 123).all())
    _replan_contract(w, b)
    out.fill_(float("nan"))
    g.replay()
    assert torch.equal(out, w.run(q, kv))
    assert _matched_ratio(out, _reference(b)) >= MATCHED


def test_independent_wrappers_keep_queued_outputs_on_separate_streams():
    _sm90_or_skip()
    device = torch.device("cuda:0")
    batches = [_make_batch([8, 17], [4099, 97], device, seed=seed) for seed in (43, 97)]
    wrappers = [_plan_wrapper(b, device) for b in batches]
    expected = [_reference(b) for b in batches]
    streams = [torch.cuda.Stream(device=device) for _ in batches]
    outputs = [
        [torch.empty_like(b["q"], dtype=torch.bfloat16) for _ in range(4)]
        for b in batches
    ]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream(device))
    # Interleave asynchronous submissions while every output has its own storage.
    for i in range(4):
        for w, b, stream, dst in zip(wrappers, batches, streams, outputs, strict=True):
            with torch.cuda.stream(stream):
                w.run(b["q"], (b["k_cache"], b["v_cache"]), out=dst[i])
    for stream in streams:
        stream.synchronize()
    for dst, ref in zip(outputs, expected, strict=True):
        assert all(_matched_ratio(y, ref) >= MATCHED for y in dst)
        assert all(torch.equal(dst[0], y) for y in dst[1:])


def test_auto_graph_in_qualified_eager_region_retains_native_replans(monkeypatch):
    _sm90_or_skip()
    device = torch.device("cuda:0")
    actual_properties = torch.cuda.get_device_properties(device)

    class AdmissionProperties:
        # Exercise H200 admission on other SM90 test hosts as well. All CUDA
        # execution and other device properties still belong to the actual GPU.
        name = "NVIDIA H200"
        multi_processor_count = 132
        total_memory = 141 * 1024**3

        def __getattr__(self, name):
            return getattr(actual_properties, name)

    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda *args: AdmissionProperties()
    )
    batch = _make_batch([2048, 1], [2048, 196608], device)
    wrapper = _plan_wrapper(batch, device, use_cuda_graph=True, backend="auto")
    kv = (batch["k_cache"], batch["v_cache"])
    out = torch.empty_like(wrapper.run(batch["q"], kv))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.run(batch["q"], kv, out=out)

    # One fewer live KV token leaves the eager qualification region without
    # changing any graph buffer capacity. Native FA3 supports this replan.
    tail = batch["last_page_len"].clone()
    tail[1] -= 1
    wrapper.plan(
        batch["qo_indptr"],
        batch["kv_indptr"],
        batch["kv_indices"],
        tail,
        H_QO,
        H_KV,
        HEAD_DIM,
        PAGE,
        causal=True,
        q_data_type=torch.float8_e4m3fn,
        kv_data_type=torch.float8_e4m3fn,
        o_data_type=torch.bfloat16,
    )
    reference_batch = dict(batch, last_page_len=tail)
    reference_wrapper = _plan_wrapper(reference_batch, device, backend="fa3")
    expected = reference_wrapper.run(batch["q"], kv)
    eager = wrapper.run(batch["q"], kv)
    assert _matched_ratio(eager, expected) >= MATCHED
    for _ in range(3):
        out.fill_(17)
        graph.replay()
        assert torch.equal(out, eager)
    assert not wrapper._gqa_ctx_fp8q_sm90_auto
    assert getattr(wrapper, "_gqa_ctx_fp8q_sm90_capture_rows", None) is None
    assert _gqa_ctx_fp8q_sm90_stats()["runs_dispatched_capturing"] == 0


def test_eager_auto_scale_miss_preserves_native_plan(monkeypatch):
    _sm90_or_skip()
    device = torch.device("cuda:0")
    actual = torch.cuda.get_device_properties(device)

    class AdmissionProperties:
        name = "NVIDIA H200"
        multi_processor_count = 132
        total_memory = 141 * 1024**3

        def __getattr__(self, name):
            return getattr(actual, name)

    # Exercise the H200 dispatch decision on SM90 CI hosts too.
    if "H200" not in actual.name:
        monkeypatch.setattr(
            torch.cuda, "get_device_properties", lambda *args: AdmissionProperties()
        )
    batch = _make_batch([2048, 1], [2048, 196608], device, seed=9576)
    auto = _plan_wrapper(batch, device, backend="auto")
    native = _plan_wrapper(batch, device, backend="fa3")
    assert auto._gqa_ctx_fp8q_sm90_auto and auto._backend == "fa3"
    plan, module = auto._plan_info, auto._cached_module
    state = auto._gqa_ctx_fp8q_sm90_state
    _reset_gqa_ctx_fp8q_sm90_stats()
    q, kv = batch["q"], (batch["k_cache"], batch["v_cache"])
    out = torch.empty_like(q, dtype=torch.bfloat16)
    references = {scale: _reference(batch, qk_descale=scale) for scale in (1.0, 0.5)}
    tensor_scales = (
        torch.full((H_QO,), 2.0, device=device),
        torch.full((H_KV,), 0.25, device=device),
        torch.full((H_KV,), 2.0, device=device),
    )
    unit_tensors = tuple(torch.ones_like(scale) for scale in tensor_scales)
    cases = [
        ((None, None, None), False, 1, 1.0, 1.0),
        ((2.0, 0.5, 4.0), False, 0, 1.0, 4.0),
        (tensor_scales, True, 0, 0.5, 2.0),
        (unit_tensors, True, 0, 1.0, 1.0),
        ((1.0, 1.0, 1.0), False, 1, 1.0, 1.0),
    ]
    for scales, positional, dispatch, qk, vs in cases:
        saved = tuple(s.clone() if torch.is_tensor(s) else s for s in scales)
        before = _gqa_ctx_fp8q_sm90_stats()["runs_dispatched"]
        out.fill_(float("nan"))
        # Native FP8 head scales are positional tensors; calibration scalars
        # use keywords. Both routes must preserve the original native ABI.
        args = scales if positional else ()
        kwargs = (
            {}
            if positional
            else dict(zip(("q_scale", "k_scale", "v_scale"), scales, strict=True))
        )
        result = auto.run(q, kv, *args, out=out, **kwargs)
        expected = native.run(q, kv, *args, **kwargs)
        ref = (references[qk].float() * vs).to(torch.bfloat16)
        assert result.data_ptr() == out.data_ptr() and torch.isfinite(result).all()
        assert _matched_ratio(result, expected) >= MATCHED
        assert _matched_ratio(result, ref) >= MATCHED
        stats = _gqa_ctx_fp8q_sm90_stats()
        assert stats["runs_dispatched"] - before == dispatch
        assert stats["runs_dequant_fallback"] == 0
        assert auto._plan_info is plan and auto._cached_module is module
        assert auto._gqa_ctx_fp8q_sm90_state is state
        for value, original in zip(scales, saved, strict=True):
            assert (
                torch.equal(value, original)
                if torch.is_tensor(value)
                else value == original
            )
        if vs == 4.0:
            # Ensure the comparison would catch silently dropping the scale.
            assert _matched_ratio(result, references[1.0]) < MATCHED


@pytest.mark.parametrize("shared_prefix", [False, True])
def test_eager_auto_page_coverage_supports_shared_prefix(monkeypatch, shared_prefix):
    _sm90_or_skip()
    device = torch.device("cuda:0")
    actual = torch.cuda.get_device_properties(device)

    class AdmissionProperties:
        name = "NVIDIA H200"
        multi_processor_count = 132
        total_memory = 141 * 1024**3

        def __getattr__(self, name):
            return getattr(actual, name)

    # Exercise H200 admission on SM90 CI hosts, without changing CUDA execution.
    if "H200" not in actual.name:
        monkeypatch.setattr(
            torch.cuda, "get_device_properties", lambda *args: AdmissionProperties()
        )
    batch = _make_batch([1, 2048], [196608, 2048], device, seed=9576)
    if shared_prefix:
        # Both requests reference the same first 128 pages. Shared pages are
        # part of the independently qualified automatic dispatch region.
        shared = torch.arange(128, dtype=torch.int32, device=device)
        batch["kv_indices"][-128:] = shared
        batch["block_table"][1, :128] = shared
    original_ids = batch["kv_indices"].clone()
    auto = _plan_wrapper(batch, device, backend="auto")
    native = _plan_wrapper(batch, device, backend="fa3")
    assert auto._backend == "fa3"
    assert auto._gqa_ctx_fp8q_sm90_auto
    assert auto._gqa_ctx_fp8q_sm90_state is not None
    q, kv = batch["q"], (batch["k_cache"], batch["v_cache"])
    out = torch.full_like(q, float("nan"), dtype=torch.bfloat16)
    before = _gqa_ctx_fp8q_sm90_stats()["runs_dispatched"]
    result = auto.run(q, kv, out=out)
    assert result.data_ptr() == out.data_ptr() and torch.isfinite(result).all()
    assert _gqa_ctx_fp8q_sm90_stats()["runs_dispatched"] - before == 1
    assert _gqa_ctx_fp8q_sm90_stats()["runs_dequant_fallback"] == 0
    assert _matched_ratio(result, native.run(q, kv)) >= MATCHED
    reference = _reference(batch)
    assert _matched_ratio(result, reference) >= MATCHED
    if shared_prefix:
        explicit = _plan_wrapper(batch, device, backend="specialized")
        before = _gqa_ctx_fp8q_sm90_stats()["runs_dispatched"]
        assert _matched_ratio(explicit.run(q, kv), reference) >= MATCHED
        assert _gqa_ctx_fp8q_sm90_stats()["runs_dispatched"] == before + 1
    assert torch.equal(batch["kv_indices"], original_ids)
