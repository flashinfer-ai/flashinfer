# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Public API and benchmark contract tests for selective TopK."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(scope="module")
def benchmark():
    path = (
        Path(__file__).resolve().parents[3]
        / "benchmarks/bench_fp8_mqa_selective_logits.py"
    )
    spec = importlib.util.spec_from_file_location("mqa_oracle_test_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "model,explicit,expected",
    [
        (None, None, 1),
        (None, 4, 4),
        ("Kimi-K3.1-Pro", None, 1),
        ("DS-V4.1-Flash", None, 2),
        ("DS-V4.1-Flash", 1, 1),
        ("DS-V4-Flash", None, 4),
    ],
)
def test_benchmark_compression_ratio(benchmark, model, explicit, expected):
    assert benchmark._compression_ratio(model, explicit) == expected


@pytest.mark.parametrize(
    ("native_first", "failure"),
    [
        (155.81251525878906, None),
        (155.8125, "selective"),
        (156.0, "native producer FP32"),
    ],
)
def test_native_half_cutoff_and_independent_math(benchmark, native_first, failure):
    # At the half midpoint, valid FP32 reduction orders can differ by one ULP.
    # Native rounding makes keys 0 and 1 tie; exact native selection permits 0.
    q = torch.ones((1, 1, 1))
    keys = [torch.tensor([[155.8125], [155.82]])]
    groups = SimpleNamespace(q_prefix=[0, 1], real_ends=[2])
    options = dict(
        outputs={"full_gvr2": torch.tensor([[1]]), "selective": torch.tensor([[0]])},
        q=q,
        kv=keys,
        scales=[torch.ones(2)],
        weights=torch.ones((1, 1)),
        groups=groups,
        top_k=1,
        atol=1e-4,
        rtol=1e-4,
        logits_dtype=torch.float16,
        native_scores=torch.tensor([[native_first, 155.82]]),
    )
    if failure:
        with pytest.raises(AssertionError, match=failure):
            benchmark._check_reference(**options)
    else:
        result, recall = benchmark._check_reference(**options)
        assert result["selective"] == 0
        # The recall is against the FP32 scores, where key 1 alone is the top-1.
        assert recall == {"full_gvr2": 1.0, "selective": 0.0}
        assert 0 < result["native_producer_fp32"] < 1e-4


@pytest.mark.parametrize(
    ("deterministic", "sort", "indices", "failure"),
    [
        (False, False, [3, 2], None),
        (True, False, [3, 0], None),
        (True, False, [3, 2], "wrong cutoff tie"),
        (False, True, [2, 3], None),
        (False, True, [3, 0], "unsorted indices"),
        (True, True, [0, 3], None),
        (True, True, [2, 3], "wrong cutoff tie"),
        (True, True, [3, 0], "unsorted indices"),
    ],
)
def test_benchmark_cutoff_and_order(benchmark, deterministic, sort, indices, failure):
    args = dict(
        outputs={
            "selective": torch.tensor([indices]),
            "full_gvr2": torch.tensor([[3, 2]]),
        },
        q=torch.ones(1, 1, 1),
        kv=[torch.tensor([[1.0], [1.0], [1.0], [2.0]])],
        scales=[torch.ones(4)],
        weights=torch.ones(1, 1),
        groups=SimpleNamespace(q_prefix=[0, 1], real_ends=[4]),
        top_k=2,
        atol=0,
        rtol=0,
        logits_dtype=torch.float32,
        deterministic=deterministic,
        sort=sort,
    )
    if failure:
        with pytest.raises(AssertionError, match=failure):
            benchmark._check_reference(**args)
    else:
        assert benchmark._check_reference(**args)[0]["selective"] == 0


def test_benchmark_native_tie_with_fp32_logits(benchmark):
    # BF16 head arithmetic rounds the second dot to one before FP32 ranking.
    options = dict(
        q=torch.ones(1, 1, 1),
        kv=[torch.tensor([[1.0], [1.001]])],
        scales=[torch.ones(2)],
        weights=torch.ones(1, 1),
        groups=SimpleNamespace(q_prefix=[0, 1], real_ends=[2]),
        top_k=1,
        math_mode="native_bf16",
        logits_dtype=torch.float32,
        deterministic=True,
        atol=0,
        rtol=0,
    )
    assert (
        benchmark._check_reference({"selective": torch.tensor([[0]])}, **options)[0][
            "selective"
        ]
        == 0
    )
    with pytest.raises(AssertionError, match="wrong cutoff tie"):
        benchmark._check_reference({"selective": torch.tensor([[1]])}, **options)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("settle_seconds", [0.0, 2.0])
def test_same_route_settles_before_each_timed_block(
    benchmark, monkeypatch, reverse, settle_seconds
):
    state = {"time": 0.0, "timed": False}
    calls, samples = [], []

    def call(label):
        calls.append((label, state["timed"]))
        state["time"] += 0.25

    def full():
        call("a")

    def selective():
        call("b")

    def event(fn):
        state["timed"] = True
        samples.append(len(calls))
        fn()
        state["timed"] = False
        return 250000.0

    def sleep(seconds):
        state["time"] += seconds

    monkeypatch.setattr(
        benchmark,
        "time",
        SimpleNamespace(
            perf_counter=lambda: state["time"],
            time_ns=lambda: int((1700000000 + state["time"]) * 1e9),
            sleep=sleep,
        ),
    )
    monkeypatch.setattr(
        benchmark,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None)),
    )
    monkeypatch.setattr(benchmark, "_record_event", event)
    a, b, pauses = benchmark._paired_events(
        full, selective, 20, 30, reverse=reverse, settle_seconds=settle_seconds
    )
    assert a == b == [250000.0] * 30
    assert len(samples) == 60
    order = ("b", "a") if reverse else ("a", "b")
    for block, label in enumerate(order):
        first = samples[block * 30]
        assert calls[first : first + 30] == [(label, True)] * 30
        if settle_seconds:
            assert calls[first - 8 : first] == [(label, False)] * 8
        warmup = pauses[block]["pre_block_warmup"]
        assert warmup["route"] == label
        assert warmup["replays"] == int(settle_seconds / 0.25)
        assert warmup["elapsed_s"] == settle_seconds
    for label in ("a", "b"):
        assert calls.count((label, False)) == 20 + int(settle_seconds / 0.25)
    benchmark._validate_pauses(pauses, 30, reverse, settle_seconds)


@pytest.mark.parametrize("duration", [-1.0, float("nan"), float("inf")])
def test_invalid_settling_duration_is_rejected_before_cuda(benchmark, duration):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        benchmark._paired_events(None, None, 20, 30, settle_seconds=duration)


@pytest.mark.parametrize("defect", ["wrong_route", "too_short", "after_block_start"])
def test_settling_evidence_must_precede_its_own_block(benchmark, defect):
    pauses = [
        dict(
            after=label,
            samples=30,
            elapsed_s=5.0,
            block_start_utc_ns=4000000000,
            block_end_utc_ns=5000000000,
            pre_block_warmup=dict(
                route=label,
                requested_s=2.0,
                elapsed_s=2.0,
                replays=100,
                start_utc_ns=1000000000,
                end_utc_ns=3000000000,
            ),
        )
        for label in ("a", "b")
    ]
    benchmark._validate_pauses(pauses, 30, settle_seconds=2.0)
    warmup = pauses[1]["pre_block_warmup"]
    if defect == "wrong_route":
        warmup["route"] = "a"
    elif defect == "too_short":
        warmup["elapsed_s"] = 1.9
    else:
        warmup["end_utc_ns"] = 4500000000
    with pytest.raises(ValueError, match="same-route warmup"):
        benchmark._validate_pauses(pauses, 30, settle_seconds=2.0)


@pytest.mark.parametrize(
    ("live", "capacity", "ratio", "expected"),
    [
        (8192, None, 1, (8192, 8192)),
        (8192, None, 4, (8192, 2048)),
        (8192, 1048576, 1, (1048576, 1048576)),
        (8192, 1048576, 4, (1048576, 262144)),
        (8193, 8195, 4, (8195, 2048)),
    ],
)
def test_context_capacity_uses_original_tokens(
    benchmark, live, capacity, ratio, expected
):
    assert benchmark._context_capacity(live, capacity, ratio) == expected


def test_zero_physical_capacity_is_rejected(benchmark):
    with pytest.raises(ValueError, match="at least one physical key"):
        benchmark._context_capacity(1, None, 4)


@pytest.mark.parametrize("capacity", [0, -1, 4096])
def test_context_capacity_rejected_before_cuda(benchmark, monkeypatch, capacity):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--q",
            "8192",
            "--kv",
            "8192",
            "--max-context-length",
            str(capacity),
        ],
    )
    with pytest.raises(ValueError, match="max-context-length"):
        benchmark.main()


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or importlib.util.find_spec("cutlass") is None
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="requires SM100/SM103 and CuTe DSL",
)
@pytest.mark.parametrize("batch_size,encoding", [(1, "fp8"), (2, "fp8"), (4, "mxfp4")])
def test_fixed_context_capacity_keeps_live_oracle_bounds(
    benchmark, batch_size, encoding
):
    args = SimpleNamespace(
        q=64 // batch_size,
        batch_size=batch_size,
        compression_ratio=4,
        max_context_length=65536,
        backend="cutedsl",
        num_heads=64,
        head_dim=128,
        page_size=128,
        top_k=512,
        qkv_dtype=encoding,
        logits_dtype="float32",
        input_distribution="model",
        model_profile="DS-V4-Flash",
        model_config="DS-V4-Flash",
        full_query_tile=None,
        full_epi_subtiles=1,
        full_w_cache_regs=160,
        seed=1,
        warmups=1,
        repeats=1,
        settle_seconds=0.0,
        layer_only=True,
    )
    result = benchmark.run_row(4096, args)
    assert result["kv"] == 4096
    step_work = result["protocol"]["step_work"]
    assert ("no-op" in step_work) == (encoding != "fp8")
    assert ("scorer schedule" in step_work) == (encoding == "fp8")
    assert result["physical_kv"] == 1024
    assert result["max_context_length"] == 65536
    assert result["physical_capacity"] == 16384
    assert result["capacity_pages_per_request"] == 128
    assert result["total_q"] == 64
    assert result["full_config"]["logical_score_width"] == (
        16384 if encoding == "fp8" else 1024
    )
    assert result["correctness"]["rows"] == 64
    assert result["correctness"]["exact_error"] == 0
    assert result["correctness"]["max_topk_value_error_before"]["selective"] < 1e-4
    assert result["correctness"]["max_topk_value_error_after"]["selective"] < 1e-4


def test_summary_validates_identity_and_duplicates_without_cuda(benchmark, tmp_path):
    import json
    import subprocess

    pauses = [
        dict(
            after=route,
            samples=1,
            elapsed_s=5.0,
            block_start_utc_ns=4,
            pre_block_warmup=dict(
                route=route,
                requested_s=0.0,
                elapsed_s=0.0,
                replays=0,
                start_utc_ns=1,
                end_utc_ns=2,
            ),
        )
        for route in ("a", "b")
    ]
    samples = dict(raw_us=[10.0], median_us=10.0, p10_us=10.0, p90_us=10.0)
    row = dict(
        bs=1,
        q=8,
        num_heads=64,
        top_k=512,
        compression_ratio=1,
        kv=1024,
        correctness=dict(exact_error=0),
        full_gvr2=samples,
        selective=samples,
        step=dict(full_gvr2=samples, selective=samples, post_component_pauses=pauses),
        protocol=dict(
            order="AxN-5s-BxN-5s",
            samples_per_route=1,
            samples_per_block=1,
            sleep_between_samples=False,
            a="full_gvr2",
            b="selective",
            post_component_pauses=pauses,
            steady_state_warmup_requested_s=0.0,
        ),
    )
    result = dict(
        schema_version=21,
        status="partial",
        device=dict(name="B200"),
        environment=dict(torch="test"),
        rows=[row],
    )
    path = tmp_path / "result.json"
    path.write_text(json.dumps(result))
    rendered = subprocess.run(
        [sys.executable, benchmark.__file__, "--summarize", str(path)],
        check=True,
        text=True,
        capture_output=True,
    ).stdout
    assert "MXFP4/MXFP8 dense fallback has no setup work" in rendered
    assert "Partial successful prefixes only" in rendered
    assert "| gvr_2 |" in rendered
    large = {**row, "top_k": 16384, "kv": 65536, "q": 4096}
    mixed = {**result, "rows": [row, large]}
    report = benchmark._render_results([("mixed", mixed)])
    assert "| auto |" in report and "| gvr_2 |" in report
    with pytest.raises(ValueError, match="duplicate comparison"):
        benchmark._render_results([("one", result), ("two", result)])
    variants = [("legacy", result)] + [
        (
            str((det, sort)),
            {**result, "rows": [{**row, "deterministic": det, "sort": sort}]},
        )
        for det in (False, True)
        for sort in (False, True)
    ]
    report = benchmark._render_results(variants)
    assert "deterministic=unrecorded, sort=unrecorded" in report
    for det in (False, True):
        for sort in (False, True):
            assert f"deterministic={det}, sort={sort}" in report
    with pytest.raises(ValueError, match="duplicate comparison"):
        benchmark._render_results([variants[-1], variants[-1]])
    with pytest.raises(ValueError, match="invalid deterministic/sort flags"):
        benchmark._render_results(
            [("incomplete", {**result, "rows": [{**row, "sort": True}]})]
        )
    other = {**result, "device": {"name": "different"}}
    other["rows"] = [{**row, "kv": 2048}]
    with pytest.raises(ValueError, match="one environment/GPU"):
        benchmark._render_results([("one", result), ("two", other)])


@pytest.fixture
def continuous_dispatch(monkeypatch):
    import flashinfer
    from flashinfer.experimental import attn_scores

    seen = {}

    class Plan:
        def __init__(self, **kw):
            seen.update(kw)
            self.top_k = kw["top_k"]

        def plan(self, *args, **kw):
            return args, kw

        plan_ranges = plan
        prepare_pool = plan

        def run(self, *args, **kw):
            return args, kw

    monkeypatch.setattr(attn_scores, "_continuous_plan_factory", lambda backend: Plan)
    public = flashinfer.FP8MQATopKWrapper
    op = public(
        max_context_length=8192,
        max_chunk_size=64,
        max_batch_size=1,
        device="cuda",
        backend="cutedsl",
        num_heads=64,
        qkv_dtype="mxfp4",
        logits_dtype=torch.bfloat16,
    )
    return op, seen


def test_continuous_public_dispatch_and_signatures(continuous_dispatch):
    import inspect
    import flashinfer

    op, seen = continuous_dispatch
    public = type(op)
    assert public is flashinfer.attn_scores.FP8MQATopKWrapper
    assert (
        inspect.signature(public).parameters["num_heads"].default
        is inspect.Parameter.empty
    )
    assert tuple(inspect.signature(public.plan).parameters) == (
        "self",
        "qo_indptr",
        "kv_indptr",
        "num_query_rows",
        "next_n",
        "host_length_hints",
    )
    assert tuple(inspect.signature(public.run).parameters) == (
        "self",
        "q",
        "weights",
        "k",
        "k_scale",
        "out",
        "q_scale",
        "candidate_blocks",
    )
    for name, default in (
        ("publish_candidate_blocks", False),
        ("candidate_capacity", 0),
        ("deterministic", False),
        ("sort", False),
        ("acc_dtype", torch.float32),
        ("return_topk_scores", False),
        ("return_valid_lengths", False),
        ("paired_head_sum", False),
    ):
        parameter = inspect.signature(public).parameters[name]
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default == default
    parameter = inspect.signature(public.run).parameters["candidate_blocks"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is None
    for method, names, kw_only in (
        (
            public.plan_ranges,
            ("self", "starts", "ends", "qo_indptr", "physical_kv_indptr"),
            ("qo_indptr", "physical_kv_indptr"),
        ),
        (
            public.run_scaled,
            ("self", "q", "kv", "weights", "out", "candidate_blocks"),
            ("out", "candidate_blocks"),
        ),
        (public.prepare_pool, ("self", "k", "k_scale"), ("k_scale",)),
    ):
        params = inspect.signature(method).parameters
        assert tuple(params) == names
        assert all(params[n].kind is inspect.Parameter.KEYWORD_ONLY for n in kw_only)
    assert op.plan_ranges(1, 2, qo_indptr=3, physical_kv_indptr=4) == (
        (1, 2),
        {"qo_indptr": 3, "physical_kv_indptr": 4},
    )
    assert seen["logits_dtype"] == torch.bfloat16
    assert seen["publish_candidate_blocks"] is False
    assert seen["candidate_capacity"] == 0
    assert seen["deterministic"] is op.deterministic is False
    assert seen["sort"] is op.sort is False
    assert seen["return_topk_scores"] is op.return_topk_scores is False
    assert op.top_k == seen["top_k"]
    assert seen["acc_dtype"] == torch.float32
    scored = public(
        max_context_length=131072,
        max_chunk_size=64,
        max_batch_size=1,
        device="cuda",
        backend="cutedsl",
        num_heads=64,
        top_k=2048,
        logits_dtype=torch.float16,
        math_mode="native_fp16",
        acc_dtype=torch.float16,
        return_topk_scores=True,
        return_valid_lengths=True,
    )
    assert seen["return_topk_scores"] is scored.return_topk_scores is True
    assert seen["return_valid_lengths"] is True
    assert seen["acc_dtype"] == torch.float16
    assert op.plan(1, 2) == (
        (1, 2),
        {"num_query_rows": None, "next_n": None, "host_length_hints": None},
    )
    hints = (torch.tensor([3]), torch.tensor([4]))
    args, forwarded = op.plan(1, 2, num_query_rows=3, next_n=1, host_length_hints=hints)
    assert args == (1, 2)
    assert forwarded["num_query_rows"] == 3
    assert forwarded["next_n"] == 1
    assert forwarded["host_length_hints"] is hints
    for name in ("page_size", "block_table", "kv_layout", "num_pages"):
        assert name not in inspect.signature(public).parameters


def test_scaled_inputs_share_storage(continuous_dispatch):
    op, _ = continuous_dispatch
    q = torch.tensor([[-1]], dtype=torch.int8)
    k = torch.tensor([[-128], [127]], dtype=torch.int8)
    scale = torch.tensor([0x01020304, 0x05060708], dtype=torch.int32)
    w = torch.ones(1)
    qs = torch.ones(1, dtype=torch.int32)
    pair = (k, scale)
    out = torch.empty(1, dtype=torch.int32)
    for args, kw in (
        op.run(q, w, k, k_scale=scale, q_scale=qs, out=out),
        op.run_scaled((q, qs), pair, w, out=out),
    ):
        assert args[0].dtype == args[2].dtype == torch.uint8
        assert args[0].data_ptr() == q.data_ptr() and args[2].data_ptr() == k.data_ptr()
        assert args[1] is w and kw["q_scale"] is qs and kw["out"] is out
        assert kw["candidate_blocks"] is None
        assert kw["k_scale"].data_ptr() == scale.data_ptr()
        torch.testing.assert_close(kw["k_scale"], scale.view(torch.uint8).reshape(2, 4))
    for args, kw in (op.prepare_pool(pair), op.prepare_pool(k, k_scale=scale)):
        assert args[0].dtype == torch.uint8 and args[0].data_ptr() == k.data_ptr()
        assert kw["k_scale"].data_ptr() == scale.data_ptr()
    for invalid_q in ((q,), (q, None), (None, qs)):
        with pytest.raises((ValueError, TypeError), match="Q"):
            op.run_scaled(invalid_q, pair, w)
    with pytest.raises(ValueError, match="pass"):
        op.run_scaled((q, qs), (k,), w)
    with pytest.raises(ValueError, match="pass"):
        op.prepare_pool(pair, k_scale=scale)
    with pytest.raises(TypeError, match="tensors"):
        op.run_scaled(q, (None, scale), w)
    with pytest.raises(ValueError, match="contiguous"):
        op.prepare_pool((k, torch.zeros(4, dtype=torch.int32)[::2]))


@pytest.mark.parametrize(
    ("publish_candidate_blocks", "candidate_capacity"), [(True, 0), (False, 2048)]
)
def test_candidate_public_dispatch(
    monkeypatch, publish_candidate_blocks, candidate_capacity
):
    import flashinfer
    from flashinfer.experimental import attn_scores

    seen = {}
    blocks = torch.empty((8, 2048), dtype=torch.int32)
    valid_lens = torch.empty(8, dtype=torch.int32)
    output = torch.empty((8, 512), dtype=torch.int32)

    class Plan:
        def __init__(self, **kwargs):
            seen.update(kwargs)
            self.candidate_blocks = blocks
            self.candidate_valid_lens = valid_lens

        def run(self, *args, **kwargs):
            seen["run"] = kwargs
            return output

    monkeypatch.setattr(attn_scores, "_continuous_plan_factory", lambda backend: Plan)
    op = flashinfer.FP8MQATopKWrapper(
        max_context_length=32768,
        max_chunk_size=8,
        max_batch_size=1,
        device="cuda",
        num_heads=32,
        top_k=512,
        compression_ratio=1,
        qkv_dtype="mxfp4",
        logits_dtype=torch.bfloat16,
        math_mode="native_bf16",
        model_config="DS-V4.1-Flash",
        publish_candidate_blocks=publish_candidate_blocks,
        candidate_capacity=candidate_capacity,
    )
    assert seen["publish_candidate_blocks"] is publish_candidate_blocks
    assert seen["candidate_capacity"] == candidate_capacity
    candidate_input = blocks if candidate_capacity else None
    payload = torch.empty(1, dtype=torch.uint8)
    assert (
        op.run(
            payload, payload, payload, k_scale=payload, candidate_blocks=candidate_input
        )
        is output
    )
    assert seen["run"]["candidate_blocks"] is candidate_input
    if publish_candidate_blocks:
        assert op.candidate_blocks is blocks
        assert op.candidate_valid_lens is valid_lens


_FP16_ACC = dict(
    math_mode="native_fp16",
    qkv_dtype="fp8",
    num_heads=64,
    logits_dtype=torch.float16,
    top_k=2048,
)


def test_selective_acc_dtype_accepted():
    from flashinfer.experimental.attn_scores._selective_math_policy import (
        validate_acc_dtype,
    )

    assert validate_acc_dtype(torch.float16, **_FP16_ACC) == torch.float16
    # H32 also accumulates in FP16 with top_k = 512 (GLM-5.3-Flash); H64 does not.
    h32 = {**_FP16_ACC, "num_heads": 32, "top_k": 512}
    assert validate_acc_dtype(torch.float16, **h32) == torch.float16
    # H4 accumulates in FP16 for all supported top_k values (512, 1024, 2048).
    for top_k in (512, 1024, 2048):
        h4 = {**_FP16_ACC, "num_heads": 4, "top_k": top_k}
        assert validate_acc_dtype(torch.float16, **h4) == torch.float16
    for other in (torch.bfloat16, None):
        with pytest.raises(ValueError, match="acc_dtype must be"):
            validate_acc_dtype(other, **_FP16_ACC)


@pytest.mark.parametrize(
    "change",
    [
        {"math_mode": "native_bf16"},
        {"math_mode": "relu_fast"},
        {"qkv_dtype": "mxfp4"},
        {"qkv_dtype": "mxfp8"},
        {"num_heads": 8},
        {"logits_dtype": torch.float32},
        {"top_k": 512},
        {"num_heads": 32, "top_k": 1024},
    ],
    ids=[
        "native_bf16",
        "relu_fast",
        "mxfp4",
        "mxfp8",
        "h8",
        "fp32_logits",
        "h64_top_k512",
        "h32_top_k1024",
    ],
)
def test_selective_acc_dtype_rejected(change):
    from flashinfer.experimental.attn_scores._selective_math_policy import (
        validate_acc_dtype,
    )

    options = {**_FP16_ACC, **change}
    # FP32 accumulation is the default and is accepted with every mode.
    assert validate_acc_dtype(torch.float32, **options) == torch.float32
    with pytest.raises(ValueError, match="acc_dtype=torch.float16 requires") as error:
        validate_acc_dtype(torch.float16, **options)
    # The message names the values it was given.
    for name, value in change.items():
        assert f"{name}={value!r}" in str(error.value)


def test_selective_warning_and_lazy_import_in_fresh_process():
    import subprocess
    import textwrap

    program = r"""
        import sys
        import warnings
        import flashinfer
        from flashinfer.api_logging import ExperimentalWarning
        assert "flashinfer.experimental.attn_scores.selective_prefill" not in sys.modules
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ExperimentalWarning)
            for _ in range(2):
                try:
                    flashinfer.FP8MQATopKWrapper(
                        num_heads=64, strategy="full", max_context_length=1024,
                        max_chunk_size=4, max_batch_size=1, device="cuda"
                    )
                except ValueError:
                    pass
                else:
                    raise AssertionError("full must be rejected")
        assert len([w for w in caught if issubclass(w.category, ExperimentalWarning)]) == 1
    """
    subprocess.run(
        [sys.executable, "-c", textwrap.dedent(program)], check=True, timeout=120
    )


def _supports_selective_gpu():
    return (
        torch.cuda.is_available()
        and importlib.util.find_spec("cutlass") is not None
        and torch.cuda.get_device_capability() in ((10, 0), (10, 3))
    )


@pytest.mark.skipif(
    not _supports_selective_gpu(), reason="requires SM100/SM103 and CuTe DSL"
)
def test_benchmark_cli_smoke(tmp_path):
    import json
    import os
    import subprocess

    script = (
        Path(__file__).resolve().parents[3]
        / "benchmarks/bench_fp8_mqa_selective_logits.py"
    )
    output = tmp_path / "result.json"
    run = subprocess.run(
        [
            sys.executable,
            str(script),
            "--total-q",
            "64",
            "--batch-size",
            "2",
            "--kv",
            "4096",
            "--num-heads",
            "64",
            "--top-k",
            "512",
            "--warmups",
            "1",
            "--repeats",
            "2",
            "--settle-seconds",
            "0",
            "--math-mode",
            "relu_fast",
            "--deterministic",
            "--sort",
            "--weights-dtype",
            "float32",
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    data = json.loads(output.read_text())
    assert (
        data["rows"][0]["bs"],
        data["rows"][0]["q"],
        data["rows"][0]["total_q"],
    ) == (2, 32, 64)
    assert data["status"] == "complete" and "PASS H64" in run.stdout
    assert data["rows"][0]["deterministic"] is True and data["rows"][0]["sort"] is True
    assert len(data["rows"]) == 1 and data["rows"][0]["correctness"]["exact_error"] == 0
    summary = subprocess.run(
        [sys.executable, str(script), "--summarize", str(output)],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert summary.returncode == 0, summary.stdout + summary.stderr
    assert "comparisons" in summary.stdout


@pytest.mark.parametrize(
    "option,value,message",
    [
        ("device", "cpu", "CUDA"),
        ("device", None, "CUDA"),
        ("max_batch_size", "2", "max_batch_size"),
        ("max_batch_size", None, "max_batch_size"),
    ],
)
def test_candidate_rejects_invalid_dispatch_before_cuda(option, value, message):
    from flashinfer.attn_scores import FP8MQATopKWrapper

    if importlib.util.find_spec("cutlass") is None:
        pytest.skip("requires CuTe DSL")
    opts = dict(
        max_context_length=8192,
        max_chunk_size=1024,
        max_batch_size=2,
        device="cuda",
        num_heads=32,
        candidate_capacity=2048,
    )
    opts[option] = value
    with pytest.raises(ValueError, match=message):
        FP8MQATopKWrapper(**opts)


@pytest.mark.skipif(
    not _supports_selective_gpu(), reason="requires SM100/SM103 and CuTe DSL"
)
def test_benchmark_cli_fp16_accumulation(tmp_path):
    import json
    import subprocess

    script = (
        Path(__file__).resolve().parents[3]
        / "benchmarks/bench_fp8_mqa_selective_logits.py"
    )
    output = tmp_path / "result.json"
    arguments = "--q 64 --kv 4096 --num-heads 32 --top-k 512 --input-distribution model"
    arguments += " --q-full-range"
    arguments += " --math-mode native_fp16 --logits-dtype float16 --acc-dtype float16"
    arguments += " --warmups 1 --repeats 2 --settle-seconds 0"
    run = subprocess.run(
        [sys.executable, str(script), *arguments.split(), "--output", str(output)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    data = json.loads(output.read_text())
    assert data["status"] == "complete" and "PASS H32" in run.stdout
    assert len(data["rows"]) == 1
    # What the wrapper was given, and what its filter accumulates in.
    assert data["rows"][0]["acc_dtype"] == "float16"
    assert data["rows"][0]["filter_acc_dtype"] == "float16"
    # The recall is against the Q as passed in, not the Q the filter rescales.
    assert data["rows"][0]["q_full_range"] is True
    recall = data["rows"][0]["correctness"]["topk_recall"]
    assert recall["full_gvr2"] >= 0.999 and 0.99 <= recall["selective"] <= 1.0


@pytest.mark.parametrize("flag", [0, 1, "true"])
def test_return_topk_scores_requires_bool(flag):
    from flashinfer.attn_scores import FP8MQATopKWrapper

    for backend, heads, ratio in (("cutedsl", 32, 1), ("auto", 4, 4)):
        with pytest.raises(TypeError, match="return_topk_scores"):
            FP8MQATopKWrapper(
                max_context_length=8192,
                num_heads=heads,
                top_k=512,
                compression_ratio=ratio,
                max_chunk_size=64,
                max_batch_size=1,
                device="cuda",
                backend=backend,
                return_topk_scores=flag,
            )


def test_return_valid_lengths_requires_scores():
    from flashinfer.attn_scores import FP8MQATopKWrapper

    options = dict(
        max_context_length=8192,
        num_heads=64,
        max_chunk_size=64,
        max_batch_size=1,
        device="cuda",
        backend="cutedsl",
    )
    with pytest.raises(ValueError, match="return_topk_scores"):
        FP8MQATopKWrapper(**options, return_valid_lengths=True)
    with pytest.raises(TypeError, match="return_valid_lengths"):
        FP8MQATopKWrapper(**options, return_topk_scores=True, return_valid_lengths=1)


def test_selective_compile_cache_includes_gvr_source():
    from pathlib import Path
    from flashinfer.experimental.attn_scores._compile_cache import _source_files

    gvr = str(
        Path(__file__).resolve().parents[3]
        / "flashinfer"
        / "topk_varlen"
        / "kernels"
        / "gvr2_topk_decode.py"
    )
    assert gvr in _source_files()


def test_compile_cache_falls_back_on_lock_oserror(monkeypatch):
    from flashinfer.experimental.attn_scores import _compile_cache as cache

    calls = []

    def fake_build(module, name, compile_fn, sources, **kwargs):
        raise PermissionError("read-only lock dir")

    monkeypatch.setattr(cache, "build_and_load_cute_dsl_kernel", fake_build)
    monkeypatch.setattr(cache, "_compile_in_process", lambda fn: fn())

    @cache.disk_cached_compile("lock_test")
    def compile_entry(x):
        calls.append(x)
        return f"compiled:{x}"

    assert compile_entry(7) == "compiled:7"
    assert calls == [7]

    # An OSError raised inside compile_fn itself must propagate, not retry.
    def fake_build_runs(module, name, compile_fn, sources, **kwargs):
        return compile_fn()

    monkeypatch.setattr(cache, "build_and_load_cute_dsl_kernel", fake_build_runs)

    @cache.disk_cached_compile("compile_err_test")
    def failing_entry():
        raise OSError("compiler failed")

    with pytest.raises(OSError, match="compiler failed"):
        failing_entry()


def test_pooled_and_paged_geometry_validation():
    pytest.importorskip("cutlass")
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.fp8_queue_recovery import (
        FP8PrefillMQALogitsKernel,
    )
    from flashinfer.experimental.attn_scores.kernels.selective_topk.prefill.pooled_selection import (
        PooledSelector,
        compile_pooled_selector,
    )

    with pytest.raises(ValueError, match="multiple-of-4"):
        PooledSelector(5, 1, 2)
    with pytest.raises(ValueError, match="pooled capacity"):
        compile_pooled_selector(512, 1, 2, arena_cols=10)
    for page_size, block_kv in ((128, 64), (64, 64), (64, 96)):
        with pytest.raises(ValueError, match="invalid paged recovery geometry"):
            FP8PrefillMQALogitsKernel(
                num_heads=64,
                mode="recover",
                paged_kv=True,
                page_size=page_size,
                block_kv=block_kv,
            )
