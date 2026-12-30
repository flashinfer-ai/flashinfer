# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU unit tests for MoELayer untuned-winner re-selection and optional token ceiling."""

from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch

import flashinfer.fused_moe.layer as layer_module
import flashinfer.testing.utils as testing_utils
from flashinfer.fused_moe import (
    BackendOptions,
    BatchInvariantBf16Config,
    CutlassBf16Config,
    ExecutionConfig,
    ExpertConfig,
    MoEActivationPack,
    MoEConfig,
    MoELayer,
    QuantConfig,
    QuantFormat,
    RoutingConfig,
    RoutingInputMode,
    SwiGLU,
)
from flashinfer.fused_moe.layer import NoEligibleBackend
from flashinfer.fused_moe.batch_invariant.runner import BatchInvariantBf16Runner
from flashinfer.fused_moe.batch_invariant.runner_fp4 import BatchInvariantFp4Runner
from flashinfer.fused_moe.batch_invariant.runner_fp8 import (
    BatchInvariantFp8PerTensorRunner,
)
from flashinfer.fused_moe.batch_invariant.runner_fp8_block import (
    BatchInvariantFp8BlockRunner,
)
from flashinfer.fused_moe.runners import MoERunner
from flashinfer.fused_moe.utils import map_to_hybrid_bucket_uncapped


def _stub_tuner(*, tuned_tactic: int = 7):
    tuner = SimpleNamespace(
        is_tuning_mode=False,
        choose_calls=[],
    )

    def choose_one(custom_op, runners, tuning_config, inputs, **kwargs):
        tuner.choose_calls.append((runners[0].backend_key, tuner.is_tuning_mode))
        return runners[0], tuned_tactic if tuner.is_tuning_mode else -1

    tuner.choose_one = choose_one
    return tuner


def _stub_runner(name: str, *, untuned_cost: float, tuned_cost: float):
    def forward(inputs, tactic=-1, **kwargs):
        return (name, tactic)

    return SimpleNamespace(
        backend_key=name,
        untuned_cost=untuned_cost,
        tuned_cost=tuned_cost,
        supported_routing_modes=(RoutingInputMode.UnpackedPrecomputed,),
        accepts=lambda act, weights: True,
        pack_inputs=lambda act, weights: [name],
        launch_kwargs_for=lambda inputs: {},
        tuning_config_for=lambda inputs: None,
        forward=forward,
    )


def _cpu_layer(*runners, tune_max_num_tokens=8192):
    layer = MoELayer.__new__(MoELayer)
    layer.config = MoEConfig(
        routing=RoutingConfig(num_experts=8, top_k=2),
        quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
        experts=ExpertConfig(intermediate_size=128),
        execution=ExecutionConfig(tune_max_num_tokens=tune_max_num_tokens),
    )
    layer.runners = list(runners)
    layer._tuning_runner_ids = list(range(len(runners)))
    layer._winners = OrderedDict()
    layer._last_winner_backend = None
    layer.tuner = _stub_tuner()
    return layer


def _act(num_tokens: int, hidden_size: int = 128):
    return SimpleNamespace(
        routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
        num_tokens=num_tokens,
        hidden_states_q=torch.empty(num_tokens, hidden_size),
    )


def _patch_bench(monkeypatch, capturing):
    timed = []

    def fake_bench(fn, **kwargs):
        assert not capturing[0], "bench_gpu_time called inside CUDA-graph capture"
        runner = fn.__defaults__[0]
        tactic = fn.__defaults__[1]
        timed.append((runner.backend_key, tactic))
        cost = runner.untuned_cost if tactic == -1 else runner.tuned_cost
        return [cost]

    monkeypatch.setattr(
        layer_module, "_stream_capturing", lambda dev=None: capturing[0]
    )
    monkeypatch.setattr(testing_utils, "bench_gpu_time", fake_bench)
    return timed


@pytest.mark.cpu_only
def test_untuned_single_candidate_retunes_once_under_autotune(monkeypatch):
    """A single-candidate bucket warmed up outside ``autotune(True)`` is cached
    as ``_UntunedWinner``, retuned once when ``autotune(True)`` becomes active,
    and reused on repeated calls inside and after the ``autotune(True)`` block."""
    runner = _stub_runner("bi", untuned_cost=2.0, tuned_cost=1.0)
    layer = _cpu_layer(runner)
    _patch_bench(monkeypatch, [False])
    act = _act(6)

    # Warmup / profile run outside autotune(True).
    assert layer(act, None) == ("bi", -1)
    assert layer.tuner.choose_calls == [("bi", False)]
    assert [type(w) for w in layer._winners.values()] == [layer_module._UntunedWinner]

    # Second eager call outside autotune(True) hits cache.
    assert layer(act, None) == ("bi", -1)
    assert layer.tuner.choose_calls == [("bi", False)]

    # Entering autotune(True) re-selects the untuned bucket once.
    layer.tuner.is_tuning_mode = True
    assert layer(act, None) == ("bi", 7)
    assert layer.tuner.choose_calls == [("bi", False), ("bi", True)]
    assert [type(w) for w in layer._winners.values()] == [tuple]

    # Repeated call inside the same autotune(True) block reuses the tuned winner.
    assert layer(act, None) == ("bi", 7)
    assert layer.tuner.choose_calls == [("bi", False), ("bi", True)]

    # Subsequent inference outside autotune(True) keeps the tuned winner.
    layer.tuner.is_tuning_mode = False
    assert layer(act, None) == ("bi", 7)
    assert layer.tuner.choose_calls == [("bi", False), ("bi", True)]


@pytest.mark.cpu_only
def test_untuned_multi_candidate_retimes_once_under_autotune(monkeypatch):
    """A multi-candidate bucket selected outside ``autotune(True)`` re-tunes
    and re-times every candidate once under ``autotune(True)`` without
    re-benchmarking on subsequent calls in the same ``autotune(True)`` block."""
    a = _stub_runner("a", untuned_cost=1.0, tuned_cost=2.0)
    b = _stub_runner("b", untuned_cost=2.0, tuned_cost=0.5)
    layer = _cpu_layer(a, b)
    timed = _patch_bench(monkeypatch, [False])
    act = _act(6)

    # Warmup outside autotune(True): `a` wins with untuned tactics.
    assert layer(act, None) == ("a", -1)
    assert timed == [("a", -1), ("b", -1)]
    assert [type(w) for w in layer._winners.values()] == [layer_module._UntunedWinner]

    # Entering autotune(True): both candidates are tuned and timed once; `b` wins.
    layer.tuner.is_tuning_mode = True
    assert layer(act, None) == ("b", 7)
    assert timed == [("a", -1), ("b", -1), ("a", 7), ("b", 7)]
    assert [type(w) for w in layer._winners.values()] == [tuple]

    # Repeated call inside the same autotune(True) block does not re-benchmark.
    assert layer(act, None) == ("b", 7)
    assert len(timed) == 4

    # Subsequent inference outside autotune(True) keeps the tuned winner.
    layer.tuner.is_tuning_mode = False
    assert layer(act, None) == ("b", 7)
    assert len(timed) == 4


@pytest.mark.cpu_only
def test_untuned_winner_is_not_retimed_inside_cuda_graph_capture(monkeypatch):
    """A cached ``_UntunedWinner`` replays inside a CUDA-graph capture even
    when ``autotune(True)`` is active, then retunes on the next eager call."""
    runner = _stub_runner("bi", untuned_cost=2.0, tuned_cost=1.0)
    layer = _cpu_layer(runner)
    capturing = [False]
    _patch_bench(monkeypatch, capturing)
    act = _act(6)

    assert layer(act, None) == ("bi", -1)
    assert len(layer.tuner.choose_calls) == 1

    layer.tuner.is_tuning_mode = True
    capturing[0] = True
    assert layer(act, None) == ("bi", -1)
    assert len(layer.tuner.choose_calls) == 1

    capturing[0] = False
    assert layer(act, None) == ("bi", 7)
    assert layer.tuner.choose_calls == [("bi", False), ("bi", True)]


@pytest.mark.cpu_only
def test_execution_config_tune_max_num_tokens_none_and_validation():
    import numpy as np

    class _Indexable:
        def __index__(self) -> int:
            return 4096

    cfg = ExecutionConfig(tune_max_num_tokens=None)
    assert cfg.tune_max_num_tokens is None
    assert eval(repr(cfg), {"ExecutionConfig": ExecutionConfig}) == cfg

    cfg_np = ExecutionConfig(tune_max_num_tokens=np.int64(8192))  # type: ignore[arg-type]
    assert (
        cfg_np.tune_max_num_tokens == 8192 and type(cfg_np.tune_max_num_tokens) is int
    )
    cfg_idx = ExecutionConfig(tune_max_num_tokens=_Indexable())  # type: ignore[arg-type]
    assert (
        cfg_idx.tune_max_num_tokens == 4096 and type(cfg_idx.tune_max_num_tokens) is int
    )

    for bad in (0, -1, np.int64(0), np.int64(-4), True, False, 1.5, "8192"):
        with pytest.raises(ValueError, match="tune_max_num_tokens"):
            ExecutionConfig(tune_max_num_tokens=bad)  # type: ignore[arg-type]


@pytest.mark.cpu_only
def test_batch_invariant_runners_declare_no_max_tokens_ceiling():
    assert MoERunner.requires_max_tokens_ceiling is True
    for cls in (
        BatchInvariantBf16Runner,
        BatchInvariantFp8PerTensorRunner,
        BatchInvariantFp8BlockRunner,
        BatchInvariantFp4Runner,
    ):
        assert cls.requires_max_tokens_ceiling is False


@pytest.mark.cpu_only
def test_runner_check_support_rejects_none_ceiling_when_required():
    class _CeilingRunner(MoERunner):
        backend_key = "ceiling_stub"
        supported_quant_variants = ((QuantFormat.BF16, QuantFormat.BF16),)
        supported_activation_classes = (SwiGLU,)

        def __init__(self, config):
            super().__init__()
            self.config = config

        def _build(self):
            pass

        def get_valid_tactics(self, inputs, profile):
            return [-1]

        def forward(self, inputs, tactic=-1, **kwargs):
            return None

    cfg = MoEConfig(
        routing=RoutingConfig(num_experts=8, top_k=2),
        quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
        experts=ExpertConfig(intermediate_size=128),
        execution=ExecutionConfig(tune_max_num_tokens=None),
    )
    runner = _CeilingRunner(cfg)
    with pytest.raises(ValueError, match="tune_max_num_tokens"):
        runner.check_support()


@pytest.mark.cpu_only
def test_moe_layer_init_filters_ceiling_requiring_backends(monkeypatch):
    """``MoELayer.__init__`` skips ceiling-requiring backends without calling
    their constructors when ``tune_max_num_tokens=None`` and emits a helpful
    ``NoEligibleBackend`` hint when none remain."""
    monkeypatch.setattr(layer_module, "get_compute_capability", lambda dev: (10, 0))

    class _NoCeilingConfig:
        @classmethod
        def supported(cls, arch):
            return True

    class _NoCeilingRunner:
        backend_key = "no_ceiling"
        requires_max_tokens_ceiling = False

        @classmethod
        def supports_quant(cls, quant):
            return True

        def __init__(self, config, device):
            self.config = config

        def check_support(self):
            pass

        def build(self):
            pass

    class _NeedsCeilingConfig:
        @classmethod
        def supported(cls, arch):
            return True

    class _NeedsCeilingRunner:
        backend_key = "needs_ceiling"
        requires_max_tokens_ceiling = True

        @classmethod
        def supports_quant(cls, quant):
            return True

        def __init__(self, config, device):
            raise AssertionError("constructor must not be called for None ceiling")

    monkeypatch.setitem(
        layer_module._BACKEND_RUNNERS, _NoCeilingConfig, _NoCeilingRunner
    )
    monkeypatch.setitem(
        layer_module._BACKEND_RUNNERS, _NeedsCeilingConfig, _NeedsCeilingRunner
    )

    # Mixed candidates: ceiling-requiring backend is skipped, unbounded runner is kept.
    mixed_cfg = MoEConfig(
        routing=RoutingConfig(num_experts=8, top_k=2),
        quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
        experts=ExpertConfig(intermediate_size=128),
        backend=BackendOptions(candidates=(_NeedsCeilingConfig(), _NoCeilingConfig())),
        execution=ExecutionConfig(tune_max_num_tokens=None),
    )
    layer = MoELayer(mixed_cfg, device=torch.device("cpu"))
    assert [r.backend_key for r in layer.runners] == ["no_ceiling"]

    # Only ceiling-requiring backend: raises NoEligibleBackend with hint.
    only_ceiling_cfg = MoEConfig(
        routing=RoutingConfig(num_experts=8, top_k=2),
        quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
        experts=ExpertConfig(intermediate_size=128),
        backend=BackendOptions(candidates=(CutlassBf16Config(),)),
        execution=ExecutionConfig(tune_max_num_tokens=None),
    )
    with pytest.raises(NoEligibleBackend, match="tune_max_num_tokens=None"):
        MoELayer(only_ceiling_cfg, device=torch.device("cpu"))

    # BatchInvariantBf16Config passes the ceiling filter (requires_max_tokens_ceiling=False)
    # and reaches check_support() / build() rather than being skipped.
    monkeypatch.setattr(BatchInvariantBf16Runner, "check_support", lambda self: None)
    monkeypatch.setattr(BatchInvariantBf16Runner, "build", lambda self: None)
    bi_cfg = MoEConfig(
        routing=RoutingConfig(num_experts=8, top_k=2),
        quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
        experts=ExpertConfig(intermediate_size=128),
        backend=BackendOptions(
            candidates=(CutlassBf16Config(), BatchInvariantBf16Config())
        ),
        execution=ExecutionConfig(tune_max_num_tokens=None),
    )
    bi_layer = MoELayer(bi_cfg, device=torch.device("cpu"))
    assert [type(r) for r in bi_layer.runners] == [BatchInvariantBf16Runner]


@pytest.mark.cpu_only
def test_moe_layer_call_without_ceiling_uses_uncapped_buckets(monkeypatch):
    """With ``tune_max_num_tokens=None``, ``MoELayer.__call__`` accepts large
    token counts without raising and keys ``_winners`` by uncapped hybrid buckets."""
    runner = _stub_runner("bi", untuned_cost=1.0, tuned_cost=1.0)
    layer = _cpu_layer(runner, tune_max_num_tokens=None)
    _patch_bench(monkeypatch, [False])

    for num_tokens in (10000, 100000):
        assert layer(_act(num_tokens), None) == ("bi", -1)

    buckets = [key[0] for key in layer._winners]
    assert buckets == [
        map_to_hybrid_bucket_uncapped(10000),
        map_to_hybrid_bucket_uncapped(100000),
    ]

    # Finite ceiling still raises on overflow.
    capped = _cpu_layer(runner, tune_max_num_tokens=64)
    with pytest.raises(
        ValueError, match="num_tokens=65 exceeds tune_max_num_tokens=64"
    ):
        capped(_act(65), None)


@pytest.mark.cpu_only
def test_resolve_output_buffer_validation_and_empty_batch():
    """``_resolve_output_buffer`` validates dtype/device/shape/contiguity/alignment,
    exempts ``T == 0`` from alignment, and ignores ``act.output`` when ``do_finalize=False``."""
    from flashinfer.fused_moe.batch_invariant.runner import _resolve_output_buffer

    dev = torch.device("cpu")
    x = torch.zeros(4, 16, dtype=torch.bfloat16, device=dev)
    ids = torch.zeros(4, 2, dtype=torch.int32, device=dev)
    wts = torch.ones(4, 2, dtype=torch.float32, device=dev)

    # Default (act.output=None): allocates fresh [T, H] bf16 buffer.
    act_none = MoEActivationPack(
        x, None, ids, wts, routing_input_mode=RoutingInputMode.UnpackedPrecomputed
    )
    allocated = _resolve_output_buffer(act_none, 4, 16, dev, True, "TestRunner")
    assert allocated.shape == (4, 16) and allocated.dtype == torch.bfloat16

    # Valid caller buffer: returned verbatim.
    out = torch.empty(4, 16, dtype=torch.bfloat16, device=dev)
    act_ok = MoEActivationPack(
        x,
        None,
        ids,
        wts,
        routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
        output=out,
    )
    assert _resolve_output_buffer(act_ok, 4, 16, dev, True, "TestRunner") is out

    # do_finalize=False ignores act.output and allocates.
    unfinalized = _resolve_output_buffer(act_ok, 4, 16, dev, False, "TestRunner")
    assert unfinalized is not out and unfinalized.shape == (4, 16)

    # Wrong dtype.
    act_fp32 = MoEActivationPack(
        x,
        None,
        ids,
        wts,
        routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
        output=torch.empty(4, 16, dtype=torch.float32, device=dev),
    )
    with pytest.raises(ValueError, match="must be bfloat16"):
        _resolve_output_buffer(act_fp32, 4, 16, dev, True, "TestRunner")

    # Wrong shape.
    act_shape = MoEActivationPack(
        x,
        None,
        ids,
        wts,
        routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
        output=torch.empty(4, 32, dtype=torch.bfloat16, device=dev),
    )
    with pytest.raises(ValueError, match="must have shape"):
        _resolve_output_buffer(act_shape, 4, 16, dev, True, "TestRunner")

    # Non-contiguous.
    act_nc = MoEActivationPack(
        x,
        None,
        ids,
        wts,
        routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
        output=torch.empty(16, 4, dtype=torch.bfloat16, device=dev).t(),
    )
    with pytest.raises(ValueError, match="must be contiguous"):
        _resolve_output_buffer(act_nc, 4, 16, dev, True, "TestRunner")

    # Misaligned (offset by 2 bytes -> not 16-byte aligned).
    big = torch.empty(4 * 16 + 8, dtype=torch.bfloat16, device=dev)
    misaligned = big[1 : 1 + 4 * 16].reshape(4, 16)
    assert misaligned.data_ptr() % 16 != 0
    act_misaligned = MoEActivationPack(
        x,
        None,
        ids,
        wts,
        routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
        output=misaligned,
    )
    with pytest.raises(ValueError, match="16-byte aligned"):
        _resolve_output_buffer(act_misaligned, 4, 16, dev, True, "TestRunner")

    # Empty batch (T == 0): returns caller buffer verbatim without checking
    # 16-byte alignment (pinned via a mock non-16B pointer since PyTorch
    # returns data_ptr() == 0 for numel() == 0 tensors).
    class _FakeMisalignedEmptyTensor(torch.Tensor):
        def data_ptr(self) -> int:  # type: ignore[override]
            return 2

    x0 = torch.zeros(0, 16, dtype=torch.bfloat16, device=dev)
    ids0 = torch.zeros(0, 2, dtype=torch.int32, device=dev)
    wts0 = torch.ones(0, 2, dtype=torch.float32, device=dev)
    out0 = torch.empty(0, 16, dtype=torch.bfloat16, device=dev).as_subclass(
        _FakeMisalignedEmptyTensor
    )
    assert out0.data_ptr() % 16 != 0
    act0 = MoEActivationPack(
        x0,
        None,
        ids0,
        wts0,
        routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
        output=out0,
    )
    assert _resolve_output_buffer(act0, 0, 16, dev, True, "TestRunner") is out0

    # Overlapping / aliased act.output is rejected (exact alias, partial slice
    # overlap, strided input overlap, and routing-input overlap), whereas
    # disjoint slices of a shared workspace buffer are accepted.
    act_exact_alias = MoEActivationPack(
        x,
        None,
        ids,
        wts,
        routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
        output=x,
    )
    with pytest.raises(ValueError, match="must not overlap"):
        _resolve_output_buffer(act_exact_alias, 4, 16, dev, True, "TestRunner")

    # Aligned arena (pad past any misalignment so slices start 16B-aligned).
    raw_arena = torch.zeros(8 * 16 + 8, dtype=torch.bfloat16, device=dev)
    pad = ((16 - (raw_arena.data_ptr() % 16)) % 16) // 2
    arena = raw_arena[pad : pad + 8 * 16].reshape(8, 16)
    assert arena[0:4].data_ptr() % 16 == 0 and arena[2:6].data_ptr() % 16 == 0
    assert arena[4:8].data_ptr() % 16 == 0

    act_partial_overlap = MoEActivationPack(
        arena[0:4],
        None,
        ids,
        wts,
        routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
        output=arena[2:6],
    )
    with pytest.raises(ValueError, match="must not overlap"):
        _resolve_output_buffer(act_partial_overlap, 4, 16, dev, True, "TestRunner")

    # Non-contiguous strided x overlapping contiguous output.
    strided_x = arena.reshape(16, 8).t()[:4, :16]
    assert not strided_x.is_contiguous()
    act_strided_overlap = MoEActivationPack(
        strided_x,
        None,
        ids,
        wts,
        routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
        output=arena[0:4],
    )
    with pytest.raises(ValueError, match="must not overlap"):
        _resolve_output_buffer(act_strided_overlap, 4, 16, dev, True, "TestRunner")

    # Routing logits overlap.
    act_logits_overlap = MoEActivationPack(
        arena[4:8],
        None,
        routing_input_mode=RoutingInputMode.FromLogits,
        routing_logits=arena[0:4],
        output=arena[0:4],
    )
    with pytest.raises(ValueError, match="must not overlap"):
        _resolve_output_buffer(act_logits_overlap, 4, 16, dev, True, "TestRunner")

    # Disjoint slices of the same storage are accepted.
    out_disjoint = arena[4:8]
    act_disjoint = MoEActivationPack(
        arena[0:4],
        None,
        ids,
        wts,
        routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
        output=out_disjoint,
    )
    assert (
        _resolve_output_buffer(act_disjoint, 4, 16, dev, True, "TestRunner")
        is out_disjoint
    )
