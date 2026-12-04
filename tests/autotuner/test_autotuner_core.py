import gc
import json
import os
import random
import subprocess
import sys
import threading
import tracemalloc
import weakref
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

import flashinfer.autotuner.autotuner as autotuner_module
import flashinfer.fused_moe.core as core_mod
from flashinfer import autotune
from flashinfer.autotuner.initializers import autotuner_initializer_randn
from flashinfer.fused_moe.shared.inputs import MoeRunnerInputs
from flashinfer.fused_moe.shared.tuning import (
    make_moe_tuning_config,
    moe_topk_ids_init,
)
from flashinfer.fused_moe.utils import (
    get_hybrid_num_tokens_buckets,
    make_hybrid_bucket_mapper,
)
from flashinfer.mla._batch_mla._backends.cute_dsl_modular_backend import (
    _BatchMLAPagedAttentionCuteDslModularBackend,
)
from flashinfer.mla._batch_mla._backends.cute_dsl_monolithic_backend import (
    _BatchMLAPagedAttentionCuteDslMonolithicBackend,
)
from flashinfer.mla._core import (
    _build_mla_decode_tuning_config,
    _mla_decode_tuning_config,
)
from flashinfer.tllm_enums import (
    DtypeTrtllmGen,
    Fp8QuantizationType,
    RoutingInputMode,
)
from flashinfer.autotuner import (
    AutoTuner,
    ConstraintSpec,
    DynamicTensorSpec,
    TuningConfig,
    TunableRunner,
    ValueProfileArena,
    make_bucket_mapper,
    round_to_nearest_bucket,
)
from flashinfer.fused_moe.shared.tuning import make_repeating_tensor_initializer

from flashinfer.utils import last_positive_power_of_2, next_positive_power_of_2

from .utils import reset_autotuner


def _moe_input_shapes(
    num_tokens: int,
    hidden_size: int = 4096,
    num_experts: int = 256,
    top_k: int = 8,
    hidden_states_scale_width: int = 32,
) -> tuple[torch.Size, ...]:
    # num_tokens is the first dimension of all tensors
    return (
        torch.Size([num_tokens, hidden_size]),
        torch.Size([num_tokens, num_experts]),
        torch.Size([num_tokens, top_k]),
        torch.Size([num_tokens, top_k]),
        torch.Size([num_tokens, hidden_size]),
        torch.Size([num_tokens, hidden_states_scale_width]),
    )


class DummyRunner(TunableRunner):
    def __init__(self, valid_tactics=(0, 1, 2)):
        self.valid_tactics = valid_tactics

    def get_valid_tactics(self, inputs, profile):
        return self.valid_tactics

    def forward(self, inputs, tactic: int = -1, do_preparation: bool = False, **kwargs):
        return inputs[0]


def test_repeating_tensor_initializer_preserves_runtime_values():
    source = torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.int32)
    initializer = make_repeating_tensor_initializer(source)

    actual = initializer((5, 3), torch.int32, torch.device("cpu"))

    assert torch.equal(
        actual,
        torch.tensor(
            [
                [10, 11, 12],
                [20, 21, 22],
                [10, 11, 12],
                [20, 21, 22],
                [10, 11, 12],
            ],
            dtype=torch.int32,
        ),
    )
    actual[0, 0] = -1
    assert source[0, 0] == 10


def test_repeating_tensor_initializer_rejects_mismatched_width():
    initializer = make_repeating_tensor_initializer(torch.ones(2, 3))
    with pytest.raises(ValueError, match="Cannot initialize shape"):
        initializer((4, 2), torch.float32, torch.device("cpu"))


def test_repeating_tensor_initializer_resamples_expanded_route_profiles():
    expert_ids = torch.tensor([[7, 19, 63, 101]], dtype=torch.int32)
    weight_bits = torch.ones((1, 4), dtype=torch.bfloat16).view(torch.int16)
    source = (expert_ids << 16) | weight_bits.to(torch.int32)
    initializer = make_repeating_tensor_initializer(
        source, num_experts=128, packed=True
    )

    assert torch.equal(initializer((1, 4), torch.int32, torch.device("cpu")), source)
    first = initializer((512, 4), torch.int32, torch.device("cpu"))
    second = initializer((512, 4), torch.int32, torch.device("cpu"))
    expanded_ids = first >> 16

    assert torch.equal(first, second)
    assert torch.unique(expanded_ids).numel() == 128
    assert torch.all((expanded_ids >= 0) & (expanded_ids < 128))
    assert torch.all(torch.sort(expanded_ids, dim=1).values.diff(dim=1) != 0)


@pytest.mark.parametrize("packed", [True, False])
def test_repeating_tensor_initializer_resamples_concentrated_route_sources(packed):
    # A warm-up batch of identical dummy tokens routes every row to the same
    # experts; profiles must not inherit that load, even when no larger.
    expert_ids = torch.tensor([[3, 9, 17, 40, 41, 77, 100, 127]] * 640)
    expert_ids = expert_ids.to(torch.int32)
    if packed:
        weight_bits = torch.ones((640, 8), dtype=torch.bfloat16).view(torch.int16)
        source = (expert_ids << 16) | weight_bits.to(torch.int32)
    else:
        source = expert_ids
    initializer = make_repeating_tensor_initializer(
        source, num_experts=128, packed=packed
    )
    sampler = moe_topk_ids_init(128, packed=packed)

    for rows in (4, 64, 512, 640):
        actual = initializer((rows, 8), torch.int32, torch.device("cpu"))
        expected = sampler((rows, 8), torch.int32, torch.device("cpu"))
        assert torch.equal(actual, expected)
        actual_ids = actual >> 16 if packed else actual
        assert torch.unique(actual_ids).numel() > 8


@pytest.mark.parametrize("packed", [True, False])
def test_repeating_tensor_initializer_preserves_skewed_route_sources(packed):
    # Real traffic is skewed toward hot experts but still reaches most of them.
    expert_ids = torch.arange(640 * 8, dtype=torch.int32).reshape(640, 8) % 128
    expert_ids[:, 0] = 0
    if packed:
        weight_bits = torch.full((640, 8), 0.5, dtype=torch.bfloat16).view(torch.int16)
        source = (expert_ids << 16) | weight_bits.to(torch.int32)
    else:
        source = expert_ids
    initializer = make_repeating_tensor_initializer(
        source, num_experts=128, packed=packed
    )

    for rows in (2, 64, 512, 640):
        actual = initializer((rows, 8), torch.int32, torch.device("cpu"))
        assert torch.equal(actual, source[:rows])


def test_repeating_tensor_initializer_checks_the_profiled_rows():
    # Identical rows followed by spread ones: profiles of the identical block get
    # the sampler; a profile that also reaches the spread rows keeps the source.
    source = torch.arange(640 * 8, dtype=torch.int32).reshape(640, 8) % 128
    source[:64] = torch.tensor([3, 9, 17, 40, 41, 77, 100, 127], dtype=torch.int32)
    initializer = make_repeating_tensor_initializer(
        source, num_experts=128, packed=False
    )
    sampler = moe_topk_ids_init(128, packed=False)
    cpu = torch.device("cpu")

    for rows in (4, 64):
        actual = initializer((rows, 8), torch.int32, cpu)
        assert torch.equal(actual, sampler((rows, 8), torch.int32, cpu))
    assert torch.equal(initializer((640, 8), torch.int32, cpu), source)


def test_find_nearest_profile_passthrough_without_specs():
    """No dynamic/constraint specs should keep shape values unchanged."""
    shapes = (torch.Size([3, 5]), torch.Size([7, 11, 13]))
    out = AutoTuner._find_nearest_profile(shapes, TuningConfig())
    assert out == ((3, 5), (7, 11, 13))


@pytest.mark.parametrize(
    "leading_dim,expected_bucket",
    [
        (1000, 512),
        (1024, 1024),
        (4000, 2048),
        (4096, 4096),
        (8000, 4096),
        (8192, 8192),
        (10000, 8192),
    ],
)
def test_find_nearest_profile_dynamic_and_constraint(leading_dim, expected_bucket):
    """Dynamic dim is bucketized and constrained dim is replaced by wildcard -1."""
    tuning_config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=(512, 1024, 2048, 4096, 8192),
                map_to_tuning_buckets=last_positive_power_of_2,
            ),
        ),
        constraint_specs=(
            ConstraintSpec(
                input_idx=1,
                dim_idx=2,
                infer_shape=lambda shapes: shapes[0][0] // 2,
            ),
        ),
    )
    shapes = (torch.Size([leading_dim, 8]), torch.Size([10, 9, 6]))
    out = AutoTuner._find_nearest_profile(shapes, tuning_config)
    assert out == ((expected_bucket, 8), (10, 9, -1))


@pytest.mark.parametrize(
    "num_tokens,expected_bucket",
    [
        (1024, 1024),
        (4096, 4096),
        (8192, 8192),
    ],
)
def test_find_nearest_profile_single_tensor_bucketization_exact_powers(
    num_tokens, expected_bucket
):
    """Exact power-of-two mapping is validated on one tensor (no linked-dim semantics)."""
    gen_tuning_buckets = (512, 1024, 2048, 4096, 8192)
    input_shape = (_moe_input_shapes(num_tokens)[0],)

    config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=gen_tuning_buckets,
                map_to_tuning_buckets=lambda x: min(last_positive_power_of_2(x), 8192),
            ),
        )
    )
    nearest = AutoTuner._find_nearest_profile(input_shape, config)
    assert nearest[0][0] == expected_bucket
    assert nearest[0][1:] == input_shape[0][1:]


@pytest.mark.parametrize(
    "num_tokens,expected_bucket",
    [
        (1000, 512),
        (1024, 1024),
        (4000, 2048),
        (4096, 4096),
        (8000, 4096),
        (8192, 8192),
        (10000, 8192),
    ],
)
def test_find_nearest_profile_moe_shared_num_tokens_axis(num_tokens, expected_bucket):
    """MoE linked tensors should all map num_tokens together to one bucket."""
    gen_tuning_buckets = (512, 1024, 2048, 4096, 8192, 16384)
    shapes: tuple[torch.Size, ...] = _moe_input_shapes(num_tokens)

    config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                # MoE test input has 6 tensors:
                # output, routing_logits, topk_ids, expert_weights, hidden_states, hidden_states_scale.
                # They all share num_tokens on dim 0, so we link indices (0..5) to dim_idx=0.
                input_idx=(0, 1, 2, 3, 4, 5),
                dim_idx=(0, 0, 0, 0, 0, 0),
                gen_tuning_buckets=gen_tuning_buckets,
                map_to_tuning_buckets=lambda x: min(last_positive_power_of_2(x), 8192),
            ),
        )
    )
    nearest = AutoTuner._find_nearest_profile(shapes, config)
    assert all(shape[0] == expected_bucket for shape in nearest)
    for nearest_shape, original_shape in zip(nearest, shapes, strict=True):
        assert nearest_shape[1:] == original_shape[1:]


def test_find_nearest_profile_moe_same_bucket_same_profile():
    """MoE inputs mapping to the same bucket should share an identical profile."""
    config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                # Same MoE linkage as above: all 6 tensors share num_tokens on dim 0.
                input_idx=(0, 1, 2, 3, 4, 5),
                dim_idx=(0, 0, 0, 0, 0, 0),
                gen_tuning_buckets=(512, 1024, 2048, 4096, 8192),
                map_to_tuning_buckets=lambda x: min(last_positive_power_of_2(x), 8192),
            ),
        )
    )
    p1 = AutoTuner._find_nearest_profile(_moe_input_shapes(1000), config)
    p2 = AutoTuner._find_nearest_profile(_moe_input_shapes(1023), config)
    assert p1 == p2


def test_find_nearest_profile_maps_all_linked_dims():
    """One logical dynamic axis should update every linked tensor/dimension."""
    tuning_config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0, 1, 2),
                dim_idx=(0, 1, 2),
                gen_tuning_buckets=(16, 32, 48, 64),
                map_to_tuning_buckets=lambda x: ((x + 15) // 16) * 16,
            ),
        )
    )
    shapes = (torch.Size([33, 4]), torch.Size([2, 33, 9]), torch.Size([5, 6, 33, 7]))
    out = AutoTuner._find_nearest_profile(shapes, tuning_config)
    assert out == ((48, 4), (2, 48, 9), (5, 6, 48, 7))


@pytest.mark.parametrize(
    "shape_a,shape_b,expected_equal",
    [
        (torch.Size([130, 16]), torch.Size([200, 16]), True),
        (torch.Size([130, 16]), torch.Size([300, 16]), False),
        (torch.Size([1000, 16]), torch.Size([1024, 16]), False),
        (torch.Size([4000, 16]), torch.Size([4096, 16]), False),
        (torch.Size([8000, 16]), torch.Size([8192, 16]), False),
    ],
)
def test_get_cache_key_bucketization(shape_a, shape_b, expected_equal):
    """Cache keys should match only when bucketized nearest profiles match."""
    config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=(64, 128, 256),
                map_to_tuning_buckets=last_positive_power_of_2,
            ),
        )
    )
    runner = DummyRunner()
    key1 = AutoTuner._get_cache_key("dummy", runner, (shape_a,), config)
    key2 = AutoTuner._get_cache_key("dummy", runner, (shape_b,), config)
    assert (key1 == key2) is expected_equal


def test_search_cache_hit_and_miss():
    """search_cache should report miss before seeding and hit after seeding."""
    tuner = reset_autotuner()
    config = TuningConfig()
    runner = DummyRunner()
    shapes = (torch.Size([8, 16]),)

    miss = tuner.search_cache("dummy", [runner], shapes, config)
    assert miss == (False, 0, -1, None)

    key = AutoTuner._get_cache_key("dummy", runner, shapes, config)
    tuner.profiling_cache[key] = (1, None)
    hit = tuner.search_cache("dummy", [runner], shapes, config)
    assert hit == (True, 0, 1, None)


def test_search_cache_hit_resolves_runner_id_against_current_list():
    """A cache hit must dispatch to the runner matching its key, not to a
    position recorded at tuning time (issue #3999 regression test)."""

    class OtherDummyRunner(DummyRunner):
        pass

    tuner = reset_autotuner()
    config = TuningConfig()
    winner = DummyRunner()
    other = OtherDummyRunner()
    shapes = (torch.Size([8, 16]),)
    tuple_tactic = (7, ((1, 2),))  # non-int tactic, like cuDNN engine/knobs

    # Entry recorded when `winner` was tuned alone (position 0 at tuning time).
    key = AutoTuner._get_cache_key("dummy", winner, shapes, config)
    tuner.profiling_cache[key] = (tuple_tactic, None)

    # A later call sees a longer runner list where `winner` sits at position 1.
    hit = tuner.search_cache("dummy", [other, winner], shapes, config)
    assert hit == (True, 1, tuple_tactic, None)

    inputs = [torch.zeros(8, 16)]
    chosen_runner, tactic = tuner.choose_one("dummy", [other, winner], config, inputs)
    assert chosen_runner is winner
    assert tactic == tuple_tactic


def test_search_cache_in_memory_beats_file_config_across_runners():
    """An in-memory tuning result must win over a file config that matches an
    earlier-listed runner: sources are searched in priority order across all
    runners, not per-runner."""

    class OtherDummyRunner(DummyRunner):
        pass

    tuner = reset_autotuner()
    config = TuningConfig()
    a = DummyRunner()
    b = OtherDummyRunner()
    shapes = (torch.Size([8, 16]),)

    # File config matches runner `a` (position 0); fresher in-memory result
    # matches runner `b` (position 1).
    key_a = AutoTuner._get_cache_key("dummy", a, shapes, config)
    tuner._file_configs[key_a.file_key] = ("DummyRunner", 3)
    key_b = AutoTuner._get_cache_key("dummy", b, shapes, config)
    tuner.profiling_cache[key_b] = (5, None)

    hit = tuner.search_cache("dummy", [a, b], shapes, config)
    assert hit == (True, 1, 5, None)

    # Without the in-memory entry, the file config is used and resolves to
    # `a`'s position in the current list.
    tuner.profiling_cache.clear()
    hit = tuner.search_cache("dummy", [a, b], shapes, config)
    assert hit == (True, 0, 3, None)


def test_search_cache_preserving_leading_dims_hits_while_flattened_misses(monkeypatch):
    """Shape-preserving reshape keeps cache-hit behavior; full flatten can change bucket/key."""
    tuner = reset_autotuner()
    runner = DummyRunner()
    config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                # In MoE-style kernels, leading dim represents num_tokens.
                # Keep one dynamic tensor here so this test isolates layout effects
                # (and does not depend on known linked-dim mapping bugs).
                input_idx=(0,),
                dim_idx=(0,),
                # Only cache the current bucket; this makes alternative layouts
                # map to a miss when their nearest bucket differs.
                gen_tuning_buckets=lambda x: (last_positive_power_of_2(x),),
                map_to_tuning_buckets=last_positive_power_of_2,
            ),
        )
    )

    # MoE semantic shape: [num_tokens, hidden_size].
    m, n = 1000, 256
    preserve_layout_inputs = [torch.empty((m, n), dtype=torch.float32)]

    # Flattening destroys the num_tokens axis and changes autotuner's shape key.
    flattened_layout_shapes = (torch.Size([m * n]),)

    def fake_profile(
        self, runner_obj, prof_inputs, tactic, tuning_config=None, **kwargs
    ):
        return {0: 5.0, 1: 1.0, 2: 3.0}[tactic]

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)
    with autotune(tune_mode=True):
        tuner.choose_one("dummy_layout", [runner], config, preserve_layout_inputs)

    # Search with shape that preserves num_tokens as dim0 -> expected cache hit.
    preserved_hit, _, _, _ = tuner.search_cache(
        "dummy_layout",
        [runner],
        tuple(t.shape for t in preserve_layout_inputs),
        config,
    )

    # Search with flattened shape (num_tokens lost) -> expected cache miss.
    flattened_hit, _, _, _ = tuner.search_cache(
        "dummy_layout",
        [runner],
        flattened_layout_shapes,
        config,
    )

    assert preserved_hit is True
    assert flattened_hit is False


def test_choose_one_inference_uses_cache_or_fallback():
    """Inference path should use cached tactic when present, else fallback -1."""
    tuner = reset_autotuner()
    runner = DummyRunner()
    inputs = [torch.empty((4, 8), dtype=torch.float32)]
    config = TuningConfig()

    # No cache -> fallback.
    chosen_runner, tactic = tuner.choose_one("dummy", [runner], config, inputs)
    assert chosen_runner is runner
    assert tactic == -1

    # Seed cache -> cache hit.
    key = AutoTuner._get_cache_key("dummy", runner, (inputs[0].shape,), config)
    tuner.profiling_cache[key] = (2, None)
    chosen_runner, tactic = tuner.choose_one("dummy", [runner], config, inputs)
    assert chosen_runner is runner
    assert tactic == 2


def test_choose_one_tuning_selects_best_tactic_and_populates_cache(monkeypatch):
    """Tuning path should select lowest-profile-time tactic and cache result."""
    tuner = reset_autotuner()
    runner = DummyRunner(valid_tactics=(0, 1, 2))
    inputs = [torch.empty((16, 32), dtype=torch.float32)]
    config = TuningConfig()

    def fake_profile(
        self, runner_obj, prof_inputs, tactic, tuning_config=None, **kwargs
    ):
        return {0: 5.0, 1: 1.0, 2: 3.0}[tactic]

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)
    with autotune(tune_mode=True):
        chosen_runner, tactic = tuner.choose_one("dummy_tune", [runner], config, inputs)

    assert chosen_runner is runner
    assert tactic == 1
    assert len(tuner.profiling_cache) >= 1
    assert tuner.stats.tuned_op_total_configs["dummy_tune"] >= 1
    assert tuner.stats.tuned_op_successful_configs["dummy_tune"] >= 1


@pytest.mark.parametrize("explicit_cuda_graph", [False, True])
def test_choose_one_retunes_when_runner_candidates_expand(
    monkeypatch, explicit_cuda_graph
):
    class OtherRunner(DummyRunner):
        def __init__(self, tactic, layout):
            super().__init__((tactic,))
            self.layout = layout

        def __hash__(self):
            return 0

        def get_cache_key_extras(self, inputs):
            return (self.layout,)

    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    first = DummyRunner((0,))
    second, third = OtherRunner(1, "a"), OtherRunner(2, "b")
    inputs = [torch.empty(4, 8)]
    config = TuningConfig()
    calls = []

    def profile(runner, inputs, tactic, config, **kwargs):
        calls.append(runner)
        return {0: 3.0, 1: 1.0, 2: 2.0}[tactic]

    monkeypatch.setattr(tuner, "_profile_single_kernel", profile)

    with autotune():
        assert tuner.choose_one("expand", [first], config, inputs) == (first, 0)
    assert calls == [first]
    calls.clear()

    # The single-runner winner can still serve inference before the mixed tune.
    assert tuner.choose_one("expand", [first, second], config, inputs) == (first, 0)
    assert calls == []

    with autotune():
        winner = tuner.choose_one("expand", [first, second], config, inputs)
        assert calls == [first, second]
        assert winner == (second, 1)
        calls.clear()
        assert tuner.choose_one("expand", [second, first], config, inputs) == (
            second,
            1,
        )
        assert tuner.choose_one("expand", [second], config, inputs) == (second, 1)
        assert calls == []

    # The mixed tune replaced the earlier winner for this backend.
    assert tuner.choose_one("expand", [first], config, inputs) == (first, -1)
    assert calls == []

    with autotune():
        explicit_config = replace(config, use_cuda_graph=explicit_cuda_graph)
        assert tuner.choose_one("expand", [first], explicit_config, inputs) == (
            first,
            0,
        )
        assert tuner.choose_one("expand", [first, second], config, inputs) == (
            second,
            1,
        )
    assert tuner.choose_one("expand", [first, second], config, inputs) == (second, 1)
    calls.clear()

    with autotune():
        # Only cache-key extras distinguish the two OtherRunner candidates.
        assert tuner.choose_one("expand", [first, second, third], config, inputs) == (
            second,
            1,
        )
        assert calls == [first, second, third]
        calls.clear()
        assert tuner.choose_one("expand", [third, second], config, inputs) == (
            second,
            1,
        )
        assert calls == []
        assert tuner.choose_one("expand", [first, third], config, inputs) == (third, 2)
        assert calls == [first, third]


@pytest.mark.parametrize("buckets", [(4,), (4, 8)])
def test_choose_one_reuses_coverage_after_runner_preparation(monkeypatch, buckets):
    class PreparingRunner(DummyRunner):
        def precompile_tactics(self, inputs, tactics, profile, **kwargs):
            self.prepared = True
            return True

    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    first, second = DummyRunner((0,)), PreparingRunner((1,))
    runners = [first, second]
    inputs = [torch.empty(buckets[-1], 8)]
    config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=buckets,
                map_to_tuning_buckets=last_positive_power_of_2,
            ),
        )
    )
    calls = []

    def profile(runner, inputs, tactic, config, **kwargs):
        calls.append(tactic)
        return 1.0 + tactic

    monkeypatch.setattr(tuner, "_profile_single_kernel", profile)
    with autotune():
        assert tuner.choose_one("prepare", runners, config, inputs) == (first, 0)
        assert calls == [0, 1] * len(buckets)
        calls.clear()
        assert tuner.choose_one("prepare", runners, config, inputs) == (first, 0)
        assert calls == []


@pytest.mark.parametrize("failure", ["empty", "profiling"])
def test_choose_one_retries_incomplete_runner_comparison(monkeypatch, failure):
    class OtherRunner(DummyRunner):
        _retry_empty_tactics = True

        def get_valid_tactics(self, inputs, profile):
            return [] if phase == "expand" and failure == "empty" else [1]

    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    first, second = DummyRunner((0, 2)), OtherRunner()
    inputs = [torch.empty(4, 8)]
    config = TuningConfig()
    profiled = []
    phase = "initial"

    def profile(runner, inputs, tactic, config, **kwargs):
        profiled.append(tactic)
        if tactic == 1:
            return float("inf") if phase == "expand" else 0.5
        return 1.0 if tactic == (0 if phase == "initial" else 2) else 2.0

    monkeypatch.setattr(tuner, "_profile_single_kernel", profile)
    with autotune():
        assert tuner.choose_one("retry", [first], config, inputs) == (first, 0)
        phase = "expand"
        assert tuner.choose_one("retry", [first, second], config, inputs) == (first, 2)

    # Inference still uses the earlier winner after a partial tune.
    assert tuner.choose_one("retry", [first, second], config, inputs) == (first, 0)

    phase = "recovered"
    profiled.clear()
    with autotune():
        assert tuner.choose_one("retry", [first, second], config, inputs) == (second, 1)
        assert profiled == [0, 2, 1]
        profiled.clear()
        assert tuner.choose_one("retry", [first, second], config, inputs) == (second, 1)
        assert profiled == []


@pytest.mark.parametrize("phase", ("forward", "precompile"))
def test_choose_one_recovers_from_memory_error_during_preparation(monkeypatch, phase):
    class PreparationMemoryErrorRunner(DummyRunner):
        def precompile_tactics(self, inputs, tactics, profile, **kwargs):
            if phase == "precompile":
                raise MemoryError("CUDA out of memory")
            return False

        def forward(
            self, inputs, tactic: int = -1, do_preparation: bool = False, **kwargs
        ):
            if do_preparation:
                raise MemoryError("CUDA out of memory")
            return inputs[0]

    tuner = reset_autotuner()
    runner = PreparationMemoryErrorRunner(valid_tactics=(0,))
    inputs = [torch.empty((16, 32), dtype=torch.float32)]
    profile = MagicMock(return_value=1.0)
    empty_cache = MagicMock()
    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", profile)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)

    with autotune(tune_mode=True):
        chosen_runner, tactic = tuner.choose_one(
            "preparation_memory_error", [runner], TuningConfig(), inputs
        )

    assert chosen_runner is runner
    assert tactic == -1
    profile.assert_not_called()
    empty_cache.assert_called_once_with()


@pytest.mark.parametrize("grouped", (False, True))
@pytest.mark.parametrize("entry", ("choose_one", "rank_tactics", "nested"))
def test_tuning_stops_after_a_tactic_loses_the_cuda_context(
    monkeypatch, entry, grouped
):
    """A failed tactic after which the CUDA context is unusable stops tuning with
    an error naming it, before another runner fails on the dead context. A
    tuning-group member cannot rejoin the per-tactic reduces, so it stops too,
    also when the ranking runs inside a runner's get_valid_tactics (MoE)."""
    module = "flashinfer.autotuner.autotuner"
    failure = RuntimeError("tactic failed")
    lost = RuntimeError(
        "CUDA error: an illegal memory access was encountered\n"
        "CUDA kernel errors might be asynchronously reported"
    )
    profiled = []

    class PoisoningRunner(DummyRunner):
        pass

    class RankingRunner(DummyRunner):
        def get_valid_tactics(self, inputs, profile):
            return tuner.rank_tactics(
                "lost_context", [PoisoningRunner((0, 1))], TuningConfig(), inputs, k=2
            )

    def profile(self, runner, inputs, tactic, *args, **kwargs):
        profiled.append((type(runner).__name__, tactic))
        if isinstance(runner, PoisoningRunner):
            raise failure
        return 1.0

    tuner = reset_autotuner()
    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", profile)
    monkeypatch.setattr(f"{module}._sticky_cuda_error", lambda: lost)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    if grouped:
        monkeypatch.setattr(f"{module}._tune_process_group", object())
        monkeypatch.setattr(f"{module}._check_tuning_group_phase", lambda *a, **k: None)
        monkeypatch.setattr(f"{module}._all_ranks_hit_cache", lambda hit, *a: hit)
        monkeypatch.setattr(
            f"{module}._sync_oom_across_tune_group", lambda oom, **k: oom
        )
    runners = [PoisoningRunner(valid_tactics=(0, 1)), DummyRunner(valid_tactics=(0,))]
    inputs = [torch.empty((16, 32))]

    with (
        autotune(True),
        pytest.raises(
            RuntimeError,
            match="PoisoningRunner tactic 0 failed while tuning lost_context",
        ) as exc,
    ):
        if entry == "choose_one":
            tuner.choose_one("lost_context", runners, TuningConfig(), inputs)
        elif entry == "rank_tactics":
            tuner.rank_tactics("lost_context", runners[:1], TuningConfig(), inputs, k=2)
        else:
            tuner.choose_one("moe", [RankingRunner()], TuningConfig(), inputs)
    assert exc.value.__cause__ is failure
    assert "(CUDA error: an illegal memory access was encountered)" in str(exc.value)
    assert "asynchronously" not in str(exc.value)
    assert profiled == [("PoisoningRunner", 0)]
    if entry == "choose_one":
        failed = tuner.stats.failed_tactics["lost_context::PoisoningRunner"]
        assert failed == {0}


def _lost_cuda_context_worker():
    """Subprocess body of test_choose_one_stops_on_a_device_side_assert."""
    prepared = []

    class Runner(DummyRunner):
        def __init__(self, name, failure=None):
            super().__init__(valid_tactics=(0, 1))
            self.name, self.failure = name, failure

        def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
            x = inputs[0]
            if do_preparation:
                prepared.append(self.name)
            elif tactic == 1 and self.failure == "error":
                raise ValueError("unsupported tactic")
            elif tactic == 1 and self.failure == "device_assert":
                # An out-of-range index trips a device-side assert, a sticky error.
                torch.index_select(x, 0, torch.full((1,), 1 << 20, device=x.device))
            return x

    tuner = reset_autotuner()
    tuner.stream_delay_micro_secs = 0
    inputs = [torch.zeros(64, device="cuda")]
    result = {}
    with autotune(True):
        _, result["ordinary_tactic"] = tuner.choose_one(
            "ordinary_failure", [Runner("skips", "error")], TuningConfig(), inputs
        )
        try:
            tuner.choose_one(
                "lost_context",
                [Runner("poisons", "device_assert"), Runner("next")],
                TuningConfig(),
                inputs,
            )
        except RuntimeError as error:
            result["error"] = str(error)
    result["prepared"] = prepared
    print(json.dumps(result), flush=True)
    os._exit(0)  # the CUDA context is unusable, so skip its teardown


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_choose_one_stops_on_a_device_side_assert():
    """A real sticky error (a device-side assert) stops tuning at the tactic that
    raised it, while an ordinary tactic failure is still skipped. The assert
    leaves the CUDA context unusable, so this runs in a subprocess."""
    script = (
        "from tests.autotuner.test_autotuner_core import _lost_cuda_context_worker; "
        "_lost_cuda_context_worker()"
    )
    env = {**os.environ, "FLASHINFER_AUTOTUNER_LOAD_FROM_FILE": "0"}
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[2],
        env=env,
        text=True,
        capture_output=True,
        timeout=300,
    )
    log = result.stdout + result.stderr
    assert result.returncode == 0, log
    worker = json.loads(result.stdout.splitlines()[-1])
    assert worker["ordinary_tactic"] == 0, log
    error = worker.get("error", "")
    assert "Runner tactic 1 failed while tuning lost_context" in error, log
    assert "CUDA context is unusable (CUDA error: device-side assert" in error, log
    assert worker["prepared"] == ["skips", "poisons"], log


@pytest.mark.parametrize("failure_phase", ("input_batches", "runner"))
def test_choose_one_releases_inputs_before_oom_sync_and_cache_cleanup(
    monkeypatch, failure_phase
):
    """OOM inputs die before flag allocation and CUDA cache cleanup."""

    class SyntheticInput:
        pass

    class PreparationRunner(DummyRunner):
        def forward(
            self, inputs, tactic: int = -1, do_preparation: bool = False, **kwargs
        ):
            if failure_phase == "runner" and do_preparation:
                raise MemoryError("CUDA out of memory")
            return inputs[0]

    tuner = reset_autotuner()
    runner = PreparationRunner(valid_tactics=(0,))
    inputs = [torch.empty((16, 32), dtype=torch.float32)]
    synthetic_ref = None

    def prepare_input_tensors(_self, *_args):
        nonlocal synthetic_ref
        synthetic_input = SyntheticInput()
        synthetic_ref = weakref.ref(synthetic_input)
        return [synthetic_input]

    def prepare_batches(_self, tensors, *_args):
        if failure_phase == "input_batches":
            raise MemoryError("CUDA out of memory")
        return [list(tensors)]

    def empty_cache():
        gc.collect()
        assert synthetic_ref is not None
        assert synthetic_ref() is None

    def sync_oom(local_oom, **kwargs):
        gc.collect()
        if local_oom:
            assert synthetic_ref is not None
            assert synthetic_ref() is None
        return local_oom

    monkeypatch.setattr(AutoTuner, "_prepare_input_tensors", prepare_input_tensors)
    monkeypatch.setattr(
        AutoTuner, "_prepare_input_tensors_with_batches", prepare_batches
    )
    monkeypatch.setattr(
        AutoTuner, "_profile_single_kernel", lambda *_args, **_kwargs: 1.0
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    monkeypatch.setattr(
        "flashinfer.autotuner.autotuner._sync_oom_across_tune_group", sync_oom
    )

    with autotune(tune_mode=True):
        chosen_runner, tactic = tuner.choose_one(
            "input_memory_error", [runner], TuningConfig(), inputs
        )

    assert chosen_runner is runner
    assert tactic == -1


def test_choose_one_recovers_from_memory_error_during_profiling(monkeypatch):
    tuner = reset_autotuner()
    runner = DummyRunner(valid_tactics=(0,))
    inputs = [torch.empty((16, 32), dtype=torch.float32)]
    empty_cache = MagicMock()
    monkeypatch.setattr(
        AutoTuner,
        "_profile_single_kernel",
        MagicMock(side_effect=MemoryError("CUDA out of memory")),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)

    with autotune(tune_mode=True):
        chosen_runner, tactic = tuner.choose_one(
            "profiling_memory_error", [runner], TuningConfig(), inputs
        )

    assert chosen_runner is runner
    assert tactic == -1
    empty_cache.assert_called_once_with()


@pytest.mark.parametrize("failure_phase", ("input_hook", "runner"))
@pytest.mark.parametrize("error_type", (MemoryError, torch.cuda.OutOfMemoryError))
@pytest.mark.parametrize("distributed", (False, True))
def test_rank_tactics_preparation_oom_error_and_input_lifetime(
    monkeypatch, failure_phase, error_type, distributed
):
    class SyntheticInput:
        pass

    local_errors = []

    def fail_preparation():
        error = error_type("workspace allocation failed")
        if not distributed:
            local_errors.append(error)
        raise error

    class PreparationRunner(DummyRunner):
        def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
            if failure_phase == "runner" and do_preparation:
                fail_preparation()
            return inputs[0]

    tuner = reset_autotuner()
    synthetic_ref = None

    def prepare_inputs(*_args):
        nonlocal synthetic_ref
        value = SyntheticInput()
        synthetic_ref = weakref.ref(value)
        return [value]

    def input_hook(tensors):
        if failure_phase == "input_hook":
            fail_preparation()
        return tensors

    def sync_oom(local_oom, **kwargs):
        if local_oom:
            gc.collect()
            assert synthetic_ref() is None
        return local_oom

    monkeypatch.setattr(AutoTuner, "_prepare_input_tensors", prepare_inputs)
    monkeypatch.setattr(
        "flashinfer.autotuner.autotuner._tune_process_group",
        object() if distributed else None,
    )
    monkeypatch.setattr(
        "flashinfer.autotuner.autotuner._check_tuning_group_phase",
        lambda *args, **kwargs: None,
    )
    # The sentinel group models OOM handling; real collectives are covered
    # by test_autotuner_distributed.py.
    monkeypatch.setattr(
        "flashinfer.autotuner.autotuner._all_ranks_hit_cache", lambda hit, *args: hit
    )
    sync = MagicMock(side_effect=sync_oom)
    monkeypatch.setattr(
        "flashinfer.autotuner.autotuner._sync_oom_across_tune_group", sync
    )
    profile = MagicMock()
    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", profile)

    with (
        autotune(True),
        pytest.raises(MemoryError if distributed else error_type) as exc,
    ):
        tuner.rank_tactics(
            "ranking_preparation_oom",
            [PreparationRunner(valid_tactics=(0,))],
            TuningConfig(inputs_pre_hook=input_hook),
            [torch.empty((8, 8))],
            k=2,
        )

    if distributed:
        assert any(call.args == (True,) for call in sync.call_args_list)
    else:
        assert exc.value is local_errors[0]
    profile.assert_not_called()


def test_rank_tactics_returns_top_k_and_caches_winner(monkeypatch):
    """rank_tactics should return best-first shortlist and cache the winner."""
    tuner = reset_autotuner()
    runner = DummyRunner(valid_tactics=(0, 1, 2))
    inputs = [torch.empty((16, 32), dtype=torch.float32)]
    config = TuningConfig()
    profile_calls = []

    def fake_profile(
        self, runner_obj, prof_inputs, tactic, tuning_config=None, **kwargs
    ):
        profile_calls.append(tactic)
        return {0: 5.0, 1: 1.0, 2: 3.0}[tactic]

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)
    with autotune(tune_mode=True):
        ranked = tuner.rank_tactics("dummy_rank", [runner], config, inputs, k=2)
        cached_ranking = tuner.rank_tactics("dummy_rank", [runner], config, inputs, k=3)

    assert ranked == [1, 2]
    assert cached_ranking == [1, 2, 0]
    assert profile_calls == [0, 1, 2]
    _, tactic = tuner.choose_one("dummy_rank", [runner], config, inputs)
    assert tactic == 1


def test_rank_tactics_reranks_when_profiling_policy_changes(monkeypatch):
    """A shortlist measured under one replay/L2 policy must not be served for
    another; the cache key alone does not distinguish them."""
    tuner = reset_autotuner()
    runner = DummyRunner(valid_tactics=(0, 1, 2))
    inputs = [torch.empty((16, 32), dtype=torch.float32)]
    hot = TuningConfig()
    cold = TuningConfig(use_cold_l2_cache=True)
    profile_calls = []
    times = {"hot": {0: 5.0, 1: 1.0, 2: 3.0}, "cold": {0: 1.0, 1: 5.0, 2: 3.0}}

    def fake_profile(
        self, runner_obj, prof_inputs, tactic, tuning_config=None, **kwargs
    ):
        profile_calls.append(tactic)
        return times["cold" if tuning_config.use_cold_l2_cache else "hot"][tactic]

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)
    with autotune(tune_mode=True):
        assert tuner.rank_tactics("dummy_rank", [runner], hot, inputs, k=2) == [1, 2]
        assert tuner.rank_tactics("dummy_rank", [runner], cold, inputs, k=2) == [0, 2]
        # Same policy again is served from the shortlist cache.
        assert tuner.rank_tactics("dummy_rank", [runner], cold, inputs, k=3) == [
            0,
            2,
            1,
        ]

    assert profile_calls == [0, 1, 2, 0, 1, 2]


def test_rank_tactics_records_winner_policy(monkeypatch):
    """A ranked winner must carry the policy it was measured under, so
    save_configs cannot persist a stale policy from an earlier choose_one."""
    tuner = reset_autotuner()
    runner = DummyRunner(valid_tactics=(0, 1))
    inputs = [torch.empty((16, 32), dtype=torch.float32)]
    hot = TuningConfig()
    cold = TuningConfig(use_cold_l2_cache=True)

    monkeypatch.setattr(
        AutoTuner,
        "_profile_single_kernel",
        lambda self, runner_obj, prof_inputs, tactic, tuning_config=None, **kw: float(
            tactic
        ),
    )
    with autotune(tune_mode=True):
        tuner.rank_tactics("dummy_rank", [runner], cold, inputs, k=2)
    (key,) = tuner.profiling_cache
    assert tuner._profiling_cache_policies[(None, key)] == tuner._profiling_policy(cold)

    # Re-rank the same key under hot L2: the stale cold label must be replaced.
    # The policy change alone invalidates the cold shortlist.
    with autotune(tune_mode=True):
        tuner.rank_tactics("dummy_rank", [runner], hot, inputs, k=2)
    assert tuner._profiling_cache_policies[(None, key)] == tuner._profiling_policy(hot)


@pytest.mark.parametrize("tune_with", ["choose_one", "rank_tactics"])
def test_tuned_cold_policy_survives_save_and_load(monkeypatch, tmp_path, tune_with):
    """A winner tuned under cold L2 is saved with that policy and reused by a
    fresh process tuning under the same policy, whichever API tuned it."""
    import flashinfer.autotuner.autotuner as autotuner_module

    monkeypatch.setattr(
        autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
    )
    tuner = reset_autotuner()
    runner = DummyRunner(valid_tactics=(0, 1, 2))
    inputs = [torch.empty((16, 32), dtype=torch.float32)]
    cold = TuningConfig(use_cold_l2_cache=True)
    profile_calls = []

    def fake_profile(
        self, runner_obj, prof_inputs, tactic, tuning_config=None, **kwargs
    ):
        profile_calls.append(tactic)
        return {0: 5.0, 1: 1.0, 2: 3.0}[tactic]

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)
    with autotune(tune_mode=True):
        if tune_with == "choose_one":
            assert tuner.choose_one("dummy_save", [runner], cold, inputs)[1] == 1
        else:
            assert tuner.rank_tactics("dummy_save", [runner], cold, inputs, k=2) == [
                1,
                2,
            ]
        # Same process, same policy: served from memory without profiling.
        profile_calls.clear()
        assert tuner.choose_one("dummy_save", [runner], cold, inputs)[1] == 1
        assert profile_calls == []

    path = str(tmp_path / "cold.json")
    tuner.save_configs(path)
    saved = json.loads((tmp_path / "cold.json").read_text())
    (record,) = [v for k, v in saved.items() if not k.startswith("_")]
    assert tuple(record[2]) == tuner._profiling_policy(cold)

    fresh = reset_autotuner()
    assert fresh.load_configs(path)
    fresh.is_tuning_mode = True
    shapes = ((16, 32),)
    assert fresh.search_cache("dummy_save", [runner], shapes, cold, inputs)[:3] == (
        True,
        0,
        1,
    )
    assert not fresh.search_cache(
        "dummy_save", [runner], shapes, TuningConfig(), inputs
    )[0]


def test_cold_rank_tactics_winner_does_not_satisfy_hot_choose_one(monkeypatch):
    """A cold-L2 rank_tactics winner must not be reused by a hot choose_one in
    the same tuning session: it re-profiles and picks the hot winner."""
    tuner = reset_autotuner()
    runner = DummyRunner(valid_tactics=(0, 1, 2))
    inputs = [torch.empty((16, 32), dtype=torch.float32)]
    hot = TuningConfig()
    cold = TuningConfig(use_cold_l2_cache=True)
    times = {"hot": {0: 5.0, 1: 1.0, 2: 3.0}, "cold": {0: 1.0, 1: 5.0, 2: 3.0}}
    profile_calls = []

    def fake_profile(
        self, runner_obj, prof_inputs, tactic, tuning_config=None, **kwargs
    ):
        profile_calls.append(tactic)
        return times["cold" if tuning_config.use_cold_l2_cache else "hot"][tactic]

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)
    with autotune(tune_mode=True):
        assert tuner.rank_tactics("dummy_ranked", [runner], cold, inputs, k=2) == [0, 2]
        num_calls = len(profile_calls)
        assert tuner.choose_one("dummy_ranked", [runner], hot, inputs)[1] == 1
    assert len(profile_calls) > num_calls


def test_rank_tactics_rebuilds_shortlist_from_winner_only_cache(monkeypatch):
    tuner = reset_autotuner()
    runner = DummyRunner(valid_tactics=(0, 1, 2))
    inputs = [torch.empty((16, 32), dtype=torch.float32)]
    config = TuningConfig()
    key = AutoTuner._get_cache_key(
        "dummy_rank_winner_only", runner, (inputs[0].shape,), config
    )
    tuner.profiling_cache[key] = (0, None)

    def fake_profile(
        self, runner_obj, prof_inputs, tactic, tuning_config=None, **kwargs
    ):
        return {0: 5.0, 1: 1.0, 2: 3.0}[tactic]

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)
    with autotune(tune_mode=True):
        ranked = tuner.rank_tactics(
            "dummy_rank_winner_only", [runner], config, inputs, k=2
        )

    assert ranked == [1, 2]


def test_rank_tactics_rebuilds_shortlist_from_file_cache(monkeypatch):
    tuner = reset_autotuner()
    runner = DummyRunner(valid_tactics=(0, 1, 2))
    inputs = [torch.empty((16, 32), dtype=torch.float32)]
    config = TuningConfig()
    key = AutoTuner._get_cache_key(
        "dummy_rank_file_cache", runner, (inputs[0].shape,), config
    )
    tuner._file_configs[key.file_key] = ("DummyRunner", 0)
    profile_calls = []

    def fake_profile(
        self, runner_obj, prof_inputs, tactic, tuning_config=None, **kwargs
    ):
        profile_calls.append(tactic)
        return {0: 5.0, 1: 1.0, 2: 3.0}[tactic]

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)
    with autotune(tune_mode=True):
        ranked = tuner.rank_tactics(
            "dummy_rank_file_cache", [runner], config, inputs, k=2
        )

    assert ranked == [1, 2]
    assert profile_calls == [0, 1, 2]


def test_rank_tactics_uses_mapped_dynamic_profile(monkeypatch):
    tuner = reset_autotuner()
    runner = DummyRunner(valid_tactics=(0, 1))
    inputs = [torch.empty((12, 4), dtype=torch.float32)]
    config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=(8, 16),
                map_to_tuning_buckets=lambda x: 8 if x <= 8 else 16,
            ),
        )
    )
    profiled_shapes = []

    def fake_profile(
        self, runner_obj, prof_inputs, tactic, tuning_config=None, **kwargs
    ):
        profiled_shapes.append(tuple(prof_inputs[0].shape))
        return float(tactic)

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)
    with autotune(tune_mode=True):
        ranked = tuner.rank_tactics("dummy_rank_dynamic", [runner], config, inputs, k=2)

    assert ranked == [0, 1]
    assert profiled_shapes == [(16, 4), (16, 4)]


def test_rank_tactics_outside_tuning_returns_single_cached_or_fallback():
    tuner = reset_autotuner()
    runner = DummyRunner(valid_tactics=(0, 1, 2))
    inputs = [torch.empty((4, 8), dtype=torch.float32)]
    config = TuningConfig()

    assert tuner.rank_tactics("dummy_rank_infer", [runner], config, inputs, k=3) == [-1]

    key = AutoTuner._get_cache_key(
        "dummy_rank_infer", runner, (inputs[0].shape,), config
    )
    tuner.profiling_cache[key] = (2, None)
    assert tuner.rank_tactics("dummy_rank_infer", [runner], config, inputs, k=3) == [2]


def test_prepare_input_tensors_reuses_static_and_recreates_dynamic():
    """Profiles apply constraints, dynamic inputs are recreated, static inputs are reused."""
    tuner = reset_autotuner()
    config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=(8, 16),
                map_to_tuning_buckets=lambda x: x,
            ),
        ),
        constraint_specs=(
            ConstraintSpec(
                input_idx=0,
                dim_idx=1,
                infer_shape=lambda shapes: shapes[0][0] // 2,
            ),
        ),
    )
    inputs = [
        torch.empty((12, 99), dtype=torch.float32),
        torch.empty((2, 3), dtype=torch.float32),
    ]
    profiles = tuner._generate_optimization_profiles(config, inputs)
    assert len(profiles) == 2
    assert profiles[0].get_opt_shapes()[0] == (8, 4)
    assert profiles[1].get_opt_shapes()[0] == (16, 8)

    prepared = tuner._prepare_input_tensors(profiles[0], inputs)

    assert tuple(prepared[0].shape) == (8, 4)
    assert prepared[0] is not inputs[0]
    assert prepared[1] is inputs[1]


def test_tuning_config_tensor_initializers_apply_by_input_index():
    """Top-level initializers apply by index while unspecified inputs use defaults."""

    def fill_sevens(shapes, dtype, device):
        return torch.full(shapes, 7, dtype=dtype, device=device)

    tuner = reset_autotuner()
    config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0, 2),
                dim_idx=(0, 0),
                gen_tuning_buckets=(8,),
                map_to_tuning_buckets=lambda _: 8,
            ),
        ),
        tensor_initializers=((2, fill_sevens),),
    )
    inputs = [
        torch.empty((4, 2), dtype=torch.float32),
        torch.empty((3, 3), dtype=torch.float32),
        torch.empty((4, 1), dtype=torch.float32),
    ]

    (profile,) = tuner._generate_optimization_profiles(config, inputs)
    assert profile.tensor_initializers == [None, None, fill_sevens]

    prepared = tuner._prepare_input_tensors(profile, inputs)
    assert tuple(prepared[0].shape) == (8, 2)
    assert prepared[1] is inputs[1]
    assert tuple(prepared[2].shape) == (8, 1)
    assert torch.all(prepared[2] == 7)


class TileTacticDummyRunner(TunableRunner):
    def __init__(self, supported_tiles: tuple[int, ...], num_tactics_per_tile: int = 2):
        self.supported_tiles = supported_tiles
        self.num_tactics_per_tile = num_tactics_per_tile

    def get_valid_tactics(self, inputs, profile):
        tactics = []
        for tile in sorted(self.supported_tiles):
            for cfg in range(self.num_tactics_per_tile):
                tactics.append([tile, cfg])
        return tactics

    def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
        return inputs[0]


def test_choose_one_different_infer_tokens_same_bucket_get_same_cached_tactic(
    monkeypatch,
):
    """Multiple actual num_tokens that map to the same bucket should all
    receive the same cached tactic - confirming the autotuner uses the
    bucketed profile, not the actual shapes, for cache lookup."""
    tuner = reset_autotuner()
    runner = TileTacticDummyRunner(supported_tiles=(8, 16, 32, 64))
    hidden_size = 128
    bucket_start = 512
    bucket_end = 1024
    tuning_buckets = (
        1,
        2,
        4,
        8,
        16,
        32,
        64,
        128,
        256,
        512,
        1024,
    )
    tune_max = max(tuning_buckets)

    def fake_profile(self, runner_obj, prof_inputs, tactic, tuning_config=None, **kw):
        """When num_tokens is in the bucket [512, 1024):
            return a low score (indicating good performance) if tile_n=32 and cfg=1
        When num_tokens < 512:
            return a low score if tile_n=16 and cfg=1
        When num_tokens >= 1024:
            return a low score if tile_n=64 and cfg=1
         For all other tile_n and cfg combinations, return a high score (indicating bad performance).
        """
        if isinstance(tactic, list):
            tile_n = tactic[0]
            tactic_cfg = tactic[1]
        else:
            tile_n = -1
            tactic_cfg = -1
        num_tokens = prof_inputs[0].shape[0]
        if num_tokens < bucket_start:
            target_tile_n = 16
        elif bucket_start <= num_tokens < bucket_end:
            target_tile_n = 32
        else:
            target_tile_n = 64
        return 1.0 if tile_n == target_tile_n and tactic_cfg == 1 else 5.0

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)

    tune_inputs = [
        [torch.empty((bucket_start // 2, hidden_size), dtype=torch.float32)],
        [torch.empty((bucket_start, hidden_size), dtype=torch.float32)],
        [torch.empty((bucket_end, hidden_size), dtype=torch.float32)],
    ]
    tuning_config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=tuning_buckets,
                map_to_tuning_buckets=lambda x: min(
                    last_positive_power_of_2(x), tune_max
                ),
            ),
        ),
    )
    with autotune(tune_mode=True):
        for inputs in tune_inputs:
            tuner.choose_one("test_same_bucket", [runner], tuning_config, inputs)

    num_tokens_with_expected_tactic_list = [
        (random.randrange(bucket_start, bucket_end), [32, 1]) for _ in range(3)
    ]
    num_tokens_with_expected_tactic_list += [
        (random.randrange(1, bucket_start), [16, 1]) for _ in range(3)
    ]
    num_tokens_with_expected_tactic_list += [
        (random.randrange(bucket_end, bucket_end * 2), [64, 1]) for _ in range(3)
    ]
    for actual, expected_tactic in num_tokens_with_expected_tactic_list:
        infer_inputs = [torch.empty((actual, hidden_size), dtype=torch.float32)]
        _, tactic = tuner.choose_one(
            "test_same_bucket", [runner], tuning_config, infer_inputs
        )
        assert tactic == expected_tactic, (
            f"Expected cached tactic {expected_tactic} for num_tokens={actual}, got {tactic}"
        )


# ---------------------------------------------------------------------------
# Tests for custom tuning buckets and round_up
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "x,expected",
    [
        (50, 100),
        (100, 100),
        (150, 100),
        (199, 100),
        (200, 200),
        (350, 200),
        (500, 500),
        (999, 500),
        (1000, 1000),
        (2000, 1000),
    ],
)
def test_round_to_nearest_bucket_floor(x, expected):
    """round_to_nearest_bucket with round_map=False floors to largest bucket <= x."""
    buckets = [100, 200, 500, 1000]
    assert round_to_nearest_bucket(x, buckets, round_map=False) == expected


@pytest.mark.parametrize(
    "x,expected",
    [
        (50, 100),
        (100, 100),
        (101, 200),
        (150, 200),
        (200, 200),
        (201, 500),
        (350, 500),
        (500, 500),
        (501, 1000),
        (999, 1000),
        (1000, 1000),
        (2000, 1000),
    ],
)
def test_round_to_nearest_bucket_ceil(x, expected):
    """round_to_nearest_bucket with round_map=True ceils to smallest bucket >= x."""
    buckets = [100, 200, 500, 1000]
    assert round_to_nearest_bucket(x, buckets, round_map=True) == expected


def test_make_bucket_mapper_floor():
    """make_bucket_mapper with round_map=False returns a floor mapper."""
    mapper = make_bucket_mapper((1000, 500, 200, 100), round_map=False)
    assert mapper(350) == 200
    assert mapper(500) == 500
    assert mapper(999) == 500
    assert mapper(50) == 100


def test_make_bucket_mapper_ceil():
    """make_bucket_mapper with round_map=True returns a ceil mapper."""
    mapper = make_bucket_mapper((1000, 500, 200, 100), round_map=True)
    assert mapper(350) == 500
    assert mapper(500) == 500
    assert mapper(501) == 1000
    assert mapper(50) == 100


@pytest.mark.parametrize(
    "leading_dim,expected_bucket",
    [
        (50, 100),
        (100, 100),
        (150, 100),
        (250, 200),
        (500, 500),
        (750, 500),
        (1000, 1000),
        (1500, 1000),
    ],
)
def test_find_nearest_profile_custom_buckets(leading_dim, expected_bucket):
    """Custom non-power-of-2 buckets with floor rounding."""
    custom_buckets = (100, 200, 500, 1000)
    mapper = make_bucket_mapper(custom_buckets, round_map=False)
    tuning_config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=custom_buckets,
                map_to_tuning_buckets=mapper,
            ),
        ),
    )
    shapes = (torch.Size([leading_dim, 8]),)
    out = AutoTuner._find_nearest_profile(shapes, tuning_config)
    assert out[0][0] == expected_bucket
    assert out[0][1] == 8


@pytest.mark.parametrize(
    "leading_dim,expected_bucket",
    [
        (50, 100),
        (100, 100),
        (150, 200),
        (250, 500),
        (500, 500),
        (750, 1000),
        (1000, 1000),
        (1500, 1000),
    ],
)
def test_find_nearest_profile_round_up(leading_dim, expected_bucket):
    """Custom non-power-of-2 buckets with ceil rounding."""
    custom_buckets = (100, 200, 500, 1000)
    mapper = make_bucket_mapper(custom_buckets, round_map=True)
    tuning_config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=custom_buckets,
                map_to_tuning_buckets=mapper,
            ),
        ),
    )
    shapes = (torch.Size([leading_dim, 8]),)
    out = AutoTuner._find_nearest_profile(shapes, tuning_config)
    assert out[0][0] == expected_bucket


def test_autotune_context_custom_buckets(monkeypatch):
    """autotune(tuning_buckets=...) overrides measurement points for choose_one."""
    tuner = reset_autotuner()
    runner = DummyRunner(valid_tactics=(0, 1, 2))
    inputs = [torch.empty((350, 32), dtype=torch.float32)]

    # Default config uses power-of-2 buckets from spec
    default_config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=(256, 512, 1024),
                map_to_tuning_buckets=last_positive_power_of_2,
            ),
        ),
    )

    profiled_shapes = []

    def fake_profile(self, runner_obj, prof_inputs, tactic, tuning_config=None, **kw):
        profiled_shapes.append(prof_inputs[0].shape[0])
        return {0: 5.0, 1: 1.0, 2: 3.0}[tactic]

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)

    with autotune(tune_mode=True, tuning_buckets=(100, 200, 500)):
        tuner.choose_one("custom_buckets_test", [runner], default_config, inputs)

    # Profiles should have been generated at the custom bucket points, not the
    # original power-of-2 points.
    unique_shapes = sorted(set(profiled_shapes))
    assert unique_shapes == [100, 200, 500]


def test_tuning_buckets_off_grid_top_bucket_matches_inference_key(monkeypatch):
    """A top tuning bucket off the op's grid must be found at inference.

    Tuning with an override whose largest bucket (24) is not a value the op's
    mapper produces (it rounds 24 up to 32) must store the result under the key
    inference looks up, instead of leaving the op's top bucket untuned.
    """
    tuner = reset_autotuner()
    runner = DummyRunner(valid_tactics=(0, 1))

    config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=(8, 16, 32),
                map_to_tuning_buckets=next_positive_power_of_2,
            ),
        ),
    )

    def fake_profile(self, runner_obj, prof_inputs, tactic, tuning_config=None, **kw):
        n = prof_inputs[0].shape[0]
        if n == 24:
            return {0: 5.0, 1: 1.0}[tactic]
        return {0: 1.0, 1: 5.0}[tactic]

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)

    buckets = (8, 16, 24)
    tune_inputs = [torch.empty((24, 16), dtype=torch.float32)]
    with autotune(tune_mode=True, tuning_buckets=buckets, round_up=True):
        tuner.choose_one("off_grid_top_bucket_test", [runner], config, tune_inputs)

    keys = {
        k.nearest_profile[0][0]
        for k in tuner.profiling_cache
        if k.custom_op == "off_grid_top_bucket_test"
    }
    assert keys == {8, 16, 32}, f"Expected the op's keys {{8, 16, 32}}, got {keys}"

    infer_inputs = [torch.empty((24, 16), dtype=torch.float32)]
    _, tactic = tuner.choose_one(
        "off_grid_top_bucket_test", [runner], config, infer_inputs
    )

    assert tactic == 1, f"Expected the tactic tuned at 24 (key 32), got {tactic}"


def test_tuning_buckets_profile_one_size_per_op_bucket(monkeypatch):
    """Listed sizes that share an op bucket are profiled once, at the size
    equal to the bucket, or else at the largest of them, not at the smallest.
    """
    tuner = reset_autotuner()
    runner = DummyRunner(valid_tactics=(0, 1))

    def coarse_ceil(m):  # op grid (8, 16), coarser than the listed sizes
        return 8 if m <= 8 else 16

    config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=(8, 16),
                map_to_tuning_buckets=coarse_ceil,
            ),
        ),
    )
    profiled_shapes = []

    def fake_profile(self, runner_obj, prof_inputs, tactic, tuning_config=None, **kw):
        n = prof_inputs[0].shape[0]
        profiled_shapes.append(n)
        best = 1 if n >= 6 else 0
        return 1.0 if tactic == best else 5.0

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)

    # 1, 2, 4, 8 -> key 8 (8 is listed); 10, 12 -> key 16 (16 is not listed).
    buckets = (1, 2, 4, 8, 10, 12)
    tune_inputs = [torch.empty((12, 16), dtype=torch.float32)]
    with autotune(tune_mode=True, tuning_buckets=buckets):
        tuner.choose_one("op_bucket_size_test", [runner], config, tune_inputs)

    assert set(profiled_shapes) == {8, 12}, sorted(set(profiled_shapes))

    for m in (3, 8, 15):
        infer_inputs = [torch.empty((m, 16), dtype=torch.float32)]
        _, tactic = tuner.choose_one(
            "op_bucket_size_test", [runner], config, infer_inputs
        )
        assert tactic == 1, f"m={m}: got {tactic}"


def test_tuning_overrides_preserve_tensor_initializers():
    """Bucket overrides must retain the per-input initializer mapping."""

    def initializer(shapes, dtype, device):
        return torch.zeros(shapes, dtype=dtype, device=device)

    tuner = reset_autotuner()
    config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=(128, 256),
                map_to_tuning_buckets=last_positive_power_of_2,
            ),
        ),
        tensor_initializers=((0, initializer),),
        profiling_repeat=100,
    )

    with autotune(tune_mode=False, tuning_buckets=(100, 200)):
        overridden = tuner._apply_tuning_overrides(config)

    assert overridden.tensor_initializers == config.tensor_initializers
    assert overridden.profiling_repeat == 100


def test_tuning_config_profiling_repeat_override(monkeypatch):
    tuner = reset_autotuner()
    monkeypatch.setattr(tuner, "repeat", 10)
    monkeypatch.setattr(tuner, "_get_l2_cache_size_in_bytes", lambda: 1024)

    default_config = TuningConfig(use_cold_l2_cache=True)
    override_config = TuningConfig(use_cold_l2_cache=True, profiling_repeat=3)
    inputs = [torch.ones(1)]

    assert tuner._get_profiling_repeat(default_config) == 10
    assert tuner._get_profiling_repeat(override_config) == 3
    batches = tuner._prepare_input_tensors_with_batches(inputs, override_config)
    assert len(batches) == 1
    assert batches[0] is inputs

    default_key = tuner._get_cache_key("op", DummyRunner(), ((1,),), default_config)
    override_key = tuner._get_cache_key("op", DummyRunner(), ((1,),), override_config)
    # Repeat controls measurement precision, not tactic compatibility.
    assert default_key.file_key == override_key.file_key

    with pytest.raises(ValueError, match="profiling_repeat must be positive"):
        tuner._get_profiling_repeat(TuningConfig(profiling_repeat=0))


def test_tuning_config_profiling_repeat_controls_measurement(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("profiling requires CUDA")

    class CountingRunner(DummyRunner):
        def __init__(self):
            super().__init__(valid_tactics=(0,))
            self.calls = 0

        def forward(self, inputs, tactic=0, **kwargs):
            del tactic, kwargs
            self.calls += 1
            inputs[0].add_(1)
            return inputs[0]

    tuner = reset_autotuner()
    monkeypatch.setattr(tuner, "warmup", 0)
    monkeypatch.setattr(tuner, "stream_delay_micro_secs", 0)
    runner = CountingRunner()
    config = TuningConfig(profiling_repeat=3)

    tuner._profile_single_kernel(runner, [torch.zeros(1, device="cuda")], 0, config)

    assert runner.calls == 3


def test_tuning_config_profiling_repeat_reuses_bounded_cuda_arena(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("profile arena requires CUDA")

    tuner = reset_autotuner()
    monkeypatch.setattr(tuner, "_get_l2_cache_size_in_bytes", lambda: 768)
    inputs = [torch.zeros(256, dtype=torch.float32, device="cuda")]
    config = TuningConfig(
        use_cold_l2_cache=True,
        profiling_repeat=100,
        profile_arena_input_indices=(0,),
    )

    batches = tuner._prepare_input_tensors_with_batches(inputs, config)

    # One lane carries 1024 bytes and the cold-L2 target is 1792 bytes, so two
    # lanes per A/B arena suffice. All 100 timed replays remain scheduled and
    # traverse A0, B0, A1, B1 instead of skipping half the lanes when the lane
    # count is even.
    assert len(batches) == 100
    data_ptrs = [batch[0].data_ptr() for batch in batches]
    assert data_ptrs[:4] == data_ptrs[4:8]
    assert len(set(data_ptrs)) == 4

    storages = {
        batch[0].untyped_storage().data_ptr(): batch[0].untyped_storage().nbytes()
        for batch in batches
    }
    assert len(storages) == 2
    assert sum(storages.values()) == 2 * 2 * 1024
    assert sum(storages.values()) < 2 * 100 * 1024


def test_autotune_context_overrides_cuda_graph_profile_replays(monkeypatch):
    tuner = reset_autotuner()
    runner = DummyRunner(valid_tactics=(0,))
    inputs = [torch.empty((128, 32), dtype=torch.float32)]
    config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=(128,),
                map_to_tuning_buckets=last_positive_power_of_2,
            ),
        ),
        use_cuda_graph=True,
        cuda_graph_profile_replays=1,
    )
    seen_replays = []

    def fake_profile(self, runner_obj, prof_inputs, tactic, tuning_config, **kwargs):
        seen_replays.append(tuning_config.cuda_graph_profile_replays)
        return 1.0

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)

    with autotune(tune_mode=True, cuda_graph_profile_replays=20):
        tuner.choose_one("profile_replays_test", [runner], config, inputs)

    assert seen_replays == [20]


def test_cuda_graph_profile_replay_change_reprofiles(monkeypatch):
    tuner = reset_autotuner()
    runner = DummyRunner(valid_tactics=(0,))
    inputs = [torch.empty((128, 32), dtype=torch.float32)]
    config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=(128,),
                map_to_tuning_buckets=last_positive_power_of_2,
            ),
        ),
        use_cuda_graph=True,
    )
    seen_replays = []

    def fake_profile(self, runner_obj, prof_inputs, tactic, tuning_config, **kwargs):
        seen_replays.append(tuning_config.cuda_graph_profile_replays)
        return 1.0

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)

    with autotune(tune_mode=True, cuda_graph_profile_replays=1):
        tuner.choose_one("profile_policy_test", [runner], config, inputs)
    with autotune(tune_mode=True, cuda_graph_profile_replays=20):
        tuner.choose_one("profile_policy_test", [runner], config, inputs)
    with autotune(tune_mode=True, cuda_graph_profile_replays=20):
        tuner.choose_one("profile_policy_test", [runner], config, inputs)

    # Runtime lookup must keep using the tactic selected by the last tuning pass.
    tuner.choose_one("profile_policy_test", [runner], config, inputs)

    assert seen_replays == [1, 20]


def test_cold_l2_policy_reprofiles_legacy_hot_cache(monkeypatch):
    tuner = reset_autotuner()
    runner = DummyRunner(valid_tactics=(0,))
    inputs = [torch.empty((128, 32), dtype=torch.float32)]
    hot_config = TuningConfig(use_cuda_graph=True, use_cold_l2_cache=False)
    cold_config = TuningConfig(use_cuda_graph=True, use_cold_l2_cache=True)
    seen_policies = []

    def fake_profile(self, runner_obj, prof_inputs, tactic, tuning_config, **kwargs):
        seen_policies.append(self._profiling_policy(tuning_config))
        return 1.0

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)

    with autotune(tune_mode=True):
        tuner.choose_one("l2_policy_test", [runner], hot_config, inputs)
    tuner._profiling_cache_policies.clear()
    with autotune(tune_mode=True):
        tuner.choose_one("l2_policy_test", [runner], cold_config, inputs)
    with autotune(tune_mode=True):
        tuner.choose_one("l2_policy_test", [runner], cold_config, inputs)

    assert seen_policies == [
        ("cuda_graph_profile_replays", 1, "l2_cache_policy", "hot"),
        ("cuda_graph_profile_replays", 1, "l2_cache_policy", "cold"),
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cold_l2_profile_uses_full_flush_buffer(monkeypatch):
    class AddRunner(DummyRunner):
        def forward(
            self, inputs, tactic: int = -1, do_preparation: bool = False, **kwargs
        ):
            torch.add(inputs[0], 1, out=inputs[1])
            return inputs[1]

    tuner = AutoTuner(warmup=1, repeat=2)
    runner = AddRunner(valid_tactics=(0,))
    inputs = [
        torch.ones(1024, device="cuda"),
        torch.empty(1024, device="cuda"),
    ]
    config = TuningConfig(
        use_cuda_graph=True,
        use_cold_l2_cache=True,
        cuda_graph_profile_replays=2,
    )
    flushes = []
    original_make_l2_flush = autotuner_module.make_l2_flush

    def tracked_make_l2_flush(num_bytes, device):
        flushes.append((num_bytes, device))
        return original_make_l2_flush(num_bytes, device)

    monkeypatch.setattr(tuner, "_get_l2_cache_size_in_bytes", lambda device_id: 4096)
    monkeypatch.setattr(autotuner_module, "make_l2_flush", tracked_make_l2_flush)
    monkeypatch.setattr(
        "flashinfer.autotuner.autotuner.delay_kernel", lambda delay_us: None
    )

    latency = tuner._profile_single_kernel(runner, inputs, 0, config)

    assert latency >= 0
    assert flushes == [(8192, inputs[0].device)]


class _CudaAddRunner(DummyRunner):
    def __init__(self, launched):
        super().__init__(valid_tactics=(0,))
        self.launched = launched

    def forward(self, inputs, tactic: int = -1, do_preparation: bool = False, **kwargs):
        self.launched.append(inputs[0].data_ptr())
        torch.add(inputs[0], 1, out=inputs[1])
        return inputs[1]


def _cuda_chain_setup(monkeypatch, sample_ms, weight, repeat=2):
    tuner = AutoTuner(warmup=1, repeat=repeat)
    # Large enough that the gapped weight's span still fits the arena path.
    monkeypatch.setattr(
        tuner, "_get_l2_cache_size_in_bytes", lambda device_id=None: 16384
    )
    monkeypatch.setattr(
        "flashinfer.autotuner.autotuner.delay_kernel", lambda delay_us: None
    )
    inputs = [weight, torch.empty(64, 32, device="cuda")]
    config = TuningConfig(
        use_cuda_graph=True,
        use_cold_l2_cache=True,
        cold_chain_launches=8,
        profile_arena_input_indices=(0,),
    )
    assert config.uses_cold_chain
    batches = tuner._prepare_input_tensors_with_batches(inputs, config)
    assert len(batches) == 8
    for batch in batches:
        assert batch[0].stride() == weight.stride()
        torch.testing.assert_close(batch[0], weight)
    # Every timed sample, including the warm replay, reports sample_ms.
    monkeypatch.setattr(torch.cuda.Event, "elapsed_time", lambda self, end: sample_ms)
    return tuner, inputs, config, batches


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("gapped", [False, True])
def test_cold_chain_times_arena_lanes_per_launch(monkeypatch, gapped):
    launched = []
    weight = (
        torch.randn(32, 80, device="cuda")[:, :64].T
        if gapped
        else torch.randn(32, 64, device="cuda").T
    )
    tuner, inputs, config, batches = _cuda_chain_setup(monkeypatch, 0.01, weight)

    latency = tuner._profile_single_kernel(
        _CudaAddRunner(launched), inputs, 0, config, input_tensor_batches=batches
    )

    # One warmup launch, then the graph captures one launch per scheduled
    # batch, cycling distinct arena lanes.
    assert launched[0] == batches[-1][0].data_ptr()
    assert launched[1:] == [batch[0].data_ptr() for batch in batches]
    assert len(set(launched[1:])) > 1
    assert latency == pytest.approx(0.01 / len(batches))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("chain_ms, samples", [(0.01, 10), (4.0, 2), (50.0, 1)])
def test_cold_chain_caps_samples_by_chain_time(monkeypatch, chain_ms, samples):
    weight = torch.randn(32, 64, device="cuda").T
    tuner, inputs, config, batches = _cuda_chain_setup(
        monkeypatch, chain_ms, weight, repeat=10
    )
    replays = []
    original_replay = torch.cuda.CUDAGraph.replay

    def replay(graph):
        replays.append(graph)
        return original_replay(graph)

    monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", replay)
    tuner._profile_single_kernel(
        _CudaAddRunner([]), inputs, 0, config, input_tensor_batches=batches
    )

    # One untimed warm replay, then the capped number of timed samples.
    assert len(replays) == 1 + samples


def test_value_profile_arena_layout_helpers():
    dense_t = torch.empty(32, 64).T
    gapped = torch.empty(32, 80)[:, :64].T
    expanded = torch.empty(64, 1).expand(64, 32)
    assert ValueProfileArena.is_non_overlapping(dense_t)
    assert ValueProfileArena.is_non_overlapping(gapped)
    assert not ValueProfileArena.is_non_overlapping(expanded)
    assert ValueProfileArena.span_bytes(dense_t) == 32 * 64 * 4
    assert ValueProfileArena.span_bytes(gapped) == (31 * 80 + 63 + 1) * 4


def test_cold_chain_profiling_policy_labels():
    from flashinfer.gemm import gemm_base

    def l2_policy(config):
        return AutoTuner._profiling_policy(config)[-1]

    chain = TuningConfig(
        use_cuda_graph=True,
        use_cold_l2_cache=True,
        cold_chain_launches=8,
        profile_arena_input_indices=(0,),
    )
    assert l2_policy(chain) == "cold-chain:8"
    assert l2_policy(replace(chain, profile_arena_input_indices=())) == "cold"
    assert l2_policy(replace(chain, use_cold_l2_cache=False)) == "hot"
    assert l2_policy(gemm_base._BF16_GEMM_SM100_TUNING_CONFIG) == "cold-chain:8"
    assert l2_policy(gemm_base._MM_MXFP8_CUTE_DSL_TUNING_CONFIG) == "cold-chain:16"


def test_tuning_overrides_keep_cold_chain():
    tuner = reset_autotuner()
    config = TuningConfig(
        use_cuda_graph=True,
        use_cold_l2_cache=True,
        cold_chain_launches=8,
        profile_arena_input_indices=(0,),
    )
    with autotune(tune_mode=True, tuning_buckets=[16], cuda_graph_profile_replays=2):
        overridden = tuner._apply_tuning_overrides(config)

    assert overridden is not config
    assert overridden.cuda_graph_profile_replays == 2
    assert overridden.uses_cold_chain
    assert overridden.cold_chain_launches == 8


def test_cold_chain_reuses_inputs_for_payload_above_working_set(monkeypatch):
    tuner = AutoTuner()
    monkeypatch.setattr(
        tuner, "_get_l2_cache_size_in_bytes", lambda device_id=None: 1024
    )
    inputs = [torch.empty(4096, dtype=torch.uint8)]
    config = TuningConfig(
        use_cuda_graph=True,
        use_cold_l2_cache=True,
        cold_chain_launches=8,
        profile_arena_input_indices=(0,),
    )

    batches = tuner._prepare_input_tensors_with_batches(inputs, config)
    assert len(batches) == 8
    assert all(batch is inputs for batch in batches)

    # Few elements but a span above 2xL2: chaining one pointer would be warm.
    gapped = [torch.empty(8, 4096)[:, :4].T]
    assert tuner._prepare_input_tensors_with_batches(gapped, config) == [gapped]


@pytest.mark.parametrize("use_cuda_graph", [False, True])
def test_cold_l2_batches_preserve_strides_alignment_and_aliases(
    monkeypatch, use_cuda_graph
):
    tuner = reset_autotuner()
    monkeypatch.setattr(
        tuner, "_get_l2_cache_size_in_bytes", lambda device_id=None: 4096
    )
    storage = torch.arange(4 * 40, dtype=torch.float32).reshape(4, 40)
    packed = storage[:, 1:33]
    left, right = packed.split(16, dim=-1)
    inputs = [packed, left, right, (left, right), None]

    batches = tuner._prepare_input_tensors_with_batches(
        inputs,
        TuningConfig(use_cold_l2_cache=True, use_cuda_graph=use_cuda_graph),
    )

    for batch in batches:
        for actual, expected in zip(batch[:3], inputs[:3], strict=True):
            assert actual.stride() == expected.stride()
            assert actual.data_ptr() % 16 == expected.data_ptr() % 16
            torch.testing.assert_close(actual, expected)
        assert batch[1].data_ptr() == batch[0].data_ptr()
        assert batch[2].data_ptr() == batch[0].data_ptr() + 16 * packed.element_size()
        assert batch[3][0] is batch[1]
        assert batch[3][1] is batch[2]
        assert batch[4] is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("use_cuda_graph", [False, True])
def test_cold_l2_choose_one_profiles_original_layout(monkeypatch, use_cuda_graph):
    tuner = reset_autotuner()
    monkeypatch.setattr(tuner, "repeat", 2)
    monkeypatch.setattr(tuner, "warmup", 1)
    monkeypatch.setattr(
        tuner, "_get_l2_cache_size_in_bytes", lambda device_id=None: 4096
    )
    monkeypatch.setattr(
        "flashinfer.autotuner.autotuner.delay_kernel", lambda delay_us: None
    )
    storage = torch.arange(4 * 40, dtype=torch.float32, device="cuda").reshape(4, 40)
    packed = storage[:, 1:33]
    out = torch.empty_strided(packed.shape, packed.stride(), device="cuda")
    observed = []

    class LayoutRunner(DummyRunner):
        def forward(
            self, inputs, tactic: int = -1, do_preparation: bool = False, **kwargs
        ):
            observed.append((inputs[0].stride(), inputs[0].data_ptr() % 16))
            torch.add(inputs[0], 1, out=inputs[1])
            return inputs[1]

    runner = LayoutRunner(valid_tactics=(0,))
    config = TuningConfig(use_cold_l2_cache=True, use_cuda_graph=use_cuda_graph)
    with autotune(tune_mode=True):
        selected, tactic = tuner.choose_one(
            "cold_l2_layout", [runner], config, [packed, out]
        )

    assert selected is runner
    assert tactic == 0
    assert observed
    assert set(observed) == {(packed.stride(), packed.data_ptr() % 16)}
    torch.testing.assert_close(out, packed + 1)


def test_autotune_context_rejects_invalid_cuda_graph_profile_replays():
    with (
        pytest.raises(ValueError, match="must be at least one"),
        autotune(tune_mode=True, cuda_graph_profile_replays=0),
    ):
        pass


def test_autotune_context_round_up(monkeypatch):
    """autotune(round_up=True) uses ceil rounding for cache lookup."""
    tuner = reset_autotuner()
    runner = DummyRunner(valid_tactics=(0, 1))

    config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=(128, 256, 512),
                map_to_tuning_buckets=last_positive_power_of_2,
            ),
        ),
    )

    def fake_profile(self, runner_obj, prof_inputs, tactic, tuning_config=None, **kw):
        n = prof_inputs[0].shape[0]
        if n == 256:
            return {0: 1.0, 1: 5.0}[tactic]  # tactic 0 wins at 256
        return {0: 5.0, 1: 1.0}[tactic]  # tactic 1 wins elsewhere

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)

    # Tune with round_up
    tune_inputs = [torch.empty((256, 32), dtype=torch.float32)]
    with autotune(tune_mode=True, round_up=True):
        tuner.choose_one("round_up_test", [runner], config, tune_inputs)

    # Inference: 200 should round UP to 256 (not down to 128)
    infer_inputs = [torch.empty((200, 32), dtype=torch.float32)]
    with autotune(tune_mode=False, round_up=True):
        _, tactic = tuner.choose_one("round_up_test", [runner], config, infer_inputs)

    assert tactic == 0, f"Expected tactic 0 (bucket 256 via round_up), got {tactic}"


def test_autotune_context_both_overrides(monkeypatch):
    """With tuning_buckets set, keys come from the op's own mapper.

    ``round_up`` is accepted but does not change the mapping while
    ``tuning_buckets`` is given.
    """
    tuner = reset_autotuner()
    runner = DummyRunner(valid_tactics=(0, 1))

    config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=(256, 512, 1024),
                map_to_tuning_buckets=last_positive_power_of_2,
            ),
        ),
    )

    def fake_profile(self, runner_obj, prof_inputs, tactic, tuning_config=None, **kw):
        n = prof_inputs[0].shape[0]
        if n == 256:
            return {0: 1.0, 1: 5.0}[tactic]
        return {0: 5.0, 1: 1.0}[tactic]

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)

    tune_inputs = [torch.empty((300, 16), dtype=torch.float32)]
    with autotune(tune_mode=True, tuning_buckets=(256, 512, 1024), round_up=True):
        tuner.choose_one("both_overrides_test", [runner], config, tune_inputs)

    # 300 maps to bucket 256 through the op's own (floor) mapper.
    infer_inputs = [torch.empty((300, 16), dtype=torch.float32)]
    with autotune(tune_mode=False, tuning_buckets=(256, 512, 1024), round_up=True):
        mapper = tuner.get_effective_map_to_tuning_buckets(config)
        assert mapper(250) == last_positive_power_of_2(250)
        _, tactic = tuner.choose_one(
            "both_overrides_test", [runner], config, infer_inputs
        )

    assert tactic == 0, f"Expected tactic 0 (bucket 256 via op mapper), got {tactic}"


def test_autotune_context_restores_overrides():
    """Overrides are cleared when autotune() context exits."""
    tuner = reset_autotuner()

    assert tuner._override_tuning_buckets is None
    assert tuner._override_round_up is False
    assert tuner._override_cuda_graph_profile_replays is None

    with autotune(
        tune_mode=False,
        tuning_buckets=(100, 200),
        round_up=True,
        cuda_graph_profile_replays=20,
    ):
        assert tuner._override_tuning_buckets == (100, 200)
        assert tuner._override_round_up is True
        assert tuner._override_cuda_graph_profile_replays == 20

    assert tuner._override_tuning_buckets is None
    assert tuner._override_round_up is False
    assert tuner._override_cuda_graph_profile_replays is None


def test_choose_one_with_custom_buckets_selects_best_tactic(monkeypatch):
    """Full choose_one flow with custom buckets: profile, cache, retrieve."""
    tuner = reset_autotuner()
    runner = DummyRunner(valid_tactics=(0, 1, 2))

    config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=(512, 1024),
                map_to_tuning_buckets=last_positive_power_of_2,
            ),
        ),
    )

    def fake_profile(self, runner_obj, prof_inputs, tactic, tuning_config=None, **kw):
        n = prof_inputs[0].shape[0]
        if n <= 128:
            return {0: 3.0, 1: 1.0, 2: 5.0}[tactic]  # tactic 1 best for small
        elif n <= 256:
            return {0: 1.0, 1: 5.0, 2: 3.0}[tactic]  # tactic 0 best for medium
        else:
            return {0: 5.0, 1: 3.0, 2: 1.0}[tactic]  # tactic 2 best for large

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)

    custom_buckets = (128, 256, 512)
    tune_inputs = [torch.empty((512, 64), dtype=torch.float32)]
    with autotune(tune_mode=True, tuning_buckets=custom_buckets):
        tuner.choose_one("custom_select_test", [runner], config, tune_inputs)

    # Inference maps sizes with the op's own (floor) mapper:
    # 150 -> bucket 128 -> tactic 1
    # 350 -> bucket 256 -> tactic 0
    # 450 -> bucket 256 -> tactic 0
    # 600 -> bucket 512 -> tactic 2
    test_cases = [
        (150, 1),
        (350, 0),
        (450, 0),
        (600, 2),
    ]
    for actual_n, expected_tactic in test_cases:
        infer_inputs = [torch.empty((actual_n, 64), dtype=torch.float32)]
        with autotune(tune_mode=False, tuning_buckets=custom_buckets):
            _, tactic = tuner.choose_one(
                "custom_select_test", [runner], config, infer_inputs
            )
        assert tactic == expected_tactic, (
            f"n={actual_n}: expected tactic {expected_tactic}, got {tactic}"
        )


# ---------------------------------------------------------------------------
# autotune(use_custom_bucket_mapper=True): the listed sizes are the cache keys
# ---------------------------------------------------------------------------

_CUSTOM_BUCKETS = (1, 2, 4, 8, 10, 12, 16, 20, 24, 32)


def _pow2_op_config():
    """An op whose own mapper (next power of two) is coarser than the list."""
    return TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=(1, 2, 4, 8, 16, 32),
                map_to_tuning_buckets=next_positive_power_of_2,
            ),
        ),
    )


def _custom_bucket_runner():
    return DummyRunner(valid_tactics=tuple(range(len(_CUSTOM_BUCKETS))))


def _custom_bucket_profile(profiled):
    """Tactic i wins only at the i-th listed size, so every key is distinct."""

    def fake_profile(self, runner_obj, prof_inputs, tactic, tuning_config=None, **kw):
        n = prof_inputs[0].shape[0]
        profiled.append(n)
        return 1.0 if tactic == _CUSTOM_BUCKETS.index(n) else 5.0

    return fake_profile


def _custom_mapper_context(tune_mode, round_up=True, **kwargs):
    return autotune(
        tune_mode=tune_mode,
        tuning_buckets=_CUSTOM_BUCKETS,
        round_up=round_up,
        use_custom_bucket_mapper=True,
        **kwargs,
    )


def _tuned_keys(tuner, op):
    return {k.nearest_profile[0][0] for k in tuner.profiling_cache if k.custom_op == op}


def test_custom_bucket_mapper_profiles_and_keys_every_listed_size(monkeypatch):
    """Each listed size is profiled and stored under its own key, and lookups
    under the same context hit those keys without profiling again."""
    tuner = reset_autotuner()
    runner = _custom_bucket_runner()
    config = _pow2_op_config()
    profiled = []
    monkeypatch.setattr(
        AutoTuner, "_profile_single_kernel", _custom_bucket_profile(profiled)
    )

    with _custom_mapper_context(tune_mode=True):
        tuner.choose_one(
            "custom_mapper_test", [runner], config, [torch.empty((32, 16))]
        )
    assert sorted(set(profiled)) == list(_CUSTOM_BUCKETS)
    assert _tuned_keys(tuner, "custom_mapper_test") == set(_CUSTOM_BUCKETS)

    profiled.clear()
    for tune_mode in (True, False):
        with _custom_mapper_context(tune_mode=tune_mode):
            for i, m in enumerate(_CUSTOM_BUCKETS):
                _, tactic = tuner.choose_one(
                    "custom_mapper_test", [runner], config, [torch.empty((m, 16))]
                )
                assert tactic == i, f"m={m}: got {tactic}"
    assert profiled == []


@pytest.mark.parametrize(
    "round_up, expected",
    [
        (True, {3: 4, 9: 10, 11: 12, 13: 16, 21: 24, 33: 32}),
        (False, {3: 2, 9: 8, 11: 10, 13: 12, 21: 20, 33: 32}),
    ],
)
def test_custom_bucket_mapper_respects_round_up(monkeypatch, round_up, expected):
    """round_up picks the listed size a runtime size uses, and the runner-level
    mapper (e.g. cuDNN's cache_m) agrees with the key the tuner looks up."""
    tuner = reset_autotuner()
    runner = _custom_bucket_runner()
    config = _pow2_op_config()
    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", _custom_bucket_profile([]))

    with _custom_mapper_context(tune_mode=True, round_up=round_up):
        tuner.choose_one("custom_round_test", [runner], config, [torch.empty((32, 16))])
    assert _tuned_keys(tuner, "custom_round_test") == set(_CUSTOM_BUCKETS)

    with _custom_mapper_context(tune_mode=False, round_up=round_up):
        mapper = tuner.get_effective_map_to_tuning_buckets(config)
        for m, bucket in expected.items():
            assert mapper(m) == bucket, (m, mapper(m))
            _, tactic = tuner.choose_one(
                "custom_round_test", [runner], config, [torch.empty((m, 16))]
            )
            assert tactic == _CUSTOM_BUCKETS.index(bucket), (m, tactic)


@pytest.mark.parametrize("flag", [None, False])
def test_custom_bucket_mapper_off_keeps_op_mapper(monkeypatch, flag):
    """Omitted or False, tuning_buckets keep the #8545 behavior: the op's own
    mapper makes the keys and listed sizes sharing a key are profiled once."""
    tuner = reset_autotuner()
    runner = _custom_bucket_runner()
    config = _pow2_op_config()
    profiled = []
    monkeypatch.setattr(
        AutoTuner, "_profile_single_kernel", _custom_bucket_profile(profiled)
    )
    kwargs = {} if flag is None else {"use_custom_bucket_mapper": flag}

    with autotune(
        tune_mode=True, tuning_buckets=_CUSTOM_BUCKETS, round_up=True, **kwargs
    ):
        tuner.choose_one("op_mapper_test", [runner], config, [torch.empty((32, 16))])
        mapper = tuner.get_effective_map_to_tuning_buckets(config)
        assert mapper(10) == 16
    assert sorted(set(profiled)) == [1, 2, 4, 8, 16, 32]
    assert _tuned_keys(tuner, "op_mapper_test") == {1, 2, 4, 8, 16, 32}


def _custom_bucket_mapper_file_worker(path):
    """Fresh process: serve the saved custom-bucket entries from ``path``."""
    autotuner_module._collect_metadata = lambda: {"gpu": "test-gpu"}
    profiled = []
    AutoTuner._profile_single_kernel = _custom_bucket_profile(profiled)
    tuner = AutoTuner.get()
    runner = _custom_bucket_runner()
    config = _pow2_op_config()

    def tactics():
        return [
            tuner.choose_one(
                "custom_mapper_file", [runner], config, [torch.empty((m, 16))]
            )[1]
            for m in _CUSTOM_BUCKETS
        ]

    result = {}
    # Tuning mode: the loaded entries must be served, not profiled again.
    with _custom_mapper_context(tune_mode=True, cache=path):
        result["custom"] = tactics()
    # Without the flag the op's own mapper is used: 10 and 12 look up 16.
    with autotune(tune_mode=False, tuning_buckets=_CUSTOM_BUCKETS, round_up=True):
        result["op_mapper"] = tactics()
    result["profiled"] = profiled
    print(json.dumps(result), flush=True)


def test_custom_bucket_mapper_entries_survive_save_and_load(monkeypatch, tmp_path):
    """Entries tuned per listed size are saved under those keys, and a fresh
    process serves them by key without retuning."""
    monkeypatch.setattr(
        autotuner_module, "_collect_metadata", lambda: {"gpu": "test-gpu"}
    )
    tuner = reset_autotuner()
    runner = _custom_bucket_runner()
    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", _custom_bucket_profile([]))
    path = str(tmp_path / "custom_buckets.json")
    with _custom_mapper_context(tune_mode=True, cache=path):
        tuner.choose_one(
            "custom_mapper_file", [runner], _pow2_op_config(), [torch.empty((32, 16))]
        )
    saved = json.loads((tmp_path / "custom_buckets.json").read_text())
    saved_keys = [k for k in saved if "custom_mapper_file" in k]
    assert len(saved_keys) == len(_CUSTOM_BUCKETS)

    script = (
        "from tests.autotuner.test_autotuner_core import "
        "_custom_bucket_mapper_file_worker; "
        f"_custom_bucket_mapper_file_worker({path!r})"
    )
    env = {**os.environ, "FLASHINFER_AUTOTUNER_LOAD_FROM_FILE": "0"}
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[2],
        env=env,
        text=True,
        capture_output=True,
        timeout=300,
    )
    log = result.stdout + result.stderr
    assert result.returncode == 0, log
    worker = json.loads(result.stdout.splitlines()[-1])
    assert worker["custom"] == list(range(len(_CUSTOM_BUCKETS))), log
    assert worker["profiled"] == [], log
    assert worker["op_mapper"] == [
        _CUSTOM_BUCKETS.index(next_positive_power_of_2(m)) for m in _CUSTOM_BUCKETS
    ], log


def test_custom_bucket_mapper_nests_restores_and_stays_on_its_thread():
    """The flag is inherited by nested contexts, restored on exit, and local
    to the thread that set it; it requires tuning buckets."""
    tuner = reset_autotuner()
    assert tuner._override_custom_bucket_mapper is False

    with autotune(False, tuning_buckets=(8, 16), use_custom_bucket_mapper=True):
        assert tuner._override_custom_bucket_mapper is True
        with autotune(False, tuning_buckets=(4, 32)):
            assert tuner._override_tuning_buckets == (4, 32)
            assert tuner._override_custom_bucket_mapper is True
            with autotune(False, use_custom_bucket_mapper=False):
                assert tuner._override_tuning_buckets == (4, 32)
                assert tuner._override_custom_bucket_mapper is False
            assert tuner._override_custom_bucket_mapper is True
        assert tuner._override_tuning_buckets == (8, 16)

        seen = []
        thread = threading.Thread(
            target=lambda: seen.append(tuner._override_custom_bucket_mapper)
        )
        thread.start()
        thread.join()
        assert seen == [False]

    assert tuner._override_custom_bucket_mapper is False
    assert tuner._get_override_stack() == []

    with (
        pytest.raises(ValueError, match="requires tuning_buckets"),
        autotune(False, use_custom_bucket_mapper=True, skip_ops={"x"}),
    ):
        pass
    assert tuner._get_override_stack() == []
    assert tuner._get_skip_ops_stack() == []


def test_custom_bucket_mapper_is_part_of_override_config_identity():
    """The overridden TuningConfig is cached per flag value, so switching the
    flag under the same buckets never reuses the other mapping."""
    tuner = reset_autotuner()
    config = _pow2_op_config()
    with autotune(False, tuning_buckets=_CUSTOM_BUCKETS, round_up=True):
        op_cfg = tuner._apply_tuning_overrides(config)
    with _custom_mapper_context(tune_mode=False):
        custom_cfg = tuner._apply_tuning_overrides(config)
        assert tuner._apply_tuning_overrides(config) is custom_cfg
    assert op_cfg is not custom_cfg
    assert op_cfg.dynamic_tensor_specs[0].map_to_tuning_buckets(10) == 16
    assert custom_cfg.dynamic_tensor_specs[0].map_to_tuning_buckets(10) == 10
    assert custom_cfg.dynamic_tensor_specs[0].gen_tuning_buckets == _CUSTOM_BUCKETS


# ---------------------------------------------------------------------------
# Tests for group-rejected cache winners
# ---------------------------------------------------------------------------


def _pow2_bucket_config():
    return TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=(128, 512),
                map_to_tuning_buckets=next_positive_power_of_2,
            ),
        ),
    )


def test_group_rejection_retires_runner_hash_aliases(monkeypatch):
    """Group rejection retires every runner_hash alias of the rejected file_key
    in the active identity without touching other buckets or identities."""
    from flashinfer.autotune_cache import MeasurementPolicy, autotune_v2

    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        "flashinfer.autotuner.autotuner._collect_metadata",
        lambda: {"test": "alias"},
    )

    r_old, r_new = DummyRunner([0]), DummyRunner([0])
    config = _pow2_bucket_config()
    key_512_old = AutoTuner._get_cache_key("alias_op", r_old, ((512, 16),), config, ())
    key_128_old = AutoTuner._get_cache_key("alias_op", r_old, ((128, 16),), config, ())
    tuner._winner_cache()[key_512_old] = (0, None)
    tuner._winner_cache()[key_128_old] = (0, None)
    tuner._ranked_cache()[key_512_old] = (tuner._profiling_policy(config), (0,))
    for bucket in (128, 512):
        key = AutoTuner._get_cache_key("alias_op", r_new, ((bucket, 16),), config, ())
        tuner._winner_cache()[key] = (0, None)

    other_policy = MeasurementPolicy(execution_mode="cuda_graph")
    with autotune_v2(
        mode="replay", persistent_cache=False, measurement_policy=other_policy
    ):
        tuner._winner_cache()[key_512_old] = (0, None)

    monkeypatch.setattr(autotuner_module, "_tune_process_group", object())
    monkeypatch.setattr(
        autotuner_module,
        "_check_tuning_group_phase",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        autotuner_module,
        "_sync_oom_across_tune_group",
        lambda *a, **k: False,
    )
    monkeypatch.setattr(
        autotuner_module,
        "_all_ranks_hit_cache",
        lambda local_hit, selection=None, *, phase="cache": (
            local_hit and phase == "cache"
        ),
    )
    with autotune(True):
        assert tuner.choose_one(
            "alias_op", [r_new], config, [torch.empty((512, 16))]
        ) == (r_new, -1)

    monkeypatch.setattr(autotuner_module, "_tune_process_group", None)
    assert key_512_old not in tuner._winner_cache()
    assert key_512_old not in tuner._ranked_cache()
    assert key_128_old in tuner._winner_cache()
    assert tuner.search_cache(
        "alias_op", [r_old], ((512, 16),), config, inputs=[torch.empty((512, 16))]
    ) == (False, 0, -1, None)
    with autotune_v2(
        mode="replay", persistent_cache=False, measurement_policy=other_policy
    ):
        assert key_512_old in tuner._winner_cache()


def test_managed_publish_keeps_legacy_exclusion(tmp_path, monkeypatch):
    """Publishing to a managed store must keep loaded legacy entries excluded
    for other runner instances during bare process-scope serving."""
    from flashinfer.autotune_cache import autotune_v2

    monkeypatch.setenv("FLASHINFER_AUTOTUNE_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("FLASHINFER_AUTOTUNER_LOAD_FROM_FILE", "0")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        "flashinfer.autotuner.autotuner._collect_metadata",
        lambda: {"test": "legacy_excl"},
    )

    legacy_path = tmp_path / "legacy.json"
    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    config = TuningConfig()
    inputs = [torch.empty((8, 16))]
    monkeypatch.setattr(
        AutoTuner,
        "_profile_single_kernel",
        lambda self, runner, inp, tac, cfg, **kw: 1.0 if tac == 0 else 5.0,
    )
    with autotune(True):
        assert (
            tuner.choose_one("legacy_excl_op", [DummyRunner([0, 1])], config, inputs)[1]
            == 0
        )
    tuner.save_configs(str(legacy_path))

    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    tuner.load_configs(str(legacy_path))
    monkeypatch.setattr(
        AutoTuner,
        "_profile_single_kernel",
        lambda self, runner, inp, tac, cfg, **kw: 1.0 if tac == 1 else 5.0,
    )
    old_runner = DummyRunner([0, 1])
    managed_config = TuningConfig(use_cold_l2_cache=True)
    with autotune_v2(cache_root=tmp_path):
        assert (
            tuner.choose_one("legacy_excl_op", [old_runner], managed_config, inputs)[1]
            == 1
        )

    fresh_runner = DummyRunner([0, 1])
    assert hash(fresh_runner) != hash(old_runner)
    assert tuner.choose_one(
        "legacy_excl_op", [fresh_runner], managed_config, inputs
    ) == (
        fresh_runner,
        1,
    )


def test_group_agreement_does_not_clear_other_bucket_rejection(monkeypatch):
    """Agreement for the requested bucket cannot un-reject a losing runner in another bucket."""

    class OtherRunner(DummyRunner):
        pass

    class UnseenRunner(DummyRunner):
        pass

    tuner = AutoTuner()
    monkeypatch.setattr(AutoTuner, "_instance", tuner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        "flashinfer.autotuner.autotuner._collect_metadata",
        lambda: {"test": "multibucket"},
    )
    runner_a, runner_b, runner_c = (
        DummyRunner([0]),
        OtherRunner([1]),
        UnseenRunner([2]),
    )
    config = _pow2_bucket_config()
    monkeypatch.setattr(
        AutoTuner,
        "_profile_single_kernel",
        lambda self, runner, inp, tac, cfg, **kw: (
            1.0 if isinstance(runner, OtherRunner) else 2.0
        ),
    )
    monkeypatch.setattr(autotuner_module, "_tune_process_group", object())
    monkeypatch.setattr(
        autotuner_module,
        "_check_tuning_group_phase",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        autotuner_module,
        "_sync_oom_across_tune_group",
        lambda *a, **k: False,
    )
    monkeypatch.setattr(
        autotuner_module,
        "_all_ranks_hit_cache",
        lambda local_hit, selection=None, *, phase="cache": (
            local_hit and phase == "cache"
        ),
    )
    with autotune(True):
        assert tuner.choose_one(
            "mb_retune", [runner_a, runner_b], config, [torch.empty((512, 16))]
        ) == (runner_a, -1)

    # Re-tune with inputs in bucket 128 while profiles cover both 128 and 512,
    # and the group agrees at final_selection. runner_a wins 512 this time.
    monkeypatch.setattr(
        AutoTuner,
        "_profile_single_kernel",
        lambda self, runner, inp, tac, cfg, **kw: (
            1.0
            if (isinstance(runner, OtherRunner) and inp[0].shape[0] <= 128)
            or (type(runner) is DummyRunner and inp[0].shape[0] > 128)
            else 2.0
        ),
    )
    monkeypatch.setattr(
        autotuner_module,
        "_all_ranks_hit_cache",
        lambda local_hit, selection=None, *, phase="cache": local_hit,
    )
    with autotune(True):
        assert tuner.choose_one(
            "mb_retune", [runner_a, runner_b], config, [torch.empty((128, 16))]
        ) == (runner_b, 1)

    monkeypatch.setattr(autotuner_module, "_tune_process_group", None)
    assert tuner.choose_one(
        "mb_retune", [runner_a, runner_b], config, [torch.empty((512, 16))]
    ) == (runner_a, 0)
    assert tuner.choose_one(
        "mb_retune", [runner_b, runner_c], config, [torch.empty((512, 16))]
    ) == (runner_b, -1)


# ---------------------------------------------------------------------------
# Tests for value-aware profiling usage
# ---------------------------------------------------------------------------


class ValueAwareCudaRunner(TunableRunner):
    """CUDA operation used by value-aware expected-usage tests."""

    def get_valid_tactics(self, inputs, profile):
        """Expose two bodies so tests can compare them on one prepared schedule."""
        del inputs, profile
        return [0, 1]

    def forward(self, inputs, tactic: int = -1, do_preparation: bool = False, **kwargs):
        """Write a result that depends on both declared value-aware inputs."""
        del tactic, do_preparation, kwargs
        hidden, expert_ids, expert_weights, output, model_bias = inputs
        output.copy_(
            hidden + expert_ids.float().mean() + expert_weights.mean() + model_bias
        )
        return output


def test_value_aware_choose_one_stages_one_sample_fairly(monkeypatch):
    """Automatic tuning must stage one value sample fairly across candidate tactics."""
    if not torch.cuda.is_available():
        pytest.skip("value-aware profiling arenas require CUDA")

    tuner = reset_autotuner()
    runner = ValueAwareCudaRunner()
    monkeypatch.setattr(tuner, "repeat", 4)
    monkeypatch.setattr(
        tuner, "_get_l2_cache_size_in_bytes", lambda device_id=None: 1024
    )
    num_tokens = 128
    top_k = 4
    num_experts = 32
    inputs = [
        torch.ones((num_tokens, 4), device="cuda"),
        torch.zeros((num_tokens, top_k), dtype=torch.int32, device="cuda"),
        torch.zeros((num_tokens, top_k), dtype=torch.bfloat16, device="cuda"),
        torch.zeros((num_tokens, 4), device="cuda"),
        torch.full((num_tokens, 4), 3.0, device="cuda"),
    ]

    sampled_expert_ids = (
        torch.arange(num_tokens).unsqueeze(1) * top_k + torch.arange(top_k)
    ) % num_experts
    sampled_routing_weights = torch.full(
        (num_tokens, top_k), 1.0 / top_k, dtype=torch.bfloat16
    )

    def stage_routing_distribution(profile_inputs):
        """Stage one expert distribution without mutating caller-owned tensors."""
        staged = list(profile_inputs)
        staged[1] = sampled_expert_ids.to(profile_inputs[1].device, torch.int32)
        staged[2] = sampled_routing_weights.to(profile_inputs[2].device, torch.bfloat16)
        return staged

    config = TuningConfig(
        use_cold_l2_cache=True,
        value_aware_input_indices=(1, 2),
        profile_arena_input_indices=(0, 1, 2, 3),
        inputs_pre_hook=stage_routing_distribution,
    )
    observed_schedules = []

    def profile_from_staged_batches(
        self,
        runner_obj,
        profile_inputs,
        tactic,
        tuning_config=None,
        input_tensor_batches=None,
        **kwargs,
    ):
        """Record the public profiling schedule and return deterministic tactic timing."""
        del self, runner_obj, profile_inputs, tuning_config, kwargs
        assert input_tensor_batches is not None
        observed_schedules.append(input_tensor_batches)
        return {0: 2.0, 1: 1.0}[tactic]

    # Exercise the normal choose_one API: the hook runs once, then every tactic receives the
    # same A/B-alternating ring schedule populated from that realization.
    monkeypatch.setattr(
        AutoTuner, "_profile_single_kernel", profile_from_staged_batches
    )
    with autotune(tune_mode=True):
        selected_runner, selected_tactic = tuner.choose_one(
            "value_aware_routing", [runner], config, inputs
        )

    assert selected_runner is runner
    assert selected_tactic == 1
    assert len(observed_schedules) == 2
    assert observed_schedules[0] is observed_schedules[1]

    # Arena-backed call tensors get stable lane views, while the omitted read-only model tensor
    # keeps its original pointer across all tactic measurements.
    schedule = observed_schedules[0]
    assert len(schedule) == tuner.repeat
    expected_ids = sampled_expert_ids.to(schedule[0][1].device, torch.int32)
    expected_weights = sampled_routing_weights.to(schedule[0][2].device, torch.bfloat16)
    for batch in schedule:
        assert torch.equal(batch[1], expected_ids)
        assert torch.equal(batch[2], expected_weights)
        assert batch[4] is inputs[4]
        for input_index in (0, 1, 2, 3):
            assert batch[input_index].data_ptr() != inputs[input_index].data_ptr()
    for input_index in (0, 1, 2, 3):
        pointers = [batch[input_index].data_ptr() for batch in schedule]
        num_physical_buffers = len(set(pointers))
        assert 2 <= num_physical_buffers <= tuner.repeat
        assert num_physical_buffers % 2 == 0
        assert pointers == [
            pointers[index % num_physical_buffers] for index in range(tuner.repeat)
        ]
    assert torch.count_nonzero(inputs[1]).item() == 0
    assert torch.count_nonzero(inputs[2]).item() == 0
    sorted_ids = schedule[0][1].sort(dim=1).values
    assert torch.all(sorted_ids[:, 1:] != sorted_ids[:, :-1])


def test_value_aware_profiles_expert_distributions_in_one_transaction(monkeypatch):
    """One tuning transaction must restage distributions into one stable schedule."""
    if not torch.cuda.is_available():
        pytest.skip("value-aware profiling arenas require CUDA")

    tuner = reset_autotuner()
    runner = ValueAwareCudaRunner()
    monkeypatch.setattr(tuner, "repeat", 4)
    monkeypatch.setattr(tuner, "warmup", 0)
    monkeypatch.setattr(tuner, "stream_delay_micro_secs", 0)
    monkeypatch.setattr(
        tuner, "_get_l2_cache_size_in_bytes", lambda device_id=None: 1024
    )
    operation_key = "value_aware_moe_distribution"
    num_tokens = 1024
    top_k = 4
    num_experts = 32
    inputs = [
        torch.ones((num_tokens, 4), device="cuda"),
        torch.zeros((num_tokens, top_k), dtype=torch.int32, device="cuda"),
        torch.zeros((num_tokens, top_k), dtype=torch.bfloat16, device="cuda"),
        torch.zeros((num_tokens, 4), device="cuda"),
        torch.full((num_tokens, 4), 2.0, device="cuda"),
    ]
    config = TuningConfig(
        use_cold_l2_cache=True,
        value_aware_input_indices=(1, 2),
        profile_arena_input_indices=(0, 1, 2, 3),
    )

    # Allocate one A/B arena pair for the operation, then retain its lane addresses for every
    # distribution and every tactic in this single tuning transaction.
    input_shapes = tuple(tuple(tensor.shape) for tensor in inputs)
    profile_records = []
    observed_histograms = {}
    # TODO: Let AutoTuner orchestrate multiple same-shaped value samples within one tuning transaction.
    with autotune(tune_mode=True):
        effective_config, shared_schedule = tuner.prepare_tactic_profile(inputs, config)
        pointer_order = tuple(
            tuple(batch[index].data_ptr() for index in (0, 1, 2, 3))
            for batch in shared_schedule
        )

        for distribution_index, distribution_name in enumerate(
            ("uniform", "gaussian", "dirichlet")
        ):
            # Keep all three generators deterministic and inline so this expected-usage test
            # does not acquire a production distribution dependency.
            expert_positions = torch.arange(num_experts, dtype=torch.float64)
            if distribution_name == "uniform":
                expert_probabilities = torch.full(
                    (num_experts,), 1.0 / num_experts, dtype=torch.float64
                )
            elif distribution_name == "gaussian":
                deviations = (expert_positions - (num_experts - 1) / 2) / 4.0
                expert_probabilities = torch.exp(-0.5 * deviations.square())
                expert_probabilities /= expert_probabilities.sum()
            else:
                with torch.random.fork_rng():
                    torch.manual_seed(17)
                    expert_probabilities = torch.distributions.Dirichlet(
                        torch.full((num_experts,), 0.15, dtype=torch.float64)
                    ).sample()
            sample_generator = torch.Generator().manual_seed(101 + distribution_index)
            expert_ids = torch.multinomial(
                expert_probabilities.expand(num_tokens, -1),
                top_k,
                replacement=False,
                generator=sample_generator,
            )
            selected_probabilities = expert_probabilities[expert_ids]
            # Probability-normalized weights are intentionally simple and coupled for brevity.
            routing_weights = selected_probabilities / selected_probabilities.sum(
                dim=1, keepdim=True
            )

            # Restage only values. Every tactic sees the same A/B lane order, and the next
            # distribution overwrites those exact graph-stable addresses rather than reallocating.
            inputs[1].copy_(expert_ids.to(inputs[1].device, torch.int32))
            inputs[2].copy_(routing_weights.to(inputs[2].device, torch.bfloat16))
            for batch in shared_schedule:
                batch[1].copy_(inputs[1])
                batch[2].copy_(inputs[2])
            for tactic in (0, 1):
                time_ms = tuner.profile_tactic(
                    runner,
                    inputs,
                    tactic,
                    effective_config,
                    shared_schedule,
                )
                profile_records.append(
                    (
                        operation_key,
                        input_shapes,
                        distribution_name,
                        tactic,
                        time_ms,
                        tuple(
                            tuple(batch[index].data_ptr() for index in (0, 1, 2, 3))
                            for batch in shared_schedule
                        ),
                    )
                )

            # Each row models top-k routing rather than independent categorical draws, and the
            # complete operation observes the newly staged IDs and coupled weights.
            sorted_ids = expert_ids.sort(dim=1).values
            assert torch.all(sorted_ids[:, 1:] != sorted_ids[:, :-1])
            histogram = torch.bincount(
                expert_ids.flatten(), minlength=num_experts
            ).double()
            observed_histograms[distribution_name] = histogram / histogram.sum()
            expected_output = (
                inputs[0] + inputs[1].float().mean() + inputs[2].mean() + inputs[4]
            )
            for batch in shared_schedule:
                torch.testing.assert_close(batch[3], expected_output)
                assert batch[4] is inputs[4]

    assert len(profile_records) == 6
    assert {record[0] for record in profile_records} == {operation_key}
    assert {record[1] for record in profile_records} == {input_shapes}
    assert [record[2:4] for record in profile_records] == [
        (distribution_name, tactic)
        for distribution_name in ("uniform", "gaussian", "dirichlet")
        for tactic in (0, 1)
    ]
    assert all(record[4] >= 0 for record in profile_records)
    assert all(record[5] == pointer_order for record in profile_records)
    assert not torch.equal(
        observed_histograms["uniform"], observed_histograms["gaussian"]
    )
    assert not torch.equal(
        observed_histograms["gaussian"], observed_histograms["dirichlet"]
    )
    assert (
        observed_histograms["gaussian"][num_experts // 2]
        > observed_histograms["gaussian"][0]
    )
    assert observed_histograms["dirichlet"].max() > 2.0 / num_experts


# ---------------------------------------------------------------------------
# Tests for None / optional input tensors
# ---------------------------------------------------------------------------


def test_prepare_input_tensors_none_input_preserved():
    """None inputs (e.g. routing_logits in non-routed MoE) should pass through without crashing."""
    tuner = reset_autotuner()
    config = TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=(8, 16),
                map_to_tuning_buckets=lambda x: x,
            ),
        ),
    )
    # Second input is None -- this used to blow up with AttributeError on .dtype/.shape
    inputs = [
        torch.empty((12, 64), dtype=torch.float32),
        None,
    ]
    profiles = tuner._generate_optimization_profiles(config, inputs)
    assert len(profiles) == 2

    prepared = tuner._prepare_input_tensors(profiles[0], inputs)
    assert prepared[0] is not inputs[0]  # dynamic -> recreated
    assert prepared[1] is None  # None stays None


@pytest.mark.parametrize(
    "non_tensor",
    [torch.bfloat16, None],
    ids=["dtype", "none"],
)
def test_prepare_input_tensors_with_batches_preserves_non_tensor(
    monkeypatch, non_tensor
):
    """Explicit cache flushing preserves tensor, scalar, and optional inputs."""
    tuner = reset_autotuner()
    monkeypatch.setattr(tuner, "_get_l2_cache_size_in_bytes", lambda device_id=None: 4)
    inputs = [torch.ones(1), non_tensor]

    batches = tuner._prepare_input_tensors_with_batches(
        inputs, TuningConfig(use_cold_l2_cache=True)
    )

    assert batches[0] is inputs
    assert len(batches) == 1
    assert batches[0][0] is inputs[0]
    assert batches[0][1] is non_tensor


def test_choose_one_with_none_input_no_crash():
    """choose_one inference path should not crash when an input tensor is None."""
    tuner = reset_autotuner()
    runner = DummyRunner()
    inputs = [
        torch.empty((4, 8), dtype=torch.float32),
        None,  # optional tensor, e.g. routing_logits
        torch.empty((4, 2), dtype=torch.int64),
    ]
    config = TuningConfig()

    # Inference path (no tuning) -- should fall through to fallback without blowing up.
    chosen_runner, tactic = tuner.choose_one(
        "none_input_smoke", [runner], config, inputs
    )
    assert chosen_runner is runner
    assert tactic == -1


# ---------------------------------------------------------------------------
# Tests: skip_ops
# ---------------------------------------------------------------------------


def test_skip_ops_prevents_profiling(monkeypatch):
    """Skipped ops should return fallback immediately without profiling."""
    tuner = reset_autotuner()
    runner = DummyRunner(valid_tactics=(0, 1, 2))
    inputs = [torch.empty((16, 32), dtype=torch.float32)]
    config = TuningConfig()

    profile_calls = []

    def fake_profile(
        self, runner_obj, prof_inputs, tactic, tuning_config=None, **kwargs
    ):
        profile_calls.append(tactic)
        return 1.0

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    with autotune(tune_mode=True, skip_ops={"skip_me"}):
        chosen_runner, tactic = tuner.choose_one("skip_me", [runner], config, inputs)

    assert chosen_runner is runner
    assert tactic == -1
    assert len(profile_calls) == 0


def test_sticky_cuda_error_does_not_synchronize_during_capture(monkeypatch):
    """A device synchronize during capture invalidates the graph rather than
    just failing, and the first one here is exception-suppressed, so the check
    has to come before it. rank_tactics reaches this helper with no capture
    pre-check of its own."""
    from flashinfer.autotuner.autotuner import _sticky_cuda_error

    synchronized = []
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda *a, **k: synchronized.append(True)
    )

    assert _sticky_cuda_error() is None
    assert synchronized == []


def test_active_capture_allows_warm_tuning_cache_hits(monkeypatch):
    """A public tuning context may read a warm cache during capture but may not profile."""
    tuner = reset_autotuner()
    runner = DummyRunner(valid_tactics=(0, 1))
    inputs = [torch.empty((16, 32), dtype=torch.float32)]
    config = TuningConfig()
    capture_active = False
    profile_calls = []

    def fake_profile(
        self, runner_obj, prof_inputs, tactic, tuning_config=None, **kwargs
    ):
        """Record the only profiling pass used to seed the public cache."""
        profile_calls.append(tactic)
        return {0: 2.0, 1: 1.0}[tactic]

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: capture_active
    )

    # Seed the ordinary cache outside capture, then prove a tuning-mode hit performs no work.
    with autotune(tune_mode=True):
        _, seeded_tactic = tuner.choose_one("warm_capture_op", [runner], config, inputs)
    assert seeded_tactic == 1
    seeded_call_count = len(profile_calls)
    capture_active = True
    with autotune(tune_mode=True):
        _, cached_tactic = tuner.choose_one("warm_capture_op", [runner], config, inputs)
    assert cached_tactic == 1
    assert len(profile_calls) == seeded_call_count

    # A distinct cache miss still fails before input synthesis or kernel profiling.
    with (
        autotune(tune_mode=True),
        pytest.raises(RuntimeError, match="active outer CUDA Graph capture"),
    ):
        tuner.choose_one("cold_capture_op", [runner], config, inputs)


def test_skip_ops_does_not_affect_other_ops(monkeypatch):
    """Non-skipped ops should still be profiled normally."""
    tuner = reset_autotuner()
    runner = DummyRunner(valid_tactics=(0, 1))
    inputs = [torch.empty((16, 32), dtype=torch.float32)]
    config = TuningConfig()

    def fake_profile(
        self, runner_obj, prof_inputs, tactic, tuning_config=None, **kwargs
    ):
        return {0: 5.0, 1: 1.0}[tactic]

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)

    with autotune(tune_mode=True, skip_ops={"some_other_op"}):
        chosen_runner, tactic = tuner.choose_one("tune_me", [runner], config, inputs)

    assert chosen_runner is runner
    assert tactic == 1  # best tactic selected via profiling


def test_skip_ops_nested_union(monkeypatch):
    """Nested autotune contexts should union their skip_ops sets."""
    tuner = reset_autotuner()
    runner = DummyRunner(valid_tactics=(0,))
    inputs = [torch.empty((4, 8), dtype=torch.float32)]
    config = TuningConfig()

    def fake_profile(
        self, runner_obj, prof_inputs, tactic, tuning_config=None, **kwargs
    ):
        return 1.0

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)

    with autotune(tune_mode=True, skip_ops={"op_a"}):
        # op_a should be skipped
        _, tactic_a = tuner.choose_one("op_a", [runner], config, inputs)
        assert tactic_a == -1

        with autotune(tune_mode=True, skip_ops={"op_b"}):
            # Both op_a and op_b should be skipped in inner context
            _, tactic_a2 = tuner.choose_one("op_a", [runner], config, inputs)
            assert tactic_a2 == -1
            _, tactic_b = tuner.choose_one("op_b", [runner], config, inputs)
            assert tactic_b == -1

        # After inner context exits, only op_a should still be skipped
        _, tactic_a3 = tuner.choose_one("op_a", [runner], config, inputs)
        assert tactic_a3 == -1


def test_skip_ops_returns_first_runner():
    """Skipped ops should always return runners[0], even with multiple runners."""
    tuner = reset_autotuner()
    runner_a = DummyRunner(valid_tactics=(0,))
    runner_b = DummyRunner(valid_tactics=(1,))
    inputs = [torch.empty((4, 8), dtype=torch.float32)]
    config = TuningConfig()

    with autotune(tune_mode=True, skip_ops={"multi_runner_op"}):
        chosen, tactic = tuner.choose_one(
            "multi_runner_op", [runner_a, runner_b], config, inputs
        )

    assert chosen is runner_a
    assert tactic == -1


def test_skip_ops_empty_set_is_noop(monkeypatch):
    """skip_ops=set() should not skip anything."""
    tuner = reset_autotuner()
    runner = DummyRunner(valid_tactics=(0, 1))
    inputs = [torch.empty((16, 32), dtype=torch.float32)]
    config = TuningConfig()

    def fake_profile(
        self, runner_obj, prof_inputs, tactic, tuning_config=None, **kwargs
    ):
        return {0: 5.0, 1: 1.0}[tactic]

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)

    with autotune(tune_mode=True, skip_ops=set()):
        chosen, tactic = tuner.choose_one("should_tune", [runner], config, inputs)

    assert tactic == 1  # profiled and selected best


def test_skip_ops_nested_inner_op_resumes_after_exit(monkeypatch):
    """op_b added by inner context should be profiled again after inner exits."""
    tuner = reset_autotuner()
    runner = DummyRunner(valid_tactics=(0,))
    inputs = [torch.empty((4, 8), dtype=torch.float32)]
    config = TuningConfig()

    profile_calls = []

    def fake_profile(
        self, runner_obj, prof_inputs, tactic, tuning_config=None, **kwargs
    ):
        profile_calls.append(1)
        return 1.0

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", fake_profile)

    with autotune(tune_mode=True, skip_ops={"op_a"}):
        with autotune(tune_mode=True, skip_ops={"op_b"}):
            _, tactic_b = tuner.choose_one("op_b", [runner], config, inputs)
            assert tactic_b == -1  # skipped in inner

        # After inner exits, op_b should be profiled
        profile_calls.clear()
        _, tactic_b2 = tuner.choose_one("op_b", [runner], config, inputs)
        assert len(profile_calls) > 0  # was profiled


def test_skip_ops_does_not_pollute_cache():
    """Skipped ops should not create entries in profiling_cache."""
    tuner = reset_autotuner()
    runner = DummyRunner()
    inputs = [torch.empty((4, 8), dtype=torch.float32)]
    config = TuningConfig()

    cache_before = len(tuner.profiling_cache)

    with autotune(tune_mode=True, skip_ops={"no_cache_op"}):
        tuner.choose_one("no_cache_op", [runner], config, inputs)

    assert len(tuner.profiling_cache) == cache_before


def test_skip_ops_restored_after_context():
    """skip_ops should be fully cleared after context exits."""
    tuner = reset_autotuner()
    runner = DummyRunner()
    inputs = [torch.empty((4, 8), dtype=torch.float32)]
    config = TuningConfig()

    with autotune(tune_mode=False, skip_ops={"some_op"}):
        _, tactic = tuner.choose_one("some_op", [runner], config, inputs)
        assert tactic == -1

    # After context, skip_ops should be empty — op goes through normal path
    assert tuner._effective_skip_ops == frozenset()


def _build_num_tokens_tuning_config(mapper):
    """Build a TuningConfig that buckets dim 0 of input 0 using *mapper*.

    Two configs built with the *same* ``mapper`` object are equal and hash-equal
    (see ``DynamicTensorSpec.__hash__``/``__eq__``), so they collapse to a single
    ``_find_nearest_profile`` lru_cache key.  Built with distinct ``mapper``
    objects (e.g. fresh lambdas) they are distinct keys.
    """
    return TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0,),
                dim_idx=(0,),
                gen_tuning_buckets=(512, 1024, 2048, 4096, 8192),
                map_to_tuning_buckets=mapper,
            ),
        ),
    )


def test_find_nearest_profile_cache_dedups_equivalent_configs():
    """Regression test for the nearest-profile LRU cache key.

    The cached helper is keyed only on fields that affect profile selection.
    In particular, mapper equality remains significant while tensor
    initializers are excluded.

    This test holds the input shape FIXED and rebuilds an equivalent config on
    every iteration, then asserts the cache does NOT grow.  Contrast with
    ``test_find_nearest_profile_cache_grows_with_fresh_callable`` below, which
    shows the growth when the profile mapper itself changes on every call.
    """
    AutoTuner._find_nearest_profile_cached.cache_clear()

    shapes = ((1024, 128),)

    # Warm up with one equivalent config so the single expected entry exists.
    AutoTuner._find_nearest_profile(
        shapes, _build_num_tokens_tuning_config(last_positive_power_of_2)
    )
    cache_before = AutoTuner._find_nearest_profile_cached.cache_info().currsize

    # Rebuild an *equivalent* config on every call, same shape every time.
    # With a stable callable these all map to one cache key -> no growth.
    N = 5_000
    for _ in range(N):
        config = _build_num_tokens_tuning_config(last_positive_power_of_2)
        AutoTuner._find_nearest_profile(shapes, config)

    cache_growth = (
        AutoTuner._find_nearest_profile_cached.cache_info().currsize - cache_before
    )
    AutoTuner._find_nearest_profile_cached.cache_clear()

    assert cache_growth == 0, (
        f"Cache grew by {cache_growth} entries across {N} calls with equivalent "
        "configs for a fixed shape. Equivalent TuningConfigs must collapse to a "
        "single cache key — a per-call lambda/closure for map_to_tuning_buckets "
        "reintroduces the unbounded-growth leak."
    )


def test_find_nearest_profile_cache_grows_with_fresh_callable():
    """Negative control: a fresh callable identity per call leaks one entry/call.

    This documents the failure mode that
    ``test_find_nearest_profile_cache_dedups_equivalent_configs`` guards against
    and proves the methodology is sound (the cache genuinely *can* grow per call).
    A new ``lambda`` each iteration gives each config a distinct cache key even
    though the shape and bucketing logic are identical, so the cache grows by
    exactly N — the original memory leak.
    """
    AutoTuner._find_nearest_profile_cached.cache_clear()

    shapes = ((1024, 128),)

    # Warm up with one fresh-lambda config.
    AutoTuner._find_nearest_profile(
        shapes, _build_num_tokens_tuning_config(lambda x: last_positive_power_of_2(x))
    )
    cache_before = AutoTuner._find_nearest_profile_cached.cache_info().currsize

    tracemalloc.start()
    snapshot_before = tracemalloc.take_snapshot()

    # Fresh lambda each iteration -> distinct cache key each call -> leak.
    N = 5_000
    for _ in range(N):
        config = _build_num_tokens_tuning_config(lambda x: last_positive_power_of_2(x))
        AutoTuner._find_nearest_profile(shapes, config)

    snapshot_after = tracemalloc.take_snapshot()
    tracemalloc.stop()

    cache_growth = (
        AutoTuner._find_nearest_profile_cached.cache_info().currsize - cache_before
    )
    stats = snapshot_after.compare_to(snapshot_before, "lineno")
    allocated_bytes = sum(s.size_diff for s in stats if s.size_diff > 0)
    AutoTuner._find_nearest_profile_cached.cache_clear()

    assert cache_growth == N, (
        f"Expected {N} new cache entries (one per fresh callable), got {cache_growth}."
    )
    assert allocated_bytes > 0, "Expected Python allocation growth from the leak"

    print(
        f"\nFresh-callable leak: cache grew by {cache_growth} entries, "
        f"Python allocations grew by {allocated_bytes / 1024:.1f} KB "
        f"({allocated_bytes / N:.0f} B/call)."
    )


def test_find_nearest_profile_cache_dedups_recreated_bound_method():
    """Equivalent bound-method objects should use their native equality."""

    class BucketMapper:
        def map(self, value):
            return last_positive_power_of_2(value)

    mapper = BucketMapper()
    assert mapper.map is not mapper.map
    assert mapper.map == mapper.map

    AutoTuner._find_nearest_profile_cached.cache_clear()
    shapes = ((1024, 128),)
    AutoTuner._find_nearest_profile(shapes, _build_num_tokens_tuning_config(mapper.map))
    cache_before = AutoTuner._find_nearest_profile_cached.cache_info()

    N = 1_000
    for _ in range(N):
        AutoTuner._find_nearest_profile(
            shapes, _build_num_tokens_tuning_config(mapper.map)
        )

    cache_after = AutoTuner._find_nearest_profile_cached.cache_info()
    AutoTuner._find_nearest_profile_cached.cache_clear()

    assert cache_after.currsize == cache_before.currsize
    assert cache_after.misses == cache_before.misses
    assert cache_after.hits - cache_before.hits == N


def _build_moe_style_tuning_config(topk_ids_initializer):
    """Build a config with tensor_initializers present, MoE-style.
    Mimics ``_make_tuning_config`` in fused_moe/core.py.
    """
    return TuningConfig(
        dynamic_tensor_specs=(
            DynamicTensorSpec(
                input_idx=(0, 1),
                dim_idx=(0, 0),
                gen_tuning_buckets=get_hybrid_num_tokens_buckets(8192, 1),
                map_to_tuning_buckets=make_hybrid_bucket_mapper(8192),
            ),
        ),
        tensor_initializers=(
            (0, autotuner_initializer_randn),
            (1, topk_ids_initializer),
        ),
    )


def test_find_nearest_profile_cache_dedups_moe_config_with_initializers():
    """Regression test: rebuilt MoE-style configs with tensor_initializers
    must collapse to a single cache entry.
    """
    # The factory must return the identical object for the same expert count.
    assert moe_topk_ids_init(128) is moe_topk_ids_init(128)

    AutoTuner._find_nearest_profile_cached.cache_clear()
    shapes = ((1024, 4096), (1024, 8))

    AutoTuner._find_nearest_profile(
        shapes, _build_moe_style_tuning_config(moe_topk_ids_init(128))
    )
    cache_before = AutoTuner._find_nearest_profile_cached.cache_info().currsize

    N = 1_000
    for _ in range(N):
        config = _build_moe_style_tuning_config(moe_topk_ids_init(128))
        AutoTuner._find_nearest_profile(shapes, config)

    cache_growth = (
        AutoTuner._find_nearest_profile_cached.cache_info().currsize - cache_before
    )
    AutoTuner._find_nearest_profile_cached.cache_clear()

    assert cache_growth == 0, (
        f"Cache grew by {cache_growth} entries across {N} rebuilds of an "
        "equivalent MoE-style config with a fixed shape."
    )


@pytest.mark.parametrize(
    ("routing_input_mode", "packed"),
    [
        (RoutingInputMode.PackedPrecomputed, True),
        (RoutingInputMode.UnpackedPrecomputed, False),
    ],
)
def test_make_tuning_config_reuses_topk_ids_initializer(routing_input_mode, packed):
    """Tuning configs reuse live routes without repeating small histograms."""
    fn = core_mod._get_trtllm_moe_sm100_module_impl
    fn.cache_clear()
    try:
        mock_module = MagicMock()
        mock_module.get_library_path.return_value = "/tmp/fake.so"
        with (
            patch.object(
                core_mod,
                "gen_trtllm_gen_fused_moe_sm100_module",
                return_value=mock_module,
            ),
            patch.object(core_mod, "setup_cubin_loader"),
        ):
            trtllm_module = fn(enable_rubin=False)

        runner = trtllm_module.MoERunner(
            trtllm_module.moe_op,
            top_k=8,
            num_local_experts=128,
            dtype_act=DtypeTrtllmGen.Bfloat16,
            dtype_weights=DtypeTrtllmGen.Bfloat16,
            fp8_quantization_type=Fp8QuantizationType.NoneFp8,
            hidden_size=4096,
            intermediate_size=14336,
            num_experts=128,
        )
        expert_ids = torch.arange(64, dtype=torch.int32).reshape(8, 8) % 128
        if packed:
            bf16_one_bits = (
                torch.tensor(1.0, dtype=torch.bfloat16).view(torch.int16).item()
                & 0xFFFF
            )
            topk_ids = (expert_ids << 16) | bf16_one_bits
        else:
            topk_ids = expert_ids

        moe_inputs = MoeRunnerInputs(
            output=torch.empty((8, 4096)),
            routing_logits=None,
            topk_ids=topk_ids,
            expert_weights=None,
            hidden_states=torch.empty((8, 4096)),
            hidden_states_scale=None,
            gemm1_lora_delta=None,
            per_token_scale=None,
        )

        config_a = runner._make_tuning_config(
            moe_inputs, routing_input_mode=routing_input_mode
        )
        config_b = runner._make_tuning_config(
            moe_inputs, routing_input_mode=routing_input_mode
        )

        topk_idx = MoeRunnerInputs.idx("topk_ids")
        init_a = dict(config_a.tensor_initializers)[topk_idx]
        init_b = dict(config_b.tensor_initializers)[topk_idx]

        assert init_a is init_b, (
            "_make_tuning_config returned a different topk_ids initializer object "
            "on each call. It must reuse moe_topk_ids_init(num_experts) so an "
            "equivalent config reuses one initializer object instead of allocating "
            "a fresh closure on every call."
        )
        generated = init_a((16, 8), torch.int32, torch.device("cpu"))
        generated_ids = generated >> 16 if packed else generated
        assert torch.unique(generated_ids).numel() > torch.unique(expert_ids).numel()

        initialized = init_a((8, 8), torch.int32, torch.device("cpu"))
        assert torch.equal(initialized, moe_inputs.topk_ids)
        if packed:
            # Packed routing stores the expert ID in the high 16 bits and a
            # deterministic BF16 routing weight of 1.0 in the low 16 bits.
            assert torch.all((initialized >> 16) < 128)
            assert torch.all((initialized & 0xFFFF) == bf16_one_bits)
        else:
            # Unpacked routing contains plain expert IDs, not packed bitfields.
            assert torch.all((initialized >= 0) & (initialized < 128))
    finally:
        fn.cache_clear()


def test_moe_empty_routing_placeholders_preserve_file_cache_key():
    """Logits-routed placeholders remain bucketed in persisted tactic keys."""
    num_tokens, hidden_size, num_experts = 17, 64, 8
    moe_inputs = MoeRunnerInputs(
        output=torch.empty((num_tokens, hidden_size)),
        routing_logits=torch.empty((num_tokens, num_experts)),
        topk_ids=torch.empty((0,), dtype=torch.int32),
        expert_weights=torch.empty((0,), dtype=torch.bfloat16),
        hidden_states=torch.empty((num_tokens, hidden_size)),
        hidden_states_scale=None,
        gemm1_lora_delta=None,
        per_token_scale=None,
    )
    tuning_config = make_moe_tuning_config(
        moe_inputs,
        num_experts=num_experts,
        hidden_size=hidden_size,
        fp8_quantization_type=Fp8QuantizationType.NoneFp8,
        init_packed_topk_ids=moe_topk_ids_init(num_experts),
    )
    input_shapes = AutoTuner.get()._get_input_sizes(moe_inputs.to_list())

    cache_key = AutoTuner._get_cache_key(
        "test::routed_moe",
        DummyRunner(),
        input_shapes,
        tuning_config,
    )
    legacy_profile = (
        (32, hidden_size),
        (32, num_experts),
        (32,),
        (32,),
        (32, hidden_size),
        (0,),
        (0,),
        (0,),
    )

    assert tuning_config.dynamic_tensor_specs[0].input_idx == (0, 1, 2, 3, 4)
    assert cache_key.nearest_profile == legacy_profile
    assert cache_key.file_key == str(
        ("test::routed_moe", "DummyRunner", legacy_profile, ())
    )


def test_find_nearest_profile_cache_ignores_fresh_closure_initializer(monkeypatch):
    """Initializers do not affect profile selection or its cache key."""
    AutoTuner._find_nearest_profile_cached.cache_clear()
    shapes = ((1024, 4096), (1024, 8))

    def make_fresh_closure():
        def _init(s, dt, dev):
            return None

        return _init

    ref_config = _build_moe_style_tuning_config(make_fresh_closure())
    other_config = _build_moe_style_tuning_config(make_fresh_closure())
    assert ref_config != other_config, "equality should fail on fresh closures"

    AutoTuner._find_nearest_profile(shapes, ref_config)
    cache_before = AutoTuner._find_nearest_profile_cached.cache_info()

    original_eq = TuningConfig.__eq__
    eq_calls = 0

    def counted_eq(self, other):
        nonlocal eq_calls
        eq_calls += 1
        return original_eq(self, other)

    monkeypatch.setattr(TuningConfig, "__eq__", counted_eq)

    N = 1_000
    for _ in range(N):
        config = _build_moe_style_tuning_config(make_fresh_closure())
        AutoTuner._find_nearest_profile(shapes, config)

    cache_after = AutoTuner._find_nearest_profile_cached.cache_info()
    AutoTuner._find_nearest_profile_cached.cache_clear()

    assert cache_after.currsize == cache_before.currsize
    assert cache_after.misses == cache_before.misses
    assert cache_after.hits - cache_before.hits == N
    assert eq_calls == 0


def _call_build_mla_decode_tuning_config(
    enable_dcp: bool = False, has_sparse_mla_top_k_lens: bool = False
):
    """Call _build_mla_decode_tuning_config with fresh (equivalent) tensors.

    runner_names is restricted to trtllm-gen so bucket computation stays
    host-only (no SM count query), letting the test run without a GPU.
    """
    num_pages, page_size, head_dim = 128, 32, 576
    return _build_mla_decode_tuning_config(
        kv_cache=torch.empty((num_pages, page_size, head_dim)),
        block_tables=torch.zeros((8, 64), dtype=torch.int32),
        workspace_buffer=torch.empty(1024, dtype=torch.uint8),
        runner_names=("trtllm-gen",),
        q_len=4,
        num_heads=128,
        kv_lora_rank=512,
        max_seq_len=1024,
        device=torch.device("cpu"),
        has_sparse_mla_top_k_lens=has_sparse_mla_top_k_lens,
        enable_dcp=enable_dcp,
        cp_world=4,
        cp_rank=1,
    )


@pytest.mark.parametrize(
    (
        "enable_dcp",
        "has_sparse_mla_top_k_lens",
        "expected_input_idx",
        "expected_initializer_indices",
        "expected_fifth_value",
    ),
    [
        (False, False, (0, 1, 2, 3), {1, 2}, None),
        (True, False, (0, 1, 2, 3, 4), {1, 2, 4}, 4097),
        (False, True, (0, 1, 2, 3, 4), {1, 2, 4}, 64),
    ],
    ids=("default", "dcp", "sparse-top-k"),
)
def test_mla_decode_tuning_config_is_memoized(
    enable_dcp,
    has_sparse_mla_top_k_lens,
    expected_input_idx,
    expected_initializer_indices,
    expected_fifth_value,
):
    """Equivalent MLA-decode dispatcher calls must reuse one TuningConfig object.

    Memoizing equivalent arguments keeps a single config object and its
    initializer closures alive across dispatcher calls, avoiding a per-call
    rebuild on the decode hot path.
    """
    _mla_decode_tuning_config.cache_clear()
    try:
        config_a = _call_build_mla_decode_tuning_config(
            enable_dcp, has_sparse_mla_top_k_lens
        )
        config_b = _call_build_mla_decode_tuning_config(
            enable_dcp, has_sparse_mla_top_k_lens
        )

        assert config_a is config_b, (
            "_build_mla_decode_tuning_config returned a different TuningConfig "
            "object for equivalent arguments. Equivalent dispatcher calls must "
            "reuse one config object instead of rebuilding it each call."
        )
        assert config_a.dynamic_tensor_specs[0].input_idx == expected_input_idx
        initializers = dict(config_a.tensor_initializers)
        assert set(initializers) == expected_initializer_indices
        if expected_fifth_value is not None:
            fifth_tensor = initializers[4]((8,), torch.int32, torch.device("cpu"))
            torch.testing.assert_close(
                fifth_tensor,
                torch.full((8,), expected_fifth_value, dtype=torch.int32),
            )
    finally:
        _mla_decode_tuning_config.cache_clear()


def test_find_nearest_profile_cache_dedups_mla_decode_config():
    """Regression test: rebuilt MLA-decode configs must collapse to a single
    _find_nearest_profile cache entry.
    """
    AutoTuner._find_nearest_profile_cached.cache_clear()
    _mla_decode_tuning_config.cache_clear()
    try:
        # [query, block_tables, seq_lens, out] as passed by the MLA dispatcher.
        shapes = ((8, 4, 128, 576), (8, 64), (8,), (8, 4, 128, 512))

        AutoTuner._find_nearest_profile(shapes, _call_build_mla_decode_tuning_config())
        cache_before = AutoTuner._find_nearest_profile_cached.cache_info().currsize

        N = 1_000
        for _ in range(N):
            AutoTuner._find_nearest_profile(
                shapes, _call_build_mla_decode_tuning_config()
            )

        cache_growth = (
            AutoTuner._find_nearest_profile_cached.cache_info().currsize - cache_before
        )

        assert cache_growth == 0, (
            f"Cache grew by {cache_growth} entries across {N} rebuilds of an "
            "equivalent MLA-decode tuning config with a fixed shape."
        )
    finally:
        AutoTuner._find_nearest_profile_cached.cache_clear()
        _mla_decode_tuning_config.cache_clear()


def _cute_dsl_runner_cache_extras(backend_type, max_seq_len: int, workspace_bytes: int):
    runner = object.__new__(backend_type)
    runner._is_planned = False
    runner.kv_cache = torch.empty((1, 32, 576), dtype=torch.bfloat16)
    runner._float_workspace_buffer = torch.empty(workspace_bytes, dtype=torch.uint8)
    runner.qk_nope_head_dim = 512
    runner.kv_lora_rank = 512
    runner.qk_rope_head_dim = 64
    runner.page_size = 32
    runner.max_seq_len = max_seq_len
    runner.is_var_seq = True
    runner.uses_shared_paged_kv_idx = True
    runner.enable_pdl = False
    runner.sinks = None
    runner.cute_dsl_impl = "auto"
    runner.enable_dcp = False
    runner.cp_world = 1

    query = torch.empty((1, 1, 128, 576), dtype=torch.bfloat16)
    out = torch.empty((1, 1, 128, 512), dtype=torch.bfloat16)
    return runner.get_cache_key_extras([query, None, None, out])


@pytest.mark.parametrize(
    "backend_type,other_seq_len",
    [
        (_BatchMLAPagedAttentionCuteDslMonolithicBackend, 385),
        (_BatchMLAPagedAttentionCuteDslModularBackend, 513),
    ],
)
def test_cute_dsl_runner_cache_tracks_split_workspace_geometry(
    backend_type, other_seq_len
):
    """Cache hits must not bypass sequence- or capacity-dependent validity."""
    key_257 = _cute_dsl_runner_cache_extras(backend_type, 257, 1_000_000)
    key_other = _cute_dsl_runner_cache_extras(backend_type, other_seq_len, 1_000_000)
    assert key_257 != key_other

    key_small_workspace = _cute_dsl_runner_cache_extras(backend_type, 257, 800_000)
    assert key_257 != key_small_workspace
