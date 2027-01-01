"""Unit tests for the cuDNN bad-engine table of the grouped GEMM (no GPU needed)."""

import pytest

from flashinfer.grouped_mm.cudnn import core

GRAPH = "moe_block_scale_mxfp8"


def _bad(cc, version, env=None, graph=GRAPH):
    return core._bad_engines_for(graph, cc, version, env)


@pytest.fixture
def table(monkeypatch):
    """Return a function that replaces ``_BAD_CUDNN_ENGINES`` for this test."""

    def set_entries(*entries):
        monkeypatch.setattr(core, "_BAD_CUDNN_ENGINES", tuple(entries))

    return set_entries


def _entry(**kw):
    fields = dict(
        graph=GRAPH,
        engine="eng0",
        sm_majors=(10,),
        cudnn_first_bad=92600,
        cudnn_first_fixed=None,
        issue="https://example.invalid/1",
    )
    fields.update(kw)
    return core._BadCudnnEngine(**fields)


class TestBadEngineTable:
    def test_entries_are_well_formed(self):
        for entry in core._BAD_CUDNN_ENGINES:
            assert entry.graph in ("moe_block_scale_mxfp8", "moe_block_scale_fp4")
            assert entry.engine and entry.sm_majors
            assert entry.issue.startswith("https://")
            if entry.cudnn_first_fixed is not None:
                assert entry.cudnn_first_bad < entry.cudnn_first_fixed

    def test_cudnn_frontend_2081_entry(self):
        """The cudnn-frontend#2081 entry: compute capability 10.x, cuDNN >= _CUDNN_MOE_MIN_VERSION, MXFP8."""
        for cc in [(10, 0), (10, 3), (10, 7)]:
            first = core._CUDNN_MOE_MIN_VERSION
            # the measured releases at or above the entry's floor, which main sets
            measured = [92400, 92600, 92700, 92801, 92900]
            for version in [first] + [v for v in measured if v >= first] + [100000]:
                assert _bad(cc, version) == ("eng0",), (cc, version)
        assert _bad((10, 0), core._CUDNN_MOE_MIN_VERSION - 1) == ()
        for cc in [(9, 0), (11, 0), (12, 0), (12, 1)]:
            assert _bad(cc, 92700) == (), cc
        assert _bad((10, 0), 92700, graph="moe_block_scale_fp4") == ()


class TestBadEngineRange:
    def test_closed_open_cudnn_range(self, table):
        table(_entry(cudnn_first_bad=92600, cudnn_first_fixed=92900))
        assert _bad((10, 0), 92599) == ()
        assert _bad((10, 0), 92600) == ("eng0",)
        assert _bad((10, 0), 92899) == ("eng0",)
        assert _bad((10, 0), 92900) == ()  # the fixed release
        assert _bad((10, 0), 93000) == ()

    def test_open_upper_bound(self, table):
        table(_entry(cudnn_first_fixed=None))
        assert _bad((10, 0), 999999) == ("eng0",)

    def test_several_entries(self, table):
        table(
            _entry(cudnn_first_bad=92600, cudnn_first_fixed=92800),
            _entry(cudnn_first_bad=93000),  # same engine broken again later
            _entry(engine="eng7", sm_majors=(12,), cudnn_first_bad=92200),
            _entry(engine="eng3", graph="moe_block_scale_fp4"),
        )
        assert _bad((10, 0), 92700) == ("eng0",)
        assert _bad((10, 0), 92900) == ()
        assert _bad((10, 0), 93000) == ("eng0",)
        assert _bad((12, 0), 92300) == ("eng7",)
        assert _bad((10, 0), 92700, graph="moe_block_scale_fp4") == ("eng3",)

    def test_engine_listed_once(self, table):
        table(_entry(), _entry(cudnn_first_bad=92000))
        assert _bad((10, 0), 92700) == ("eng0",)


class TestOverride:
    @pytest.mark.parametrize("env", [None, "", "auto", "yes", "2"])
    def test_unset_or_unknown_applies_the_table(self, env):
        assert _bad((10, 0), 92700, env=env) == ("eng0",)
        assert _bad((12, 0), 92700, env=env) == ()

    def test_zero_excludes_nothing(self):
        assert _bad((10, 0), 92700, env="0") == ()

    def test_one_excludes_listed_engines_everywhere(self):
        assert _bad((12, 0), 92200, env="1") == ("eng0",)
        assert _bad((9, 0), 1, env="1") == ("eng0",)
        # but only engines listed for this graph
        assert _bad((10, 0), 92700, env="1", graph="moe_block_scale_fp4") == ()


class TestExecutablePlanIndices:
    NAMES = ["eng0_k24=0", "eng9_k24=132", "eng9_k24=0", "eng9", "eng0", "eng9_k24=12"]

    def test_nothing_excluded(self):
        assert core._executable_plan_indices(self.NAMES, ()) == tuple(range(6))

    def test_eng0_excluded(self):
        # the eng0 plans at indices 0 and 4 are dropped; eng9_k24=0 is kept
        assert core._executable_plan_indices(self.NAMES, ("eng0",)) == (1, 2, 3, 5)

    def test_knob_value_zero_is_not_engine_zero(self):
        assert "eng0" not in "eng9_k24=0"
        assert core._executable_plan_indices(["eng9_k24=0"], ("eng0",)) == (0,)

    def test_matches_like_the_frontend(self):
        """As in the frontend's deselect_engines, a name containing the engine is excluded."""
        names = ["eng0", "eng01_k1=2", "xeng0", "eng10"]
        kept = core._executable_plan_indices(names, ("eng0",))
        assert kept == (3,)
        assert kept == tuple(
            i for i, n in enumerate(names) if not any(e in n for e in ("eng0",))
        )

    def test_all_excluded(self):
        assert core._executable_plan_indices(["eng0", "eng0_k24=0"], ("eng0",)) == ()


class TestOverrideSetting:
    @pytest.mark.parametrize(
        "env, want",
        [
            (None, None),
            ("", None),
            ("0", "0"),
            (" 1 ", "1"),
            ("yes", None),
            ("2", None),
        ],
    )
    def test_effective_setting(self, monkeypatch, env, want):
        if env is None:
            monkeypatch.delenv(core._CUDNN_BAD_ENGINES_ENV, raising=False)
        else:
            monkeypatch.setenv(core._CUDNN_BAD_ENGINES_ENV, env)
        assert core._bad_engines_override() == want

    def test_runner_cache_key_is_the_left_out_engines(self, monkeypatch):
        """The block-scale runners' tactic cache key holds the engines left out of
        their graph. Settings that leave out the same engines share tuned tactics
        (FP4, which the table does not list); settings that differ do not. With
        nothing left out the key adds nothing, as before the exclusion existed."""
        from types import SimpleNamespace

        import torch

        from flashinfer.fused_moe.runners import (
            CudnnGroupedGemmMxfp8Runner,
            _CudnnGroupedGemmBlockScaleRunnerBase as Runner,
            _GroupedGemmStageRunner,
        )

        monkeypatch.setattr(
            core,
            "cudnn",
            # a release the entry covers, whatever floor main sets
            SimpleNamespace(
                backend_version=lambda: max(core._CUDNN_MOE_MIN_VERSION, 92801)
            ),
            raising=False,
        )
        monkeypatch.setattr(core, "get_compute_capability", lambda device: (10, 0))
        device = torch.device("cuda", 0)
        on_cudnn = lambda: True  # noqa: E731
        mxfp8 = SimpleNamespace(
            device=device, _x_dtype=torch.float8_e4m3fn, _runs_cudnn=on_cudnn
        )
        fp4 = SimpleNamespace(device=device, _x_dtype=torch.uint8, _runs_cudnn=on_cudnn)
        # The two key sites: the runner's tactic key and its stage runners' key.
        runner = CudnnGroupedGemmMxfp8Runner.__new__(CudnnGroupedGemmMxfp8Runner)
        runner.device, runner._x_dtype = device, torch.float8_e4m3fn
        runner._device_arch = 100
        runner._cache_key_extras = lambda: ()
        stage = _GroupedGemmStageRunner(runner, 1)
        keys, sites = {}, {}
        for env in ("0", "1", None):
            if env is None:
                monkeypatch.delenv(core._CUDNN_BAD_ENGINES_ENV, raising=False)
            else:
                monkeypatch.setenv(core._CUDNN_BAD_ENGINES_ENV, env)
            keys[env] = (Runner._plan_list_key(mxfp8), Runner._plan_list_key(fp4))
            sites[env] = (
                runner.get_cache_key_extras([]),
                stage.get_cache_key_extras([]),
            )
        assert keys["0"] == ((), ())
        assert keys["1"] == ((("eng0",),), ())
        assert keys[None] == keys["1"]
        assert sites["0"] == ((), ("stage", 1))
        assert sites["1"] == ((("eng0",),), (("eng0",), "stage", 1))
        assert sites[None] == sites["1"]

    @pytest.mark.parametrize("arch", [80, 89])
    def test_sm8x_runner_key_needs_no_cudnn(self, monkeypatch, arch):
        """SM8x runs the block-scale MoE GEMMs without cuDNN, so its tactic keys hold
        no left-out engines and do not need the cuDNN frontend."""
        import torch

        from flashinfer.fused_moe.runners import (
            CudnnGroupedGemmMxfp8Runner,
            CudnnGroupedGemmNvfp4Runner,
            _GroupedGemmStageRunner,
        )

        monkeypatch.delattr(core, "cudnn", raising=False)  # frontend not installed
        monkeypatch.setattr(
            core, "get_compute_capability", lambda device: divmod(arch, 10)
        )
        monkeypatch.setenv(core._CUDNN_BAD_ENGINES_ENV, "1")
        for cls, x_dtype in (
            (CudnnGroupedGemmMxfp8Runner, torch.float8_e4m3fn),
            (CudnnGroupedGemmNvfp4Runner, torch.uint8),
        ):
            runner = cls.__new__(cls)
            runner.device, runner._x_dtype = torch.device("cuda", 0), x_dtype
            runner._device_arch = arch
            runner._cache_key_extras = lambda: ()
            try:
                keys = (
                    runner.get_cache_key_extras([]),
                    _GroupedGemmStageRunner(runner, 2).get_cache_key_extras([]),
                )
            except Exception as err:  # e.g. NameError: no cuDNN frontend to ask
                pytest.fail(f"{cls.__name__} on SM{arch}: the key needs cuDNN: {err!r}")
            assert keys == ((), ("stage", 2))


def test_tactics_number_only_the_executable_plans(monkeypatch):
    """The block-scale graph builder leaves the excluded engines out of the heuristic
    choice and numbers the tactics over the remaining plans. Tactic i runs plan
    plan_indices[i], and the tactic count is len(plan_indices)."""
    from unittest import mock

    names = ["eng0_k24=0", "eng9_k24=0", "eng0", "eng9"]
    fake_cudnn = mock.MagicMock()
    fake_cudnn.backend_version.return_value = 92800
    graph = fake_cudnn.pygraph.return_value
    graph.get_execution_plan_count.return_value = len(names)
    graph.get_plan_name_at_index.side_effect = names.__getitem__
    monkeypatch.setattr(core, "cudnn", fake_cudnn, raising=False)
    # no device here, so no CUDA graph can be capturing
    monkeypatch.setattr(
        core, "_check_cudnn_plan_build_not_capturing", lambda what: None
    )

    build = core._build_cudnn_moe_block_scale_grouped_gemm_graph.__wrapped__
    dims = (1, 1, 1)
    _, _, plan_indices = build(
        *([None] + [dims, dims, None] * 4 + [dims, dims, None, None]),
        block_size=32,
        policy=fake_cudnn.build_plan_policy.ALL,
        excluded_engines=("eng0",),
    )

    assert plan_indices == (1, 3)
    graph.deselect_engines.assert_called_once_with(["eng0"])


def test_capture_lookup_finds_the_eager_winner_of_its_pool(monkeypatch):
    """Inside a CUDA-graph capture the MoE layer looks a bucket up under the
    reduced pool it would select from. With a cuDNN runner that leaves engines
    out, that lookup finds the winner an eager call of the same pool cached,
    keyed on that pool's runners."""
    from collections import OrderedDict
    from types import SimpleNamespace

    import torch

    from flashinfer.fused_moe import (
        ExpertConfig,
        MoEConfig,
        MoELayer,
        QuantConfig,
        QuantFormat,
        RoutingConfig,
        RoutingInputMode,
    )
    from flashinfer.fused_moe import layer as layer_module
    from flashinfer.autotuner import AutoTuner

    capturing = [False]

    def runner(name, plan_key=(), eager_only=False):
        stub = SimpleNamespace(
            backend_key=name,
            supported_routing_modes=(RoutingInputMode.FromLogits,),
            # the specialized runner takes part only in the capture call
            accepts=lambda act, weights: not eager_only or capturing[0],
            pack_inputs=lambda act, weights: [name],
            launch_kwargs_for=lambda inputs: {},
            tuning_config_for=lambda inputs: None,
            forward=lambda inputs, tactic=-1, **kwargs: name,
            _plan_list_key=lambda: plan_key,
        )
        if eager_only:
            stub.capture_requires_eager_selection = True
        return stub

    special = runner("specialized", eager_only=True)
    cudnn_runner = runner("cudnn", plan_key=(("eng0",),))
    plain = runner("plain")
    layer = MoELayer.__new__(MoELayer)
    layer.config = MoEConfig(
        routing=RoutingConfig(num_experts=24, top_k=3),
        quant=QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
        experts=ExpertConfig(intermediate_size=384),
    )
    layer.runners = [special, cudnn_runner, plain]
    layer._tuning_runner_ids = [0, 1, 2]
    layer._last_winner_backend = None
    # A tuner that returns the fallback tactic, as the stub in main's CPU MoE
    # layer tests does.
    layer.tuner = AutoTuner()

    def choose_one(custom_op, runners, tuning_config, inputs, **kwargs):
        return runners[0], -1

    def search_cache(custom_op, runners, input_shapes, tuning_config, inputs=None):
        return False, 0, -1, None

    layer.tuner.choose_one = choose_one
    layer.tuner.search_cache = search_cache
    act = SimpleNamespace(
        routing_input_mode=RoutingInputMode.FromLogits,
        num_tokens=6,
        hidden_states_q=torch.empty(6, 128),
    )
    layer._winners = OrderedDict()
    # The eager call times (cudnn, plain); plain is faster here.
    cost = {"cudnn": 2.0, "plain": 1.0}
    timed = []

    def bench(fn, **kwargs):
        assert not capturing[0], "a candidate was timed inside a CUDA-graph capture"
        name = fn.__defaults__[0].backend_key
        timed.append(name)
        return [cost[name]]

    monkeypatch.setattr("flashinfer.testing.utils.bench_gpu_time", bench)
    monkeypatch.setattr(
        layer_module, "_stream_capturing", lambda device=None: capturing[0]
    )
    assert layer(act, None) == "plain"
    eager_keys = list(layer._winners)
    capturing[0] = True
    # The capture call (specialized admitted, then left out of the pool) finds
    # the eager winner of (cudnn, plain): nothing is timed or added.
    assert layer(act, None) == "plain"
    assert list(layer._winners) == eager_keys and timed == ["cudnn", "plain"]
