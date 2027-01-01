"""Exercise CUTLASS route sampling without loading a CUDA module."""

from contextlib import nullcontext
from unittest.mock import MagicMock

import pytest
import torch

from flashinfer.fused_moe import CUTLASS_TUNE_ROUTE_SAMPLES, core

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def profile(monkeypatch):
    native = MagicMock()
    build = MagicMock()
    build.return_value.build_and_load.return_value.init.return_value = native
    monkeypatch.setattr(core, "gen_cutlass_fused_moe_sm90_module", build)
    module = core.get_cutlass_fused_moe_module.__wrapped__("90")
    monkeypatch.setattr(core, "get_cutlass_fused_moe_module", lambda arch: module)
    monkeypatch.setattr(core, "get_compute_capability", lambda device: (9, 0))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())

    keys = []
    tuner = core.AutoTuner()

    def choose(op, runners, config, inputs, **kwargs):
        runner = runners[0]
        keys.append(
            tuner._get_cache_key(
                op,
                runner,
                tuner._get_input_sizes(inputs),
                config,
                runner.get_cache_key_extras(inputs),
            )
        )
        rows = max(config.dynamic_tensor_specs[0].gen_tuning_buckets)
        bucket = [inputs[0].new_empty(rows, inputs[0].shape[1]), *inputs[1:]]
        runner(bucket, do_preparation=True, **kwargs)
        runner(bucket, tactic=0, **kwargs)
        return runner, 0

    monkeypatch.setattr(tuner, "choose_one", choose)
    monkeypatch.setattr(core.AutoTuner, "_instance", tuner)
    selected = torch.tensor([[0, 1]] * 4, dtype=torch.int32)

    def call(routes=None, rows=4, **kwargs):
        return core.cutlass_fused_moe(
            torch.ones(4, 16),
            selected,
            torch.ones(4, 2) / 2,
            torch.empty(2, 32, 16),
            torch.empty(2, 16, 16),
            torch.float32,
            quant_scales=None,
            ep_size=2,
            ep_rank=1,
            enable_pdl=False,
            tune_max_num_tokens=rows,
            tune_expert_routes=routes,
            **kwargs,
        )

    return call, native, keys, selected


def _routes(rows):
    # Global IDs on the second EP rank, distinct from the actual forward routes.
    return torch.tensor([2, 3], dtype=torch.int32).repeat(
        CUTLASS_TUNE_ROUTE_SAMPLES, rows, 1
    )


def test_routes_only_reach_preparation(profile):
    call, native, keys, selected = profile
    routes = _routes(5)
    routes[:, 4] = -1  # The unused suffix is never profiled.
    call(routes)
    calls = native.run_gemm_profile.call_args_list
    assert len(calls) == 4
    for prep, timed in (calls[:2], calls[2:]):
        assert prep.args[-1] is routes
        assert timed.args[-1] is None
    assert native.run_moe.call_args.args[2] is selected

    # Returning to a cached, smaller token limit must restore its own buckets.
    call(_routes(8), rows=8)
    call(_routes(4))
    call()
    assert keys[:2] == keys[4:6] == keys[6:8]
    assert all(c.args[-1] is None for c in calls[-4:])


@pytest.mark.parametrize("bad_id", [-1, 2, 4])
def test_invalid_profile_ids(profile, bad_id):
    call, native, _, _ = profile
    routes = _routes(4)
    routes[-1, -1, 1] = bad_id
    with pytest.raises(ValueError, match="distinct expert IDs"):
        call(routes)
    native.run_gemm_profile.assert_not_called()


def test_route_contract(profile):
    call, native, _, _ = profile
    routes = _routes(4)
    for bad in (
        routes[0],
        routes[:-1],
        routes[:, :, :1].contiguous(),
        routes.long(),
        routes.to("meta"),
        _routes(8)[:, ::2],
        _routes(3),
    ):
        with pytest.raises(ValueError, match="tune_expert_routes"):
            call(bad)
    for options in (
        dict(backend="cake"),
        dict(min_latency_mode=True),
        dict(use_deepseek_fp8_block_scale=True),
        dict(profile_ids=[-1, -1]),
    ):
        with pytest.raises(ValueError, match="tune_expert_routes"):
            call(routes, **options)
    native.run_gemm_profile.assert_not_called()
