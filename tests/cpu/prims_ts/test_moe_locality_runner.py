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

import contextlib
from types import SimpleNamespace

import pytest
import torch

from flashinfer.fused_moe.shared.inputs import MoeRunnerInputs
from flashinfer.prims_ts.batched_gemm.batched_gemm_run import _compile_arg_tuple
from flashinfer.prims_ts.batched_gemm.config_types import LocalitySplit
from flashinfer.prims_ts.moe import config_mapper
from flashinfer.prims_ts.moe.config_mapper import (
    PrimsTsConfigSpec,
    PrimsTsGemmPair,
    PrimsTsMoeGemmConfig,
    _with_pdl_pair,
    with_locality_overrides,
)
from flashinfer.prims_ts.moe.partition import MoeLocalizedKernelResources
from flashinfer.prims_ts.moe.runner import (
    PrimsTsMxfp4Mxfp8MoERunner,
    PrimsTsPartitionedMxfp4Mxfp8MoERunner,
    _PartitionedPrimsTsRunnerMixin,
    _PrimsTsMoERunnerMixin,
    _locality_counter_views,
    _partition_stream_topology,
)


def _pair(**kwargs) -> PrimsTsGemmPair:
    gemm = PrimsTsMoeGemmConfig(
        cfg=PrimsTsConfigSpec(
            kwargs={
                "locality_split": 0,
                "use_clc_fast_drain": 1,
                "use_work_throttle": 0,
                **kwargs,
            }
        ),
        prims_ts_gemm_config_index=3,
    )
    return PrimsTsGemmPair(tile_n=16, moe_config_index=2, fc1=gemm, fc2=gemm)


@pytest.mark.cpu_only
def test_locality_tactic_overrides_split_only_tp_n_tp_k_fc2():
    nn = with_locality_overrides(_pair(), split_fc2_activations=False)
    nk = with_locality_overrides(_pair(), split_fc2_activations=True)

    assert nn.fc1.cfg.kwargs["locality_split"] == 1
    assert nn.fc2.cfg.kwargs["locality_split"] == 1
    assert nk.fc1.cfg.kwargs["locality_split"] == 1
    assert nk.fc2.cfg.kwargs["locality_split"] == 2
    assert nk.fc1.cfg.kwargs["use_clc_fast_drain"] == 0
    assert nk.fc2.cfg.kwargs["use_clc_fast_drain"] == 0


@pytest.mark.cpu_only
def test_locality_overrides_preserve_unthrottled_split_tma_pipeline():
    pair = with_locality_overrides(
        _pair(dense_split_tma_pipeline=1), split_fc2_activations=False
    )
    for gemm in (pair.fc1, pair.fc2):
        assert gemm.cfg.kwargs["dense_split_tma_pipeline"] == 1
        assert gemm.cfg.kwargs["use_work_throttle"] == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize("split_fc2_activations", [False, True], ids=["tp-n", "tp-k"])
def test_localized_pdl_pair_preserves_fc1_entry_wait_contract(split_fc2_activations):
    pair = _with_pdl_pair(_pair(use_early_exit=1), enable_pdl=True)
    localized = with_locality_overrides(
        pair, split_fc2_activations=split_fc2_activations
    )

    fc1 = localized.fc1.cfg.kwargs
    assert fc1["use_pdl"] == 1
    assert fc1["use_early_exit"] == 1
    assert fc1["skip_early_exit_pdl"] == 0
    assert localized.fc2.cfg.kwargs["skip_early_exit_pdl"] == 1


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "use_early_exit,skip_early_exit_pdl",
    [(1, 1), (0, 0)],
    ids=["skips-entry-wait", "no-early-exit"],
)
def test_localized_fc1_rejects_missing_pdl_entry_wait(
    use_early_exit, skip_early_exit_pdl
):
    pdl = dict(
        use_pdl=1,
        use_early_exit=use_early_exit,
        skip_early_exit_pdl=skip_early_exit_pdl,
    )
    error = "localized FC1 requires a kernel-entry wait when PDL is enabled"
    with pytest.raises(ValueError, match=error):
        with_locality_overrides(_pair(**pdl), split_fc2_activations=False)

    # Bypass the mapper to test the guard on the final launch config.
    runner = _FilterRunner((("single_kernel", 198, 2),))
    localized = dict(
        uses_locality_split=True, locality_split=int(LocalitySplit.WEIGHTS_OUTPUT)
    )
    with pytest.raises(ValueError, match=error):
        runner._launch_localized_gemm_pair(
            partition=None,
            fc1_ios=[{"cfg": SimpleNamespace(**localized, **pdl)}],
            fc2_ios=[{"cfg": SimpleNamespace(**localized)}],
            fc1_label="fc1",
            fc2_label="fc2",
            caller_stream=None,
            gemm2_output=None,
            second_gemm2_output=None,
            compile_only=False,
        )


@pytest.mark.cpu_only
def test_localized_moe_catalog_pairs_keep_fc1_entry_pdl_wait():
    from flashinfer.prims_ts.batched_gemm.batched_gemm_kernel import (
        _pdl_wait_completed_before_tasks,
    )

    # DeepSeek FP8 does not support partitioning. Pick pairs by scheduler
    # properties so the test doesn't depend on tactic indices or menu order.
    dtypes = (
        "bf16",
        "nvfp4",
        "fp8_per_tensor",
        "mxfp4_mxfp8",
        "mxfp4_bf16",
        "mxfp8_mxfp8",
    )
    shape = dict(num_tokens=64, top_k=8, num_local_experts=32, num_experts=32)
    tested = 0
    for sm_arch in (100, 107):
        for dtype in dtypes:
            valid_tactics = getattr(
                config_mapper, f"valid_prims_ts_{dtype}_moe_tactics"
            )
            map_tactic = getattr(config_mapper, f"map_trtllm_{dtype}_moe_tactic")
            options = dict(sm_arch=sm_arch, enable_pdl=True, **shape)
            geometry_eligible = False
            sampled = 0
            for tactic in valid_tactics(**options):
                pair = map_tactic(tactic, **options)
                cfgs = (pair.fc1.cfg.build(), pair.fc2.cfg.build())
                if not all(
                    cfg.is_persistent
                    and not cfg.is_static_persistent
                    and cfg.is_swap_ab
                    and cfg.fallback_cluster_shape is None
                    for cfg in cfgs
                ):
                    continue
                geometry_eligible = True
                if not all(cfg.use_pdl for cfg in cfgs):
                    continue
                for split_fc2_activations in (False, True):
                    localized = with_locality_overrides(
                        pair, split_fc2_activations=split_fc2_activations
                    )
                    case = (dtype, sm_arch, tactic, split_fc2_activations)
                    fc1 = localized.fc1.cfg.kwargs
                    assert fc1["use_pdl"] == 1, case
                    assert fc1["use_early_exit"] == 1, case
                    assert fc1["skip_early_exit_pdl"] == 0, case
                    assert _pdl_wait_completed_before_tasks(
                        localized.fc1.cfg.build()
                    ), case
                sampled += 1
                if sampled == 4:
                    break
            assert not geometry_eligible or sampled, (dtype, sm_arch)
            tested += sampled
    assert tested, "no PDL-enabled, locality-eligible tactic pairs were exercised"


@pytest.mark.cpu_only
def test_single_kernel_topology_uses_device_sm_count(monkeypatch):
    device = torch.device("cuda:1")
    pools = SimpleNamespace(device=device, domain_count=2, empty=lambda *_: object())
    monkeypatch.setattr(
        "flashinfer.prims_ts.batched_gemm.locality_requirements."
        "locality_domain_register_unsupported_reason",
        lambda _: None,
    )
    monkeypatch.setattr(
        "flashinfer.locality_domain.get_locality_domain_pools", lambda _: pools
    )

    def device_properties(indexed_device):
        assert indexed_device == device
        return SimpleNamespace(multi_processor_count=212)

    monkeypatch.setattr(torch.cuda, "get_device_properties", device_properties)
    resources = MoeLocalizedKernelResources("cuda:1")
    assert _partition_stream_topology(resources) == (("single_kernel", 212, 2),)


@pytest.mark.cpu_only
def test_routing_receives_locality_counter_buffers_only_for_localized_handle():
    runner = object.__new__(_FilterRunner)
    resources = object.__new__(MoeLocalizedKernelResources)
    resources.counters = (torch.empty(64), torch.empty(64))

    assert (
        runner._routing_locality_counters({"partition_resources": resources})
        == resources.counters
    )
    assert runner._routing_locality_counters({}) == (None, None)
    assert runner._routing_locality_counters({"partition_resources": None}) == (
        None,
        None,
    )
    multi_stream = SimpleNamespace(counters=resources.counters)
    assert runner._routing_locality_counters({"partition_resources": multi_stream}) == (
        None,
        None,
    )


@pytest.mark.cpu_only
def test_locality_counter_views_use_separate_fc1_and_fc2_lines():
    resources = object.__new__(MoeLocalizedKernelResources)
    resources.counters = (
        torch.empty(64, dtype=torch.int32),
        torch.empty(64, dtype=torch.int32),
    )

    fc1 = _locality_counter_views(resources, 0)
    fc2 = _locality_counter_views(resources, 32)

    for side in range(2):
        assert fc1[side].data_ptr() == resources.counters[side].data_ptr()
        assert fc2[side].data_ptr() - fc1[side].data_ptr() == 128


@pytest.mark.cpu_only
def test_non_locality_compile_args_leave_side1_and_counters_absent():
    marker = object()
    io = {
        name: marker
        for name in (
            "a_dp",
            "b_dp",
            "sfa_dp",
            "sfb_dp",
            "c0_dp",
            "sf_c_dp",
            "tile_idx_dp",
            "route_map_dp",
            "mn_limit_dp",
            "num_non_exiting_ctas_dp",
            "act_dp",
            "per_token_sf_a_dp",
            "per_token_sf_b_dp",
            "bias_dp",
            "scale_c_dp",
            "scale_gate_dp",
            "gemm1_alpha_dp",
            "gemm1_beta_dp",
            "gemm1_clamp_limit_dp",
        )
    }
    io.update(
        shape=(1, 2, 3, 4, 5),
        launch_early_exit_max_token_ctas=1,
        cfg=SimpleNamespace(
            is_swap_ab=False,
            has_gated_epilogue=False,
            fused_finalize_top_k=0,
            is_rubin=False,
        ),
    )

    args = _compile_arg_tuple(io, marker)

    assert args[29:35] == (None,) * 6
    assert args[35] == 0
    assert args[36:38] == (None, None)


class _FilterRunner(_PartitionedPrimsTsRunnerMixin, _PrimsTsMoERunnerMixin):
    def __init__(self, topology):
        self._partition_strategy = "tp_n_tp_n"
        self._partition_topology = topology
        self._localized = bool(topology and topology[0][0] == "single_kernel")
        self._cache_key_static_extras = ()
        self.intermediate_size = 256
        self.hidden_size = 512

    def _validate_partition_mode(self):
        return None

    def _check_cga_tactic(self, _fc1, _fc2):
        return None

    def _check_partition_tactic(self, _fc1, _fc2):
        return None

    def _map_tactic(self, tactic, _moe_inputs, kwargs=None):
        del kwargs
        cfg = SimpleNamespace(
            is_persistent=tactic == "persistent",
            fallback_cluster_shape=None,
        )
        spec = SimpleNamespace(build=lambda: cfg)
        gemm = SimpleNamespace(cfg=spec)
        return SimpleNamespace(fc1=gemm, fc2=gemm)


@pytest.mark.cpu_only
def test_geometry_filter_cache_separates_stream_and_single_kernel_topologies():
    _PrimsTsMoERunnerMixin._geometry_tactics_cache.clear()
    inputs = [torch.empty(1) for _ in range(8)]
    localized = _FilterRunner((("single_kernel", 198, 2),))
    streams = _FilterRunner((("green", 99, 0, 0, 0),))

    assert localized._filter_partition_geometry_tactics(
        ["static", "persistent"], inputs, ("same-shape",)
    ) == ["persistent"]
    assert streams._filter_partition_geometry_tactics(
        ["static", "persistent"], inputs, ("same-shape",)
    ) == ["static", "persistent"]


@pytest.mark.cpu_only
def test_explicit_static_tactic_is_rejected():
    runner = _FilterRunner((("single_kernel", 198, 2),))
    static_cfg = SimpleNamespace(
        is_persistent=False,
        fallback_cluster_shape=None,
    )

    with pytest.raises(ValueError, match="requires persistent tactics"):
        runner._check_localized_tactic(static_cfg, static_cfg)


@pytest.mark.cpu_only
def test_partition_resource_type_must_match_runner_topology():
    runner = _FilterRunner((("single_kernel", 198, 2),))
    runner._partition_shards = lambda _kwargs: (object(), (), (), None, None)

    with pytest.raises(ValueError, match="does not match"):
        runner._run_partitioned(
            builder=None,
            fc1_cfg=None,
            fc2_cfg=None,
            common_io_kwargs={},
            fc1_label="fc1",
            fc2_label="fc2",
            gemm1_output=None,
            gemm2_output=None,
            output=None,
            expert_weights=None,
            expanded_idx_to_permuted_idx=None,
            total_num_padded_tokens=None,
            num_tokens=0,
            kwargs={},
        )


@pytest.mark.cpu_only
def test_partitioned_mxfp4_mxfp8_precompile_runs_under_launch_guard(monkeypatch):
    runner = object.__new__(PrimsTsPartitionedMxfp4Mxfp8MoERunner)
    runner._partition_strategy = "tp_n_tp_k"
    runner._localized = True
    resources = object.__new__(MoeLocalizedKernelResources)
    guard = []

    @contextlib.contextmanager
    def launch_guard(stream):
        guard.append("enter")
        yield
        guard.append("exit")

    resources.launch_guard = launch_guard
    calls = []

    def forward(self, inputs, tactic=-1, **kwargs):
        calls.append((tactic, kwargs.get("_prims_ts_compile_only"), list(guard)))

    monkeypatch.setattr(PrimsTsMxfp4Mxfp8MoERunner, "forward", forward)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args, **kwargs: None)
    inputs = [torch.empty(1)] * len(MoeRunnerInputs._FIELDS)

    assert runner.precompile_tactics(
        inputs, [[1, 2]], None, partition_resources=resources
    )
    assert calls == [([1, 2], True, ["enter"])]
    assert guard == ["enter", "exit"]
