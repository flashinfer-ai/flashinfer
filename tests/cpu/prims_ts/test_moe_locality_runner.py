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
    _check_localized_side_ios,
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


def _make_locality_cfg(**overrides):
    from flashinfer.prims_ts.batched_gemm.batched_gemm_config import (
        BatchMode,
        TileScheduler,
        make_config,
    )

    values = dict(
        batch_mode=int(BatchMode.BATCH_N),
        tile_scheduler=int(TileScheduler.PERSISTENT),
        use_early_exit=1,
        use_clc_fast_drain=0,
        locality_split=int(LocalitySplit.WEIGHTS_OUTPUT),
    )
    values.update(overrides)
    return make_config(**values)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "use_early_exit,skip_early_exit_pdl",
    [(1, 1), (0, 0), (None, 0)],
    ids=["skips-entry-wait", "no-early-exit", "omitted-early-exit"],
)
def test_localized_fc1_rejects_missing_pdl_entry_wait(
    use_early_exit, skip_early_exit_pdl
):
    from flashinfer.prims_ts.batched_gemm.batched_gemm_config import (
        BatchMode,
        TileScheduler,
    )

    pdl = dict(use_pdl=1, skip_early_exit_pdl=skip_early_exit_pdl)
    if use_early_exit is not None:
        pdl["use_early_exit"] = use_early_exit

    error = "localized FC1 requires a kernel-entry wait when PDL is enabled"
    runner = _FilterRunner((("single_kernel", 198, 2),))
    base = dict(
        batch_mode=int(BatchMode.BATCH_N),
        tile_scheduler=int(TileScheduler.PERSISTENT),
    )
    localized_pair = with_locality_overrides(
        _pair(**base, **pdl), split_fc2_activations=False
    )
    fc1_cfg = localized_pair.fc1.cfg.build()
    fc2_cfg = _make_locality_cfg()
    with pytest.raises(ValueError, match=error):
        runner._check_localized_tactic(fc1_cfg, fc2_cfg)

    # Also test the guard on the final launch path directly.
    with pytest.raises(ValueError, match=error):
        runner._launch_localized_gemm_pair(
            partition=None,
            fc1_ios=[{"cfg": fc1_cfg}],
            fc2_ios=[{"cfg": fc2_cfg}],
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
        "flashinfer.locality_domain.locality_domain_id_unsupported_reason",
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
        from flashinfer.prims_ts.batched_gemm.batched_gemm_config import TileScheduler

        scheduler = (
            TileScheduler.PERSISTENT if tactic == "persistent" else TileScheduler.STATIC
        )
        cfg = _make_locality_cfg(tile_scheduler=int(scheduler))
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
    from flashinfer.prims_ts.batched_gemm.batched_gemm_config import TileScheduler

    runner = _FilterRunner((("single_kernel", 198, 2),))
    static_cfg = _make_locality_cfg(tile_scheduler=int(TileScheduler.STATIC))

    with pytest.raises(
        ValueError, match="locality_split requires persistent scheduling"
    ):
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
        calls.append(
            (
                tactic,
                kwargs.get("_prims_ts_compile_only"),
                kwargs.get("routing_replay_out"),
                list(guard),
            )
        )

    class _DummyStream:
        def synchronize(self):
            guard.append("sync")

    monkeypatch.setattr(PrimsTsMxfp4Mxfp8MoERunner, "forward", forward)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda *args, **kwargs: _DummyStream()
    )
    inputs = [torch.empty(1)] * len(MoeRunnerInputs._FIELDS)

    assert runner.precompile_tactics(
        inputs,
        [[1, 2]],
        None,
        partition_resources=resources,
        routing_replay_out=object(),
    )
    assert calls == [([1, 2], True, None, ["enter"])]
    assert guard == ["enter", "exit", "sync"]


@pytest.mark.cpu_only
@pytest.mark.parametrize("strategy", ["tp_n_tp_n", "tp_n_tp_k"])
def test_check_localized_side_ios_accepts_real_bf16_builder_ios(strategy):
    from flashinfer.fused_moe.utils import ActivationType
    from flashinfer.prims_ts.batched_gemm.config_types import ActKind, DType, RouteImpl
    from flashinfer.prims_ts.moe.tensor_adapter import build_bf16_launch_io

    num_experts = 2
    num_tokens = 16
    top_k = 1
    hidden_size = 256
    intermediate_size = 512
    local_intermediate = intermediate_size // 2
    token_cap = 32
    activation_type = int(ActivationType.Swiglu)

    fc1_cfg = _make_locality_cfg(
        dtype_a=int(DType.BF16),
        dtype_b=int(DType.BF16),
        dtype_c=int(DType.BF16),
        mma_k=16,
        tile_k=64,
        tile_n=16,
        act_kind=int(ActKind.SWIGLU),
        route_act=int(RouteImpl.TMA),
        locality_split=int(LocalitySplit.WEIGHTS_OUTPUT),
    )
    fc2_cfg = _make_locality_cfg(
        dtype_a=int(DType.BF16),
        dtype_b=int(DType.BF16),
        dtype_c=int(DType.BF16),
        mma_k=16,
        tile_k=64,
        tile_n=16,
        route_act=int(RouteImpl.NONE),
        locality_split=int(
            LocalitySplit.WEIGHTS_ACTIVATIONS_OUTPUT
            if strategy == "tp_n_tp_k"
            else LocalitySplit.WEIGHTS_OUTPUT
        ),
    )

    hidden_states = torch.empty((num_tokens, hidden_size), dtype=torch.bfloat16)
    fc1_weights = [
        torch.empty(
            (num_experts, local_intermediate * 2, hidden_size), dtype=torch.bfloat16
        )
        for _ in range(2)
    ]
    fc2_out_w = hidden_size if strategy == "tp_n_tp_k" else hidden_size // 2
    fc2_in_w = local_intermediate if strategy == "tp_n_tp_k" else intermediate_size
    fc2_weights = [
        torch.empty((num_experts, fc2_out_w, fc2_in_w), dtype=torch.bfloat16)
        for _ in range(2)
    ]
    tile_idx = torch.zeros((4,), dtype=torch.int32)
    mn_limit = torch.zeros((4,), dtype=torch.int32)
    route_map = torch.zeros((token_cap,), dtype=torch.int32)
    num_non_exiting_ctas = torch.tensor([1], dtype=torch.int32)
    total_num_padded_tokens = torch.tensor([token_cap], dtype=torch.int32)

    gemm1_full = torch.empty((token_cap, intermediate_size), dtype=torch.bfloat16)
    gemm2_full = torch.empty((token_cap, hidden_size), dtype=torch.bfloat16)
    if strategy == "tp_n_tp_n":
        fc1_outputs = [
            gemm1_full[:, :local_intermediate],
            gemm1_full[:, local_intermediate:],
        ]
        fc1_row_stride = intermediate_size
        fc2_activations = [gemm1_full, gemm1_full]
        fc2_outputs = [
            gemm2_full[:, : hidden_size // 2],
            gemm2_full[:, hidden_size // 2 :],
        ]
        fc2_row_stride = hidden_size
    else:
        fc1_outputs = [
            torch.empty((token_cap, local_intermediate), dtype=torch.bfloat16)
            for _ in range(2)
        ]
        fc1_row_stride = None
        fc2_activations = fc1_outputs
        fc2_outputs = [
            gemm2_full,
            torch.empty((token_cap, hidden_size), dtype=torch.bfloat16),
        ]
        fc2_row_stride = None

    common = dict(
        hidden_states=hidden_states,
        tile_idx=tile_idx,
        mn_limit=mn_limit,
        route_map=route_map,
        num_non_exiting_ctas=num_non_exiting_ctas,
        total_num_padded_tokens=total_num_padded_tokens,
        routed_token_capacity=token_cap,
        activation_type=activation_type,
        num_experts=num_experts,
        num_tokens=num_tokens,
        top_k=top_k,
    )
    fc1_ios = [
        build_bf16_launch_io(
            fc="fc1",
            cfg=fc1_cfg,
            gemm1_weights=fc1_weights[side],
            gemm2_weights=fc2_weights[side],
            gemm1_output=fc1_outputs[side],
            gemm2_output=gemm2_full,
            intermediate_size=local_intermediate,
            hidden_size=hidden_size,
            c_row_stride=fc1_row_stride,
            **common,
        )
        for side in range(2)
    ]
    fc2_ios = [
        build_bf16_launch_io(
            fc="fc2",
            cfg=fc2_cfg,
            gemm1_weights=fc1_weights[side],
            gemm2_weights=fc2_weights[side],
            gemm1_output=fc2_activations[side],
            gemm2_output=fc2_outputs[side],
            intermediate_size=fc2_in_w,
            hidden_size=fc2_out_w,
            c_row_stride=fc2_row_stride,
            **common,
        )
        for side in range(2)
    ]

    _check_localized_side_ios(fc1_ios[0], fc1_ios[1])
    _check_localized_side_ios(fc2_ios[0], fc2_ios[1])


@pytest.mark.cpu_only
@pytest.mark.parametrize("strategy", ["tp_n_tp_n", "tp_n_tp_k"])
def test_check_localized_side_ios_accepts_real_mxfp4_mxfp8_builder_ios(strategy):
    from flashinfer.fused_moe.utils import ActivationType
    from flashinfer.prims_ts.batched_gemm.config_types import (
        ActKind,
        DType,
        RouteImpl,
        SfLayout,
    )
    from flashinfer.prims_ts.moe.tensor_adapter import build_mxfp4_mxfp8_launch_io

    num_experts = 2
    num_tokens = 16
    top_k = 1
    hidden_size = 256
    intermediate_size = 512
    local_intermediate = intermediate_size // 2
    token_cap = 32
    activation_type = int(ActivationType.Swiglu)

    fc1_cfg = _make_locality_cfg(
        dtype_a=int(DType.MXE2M1),
        dtype_b=int(DType.MXE4M3),
        dtype_c=int(DType.MXE4M3),
        mma_m=128,
        mma_n=16,
        mma_k=32,
        tile_n=16,
        tile_k=256,
        epi_tile_n=16,
        act_kind=int(ActKind.SWIGLU),
        route_act=int(RouteImpl.TMA),
        route_sfs_act=int(RouteImpl.TMA),
        sf_layout_a=int(SfLayout.R128c4),
        sf_layout_b=int(SfLayout.R8c4),
        sf_layout_c=int(SfLayout.R8c4),
        locality_split=int(LocalitySplit.WEIGHTS_OUTPUT),
    )
    fc2_cfg = _make_locality_cfg(
        dtype_a=int(DType.MXE2M1),
        dtype_b=int(DType.MXE4M3),
        dtype_c=int(DType.BF16),
        mma_m=128,
        mma_n=16,
        mma_k=32,
        tile_n=16,
        tile_k=256,
        epi_tile_n=16,
        route_act=int(RouteImpl.NONE),
        route_sfs_act=int(RouteImpl.NONE),
        sf_layout_a=int(SfLayout.R128c4),
        sf_layout_b=int(SfLayout.R8c4),
        locality_split=int(
            LocalitySplit.WEIGHTS_ACTIVATIONS_OUTPUT
            if strategy == "tp_n_tp_k"
            else LocalitySplit.WEIGHTS_OUTPUT
        ),
    )

    hidden_states = torch.empty((num_tokens, hidden_size), dtype=torch.float8_e4m3fn)
    hidden_states_scale = torch.empty(
        (num_tokens, hidden_size // 32), dtype=torch.uint8
    )
    fc1_weights = [
        torch.empty(
            (num_experts, local_intermediate * 2, hidden_size // 2), dtype=torch.uint8
        )
        for _ in range(2)
    ]
    fc1_scales = [
        torch.empty(
            (num_experts, local_intermediate * 2, hidden_size // 32), dtype=torch.uint8
        )
        for _ in range(2)
    ]
    fc2_out_w = hidden_size if strategy == "tp_n_tp_k" else hidden_size // 2
    fc2_in_w = local_intermediate if strategy == "tp_n_tp_k" else intermediate_size
    fc2_weights = [
        torch.empty((num_experts, fc2_out_w, fc2_in_w // 2), dtype=torch.uint8)
        for _ in range(2)
    ]
    fc2_scales = [
        torch.empty((num_experts, fc2_out_w, fc2_in_w // 32), dtype=torch.uint8)
        for _ in range(2)
    ]
    tile_idx = torch.zeros((4,), dtype=torch.int32)
    mn_limit = torch.zeros((4,), dtype=torch.int32)
    route_map = torch.zeros((token_cap,), dtype=torch.int32)
    num_non_exiting_ctas = torch.tensor([1], dtype=torch.int32)
    total_num_padded_tokens = torch.tensor([token_cap], dtype=torch.int32)
    ones = torch.ones((num_experts,), dtype=torch.float32)

    gemm1_full = torch.empty((token_cap, intermediate_size), dtype=torch.float8_e4m3fn)
    gemm1_sf_full = torch.empty((token_cap, intermediate_size // 32), dtype=torch.uint8)
    gemm2_full = torch.empty((token_cap, hidden_size), dtype=torch.bfloat16)
    if strategy == "tp_n_tp_n":
        fc1_outputs = [
            gemm1_full[:, :local_intermediate],
            gemm1_full[:, local_intermediate:],
        ]
        fc1_scales_out = [gemm1_sf_full, gemm1_sf_full]
        fc1_sf_offsets = [0, local_intermediate]
        fc1_row_stride = intermediate_size
        fc2_activations = [gemm1_full, gemm1_full]
        fc2_act_scales = [gemm1_sf_full, gemm1_sf_full]
        fc2_outputs = [
            gemm2_full[:, : hidden_size // 2],
            gemm2_full[:, hidden_size // 2 :],
        ]
        fc2_row_stride = hidden_size
    else:
        fc1_outputs = [
            torch.empty((token_cap, local_intermediate), dtype=torch.float8_e4m3fn)
            for _ in range(2)
        ]
        fc1_scales_out = [
            torch.empty((token_cap, local_intermediate // 32), dtype=torch.uint8)
            for _ in range(2)
        ]
        fc1_sf_offsets = [0, 0]
        fc1_row_stride = None
        fc2_activations = fc1_outputs
        fc2_act_scales = fc1_scales_out
        fc2_outputs = [
            gemm2_full,
            torch.empty((token_cap, hidden_size), dtype=torch.bfloat16),
        ]
        fc2_row_stride = None

    common = dict(
        hidden_states=hidden_states,
        hidden_states_scale=hidden_states_scale,
        output1_scale_scalar=ones,
        output1_scale_gate_scalar=ones,
        output2_scale_scalar=ones,
        tile_idx=tile_idx,
        mn_limit=mn_limit,
        route_map=route_map,
        num_non_exiting_ctas=num_non_exiting_ctas,
        total_num_padded_tokens=total_num_padded_tokens,
        routed_token_capacity=token_cap,
        activation_type=activation_type,
        num_experts=num_experts,
        num_tokens=num_tokens,
        top_k=top_k,
    )
    fc1_ios = [
        build_mxfp4_mxfp8_launch_io(
            fc="fc1",
            cfg=fc1_cfg,
            gemm1_weights=fc1_weights[side],
            gemm1_weights_scale=fc1_scales[side],
            gemm2_weights=fc2_weights[side],
            gemm2_weights_scale=fc2_scales[side],
            gemm1_output=fc1_outputs[side],
            gemm1_output_scale=fc1_scales_out[side],
            gemm2_output=gemm2_full,
            intermediate_size=local_intermediate,
            hidden_size=hidden_size,
            c_row_stride=fc1_row_stride,
            sf_c_m_offset=fc1_sf_offsets[side],
            **common,
        )
        for side in range(2)
    ]
    fc2_ios = [
        build_mxfp4_mxfp8_launch_io(
            fc="fc2",
            cfg=fc2_cfg,
            gemm1_weights=fc1_weights[side],
            gemm1_weights_scale=fc1_scales[side],
            gemm2_weights=fc2_weights[side],
            gemm2_weights_scale=fc2_scales[side],
            gemm1_output=fc2_activations[side],
            gemm1_output_scale=fc2_act_scales[side],
            gemm2_output=fc2_outputs[side],
            intermediate_size=fc2_in_w,
            hidden_size=fc2_out_w,
            c_row_stride=fc2_row_stride,
            **common,
        )
        for side in range(2)
    ]

    _check_localized_side_ios(fc1_ios[0], fc1_ios[1])
    _check_localized_side_ios(fc2_ios[0], fc2_ios[1])


@pytest.mark.cpu_only
def test_check_localized_side_ios_rejects_mismatched_shared_pointers_and_tuples():
    import cutlass
    from cutlass.cute.runtime import make_ptr
    from flashinfer.prims_ts.batched_gemm.config_types import RouteImpl

    def ptr(addr: int, dtype=cutlass.BFloat16):
        return make_ptr(dtype, addr, cutlass.AddressSpace.gmem, assumed_align=16)

    def make_pair(cfg):
        base = dict(
            cfg=cfg,
            shape=(128, 32, 256, 2, 16),
            b_dp=ptr(0x3000),
            sfb_dp=ptr(0x4000),
            tile_idx_dp=ptr(0x5000, cutlass.Int32),
            act_dp=ptr(0x6000),
        )
        p0 = {
            **base,
            "a_dp": ptr(0x1000),
            "c0_dp": ptr(0x2000),
            "bias_dp": ptr(0x2000, cutlass.Float32),
        }
        p1 = {
            **base,
            "a_dp": ptr(0x1100),
            "c0_dp": ptr(0x2100),
            "bias_dp": ptr(0x2100, cutlass.Float32),
        }
        return p0, p1

    cfg_no_split = _make_locality_cfg(
        route_act=int(RouteImpl.NONE),
        locality_split=int(LocalitySplit.WEIGHTS_OUTPUT),
    )
    p0, p1 = make_pair(cfg_no_split)
    _check_localized_side_ios(p0, p1)

    # Mismatched non-placeholder shared pointer raises.
    bad = {**p1, "tile_idx_dp": ptr(0x5100, cutlass.Int32)}
    with pytest.raises(ValueError, match="tile_idx_dp"):
        _check_localized_side_ios(p0, bad)

    # Placeholder alias with mismatched dtype raises.
    bad_dtype = {**p1, "bias_dp": ptr(0x2100, cutlass.BFloat16)}
    with pytest.raises(ValueError, match="bias_dp"):
        _check_localized_side_ios(p0, bad_dtype)

    # Mismatched tuple raises.
    bad_shape = {**p1, "shape": (128, 64, 256, 2, 16)}
    with pytest.raises(ValueError, match="shape"):
        _check_localized_side_ios(p0, bad_shape)

    # b_dp and sfb_dp must match when not splitting activation operands.
    with pytest.raises(ValueError, match="b_dp"):
        _check_localized_side_ios(p0, {**p1, "b_dp": ptr(0x3100)})
    with pytest.raises(ValueError, match="sfb_dp"):
        _check_localized_side_ios(p0, {**p1, "sfb_dp": ptr(0x4100)})

    # act_dp may differ when gather is off, but must match when gather is on.
    _check_localized_side_ios(p0, {**p1, "act_dp": ptr(0x6100)})
    cfg_gather = _make_locality_cfg(
        route_act=int(RouteImpl.LDGSTS),
        locality_split=int(LocalitySplit.WEIGHTS_OUTPUT),
    )
    g0, g1 = make_pair(cfg_gather)
    with pytest.raises(ValueError, match="act_dp"):
        _check_localized_side_ios(g0, {**g1, "act_dp": ptr(0x6100)})

    # b_dp and sfb_dp may differ when splitting activation operands.
    cfg_split = _make_locality_cfg(
        route_act=int(RouteImpl.NONE),
        locality_split=int(LocalitySplit.WEIGHTS_ACTIVATIONS_OUTPUT),
    )
    s0, s1 = make_pair(cfg_split)
    _check_localized_side_ios(s0, {**s1, "b_dp": ptr(0x3100), "sfb_dp": ptr(0x4100)})
