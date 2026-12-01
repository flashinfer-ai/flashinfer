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

import pytest
import torch

from flashinfer.prims_ts.batched_gemm.batched_gemm_config import (
    ActKind,
    validate_config,
)
from flashinfer.prims_ts.batched_gemm.batched_gemm_kernel import (
    build_batched_gemm_task_manager,
)
from flashinfer.prims_ts.moe.config_mapper import (
    _expanded_prims_ts_json_configs,
    map_trtllm_bf16_moe_tactic,
    map_trtllm_fp8_per_tensor_moe_tactic,
    map_trtllm_mxfp4_mxfp8_moe_tactic,
    map_trtllm_nvfp4_moe_tactic,
)
from flashinfer.tllm_enums import ActivationType


def test_default_mapper_resource_follows_runtime_sm_arch(monkeypatch):
    from flashinfer.prims_ts.batched_gemm import batched_gemm_run

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 7))
    monkeypatch.setattr(
        batched_gemm_run, "is_prims_ts_arch_available", lambda major, minor: True
    )

    configs = _expanded_prims_ts_json_configs()
    assert any(cfg.options.get("mma_k") == 128 for cfg in configs)
    assert not any(
        cfg.options.get("dtype_a") == "e2m1" and cfg.options.get("mma_k") == 64
        for cfg in configs
    )


@pytest.mark.parametrize(
    ("mapper", "expected_mma_k"),
    (
        (map_trtllm_nvfp4_moe_tactic, 128),
        (map_trtllm_fp8_per_tensor_moe_tactic, 64),
        (map_trtllm_mxfp4_mxfp8_moe_tactic, 64),
    ),
)
def test_rubin_mapper_materializes_2x_mma_k(mapper, expected_mma_k):
    pair = mapper([-1, -1], sm_arch=107)
    for gemm in (pair.fc1, pair.fc2):
        assert gemm.cfg.kwargs["sm_arch"] == 107
        assert gemm.cfg.kwargs["mma_k"] == expected_mma_k
        validate_config(gemm.cfg.build())
        build_batched_gemm_task_manager(
            num_experts=2,
            num_tokens=128,
            top_k=1,
            verbose=False,
            **gemm.cfg.kwargs,
        )


def test_rubin_nvfp4_explicit_tile_256_preserves_tactic_id():
    pair = map_trtllm_nvfp4_moe_tactic([256, 0], sm_arch=107)
    assert (pair.tile_n, pair.moe_config_index) == (256, 0)


def test_default_falls_back_from_invalid_register_budgets(monkeypatch):
    from flashinfer.prims_ts.moe import config_mapper

    make_pair = config_mapper._make_json_moe_config_pair

    def with_legacy_register_budgets(**kwargs):
        pair = make_pair(**kwargs)
        if pair is not None and pair.tile_n == 256:
            # PaddingTask and WorkScheduleTask share an FC1 warp group.
            pair.fc1.cfg.kwargs.update(padding_regs=88, workid_regs=96)
        return pair

    monkeypatch.setattr(
        config_mapper, "_make_json_moe_config_pair", with_legacy_register_budgets
    )
    mapper = map_trtllm_nvfp4_moe_tactic
    with pytest.raises(ValueError, match="different num_registers"):
        mapper([256, 0], sm_arch=107)
    pair = mapper([-1, -1], sm_arch=107)
    assert pair.tile_n != 256
    assert pair == mapper([pair.tile_n, pair.moe_config_index], sm_arch=107)


def test_default_tries_remaining_pairs_before_another_tile(monkeypatch):
    from flashinfer.prims_ts.moe import config_mapper

    # Reject the first pair as if one of its stages failed schedule admission.
    # The default must try the next stable pair ID at the same token tile.
    validate = config_mapper._ensure_pair_buildable
    visited = []

    def reject_first_pair(pair, **kwargs):
        visited.append((pair.tile_n, pair.moe_config_index))
        if pair.moe_config_index == 0:
            raise ValueError("Rejected FC2 schedule")
        return validate(pair, **kwargs)

    monkeypatch.setattr(config_mapper, "_ensure_pair_buildable", reject_first_pair)
    pair = map_trtllm_nvfp4_moe_tactic(
        [-1, -1], sm_arch=107, num_tokens=32, top_k=2, num_local_experts=8
    )
    assert (pair.tile_n, pair.moe_config_index) == (8, 1)
    assert visited[:2] == [(8, 0), (8, 1)]


def test_default_reports_no_buildable_pair_after_exhausting_candidates(monkeypatch):
    from flashinfer.prims_ts.moe import config_mapper

    def reject_all_pairs(*args, **kwargs):
        raise ValueError("Rejected schedule")

    monkeypatch.setattr(config_mapper, "_ensure_pair_buildable", reject_all_pairs)
    with pytest.raises(ValueError, match="No buildable local Prims-TS MoE config"):
        map_trtllm_nvfp4_moe_tactic([-1, -1], sm_arch=107)


def test_blackwell_mapper_never_exposes_rubin_mma_k():
    configs = _expanded_prims_ts_json_configs(100)
    assert all(cfg.options.get("mma_k") != 128 for cfg in configs)
    assert all(
        cfg.options.get("mma_k") != 64
        for cfg in configs
        if cfg.options.get("dtype_a") in ("e4m3", "mxe2m1", "mxe4m3")
        and not cfg.options.get("use_deepseek_fp8", False)
    )


def test_silu_reuses_relu2_row_with_non_gated_activation():
    pair = map_trtllm_bf16_moe_tactic(
        [-1, -1],
        sm_arch=100,
        activation_type=int(ActivationType.Silu),
    )
    fc1_cfg = pair.fc1.cfg.build()
    assert fc1_cfg.act_kind == int(ActKind.SILU)
    assert fc1_cfg.has_eltwise_act
    assert not fc1_cfg.has_gated_epilogue


@pytest.mark.parametrize("form", ["plan", "sweep", "empty", "empty_plan"])
def test_json_epilogue_plan_and_sweep(monkeypatch, tmp_path, form):
    from dataclasses import asdict
    import json
    from flashinfer.prims_ts.moe import config_mapper as mapper
    from flashinfer.prims_ts.batched_gemm.epilogue_schedule import (
        epilogue_steps_for_prefix,
    )
    from flashinfer.prims_ts.batched_gemm.config_types import DType
    from flashinfer.prims_ts.batched_gemm.batched_gemm_config import make_config

    plans = [epilogue_steps_for_prefix(n, finalize=False) for n in (0, 2)]
    encoded = [[asdict(step) for step in plan] for plan in plans]
    value = {"plan": encoded[0], "sweep": encoded, "empty": [], "empty_plan": [[]]}[
        form
    ]
    pair = mapper.map_trtllm_nvfp4_moe_tactic([512, 0], sm_arch=107)
    options = dict(
        mapper._expanded_prims_ts_json_configs(107)[
            pair.fc2.prims_ts_gemm_config_index
        ].options
    )
    options.update(
        dense_preload_store_prefix_fragments=0,
        epilogue_regs=168,
        num_stages_c_smem=2,
        num_stages_a=2,
        num_stages_b=2,
        num_stages_smem_sfa=2,
        num_stages_smem_sfb=2,
    )
    options["epilogue_steps"] = value
    path = tmp_path / "config.json"
    path.write_text(json.dumps(dict(sm_archs=[107], templates={}, configs=[options])))
    monkeypatch.setattr(mapper, "_prims_ts_config_resource", lambda arch: path)
    expand = mapper._expanded_prims_ts_json_configs_for_arch.__wrapped__
    if form.startswith("empty"):
        with pytest.raises(ValueError, match="epilogue_steps.*nonempty"):
            expand(107)
        return
    configs = expand(107)
    actual = []
    for cfg in configs[: len(plans) if form == "sweep" else 1]:
        kwargs = mapper._json_config_kwargs(
            cfg,
            sm_arch=107,
            fc="fc2",
            activation_type=0,
            has_bias=False,
            default_dtype_a=int(DType.E2M1),
            default_dtype_b=int(DType.E2M1),
            default_dtype_c=int(DType.BF16),
        )
        actual.append(kwargs["epilogue_steps"])
        validate_config(make_config(**kwargs), problem_mnk=(8192, 1024, 512))
    assert actual == (plans if form == "sweep" else plans[:1])
