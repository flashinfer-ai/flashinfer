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

"""CPU tests for the sparse MLA row-persistent schedule selection."""

import pytest
import torch

from flashinfer.attention.prims_ts.variants.mla_decode.kernel import (
    sparse_selection as policy,
)

SMS = 208
ELIGIBLE = dict(
    rows=1 << 16,
    heads=96,
    rope_dim=64,
    dtype="fp8",
    kv_cache_format="native",
    max_topk=2048,
    max_extra_topk=0,
    use_attention_sinks=False,
    return_lse=False,
    has_output_quant=False,
    softmax_rescale_threshold_log2=4.0,
    host_scales=True,
    native_sm107_target=True,
    sm_count=SMS,
)


@pytest.mark.cpu_only
def test_eligible_plan_selects_row_persistent():
    profile = policy.select_sparse_mla_row_persistent(**ELIGIBLE)
    assert profile == policy.RowPersistentProfile(
        policy.resolve_row_persistent_min_rows(SMS, 2048), 2048, 4.0
    )


@pytest.mark.cpu_only
def test_fp8_probability_residual_reaches_the_compile_spec():
    from flashinfer.attention.prims_ts.variants.mla_decode.launch import (
        make_row_persistent_compile_spec,
    )

    profile = policy.select_sparse_mla_row_persistent(**ELIGIBLE, p_residual=True)
    assert profile.p_residual is True
    spec = make_row_persistent_compile_spec(torch.device("cuda", 0), profile, True)
    assert spec.p_residual is True
    plain = make_row_persistent_compile_spec(
        torch.device("cuda", 0),
        policy.select_sparse_mla_row_persistent(**ELIGIBLE),
        True,
    )
    assert plain.p_residual is False and plain != spec


@pytest.mark.cpu_only
def test_row_persistent_eligibility_ignores_the_row_count():
    """The eligibility that decides whether a residual plan builds exact split-KV
    kernels holds for plans too small for the schedule itself."""
    conditions = {k: v for k, v in ELIGIBLE.items() if k not in ("rows", "sm_count")}
    assert policy.row_persistent_eligible(**conditions, p_residual=True)
    few = dict(ELIGIBLE, rows=1)
    assert policy.select_sparse_mla_row_persistent(**few, p_residual=True) is None
    planned_lse = dict(conditions, return_lse=True)
    assert not policy.row_persistent_eligible(**planned_lse, p_residual=True)


@pytest.mark.cpu_only
def test_fp8_probability_residual_must_be_bool():
    from flashinfer.attention.prims_ts.common.tuning import AttentionTuning
    from flashinfer.attention.prims_ts.variants.mla_decode import (
        tuning_fp8_probability_residual,
    )

    assert tuning_fp8_probability_residual(None) is False
    on = AttentionTuning(fp8_probability_residual=True)
    assert tuning_fp8_probability_residual(on) is True
    with pytest.raises(TypeError, match="must be a bool"):
        tuning_fp8_probability_residual(
            AttentionTuning(fp8_probability_residual="false")
        )


@pytest.mark.cpu_only
def test_exact_rescaling_with_residual_selects_scaled_pv():
    """T = 0 alone keeps the other schedules; with the residual this schedule serves it on
    the block-scaled PV path, whose relative sum needs 2**32 more output-scale range."""
    from flashinfer.attention.prims_ts.variants.mla_decode.launch import (
        make_row_persistent_compile_spec,
    )

    exact = dict(ELIGIBLE, softmax_rescale_threshold_log2=0.0)
    assert policy.select_sparse_mla_row_persistent(**exact) is None
    profile = policy.select_sparse_mla_row_persistent(**exact, p_residual=True)
    assert profile.scaled_pv and profile.softmax_rescale_threshold_log2 == 0.0
    lazy = policy.select_sparse_mla_row_persistent(**ELIGIBLE, p_residual=True)
    assert not lazy.scaled_pv
    spec = make_row_persistent_compile_spec(torch.device("cuda", 0), profile, True)
    assert spec.p_residual and spec.softmax_rescale_threshold_log2 == 0.0
    launch = dict(rows=profile.min_rows, has_lse=False, compact_query=True)
    assert policy.select_row_persistent_launch(profile, output_scale=2.0**-73, **launch)
    assert not policy.select_row_persistent_launch(
        profile, output_scale=2.0**-75, **launch
    )
    assert policy.select_row_persistent_launch(lazy, output_scale=2.0**-75, **launch)


@pytest.mark.cpu_only
@pytest.mark.parametrize("topk", [256, 1024, 1025, 2048])
def test_row_threshold(topk):
    """Plans select the schedule exactly from the policy's row threshold."""
    min_rows = policy.resolve_row_persistent_min_rows(SMS, topk)
    assert min_rows >= 1
    selected = dict(ELIGIBLE, max_topk=topk)
    assert policy.select_sparse_mla_row_persistent(**dict(selected, rows=min_rows))
    assert not policy.select_sparse_mla_row_persistent(
        **dict(selected, rows=min_rows - 1)
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "change",
    [
        dict(native_sm107_target=False),
        dict(heads=64),
        dict(rope_dim=0),
        dict(dtype="bf16"),
        dict(kv_cache_format="fp8"),
        dict(max_topk=4096),
        dict(max_extra_topk=64),
        dict(use_attention_sinks=True),
        dict(return_lse=True),
        dict(has_output_quant=True),
        dict(softmax_rescale_threshold_log2=None),
        dict(softmax_rescale_threshold_log2=0.0),
        dict(host_scales=False),
    ],
)
def test_ineligible_plan_keeps_split_kv(change):
    assert policy.select_sparse_mla_row_persistent(**{**ELIGIBLE, **change}) is None


@pytest.mark.cpu_only
def test_launch_selection():
    profile = policy.select_sparse_mla_row_persistent(**ELIGIBLE)
    launch = dict(rows=profile.min_rows, has_lse=False, compact_query=True)
    assert policy.select_row_persistent_launch(profile, output_scale=0.5, **launch)
    for change in (
        dict(rows=profile.min_rows - 1),
        dict(has_lse=True),
        dict(compact_query=False),
    ):
        assert not policy.select_row_persistent_launch(
            profile, output_scale=0.5, **{**launch, **change}
        )
    # scale / sum must stay a normal float for 2048 keys.
    assert not policy.select_row_persistent_launch(
        profile, output_scale=2.0**-106.5, **launch
    )
    assert policy.select_row_persistent_launch(
        profile, output_scale=2.0**-105, **launch
    )
    assert not policy.select_row_persistent_launch(None, output_scale=0.5, **launch)
