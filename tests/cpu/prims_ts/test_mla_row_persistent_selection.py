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

from flashinfer.attention.prims_ts.variants.mla_decode.kernel import (
    sparse_selection as policy,
)

SMS = 208
ELIGIBLE = dict(
    rows=4 * SMS,
    query_length=4,
    heads=96,
    rope_dim=64,
    dtype="fp8",
    kv_cache_format="native",
    max_topk=2048,
    max_extra_topk=0,
    use_attention_sinks=False,
    return_lse=False,
    has_output_quant=False,
    rescale_threshold=4.0,
    host_scales=True,
    native_sm107_target=True,
    sm_count=SMS,
)


@pytest.mark.cpu_only
def test_eligible_plan_selects_row_persistent():
    profile = policy.select_sparse_mla_row_persistent(**ELIGIBLE)
    assert profile == policy.RowPersistentProfile(4 * SMS, 2048, 4.0)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "topk,query_length,min_rows",
    [(256, 1, 2 * SMS), (1024, 64, 2 * SMS), (2048, 2, 4 * SMS), (2048, 1, 16 * SMS)],
)
def test_row_threshold(topk, query_length, min_rows):
    assert policy.resolve_row_persistent_min_rows(SMS, topk, query_length) == min_rows
    selected = dict(ELIGIBLE, max_topk=topk, query_length=query_length)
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
        dict(rescale_threshold=None),
        dict(rescale_threshold=0.0),
        dict(host_scales=False),
        dict(rows=4 * SMS - 1),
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
        profile, output_scale=-(2.0**-105), **launch
    )
    assert not policy.select_row_persistent_launch(None, output_scale=0.5, **launch)
