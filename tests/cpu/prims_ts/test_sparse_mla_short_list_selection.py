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

"""H128 native FP8 D512 decode picks of the sparse MLA selector (DSv4 HCA / CSA).

Representative rows per device class, not exact crossovers: those are measured
tuning values and live in the selector's comments.
"""

import pytest

B200 = dict(sm_count=148, compute_capability=(10, 0))
R100 = dict(sm_count=216, compute_capability=(10, 7))
UNKNOWN = dict(sm_count=148, compute_capability=None)


def select(rows, capacity, device, **kwargs):
    from flashinfer.attention.prims_ts.variants.mla_decode.kernel.sparse_selection import (
        select_sparse_mla_profile,
    )

    base = dict(
        rows=rows,
        heads=128,
        query_length=1,
        capacity=capacity,
        dtype="fp8",
        **device,
    )
    return select_sparse_mla_profile(**{**base, **kwargs})


def is_one_wave_2cta(profile):
    return (
        profile.family,
        profile.split_kv,
        profile.scheduler,
        profile.kv_pipeline_stages,
        profile.gather_issue_warps,
    ) == ("2cta", 1, "nonpersistent", 0, 1)


@pytest.mark.parametrize(
    "device,capacity,rows,two_cta",
    [
        # Two or three KV tiles: few rows keep the M64 grid with V partitions,
        # mid-grid rows take one 2CTA cluster per row; SM107 and unknown
        # devices switch later than SM100/SM103.
        (B200, 256, 12, False),
        (B200, 256, 32, True),
        (B200, 384, 12, True),
        (R100, 256, 32, False),
        (R100, 256, 80, True),
        (R100, 384, 32, False),
        (UNKNOWN, 256, 24, False),
        (UNKNOWN, 256, 64, True),
    ],
)
def test_short_list_decode_pick(device, capacity, rows, two_cta):
    assert is_one_wave_2cta(select(rows, capacity, device)) is two_cta


@pytest.mark.parametrize("device", [B200, R100])
def test_short_list_full_wave_keeps_static_2cta(device):
    profile = select(device["sm_count"] // 2, 256, device)
    assert (profile.family, profile.scheduler, profile.kv_pipeline_stages) == (
        "2cta",
        "static",
        5,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        # Only native E4M3 D512 H128 decode was measured.
        dict(rope_dim=64),
        dict(kv_cache_format="nvfp4"),
        dict(kv_cache_format="fp8"),
        dict(query_length=16),
        dict(dtype="bf16"),
        dict(heads=64),
    ],
)
def test_short_list_rule_scope(kwargs):
    assert not is_one_wave_2cta(select(32, 256, B200, **kwargs))
