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
        # Packed rows only bound the live tokens.
        dict(packed_query=True),
    ],
)
def test_short_list_rule_scope(kwargs):
    assert not is_one_wave_2cta(select(32, 256, B200, **kwargs))


@pytest.mark.parametrize(
    "device,capacity,rows,family,head_dim_ctas",
    [
        # Nine native tiles (DSv4 CSA decode, top-k 1024 + SWA 128): one row
        # takes the M64 grid with four V partitions, a few rows keep the M64
        # split grid, a dozen rows take one 2CTA cluster per row.
        (B200, 1152, 1, "keep", 4),
        (B200, 1152, 4, "keep", 2),
        (B200, 1152, 12, "2cta", 1),
        (R100, 1152, 1, "keep", 4),
        (R100, 1152, 12, "2cta", 1),
        # Five tiles keep Swap-AB for one row; seventeen keep M64 at a dozen rows.
        (B200, 640, 1, "swap", 4),
        (B200, 2176, 12, "keep", 1),
    ],
)
def test_mid_list_decode_pick(device, capacity, rows, family, head_dim_ctas):
    profile = select(rows, capacity, device)
    assert (profile.family, profile.head_dim_ctas) == (family, head_dim_ctas)
    if family == "2cta":
        assert is_one_wave_2cta(profile)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(rope_dim=64),
        dict(kv_cache_format="fp8"),
        dict(heads=64),
        dict(packed_query=True),
    ],
)
def test_mid_list_rule_scope(kwargs):
    assert not is_one_wave_2cta(select(12, 1152, B200, **kwargs))


def test_mid_list_packed_one_row_keeps_swap():
    assert select(1, 1152, B200, packed_query=True).family == "swap"


def test_b200_csa_q1_gather_issuers():
    for rows in (1, 2, 3, 4, 8):
        p = select(rows, 1152, B200)
        assert p.family == "keep" and p.gather_issue_warps == 8
    assert select(9, 1152, B200).gather_issue_warps == 1
    assert select(2, 1152, B200, query_length=2).gather_issue_warps == 4
    assert select(2, 256, B200).gather_issue_warps == 4
    assert select(2, 1152, R100).gather_issue_warps == 4
    assert select(2, 1152, B200, packed_query=True).gather_issue_warps == 4


@pytest.mark.parametrize(
    "rows,overrides,panels",
    [
        (16, {}, 2),
        (37, {}, 2),
        (19, {"capacity": 256}, 2),
        (37, {"capacity": 256}, 2),
        (38, {"capacity": 256}, 1),
        (16, {"capacity": 384}, 1),
        (38, {}, 1),
        (16, {"fused_output_quant": True}, 1),
        (16, {"packed_query": True}, 1),
        (16, {"max_q_len": 4}, 1),
        (16, {"compute_capability": (10, 3)}, 1),
    ],
)
def test_b200_decode_dv_panels(rows, overrides, panels):
    from flashinfer.attention.prims_ts.variants.mla_decode.kernel.sparse_selection import (
        tune_native_fp8_2cta_schedule,
    )

    options = dict(
        **B200,
        fused_output_quant=False,
        q_is_fp8=True,
        native_kv=True,
        rope_dim=0,
        max_q_len=1,
        capacity=1152,
        rows=rows,
        packed_query=False,
        output_block_size=0,
        heads=128,
    )
    options.update(overrides)
    profile = tune_native_fp8_2cta_schedule(
        select(rows, options["capacity"], B200), **options
    )
    assert profile.head_dim_ctas == panels
