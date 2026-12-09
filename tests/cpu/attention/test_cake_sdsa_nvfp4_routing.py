# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Routing of flashinfer.sdsa.core_attention_nvfp4's Cake kernels without a GPU:
the tables' structure and the lookup at its boundaries. The choices themselves
are performance tuning; the GPU tests check every kernel's output."""

import pytest

import flashinfer.cake_sdsa_nvfp4 as cake

MTP0, SMALL, LARGE, PREFILL = cake.MTP0, cake.SMALL, cake.LARGE, cake.PREFILL
TRTLLM_GEN = cake.TRTLLM_GEN
# The kernels each target's module has.
TARGET_KERNELS = {
    "sm90": {SMALL, LARGE, PREFILL},
    "sm100": {MTP0, SMALL, LARGE},
    "sm103": {MTP0, LARGE, PREFILL},
    "sm107": {MTP0, LARGE, PREFILL},
}


def test_routing_tables():
    """Every table's tiers start at 1 and rise; each choice is a kernel of the
    target, or trtllm-gen."""
    for target, routing in cake.ROUTING.items():
        assert max(routing.decode) == cake.MAX_DECODE_ROWS
        for tiers in (*routing.decode.values(), routing.chunk):
            starts = [start for start, _ in tiers]
            assert starts[0] == 1 and starts == sorted(set(starts))
            for _, choice in tiers:
                # Hopper has no trtllm-gen.
                fallback = () if target == "sm90" else (TRTLLM_GEN,)
                assert choice in fallback or choice in TARGET_KERNELS[target]


@pytest.mark.parametrize(
    "target,rows,batch,expected",
    [
        # Decode tiers follow the call's query rows, not its requests.
        ("sm100", 1, 16, SMALL),
        ("sm100", 8, 2, SMALL),
        # 8 rows per request are decode, 9 a prefill chunk.
        ("sm100", 8, 20, LARGE),
        ("sm100", 9, 1, TRTLLM_GEN),
        ("sm103", 9, 1, PREFILL),
        # A call takes the table of the smallest listed row count at or above
        # its rows per request: 2 rows stay on mtp0, 3 reach large.
        ("sm103", 2, 512, MTP0),
        ("sm103", 3, 27, LARGE),
        # sm107 runs every decode call on mtp0 and prefill chunks on prefill.
        ("sm107", 3, 27, MTP0),
        ("sm107", 8, 220, MTP0),
        ("sm107", 9, 1, PREFILL),
        # Hopper: 16 requests of 1 row on large, 17 on small; 3 rows per
        # request take the 4-row table.
        ("sm90", 1, 16, LARGE),
        ("sm90", 1, 17, SMALL),
        ("sm90", 3, 32, LARGE),
        ("sm90", 9, 1, PREFILL),
    ],
)
def test_select_kernel_boundaries(target, rows, batch, expected):
    assert cake.select_kernel(target, rows, batch) == expected


def test_sm90_large_cache_on_small():
    """Caches of more pages than the sm90 large kernel indexes run on small."""
    limit = cake.SM90_LARGE_MAX_PAGES
    assert cake.select_kernel("sm90", 1, 12, pages=limit) == LARGE
    assert cake.select_kernel("sm90", 1, 12, pages=limit + 1) == SMALL
