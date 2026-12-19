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

"""Which kernel core_attention_nvfp4 picks per target; needs no GPU."""

import pytest

import flashinfer.cake_sdsa_nvfp4 as cake
from flashinfer.sdsa import core_attention as core

HEADS, TOP_K = 32, 2048


@pytest.mark.parametrize(
    "target,rows,batch,lse,shared,expected",
    [
        # SM100: LSE calls go to trtllm-gen whatever Cake would pick; shared tables raise
        ("sm100", 2, 2, True, False, cake.TRTLLM_GEN),
        ("sm100", 8, 4, True, False, cake.TRTLLM_GEN),
        ("sm100", 2, 2, False, False, cake.MTP0),
        ("sm100", 4, 1, True, True, ValueError),
        ("sm100", 4, 1, False, True, ValueError),
        # SM103 keeps the Cake path
        ("sm103", 2, 2, True, False, cake.MTP0),
        ("sm103", 4, 1, True, True, cake.MTP0),
        ("sm103", 4, 1, False, False, cake.MTP0),
        ("sm90", 2, 2, True, False, ValueError),
        (None, 4, 1, True, True, ValueError),
        (None, 4, 1, True, False, cake.TRTLLM_GEN),
    ],
)
def test_route_by_target(target, rows, batch, lse, shared, expected):
    """The dispatch decision, needing no hardware of the target."""
    args = (target, HEADS, TOP_K, rows, batch, lse, shared)
    if expected is ValueError:
        with pytest.raises(ValueError):
            core._route(*args)
    else:
        assert core._route(*args) == expected
