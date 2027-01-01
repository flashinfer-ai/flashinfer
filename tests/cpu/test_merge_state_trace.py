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

import json
from pathlib import Path

import pytest
import torch

from flashinfer import merge_state


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "source,dtype",
    [
        ("generated", torch.float16),
        ("generated", torch.bfloat16),
        ("checked_in", torch.bfloat16),
    ],
)
def test_merge_state_replay_preserves_value_dtype(source, dtype):
    shape = (2, 32, 128)
    # Equal weights on the first row make the numerator overflow in FP16
    # if a fix drops the FP32 intermediate conversion.
    v_a = torch.full(shape, 60000.0, dtype=dtype)
    v_b = v_a.clone()
    v_b[1].fill_(-2)
    v_a[1].fill_(1)
    s_a = torch.zeros(shape[:2])
    s_b = torch.zeros_like(s_a)
    s_b[1].fill_(2)
    # Empty attention segments have a base-2 LSE of -inf. Mix heads
    # with two, one and no empty segments in the same row.
    s_a[1, :2] = -torch.inf
    s_b[1, 1:3] = -torch.inf
    inputs = dict(v_a=v_a, s_a=s_a, v_b=v_b, s_b=s_b)
    if source == "generated":
        definition = merge_state.fi_trace(**inputs)
    else:
        path = (
            Path(__file__).parents[1] / "trace/fi_trace_out/merge_state_h32_d128.json"
        )
        definition = json.loads(path.read_text())
    namespace = {}
    exec(definition["reference"], namespace)
    values, scores = namespace["_merge_state_reference"](**inputs)

    # Base-2 LSEs 0 and 2 give relative weights 1:4 on the second row.
    expected = v_a.clone()
    expected[1].fill_(-7.0 / 5.0)
    expected[1, 0] = v_b[1, 0]
    expected[1, 1] = 0
    expected[1, 2] = v_a[1, 2]
    assert values.dtype == getattr(torch, definition["outputs"]["v_merged"]["dtype"])
    torch.testing.assert_close(values, expected, atol=0, rtol=0)
    torch.testing.assert_close(scores, torch.logaddexp2(s_a, s_b))
