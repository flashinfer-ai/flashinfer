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

from flashinfer import chain_speculative_sampling


@pytest.mark.cpu_only
@pytest.mark.parametrize("source", ["generated", "checked_in"])
def test_chain_correction_uses_residual_mass(source):
    # Token 0 must be rejected wherever the target gives it zero mass.
    # Token 1 is the target mode, but its mass is already covered by the
    # draft. Only token 2 can replace a rejection.
    draft = torch.zeros(3, 2, 32000)
    draft[:, :, 0] = 0.25
    draft[:, :, 1] = 0.75
    ids = torch.zeros(3, 2, dtype=torch.int32)
    target = torch.zeros(3, 3, 32000)
    target[:, :2, 0] = 1
    target[:, 2, 3] = 1
    for row in (0, 1):
        target[row, row, 0] = 0
        target[row, row, 1] = 0.75
        target[row, row, 2] = 0.25

    if source == "generated":
        definition = chain_speculative_sampling.fi_trace(
            draft_probs=draft, draft_token_ids=ids, target_probs=target
        )
    else:
        path = (
            Path(__file__).parents[1]
            / "trace/fi_trace_out/chain_speculative_sampling_v32000.json"
        )
        definition = json.loads(path.read_text())
    namespace = {}
    exec(definition["reference"], namespace)
    output = namespace["_chain_speculative_sampling_reference"](draft, ids, target)
    expected = torch.tensor([[2, -1, -1], [0, 2, -1], [0, 0, 3]], dtype=torch.int32)
    torch.testing.assert_close(output, expected)
