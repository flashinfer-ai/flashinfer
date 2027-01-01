"""
Copyright (c) 2023 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import pytest
import torch

import flashinfer


@pytest.mark.parametrize("splits", [32, 2048])
def test_merge_states_large_offset(splits):
    # Exercise both dispatch paths (splits < seq_len and splits >= seq_len).
    heads, dim = 32, 128
    n = (1 << 32) // (splits * heads * dim) + 1
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < 10 * 1024**3:
        pytest.skip("Requires 10 GiB of free GPU memory")

    v = torch.zeros((n, splits, heads, dim), dtype=torch.float16, device="cuda")
    s = torch.zeros((n, splits, heads), dtype=torch.float32, device="cuda")
    # The last row starts exactly 2**32 elements after the first row.
    v[-2].fill_(-1)
    v[-1].fill_(1)
    out, _ = flashinfer.merge_states(v, s)
    torch.testing.assert_close(out[0], torch.zeros_like(out[0]))
    torch.testing.assert_close(out[-2], -torch.ones_like(out[-2]))
    torch.testing.assert_close(out[-1], torch.ones_like(out[-1]))


@pytest.mark.parametrize("in_place", [False, True])
def test_merge_state_large_offset(in_place):
    heads, dim = 32, 128
    n = (1 << 32) // (heads * dim) + 1
    required_gib = 18 if in_place else 26
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < required_gib * 1024**3:
        pytest.skip(f"Requires {required_gib} GiB of free GPU memory")

    a = torch.zeros((n, heads, dim), dtype=torch.float16, device="cuda")
    b = torch.zeros_like(a)
    b[-1].fill_(1)
    s_a = torch.zeros((n, heads), dtype=torch.float32, device="cuda")
    s_b = torch.zeros_like(s_a)
    if in_place:
        flashinfer.merge_state_in_place(a, s_a, b, s_b)
        out = a
    else:
        out, _ = flashinfer.merge_state(a, s_a, b, s_b)
    # Equal log-sum-exp values give both states equal weight.
    torch.testing.assert_close(out[0], torch.zeros_like(out[0]))
    torch.testing.assert_close(out[-1], torch.full_like(out[-1], 0.5))
