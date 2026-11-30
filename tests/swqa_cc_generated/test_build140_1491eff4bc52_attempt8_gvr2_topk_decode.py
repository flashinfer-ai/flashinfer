# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Focused gvr_2 clustered-streaming regression coverage.

Requires CUDA, an SM100/SM103 Blackwell or SM107 Rubin GPU, and
nvidia-cutlass-dsl. The test skips when the gvr_2 backend is unavailable.
"""

import importlib.util

import pytest
import torch

try:
    import flashinfer
    from flashinfer.utils import get_compute_capability
except ImportError:
    flashinfer = None
    get_compute_capability = None


def _gvr2_supported():
    if flashinfer is None or not torch.cuda.is_available():
        return False
    major, minor = get_compute_capability(torch.device("cuda"))
    return (
        flashinfer.top_k_varlen.is_backend_supported("gvr_2", major * 10 + minor)
        and importlib.util.find_spec("cutlass") is not None
        and importlib.util.find_spec("cutlass.cute") is not None
    )


requires_gvr2 = pytest.mark.skipif(
    not _gvr2_supported(),
    reason="gvr_2 requires supported Blackwell/Rubin CUDA hardware and nvidia-cutlass-dsl",
)


@requires_gvr2
@pytest.mark.parametrize("hint_kind", ["sampled_inf", "sentinel_hint"])
def test_gvr2_clustered_streaming_positive_infinity_fallback(hint_kind):
    """A sampled +inf gives clus an infinite bracket and must trigger exact fallback.

    The existing +inf regressions cover register and clustered-register routes;
    this pins the distinct clustered-streaming route (64 rows, K=1024, N=131072).
    """
    rows, n_valid, top_k = 64, 131072, 1024
    device = "cuda"
    gen = torch.Generator(device=device).manual_seed(140_131072)
    logits = torch.randn(rows, n_valid, generator=gen, device=device) * 2.0
    logits[:, 1000] = float("inf")
    seq_lens = torch.full((rows,), n_valid, dtype=torch.int32, device=device)

    if hint_kind == "sampled_inf":
        pre_idx = torch.zeros((rows, top_k), dtype=torch.int32, device=device)
        pre_idx[:, 0] = 1000
    else:
        pre_idx = torch.full((rows, top_k), -1, dtype=torch.int32, device=device)

    out = torch.full((rows, top_k), -7, dtype=torch.int32, device=device)
    indices, _ = flashinfer.top_k_varlen(
        logits,
        seq_lens,
        top_k,
        pre_idx=pre_idx,
        backend="gvr_2",
        out_indices=out,
    )

    torch.cuda.synchronize()
    assert indices is out
    assert bool((out >= 0).all()) and bool((out < n_valid).all())
    for row in range(rows):
        assert torch.unique(out[row]).numel() == top_k
    selected = torch.gather(logits, 1, out.long())
    reference = torch.topk(logits, top_k, dim=1).values
    assert torch.equal(
        torch.sort(selected, dim=1, descending=True).values,
        torch.sort(reference, dim=1, descending=True).values,
    )
    assert bool(torch.isinf(selected).any(dim=1).all()), "+inf was omitted from top-K"
