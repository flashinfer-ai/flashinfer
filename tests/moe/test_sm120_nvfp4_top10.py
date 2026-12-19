# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Check the SM120 NVFP4 top-10 prologue against the device-count path."""

import pytest
import torch

from flashinfer.fused_moe import cutlass_fused_moe
from flashinfer.utils import is_sm120a_supported


@pytest.fixture(scope="module")
def expert_bank():
    if not torch.cuda.is_available() or not is_sm120a_supported(torch.device("cuda")):
        pytest.skip("Requires SM120")
    # Generate packed finite E2M1 weights directly. Small valid E4M3 scales
    # keep both GEMMs finite without allocating a dense expert bank.
    gen = torch.Generator(device="cuda").manual_seed(110)

    def weights(n, k):
        def packed(low, high, width):
            return torch.randint(
                low,
                high,
                (512, n, width),
                dtype=torch.uint8,
                device="cuda",
                generator=gen,
            )

        return packed(0, 256, k // 2).view(torch.long), packed(32, 56, k // 16).view(
            torch.int32
        )

    w1, s1 = weights(1280, 2560)
    w2, s2 = weights(2560, 640)
    return w1, w2, s1, s2


@pytest.mark.parametrize("rows", [1, 4, 32, 33, 1023, 1024, 2049, 8192])
def test_top10_graph_replay(expert_bank, rows):
    """The full device count forces the independent, general three-step routing."""
    w1, w2, s1, s2 = expert_bank
    gen = torch.Generator(device="cuda").manual_seed(4096 + rows)
    x = torch.randn((rows, 2560), device="cuda", dtype=torch.bfloat16, generator=gen)
    logits = torch.randn((rows, 512), device="cuda", generator=gen)
    values, indices = logits.topk(10, dim=-1)
    ids = indices.int()
    weights = values.softmax(-1)
    g = torch.full((512,), 256.0, device="cuda")
    d = torch.full_like(g, 1.0 / 16384)
    count = torch.tensor([rows], device="cuda", dtype=torch.int32)

    def run(device_count):
        return cutlass_fused_moe(
            x,
            ids,
            weights,
            w1,
            w2,
            torch.bfloat16,
            quant_scales=[g, s1, d, g, s2, d],
            num_active_tokens=device_count,
            use_fused_finalize=False,
            nvfp4_4over6=None,
        )[0]

    def compare(y):
        ref = run(count)
        assert ref.shape == y.shape == x.shape
        assert torch.isfinite(ref).all() and torch.count_nonzero(ref)
        torch.testing.assert_close(
            y.view(torch.int16), ref.view(torch.int16), atol=0, rtol=0
        )

    compare(run(None))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(None)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y = run(None)
        graph.replay()
        compare(y)
        # Concentrate routing, leave most experts empty, and vary the
        # activation scale inside a single token's set of ten experts.
        ids.copy_(torch.arange(10, device="cuda", dtype=torch.int32))
        ids[1::2].add_(502)
        x.normal_(generator=gen)
        x[:, :16] = 0
        x[:, 16:32] *= 1.0e-6
        g.uniform_(50.0, 750.0, generator=gen)
        weights.copy_(weights.flip(-1))
        graph.replay()
        compare(y)
        # The expert count is also the sentinel for a masked route.
        ids[:, 2::3] = 512
        graph.replay()
        compare(y)
    torch.cuda.current_stream().wait_stream(stream)
