# Copyright 2026 Co-developed by KDA (Kernel Design Agents)
"""Paged QSA decode on B300 with independent FP32 reference and graph replay."""

import pytest
import torch

from flashinfer.qsa import qsa_paged_decode


def _inputs(batch, interleaved):
    torch.manual_seed(71)
    q = torch.randn(batch, 12, 256, device="cuda", dtype=torch.bfloat16)
    cache = torch.randn(batch * 128, 2, 16, 1, 256, device="cuda", dtype=q.dtype)
    k, v = cache.unbind(1)
    if not interleaved:
        k, v = k.contiguous(), v.contiguous()
    # Map just the last 2K positions of each 256K request to shuffled pages.
    table = torch.full((batch, 16384), -1, device="cuda", dtype=torch.int32)
    table[:, -128:] = torch.randperm(len(k), device="cuda", dtype=torch.int32).view(
        batch, 128
    )
    requests = torch.arange(batch - 1, -1, -1, device="cuda", dtype=torch.int32)
    positions = 262143 - torch.arange(batch, device="cuda", dtype=torch.int64)
    ids = torch.full((batch, 2051), -1, device="cuda", dtype=torch.int32)
    ids[:, :2048] = (
        262144 - 2048 + torch.randperm(2048, device="cuda", dtype=torch.int32)
    )
    ids[0, 5::8] = -1
    return q, k, v, table, requests, positions, ids


def _check(inputs, output):
    q, k, v, table, requests, positions, ids = inputs
    out, lse = output
    assert out.shape == q.shape and out.dtype == torch.bfloat16
    assert lse.shape == (12, len(q)) and lse.dtype == torch.float32
    for i in range(len(q)):
        valid = ids[i][(ids[i] >= 0) & (ids[i] <= positions[i])].long()
        pages = table[requests[i].long(), valid // 16].long()
        mapped = (pages >= 0) & (pages < len(k))
        pages, offsets = pages[mapped], valid[mapped] % 16
        if not len(pages):
            assert torch.isneginf(lse[:, i]).all() and out[i].count_nonzero() == 0
            continue
        scores = q[i].float() @ k[pages, offsets, 0].float().T / 16
        expected = scores.softmax(-1) @ v[pages, offsets, 0].float()
        torch.testing.assert_close(out[i], expected.bfloat16(), atol=0.02, rtol=0.02)
        torch.testing.assert_close(lse[:, i], scores.logsumexp(-1), atol=0.02, rtol=0)


@pytest.fixture
def b300():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (props.major, props.minor, props.multi_processor_count) != (10, 3, 148):
        pytest.skip("Requires B300 SM103 with 148 SMs")


@pytest.mark.parametrize("batch,interleaved", [(1, False), (4, True), (64, True)])
def test_paged_decode_replay(b300, batch, interleaved):
    with torch.cuda.stream(torch.cuda.Stream()):
        inputs = _inputs(batch, interleaved)
        _, k, _, table, requests, positions, ids = inputs
        _check(inputs, qsa_paged_decode(*inputs))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            result = qsa_paged_decode(*inputs)
        graph.replay()
        _check(inputs, result)

        # Replay updated addresses, causal limits and the final partial tile.
        table[:, -128:] = table[:, -128:].flip(1)
        table[:, 0] = len(k)
        requests.copy_(requests.flip(0))
        positions.fill_(262142)
        ids.fill_(-1)
        ids[:, 0] = 0
        ids[:, 1] = 16
        ids[:, -2] = 262143
        ids[:, -1] = 262142
        if batch > 1:
            ids[-1].fill_(-1)
        graph.replay()
        _check(inputs, result)


def test_paged_decode_rejects_invalid_layouts(b300):
    q, k, v, table, req, pos, ids = _inputs(1, True)
    with pytest.raises(ValueError, match="KV pages"):
        qsa_paged_decode(q, k[:, 0], v[:, 0], table, req, pos, ids)
    with pytest.raises(ValueError, match="block table"):
        qsa_paged_decode(q, k, v, torch.nn.functional.pad(table, (0, 1)), req, pos, ids)
    with pytest.raises(ValueError, match="metadata"):
        qsa_paged_decode(q, k, v, table, req, pos.int(), ids)
    with pytest.raises(ValueError, match="metadata"):
        qsa_paged_decode(q, k, v, table, req, pos, torch.nn.functional.pad(ids, (0, 1)))
    with pytest.raises(ValueError, match="alignment"):
        qsa_paged_decode(
            q, k, v, table, req, pos, torch.nn.functional.pad(ids, (1, 0))[:, 1:]
        )
