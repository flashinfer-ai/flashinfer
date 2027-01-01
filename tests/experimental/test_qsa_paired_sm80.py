"""Run with pytest -q tests/experimental/test_qsa_paired_sm80.py on SM80."""

import pytest
import torch

from flashinfer.sparse import qsa_sparse_paged_attention


def _paired_sm80_case(shift, invalid=None):
    # A union of 527 blocks puts the final six tail slots across a tile boundary.
    n, length = 4, 4112
    device = torch.device("cuda")
    dtype = torch.bfloat16
    q = torch.randn(n, 16, 256, device=device, dtype=dtype)
    k, v = torch.randn(2, length, 2, 256, device=device, dtype=dtype)
    blocks = torch.arange(512, device=device, dtype=torch.int32).repeat(n, 1)
    blocks[1::2] += shift
    counts = torch.arange(n, device=device, dtype=torch.int32)
    cols = torch.arange(3, device=device, dtype=torch.int32)
    tail = torch.where(cols < counts[:, None], cols + 4096, -1)
    expanded = (
        4 * blocks[:, :, None] + torch.arange(4, device=device, dtype=torch.int32)
    ).reshape(n, -1)
    ids = torch.cat((expanded, tail), dim=1)
    pages = torch.arange(length // 16, device=device, dtype=torch.int32).flip(0)
    cache = [x.view(-1, 16, 2, 256)[pages.long()] for x in (k, v)]
    gate = torch.randn_like(q)
    req = torch.zeros(n, device=device, dtype=torch.int32)
    selection = torch.cat((ids, (counts + 2048)[:, None]), dim=1)
    if invalid == "duplicate":
        selection[0, 4:8] = selection[0, :4]
    elif invalid == "short":
        selection[0, -1] = 2047
    elif invalid == "count":
        selection[0, -1] = 2052
    elif invalid == "misaligned":
        selection[0, 2] = 7
    elif invalid == "tail":
        selection[0, 2048] = 4096
    elif invalid == "request":
        req[0] = 1
    elif invalid == "page":
        pages[0] = -1
    elif invalid == "bounds":
        selection[0, :4] += length

    def run():
        return qsa_sparse_paged_attention(
            q,
            *cache,
            selection,
            pages[None, :],
            req,
            True,
            output_gate=gate,
            backend="paired_sm80",
        )

    return run, selection, q, k, v, ids, gate


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 0),
    reason="SM80 paired prefill",
)
@pytest.mark.parametrize("shift", [0, 15, 512])
def test_paired_sm80_preserves_selection_and_tail(shift):
    run, _, q, k, v, ids, gate = _paired_sm80_case(shift)
    actual = run()
    for row in range(q.shape[0]):
        selected = ids[row][ids[row] >= 0].long()
        keys, values = [x[selected].transpose(0, 1).float() for x in (k, v)]
        scores = q[row].view(2, 8, 256).float() @ keys.transpose(1, 2)
        ref = ((scores / 16).softmax(-1) @ values).reshape(16, 256)
        ref = ref.to(q.dtype).float() * gate[row].float().sigmoid()
        torch.testing.assert_close(actual[row].float(), ref, atol=0.003, rtol=0.02)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 0),
    reason="SM80 paired prefill",
)
@pytest.mark.parametrize(
    "invalid",
    ["duplicate", "short", "count", "misaligned", "tail", "request", "page", "bounds"],
)
def test_paired_sm80_rejects_invalid_selection(invalid):
    run, *_ = _paired_sm80_case(0, invalid)
    with pytest.raises(ValueError, match="Invalid paired QSA"):
        run()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 0),
    reason="SM80 paired prefill",
)
def test_paired_sm80_revalidates_graph_inputs():
    with torch.cuda.stream(torch.cuda.Stream()):
        run, selection, *_ = _paired_sm80_case(15)
        expected = run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = run()
        first = selection[0, 0].clone()
        selection[0, 0] = -1
        graph.replay()
        torch.testing.assert_close(out[:2], torch.zeros_like(out[:2]))
        torch.testing.assert_close(out[2:], expected[2:], atol=0, rtol=0)
        selection[0, 0] = first
        graph.replay()
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
