"""Run with pytest -q tests/experimental/test_qsa_paired_sm80.py on SM80."""

import pytest
import torch

from flashinfer.sparse import qsa_sparse_paged_attention


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 0),
    reason="SM80 paired prefill",
)
@pytest.mark.parametrize("shift", [0, 15, 512])
def test_paired_sm80_preserves_selection_and_tail(shift):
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
    actual = qsa_sparse_paged_attention(
        q,
        *cache,
        selection,
        pages[None, :],
        req,
        True,
        output_gate=gate,
        backend="paired_sm80",
    )
    for row in range(n):
        selected = ids[row][ids[row] >= 0].long()
        keys, values = [x[selected].transpose(0, 1).float() for x in (k, v)]
        scores = q[row].view(2, 8, 256).float() @ keys.transpose(1, 2)
        ref = ((scores / 16).softmax(-1) @ values).reshape(16, 256)
        ref = ref.to(dtype).float() * gate[row].float().sigmoid()
        torch.testing.assert_close(actual[row].float(), ref, atol=0.003, rtol=0.02)
