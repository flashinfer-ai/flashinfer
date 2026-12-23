"""Check chain boundaries and the draw reserved for correction sampling."""

import pytest
import torch

from flashinfer.sampling import chain_speculative_sampling


@pytest.mark.parametrize("length", [0, 1, 3, 7, 31, 32, 33, 64, 65])
@pytest.mark.parametrize("deterministic", [False, True])
def test_chain_correction_draw(length, deterministic):
    # Each row rejects exactly one token, except the last which takes the bonus.
    # Later drafts still count as accepted, but must not be emitted.
    batch, vocab = length + 1, 257
    row = torch.arange(batch, device="cuda")
    ids = torch.zeros((batch, length), dtype=torch.int32, device="cuda")
    draft = torch.zeros((batch, length, vocab), device="cuda")
    draft[..., 0] = 1.0
    # TVM FFI expects a zero batch stride for empty contiguous rows.
    if length == 0:
        draft = draft.as_strided((batch, 0, vocab), (0, vocab, 1))
        ids = ids.as_strided((batch, 0), (0, 1))
    target = torch.zeros((batch, length + 1, vocab), device="cuda")
    target[:, :length, 0] = 1.0
    correction = torch.full((batch, vocab), 1 / 256, device="cuda")
    correction[:, 0] = 0.0
    target[row, row] = correction
    seed = 321 + row
    offset = 7 + row * 5
    accepted = torch.full_like(row, 3, dtype=torch.int32)
    emitted = torch.full_like(row, 5, dtype=torch.int32)
    result, _, _ = chain_speculative_sampling(
        draft, ids, target, accepted, emitted, deterministic, seed=seed, offset=offset
    )

    # A rejected chain consumes one extra uniform before correction. An
    # empty chain samples directly from the supplied bonus distribution.
    bonus, _, _ = chain_speculative_sampling(
        draft.as_strided((batch, 0, vocab), (0, vocab, 1)),
        ids.as_strided((batch, 0), (0, 1)),
        correction[:, None],
        deterministic=deterministic,
        seed=seed,
        offset=offset + length + (row < length),
    )
    expected = torch.full_like(result, -1)
    expected[row[:, None] > row[None, :]] = 0
    expected[row, row] = bonus[:, 0]
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    torch.testing.assert_close(
        accepted, (3 + length - (row < length).int()), atol=0, rtol=0
    )
    torch.testing.assert_close(emitted, 5 + row.int(), atol=0, rtol=0)
