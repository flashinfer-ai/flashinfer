"""Regression coverage for logits sampling across vocabulary tiles."""

import pytest
import torch

import flashinfer

# Odd sizes take vector width 1, sizes that are 2 mod 4 width 2, and multiples of 4
# width 4. Most of them span several vocabulary tiles.
VOCAB_SIZES = [
    33,
    1023,
    1024,
    1025,
    4095,
    4096,
    4097,
    4098,
    8196,
    32000,
    32001,
    151936,
    151937,
]


@pytest.mark.parametrize("vocab_size", VOCAB_SIZES)
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("indices_dtype", [None, torch.int32, torch.int64])
def test_logits_sampling_masked_tile_boundaries(
    vocab_size, deterministic, indices_dtype
):
    positions = sorted(
        {
            p
            for p in [0, 1, 3, 31, 32, 1023, 1024, 4095, 4096, vocab_size - 1]
            if p < vocab_size
        }
    )
    expected = torch.tensor(positions, device="cuda", dtype=torch.int64)
    logits = torch.full((len(positions), vocab_size), -torch.inf, device="cuda")
    logits.scatter_(1, expected[:, None], 0.0)
    indices = None
    if indices_dtype is not None:
        # Reordered and repeated rows exercise the output-to-input mapping.
        indices = torch.arange(
            len(positions) - 1, -1, -1, device="cuda", dtype=indices_dtype
        ).repeat(2)
        expected = expected[indices.long()]
    samples = flashinfer.sampling_from_logits(
        logits, indices=indices, deterministic=deterministic, seed=12345, offset=17
    )
    torch.testing.assert_close(samples.long(), expected, rtol=0, atol=0)
    assert samples.dtype == (indices_dtype or torch.int32)


@pytest.mark.parametrize("vocab_size", [4097, 4098, 8196, 151936])
@pytest.mark.parametrize("deterministic", [False, True])
def test_logits_sampling_ties_across_tiles(vocab_size, deterministic):
    # At this magnitude, adding Gumbel noise rounds back to the same FP32 value, and
    # equal maxima resolve to the larger position.
    logits = torch.full((8, vocab_size), -torch.inf, device="cuda")
    logits[:4, [0, vocab_size - 1]] = 1e30
    logits[4:, ::7] = 1e30
    expected = [vocab_size - 1] * 4 + [(vocab_size - 1) // 7 * 7] * 4
    samples = flashinfer.sampling_from_logits(
        logits, deterministic=deterministic, seed=12345, offset=17
    )
    assert samples.tolist() == expected


@pytest.mark.parametrize("vocab_size", [4097, 4098, 8196])
@pytest.mark.parametrize("positions", [(0, 1), (2, 3), (0, 127), (5, 300, 511)])
@pytest.mark.parametrize("deterministic", [False, True])
def test_logits_sampling_ties_within_tile(vocab_size, positions, deterministic):
    # Positions below 512 share the first tile for every block size and vector width,
    # so these ties are settled inside one block reduction: between the lanes of one
    # thread, the threads of one warp, or the warps of one block.
    logits = torch.full((8, vocab_size), -torch.inf, device="cuda")
    logits[:, list(positions)] = 1e30
    samples = flashinfer.sampling_from_logits(
        logits, deterministic=deterministic, seed=12345, offset=17
    )
    assert samples.tolist() == [max(positions)] * 8


# A tile spans 512 or 1024 threads times the vector width. Each size here fills its last
# tile, or leaves it partial, for both block sizes.
@pytest.mark.parametrize(
    ("vocab_size", "expected"),
    [(4096, 4095), (4097, 0), (4098, 0), (8192, 8191), (8196, 0), (32000, 0)],
)
@pytest.mark.parametrize("deterministic", [False, True])
def test_logits_sampling_all_masked_row(vocab_size, expected, deterministic):
    # Every slot ties at -inf, including the padding past the vocabulary, so the row
    # resolves to the last slot: d - 1 when the last tile is full, and 0 otherwise.
    logits = torch.full((4, vocab_size), -torch.inf, device="cuda")
    samples = flashinfer.sampling_from_logits(
        logits, deterministic=deterministic, seed=12345, offset=17
    )
    assert samples.tolist() == [expected] * 4


@pytest.mark.parametrize("deterministic", [False, True])
def test_logits_sampling_graph_replay_updates_input(deterministic):
    logits = torch.full((4, 8193), -torch.inf, device="cuda")
    logits[:, 0] = 0.0

    def sample():
        return flashinfer.sampling_from_logits(
            logits, deterministic=deterministic, seed=12345, offset=17
        )

    sample()  # Compile before capture.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = sample()
    for token in [8192, 4096, 1023, 0]:
        logits.fill_(-torch.inf)
        logits[:, token] = 0.0
        graph.replay()
        torch.testing.assert_close(
            output, torch.full_like(output, token), rtol=0, atol=0
        )


@pytest.mark.parametrize("vocab_size", [1, 33, 4098, 32000, 151937])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("indices_dtype", [None, torch.int32, torch.int64])
def test_logits_sampling_selected_logprob(vocab_size, dtype, indices_dtype):
    torch.manual_seed(42)
    logits = (torch.randn(4, vocab_size, device="cuda") * 7).to(dtype)
    indices = (
        torch.tensor([2, 0, 2, 1, 3], device="cuda", dtype=indices_dtype)
        if indices_dtype is not None
        else None
    )
    expected_tokens = flashinfer.sampling_from_logits(
        logits, indices=indices, seed=12345, offset=17
    )
    tokens, logprobs = flashinfer.sampling_from_logits(
        logits, indices=indices, seed=12345, offset=17, return_logprob=True
    )
    torch.testing.assert_close(tokens, expected_tokens, rtol=0, atol=0)
    rows = logits.float().double()
    if indices is not None:
        rows = rows[indices.long()]
    reference = rows.log_softmax(-1).gather(1, tokens.long()[:, None]).squeeze(1)
    assert logprobs.dtype == torch.float32
    torch.testing.assert_close(logprobs.double(), reference, rtol=2e-5, atol=2e-5)


def test_logits_sampling_selected_logprob_rejects_empty_vocab():
    logits = torch.empty(4, 0, device="cuda")
    with pytest.raises(RuntimeError, match="vocab_size must be positive"):
        flashinfer.sampling_from_logits(
            logits, seed=12345, offset=17, return_logprob=True
        )


@pytest.mark.parametrize("vocab_size", [4096, 4097, 4098])
def test_logits_sampling_selected_logprob_masked_and_nonfinite(vocab_size):
    logits = torch.full((5, vocab_size), -torch.inf, device="cuda")
    logits[0, -1] = 0
    logits[1, [0, vocab_size - 1]] = 1e30
    logits[3, 0] = torch.inf
    logits[4, 0] = torch.nan
    tokens, logprobs = flashinfer.sampling_from_logits(
        logits, seed=12345, offset=17, return_logprob=True
    )
    expected_tokens = flashinfer.sampling_from_logits(logits, seed=12345, offset=17)
    torch.testing.assert_close(tokens, expected_tokens, rtol=0, atol=0)
    reference = (
        logits.double().log_softmax(-1).gather(1, tokens.long()[:, None]).squeeze(1)
    )
    torch.testing.assert_close(
        logprobs.double(), reference, rtol=2e-5, atol=2e-5, equal_nan=True
    )


def test_logits_sampling_selected_logprob_generator_state():
    logits = torch.randn(8, 32001, device="cuda")
    plain_rng = torch.Generator(device="cuda").manual_seed(1234)
    fused_rng = torch.Generator(device="cuda").manual_seed(1234)
    for _ in range(4):
        expected = flashinfer.sampling_from_logits(logits, generator=plain_rng)
        actual, _ = flashinfer.sampling_from_logits(
            logits, generator=fused_rng, return_logprob=True
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            plain_rng.get_state(), fused_rng.get_state(), rtol=0, atol=0
        )


@pytest.mark.parametrize("deterministic", [False, True])
def test_logits_sampling_selected_logprob_graph_replay(deterministic):
    logits = torch.randn(4, 8193, device="cuda")
    indices = torch.tensor([2, 0, 2, 1], device="cuda", dtype=torch.int64)
    seeds = torch.tensor([1, 7, 12, 42], device="cuda", dtype=torch.int64)
    offsets = torch.tensor([0, 4, 12, 28], device="cuda", dtype=torch.int64)

    def sample():
        return flashinfer.sampling_from_logits(
            logits,
            indices=indices,
            deterministic=deterministic,
            seed=seeds,
            offset=offsets,
            return_logprob=True,
        )

    sample()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        tokens, logprobs = sample()
    pointers = (tokens.data_ptr(), logprobs.data_ptr())
    for _ in range(3):
        logits.normal_()
        indices.copy_(indices.flip(0))
        seeds.add_(17)
        offsets.add_(13)
        graph.replay()
        expected = flashinfer.sampling_from_logits(
            logits,
            indices=indices,
            deterministic=deterministic,
            seed=seeds,
            offset=offsets,
        )
        torch.testing.assert_close(tokens, expected, rtol=0, atol=0)
        reference = (
            logits[indices]
            .double()
            .log_softmax(-1)
            .gather(1, tokens[:, None])
            .squeeze(1)
        )
        torch.testing.assert_close(logprobs.double(), reference, rtol=2e-5, atol=2e-5)
        assert pointers == (tokens.data_ptr(), logprobs.data_ptr())
