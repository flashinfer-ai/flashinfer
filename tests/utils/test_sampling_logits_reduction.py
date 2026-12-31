"""Regression coverage for logits sampling across vocabulary tiles."""

import pytest
import torch

import flashinfer
from flashinfer import sampling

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


@pytest.mark.parametrize(
    ("vocab_size", "tokens"),
    [
        (8193, [8192, 4096, 1023, 0]),
        (65536, [65535, 32768, 16384, 0]),
    ],
)
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("offset", [16, 17])
def test_logits_sampling_graph_replay_updates_input(
    vocab_size, tokens, deterministic, offset, monkeypatch
):
    logits = torch.full((4, vocab_size), -torch.inf, device="cuda")
    logits[:, 0] = 0.0
    workspaces = []
    get_workspace = sampling._split_vocab_workspace

    def record_workspace(*args):
        workspace = get_workspace(*args)
        workspaces.append(workspace)
        return workspace

    monkeypatch.setattr(sampling, "_split_vocab_workspace", record_workspace)

    def sample():
        return flashinfer.sampling_from_logits(
            logits, deterministic=deterministic, seed=12345, offset=offset
        )

    # Warm the eager cache on the very stream used for capture.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        sample()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = sample()
    eager, captured = workspaces
    if vocab_size == 65536:
        assert captured is not None and eager is not None
        assert captured.data_ptr() != eager.data_ptr()
        captured.fill_(0xA5)
        eager.fill_(0xA5)
    for token in tokens:
        logits.fill_(-torch.inf)
        logits[:, token] = 0.0
        graph.replay()
        torch.testing.assert_close(
            output, torch.full_like(output, token), rtol=0, atol=0
        )
    if vocab_size == 65536:
        assert (captured != 0xA5).any()
        assert (eager == 0xA5).all()


@pytest.mark.parametrize("vocab_size", [65536, 151936])
@pytest.mark.parametrize("batch_size", [1, 4, 16, 32])
@pytest.mark.parametrize("use_indices", [False, True])
@pytest.mark.parametrize("offset", [(1 << 34) + 4, 17])
def test_logits_sampling_split_vocab_matches_single_cta(
    batch_size, vocab_size, use_indices, offset
):
    module = sampling.gen_sampling_module().build_and_load()
    generator = torch.Generator(device="cuda").manual_seed(42 + batch_size + vocab_size)
    num_rows = max(2, batch_size // 2) if use_indices else batch_size
    logits = torch.randn(
        num_rows, vocab_size, dtype=torch.float32, device="cuda", generator=generator
    )
    if num_rows >= 2:
        logits[-1].fill_(float("-inf"))
    indices = (
        torch.randint(
            0,
            num_rows,
            (batch_size,),
            dtype=torch.int32,
            device="cuda",
            generator=generator,
        )
        if use_indices
        else None
    )
    ref = torch.empty(batch_size, dtype=torch.int32, device="cuda")
    opt = torch.empty(batch_size, dtype=torch.int32, device="cuda")
    workspace = torch.full(
        (sampling._SPLIT_VOCAB_WORKSPACE_BYTES,),
        0xA5,
        dtype=torch.uint8,
        device="cuda",
    )
    module.sampling_from_logits(
        logits, ref, indices, True, None, 12345, None, offset, None
    )
    module.sampling_from_logits(
        logits, opt, indices, True, None, 12345, None, offset, workspace
    )
    assert (workspace != 0xA5).any(), "split-vocab path did not write to workspace"
    assert torch.equal(opt, ref)


@pytest.mark.parametrize("deterministic", [False, True])
def test_logits_sampling_split_vocab_nan_in_later_split(deterministic):
    module = sampling.gen_sampling_module().build_and_load()
    logits = torch.zeros((4, 131072), dtype=torch.float32, device="cuda")
    logits[:, 1] = float("inf")
    # A later split starts here. The same thread sees finite values after the NaN.
    later = 98304
    logits[0, later] = float("nan")
    logits[1, 0] = logits[1, later + 4] = float("nan")
    logits[2].fill_(float("nan"))
    expected = torch.tensor([later, later + 4, 131071, 1], device="cuda")
    workspace = torch.full(
        (sampling._SPLIT_VOCAB_WORKSPACE_BYTES,), 0xA5, dtype=torch.uint8, device="cuda"
    )
    output = torch.empty(4, dtype=torch.int32, device="cuda")
    for scratch in (None, workspace):
        output.fill_(-1)
        module.sampling_from_logits(
            logits, output, None, deterministic, None, 12345, None, 16, scratch
        )
        assert torch.equal(output, expected)
    assert (workspace != 0xA5).any(), "split-vocab path did not write to workspace"


def test_logits_sampling_split_vocab_gate():
    module = sampling.gen_sampling_module().build_and_load()
    threads = 1024 if torch.cuda.get_device_capability()[0] >= 8 else 512
    workspace = torch.empty(
        sampling._SPLIT_VOCAB_WORKSPACE_BYTES, dtype=torch.uint8, device="cuda"
    )
    cases = [
        (32, 65536, True),
        (33, 65536, False),
        (40, 65536, False),
        (48, 98304, False),
        (4, 32000, threads == 512),
    ]
    # Last non-splitting and first splitting vocab of each vector width.
    for width in (1, 2, 4):
        boundary = 15 * threads * width
        cases.append((4, boundary if width == 4 else boundary - width, False))
        cases.append((4, boundary + width, True))
    for batch, vocab, expected in cases:
        scratch = sampling._split_vocab_workspace(workspace.device, batch, vocab)
        assert (scratch is not None) == expected, (batch, vocab)
        # Offer scratch even for rejected shapes to check the C++ gate independently.
        logits = torch.zeros(batch, vocab, dtype=torch.float32, device="cuda")
        output = torch.empty(batch, dtype=torch.int32, device="cuda")
        workspace.fill_(0xA5)
        module.sampling_from_logits(
            logits, output, None, True, None, 12345, None, 16, workspace
        )
        assert (workspace != 0xA5).any().item() == expected, (batch, vocab)


def test_logits_sampling_eager_workspace_per_stream():
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    workspaces = []
    results = []
    for stream, token in zip(streams, (0, 65535), strict=True):
        with torch.cuda.stream(stream):
            logits = torch.full((4, 65536), -torch.inf, device="cuda")
            logits[:, token] = 0
            workspace = sampling._split_vocab_workspace(logits.device, 4, 65536)
            assert workspace.numel() == 32 * 32 * 8
            workspaces.append(workspace)
            for batch in (4, 1):
                workspace.fill_(0xA5)
                output = flashinfer.sampling_from_logits(
                    logits[:batch], seed=12345, offset=16
                )
                assert (
                    sampling._split_vocab_workspace(logits.device, batch, 65536)
                    is workspace
                )
                results.append((output, token, (workspace != 0xA5).any()))

    assert workspaces[0].data_ptr() != workspaces[1].data_ptr()
    for stream in streams:
        torch.cuda.current_stream().wait_stream(stream)
    for output, token, written in results:
        assert written
        assert output.tolist() == [token] * output.numel()
