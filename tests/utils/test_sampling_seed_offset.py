"""
Copyright (c) 2026 by FlashInfer team.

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

"""Cover request-local RNG replay, broadcast compatibility, and generator reservations."""

from functools import partial

import pytest
import torch

from flashinfer import sampling


SAMPLERS = [
    "logits",
    "probs",
    "top_k",
    "top_p",
    "min_p",
    "top_k_top_p",
    "top_k_top_p_logits",
    "top_k_top_p_sequential",
    "top_k_top_p_logits_sequential",
]
RNG_SHAPES = [(4, 4), (1, 4), (4, 1)]
# These widths reach SM90 split-row dispatch with scalar/broadcast RNG.
SPLIT_ROW_SAMPLERS = ["top_k", "top_p", "top_k_top_p"]
SAMPLER_VOCAB_SIZES = [(name, 257) for name in SAMPLERS] + [
    (name, vocab_size) for name in SPLIT_ROW_SAMPLERS for vocab_size in [32000, 151936]
]


def _sampler(name, indexed, vocab_size=257):
    """Build reproducible distributions for indexed and direct sampling paths."""
    generator = torch.Generator(device="cuda").manual_seed(42)
    logits = torch.randn(
        3 if indexed else 4, vocab_size, device="cuda", generator=generator
    )
    probs = torch.softmax(logits, dim=-1)
    # RNG arrays describe output rows, including repeated/gathered input rows.
    indices = (
        torch.tensor([2, 0, 2, 1], device="cuda", dtype=torch.int32)
        if indexed
        else None
    )
    common = {"indices": indices, "deterministic": True}
    if name == "logits":
        return partial(sampling.sampling_from_logits, logits, **common)
    if name == "probs":
        return partial(sampling.sampling_from_probs, probs, **common)
    if name == "top_k":
        return partial(sampling.top_k_sampling_from_probs, probs, 100, **common)
    if name == "top_p":
        return partial(sampling.top_p_sampling_from_probs, probs, 0.8, **common)
    if name == "min_p":
        return partial(sampling.min_p_sampling_from_probs, probs, 0.1, **common)
    function = (
        sampling.top_k_top_p_sampling_from_logits
        if "logits" in name
        else sampling.top_k_top_p_sampling_from_probs
    )
    return partial(
        function,
        logits if "logits" in name else probs,
        100,
        0.8,
        filter_apply_order="top_k_first" if name.endswith("sequential") else "joint",
        **common,
    )


def _rng_tensors(seed_size, offset_size, dtype):
    """Create broadcast or per-request RNG keys in the requested integer dtype."""
    seeds = [17, 324, 907, 1049][:seed_size]
    offsets = [0, 128, 512, 1024][:offset_size]
    return (
        torch.tensor(seeds, dtype=dtype, device="cuda"),
        torch.tensor(offsets, dtype=dtype, device="cuda"),
    )


def _select_rows(sample, rows):
    """Select output rows without changing their input distributions."""
    kwargs = dict(sample.keywords)
    if kwargs.get("indices") is not None:
        kwargs["indices"] = kwargs["indices"][rows].contiguous()
        args = sample.args
    else:
        args = tuple(
            arg[rows].contiguous() if isinstance(arg, torch.Tensor) else arg
            for arg in sample.args
        )
    return partial(sample.func, *args, **kwargs)


def _assert_rng_reference(sample, actual, seed, offset):
    """Check exact replay across singleton, reordered, and smaller batches."""
    # Per-row tensor keys identify requests even when sampled alone.
    seeds = seed.cpu().tolist()
    offsets = offset.cpu().tolist()
    outputs = actual if isinstance(actual, tuple) else (actual,)
    for row in range(4):
        seed_row = 0 if len(seeds) == 1 else row
        offset_row = 0 if len(offsets) == 1 else row
        expected = _select_rows(sample, [row])(
            seed=seed[seed_row : seed_row + 1],
            offset=offset[offset_row : offset_row + 1],
        )
        references = expected if isinstance(expected, tuple) else (expected,)
        for output, reference in zip(outputs, references, strict=True):
            torch.testing.assert_close(output[row], reference[0], rtol=0, atol=0)
    for rows in ([3, 1, 0, 2], [0, 1], [3, 1], [2]):
        selected = _select_rows(sample, rows)(
            # PyTorch does not implement CUDA advanced indexing for uint64.
            seed=seed.view(torch.int64)[rows].view(seed.dtype)
            if len(seeds) > 1
            else seed,
            offset=offset.view(torch.int64)[rows].view(offset.dtype)
            if len(offsets) > 1
            else offset,
        )
        selected = selected if isinstance(selected, tuple) else (selected,)
        for output, reordered in zip(outputs, selected, strict=True):
            torch.testing.assert_close(output[rows], reordered, rtol=0, atol=0)


@pytest.mark.parametrize("name,vocab_size", SAMPLER_VOCAB_SIZES)
@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("dtype", [torch.int64, torch.uint64])
@pytest.mark.parametrize("seed_size,offset_size", RNG_SHAPES)
def test_sampling_row_seed_offset(
    name, vocab_size, indexed, dtype, seed_size, offset_size
):
    """Tensor RNG keys must follow requests independently of batch layout."""
    sample = _sampler(name, indexed, vocab_size)
    seed, offset = _rng_tensors(seed_size, offset_size, dtype)
    actual = sample(seed=seed, offset=offset)
    _assert_rng_reference(sample, actual, seed, offset)


def _chain_sampler(reject_at):
    """Build draft distributions with a controlled rejection position."""
    # Deterministically accept draft token 0 until reject_at, then sample a
    # replacement. reject_at=3 exercises the all-accepted final-token draw.
    draft = torch.zeros(4, 3, 257, device="cuda")
    draft[:, :, 0] = 1
    target = torch.full((4, 4, 257), 1 / 256, device="cuda")
    target[:, :, 0] = 0
    target[:, :reject_at] = draft[:, :reject_at]
    draft_ids = torch.zeros(4, 3, dtype=torch.int32, device="cuda")
    return partial(
        sampling.chain_speculative_sampling,
        draft,
        draft_ids,
        target,
        deterministic=True,
    )


@pytest.mark.parametrize("reject_at", [0, 1, 3])
@pytest.mark.parametrize("dtype", [torch.int64, torch.uint64])
@pytest.mark.parametrize("seed_size,offset_size", RNG_SHAPES)
def test_chain_sampling_row_seed_offset(reject_at, dtype, seed_size, offset_size):
    """Speculative acceptance and replacement draws must be batch-invariant."""
    sample = _chain_sampler(reject_at)
    seed, offset = _rng_tensors(seed_size, offset_size, dtype)
    actual = sample(seed=seed, offset=offset)
    _assert_rng_reference(sample, actual, seed, offset)


@pytest.mark.parametrize("name,vocab_size", [*SAMPLER_VOCAB_SIZES, ("chain", 257)])
@pytest.mark.parametrize("seed_size,offset_size", [(4, 4), (1, 1)])
def test_sampling_rng_tensor_cuda_graph(name, vocab_size, seed_size, offset_size):
    """Graph replay must preserve per-row keys and legacy broadcast draws."""
    sample = _chain_sampler(1) if name == "chain" else _sampler(name, True, vocab_size)
    seed, offset = _rng_tensors(seed_size, offset_size, torch.int64)
    sample(seed=seed, offset=offset)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = sample(seed=seed, offset=offset)
    for update in (0, 1):
        seed.add_(update * 1234567)
        offset.add_(update * 256)
        graph.replay()
        if seed_size == offset_size == 1:
            expected = sample(seed=seed.item(), offset=offset.item())
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        else:
            _assert_rng_reference(sample, actual, seed, offset)


@pytest.mark.parametrize(
    "name,indexed,vocab_size",
    [
        (name, indexed, vocab_size)
        for name, vocab_size in SAMPLER_VOCAB_SIZES
        for indexed in (False, True)
    ]
    + [("chain", False, 257)],
)
@pytest.mark.parametrize("dtype", [torch.int64, torch.uint64])
@pytest.mark.parametrize("repeat_distribution", [False, True])
def test_broadcast_rng_matches_scalar(
    name, indexed, vocab_size, dtype, repeat_distribution
):
    """Broadcast tensors must preserve scalar draws for every output row."""
    sample = (
        _chain_sampler(1) if name == "chain" else _sampler(name, indexed, vocab_size)
    )
    # Cover identical distributions (the original collapse to one token) and
    # distinct distributions (the same-quantile correlation hidden by that test).
    rows = [2] * 64 if repeat_distribution else list(range(4)) * 16
    sample = _select_rows(sample, rows)
    seed, offset = 17, 128
    expected = sample(seed=seed, offset=offset)
    actual = sample(
        seed=torch.tensor([seed], device="cuda", dtype=dtype),
        offset=torch.tensor([offset], device="cuda", dtype=dtype),
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("name", SPLIT_ROW_SAMPLERS)
@pytest.mark.parametrize("vocab_size", [32000, 151936])
@pytest.mark.parametrize("batch_size", [64, 512])
def test_request_rng_across_split_row_dispatch_boundary(name, vocab_size, batch_size):
    """Changing the batch-dependent cluster layout must not change a request's draw."""
    sample = _sampler(name, False, vocab_size)
    seed, offset = _rng_tensors(4, 4, torch.int64)
    expected = sample(seed=seed, offset=offset)
    rows = torch.arange(batch_size, device="cuda") % 4
    actual = _select_rows(sample, rows)(seed=seed[rows], offset=offset[rows])
    torch.testing.assert_close(actual, expected[rows], rtol=0, atol=0)


@pytest.mark.parametrize("name", ["seed", "offset"])
@pytest.mark.parametrize("size", [0, 2, 5])
def test_sampling_rng_tensor_ffi_rejects_invalid_length(name, size):
    """Reject malformed RNG tensors at the FFI boundary before kernel launch."""
    # Exercise the FFI boundary directly, without the Python shape validator.
    module = sampling.gen_sampling_module().build_and_load()
    logits = torch.zeros(3, 257, device="cuda")
    indices = torch.tensor([2, 0, 2, 1], dtype=torch.int32, device="cuda")
    output = torch.empty(4, dtype=torch.int32, device="cuda")
    seed, offset = _rng_tensors(4, 4, torch.int64)
    invalid = torch.zeros(size, dtype=torch.int64, device="cuda")
    if name == "seed":
        seed = invalid
    else:
        offset = invalid
    with pytest.raises(RuntimeError, match=f"{name} tensor length must be 1 or 4"):
        module.sampling_from_logits(logits, output, indices, True, seed, 0, offset, 0)


@pytest.mark.parametrize("name", SAMPLERS)
@pytest.mark.parametrize("vocab_size", [256, 1026])
def test_sampling_row_rng_vectorization(name, vocab_size):
    """Preserve request-local draws across supported vectorized vocabulary widths."""
    # Cover vector widths 4 and 2 in addition to the width-1 (257) matrix.
    sample = _sampler(name, False, vocab_size)
    seed, offset = _rng_tensors(4, 4, torch.int64)
    _assert_rng_reference(sample, sample(seed=seed, offset=offset), seed, offset)


@pytest.mark.parametrize(
    "name", ["top_k_top_p_sequential", "top_k_top_p_logits_sequential"]
)
@pytest.mark.parametrize("tensor_top_k", [False, True])
def test_sampling_row_rng_top_k_fast_path(name, tensor_top_k):
    """The large-vocabulary top-k fast path must preserve request-local draws."""
    sample = _sampler(name, False, 65536)
    if tensor_top_k:
        # Keep the bound fixed across layouts while each request carries its own k.
        # Positional tensor arguments are gathered with the request by _select_rows.
        top_k = torch.tensor([8, 32, 64, 100], device="cuda", dtype=torch.int32)
        sample = partial(
            sample.func,
            sample.args[0],
            top_k,
            sample.args[2],
            **sample.keywords,
            top_k_max=100,
        )
    seed, offset = _rng_tensors(4, 4, torch.int64)
    _assert_rng_reference(sample, sample(seed=seed, offset=offset), seed, offset)


@pytest.mark.parametrize("name", [*SAMPLERS, "chain"])
def test_repeated_request_rng_replays_same_draw(name):
    """Duplicated request keys must replay exactly, including high unsigned bits."""
    sample = _chain_sampler(1) if name == "chain" else _sampler(name, True)
    # Duplicate a single logical request, including its RNG values. Distinct
    # output slots must not introduce hidden randomness for this request.
    sample = _select_rows(sample, [2, 2, 2, 2])
    seed = torch.full((4,), 2**63 + 17, device="cuda", dtype=torch.uint64)
    offset = torch.full((4,), 2**32, device="cuda", dtype=torch.uint64)
    _assert_rng_reference(sample, sample(seed=seed, offset=offset), seed, offset)


@pytest.mark.parametrize("name", ["logits", "probs", "top_k", "top_p", "min_p"])
def test_adjacent_offsets_do_not_share_draws(name):
    """Neighboring request keys must not be shifted views of one RNG stream."""
    batch_size, vocab_size = 512, 4096
    logits = torch.zeros(batch_size, vocab_size, device="cuda")
    probs = torch.full_like(logits, 1 / vocab_size)
    functions = {
        "logits": partial(sampling.sampling_from_logits, logits),
        "probs": partial(sampling.sampling_from_probs, probs),
        "top_k": partial(sampling.top_k_sampling_from_probs, probs, 50),
        "top_p": partial(sampling.top_p_sampling_from_probs, probs, 0.8),
        "min_p": partial(sampling.min_p_sampling_from_probs, probs, 0.1),
    }
    sample = functions[name]
    seed = torch.tensor([17], device="cuda", dtype=torch.int64)
    offsets = torch.arange(batch_size, device="cuda", dtype=torch.int64)
    actual = sample(seed=seed, offset=offsets, deterministic=True)
    shifted = sample(seed=seed, offset=offsets + 1, deterministic=True)
    # Identical keys still replay, even when their output row changes.
    torch.testing.assert_close(shifted[:-1], actual[1:], rtol=0, atol=0)
    # Uniform top-k has expected duplicate rate 1/50; allow ample margin while
    # rejecting the excessive duplicates reported for shared rejection draws.
    assert (actual[1:] == actual[:-1]).float().mean().item() < 0.1
    if name == "logits":
        # Gumbel's vectorized draws must not slide across token coordinates.
        for delta in (1, 2, 3):
            shifted = sample(seed=seed, offset=offsets + delta, deterministic=True)
            assert (shifted == actual - delta).float().mean().item() < 0.02


@pytest.mark.parametrize("name", ["top_k_8", "top_k_50", "top_p", "min_p"])
def test_adjacent_offsets_rejection_sampling_matches_scalar_control(name):
    """Nonuniform proposals expose overlapping draws in rejection sampling."""
    batch_size, vocab_size = 8192, 4096
    generator = torch.Generator(device="cuda").manual_seed(42)
    logits = torch.randn(vocab_size, device="cuda", generator=generator)
    probs = logits.softmax(dim=-1).repeat(batch_size, 1)
    functions = {
        "top_k_8": partial(sampling.top_k_sampling_from_probs, probs, 8),
        "top_k_50": partial(sampling.top_k_sampling_from_probs, probs, 50),
        "top_p": partial(sampling.top_p_sampling_from_probs, probs, 0.8),
        "min_p": partial(sampling.min_p_sampling_from_probs, probs, 0.1),
    }
    sample = functions[name]
    offsets = torch.arange(batch_size, device="cuda", dtype=torch.int64)
    actual = sample(
        seed=torch.tensor([17], device="cuda", dtype=torch.int64),
        offset=offsets,
        deterministic=True,
    )
    control = sample(seed=17, offset=0, deterministic=True)
    actual_duplicates = (actual[1:] == actual[:-1]).float().mean().item()
    control_duplicates = (control[1:] == control[:-1]).float().mean().item()
    # Small top-k naturally repeats tokens often. Compare against independent
    # scalar subsequences rather than treating those collisions as RNG overlap.
    assert abs(actual_duplicates - control_duplicates) < 0.02, (
        f"{name}: tensor duplicate rate {actual_duplicates:.4f}, "
        f"scalar control {control_duplicates:.4f}"
    )


@pytest.mark.parametrize("use_default_generator", [False, True])
@pytest.mark.parametrize("seed", [0, 1234, (1 << 63) - 1, 1 << 63, (1 << 64) - 1])
@pytest.mark.parametrize(
    "initial_offset", [0, 128, (1 << 63) - 256, 1 << 63, (1 << 64) - 4]
)
def test_generator_reservation_state(use_default_generator, seed, initial_offset):
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.random.fork_rng(devices=[device.index]):
        generator = (
            torch.cuda.default_generators[device.index]
            if use_default_generator
            else torch.Generator(device=device)
        )
        generator.manual_seed(seed)
        generator.set_offset(initial_offset)
        expected = torch.Generator(device=device)
        expected.set_state(generator.get_state())
        for increment in (0, 1, 3, 4, 5, 17, 128):
            # The state-tensor representation is the pre-optimization contract,
            # including signed seed/offset bits and uint64 offset wraparound.
            expected_seed, expected_offset = map(
                int, expected.get_state().view(torch.int64)
            )
            next_offset = expected_offset + (increment + 3) // 4 * 4
            expected.set_state(
                torch.tensor([expected_seed, next_offset], dtype=torch.int64).view(
                    torch.uint8
                )
            )
            actual = sampling.get_seed_and_offset(
                increment, None if use_default_generator else generator, device
            )
            assert actual == (expected_seed, expected_offset)
            torch.testing.assert_close(
                generator.get_state(), expected.get_state(), rtol=0, atol=0
            )


@pytest.mark.parametrize(
    "initial_offset,increment", [((1 << 63) - 4, 1), ((1 << 63) - 8, 5)]
)
def test_generator_reservation_overflow_preserves_state(initial_offset, increment):
    generator = torch.Generator(device="cuda").manual_seed(1234)
    generator.set_offset(initial_offset)
    state = generator.get_state()
    with pytest.raises((RuntimeError, ValueError), match="[Oo]verflow"):
        sampling.get_seed_and_offset(increment, generator)
    torch.testing.assert_close(generator.get_state(), state, rtol=0, atol=0)


@pytest.mark.parametrize("name", [*SAMPLERS, "chain"])
@pytest.mark.parametrize("use_default_generator", [False, True])
@pytest.mark.parametrize("seed", [1234, (1 << 64) - 1])
def test_sampling_generator_cuda_graph(monkeypatch, name, use_default_generator, seed):
    device = torch.device("cuda", torch.cuda.current_device())
    sample = _chain_sampler(1) if name == "chain" else _sampler(name, True)
    sample(seed=1234, offset=0)  # Compile before capture.
    torch.cuda.synchronize(device)
    reservations = []
    reserve = sampling.get_seed_and_offset

    def record_reservation(increment, generator=None, device=None):
        assert torch.cuda.is_current_stream_capturing()
        result = reserve(increment, generator, device)
        reservations.append(result)
        return result

    monkeypatch.setattr(sampling, "get_seed_and_offset", record_reservation)
    with torch.random.fork_rng(devices=[device.index]):
        generator = (
            torch.cuda.default_generators[device.index]
            if use_default_generator
            else torch.Generator(device=device)
        )
        generator.manual_seed(seed)
        generator.set_offset(128)
        graph = torch.cuda.CUDAGraph()
        if not use_default_generator:
            # PyTorch 2.13 requires explicit generators to be registered before capture.
            graph.register_generator_state(generator)
        try:
            with torch.cuda.graph(graph):
                outputs = [
                    sample(generator=None if use_default_generator else generator)
                    for _ in range(2)
                ]
            assert len(reservations) == 2
            assert reservations[1][1] > reservations[0][1]
            # Check the actual ranges chosen during capture: PyTorch versions
            # differ in their capture-time generator offset bookkeeping.
            for _ in range(3):
                graph.replay()
                for output, (captured_seed, captured_offset) in zip(
                    outputs, reservations, strict=True
                ):
                    expected = sample(seed=captured_seed, offset=captured_offset)
                    torch.testing.assert_close(output, expected, rtol=0, atol=0)
            assert len(reservations) == 2  # Replay must not reserve on the host.
        finally:
            graph.reset()


@pytest.mark.parametrize("name", [*SAMPLERS, "chain"])
@pytest.mark.parametrize("use_default_generator", [False, True])
@pytest.mark.parametrize("seed", [1234, (1 << 64) - 1])
def test_sampling_generator_matches_explicit_rng(name, use_default_generator, seed):
    device = torch.device("cuda", torch.cuda.current_device())
    sample = _chain_sampler(1) if name == "chain" else _sampler(name, True)
    with torch.random.fork_rng(devices=[device.index]):
        generator = (
            torch.cuda.default_generators[device.index]
            if use_default_generator
            else torch.Generator(device=device)
        )
        generator.manual_seed(seed)
        generator.set_offset(128)
        actual = sample(generator=None if use_default_generator else generator)
        signed_seed = seed if seed < 1 << 63 else seed - (1 << 64)
        expected = sample(seed=signed_seed, offset=128)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
