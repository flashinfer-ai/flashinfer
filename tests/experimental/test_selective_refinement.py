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

Tests of the vocabulary heads of flashinfer.experimental.selective_refinement:
the selective head (flashinfer.gemm.selective_topk_head) and the dense head
(flashinfer.gemm.dense_topk_head).

The interval arithmetic and the argument checks run on the CPU. The kernel
tests need an SM100 GPU with Triton and CuTe DSL installed. The reference of
the selective head is its own rescoring kernel run over every vocabulary row
(``_run_all_rows``): score bits, token ids and order must be equal. The
comparison with the dense path (BF16 ``F.linear`` and
``flashinfer.top_k``) uses a tolerance of one BF16 step because the two
accumulate in a different order, and prints how many scores differ in bits.

The dense head with the ``F.linear`` projection must equal ``F.linear`` followed
by a stable sort in scores, token ids and order. With the DeepGEMM projection
(skipped unless ``deep_gemm`` is installed) the grouped top-k must be exact on
the logits DeepGEMM wrote, and the difference from the ``F.linear`` logits is
printed.
"""

import importlib.util

import pytest
import torch
import torch.nn.functional as F

import flashinfer
from flashinfer.experimental.selective_refinement.bank import (
    SCALE_LIMIT,
    build_bank,
    hidden_norm_reference,
    interval_reference,
)
from flashinfer.gemm import dense_topk_head, selective_topk_head

pytestmark = pytest.mark.filterwarnings(
    "ignore::flashinfer.api_logging.ExperimentalWarning"
)

ERR_CAPACITY, ERR_LIVE_ROWS, ERR_TOO_FEW, ERR_POSITIVE_PENALTY = 1, 2, 4, 8


def _sm100_ready() -> bool:
    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability() != (10, 0):
        return False
    return all(importlib.util.find_spec(name) for name in ("triton", "cutlass"))


requires_sm100 = pytest.mark.skipif(
    not _sm100_ready(), reason="needs an SM100 GPU with Triton and CuTe DSL"
)


def _hidden(weight, rows, seed):
    """Hidden states close to one weight row each, so a few scores stand out."""
    gen = torch.Generator(device=weight.device).manual_seed(seed)
    vocab, depth = weight.shape
    peaks = torch.randint(0, vocab, (rows,), generator=gen, device=weight.device)
    noise = torch.randn(rows, depth, generator=gen, device=weight.device)
    return (weight[peaks].float() * 40 + noise).to(torch.bfloat16)


def _inputs(vocab, depth, rows, seed=0, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(seed)
    weight = torch.randn(vocab, depth, generator=gen, device=device) * 0.02
    weight = weight.to(torch.bfloat16)
    return weight, _hidden(weight, rows, seed + 1000)


def _snapshot(result):
    return result.values.clone(), result.ids.clone(), bool(result.fell_back)


def _assert_same(got, expected):
    assert torch.equal(got[0].view(torch.int32), expected[0].view(torch.int32))
    assert torch.equal(got[1], expected[1])


def _assert_ordered(values, ids):
    """Scores descend and equal scores are in ascending token id order."""
    assert bool((values[:, :-1] >= values[:, 1:]).all())
    tied = values[:, :-1] == values[:, 1:]
    assert bool((ids[:, :-1] < ids[:, 1:])[tied].all())


def _dense_topk(hidden, weight, k, penalty=None):
    """Top-k of the dense path, ties in ascending token id order."""
    scores = F.linear(hidden, weight).float()
    if penalty is not None:
        scores = scores + penalty
    values, ids = torch.sort(scores, dim=1, descending=True, stable=True)
    return scores, values[:, :k], ids[:, :k]


def _assert_close_to_dense(got, hidden, weight, k, penalty=None, label=""):
    """Each returned score is within one BF16 step of the dense score of its
    token, and no dense score beyond that step is missing from the result."""
    scores, dense_values, dense_ids = _dense_topk(hidden, weight, k, penalty)
    values, ids = got[0], got[1]
    step = 2.0**-7
    at_ids = scores.gather(1, ids)
    assert bool(((values - at_ids).abs() <= step * at_ids.abs() + 1e-6).all())
    floor = dense_values[:, -1:]
    assert bool((values[:, -1:] >= floor - step * floor.abs() - 1e-6).all())
    print(
        f"dense comparison {label}: {int((values != dense_values).sum())} of "
        f"{values.numel()} scores and {int((ids != dense_ids).sum())} of "
        f"{ids.numel()} ids differ from BF16 F.linear with a stable sort"
    )


# ---------------------------------------------------------------------------
# CPU: interval arithmetic and argument checks
# ---------------------------------------------------------------------------


def _cpu_scores(weight, hidden):
    """Screen output and BF16 scores computed with FP32 accumulation."""
    bank = build_bank(weight)
    screen = (bank.codes.float() @ hidden.float().T).to(torch.bfloat16)
    lower, upper = interval_reference(
        screen, bank.scale, bank.row_factor, hidden_norm_reference(hidden)
    )
    fp32 = (weight.float() @ hidden.float().T).to(torch.bfloat16).float()
    fp64 = (weight.double() @ hidden.double().T).to(torch.bfloat16).float()
    return lower, upper, fp32, fp64


@pytest.mark.cpu_only
@pytest.mark.parametrize("hidden_gain", [1.0, 1.0e3, 1.0e-3])
def test_intervals_enclose_scores(hidden_gain):
    weight, hidden = _inputs(1024, 256, 16, seed=1, device="cpu")
    weight = weight.float()
    # Rows that stress the quantization: one large entry among small ones, a
    # zero row, a constant row, and a row at the largest supported magnitude.
    weight[0] = 1.0e-4
    weight[0, 3] = 3.0
    weight[1] = 0.0
    weight[2] = 0.5
    weight[3] *= 127.0 * SCALE_LIMIT / float(weight[3].abs().max()) * 0.99
    weight = weight.to(torch.bfloat16)
    hidden = (hidden.float() * hidden_gain).to(torch.bfloat16)
    hidden[5] = 0.0
    lower, upper, fp32, fp64 = _cpu_scores(weight, hidden)
    for scores in (fp32, fp64):
        assert bool((lower <= scores).all())
        assert bool((scores <= upper).all())


@pytest.mark.cpu_only
def test_cutoff_keeps_every_top_k_row_and_ties():
    k, tile = 8, 128
    weight, hidden = _inputs(2048, 256, 8, seed=2, device="cpu")
    # Duplicate rows give exact ties. The copy of the third best row moves the
    # row at index k - 2 to the last slot, where its two copies tie with it.
    order = (weight.float() @ hidden[0].float()).argsort(descending=True)
    weight[5] = weight[order[2]]
    weight[1500] = weight[order[k - 2]]
    weight[1501] = weight[order[k - 2]]
    lower, upper, scores, _ = _cpu_scores(weight, hidden)
    # A tile's largest lower limit proves one score at or above it. The k-th
    # largest of these over distinct tiles is at or below the k-th score.
    witness = lower.reshape(-1, tile, lower.shape[1]).amax(dim=1)
    cutoff = witness.topk(k, dim=0).values[-1]
    kth = scores.topk(k, dim=0).values[-1]
    assert bool((cutoff <= kth).all())
    needed = scores >= kth[None, :]
    assert int(needed[:, 0].sum()) > k  # the tie at the edge is present
    assert bool((upper >= cutoff[None, :])[needed].all())


@pytest.mark.cpu_only
def test_build_bank_rejects_unsupported_weight():
    weight = torch.zeros(4, 128, dtype=torch.bfloat16)
    weight[0, 0] = 2.0 * 127.0 * SCALE_LIMIT
    with pytest.raises(ValueError, match="magnitude"):
        build_bank(weight)
    weight[0, 0] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        build_bank(weight)


@pytest.mark.cpu_only
def test_prepare_rejects_bad_arguments_before_loading_kernels():
    weight = torch.zeros(4096, 128, dtype=torch.bfloat16)
    assert selective_topk_head.is_experimental
    with pytest.raises(ValueError, match="2-D"):
        selective_topk_head(weight[0], 4, 8)
    with pytest.raises(ValueError, match="BF16"):
        selective_topk_head(weight.float(), 4, 8)
    with pytest.raises(ValueError, match="contiguous"):
        selective_topk_head(weight[:, ::2], 4, 8)
    for k in (0, 65, True, 4.0):
        with pytest.raises(ValueError, match="k must be"):
            selective_topk_head(weight, k, 8)
    for rows in (0, 129, 8.0):
        with pytest.raises(ValueError, match="max_batch_size"):
            selective_topk_head(weight, 4, rows)
    with pytest.raises(ValueError, match="CUDA"):
        selective_topk_head(weight, 4, 8)


# ---------------------------------------------------------------------------
# SM100: kernels
# ---------------------------------------------------------------------------

VOCAB, DEPTH = 32768, 512


@pytest.fixture(scope="module")
def head32():
    """Head for 32 rows and k = 20 with its inputs, shared by several tests."""
    weight, hidden = _inputs(VOCAB, DEPTH, 32, seed=3)
    return selective_topk_head(weight, 20, 32), weight, hidden


@requires_sm100
@pytest.mark.parametrize(
    "vocab,depth,rows,k",
    [
        (VOCAB, DEPTH, 1, 20),
        (VOCAB, DEPTH, 32, 1),
        (VOCAB, DEPTH, 70, 20),
        (VOCAB, 1024, 96, 64),
        (VOCAB + 37, DEPTH, 128, 20),
        (248320, 4096, 96, 20),
    ],
)
def test_selective_equals_all_rows_reference(vocab, depth, rows, k):
    weight, hidden = _inputs(vocab, depth, rows, seed=rows)
    head = selective_topk_head(weight, k, rows)
    selective = _snapshot(head.run(hidden))
    kept = head.stats()["rows_kept"]
    full = _snapshot(head._run_all_rows(hidden))
    assert not selective[2] and not full[2]
    assert selective[0].shape == (rows, k) and selective[1].shape == (rows, k)
    _assert_same(selective, full)
    _assert_ordered(*selective[:2])
    assert kept < head.stats()["rows_kept"]  # the screen dropped rows
    _assert_close_to_dense(
        selective, hidden, weight, k, label=f"V={vocab} D={depth} rows={rows} k={k}"
    )


@requires_sm100
def test_matches_flashinfer_top_k_on_dense_logits(head32):
    head, weight, hidden = head32
    got = _snapshot(head.run(hidden))
    logits = F.linear(hidden, weight).float()
    values, ids = flashinfer.top_k(
        logits,
        head.k,
        sorted=True,
        deterministic=True,
        tie_break=flashinfer.topk.TopKTieBreak.SMALL,
    )
    step = 2.0**-7
    assert bool(((got[0] - values).abs() <= step * values.abs() + 1e-6).all())
    print(
        f"flashinfer.top_k comparison: {int((got[0] != values).sum())} of "
        f"{values.numel()} scores and {int((got[1] != ids).sum())} of "
        f"{ids.numel()} ids differ"
    )


@requires_sm100
def test_padding_rows_do_not_change_live_rows(head32):
    head, weight, hidden = head32
    live = 19
    expected = _snapshot(head._run_all_rows(hidden))
    dirty = hidden.clone()
    dirty[live:] = float("nan")
    dirty[-1] = 1.0e4
    for run in (head.run, head._run_all_rows):
        got = _snapshot(run(dirty, live_rows=live))
        assert not got[2]
        assert got[0].shape[0] == live
        _assert_same(got, (expected[0][:live], expected[1][:live]))
    count = torch.tensor(live, dtype=torch.int32, device="cuda")
    got = _snapshot(head.run(dirty, live_rows=count))
    assert not got[2] and got[0].shape[0] == 32
    _assert_same(
        (got[0][:live], got[1][:live]), (expected[0][:live], expected[1][:live])
    )
    assert bool((got[1][live:] == 0).all())
    assert bool((got[0][live:, 1:] == float("-inf")).all())


@requires_sm100
def test_penalty_is_added_before_selection(head32):
    head, weight, hidden = head32
    plain = _snapshot(head.run(hidden))
    penalty = torch.zeros(32, VOCAB, device="cuda")
    # Ban the three best tokens of every row and lower the next three.
    penalty.scatter_(1, plain[1][:, :3], float("-inf"))
    penalty.scatter_(1, plain[1][:, 3:6], -0.75)
    selective = _snapshot(head.run(hidden, penalty))
    full = _snapshot(head._run_all_rows(hidden, penalty))
    assert not selective[2] and not full[2]
    _assert_same(selective, full)
    _assert_ordered(*selective[:2])
    banned = (selective[1][:, :, None] == plain[1][:, None, :3]).any()
    assert not bool(banned)
    _assert_close_to_dense(selective, hidden, weight, head.k, penalty, "with penalty")
    # One penalty row shared by the batch (row stride 0) gives the same result
    # as its materialized copy.
    shared = torch.zeros(1, VOCAB, device="cuda")
    shared[0, plain[1][0, :4]] = -2.0
    expanded = _snapshot(head.run(hidden, shared.expand(32, VOCAB)))
    copied = _snapshot(head.run(hidden, shared.repeat(32, 1)))
    assert not expanded[2]
    _assert_same(expanded, copied)


@requires_sm100
def test_penalty_is_not_read_for_padded_rows():
    """The head pads a batch of 12 rows to 16, and the penalty has 12 rows.

    The penalty is the first 12 rows of a 16-row tensor, so a load for rows 12
    to 15 would read the positive values stored there.
    """
    rows, padded, k = 12, 16, 20
    weight, hidden = _inputs(VOCAB, DEPTH, rows, seed=11)
    head = selective_topk_head(weight, k, rows)
    plain = _snapshot(head.run(hidden))
    backing = torch.full((padded, VOCAB), 1.0, device="cuda")
    backing[:rows] = 0.0
    backing[:rows].scatter_(1, plain[1][:, :3], -0.75)
    penalty = backing[:rows]
    compact = penalty.clone()
    for run in (head.run, head._run_all_rows):
        expected = _snapshot(run(hidden, compact))
        got = _snapshot(run(hidden, penalty))
        assert not got[2] and not expected[2]
        _assert_same(got, expected)
    # The last call scored every vocabulary row for all 16 rows. The padded
    # hidden states are zero, so their scores are zero unless a penalty was
    # added to them.
    assert not bool(head._scores[rows:].any())


@requires_sm100
def test_ties_are_ordered_by_token_id():
    k = 20
    weight, hidden = _inputs(VOCAB, DEPTH, 8, seed=4)
    order = F.linear(hidden[:1], weight).float()[0].argsort(descending=True)
    inside, edge = int(order[2]), int(order[k - 3])
    outside = [int(t) for t in order[4 * k :: 997][:6]]
    # Two copies of a row inside the top k, and four copies of a row near its
    # end: the copies are equal in score and at least one falls outside.
    weight[outside[0]] = weight[inside]
    weight[outside[1]] = weight[inside]
    for token in outside[2:]:
        weight[token] = weight[edge]
    head = selective_topk_head(weight, k, 8)
    selective = _snapshot(head.run(hidden))
    full = _snapshot(head._run_all_rows(hidden))
    assert not selective[2] and not full[2]
    _assert_same(selective, full)
    _assert_ordered(*selective[:2])
    row = selective[1][0].tolist()
    for group in ([inside] + outside[:2], [edge] + outside[2:]):
        group = sorted(group)
        present = [token in row for token in group]
        # The members that made it are the smallest token ids of the group.
        assert present == sorted(present, reverse=True)
        positions = [row.index(token) for token in group if token in row]
        assert positions == list(range(positions[0], positions[0] + len(positions)))
    assert all(token in row for token in [inside] + outside[:2])
    edge_group = sorted([edge] + outside[2:])
    assert 0 < sum(token in row for token in edge_group) < len(edge_group)

    # Zero hidden states make every score equal: the result is tokens 0..k-1.
    flat = _snapshot(head.run(torch.zeros_like(hidden)))
    assert not flat[2]
    assert bool((flat[0] == 0).all())
    assert torch.equal(flat[1], torch.arange(k, device="cuda").expand(8, k))


@requires_sm100
def test_fallback_flag_and_dense_rerun():
    k, rows = 20, 32
    weight, hidden = _inputs(VOCAB, DEPTH, rows, seed=5)
    reference = selective_topk_head(weight, k, rows)
    dense = dense_topk_head(weight, k, rows, projection="torch")
    expected = _snapshot(reference.run(hidden))
    assert not expected[2]

    # A row list longer than max_candidates: every score is equal, so the
    # screen keeps the whole vocabulary.
    small = selective_topk_head(weight, k, rows, max_candidates=VOCAB // 2)
    assert not _snapshot(small.run(hidden))[2]
    _assert_same(_snapshot(small.run(hidden)), expected)
    flat = torch.zeros_like(hidden)
    assert _snapshot(small.run(flat))[2]
    assert small.stats()["error_bits"] & ERR_CAPACITY
    recovered = _snapshot(small._run_all_rows(flat))
    assert not recovered[2]
    _assert_same(recovered, _snapshot(reference.run(flat)))
    # The rerun on the dense head gives the same tokens.
    rerun = _snapshot(dense.run(flat))
    assert not rerun[2]
    assert bool((rerun[0] == 0).all())
    assert torch.equal(rerun[1], recovered[1])
    # The flag clears on the next call that needs no fallback.
    again = _snapshot(small.run(hidden))
    assert not again[2]
    _assert_same(again, expected)

    # A positive penalty invalidates the upper limits of the screen. The dense
    # head and the all-rows reference accept it.
    penalty = torch.zeros(rows, VOCAB, device="cuda")
    penalty[:, 7] = 5.0
    assert _snapshot(reference.run(hidden, penalty))[2]
    assert reference.stats()["error_bits"] & ERR_POSITIVE_PENALTY
    _assert_equals_dense(
        _snapshot(dense.run(hidden, penalty)),
        hidden,
        weight,
        k,
        penalty,
        "positive penalty",
    )
    full = _snapshot(reference._run_all_rows(hidden, penalty))
    assert not full[2]
    _assert_ordered(*full[:2])
    _assert_close_to_dense(full, hidden, weight, k, penalty, "positive penalty")

    # A live row count outside [1, max_batch_size].
    for count in (0, rows + 1):
        live = torch.tensor(count, dtype=torch.int32, device="cuda")
        assert _snapshot(reference.run(hidden, live_rows=live))[2]
        assert reference.stats()["error_bits"] & ERR_LIVE_ROWS
    # The limit is max_batch_size, also in a head that pads its batch to a
    # multiple of 8 rows.
    odd = selective_topk_head(weight, k, rows - 2)
    live = torch.tensor(rows - 1, dtype=torch.int32, device="cuda")
    assert _snapshot(odd.run(hidden[: rows - 2].contiguous(), live_rows=live))[2]
    assert odd.stats()["error_bits"] & ERR_LIVE_ROWS

    # Fewer than k finite scores in a row.
    penalty = torch.full((rows, VOCAB), float("-inf"), device="cuda")
    penalty[:, : k - 1] = 0.0
    for run in (reference.run, reference._run_all_rows):
        assert _snapshot(run(hidden, penalty))[2]
        assert reference.stats()["error_bits"] & ERR_TOO_FEW
    assert not _snapshot(reference.run(hidden))[2]
    # The dense head sets no flag for this input. The row ends in -inf scores.
    short = _snapshot(dense.run(hidden, penalty))
    assert not short[2]
    assert bool(torch.isfinite(short[0][:, : k - 1]).all())
    assert bool((short[0][:, k - 1] == float("-inf")).all())


@requires_sm100
def test_cuda_graph_replay_with_new_inputs():
    k, rows = 20, 48
    weight, hidden = _inputs(VOCAB, DEPTH, rows, seed=6)
    eager = selective_topk_head(weight, k, rows)
    head = selective_topk_head(weight, k, rows, max_candidates=VOCAB // 2)
    staged = hidden.clone()
    live = torch.tensor(rows, dtype=torch.int32, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = head.run(staged, live_rows=live)
    for step, count in enumerate((rows, 17, 33, 1)):
        fresh = _hidden(weight, rows, seed=100 + step)
        staged.copy_(fresh)
        live.fill_(count)
        graph.replay()
        got = _snapshot(captured)
        expected = _snapshot(eager._run_all_rows(fresh, live_rows=count))
        assert not got[2]
        _assert_same((got[0][:count], got[1][:count]), expected)
    # The fallback flag is produced inside the graph and clears on the next
    # replay.
    staged.zero_()
    live.fill_(rows)
    graph.replay()
    assert bool(captured.fell_back)
    staged.copy_(hidden)
    graph.replay()
    assert not bool(captured.fell_back)
    _assert_same(_snapshot(captured), _snapshot(eager.run(hidden)))


@requires_sm100
def test_head_rejects_bad_arguments(head32):
    head, weight, hidden = head32
    with pytest.raises(ValueError, match="multiple of 128"):
        selective_topk_head(weight[:, :200].contiguous(), 20, 8)
    with pytest.raises(ValueError, match="too small"):
        selective_topk_head(weight[:2000], 20, 8)
    with pytest.raises(ValueError, match="max_candidates"):
        selective_topk_head(weight, 20, 8, max_candidates=10)
    with pytest.raises(ValueError, match="hidden must be"):
        head.run(hidden[:8])
    with pytest.raises(ValueError, match="hidden must be"):
        head.run(hidden.float())
    with pytest.raises(ValueError, match="penalty must be"):
        head.run(hidden, torch.zeros(32, VOCAB, device="cuda", dtype=torch.float64))
    with pytest.raises(TypeError, match="route"):
        head.run(hidden, route="full")
    for count in (0, 33):
        with pytest.raises(ValueError, match="live_rows"):
            head.run(hidden, live_rows=count)
    assert head.memory_bytes == VOCAB * (DEPTH + 8)
    assert head.workspace_bytes > 0


# ---------------------------------------------------------------------------
# SM100: dense head (full BF16 projection, grouped top-k)
# ---------------------------------------------------------------------------


def _assert_equals_dense(got, hidden, weight, k, penalty=None, label=""):
    """Scores, token ids and order equal F.linear followed by a stable sort,
    and the scores and token sets equal flashinfer.top_k on the same logits."""
    scores, values, ids = _dense_topk(hidden, weight, k, penalty)
    assert not got[2]
    assert torch.equal(got[0], values)
    assert torch.equal(got[1], ids)
    top_values, top_ids = flashinfer.top_k(
        scores,
        k,
        sorted=True,
        deterministic=True,
        tie_break=flashinfer.topk.TopKTieBreak.SMALL,
    )
    assert torch.equal(got[0], top_values)
    assert torch.equal(got[1].sort(dim=1).values, top_ids.sort(dim=1).values)
    print(
        f"flashinfer.top_k comparison {label}: scores and token sets equal, "
        f"{int((got[1] != top_ids).sum())} of {top_ids.numel()} ids at another "
        f"position among equal scores"
    )


@requires_sm100
@pytest.mark.parametrize(
    "vocab,rows,k",
    [
        (VOCAB, 1, 1),
        (VOCAB, 32, 16),
        (VOCAB, 96, 20),
        (VOCAB + 37, 128, 32),
        (VOCAB, 70, 64),
    ],
)
def test_dense_head_equals_projection_and_top_k(vocab, rows, k):
    weight, hidden = _inputs(vocab, DEPTH, rows, seed=40 + k)
    head = dense_topk_head(weight, k, rows, projection="torch")
    assert head.projection == "torch"
    got = _snapshot(head.run(hidden))
    assert got[0].shape == (rows, k) and got[1].shape == (rows, k)
    _assert_equals_dense(got, hidden, weight, k, label=f"V={vocab} rows={rows} k={k}")


@requires_sm100
@pytest.mark.parametrize("k", [16, 20, 32, 64])
def test_dense_head_ties_inside_and_across_groups(k):
    rows = 8
    weight, hidden = _inputs(VOCAB, DEPTH, rows, seed=50 + k)
    order = F.linear(hidden[:1], weight).float()[0].argsort(descending=True)
    # A tie inside one group of 16 tokens: the second best row and its neighbor.
    second = int(order[1])
    weight[second ^ 1] = weight[second]
    # A tie across groups at the last top-k position: copies of that row in six
    # other groups. When k is a power of two the picked groups end inside this
    # tie, so the group selection has to prefer the smaller group index.
    order = F.linear(hidden[:1], weight).float()[0].argsort(descending=True)
    edge = int(order[k - 1])
    copies = [int(t) for t in order[4 * k :: 997][:6]]
    for token in copies:
        weight[token] = weight[edge]
    head = dense_topk_head(weight, k, rows, projection="torch")
    got = _snapshot(head.run(hidden))
    _assert_equals_dense(got, hidden, weight, k, label=f"ties k={k}")
    row = got[1][0].tolist()
    tied = sorted([edge] + copies)
    assert second in row and (second ^ 1) in row
    assert [token in row for token in tied] == [True] + [False] * 6

    # Every score equal: every group maximum ties, and the result is 0..k-1.
    flat = _snapshot(head.run(torch.zeros_like(hidden)))
    assert bool((flat[0] == 0).all())
    assert torch.equal(flat[1], torch.arange(k, device="cuda").expand(rows, k))


@requires_sm100
def test_dense_head_penalty():
    k, rows = 20, 32
    weight, hidden = _inputs(VOCAB, DEPTH, rows, seed=61)
    head = dense_topk_head(weight, k, rows, projection="torch")
    plain = _snapshot(head.run(hidden))
    penalty = torch.zeros(rows, VOCAB, device="cuda")
    penalty.scatter_(1, plain[1][:, :3], float("-inf"))
    penalty.scatter_(1, plain[1][:, 3:6], -0.75)
    penalty[:, 7] = 5.0
    got = _snapshot(head.run(hidden, penalty))
    _assert_equals_dense(got, hidden, weight, k, penalty, "with penalty")
    assert not bool((got[1][:, :, None] == plain[1][:, None, :3]).any())
    shared = torch.zeros(1, VOCAB, device="cuda")
    shared[0, plain[1][0, :4]] = -2.0
    expanded = _snapshot(head.run(hidden, shared.expand(rows, VOCAB)))
    _assert_equals_dense(
        expanded, hidden, weight, k, shared.repeat(rows, 1), "shared penalty row"
    )


@requires_sm100
def test_dense_head_cuda_graph_replay():
    k, rows = 20, 48
    weight, hidden = _inputs(VOCAB, DEPTH, rows, seed=62)
    head = dense_topk_head(weight, k, rows, projection="torch")
    staged = hidden.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = head.run(staged)
    for step in range(3):
        fresh = _hidden(weight, rows, seed=200 + step)
        staged.copy_(fresh)
        graph.replay()
        _assert_equals_dense(
            _snapshot(captured), fresh, weight, k, label=f"graph replay {step}"
        )
    staged.zero_()
    graph.replay()
    flat = _snapshot(captured)
    assert torch.equal(flat[1], torch.arange(k, device="cuda").expand(rows, k))


@requires_sm100
def test_dense_head_with_deep_gemm_projection():
    pytest.importorskip("deep_gemm")
    k, rows = 20, 96
    weight, hidden = _inputs(VOCAB, DEPTH, rows, seed=63)
    head = dense_topk_head(weight, k, rows, projection="deep_gemm")
    assert head.projection == "deep_gemm"
    assert dense_topk_head(weight, k, rows).projection == "deep_gemm"
    got = _snapshot(head.run(hidden))
    # The grouped top-k is exact on the logits DeepGEMM wrote.
    values, ids = torch.sort(head._logits.float(), dim=1, descending=True, stable=True)
    assert torch.equal(got[0], values[:, :k])
    assert torch.equal(got[1], ids[:, :k])
    # DeepGEMM may round a logit differently from F.linear. The assertion
    # allows one BF16 step and the printed line counts the differences.
    _assert_close_to_dense(got, hidden, weight, k, label="DeepGEMM projection")


@requires_sm100
def test_dense_head_rejects_bad_arguments():
    weight, hidden = _inputs(VOCAB, DEPTH, 8, seed=64)
    with pytest.raises(ValueError, match="projection"):
        dense_topk_head(weight, 20, 8, projection="cublas")
    with pytest.raises(ValueError, match="too small"):
        dense_topk_head(weight[:500], 20, 8)
    if importlib.util.find_spec("deep_gemm") is None:
        with pytest.raises(RuntimeError, match="DeepGEMM"):
            dense_topk_head(weight, 20, 8, projection="deep_gemm")
        assert dense_topk_head(weight, 20, 8).projection == "torch"
    head = dense_topk_head(weight, 20, 8, projection="torch")
    with pytest.raises(ValueError, match="hidden must be"):
        head.run(hidden[:4])
    with pytest.raises(ValueError, match="penalty must be"):
        head.run(hidden, torch.zeros(8, VOCAB, device="cuda", dtype=torch.float64))
