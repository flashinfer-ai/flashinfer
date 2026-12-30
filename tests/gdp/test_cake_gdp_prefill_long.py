# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""``chunk_gated_delta_product(..., backend="cake")`` on sequences longer than 4096 64-token blocks (262144 tokens).

SM90: a batch with a sequence longer than 262144 tokens runs the ``long_seq`` twins of the V6 programs, which divide a
chunk index by ``num_householder`` exactly for every call they accept (at most 2^25 token rows, ``total_tokens *
num_householder``), so a sequence of 300000 tokens or of more than 2^20 tokens, alone or in a mixed batch, with a dense
or a pooled FP32 state or a BF16 pool, runs like a short one; a batch whose sequences have at most 262144 tokens runs the
V6 programs, exact up to that length. Each case states the launch it makes (the V6 split program from H = 4, the V6
program for a call that keeps no final state, the merged split program for a merged-class batch at H = 2) and the test
checks the program it ran, twin or not.

* The reference is the FP64 token-serial recurrence of ``test_cake_gdp_prefill.py`` on windows of each sequence, at
  that file's tolerances: the first rows from the initial state; the rows around 262144 and 2^20 tokens, the middle
  rows and the last rows (with the final state), each from a zero state ``WARM`` tokens earlier.  The FlashInfer
  test gates (alpha in (0.5, 1]) decay the dropped history by about 2^-110 over ``WARM`` tokens.
* Every output row and the final state also agree, at the same tolerances, with the sequence run as a chain of calls
  of at most ``SEGMENT`` tokens, each from the previous call's final state.
* ``g=None`` (the merged body's unit-gate program) agrees with the V6 split program on all-one gates: the output at the
  reference tolerances, the final state (no decay: it carries the rounding of every token) in relative norm.
* A BF16 pool stores the FP32 twin's state rounded to nearest even and writes the twin's output bit for bit.

SM100 / SM103: the same long batches agree with cuDNN (``backend="cudnn"``) within FlashInfer's tolerance, per
sequence and per 65536-token slice.
"""

from __future__ import annotations

import itertools

import pytest
import torch

from flashinfer.cake_gdp_backend import cake_jit as loader
from flashinfer.utils import get_compute_capability
from tests.gdn.test_helpers.cudnn_linear_attention import CUDNN_AVAILABLE, rel_err
from tests.gdp import test_cake_gdp_prefill as sm90
from tests.gdp import test_cake_gdp_prefill_bw as bw
from tests.gdp import test_cake_gdp_prefill_state as state16
from tests.gdp import test_cake_gdp_prefill_state_sm90 as state16_sm90

WARM = 256  # tokens a window's zero state runs ahead of its first checked row
ROWS = 128  # checked rows per window
SEGMENT = 131072  # tokens per call of the chained run
BLOCK_LIMIT = 4096 * 64  # the token count past which a 32-bit chunk-index product wraps
MIB_TOKENS = 1 << 20
LONG = 300_000
LONGER = MIB_TOKENS + 65  # past 2^20 tokens, not a whole block


def _device() -> torch.device:
    return torch.device("cuda:0")


def _capability() -> tuple[int, int] | None:
    if not torch.cuda.is_available():
        return None
    return get_compute_capability(_device())


needs_sm90 = pytest.mark.skipif(
    _capability() not in sm90.SUPPORTED_CAPABILITIES or not sm90._supported(),
    reason="the Cake GDP SM90 prefill needs an SM90 device with exported routes",
)
needs_blackwell = pytest.mark.skipif(
    _capability() not in bw.SUPPORTED_CAPABILITIES
    or not bw._supported()
    or not CUDNN_AVAILABLE,
    reason="the Cake GDP Blackwell prefill needs an SM100 / SM103 device with exported routes and cuDNN",
)


# ---------------------------------------------------------------------------
# SM90: the windowed FP64 reference
# ---------------------------------------------------------------------------

V6, P3 = loader.ROUTE_BODY_V6, loader.ROUTE_BODY_P3


@pytest.fixture
def launched(monkeypatch):
    """The program names of the launches the test makes."""
    names: list[str] = []
    original = loader.run_module

    def recording(name, values, **kwargs):
        names.append(name)
        return original(name, values, **kwargs)

    monkeypatch.setattr(loader, "run_module", recording)
    return names


def _ran(names: list[str], body: str, split: bool, long: bool = False) -> None:
    """One launch, of a program of ``body`` that is (or is not) a split program and a ``long_seq`` twin."""
    assert len(names) == 1, names
    record = loader.MODULES[names[0]]
    assert record["body"] == body, (names[0], record["body"])
    assert bool(record["build"].get(loader.PREFILL_SPLIT_FLAG)) == split, names[0]
    assert bool(record["build"].get(loader.PREFILL_LONG_FLAG)) == long, names[0]


def _windows(length: int) -> list[tuple[int, int]]:
    """The checked row windows ``[lo, hi)`` of a sequence of ``length`` tokens (sequence-relative)."""
    if length <= ROWS + WARM:
        return [(0, length)]
    marks = [ROWS, BLOCK_LIMIT, MIB_TOKENS, length // 2]
    spans = [(0, ROWS)]
    for mark in marks[1:]:
        if mark + ROWS // 2 <= length:
            spans.append((mark - ROWS // 2, mark + ROWS // 2))
    spans.append((length - ROWS, length))
    return sorted(set(spans))


def _window_reference(c, seq: int, lo: int, hi: int):
    """``(O rows [hi - lo, H, V], state after row hi - 1 [H, V, K])`` in FP64 for rows ``[lo, hi)`` of sequence ``seq``:
    the recurrence from the sequence's initial state when ``lo`` is within ``WARM`` tokens of its start, else from a
    zero state ``WARM`` tokens before ``lo``."""
    device = _device()
    s0 = c.offsets[seq]
    H, n = c.H, c.n
    start = 0 if lo <= WARM else lo - WARM
    a, b = s0 + start, s0 + hi
    q = c.q[a:b].to(torch.float64)
    k = c.k.view(c.T, n, H, sm90.K)[a:b].to(torch.float64)
    v = c.v.view(c.T, n, H, sm90.V)[a:b].to(torch.float64)
    g = None if c.g is None else c.g[a:b].to(torch.float64)
    beta = None if c.beta is None else c.beta.view(c.T, n, H)[a:b].to(torch.float64)
    scale = float(c.scale) if c.scale not in (None, 0.0) else sm90.K**-0.5
    if start == 0 and c.initial_state is not None and c.valid[seq]:
        state = c.initial_before[c.slots[seq]].to(torch.float64).transpose(-1, -2)
    else:
        state = torch.zeros((H, sm90.K, sm90.V), device=device, dtype=torch.float64)
    output = torch.full(
        (b - a, H, sm90.V), float("nan"), device=device, dtype=torch.float64
    )
    row0 = torch.zeros(1, device=device, dtype=torch.int64)
    final = sm90._recurrence(q, k, v, g, beta, row0, b - a, state[None], scale, output)
    return output[lo - start :], final[0].transpose(-1, -2)


def _final_of(c, state: torch.Tensor, seq: int) -> torch.Tensor:
    return state[c.slots[seq]] if c.pool else state[seq]


def _check_windows(c, out: torch.Tensor, state: torch.Tensor) -> None:
    for seq, length in enumerate(c.lens):
        s0 = c.offsets[seq]
        if length == 0:
            continue
        for lo, hi in _windows(length):
            ref_out, ref_state = _window_reference(c, seq, lo, hi)
            sm90._assert_close(
                out[s0 + lo : s0 + hi],
                ref_out,
                f"output rows [{lo}, {hi}) of sequence {seq} ({length} tokens)",
                atol=sm90.O_ATOL,
                rtol=sm90.O_RTOL,
            )
            if hi == length and state is not None:
                sm90._assert_close(
                    _final_of(c, state, seq),
                    ref_state,
                    f"final state of sequence {seq} ({length} tokens)",
                    atol=sm90.S_ATOL,
                    rtol=sm90.S_RTOL,
                )


def _chained(c, seq: int):
    """Sequence ``seq`` of ``c`` (dense state) as calls of at most ``SEGMENT`` tokens, each from the previous call's
    final state: ``(O [length, H, V], final [H, V, K])``."""
    s0, length, n = c.offsets[seq], c.lens[seq], c.n
    state = (
        c.initial_before[seq : seq + 1].clone()
        if c.initial_state is not None
        else torch.zeros((1, c.H, sm90.V, sm90.K), device=_device())
    )
    outs = []
    for lo in range(0, length, SEGMENT):
        hi = min(length, lo + SEGMENT)
        a, b = s0 + lo, s0 + hi
        out, state = sm90.cake_chunk_gated_delta_product(
            c.q[a:b],
            c.k[a * n : b * n],
            c.v[a * n : b * n],
            g=c.g[a:b],
            beta=c.beta[a * n : b * n],
            num_householder=n,
            initial_state=state,
            output_final_state=True,
            cu_seqlens=torch.tensor([0, b - a], device=_device(), dtype=torch.int32),
        )
        outs.append(out)
    return torch.cat(outs), state[0]


# (lens, H, n, initial, final, (body, split)): one sequence past 4096 blocks per Householder count; mixed batches with a
# sequence past 2^20 tokens beside one-token, empty and short sequences, a dense initial state and an FP32 pool, on the
# V6 split program (H >= 4); the V6 program of a call that keeps no final state (H <= 2, no split plan); the merged
# split program of a merged-class batch at H = 2.
SM90_CASES = [
    *[((LONG,), 4, n, "given", True, (V6, True)) for n in (1, 2, 3, 4)],
    ((1, LONG, 0, 129, LONGER, 7), 8, 3, "given", True, (V6, True)),
    ((LONGER, 1, 65), 4, 2, "none", True, (V6, True)),
    ((3, LONG + 1, 0, LONGER), 4, 3, "pool_disjoint", True, (V6, True)),
    ((LONG,), 2, 3, "none", False, (V6, False)),
    ((LONGER, 1, 65), 1, 4, "none", False, (V6, False)),
    ((1, LONG, 0, 129, LONGER, 7), 2, 3, "given", True, (P3, True)),
]


@needs_sm90
@pytest.mark.parametrize(
    "lens,H,n,initial,final,route",
    SM90_CASES,
    ids=[
        f"H{H}_n{n}_{initial}_{'final' if final else 'nofinal'}_T{sum(lens)}_N{len(lens)}"
        for lens, H, n, initial, final, _ in SM90_CASES
    ],
)
def test_sm90_long_sequences_match_the_reference(
    launched, lens, H, n, initial, final, route
):
    c = sm90._make(
        sm90.Case(lens=lens, H=H, n=n, initial=initial, final=final, seed=20)
    )
    assert sm90._launch(c) == route
    out, state = sm90._run(c)
    _ran(launched, *route, long=route[0] == V6)
    assert torch.isfinite(out).all()
    assert state is None or torch.isfinite(state).all()
    _check_windows(c, out, state)
    if c.pool or state is None:
        return
    for seq, length in enumerate(lens):
        if length <= BLOCK_LIMIT:
            continue
        s0 = c.offsets[seq]
        chain_out, chain_state = _chained(c, seq)
        sm90._assert_close(
            out[s0 : s0 + length],
            chain_out,
            f"output of sequence {seq} against the chained calls",
            atol=sm90.O_ATOL,
            rtol=sm90.O_RTOL,
        )
        sm90._assert_close(
            state[seq],
            chain_state,
            f"final state of sequence {seq} against the chained calls",
            atol=sm90.S_ATOL,
            rtol=sm90.S_RTOL,
        )


@needs_sm90
def test_sm90_unit_gates_on_a_long_sequence_match_all_one_gates(launched):
    """``g=None`` runs the merged body's unit-gate program; the V6 split program on an all-one gate tensor computes
    the same recurrence (both from zeros)."""
    c = sm90._make(
        sm90.Case(lens=(2, LONG), H=4, n=3, initial="none", unit_g=True, seed=21)
    )
    out, state = sm90._run(c)
    _ran(launched, P3, False)
    c.g = torch.ones((c.T, c.H), device=_device(), dtype=torch.float32)
    launched.clear()
    ones_out, ones_state = sm90._run(c)
    _ran(launched, V6, True, long=True)
    sm90._assert_close(out, ones_out, "output", atol=sm90.O_ATOL, rtol=sm90.O_RTOL)
    # Without decay the state carries the rounding of all 300000 tokens: the two programs' states agree in norm.
    error = rel_err(state, ones_state)
    assert error < bw.TOLERANCE, f"final state: relative error {error:.3e}"


@needs_sm90
def test_sm90_bf16_pool_on_a_long_sequence_is_the_rounded_twin(launched):
    """On the V6 split program (H = 4), as the FP32 twin."""
    lengths, H = [5, LONG], 4
    rows = len(lengths) + 3
    inputs = state16._inputs(lengths, H, seed=22)
    reads, writes = state16._slots(len(lengths), rows, 22)
    initial = state16._pool(rows, H, torch.bfloat16, pad=12, seed=23)
    output = state16._pool(rows, H, torch.bfloat16, pad=12, seed=24)
    before = output.clone()
    kwargs = {
        "initial_state": initial,
        "output_state": output,
        "output_final_state": True,
        "state_indices": torch.tensor(reads, dtype=torch.int32, device=_device()),
        "output_state_indices": torch.tensor(
            writes, dtype=torch.int32, device=_device()
        ),
    }
    twin_out, twin_state = state16_sm90._twin(inputs, kwargs)
    launched.clear()
    out, stored = state16._call(inputs, **kwargs)
    _ran(launched, V6, True, long=True)
    assert stored is output
    assert state16._equal_bits(out, twin_out)
    written = set()
    for w in writes:
        if state16._valid(w, rows):
            assert state16._equal_bits(output[w], twin_state[w].to(torch.bfloat16)), w
            written.add(w)
    for slot in range(rows):
        if slot not in written:
            assert state16._equal_bits(output[slot], before[slot]), slot


# Every sm_90a V6 program and its ``long_seq`` twin: six state forms (no initial state, a per-sequence initial state, an
# FP32 slot pool without write slots, and FP32 / BF16 / FP16 pools with write slots), each as the split program (H = 4)
# and as the program of a call whose plan does not split (as many heads as SMs: every head a whole row).
V6_SM90 = {
    long: sorted(
        name
        for name, record in loader.MODULES.items()
        if record["body"] == V6
        and "sm_90a" in record["arches"]
        and bool(record["build"].get(loader.PREFILL_LONG_FLAG)) == long
    )
    for long in (False, True)
}


def _unsplit_heads(lens: tuple[int, ...], n: int) -> int:
    """The smallest head count from the SM count up at which a gated call of ``lens`` with a final state runs the V6
    program without a split plan."""
    sms = loader.sm_count(0)
    for H in (sms, sms + 4, 2 * sms):
        case = sm90.Case(lens=lens, H=H, n=n, initial="given", final=True)
        if sm90._launch(case) == (V6, False):
            return H
    pytest.fail(
        f"no head count from {sms} runs {lens} on the V6 program without a split plan"
    )


def _pool_inputs(lengths, H, n, seed):
    """``state16._inputs`` with ``n`` Householder updates."""
    g = torch.Generator(device=_device()).manual_seed(seed)
    device = _device()
    T = sum(lengths)

    def unit(rows):
        x = torch.randn(rows, H, state16.K, generator=g, device=device)
        return torch.nn.functional.normalize(x, dim=-1).to(torch.bfloat16)

    cu = [0, *itertools.accumulate(lengths)]
    return {
        "q": unit(T),
        "k": unit(T * n),
        "v": torch.randn(T * n, H, state16.V, generator=g, device=device).to(
            torch.bfloat16
        ),
        "g": torch.exp(
            -torch.nn.functional.softplus(
                0.5 * torch.randn(T, H, generator=g, device=device) - 2.0
            )
        ),
        "beta": torch.rand(T * n, H, generator=g, device=device),
        "num_householder": n,
        "cu_seqlens": torch.tensor(cu, dtype=torch.int32, device=device),
        "cu_seqlens_cpu": torch.tensor(cu, dtype=torch.int32),
    }


def _long_pool_call(lengths, H, n, dtype, seed):
    """A pool call with write slots (the output-slot programs): ``(inputs, kwargs, reads, writes)``."""
    rows = len(lengths) + 3
    inputs = _pool_inputs(lengths, H, n, seed)
    reads, writes = state16._slots(len(lengths), rows, seed)
    initial = state16._pool(rows, H, dtype, pad=12, seed=seed + 1)
    output = state16._pool(rows, H, dtype, pad=12, seed=seed + 2)
    kwargs = {
        "initial_state": initial,
        "output_state": output,
        "output_final_state": True,
        "state_indices": torch.tensor(reads, dtype=torch.int32, device=_device()),
        "output_state_indices": torch.tensor(
            writes, dtype=torch.int32, device=_device()
        ),
    }
    return inputs, kwargs, reads, writes


def _check_pool_store(output, before, expected, writes, dtype):
    """Each valid write slot holds its sequence's ``expected`` state (rounded to ``dtype``); every other slot is kept."""
    rows = int(output.shape[0])
    written = set()
    for seq, w in enumerate(writes):
        if state16._valid(w, rows):
            assert state16._equal_bits(output[w], expected[seq].to(dtype)), (seq, w)
            written.add(w)
    for slot in range(rows):
        if slot not in written:
            assert state16._equal_bits(output[slot], before[slot]), slot


@needs_sm90
@pytest.mark.parametrize(
    "length", [BLOCK_LIMIT, LONG], ids=["at_the_limit", "past_the_limit"]
)
def test_sm90_every_v6_program_runs_a_long_sequence(launched, length):
    """Each of the sm_90a V6 programs on a sequence of 262144 tokens, the longest its chunk-index division takes (the
    split pass in a batch of more tokens, which the host scans), and each ``long_seq`` twin on a 300000-token sequence:
    the FP32 forms without write slots against the windowed FP64 reference; the FP32 pool with write slots bit for bit
    as the dense call on the gathered rows; a BF16 / FP16 pool as its FP32 twin (output bit for bit, state rounded to
    nearest even); on the split programs, BF16 / FP16 gates bit for bit as their FP32 widening (the backend widens
    them)."""
    long = length > BLOCK_LIMIT
    covered: set[str] = set()

    def ran(split: bool) -> None:
        _ran(launched, V6, split, long=long)
        covered.add(launched[0])
        launched.clear()

    # (split, lens, H, n): the split programs at H = 4; the programs without a split plan at one head per SM, n = 1
    # (4688 chunks past the limit: past the 4096 n of the 32-bit product, in less memory than n = 3; 4096 at it)
    passes = [(True, (3, length), 4, 3)]
    passes.append((False, (length,), _unsplit_heads((length,), 1), 1))
    for split, lens, H, n in passes:
        for initial in ("none", "given", "pool_same", "pool_disjoint"):
            c = sm90._make(
                sm90.Case(lens=lens, H=H, n=n, initial=initial, final=True, seed=30)
            )
            assert sm90._launch(c) == (V6, split), (initial, H)
            out, state = sm90._run(c)
            ran(split)
            assert torch.isfinite(out).all()
            _check_windows(c, out, state)
            del c, out, state
        if split:
            for name, dtype in (("bf16", torch.bfloat16), ("f16", torch.float16)):
                c = sm90._make(
                    sm90.Case(lens=lens, H=H, n=n, initial="given", final=True, seed=31)
                )
                c.g = c.g.to(dtype).float()
                out, state = sm90._run(c)
                ran(split)
                _check_windows(c, out, state)
                g32 = c.g
                c.g = g32.to(dtype)
                out16, state16_ = sm90._run(c)
                ran(split)
                c.g = g32
                assert state16._equal_bits(out16, out), name
                assert state16._equal_bits(state16_, state), name
                del c, out, state, out16, state16_
        inputs, kwargs, reads, writes = _long_pool_call(
            list(lens), H, n, torch.float32, 32
        )
        before = kwargs["output_state"].clone()
        ref_out, ref_state = state16._call(
            inputs,
            initial_state=state16._gathered(kwargs["initial_state"], reads, H),
            output_final_state=True,
        )
        launched.clear()
        out, stored = state16._call(inputs, **kwargs)
        ran(split)
        assert stored is kwargs["output_state"]
        assert state16._equal_bits(out, ref_out)
        _check_pool_store(stored, before, ref_state, writes, torch.float32)
        del inputs, kwargs, ref_out, ref_state, out, stored
        for dtype in (torch.bfloat16, torch.float16):
            inputs, kwargs, reads, writes = _long_pool_call(list(lens), H, n, dtype, 33)
            before = kwargs["output_state"].clone()
            twin_out, twin_state = state16_sm90._twin(inputs, kwargs)
            launched.clear()
            out, stored = state16._call(inputs, **kwargs)
            ran(split)
            assert state16._equal_bits(out, twin_out), dtype
            rows = int(stored.shape[0])
            expected = [
                twin_state[w] if state16._valid(w, rows) else None for w in writes
            ]
            _check_pool_store(stored, before, expected, writes, dtype)
            del inputs, kwargs, twin_out, twin_state, out, stored
        torch.cuda.empty_cache()
    assert len(V6_SM90[long]) == 12, V6_SM90[long]
    assert covered == set(V6_SM90[long]), sorted(set(V6_SM90[long]) - covered)


# ---------------------------------------------------------------------------
# SM100 / SM103: against cuDNN
# ---------------------------------------------------------------------------

SLICE = 65536
BW_CASES = [
    (10, [1, LONGER], [1, 0]),
    (2, [LONG, 7, 0, LONGER], [1, 1, 0, 0]),
]


@needs_blackwell
@pytest.mark.parametrize(
    "H,lengths,with_state",
    BW_CASES,
    ids=[f"H{H}_N{len(lengths)}_T{sum(lengths)}" for H, lengths, _ in BW_CASES],
)
def test_blackwell_long_sequences_match_cudnn(H, lengths, with_state):
    inputs = bw._inputs(lengths, H, with_state, seed=sum(lengths) + H)
    out, state = bw._call(inputs, "cake")
    ref_out, ref_state = bw._call(inputs, "cudnn")
    start = 0
    for seq, length in enumerate(lengths):
        bw._check_close(f"state of sequence {seq}", state[seq], ref_state[seq], lengths)
        for lo in range(0, length, SLICE):
            hi = min(length, lo + SLICE)
            actual, expected = (
                out[start + lo : start + hi],
                ref_out[start + lo : start + hi],
            )
            assert torch.isfinite(actual).all(), (
                f"rows [{lo}, {hi}) of sequence {seq}: non-finite"
            )
            error = rel_err(actual, expected)
            assert error < bw.TOLERANCE, (
                f"rows [{lo}, {hi}) of sequence {seq}: relative error {error:.3e}"
            )
        start += length
