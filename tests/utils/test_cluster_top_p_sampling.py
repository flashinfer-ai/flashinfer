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

import pytest
import torch

import flashinfer
from flashinfer import sampling as fi_sampling


def _sm90_available() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 9


requires_sm90 = pytest.mark.skipif(
    not _sm90_available(),
    reason="cluster_top_p_sampling_from_logits requires SM90+ CUDA device",
)


def test_validation_rejects_cpu_logits():
    logits = torch.randn(4, 128, dtype=torch.float32)
    temps = torch.ones(4, dtype=torch.float32)
    with pytest.raises(ValueError, match="CUDA tensor"):
        fi_sampling.cluster_top_p_sampling_from_logits(logits, temps)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_validation_rejects_bad_shapes_and_dtypes():
    device = torch.device("cuda")
    logits = torch.randn(4, 128, dtype=torch.float32, device=device)
    temps = torch.ones(4, dtype=torch.float32, device=device)

    with pytest.raises(ValueError, match="dtype float32"):
        fi_sampling.cluster_top_p_sampling_from_logits(logits.half(), temps)

    with pytest.raises(ValueError, match="stride 1"):
        fi_sampling.cluster_top_p_sampling_from_logits(logits.t(), temps)

    with pytest.raises(ValueError, match="group_size"):
        fi_sampling.cluster_top_p_sampling_from_logits(logits, temps, group_size=0)

    with pytest.raises(ValueError, match="batch_size"):
        fi_sampling.cluster_top_p_sampling_from_logits(logits, temps[:3], group_size=2)

    with pytest.raises(ValueError, match="top_ps batch_size"):
        fi_sampling.cluster_top_p_sampling_from_logits(
            logits, temps, top_ps=torch.ones(2, dtype=torch.float32, device=device)
        )

    with pytest.raises(ValueError, match="at least 4 elements"):
        fi_sampling.cluster_top_p_sampling_from_logits(
            logits,
            temps,
            state=torch.zeros(2, dtype=torch.int64, device=device),
        )


@requires_sm90
@pytest.mark.parametrize("vocab_size", [17, 8192, 32000, 151552])
@pytest.mark.parametrize("group_size", [1, 4])
@pytest.mark.parametrize("use_top_p", [False, True])
@pytest.mark.parametrize("enable_pdl", [False, True])
def test_determinism_and_nucleus_support(
    vocab_size: int, group_size: int, use_top_p: bool, enable_pdl: bool
):
    device = torch.device("cuda")
    bs = 3
    rows = bs * group_size
    gen = torch.Generator(device=device).manual_seed(42 + vocab_size)
    logits = torch.randn((rows, vocab_size), generator=gen, device=device) * 3.0
    temps = torch.linspace(0.6, 1.4, bs, device=device).view(bs, 1)
    top_ps = torch.full((bs,), 0.85, device=device) if use_top_p else None

    state_a = torch.zeros(4, dtype=torch.int64, device=device)
    state_b = torch.zeros(4, dtype=torch.int64, device=device)

    def _run(state):
        return flashinfer.cluster_top_p_sampling_from_logits(
            logits,
            temps,
            top_ps,
            group_size=group_size,
            seed=123456789,
            state=state,
            return_argmax=True,
            enable_pdl=enable_pdl,
        )

    tok_a, amax_a = _run(state_a)
    tok_b, amax_b = _run(state_b)

    assert torch.equal(tok_a, tok_b)
    assert torch.equal(amax_a, amax_b)
    assert torch.equal(amax_a.to(torch.int64), torch.argmax(logits, dim=-1))
    assert int(state_a[0].item()) == 1
    assert int(state_a[1].item()) == 0
    assert (tok_a >= 0).all() and (tok_a < vocab_size).all()

    if use_top_p:
        # Every sampled token must lie in the top-p nucleus (mass strictly above it < top_p).
        expanded_t = temps.repeat_interleave(group_size, dim=0)
        probs = torch.softmax(logits / expanded_t, dim=-1)
        picked_probs = probs[torch.arange(rows, device=device), tok_a.long()]
        mass_above = (probs * (probs > picked_probs.unsqueeze(-1))).sum(dim=-1)
        assert (mass_above < 0.85 + 1e-4).all()


@requires_sm90
def test_argmax_ties_and_strided_views():
    device = torch.device("cuda")
    vocab = 16384
    padded = torch.full((4, vocab + 13), -5.0, dtype=torch.float32, device=device)
    logits = padded[:, :vocab]
    # Tie across CTAs: lowest index must win (torch.argmax order).
    logits[0, 5] = 10.0
    logits[0, vocab - 7] = 10.0
    logits[1, 9000] = 20.0
    logits[2, 100] = float("nan")
    logits[2, 9500] = float("nan")

    temps_padded = torch.ones((4, 3), dtype=torch.float32, device=device)
    temps = temps_padded[:, :1]
    state = torch.zeros(4, dtype=torch.int64, device=device)

    tokens, amax = fi_sampling.cluster_top_p_sampling_from_logits(
        logits,
        temps,
        top_ps=None,
        group_size=1,
        seed=7,
        state=state,
        return_argmax=True,
    )
    assert torch.equal(amax.to(torch.int64), torch.argmax(logits, dim=-1))
    assert amax[0].item() == 5
    assert amax[1].item() == 9000
    assert amax[2].item() == 100
    assert tokens.shape == (4,)


@requires_sm90
def test_step_counter_advances_across_calls_and_cuda_graphs():
    device = torch.device("cuda")
    logits = torch.zeros((8, 4096), dtype=torch.float32, device=device)
    temps = torch.ones((2, 1), dtype=torch.float32, device=device)
    top_ps = torch.full((2,), 0.9, dtype=torch.float32, device=device)

    def _run(state):
        return fi_sampling.cluster_top_p_sampling_from_logits(
            logits, temps, top_ps, group_size=4, seed=99, state=state
        )

    _run(torch.zeros(4, dtype=torch.int64, device=device))

    state_a = torch.zeros(4, dtype=torch.int64, device=device)
    state_b = torch.zeros(4, dtype=torch.int64, device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_graph = _run(state_a)

    graph.replay()
    replay_0 = out_graph.clone()
    graph.replay()
    replay_1 = out_graph.clone()

    eager_0 = _run(state_b)
    eager_1 = _run(state_b)

    assert int(state_a[0].item()) == 2
    assert torch.equal(replay_0, eager_0)
    assert torch.equal(replay_1, eager_1)
    assert not torch.equal(replay_0, replay_1)


@requires_sm90
def test_non_default_stream_execution():
    device = torch.device("cuda")
    vocab = 8192
    logits = torch.full((2, vocab), -100.0, dtype=torch.float32, device=device)
    logits[:, 3] = 50.0
    temps = torch.ones((2,), dtype=torch.float32, device=device)
    state = torch.zeros(4, dtype=torch.int64, device=device)

    # Warmup module on default stream before testing stream ordering.
    fi_sampling.cluster_top_p_sampling_from_logits(
        logits, temps, seed=1, state=state, enable_pdl=False
    )

    custom_stream = torch.cuda.Stream(device=device)
    custom_stream.wait_stream(torch.cuda.current_stream(device=device))
    with torch.cuda.stream(custom_stream):
        # Stream-ordered mutation visible on custom_stream only: flip peak to token 77.
        torch.cuda._sleep(5_000_000)
        logits.fill_(-100.0)
        logits[:, 77] = 50.0
        tokens = fi_sampling.cluster_top_p_sampling_from_logits(
            logits, temps, seed=2, state=state, enable_pdl=False
        )
    custom_stream.synchronize()
    assert torch.equal(tokens, torch.tensor([77, 77], dtype=torch.int32, device=device))


@requires_sm90
@pytest.mark.parametrize("warm_cache", [False, True])
def test_torch_compile_cold_and_warm(monkeypatch, warm_cache: bool):
    device = torch.device("cuda")
    monkeypatch.setattr(fi_sampling, "_CLUSTER_TOP_P_STATES", {})

    logits = torch.randn((4, 4096), dtype=torch.float32, device=device)
    temps = torch.ones((4,), dtype=torch.float32, device=device)
    state = torch.zeros(4, dtype=torch.int64, device=device)

    if warm_cache:
        fi_sampling.cluster_top_p_sampling_from_logits(
            logits, temps, seed=5, state=state
        )
        state.zero_()

    def run(x, t, s):
        return fi_sampling.cluster_top_p_sampling_from_logits(
            x, t, seed=5, state=s, return_argmax=True
        )

    compiled = torch.compile(run, backend="eager")
    try:
        compiled_tok, compiled_amax = compiled(logits, temps, state)
    finally:
        torch._dynamo.reset()

    ref_state = torch.zeros(4, dtype=torch.int64, device=device)
    ref_tok, ref_amax = fi_sampling.cluster_top_p_sampling_from_logits(
        logits, temps, seed=5, state=ref_state, return_argmax=True
    )
    assert torch.equal(compiled_tok, ref_tok)
    assert torch.equal(compiled_amax, ref_amax)
