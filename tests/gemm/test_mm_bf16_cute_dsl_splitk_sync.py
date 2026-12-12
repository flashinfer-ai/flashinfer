"""Replay stress test for the synchronization of the cluster split-K BF16 GEMM
(flashinfer/gemm/kernels/dense_bf16_gemm_sm100_splitk.py, a runner of
``mm_bf16(backend="cute-dsl")``).

The kernel hands work between warps and CTAs through mbarriers: TMEM allocation
and release, MMA completion, and the peers' st.async FP32 partials to the owner
CTA. Each case runs one explicit tactic through many CUDA-graph replays and eager
back-to-back PDL launches. Consecutive launches use different activations, so a
stale partial or accumulator is wrong rather than repeated; outputs are poisoned
with NaN before every run; every launch is compared bitwise with the first result,
which is itself checked against an FP64 reference.
"""

import pytest
import torch

from flashinfer.utils import get_compute_capability

# K = 48 tiles of 128: 24 / 16 / 12 / 6 per rank at split 2 / 3 / 4 / 8, so the
# 4-stage ring wraps; N leaves a partial last tile.
_N, _K, _STAGES = 4000, 6144, 4
_INPUTS = 4  # distinct activations, cycled over consecutive launches
_LAUNCHES = 16  # GEMM launches per graph or eager round
_GRAPH_REPLAYS = 500
_EAGER_ROUNDS = 20
_SLEEP_CYCLES = 4_000_000  # about 2 ms: the eager launches queue up behind it

# Kernel tile (mma_m, mma_n) per public M: single row, full and partial M tiles,
# both mma_m values, token tiles whose 16 B chunks split unevenly over the ranks, and
# several token tiles (M > 32, explicit tactics only).
_TILES = {
    1: (128, 8),
    8: (64, 8),
    17: (128, 32),
    20: (128, 48),
    23: (128, 40),
    27: (64, 40),
    30: (64, 56),
    32: (64, 32),
    40: (64, 32),
    96: (64, 64),
    256: (128, 16),
}


def _require_splitk():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available.")
    if get_compute_capability(torch.device("cuda")) not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("The cluster split-K kernel requires SM100/SM103/SM107.")
    from flashinfer.cute_dsl.utils import is_cute_dsl_available

    if not is_cute_dsl_available():
        pytest.skip("nvidia-cutlass-dsl is not available.")


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("m", sorted(_TILES))
@pytest.mark.parametrize("split_k", [2, 3, 4, 8])
def test_splitk_replays_are_bitwise_stable(split_k, m, bias):
    _require_splitk()
    from flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk import (
        SplitKTactic,
        run_splitk_dense,
    )

    tactic = SplitKTactic(*_TILES[m], split_k, _STAGES)
    case = f"{tactic}, M={m}, N={_N}, K={_K}"

    generator = torch.Generator(device="cuda").manual_seed(100 * split_k + m)
    w = torch.randn((_N, _K), device="cuda", generator=generator) / _K**0.5
    w = w.to(torch.bfloat16)
    acts = torch.randn((_INPUTS, m, _K), device="cuda", generator=generator)
    acts = acts.to(torch.bfloat16)
    b = torch.randn(_N, device="cuda", generator=generator).bfloat16() if bias else None
    reference = acts.double() @ w.double().T + (b.double() if bias else 0)
    # The weights are read before the kernel's PDL wait: publish them first.
    torch.cuda.synchronize()

    def launch(a, out):
        run_splitk_dense(a, w.T, b, out, True, tactic)

    first = torch.empty((_INPUTS, m, _N), device="cuda", dtype=torch.bfloat16)
    for i in range(_INPUTS):
        launch(acts[i], first[i])
    torch.cuda.synchronize()
    torch.testing.assert_close(
        first.double(),
        reference,
        rtol=1e-2,
        atol=1e-2,
        msg=lambda msg: f"first result vs FP64 reference ({case}): {msg}",
    )

    expected = first[torch.arange(_LAUNCHES, device="cuda") % _INPUTS]
    expected = expected.view(torch.int16)
    outs = torch.empty((_LAUNCHES, m, _N), device="cuda", dtype=torch.bfloat16)
    bad_values = torch.zeros((), device="cuda", dtype=torch.int64)
    bad_runs = torch.zeros((), device="cuda", dtype=torch.int64)

    def run_and_check():
        outs.fill_(float("nan"))
        for j in range(_LAUNCHES):
            launch(acts[j % _INPUTS], outs[j])
        mismatches = (outs.view(torch.int16) != expected).sum()
        bad_values.add_(mismatches)
        bad_runs.add_((mismatches > 0).long())

    def check(mode, runs):
        torch.cuda.synchronize()
        failed, values = bad_runs.item(), bad_values.item()
        assert failed == 0, (
            f"bitwise mismatch between split-K launches ({mode}, {case}): "
            f"{failed} of {runs} runs of {_LAUNCHES} launches differ from the "
            f"first result, {values} values in total"
        )
        bad_values.zero_()
        bad_runs.zero_()

    run_and_check()  # warm-up outside the graph
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_and_check()
    for _ in range(_GRAPH_REPLAYS):
        graph.replay()
    check("CUDA graph replays", 1 + _GRAPH_REPLAYS)
    del graph

    for _ in range(_EAGER_ROUNDS):
        torch.cuda._sleep(_SLEEP_CYCLES)
        run_and_check()
    check("eager back-to-back launches", _EAGER_ROUNDS)


def test_splitk_m_limit():
    """Cluster split-K serves M up to 256 (with pruned autotune tactics for M > 32);
    warp split-K stays <= 32."""
    _require_splitk()
    from flashinfer.cute_dsl.availability import is_cute_dsl_experimental_available
    from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as cluster

    n, k = 1024, 8192
    assert cluster.autotune_tactics(32, n, k)
    for m in (33, 96, 256):
        cluster.validate_tactic(cluster.SplitKTactic(64, 32, 4, 8), m, n, k)
        tactics = cluster.autotune_tactics(m, n, k)
        assert 1 <= len(tactics) <= 8, (m, tactics)
        for t in tactics:
            assert (m + t.mma_n - 1) // t.mma_n <= 4, (m, t)
    with pytest.raises(ValueError, match="M <= 256"):
        cluster.validate_tactic(cluster.SplitKTactic(64, 32, 4, 8), 257, n, k)
    assert not cluster.autotune_tactics(257, n, k)

    if is_cute_dsl_experimental_available():
        from flashinfer.gemm.kernels import dense_bf16_gemm_warp_splitk as warp

        warp.validate_tactic(warp.WarpSplitKTactic(16, 16, 256, 6, 2), 32, n, k)
        assert warp.autotune_tactics(32, n, k)
        with pytest.raises(ValueError, match="unsupported shape"):
            warp.validate_tactic(warp.WarpSplitKTactic(16, 16, 256, 6, 2), 33, n, k)
        assert not warp.autotune_tactics(33, n, k)


def test_mm_bf16_runners_m_limits():
    """mm_bf16 offers pruned cluster split-K tactics up to M = 256, while warp
    split-K remains capped at M <= 32."""
    _require_splitk()
    from flashinfer.cute_dsl.availability import is_cute_dsl_experimental_available
    from flashinfer.gemm.gemm_base import (
        _cute_dsl_splitk_bf16_gemm_runner,
        _cute_dsl_warp_splitk_bf16_gemm_runner,
    )

    major, minor = torch.cuda.get_device_capability()
    cc = major * 10 + minor
    b = torch.randn(1024, 8192, dtype=torch.bfloat16, device="cuda").T
    cluster_runner = _cute_dsl_splitk_bf16_gemm_runner(cc)
    warp_runner = (
        _cute_dsl_warp_splitk_bf16_gemm_runner(cc)
        if is_cute_dsl_experimental_available()
        else None
    )

    a32 = torch.randn(32, 8192, dtype=torch.bfloat16, device="cuda")
    out32 = torch.empty(32, 1024, dtype=torch.bfloat16, device="cuda")
    assert cluster_runner.get_valid_tactics([a32, b, None, False, out32], None)
    if warp_runner is not None:
        assert warp_runner.get_valid_tactics([a32, b, None, False, out32], None)

    for m in (33, 64, 256):
        a = torch.randn(m, 8192, dtype=torch.bfloat16, device="cuda")
        out = torch.empty(m, 1024, dtype=torch.bfloat16, device="cuda")
        tactics = cluster_runner.get_valid_tactics([a, b, None, False, out], None)
        assert 1 <= len(tactics) <= 8, (m, tactics)
        if warp_runner is not None:
            assert warp_runner.get_valid_tactics([a, b, None, False, out], None) == []

    a257 = torch.randn(257, 8192, dtype=torch.bfloat16, device="cuda")
    out257 = torch.empty(257, 1024, dtype=torch.bfloat16, device="cuda")
    assert cluster_runner.get_valid_tactics([a257, b, None, False, out257], None) == []


if __name__ == "__main__":
    pytest.main([__file__])
