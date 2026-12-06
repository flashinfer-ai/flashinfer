"""Replay stress test for the synchronization of the TF32 cluster split-K GEMM
(flashinfer/gemm/kernels/dense_tf32_gemm_sm100_splitk.py, ``mm_tf32(backend="cute-dsl")``).

The kernel hands work between warps and CTAs through mbarriers: TMEM allocation
and release, MMA completion, and the reduce-scatter of FP32 partials, where every
cluster rank receives the other ranks' slices of its output segment by st.async.
Each case runs one explicit tactic through many CUDA-graph replays and eager
back-to-back PDL launches. Consecutive launches use different activations, so a
stale partial or accumulator is wrong rather than repeated; outputs are poisoned
with NaN before every run; every launch is compared bitwise with the first result,
which is itself checked against an FP64 reference.
"""

import pytest
import torch

from flashinfer.utils import get_compute_capability

# K = 96 tiles of 64: 48 / 24 / 12 / 6 per rank at split 2 / 4 / 8 / 16, so the
# 4-stage ring wraps.
_N, _K, _CTA_K, _STAGES = 1024, 6144, 64, 4
_INPUTS = 4  # distinct activations, cycled over consecutive launches
_LAUNCHES = 16  # GEMM launches per graph or eager round
_GRAPH_REPLAYS = 500
_EAGER_ROUNDS = 20
_SLEEP_CYCLES = 4_000_000  # about 2 ms: the eager launches queue up behind it

# Kernel tile (mma_m, mma_n) per public M: single row, full and partial M tiles,
# both mma_m values.
_TILES = {1: (64, 8), 8: (64, 8), 17: (128, 32), 64: (64, 64)}


def _require_splitk():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available.")
    if get_compute_capability(torch.device("cuda")) not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("The cluster split-K kernel requires SM100/SM103/SM107.")
    from flashinfer.cute_dsl.utils import is_cute_dsl_available

    if not is_cute_dsl_available():
        pytest.skip("nvidia-cutlass-dsl is not available.")


@pytest.mark.parametrize("m", sorted(_TILES))
@pytest.mark.parametrize("split_k", [2, 4, 8, 16])
def test_tf32_splitk_replays_are_bitwise_stable(split_k, m):
    _require_splitk()
    from flashinfer.gemm.kernels.dense_tf32_gemm_sm100_splitk import (
        Tf32SplitKTactic,
        run_tf32_splitk_dense,
    )

    tactic = Tf32SplitKTactic(*_TILES[m], split_k, _STAGES, _CTA_K)
    case = f"{tactic}, M={m}, N={_N}, K={_K}"

    generator = torch.Generator(device="cuda").manual_seed(100 * split_k + m)
    w = torch.randn((_N, _K), device="cuda", generator=generator) / _K**0.5
    acts = torch.randn((_INPUTS, m, _K), device="cuda", generator=generator)
    reference = acts.double() @ w.double().T
    # The weights are read before the kernel's PDL wait: publish them first.
    torch.cuda.synchronize()

    def launch(a, out):
        run_tf32_splitk_dense(a, w.T, out, True, tactic)

    first = torch.empty((_INPUTS, m, _N), device="cuda")
    for i in range(_INPUTS):
        launch(acts[i], first[i])
    torch.cuda.synchronize()
    torch.testing.assert_close(
        first.double(),
        reference,
        rtol=2e-3,
        atol=2e-3,
        msg=lambda msg: f"first result vs FP64 reference ({case}): {msg}",
    )

    expected = first[torch.arange(_LAUNCHES, device="cuda") % _INPUTS]
    expected = expected.view(torch.int32)
    outs = torch.empty((_LAUNCHES, m, _N), device="cuda")
    bad_values = torch.zeros((), device="cuda", dtype=torch.int64)
    bad_runs = torch.zeros((), device="cuda", dtype=torch.int64)

    def run_and_check():
        outs.fill_(float("nan"))
        for j in range(_LAUNCHES):
            launch(acts[j % _INPUTS], outs[j])
        mismatches = (outs.view(torch.int32) != expected).sum()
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


if __name__ == "__main__":
    pytest.main([__file__])


@pytest.mark.parametrize(
    "tactic_changes,problem_shape,message",
    [
        pytest.param(
            {"mma_m": 32}, (1, 64, 256), "unsupported mma_m=32",
            id="unsupported-mma-m",
        ),
        pytest.param(
            {"mma_n": 4}, (1, 64, 256), "unsupported mma_n=4",
            id="unsupported-mma-n",
        ),
        pytest.param(
            {"mma_m": 128, "mma_n": 8}, (1, 64, 256),
            "mma_m=128 needs mma_n % 16 == 0, got 8",
            id="incompatible-supported-tiles",
        ),
        pytest.param(
            {"cta_k": 16}, (1, 64, 256), "unsupported cta_k=16",
            id="unsupported-cta-k",
        ),
        pytest.param(
            {"ab_stages": 1}, (1, 64, 256),
            r"ab_stages must be in \[2, 24\], got 1$",
            id="below-minimum-stages",
        ),
        pytest.param(
            {"ab_stages": 25}, (1, 64, 256),
            r"ab_stages must be in \[2, 24\], got 25$",
            id="above-maximum-stages",
        ),
        pytest.param(
            {}, (0, 64, 256), "M must be positive, got 0",
            id="zero-m",
        ),
        pytest.param(
            {}, (1, 64, 0),
            r"K=0 must be a positive multiple of split_k \* cta_k = 4 \* 64",
            id="zero-k",
        ),
        pytest.param(
            {}, (1, 64, 160),
            r"K=160 must be a positive multiple of split_k \* cta_k = 4 \* 64",
            id="incomplete-k-tile",
        ),
        pytest.param(
            {}, (1, 64, 128),
            r"K=128 must be a positive multiple of split_k \* cta_k = 4 \* 64",
            id="k-tiles-not-divisible-by-split",
        ),
    ],
)
def test_tf32_splitk_explicit_tactic_validation_guards(
    tactic_changes, problem_shape, message
):
    """Requires SM100/SM103/SM107 and CUTLASS DSL; launches no kernels."""
    _require_splitk()
    from dataclasses import replace

    from flashinfer.gemm.kernels.dense_tf32_gemm_sm100_splitk import (
        Tf32SplitKTactic,
        validate_tactic,
    )

    baseline = Tf32SplitKTactic(64, 16, 4, 2, 64)
    capacity = 1 << 20
    assert validate_tactic(baseline, 1, 64, 256, smem_capacity=capacity) is None

    invalid = replace(baseline, **tactic_changes)
    with pytest.raises(ValueError, match=message):
        validate_tactic(invalid, *problem_shape, smem_capacity=capacity)


@pytest.mark.parametrize("mma_n", [8, 16], ids=["staged-exchange", "direct-exchange"])
def test_tf32_splitk_minimum_shared_memory_boundary(mma_n):
    """Requires SM100/SM103/SM107 and CUTLASS DSL; launches no kernels."""
    _require_splitk()
    from flashinfer.gemm.kernels.dense_tf32_gemm_sm100_splitk import (
        Tf32SplitKTactic,
        _smem_bytes,
        default_tactic,
        validate_tactic,
    )

    tactic = Tf32SplitKTactic(64, mma_n, 2, 2, 64)
    required_bytes = _smem_bytes(tactic, tactic.ab_stages)
    assert required_bytes > 0
    assert (
        validate_tactic(tactic, 1, 64, 256, smem_capacity=required_bytes) is None
    )
    with pytest.raises(
        ValueError,
        match=rf"needs {required_bytes} B of shared memory but only {required_bytes - 1} B are available",
    ):
        validate_tactic(tactic, 1, 64, 256, smem_capacity=required_bytes - 1)

    overrides = dict(
        mma_m=tactic.mma_m,
        mma_n=tactic.mma_n,
        split_k=tactic.split_k,
        cta_k=tactic.cta_k,
        ab_stages=tactic.ab_stages,
    )
    assert (
        default_tactic(1, 64, 256, smem_capacity=required_bytes, **overrides)
        == tactic
    )
    with pytest.raises(ValueError, match="no tactic serves M=1, N=64"):
        default_tactic(1, 64, 256, smem_capacity=required_bytes - 1, **overrides)

