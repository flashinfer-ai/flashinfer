"""The cutedsl_low_latency GEMM profiles a shortlist of its enumerated tactics."""

import pytest
import torch

pytest.importorskip("cutlass")

import cutlass

from flashinfer.gemm import gemm_base
from flashinfer.gemm.kernels.cute_dsl.low_latency_blockscaled_gemm import (
    autotune_tactics,
)

F4, E4, E8 = cutlass.Float4E2M1FN, cutlass.Float8E4M3FN, cutlass.Float8E8M0FNU
ENV = "FLASHINFER_CUTEDSL_LOW_LATENCY_MAX_TACTICS"
GLOBAL_ENV = "FLASHINFER_AUTOTUNE_MAX_CANDIDATES"


@pytest.mark.parametrize(
    "dtypes", [(E4, E4, E8, 32), (F4, F4, E4, 16), (F4, F4, E8, 32)], ids=str
)
@pytest.mark.parametrize("k", [1024, 1536, 2304, 5120, 7168, 14336])
def test_shortlist_keeps_default_and_every_split_k(dtypes, k):
    full = autotune_tactics((4096, 8, k, 1), *dtypes, cutlass.BFloat16)
    budget = gemm_base._CUTEDSL_LOW_LATENCY_DEFAULT_MAX_TACTICS
    short = gemm_base._cutedsl_low_latency_shortlist(full, budget)
    assert len(full) > budget
    assert len(short) <= budget and len(set(short)) == len(short)
    assert set(short) <= set(full)
    # The untuned default leads, so tuning never does worse than not tuning.
    assert short[0] == full[0]
    # Every split_k enumerated at the default CTA-K stays a candidate.
    cta_k = full[0][0]
    assert {t[3] for t in short} == {t[3] for t in full if t[0] == cta_k}


def test_short_or_unbudgeted_lists_pass_through():
    full = autotune_tactics((4096, 8, 4096, 1), E4, E4, E8, 32, cutlass.BFloat16)
    assert gemm_base._cutedsl_low_latency_shortlist(full, 0) == full
    # A caller that narrows the enumeration (e.g. to one pinned tactic) keeps it.
    pinned = [(256, 6, 1, 1)]
    assert gemm_base._cutedsl_low_latency_shortlist(pinned, 16) == pinned
    assert (
        gemm_base._cutedsl_low_latency_shortlist(full, 4)
        == [
            full[0],
            *sorted(
                (t for t in full if t[0] == full[0][0] and t[1] == 4 and t != full[0]),
                key=lambda t: t[3],
            ),
        ][:4]
    )


def _runner_inputs(m, n, k):
    a = torch.empty(n, k, dtype=torch.float8_e4m3fn)  # native A is the weight
    b = torch.empty(m, k, dtype=torch.float8_e4m3fn)
    sf = torch.empty(1, dtype=torch.float8_e8m0fnu)
    out = torch.empty(n, m, dtype=torch.bfloat16)
    return [a, b, sf, sf, out, torch.empty(1), (n, m, k, 1), None, None]


def test_runner_profiles_the_budget_and_signs_it(monkeypatch):
    runner = gemm_base._cutedsl_low_latency_blockscaled_gemm_runner(100, True)
    inputs = _runner_inputs(4, 7168, 8192)
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.delenv(GLOBAL_ENV, raising=False)
    short = runner.get_valid_tactics(inputs, None)
    assert len(short) == gemm_base._CUTEDSL_LOW_LATENCY_DEFAULT_MAX_TACTICS
    assert runner.get_tactic_cache_key(inputs) == (
        "max_tactics",
        gemm_base._CUTEDSL_LOW_LATENCY_DEFAULT_MAX_TACTICS,
        "stages",
        gemm_base._CUTEDSL_LOW_LATENCY_SHORTLIST_STAGES,
    )
    monkeypatch.setenv(ENV, "0")
    full = runner.get_valid_tactics(inputs, None)
    assert len(full) > len(short) and set(short) < set(full)
    assert runner.get_tactic_cache_key(inputs) == ("max_tactics", 0)
    # The global full-search switch overrides the runner budget, so the
    # profiled tactics and the cache key both see full search.
    monkeypatch.delenv(ENV)
    monkeypatch.setenv(GLOBAL_ENV, "0")
    assert runner.get_valid_tactics(inputs, None) == full
    assert runner.get_tactic_cache_key(inputs) == ("max_tactics", 0)
    monkeypatch.setenv(ENV, "4")
    assert gemm_base._cutedsl_low_latency_max_tactics() == 0
    monkeypatch.delenv(GLOBAL_ENV)
    monkeypatch.setenv(ENV, "-1")
    with pytest.raises(ValueError, match="nonnegative"):
        runner.get_tactic_cache_key(inputs)
    # Token dimension above 8: no tactics, budget or not.
    monkeypatch.delenv(ENV)
    assert runner.get_valid_tactics(_runner_inputs(16, 7168, 8192), None) == []
