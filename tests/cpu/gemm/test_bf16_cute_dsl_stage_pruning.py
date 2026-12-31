"""The mm_bf16 cute-dsl split-K runners profile one pipeline depth per config."""

from flashinfer.gemm.gemm_base import (
    _bf16_cute_dsl_full_tactics,
    _deepest_stage_per_config,
)

ENV = "FLASHINFER_MM_BF16_CUTE_DSL_FULL_TACTICS"


def test_keeps_default_and_deepest_stage_per_config(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    # (output_tile, token_tile, k_tile, stages, b_loader_warps); default first.
    default = (32, 8, 256, 4, 1)
    tactics = [
        default,
        (32, 8, 256, 5, 1),
        (32, 8, 256, 6, 1),
        (32, 8, 256, 5, 2),
        (16, 8, 256, 3, 1),
        (16, 8, 256, 6, 1),
    ]
    assert _deepest_stage_per_config(tactics, stage_index=3) == [
        default,
        (32, 8, 256, 6, 1),
        (32, 8, 256, 5, 2),
        (16, 8, 256, 6, 1),
    ]
    assert _deepest_stage_per_config([], stage_index=3) == []


def test_full_tactics_opt_in(monkeypatch):
    tactics = [(64, 8, 4, 3), (64, 8, 4, 6), (64, 8, 4, 4)]
    monkeypatch.setenv(ENV, "1")
    assert _bf16_cute_dsl_full_tactics()
    assert _deepest_stage_per_config(tactics, stage_index=3) == tactics
    monkeypatch.setenv(ENV, "0")
    assert _deepest_stage_per_config(tactics, stage_index=3) == [
        (64, 8, 4, 3),
        (64, 8, 4, 6),
    ]


def test_full_list_reports_its_tactic_pool(monkeypatch):
    from flashinfer.gemm.gemm_base import _CuteDSLBf16Runner

    class Runner(_CuteDSLBf16Runner):
        def get_valid_tactics(self, inputs, profile):
            return []

        def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
            return None

    runner = Runner(100)
    monkeypatch.delenv(ENV, raising=False)
    assert runner.get_tactic_cache_key([]) is None
    monkeypatch.setenv(ENV, "1")
    assert runner.get_tactic_cache_key([]) == ("full_tactics", True)
