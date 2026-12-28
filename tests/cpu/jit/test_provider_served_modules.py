"""CPU tests for the served-module coverage check of jit-cache providers.

The check itself runs in the Provider Spec Lint lane, where spec generation has
a CUDA toolkit; these tests cover the table and the comparison logic.
"""

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]

pytestmark = pytest.mark.cpu_only


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


@pytest.fixture(scope="module")
def served():
    module = _load(
        "_test_provider_served_modules",
        REPO_ROOT / "scripts/infra/provider_served_modules.py",
    )
    yield module
    sys.modules.pop("_test_provider_served_modules", None)


def _ci_providers() -> set[str]:
    config = _load(
        "_test_provider_package_config",
        REPO_ROOT / "flashinfer-jit-cache-provider/package_config.py",
    )
    try:
        entries = json.loads((REPO_ROOT / "ci/cuda-versions.json").read_text())
        return {
            config.normalize_cuda_architecture(arch)[1]
            for entry in entries["jit_cache"]
            for key in (
                "x86_64_provider_architectures",
                "aarch64_provider_architectures",
            )
            for arch in entry[key]
        }
    finally:
        sys.modules.pop("_test_provider_package_config", None)


def test_table_names_only_providers_ci_builds(served):
    assert _ci_providers() == served.ALL_PROVIDERS
    for entry in served.SERVED_MODULES:
        re.compile(entry.pattern)
        assert entry.providers <= served.ALL_PROVIDERS, entry.pattern
        assert set(entry.known_gaps) <= entry.providers, entry.pattern
        assert entry.why


def test_missing_module_is_reported(served):
    entry = served.ServedModule("fmha_gen", frozenset({"sm100a"}), "attention")
    problems = served.coverage_problems(
        "sm100a", ["sampling"], served=[entry], variants=lambda p: []
    )
    assert len(problems) == 1
    assert "fmha_gen is not built for sm100a" in problems[0]
    assert (
        served.coverage_problems(
            "sm100a", ["fmha_gen"], served=[entry], variants=lambda p: []
        )
        == []
    )


def test_other_providers_are_not_checked(served):
    entry = served.ServedModule("fmha_gen", frozenset({"sm100a"}), "attention")
    assert (
        served.coverage_problems("sm90a", [], served=[entry], variants=lambda p: [])
        == []
    )


def test_known_gap_passes_while_open_and_fails_once_fixed(served):
    entry = served.ServedModule(
        "fmha_gen", frozenset({"sm107a"}), "attention", {"sm107a": "#1"}
    )
    assert (
        served.coverage_problems("sm107a", [], served=[entry], variants=lambda p: [])
        == []
    )
    problems = served.coverage_problems(
        "sm107a", ["fmha_gen"], served=[entry], variants=lambda p: []
    )
    assert len(problems) == 1 and "remove its known gap (#1)" in problems[0]


def test_pattern_matches_whole_name(served):
    entry = served.ServedModule(r"fp4_quantization_\d+f?", frozenset({"sm120f"}), "q")
    check = lambda names: served.coverage_problems(  # noqa: E731
        "sm120f", names, served=[entry], variants=lambda p: []
    )
    assert check(["fp4_quantization_120f"]) == []
    assert len(check(["fp4_quantization_120f_extra"])) == 1


def test_model_variants_are_checked_like_modules(served):
    variants = lambda p: [("xqa_r6", "Qwen", "#2"), ("xqa_r4", "Llama", None)]  # noqa: E731
    problems = served.coverage_problems(
        "sm120f", ["xqa_r6"], served=[], variants=variants
    )
    assert len(problems) == 2
    assert "xqa_r6 is now built" in problems[0]
    assert "xqa_r4 is not built" in problems[1]


@pytest.mark.parametrize(
    ("q_heads", "kv_heads", "expected"),
    [
        (32, 8, {4}),  # Llama-3.1-8B: KV heads replicate once TP exceeds them
        (24, 4, {6, 3}),  # Qwen3.8-27B: 3 q heads per rank at TP8
        (64, 4, {16, 8}),  # Qwen3-235B-A22B
        (16, 2, {8, 4, 2}),  # Qwen3-Next-80B-A3B
    ],
)
def test_head_group_ratios(served, q_heads, kv_heads, expected):
    model = served.AttentionModel("m", q_heads, kv_heads, 128)
    assert served.head_group_ratios(model) == expected


def test_every_known_gap_ratio_comes_from_a_model(served):
    ratios = {ratio for _, ratio, _ in served.xqa_variants()}
    assert set(served.XQA_KNOWN_GAP_RATIOS) <= ratios


def test_spec_lint_runs_the_coverage_check():
    text = (REPO_ROOT / "scripts/infra/check_jit_spec_gencodes.py").read_text()
    assert "provider_served_modules.py" in text
    assert "coverage_problems(provider_tag" in text


def test_sm120f_requires_the_family_fp4_module(served):
    def problems(names):
        found = served.coverage_problems("sm120f", names, variants=lambda _: [])
        return [p for p in found if p.startswith("fp4_quantization")]

    assert problems(["fp4_quantization_120"])
    assert not problems(["fp4_quantization_120", "fp4_quantization_120f"])
