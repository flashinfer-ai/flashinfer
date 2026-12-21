"""jit-cache forms of the SM90 CuTe-DSL fused MoE GEMMs (no GPU, no compile)."""

import pytest

pytest.importorskip("cutlass")

from flashinfer.fused_moe.cute_dsl import sm90_moe_aot  # noqa: E402
from flashinfer.fused_moe.cute_dsl import (  # noqa: E402
    sm90_contiguous_gather_grouped_gemm_act_fusion as gemm1,
)
from flashinfer.fused_moe.cute_dsl import (  # noqa: E402
    sm90_contiguous_grouped_gemm_finalize_fusion as gemm2,
)
from flashinfer.jit.cute_dsl_aot import get_aot_operations  # noqa: E402

_GEMM1, _GEMM2 = sm90_moe_aot.SM90_MOE_AOT_OPERATIONS


@pytest.mark.cpu_only
def test_registered():
    names = {op.module_name for op in get_aot_operations()}
    assert {"sm90_moe_gemm1", "sm90_moe_gemm2"} <= names


@pytest.mark.cpu_only
def test_forms_are_shape_free():
    gemm1_names = _GEMM1.configs("sm90a")
    gemm2_names = _GEMM2.configs("sm90a")
    assert len(gemm1_names) == 96
    assert len(gemm2_names) == 32
    # top_k and the SM count are launch arguments, not part of the key.
    for name in (*gemm1_names, *gemm2_names):
        assert "topk" not in name and "mac" not in name


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "operation, module, cache, loader",
    [
        (_GEMM1, gemm1, gemm1._gather_kernel_cache, "_get_compiled_gather_kernel"),
        (
            _GEMM2,
            gemm2,
            gemm2._finalize_kernel_cache,
            "_get_compiled_finalize_kernel",
        ),
    ],
)
def test_spec_matches_runtime(monkeypatch, operation, module, cache, loader):
    seen = {}
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_90a")

    def build_and_load(module_name, kernel_name, compile_fn, source_sha256=None):
        seen.update(module=module_name, name=kernel_name, sha=source_sha256)
        return object()

    monkeypatch.setattr(module, "build_and_load_cute_dsl_kernel", build_and_load)
    for name, key in operation.configs("sm90a").items():
        saved = cache.pop(key, None)
        try:
            getattr(module, loader)(key)
        finally:
            cache.pop(key, None)
            if saved is not None:
                cache[key] = saved
        spec = operation.make_spec(key)
        assert seen["module"] == spec.module_name == operation.module_name
        assert seen["name"] == spec.kernel_name == name
        assert seen["sha"] == spec.expected_meta["source_sha256"]
        assert spec.expected_meta["arch"] == "sm90a"


@pytest.mark.cpu_only
@pytest.mark.parametrize("rows_per_expert", [1, 31, 32, 255, 256, 10**6])
def test_ranked_tactics_are_packaged(rows_per_expert):
    from flashinfer.fused_moe.cute_dsl.sm90_tuner import (
        gemm1_kernel_params,
        gemm2_kernel_params,
        ranked_sm90_moe_tactics,
    )

    ranked = ranked_sm90_moe_tactics(rows_per_expert)
    assert len(set(ranked)) == len(ranked) == 16
    gemm1 = set(gemm1_kernel_params())
    gemm2 = set(gemm2_kernel_params())
    for tile_m, gemm1_params, gemm2_params in ranked:
        assert gemm1_params[0][0] == gemm2_params[0][0] == tile_m
        assert gemm1_params in gemm1
        assert gemm2_params in gemm2
