"""jit-cache forms of the CuTe-DSL fused KDA decode and DSV4 HCA decode (no GPU, no compile)."""

import importlib

import pytest

pytest.importorskip("cutlass")

import torch  # noqa: E402

from flashinfer.cute_dsl.attention.wrappers import batch_hca  # noqa: E402
from flashinfer.cute_dsl.attention.wrappers import batch_hca_aot  # noqa: E402
from flashinfer.jit._cute_dsl_source import _hash_source_files  # noqa: E402
from flashinfer.jit.cute_dsl_aot import get_aot_operations  # noqa: E402
from flashinfer.kda_kernels import fused_kda_decode_aot  # noqa: E402

# The package re-exports a function under the module's name.
fused_kda_decode = importlib.import_module("flashinfer.kda_kernels.fused_kda_decode")


def _capture(seen):
    def build_and_load(module_name, kernel_name, compile_fn, extra_key_files=(), **kw):
        seen.update(
            module=module_name,
            name=kernel_name,
            sha=_hash_source_files(tuple(extra_key_files)),
        )
        return object()

    return build_and_load


def _assert_spec_matches(spec, seen, arch):
    assert spec.module_name == seen["module"]
    assert spec.kernel_name == seen["name"]
    assert spec.expected_meta["source_sha256"] == seen["sha"]
    assert spec.expected_meta["arch"] == arch


@pytest.mark.cpu_only
def test_registered():
    names = {op.module_name for op in get_aot_operations()}
    assert {"fused_kda_decode", "cute_dsl_hca_decode"} <= names


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", ["sm100a", "sm103a"])
def test_fused_kda_decode_forms(arch):
    configs = fused_kda_decode_aot.FUSED_KDA_DECODE_AOT_OPERATIONS[0].configs(arch)
    assert len(configs) == 16
    assert sum(name.endswith("_ds") for name in configs) == 8
    assert not any("eps" in name for name in configs)


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", ["sm100a", "sm103a"])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("packed_t1", [False, True])
def test_fused_kda_decode_spec_matches_runtime(
    monkeypatch, arch, state_dtype, packed_t1
):
    seen = {}
    monkeypatch.setenv("CUTE_DSL_ARCH", arch.replace("sm", "sm_", 1))
    monkeypatch.setattr(
        fused_kda_decode, "build_and_load_cute_dsl_kernel", _capture(seen)
    )
    fused_kda_decode._get_compiled_kernel.__wrapped__(
        state_dtype, True, packed_t1=packed_t1, conv_dim_first=True
    )
    config = (str(state_dtype).removeprefix("torch."), True, packed_t1, True)
    spec = fused_kda_decode_aot.make_fused_kda_decode_spec(config)
    _assert_spec_matches(spec, seen, arch)


@pytest.mark.cpu_only
def test_hca_page_sizes_are_those_the_kernel_accepts():
    tile = batch_hca._MMA_QK_TILER_MN[1]
    accepted = tuple(p for p in range(2, tile + 1) if tile % p == 0)
    assert accepted == batch_hca_aot._PAGE_SIZES


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", ["sm100a", "sm103a"])
def test_hca_forms(arch):
    configs = batch_hca_aot.HCA_DECODE_AOT_OPERATIONS[0].configs(arch)
    assert len(configs) == 14
    assert all(name.endswith("_mac_74") for name in configs)


@pytest.mark.cpu_only
@pytest.mark.parametrize(("arch", "cc"), [("sm100a", (10, 0)), ("sm103a", (10, 3))])
@pytest.mark.parametrize("workspace_is_empty", [False, True])
def test_hca_spec_matches_runtime(monkeypatch, arch, cc, workspace_is_empty):
    seen = {}
    monkeypatch.setenv("CUTE_DSL_ARCH", arch.replace("sm", "sm_", 1))
    monkeypatch.setattr(batch_hca, "get_max_active_clusters", lambda size: 74)
    monkeypatch.setattr(batch_hca, "is_cute_dsl_arch_supported", lambda *a: True)
    monkeypatch.setattr(batch_hca, "build_and_load_cute_dsl_kernel", _capture(seen))
    batch_hca._compile_hca_kernel.__wrapped__(64, True, False, workspace_is_empty, cc)
    spec = batch_hca_aot.make_hca_spec((arch, 64, workspace_is_empty))
    _assert_spec_matches(spec, seen, arch)
