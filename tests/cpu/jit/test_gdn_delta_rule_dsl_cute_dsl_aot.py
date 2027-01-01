"""The delta-rule GDN prefill jit-cache provider (GPU-free)."""

import json

import pytest
import torch

from flashinfer.jit import env as jit_env
from flashinfer.jit._cuda_architecture import provider_cute_dsl_targets
from flashinfer.jit.cute_dsl_aot import get_aot_operations
from flashinfer.jit.cute_dsl_core import JitSpecCuteDsl

pytest.importorskip("cutlass.cute")

from flashinfer.gdn_kernels import gdn_delta_rule_dsl_aot as aot  # noqa: E402
from flashinfer.gdn_kernels.delta_rule_dsl import (  # noqa: E402
    custom_compile_cache as ccc,
)

_OPS = {op.module_name: op for op in aot.GDN_DELTA_RULE_DSL_AOT_OPERATIONS}
_FORMS = [("gdn_delta_rule_dsl", arch) for arch in ("sm90a", "sm120a", "sm121a")] + [
    ("gdn_delta_rule_dsl_blackwell", arch) for arch in ("sm100a", "sm103a", "sm110a")
]


def test_registered():
    registered = {op.module_name: op for op in get_aot_operations()}
    for name, op in _OPS.items():
        assert registered[name] is op
    assert provider_cute_dsl_targets("sm120f") == ("sm120a",)


@pytest.mark.parametrize("module,arch", _FORMS)
def test_forms(module, arch, monkeypatch):
    monkeypatch.setenv("CUTE_DSL_ARCH", arch.replace("sm", "sm_", 1))
    configs = _OPS[module].configs(arch)
    assert configs
    for name, key in configs.items():
        assert key == (arch, name)
        spec = _OPS[module].make_spec(key)
        assert (spec.module_name, spec.kernel_name) == (module, name)


@pytest.mark.parametrize("arch", ["sm90a", "sm120a"])
def test_names_do_not_depend_on_sm_count(arch, monkeypatch):
    names = set(_OPS["gdn_delta_rule_dsl"].configs(arch))
    aot._captured.cache_clear()
    monkeypatch.setitem(aot._SM_COUNTS, arch, (40,))
    try:
        assert set(_OPS["gdn_delta_rule_dsl"].configs(arch)) == names
    finally:
        aot._captured.cache_clear()


@pytest.mark.parametrize("cuda", ["12.9", None])
def test_cuda12_ships_no_blackwell_kernels(cuda, monkeypatch):
    # The cu129 provider wheels still build sm100a/sm103a, where the runtime
    # rejects GDN prefill (CP or not): enumerating must not raise.
    monkeypatch.setattr(torch.version, "cuda", cuda)
    aot._captured.cache_clear()
    try:
        for arch in ("sm100a", "sm103a", "sm110a"):
            assert _OPS["gdn_delta_rule_dsl_blackwell"].configs(arch) == {}
        # SM90/SM12x have no CUDA 13 requirement.
        assert _OPS["gdn_delta_rule_dsl"].configs("sm90a")
    finally:
        aot._captured.cache_clear()


def _device_caches():
    from flashinfer.gdn_kernels.blackwell import gdn_prefill

    return (gdn_prefill._get_compiled_cache, ccc._gpu_arch_cached)


def test_capture_leaves_runtime_caches_as_found():
    sentinel = ("not", "a", "real", "key")
    ccc._in_mem_compile_cache[sentinel] = "compiled"
    aot._captured.cache_clear()
    try:
        assert _OPS["gdn_delta_rule_dsl_blackwell"].configs("sm100a")
        assert _OPS["gdn_delta_rule_dsl"].configs("sm120a")
        # Nothing the capture cached (no-op kernels, simulated device answers)
        # can serve a later real call; what a real call cached is kept.
        assert ccc._in_mem_compile_cache == {sentinel: "compiled"}
        for cached in _device_caches():
            assert cached.cache_info().currsize == 0
    finally:
        ccc._in_mem_compile_cache.pop(sentinel, None)
        aot._captured.cache_clear()


@pytest.mark.parametrize("warm,arch", [("sm120a", "sm121a"), ("sm121a", "sm120a")])
def test_capture_ignores_warm_device_caches(warm, arch):
    """A real call on one SM12x part must not make another part's capture
    reuse its arch: the device-keyed caches answer for cuda:0 alone."""
    from unittest import mock

    aot._captured.cache_clear()
    try:
        clean = set(_OPS["gdn_delta_rule_dsl"].configs(arch))
        aot._captured.cache_clear()
        with mock.patch.object(
            torch.cuda, "get_device_capability", lambda *_: aot._CAPABILITIES[warm]
        ):
            ccc.sm12x_gpu_arch("cuda:0")
        assert ccc._gpu_arch_cached.cache_info().currsize == 1
        assert set(_OPS["gdn_delta_rule_dsl"].configs(arch)) == clean
        assert clean.isdisjoint(_OPS["gdn_delta_rule_dsl"].configs(warm))
    finally:
        ccc._gpu_arch_cached.cache_clear()
        aot._captured.cache_clear()


def test_capture_ignores_cp_plans_of_other_devices(monkeypatch):
    """CP plans hold one simulated device's choices and no-op kernels; another
    capture must not reuse them, however many plans a driver keeps."""
    from flashinfer.gdn_kernels.delta_rule_dsl import varlen_helper

    monkeypatch.setattr(varlen_helper, "CP_PLAN_CACHE_SIZE", 1 << 10)
    aot._captured.cache_clear()
    try:
        clean = set(_OPS["gdn_delta_rule_dsl"].configs("sm121a"))
        aot._captured.cache_clear()
        assert _OPS["gdn_delta_rule_dsl"].configs("sm120a")
        assert set(_OPS["gdn_delta_rule_dsl"].configs("sm121a")) == clean
    finally:
        aot._captured.cache_clear()


def test_fake_arg_keeps_dlpack_layout():
    from cutlass.cute.runtime import from_dlpack

    tensor = torch.zeros(10, 4, 128, dtype=torch.bfloat16)
    real = from_dlpack(tensor, assumed_align=16, enable_tvm_ffi=True)
    real = real.mark_layout_dynamic(leading_dim=2)
    fake = ccc._fake_arg(real)
    assert str(fake) == (
        "FakeTensor<BFloat16, (?{div=1}, ?{div=1}, ?{div=1}), "
        "(?{i64 div=1}, ?{i64 div=1}, 1)>"
    )
    assert ccc._fake_arg(7) == 7


def test_family_provider_serves_arch_specific_kernel(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_120a")
    spec = JitSpecCuteDsl("gdn_delta_rule_dsl", "k", lambda: None, "0" * 64)
    module_dir = tmp_path / spec.module_dir_name
    module_dir.mkdir()
    (module_dir / spec.object_path.name).write_bytes(b"")
    (module_dir / "meta.json").write_text(json.dumps(spec.provider_meta))
    for architectures, found in (({"sm120f"}, True), ({"sm121a"}, False)):
        provider = jit_env.AOTProvider(
            provider_id="p",
            distribution="p",
            version="0",
            jit_cache_dir=tmp_path,
            cuda_architectures=frozenset(architectures),
            modules=frozenset({spec.module_dir_name}),
        )
        monkeypatch.setattr(jit_env, "FLASHINFER_AOT_PROVIDERS", (provider,))
        assert bool(spec._provider_object_paths()) is found
