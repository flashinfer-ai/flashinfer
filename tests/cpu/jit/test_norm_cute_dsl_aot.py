"""jit-cache forms of the CuTe-DSL norm kernels (no GPU, no compile)."""

import pytest

pytest.importorskip("cutlass")

from flashinfer.norm import norm_aot  # noqa: E402
from flashinfer.norm import utils as norm_utils  # noqa: E402
from flashinfer.norm.kernels import fused_add_rmsnorm, rmsnorm  # noqa: E402


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", sorted(norm_aot._TARGETS))
@pytest.mark.parametrize(
    "form",
    [
        ("rmsnorm", 4096, 0.0, True),
        ("rmsnorm", 1536, 0.0, False),
        ("rmsnorm", 2048, 1.0, True),
        ("qk_rmsnorm", 128, 0.0, None),
        ("fused_add_rmsnorm", 7168, 0.0, True),
    ],
)
def test_spec_matches_runtime(monkeypatch, arch, form):
    """The exported spec has the module, kernel name and source hash the runtime
    looks up on a device reporting the arch's limits."""
    sm_version, pdl, limits = norm_aot._TARGETS[arch]
    seen = {}

    def capture(module_name, kernel_name, compile_fn, extra_key_files=(), **kw):
        from flashinfer.jit._cute_dsl_source import _hash_source_files

        seen.update(
            module=module_name,
            name=kernel_name,
            sha=_hash_source_files(extra_key_files),
        )
        return object()

    from flashinfer.jit import cute_dsl_core

    monkeypatch.setenv("CUTE_DSL_ARCH", arch.replace("sm", "sm_", 1))
    monkeypatch.setattr(norm_utils, "norm_device_limits", lambda: limits)
    monkeypatch.setattr(norm_utils, "_max_cluster", lambda device, sm: limits[1])
    monkeypatch.setattr(norm_utils.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(cute_dsl_core, "build_and_load_cute_dsl_kernel", capture)
    fn, width, weight_bias, contiguous = form
    module = fused_add_rmsnorm if fn == "fused_add_rmsnorm" else rmsnorm
    args = ("bfloat16", width, weight_bias, pdl, sm_version)
    if contiguous is not None:
        args += (contiguous,)
    getattr(module, f"_get_compiled_{fn}_kernel").__wrapped__(*args)

    module_name = (
        "cute_fused_add_rmsnorm" if fn == "fused_add_rmsnorm" else "cute_rmsnorm"
    )
    spec = norm_aot.make_norm_spec((arch, module_name, form))
    assert spec.module_name == seen["module"]
    assert spec.kernel_name == seen["name"]
    assert spec.expected_meta["source_sha256"] == seen["sha"]
    assert spec.expected_meta["arch"] == arch
    assert f"smem{limits[0]}_maxc{limits[1]}" in spec.kernel_name
    assert norm_utils._export_device_limits is None


@pytest.mark.cpu_only
def test_shipped_forms_per_arch():
    for arch in norm_aot._TARGETS:
        names = [
            name for op in norm_aot.NORM_AOT_OPERATIONS for name in op.configs(arch)
        ]
        assert len(names) == len(set(names)) == len(norm_aot._forms())
