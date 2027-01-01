"""CuTe-DSL kernels served from jit-cache providers (no GPU, no CuTe compile)."""

import json
from pathlib import Path

import pytest

from flashinfer.jit import cute_dsl_aot, cute_dsl_core
from flashinfer.jit import env as jit_env


class _ExportedKernel:
    def __init__(self, payload):
        self.payload = payload

    def export_to_c(self, path, function_name):
        Path(path).write_bytes(self.payload)


@pytest.fixture
def cache(monkeypatch, tmp_path):
    monkeypatch.setattr(jit_env, "FLASHINFER_JIT_DIR", tmp_path / "jit")
    monkeypatch.setattr(cute_dsl_core, "get_tmpdir", lambda: tmp_path)
    monkeypatch.setattr(
        cute_dsl_core.JitSpecCuteDsl,
        "_load_object",
        lambda spec, path: Path(path).read_bytes(),
    )
    monkeypatch.setattr(jit_env, "FLASHINFER_AOT_PROVIDERS", ())
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_103a")
    monkeypatch.delenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", raising=False)
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)
    cute_dsl_core._read_provider_meta.cache_clear()
    return tmp_path


def _spec(name="k0", payload=b"provider", source="src"):
    return cute_dsl_core.JitSpecCuteDsl(
        "fam", name, lambda: _ExportedKernel(payload), source
    )


def _install_provider(monkeypatch, root, specs, *, arch="sm103a", meta=None):
    """Lay out a provider the way compile_and_package_cute_dsl does."""
    module_dir = root / specs[0].module_dir_name
    module_dir.mkdir(parents=True)
    for spec in specs:
        (module_dir / spec.object_path.name).write_bytes(b"provider")
    (module_dir / "meta.json").write_text(json.dumps(meta or specs[0].provider_meta))
    provider = jit_env.AOTProvider(
        provider_id=arch,
        distribution="flashinfer-jit-cache-" + arch,
        version="0",
        jit_cache_dir=root,
        cuda_architectures=frozenset({arch}),
        modules=frozenset({module_dir.name}),
    )
    monkeypatch.setattr(jit_env, "FLASHINFER_AOT_PROVIDERS", (provider,))
    cute_dsl_core._read_provider_meta.cache_clear()
    return module_dir


@pytest.mark.cpu_only
def test_provider_hit_does_not_compile(cache, monkeypatch):
    module_dir = _install_provider(monkeypatch, cache / "provider", [_spec()])
    spec = cute_dsl_core.JitSpecCuteDsl(
        "fam", "k0", lambda: pytest.fail("compiled despite provider"), "src"
    )
    assert spec.is_compiled
    assert spec.build_and_load() == b"provider"
    assert spec.get_library_path() == module_dir / "k0.o"
    assert not (cache / "jit").exists(), "provider hit wrote to the JIT dir"


@pytest.mark.cpu_only
def test_provider_hit_with_jit_disabled(cache, monkeypatch):
    _install_provider(monkeypatch, cache / "provider", [_spec()])
    monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "1")
    assert _spec(payload=b"jit").build_and_load() == b"provider"


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("dsl_name", "setting"),
    [("CuTeDSL", "enable_assertions"), ("CuteExperimentalDSL", "lineinfo")],
)
def test_compile_environment_isolates_provider_and_jit_objects(
    cache, monkeypatch, dsl_name, setting
):
    cutlass_dsl = pytest.importorskip("cutlass.cutlass_dsl.cutlass")
    original = _spec(payload=b"original")
    assert original.build_and_load() == b"original"
    _install_provider(monkeypatch, cache / "provider", [original])

    environment = getattr(cutlass_dsl, dsl_name)._get_dsl().envar
    with monkeypatch.context() as alternate:
        alternate.setattr(environment, setting, not getattr(environment, setting))
        changed = _spec(payload=b"alternate")
        assert changed.symbol == original.symbol
        assert not changed.is_compiled
        assert changed.build_and_load() == b"alternate"

    assert _spec().build_and_load() == b"provider"
    monkeypatch.setattr(jit_env, "FLASHINFER_AOT_PROVIDERS", ())
    monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "1")
    assert _spec().build_and_load() == b"original"
    with monkeypatch.context() as alternate:
        alternate.setattr(environment, setting, not getattr(environment, setting))
        assert _spec().build_and_load() == b"alternate"


@pytest.mark.cpu_only
@pytest.mark.parametrize("setting", ["auto_m2s", "tolerate_m2m"])
def test_legacy_frontend_settings_isolate_cache_objects(cache, monkeypatch, setting):
    cutlass_dsl = pytest.importorskip("cutlass.cutlass_dsl.cutlass")
    environment = cutlass_dsl.CuTeDSL._get_dsl().envar
    if not hasattr(environment, setting):
        pytest.skip(f"compiler does not expose {setting}")
    # Exercise the 4.7 fallback on newer wheels too.
    for dsl in (cutlass_dsl.CuTeDSL, cutlass_dsl.CuteExperimentalDSL):
        monkeypatch.setattr(
            type(dsl._get_dsl().envar), "cache_key_str", None, raising=False
        )

    original = _spec(payload=b"original")
    assert original.build_and_load() == b"original"
    with monkeypatch.context() as alternate:
        alternate.setattr(environment, setting, not getattr(environment, setting))
        changed = _spec(payload=b"alternate")
        assert not changed.is_compiled
        assert changed.build_and_load() == b"alternate"

    assert _spec().try_load() == b"original"


@pytest.mark.cpu_only
@pytest.mark.parametrize("symlink_prefix", [False, True])
def test_provider_key_is_independent_of_cutlass_wheel_location(
    cache, monkeypatch, symlink_prefix
):
    cutlass = pytest.importorskip("cutlass")
    from cutlass.cutlass_dsl.cutlass import CuTeDSL, CuteExperimentalDSL

    def relocate_wheel(prefix, cuda_variant):
        wheel = prefix / "nvidia_cutlass_dsl"
        monkeypatch.setattr(
            cutlass, "__file__", str(wheel / "dsl_packages/cutlass/__init__.py")
        )
        library = (wheel / cuda_variant / "lib/libcute_dsl_runtime.so").resolve()
        for dsl in (CuTeDSL, CuteExperimentalDSL):
            monkeypatch.setattr(dsl._get_dsl().envar, "shared_libs", str(library))

    relocate_wheel(cache / "builder", "cu13")
    _install_provider(monkeypatch, cache / "provider", [_spec()])
    consumer = cache / "consumer"
    consumer.mkdir()
    if symlink_prefix:
        alias = cache / "alias"
        try:
            alias.symlink_to(consumer, target_is_directory=True)
        except OSError as error:
            pytest.skip(f"Cannot create a symlink to the wheel prefix: {error}")
        consumer = alias
    relocate_wheel(consumer, "cu13")
    monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "1")
    assert _spec().build_and_load() == b"provider"

    relocate_wheel(consumer, "cu12")
    assert not _spec().is_compiled


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "case",
    ["other_kernel", "other_source", "other_arch", "other_dsl", "tvm_ffi_off"],
)
def test_provider_miss_falls_back_to_jit(cache, monkeypatch, case):
    provider_spec = _spec()
    meta = dict(provider_spec.provider_meta)
    arch = "sm103a"
    kwargs = {}
    if case == "other_kernel":
        kwargs["name"] = "k1"
    elif case == "other_source":
        kwargs["source"] = "changed"
    elif case == "other_arch":
        arch = "sm100a"
    elif case == "other_dsl":
        meta["cute_dsl_provider_version"] = "nvidia-cutlass-dsl==0.0.0"
    _install_provider(
        monkeypatch, cache / "provider", [provider_spec], arch=arch, meta=meta
    )
    if case == "tvm_ffi_off":
        spec = cute_dsl_core.JitSpecCuteDsl(
            "fam", "k0", None, "src", enable_tvm_ffi=False
        )
        # A different export format names a different module directory meta.
        assert spec.provider_meta != provider_spec.provider_meta
        return
    spec = _spec(payload=b"jit", **kwargs)
    assert not spec.is_compiled
    assert spec.build_and_load() == b"jit"
    assert spec.object_path.is_file()


@pytest.mark.cpu_only
def test_unloadable_provider_object_falls_back_to_jit(cache, monkeypatch):
    provider_root = cache / "provider"
    _install_provider(monkeypatch, provider_root, [_spec()])

    def load(spec, path):
        if Path(path).is_relative_to(provider_root):
            raise OSError("corrupt object")
        return Path(path).read_bytes()

    monkeypatch.setattr(cute_dsl_core.JitSpecCuteDsl, "_load_object", load)
    assert _spec(payload=b"jit").build_and_load() == b"jit"


@pytest.mark.cpu_only
def test_provider_meta_ignores_torch_and_python(cache, monkeypatch):
    spec = _spec()
    assert "cute_dsl_version" in spec.expected_meta
    assert "cute_dsl_version" not in spec.provider_meta
    version = spec.provider_meta["cute_dsl_provider_version"]
    assert "torch" not in version and "cpython" not in version
    assert spec.provider_meta["arch"] == spec.expected_meta["arch"] == "sm103a"


@pytest.mark.cpu_only
def test_source_hash_is_relocatable(tmp_path, monkeypatch):
    from flashinfer.jit import _cute_dsl_source as source

    package = tmp_path / "a" / "flashinfer"
    other = tmp_path / "b" / "flashinfer"
    for root in (package, other):
        (root / "kernels").mkdir(parents=True)
        (root / "kernels" / "k.py").write_text("x = 1\n")
    monkeypatch.delenv("FLASHINFER_CUTE_DSL_STRICT_CACHE_KEY", raising=False)
    monkeypatch.setattr(source, "_PACKAGE_DIR", package)
    first = source._hash_source_files((str(package / "kernels" / "k.py"),))
    monkeypatch.setattr(source, "_PACKAGE_DIR", other)
    assert source._hash_source_files((str(other / "kernels" / "k.py"),)) == first
    (other / "kernels" / "k.py").write_text("x = 2\n")
    assert source._hash_source_files((str(other / "kernels" / "k.py"),)) != first


def make_fake_spec(config):
    name, payload = config
    return cute_dsl_core.JitSpecCuteDsl(
        "fam", name, lambda: _ExportedKernel(payload.encode()), "src"
    )


def _fake_configs(arch):
    return {"k0": ("k0", "zero"), "k1": ("k1", "one")}


@pytest.mark.cpu_only
def test_package_then_serve(cache, monkeypatch):
    from cutlass.cutlass_dsl.cutlass import CuTeDSL, CuteExperimentalDSL

    # AOT sets the architecture in both DSLs before import in its spawned
    # workers. Mirror that in this already initialized consumer process.
    for dsl in (CuTeDSL, CuteExperimentalDSL):
        monkeypatch.setattr(dsl._get_dsl().envar, "arch", "sm_103a")
    operation = cute_dsl_aot.CuteDslAOTOperation(
        "fam", frozenset({"sm103a"}), _fake_configs, make_fake_spec
    )
    out = cache / "provider"
    summary = cute_dsl_aot.compile_and_package_cute_dsl(
        "sm103a", out, [operation], workers=1
    )
    spec = make_fake_spec(("k0", ""))
    assert summary == {spec.module_dir_name: 2}
    module_dir = out / spec.module_dir_name
    assert json.loads((module_dir / "meta.json").read_text()) == (
        make_fake_spec(("k0", "")).provider_meta
    )
    # Serve from the packaged provider with an empty JIT dir.
    monkeypatch.setattr(jit_env, "FLASHINFER_JIT_DIR", cache / "fresh")
    provider = jit_env.AOTProvider(
        "sm103a", "d", "0", out, frozenset({"sm103a"}), frozenset({module_dir.name})
    )
    monkeypatch.setattr(jit_env, "FLASHINFER_AOT_PROVIDERS", (provider,))
    cute_dsl_core._read_provider_meta.cache_clear()
    monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "1")
    # The selected device still matches the provider, while one live
    # compiler can follow a different first visible device on a mixed host.
    with monkeypatch.context() as mixed:
        mixed.setattr(CuTeDSL._get_dsl().envar, "arch", "sm_100a")
        mixed_spec = make_fake_spec(("k0", ""))
        assert mixed_spec.expected_meta["arch"] == "sm103a"
        with pytest.raises(cute_dsl_core.MissingJITCacheError):
            mixed_spec.build_and_load()
    for name, payload in (("k0", b"zero"), ("k1", b"one")):
        spec = cute_dsl_core.JitSpecCuteDsl(
            "fam", name, lambda: pytest.fail("compiled"), "src"
        )
        assert spec.build_and_load() == payload
    assert not (cache / "fresh").exists()


@pytest.mark.cpu_only
def test_registered_operations_enumerate_without_gpu():
    pytest.importorskip("cutlass")
    for operation in cute_dsl_aot.get_aot_operations():
        for arch in operation.architectures:
            configs = operation.configs(arch)
            assert configs, (operation.module_name, arch)
            for name in configs:
                assert cute_dsl_core.sanitize_symbol_name(name) == name


@pytest.mark.cpu_only
@pytest.mark.parametrize("sm_count", [148, 160])
def test_mm_mxfp8_provider_covers_runner_tactics(monkeypatch, sm_count):
    """Every kernel mm_mxfp8's cute-dsl runner can launch (bf16 out, PDL) is
    packaged, under the name and source hash the runtime looks up."""
    pytest.importorskip("cutlass")
    import types

    import torch

    from flashinfer.gemm import gemm_base
    from flashinfer.gemm.gemm_mm_fp4_cute_dsl import (
        _blockscaled_mxfp8_gemm_cache_key_files,
        _mm_mxfp8_cache_key,
        _mxfp8_blockscaled_kernel_disk_name,
    )
    from flashinfer.gemm.gemm_mm_mxfp8_cute_dsl_aot import (
        MM_MXFP8_CUTE_DSL_AOT_OPERATION as operation,
    )

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *a, **k: types.SimpleNamespace(
            multi_processor_count=sm_count, major=10, minor=3
        ),
    )
    configs = operation.configs("sm103a")
    runner = gemm_base._cute_dsl_gemm_mxfp8_runner(10, 3, True, torch.bfloat16)
    requested = set()
    # DeepSeek-V4.1-Flash dense shapes at TP8 plus odd and large extents.
    for n, k in ((1536, 5120), (4096, 1280), (5120, 4096), (512, 8192), (24576, 7168)):
        for m in (1, 3, 8, 16, 17, 32, 64, 200, 1024, 16384):
            a = torch.empty((m, k), device="meta")
            b = torch.empty((k, n), device="meta")
            out = torch.empty((m, n), device="meta")
            inputs = [a, b, None, None, torch.bfloat16, out, None]
            tactics = runner.get_valid_tactics(inputs, None)
            if m <= 32:  # the untuned low-M fallback
                tactics.append(
                    (
                        (128, 8 if m <= 8 else 16 if m <= 16 else 32),
                        (1, 1),
                        True,
                        False,
                        1,
                    )
                )
            for tile, cluster, swap, prefetch, slices in tactics:
                clc = gemm_base._mm_mxfp8_use_clc_scheduler(
                    tile,
                    cluster,
                    *((n, m) if swap else (m, n)),
                    slices,
                    sm_count // (cluster[0] * cluster[1]),
                )
                key = _mm_mxfp8_cache_key(
                    32, tile, cluster, swap, prefetch, True, torch.bfloat16, slices, clc
                )
                requested.add(_mxfp8_blockscaled_kernel_disk_name(key, 1, None))
    assert requested <= set(configs), sorted(requested - set(configs))[:5]
    assert any("_clc1_" in name for name in requested)

    spec = operation.make_spec(next(iter(configs.values())))
    assert spec.expected_meta["source_sha256"] == cute_dsl_core._hash_source_files(
        _blockscaled_mxfp8_gemm_cache_key_files()
    )
    assert spec.kernel_name.endswith("_macdyn")


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "arch,cc,sm_count",
    [
        ("sm100a", (10, 0), 148),
        ("sm100a", (10, 0), 160),
        ("sm103a", (10, 3), 148),
        ("sm103a", (10, 3), 160),
        ("sm107a", (10, 7), 160),
        ("sm107a", (10, 7), 224),
    ],
)
def test_mm_fp4_provider_covers_runner_tactics(monkeypatch, arch, cc, sm_count):
    """For model shapes in the table, every kernel mm_fp4's cute-dsl runner
    launches untuned or profiles (NVFP4, bf16 out, PDL, scalar alpha) is
    packaged, under the name and source hash the runtime looks up."""
    pytest.importorskip("cutlass")
    if arch == "sm107a":
        pytest.importorskip("cutlass.utils.rubin_helpers")
    import types

    import torch

    from flashinfer.gemm import gemm_base
    from flashinfer.gemm.gemm_mm_fp4_cute_dsl import (
        _blockscaled_gemm_cache_key_files,
        _blockscaled_kernel_disk_name,
        _mm_fp4_cache_key,
        mm_fp4_l2_policy,
    )
    from flashinfer.gemm.gemm_mm_fp4_cute_dsl_aot import (
        MM_FP4_CUTE_DSL_AOT_OPERATION as operation,
    )

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *a, **k: types.SimpleNamespace(
            multi_processor_count=sm_count, major=cc[0], minor=cc[1]
        ),
    )
    monkeypatch.setattr(gemm_base, "get_device_sm_count", lambda device: sm_count)
    gemm_base._select_sm100_mm_fp4_splitk_tactic.cache_clear()
    gemm_base._cute_dsl_gemm_fp4_runner.cache_clear()
    configs = operation.configs(arch)
    runner = gemm_base._cute_dsl_gemm_fp4_runner(*cc, True, torch.bfloat16, True)
    requested = set()

    def request(tactic, m):
        key = _mm_fp4_cache_key(
            16,
            tactic,
            True,
            torch.bfloat16,
            None,
            mm_fp4_l2_policy(m, tactic[0], tactic[2], tactic[4]),
        )
        requested.add(_blockscaled_kernel_disk_name(key, 1, None))

    # Llama-3.1-70B TP8 and Qwen3-235B-A22B TP8 attention.
    for n, k in ((1280, 8192), (8192, 1024), (7168, 8192), (8192, 3584), (1280, 4096)):
        for m in (1, 3, 8, 16, 17, 32, 64, 192, 200, 1024, 4096):
            # The autotuner enumerates tactics on inputs at the bucket's M: the
            # fixed schedule, plus the tuning M itself as a terminal bucket,
            # shipped for the generator's TERMINAL_MS (3 and 192 here).
            if m in (1, 3, 8, 16, 32, 64, 192, 1024, 4096):
                a = torch.empty((m, k // 2), dtype=torch.uint8, device="meta")
                b = torch.empty((k // 2, n), dtype=torch.uint8, device="meta")
                out = torch.empty((m, n), dtype=torch.bfloat16, device="meta")
                alpha = torch.empty((1,), device="meta")
                inputs = [a, b, None, None, alpha, None, out, None, None, None]
                for tactic in runner.get_valid_tactics(inputs, None):
                    request(tactic, m)
            request(
                gemm_base._select_mm_fp4_cute_dsl_untuned_tactic(
                    m, n, k, sm_count, cc[1], True, True, arch == "sm107a"
                ),
                m,
            )
    assert requested <= set(configs), sorted(requested - set(configs))[:5]
    if arch == "sm107a":
        assert {"sm103", "sm107"} <= {name.split("_")[5] for name in requested}

    spec = operation.make_spec(next(iter(configs.values())))
    assert spec.expected_meta["source_sha256"] == cute_dsl_core._hash_source_files(
        _blockscaled_gemm_cache_key_files()
    )
    assert spec.kernel_name.endswith("_macdyn")


def _check_generated_forms(script):
    """Run a form generator against its checked-in output."""
    import importlib.util
    import sys

    import torch

    path = Path(__file__).resolve().parents[3] / "scripts" / script
    spec = importlib.util.spec_from_file_location("_gen_forms", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    saved = {
        name: getattr(torch.cuda, name)
        for name in (
            "get_device_properties",
            "get_device_capability",
            "device",
            "current_device",
        )
    }
    try:
        spec.loader.exec_module(module)
        assert module.current() == module.generate(), f"rerun scripts/{script}"
    finally:
        for name, value in saved.items():
            setattr(torch.cuda, name, value)
        sys.modules.pop(spec.name, None)


@pytest.mark.cpu_only
def test_mm_fp4_form_list_is_current():
    """The generated form list matches the runner's current tactic lists."""
    pytest.importorskip("cutlass")
    _check_generated_forms("gen_cute_dsl_aot_fp4_forms.py")


@pytest.mark.cpu_only
def test_bf16_form_list_is_current():
    """The generated form list matches the runners' current tactic lists."""
    pytest.importorskip("cutlass")
    _check_generated_forms("gen_cute_dsl_aot_bf16_forms.py")


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "arch,cc,sm_count",
    [
        ("sm100a", (10, 0), 148),
        ("sm103a", (10, 3), 160),
        ("sm120a", (12, 0), 36),
        ("sm120a", (12, 0), 70),
        ("sm120a", (12, 0), 110),
        ("sm120a", (12, 0), 170),
        ("sm120a", (12, 0), 188),
    ],
)
def test_bf16_provider_covers_runner_tactics(monkeypatch, arch, cc, sm_count):
    """For covered dense model shapes, every direct and warp_splitk kernel
    mm_bf16's cute-dsl runners launch untuned or profile (BF16, PDL, no bias)
    is packaged under the name and source hash the runtime looks up."""
    pytest.importorskip("cutlass")
    import contextlib
    import types
    from dataclasses import astuple

    import torch

    from flashinfer.fused_moe.utils import get_hybrid_num_tokens_buckets
    from flashinfer.gemm.gemm_base import (
        _CUTE_DSL_BF16_MAX_M,
        _deepest_stage_per_config,
    )
    from flashinfer.gemm.gemm_bf16_cute_dsl_aot import (
        BF16_CUTE_DSL_AOT_OPERATIONS as operations,
    )
    from flashinfer.gemm.kernels import dense_bf16_gemm_direct as kd
    from flashinfer.gemm.kernels import dense_bf16_gemm_warp_splitk as kw

    smem_optin = 101376 if cc[0] == 12 else 232448
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *a, **k: types.SimpleNamespace(
            multi_processor_count=sm_count,
            major=cc[0],
            minor=cc[1],
            shared_memory_per_block_optin=smem_optin,
        ),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: cc)
    monkeypatch.setattr(torch.cuda, "device", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    kw._smem_capacity_of.cache_clear()
    try:
        ops_by_name = {op.module_name: op for op in operations}
        direct_op = ops_by_name["bf16_gemm_direct"]
        warp_op = ops_by_name["bf16_gemm_warp_splitk"]
        splitk_op = ops_by_name["bf16_gemm_splitk"]
        assert arch in direct_op.architectures
        assert arch in warp_op.architectures
        assert (arch in splitk_op.architectures) == (cc[0] != 12)

        direct_configs = direct_op.configs(arch)
        warp_configs = warp_op.configs(arch)
        assert direct_configs and warp_configs

        if cc[0] == 12:
            assert not splitk_op.configs(arch)
            assert cute_dsl_aot.provider_cute_dsl_targets("sm120f") == ("sm120a",)
            # Every SM120 warp_splitk form must fit SM120's 99 KB SMEM bound.
            for _, params in warp_configs.values():
                tactic = kw.WarpSplitKTactic(*params["tactic"])
                assert kw._smem_bytes(tactic) <= 101376

        buckets = set(get_hybrid_num_tokens_buckets(_CUTE_DSL_BF16_MAX_M))
        requested_direct = set()
        requested_warp = set()
        # Llama-3.1-8B TP1, Qwen3-8B TP1, and Gemma-3-27B TP2/TP8 dense projections.
        for n, k in (
            (6144, 4096),
            (4096, 4096),
            (28672, 4096),
            (4096, 14336),
            (4096, 12288),
            (5376, 2688),
            (5376, 10752),
        ):
            for m in (1, 2, 3, 4, 8, 16, 17, 32):
                tune = m in buckets
                if kd.is_direct_bf16_gemm_candidate_sm100(m, n):
                    try:
                        default = kd.default_tactic(m, n, k)
                    except ValueError:
                        default = None
                    if default is not None:
                        tactics = kd.autotune_tactics(m, n, k) if tune else []
                        for t in (*tactics, default):
                            requested_direct.add(
                                kd._disk_kernel_name(torch.bfloat16, k, t, True)
                            )
                default = kw.default_tactic(m, n, k)
                tactics = [astuple(t) for t in kw.autotune_tactics(m, n, k)]
                tactics = _deepest_stage_per_config(tactics, 3) if tune else []
                for t in (*tactics, astuple(default)):
                    requested_warp.add(
                        kw._disk_kernel_name(
                            torch.bfloat16,
                            k,
                            kw.WarpSplitKTactic(*t),
                            True,
                            False,
                        )
                    )
        assert requested_direct <= set(direct_configs), sorted(
            requested_direct - set(direct_configs)
        )[:5]
        assert requested_warp <= set(warp_configs), sorted(
            requested_warp - set(warp_configs)
        )[:5]

        direct_spec = direct_op.make_spec(next(iter(direct_configs.values())))
        assert direct_spec.expected_meta[
            "source_sha256"
        ] == cute_dsl_core._hash_source_files(kd._cache_key_files())
        warp_spec = warp_op.make_spec(next(iter(warp_configs.values())))
        assert warp_spec.expected_meta[
            "source_sha256"
        ] == cute_dsl_core._hash_source_files(kw._cache_key_files())
    finally:
        kw._smem_capacity_of.cache_clear()


@pytest.mark.cpu_only
def test_sparse_mla_row_plans_mirror_prepare():
    from flashinfer.attention.prims_ts_mla_decode_aot import _row_plans

    plans = list(_row_plans(16384))
    assert plans[:2] == [(1, 1, False), (2, 1, False)]
    assert plans[1023] == (1024, 1, False)
    assert plans[1024:] == [(1, cap, True) for cap in (2048, 4096, 8192, 16384)]
    assert list(_row_plans(240))[-1] == (240, 1, False)
    assert list(_row_plans(3000))[-1] == (1, 4096, True)


@pytest.mark.cpu_only
def test_sparse_mla_configs_are_planned_per_sku_without_gpu():
    pytest.importorskip("cutlass")
    import torch

    from flashinfer.attention import prims_ts_mla_decode_aot as aot

    capability = torch.cuda.get_device_capability
    for arch, skus in aot.SKUS.items():
        configs = aot._configs(arch)
        prefixes = {f"main_sm{cc[0]}{cc[1]}_" for _, cc, _ in skus}
        assert configs and all(n.startswith(tuple(prefixes)) for n in configs)
        # Every head count of every case contributes its own kernels.
        heads = {cfg[2].num_qo_heads for cfg in configs.values()}
        assert heads == {h for h, _ in aot.CASES}
    assert torch.cuda.get_device_capability is capability


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", ["sm100a", "sm103a"])
def test_sparse_mla_planning_preserves_device_caches(arch, monkeypatch):
    pytest.importorskip("cutlass")
    import functools
    from types import SimpleNamespace

    import torch

    from flashinfer import utils
    from flashinfer.attention import prims_ts_mla_decode_aot as aot

    # Use fresh caches without clearing any entries owned by other tests.
    queries = []
    for name in (
        "get_device_properties",
        "get_compute_capability",
        "device_support_pdl",
    ):
        query = functools.cache(getattr(utils, name).__wrapped__)
        monkeypatch.setattr(utils, name, query)
        queries.append(query)

    monkeypatch.setattr(aot, "CASES", ((12, 1),))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(major=8, minor=9),
    )
    # Bypass the per-arch cache populated by the provider enumeration test.
    plan = aot._configs_cached.__wrapped__

    def plan_names():
        before = [query.cache_info() for query in queries]
        names = dict(plan(arch)).keys()
        assert [query.cache_info() for query in queries] == before
        return names

    cold = plan_names()
    assert cold
    assert not utils.device_support_pdl(torch.device("cuda", 0))
    assert plan_names() == cold


@pytest.mark.cpu_only
@pytest.mark.parametrize(("arch", "cc"), [("sm100a", (10, 0)), ("sm103a", (10, 3))])
def test_sparse_mla_provider_covers_152_sm(arch, cc, monkeypatch):
    pytest.importorskip("cutlass")
    from flashinfer.attention import prims_ts_mla_decode_aot as aot

    # At 16 rows the 96-head schedule first differs between 148 and 152 SMs.
    monkeypatch.setattr(aot, "CASES", ((96, 16),))
    plan = aot._configs_cached.__wrapped__
    shipped = dict(plan(arch)).keys()

    def names_for(sms):
        monkeypatch.setattr(aot, "SKUS", {arch: ((sms, cc, sms),)})
        return dict(plan(arch)).keys()

    b = names_for(148)
    gb = names_for(152)
    assert gb - b
    assert b | gb <= shipped
