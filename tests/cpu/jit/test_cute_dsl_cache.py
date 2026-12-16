"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Tests for the CuTe-DSL kernel cache naming contract.

The kernel-name string is the sole per-kernel cache key: the module-level
meta.json guards arch / DSL version / source hash, but NOT per-kernel codegen
parameters. If a name function omits a codegen argument, two different
kernels collide on one artifact and the cache silently serves the wrong
binary. These tests enforce, for each cache adopter, that the name is a
function of every codegen argument:

1. Signature coverage: every parameter of each @functools.cache'd kernel
   getter appears in the name function's signature (catches a new parameter
   that was never threaded into the name).
2. Per-argument perturbation: changing any single name argument changes the
   returned name (catches a parameter that is accepted but ignored).

New cache adopters (other CuTe-DSL op families) should replicate this
pattern for their own name functions.
"""

import ast
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
import importlib.util
import inspect
import multiprocessing
import os
from pathlib import Path
import re
from threading import Event

import pytest
from filelock import FileLock, Timeout

pytest.importorskip("cutlass")

from flashinfer.gemm.gemm_svdquant import (  # noqa: E402
    _sm120_nvfp4_svdquant_runner,
    _sm120_nvfp4_svdquant_unfused_runner,
    _sm120_svdquant_kernel_name,
    _svdquant_kernel_source_files,
)

from flashinfer.quantization.kernels.nvfp4_quantize import (  # noqa: E402
    SF_LAYOUT_8x4,
    SF_LAYOUT_128x4,
    _get_compiled_kernel_nvfp4,
    _get_compiled_kernel_nvfp4_per_token,
    _get_compiled_kernel_nvfp4_tma,
    _nvfp4_kernel_name,
)
from flashinfer.quantization.nvfp4_quantization_utils import (  # noqa: E402
    NVFP44Over6Config,
    nvfp4_4over6_cache_key,
)

NVFP4_KERNEL_GETTERS = [
    _get_compiled_kernel_nvfp4,
    _get_compiled_kernel_nvfp4_per_token,
    _get_compiled_kernel_nvfp4_tma,
]

# Getter parameters that deliberately do NOT participate in the cache key.
# Empty today; add here (with justification) if a non-codegen parameter is
# ever introduced.
NVFP4_NON_CODEGEN_PARAMS: set = set()

# Baseline argument sets shared by the individual one-at-a-time perturbation tests.
NVFP4_NAME_BASELINE = {
    "variant": "swizzled",
    "dtype_key": "bfloat16",
    "K": 4096,
    "sf_layout": SF_LAYOUT_128x4,
    "enable_pdl": True,
    "disable_fp4_quant_fast_math": False,
    "silu_and_mul": False,
    "nvfp4_4over6_config": None,
    "global_scale_is_tensor": True,
    "smooth_quant": False,
    "fold_out_scale": False,
}

SVDQUANT_NAME_BASELINE = {
    "rank": 32,
    "with_bias": False,
    "mma_tiler_mn": (64, 64),
    "tile_k": 128,
    "swap_ab": False,
    "max_active_clusters": 1,
    "enable_pdl": False,
    "enable_iket": False,
}


@pytest.mark.cpu_only
@pytest.mark.parametrize("getter", NVFP4_KERNEL_GETTERS)
def test_nvfp4_kernel_name_signature_covers_codegen_params(getter):
    """Every kernel-getter parameter must be expressible in the cache key.

    Fails the moment someone adds a parameter to a kernel getter without
    threading it through the name function.
    """
    getter_params = set(inspect.signature(getter).parameters)
    name_params = set(inspect.signature(_nvfp4_kernel_name).parameters)
    missing = getter_params - name_params - NVFP4_NON_CODEGEN_PARAMS
    assert not missing, (
        f"{getter.__name__} has codegen parameter(s) {sorted(missing)} that "
        "_nvfp4_kernel_name cannot encode. Add them to the name function "
        "(or, if provably non-codegen, to NVFP4_NON_CODEGEN_PARAMS with a "
        "justification)."
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "param,alternate",
    [
        pytest.param("variant", "linear", id="variant"),
        pytest.param("dtype_key", "float16", id="dtype_key"),
        pytest.param("K", 2048, id="K"),
        pytest.param("sf_layout", SF_LAYOUT_8x4, id="sf_layout"),
        pytest.param("enable_pdl", False, id="enable_pdl"),
        pytest.param(
            "disable_fp4_quant_fast_math",
            True,
            id="disable_fp4_quant_fast_math",
        ),
        pytest.param("silu_and_mul", True, id="silu_and_mul"),
        pytest.param(
            "nvfp4_4over6_config",
            NVFP44Over6Config(),
            id="nvfp4_4over6_config",
        ),
        pytest.param("global_scale_is_tensor", False, id="global_scale_is_tensor"),
        pytest.param("smooth_quant", True, id="smooth_quant"),
        pytest.param("pair_fp8_blocks", True, id="pair_fp8_blocks"),
        pytest.param("fold_out_scale", True, id="fold_out_scale"),
        pytest.param("threads", 128, id="threads"),
        pytest.param("has_valid_rows", True, id="has_valid_rows"),
        pytest.param("rows_per_group", 64, id="rows_per_group"),
        pytest.param("sf_rows_per_group", 128, id="sf_rows_per_group"),
        pytest.param("threads_per_row", 16, id="threads_per_row"),
    ],
)
def test_nvfp4_kernel_name_varies_with_every_argument(param, alternate):
    """Changing any single argument must change the kernel name.

    Catches arguments that the name function accepts but ignores.
    """
    baseline_name = _nvfp4_kernel_name(**NVFP4_NAME_BASELINE)
    kwargs = dict(NVFP4_NAME_BASELINE)
    kwargs[param] = alternate
    assert _nvfp4_kernel_name(**kwargs) != baseline_name, (
        f"_nvfp4_kernel_name ignores argument {param!r}: two different "
        "kernel specializations would collide on one cache artifact."
    )


@pytest.mark.cpu_only
def test_nvfp4_per_token_signature_and_sf_zero_alignment():
    """Verify positional compatibility of _get_compiled_kernel_nvfp4_per_token
    and implicit 16-row SF zero alignment for routed-MoE sf_rows_per_group."""
    import cutlass

    from flashinfer.quantization.kernels.nvfp4_quantize import (
        NVFP4QuantizePerTokenKernel,
    )

    params = list(inspect.signature(_get_compiled_kernel_nvfp4_per_token).parameters)
    assert params.index("threads") < params.index("has_valid_rows")
    assert params.index("has_valid_rows") < params.index("rows_per_group")
    assert params.index("rows_per_group") < params.index("sf_rows_per_group")
    assert params.index("sf_rows_per_group") < params.index("threads_per_row")

    routed = NVFP4QuantizePerTokenKernel(
        cutlass.BFloat16, K=256, rows_per_group=64, sf_rows_per_group=128
    )
    assert routed.sf_zero_alignment == 16

    plain = NVFP4QuantizePerTokenKernel(cutlass.BFloat16, K=256, rows_per_group=64)
    assert plain.sf_zero_alignment == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "param,alternate",
    [
        pytest.param("rank", 64, id="rank"),
        pytest.param("with_bias", True, id="with_bias"),
        pytest.param("mma_tiler_mn", (128, 64), id="mma_tiler_mn"),
        pytest.param("tile_k", 256, id="tile_k"),
        pytest.param("swap_ab", True, id="swap_ab"),
        pytest.param("max_active_clusters", 2, id="max_active_clusters"),
        pytest.param("enable_pdl", True, id="enable_pdl"),
        pytest.param("enable_iket", True, id="enable_iket"),
    ],
)
def test_sm120_svdquant_kernel_name_varies_with_every_argument(param, alternate):
    baseline_name = _sm120_svdquant_kernel_name(**SVDQUANT_NAME_BASELINE)
    kwargs = dict(SVDQUANT_NAME_BASELINE)
    kwargs[param] = alternate
    assert _sm120_svdquant_kernel_name(**kwargs) != baseline_name


@pytest.mark.cpu_only
def test_sm120_svdquant_kernel_name_is_symbol_safe():
    name = _sm120_svdquant_kernel_name(
        **{**SVDQUANT_NAME_BASELINE, "mma_tiler_mn": (128, 64), "enable_iket": True}
    )
    assert re.fullmatch(r"[A-Za-z0-9_]+", name), name


@pytest.mark.cpu_only
def test_sm120_svdquant_source_fingerprint_covers_layout_helpers():
    from flashinfer.cute_dsl import utils as cute_dsl_utils
    from flashinfer.gemm.kernels import dense_blockscaled_gemm_sm120_b12x

    sources = _svdquant_kernel_source_files()
    assert cute_dsl_utils.__file__ in sources
    assert dense_blockscaled_gemm_sm120_b12x.__file__ in sources


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "runner_factory",
    [
        _sm120_nvfp4_svdquant_runner,
        _sm120_nvfp4_svdquant_unfused_runner,
    ],
)
def test_svdquant_autotune_cache_distinguishes_pdl(runner_factory):
    disabled = runner_factory(False)
    enabled = runner_factory(True)
    assert disabled.get_cache_key_extras([]) == (False,)
    assert enabled.get_cache_key_extras([]) == (True,)


@pytest.mark.cpu_only
def test_sm100_svdquant_autotune_cache_distinguishes_pdl(monkeypatch):
    from flashinfer.gemm import gemm_svdquant

    monkeypatch.setattr(gemm_svdquant, "get_nvfp4_svdquant_module", object)
    disabled = gemm_svdquant._nvfp4_svdquant_gemm_runner(False)
    enabled = gemm_svdquant._nvfp4_svdquant_gemm_runner(True)
    assert disabled.get_cache_key_extras([]) == (False,)
    assert enabled.get_cache_key_extras([]) == (True,)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "config",
    [
        NVFP44Over6Config(),
        NVFP44Over6Config(e4m3_max=256),
        NVFP44Over6Config(err_mode="MSE"),
        NVFP44Over6Config(err_use_fast_math=True),
    ],
)
def test_nvfp4_kernel_name_distinguishes_4over6_configs(config):
    """Each field of NVFP44Over6Config must be reflected in the name."""
    base = _nvfp4_kernel_name(**{**NVFP4_NAME_BASELINE, "nvfp4_4over6_config": None})
    with_cfg = _nvfp4_kernel_name(
        **{**NVFP4_NAME_BASELINE, "nvfp4_4over6_config": config}
    )
    assert with_cfg != base
    # And distinct configs must not collide with each other.
    others = [
        NVFP44Over6Config(),
        NVFP44Over6Config(e4m3_max=256),
        NVFP44Over6Config(err_mode="MSE"),
        NVFP44Over6Config(err_use_fast_math=True),
    ]
    names = {
        _nvfp4_kernel_name(**{**NVFP4_NAME_BASELINE, "nvfp4_4over6_config": c})
        for c in others
    }
    assert len(names) == len(others)


# Kernel names as they were produced *before* the public ``nvfp4_4over6``
# parameter existed. The name is the artifact's directory/symbol component in
# ``cached_ops/nvfp4_quantize_<arch>_cute_dsl/``, so changing any of these
# strings silently invalidates every existing user's on-disk CuTe-DSL cache and
# forces a full recompile on upgrade. The tests above only assert
# *distinctness*, which a wholesale renaming would satisfy.
NVFP4_LEGACY_KERNEL_NAMES = [
    ({}, "swizzled_bfloat16_k4096_sf0_pdl1"),
    ({"enable_pdl": False}, "swizzled_bfloat16_k4096_sf0_pdl0"),
    ({"variant": "linear"}, "linear_bfloat16_k4096_sf0_pdl1"),
    ({"dtype_key": "float16"}, "swizzled_float16_k4096_sf0_pdl1"),
    ({"K": 2048}, "swizzled_bfloat16_k2048_sf0_pdl1"),
    ({"sf_layout": SF_LAYOUT_8x4}, "swizzled_bfloat16_k4096_sf1_pdl1"),
    ({"global_scale_is_tensor": False}, "swizzled_bfloat16_k4096_sf0_pdl1_host_sf"),
    ({"silu_and_mul": True}, "swizzled_bfloat16_k4096_sf0_pdl1_silu"),
    (
        {"disable_fp4_quant_fast_math": True},
        "swizzled_bfloat16_k4096_sf0_pdl1_nofastmath",
    ),
    # Suffix order is part of the string: host_sf, silu, nofastmath, 4over6.
    (
        {
            "global_scale_is_tensor": False,
            "silu_and_mul": True,
            "disable_fp4_quant_fast_math": True,
        },
        "swizzled_bfloat16_k4096_sf0_pdl1_host_sf_silu_nofastmath",
    ),
    (
        {"nvfp4_4over6_config": NVFP44Over6Config()},
        "swizzled_bfloat16_k4096_sf0_pdl1_4over6_448_MAE_0",
    ),
    (
        {
            "nvfp4_4over6_config": NVFP44Over6Config(
                e4m3_max=256, err_mode="MSE", err_use_fast_math=True
            )
        },
        "swizzled_bfloat16_k4096_sf0_pdl1_4over6_256_MSE_1",
    ),
]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "overrides,expected",
    NVFP4_LEGACY_KERNEL_NAMES,
    ids=[name for _, name in NVFP4_LEGACY_KERNEL_NAMES],
)
def test_nvfp4_kernel_name_is_unchanged_from_pre_4over6_api(overrides, expected):
    """Pin the exact legacy strings, not just their distinctness.

    ``nvfp4_4over6_config=None`` in particular must produce byte-for-byte the
    name it always has: that is the cache entry every existing user already
    has on disk for plain NVFP4.
    """
    assert _nvfp4_kernel_name(**{**NVFP4_NAME_BASELINE, **overrides}) == expected


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "config",
    [
        None,
        NVFP44Over6Config(),
        NVFP44Over6Config(e4m3_max=256),
        NVFP44Over6Config(err_mode="MSE"),
        NVFP44Over6Config(err_use_fast_math=True),
        NVFP44Over6Config(e4m3_max=256, err_mode="MSE", err_use_fast_math=True),
    ],
    ids=repr,
)
def test_nvfp4_kernel_name_suffix_is_the_shared_cache_key(config):
    """The kernel-name suffix and ``nvfp4_4over6_cache_key`` must not drift.

    Two formatters for one recipe is how a rename slips through: the MoE
    autotuner's cache-key extras use ``nvfp4_4over6_cache_key``, so if the
    kernel name stopped agreeing with it, the tactic cache and the kernel
    artifact would disagree about which recipe they hold.
    """
    base = _nvfp4_kernel_name(**{**NVFP4_NAME_BASELINE, "nvfp4_4over6_config": None})
    name = _nvfp4_kernel_name(**{**NVFP4_NAME_BASELINE, "nvfp4_4over6_config": config})
    if config is None:
        # "off" is spelled as the *absence* of a suffix in the kernel name.
        assert name == base
        assert nvfp4_4over6_cache_key(config) == "off"
    else:
        assert name == f"{base}_{nvfp4_4over6_cache_key(config)}"


@pytest.mark.cpu_only
def test_nvfp4_kernel_name_is_symbol_safe():
    """Names must already be valid symbol/filename components.

    JitSpecCuteDsl sanitizes names before use; a name relying on that
    sanitization could collide with a different name that sanitizes to the
    same string, so the raw name must not need it.
    """
    for cfg in (None, NVFP44Over6Config(err_mode="MSE")):
        name = _nvfp4_kernel_name(**{**NVFP4_NAME_BASELINE, "nvfp4_4over6_config": cfg})
        assert re.fullmatch(r"[0-9A-Za-z_]+", name), name


# ---------------------------------------------------------------------------
# mm_fp4 (flashinfer/gemm/gemm_mm_fp4_cute_dsl.py) cache adopter
# ---------------------------------------------------------------------------

import torch  # noqa: E402

from flashinfer.gemm.gemm_mm_fp4_cute_dsl import (  # noqa: E402
    _blockscaled_mxfp8_gemm_cache_key_files,
    _blockscaled_kernel_disk_name,
    _compile_block_scaled_gemm,
    _mxfp8_blockscaled_kernel_disk_name,
    _mm_mxfp8_sm107_cache_key,
    _mxfp8_sm107_kernel_disk_name,
    _mm_mxfp8_sm120_cache_key,
    _mxfp8_sm120_kernel_disk_name,
    _blockscaled_mxfp8_sm120_cache_key_files,
    _blockscaled_mxfp8_sm107_cache_key_files,
    _mm_fp4_cache_key,
    _mm_mxfp8_cache_key,
)

# A baseline argument set and, for each argument, a distinct alternative.
MM_FP4_NAME_BASELINE = {
    "sf_vec_size": 16,
    "mma_tiler_mn": (256, 128),
    "cluster_shape_mn": (2, 1),
    "swap_ab": False,
    "use_prefetch": False,
    "kernel_type": "sm100",
    "use_tma_store": None,
    "enable_pdl": False,
    "out_dtype": torch.bfloat16,
    "per_token_alpha": None,
    "l2_policy": None,
    "batch_size": 1,
    "max_active_clusters": 74,
}
MM_FP4_NAME_PERTURBED = {
    "sf_vec_size": 32,
    "mma_tiler_mn": (128, 256),  # transpose of baseline: catches mixed-up axes
    "cluster_shape_mn": (1, 2),
    "swap_ab": True,
    "use_prefetch": True,
    "kernel_type": "sm103",
    "use_tma_store": True,
    "enable_pdl": True,
    "out_dtype": torch.float16,
    "per_token_alpha": "m",
    "l2_policy": "a_ef",
    "batch_size": 2,
    "max_active_clusters": 148,
}


def _mm_fp4_name(**kwargs):
    tactic = (
        kwargs["mma_tiler_mn"],
        kwargs["cluster_shape_mn"],
        kwargs["swap_ab"],
        kwargs["use_prefetch"],
        kwargs["kernel_type"],
        kwargs["use_tma_store"],
    )
    cache_key = _mm_fp4_cache_key(
        kwargs["sf_vec_size"],
        tactic,
        kwargs["enable_pdl"],
        kwargs["out_dtype"],
        kwargs["per_token_alpha"],
        kwargs["l2_policy"],
    )
    return _blockscaled_kernel_disk_name(
        cache_key, kwargs["batch_size"], kwargs["max_active_clusters"]
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("param", sorted(MM_FP4_NAME_BASELINE))
def test_mm_fp4_kernel_name_varies_with_every_argument(param):
    """Changing any single codegen argument must change the kernel name, and
    names must be symbol-safe as produced (see the nvfp4 twins above)."""
    baseline_name = _mm_fp4_name(**MM_FP4_NAME_BASELINE)
    kwargs = dict(MM_FP4_NAME_BASELINE)
    kwargs[param] = MM_FP4_NAME_PERTURBED[param]
    perturbed_name = _mm_fp4_name(**kwargs)
    assert perturbed_name != baseline_name, (
        f"_blockscaled_kernel_disk_name ignores argument {param!r}: two "
        "different kernel specializations would collide on one cache artifact."
    )
    for name in (baseline_name, perturbed_name):
        assert re.fullmatch(r"[0-9A-Za-z_]+", name), name


def _imported_kernel_sources(path, root):
    """``flashinfer.gemm.kernels`` source files imported anywhere in ``path``."""
    package = ".".join(path.relative_to(root).parent.parts)
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            base = importlib.util.resolve_name(
                "." * node.level + (node.module or ""), package
            )
            names = [base, *(f"{base}.{alias.name}" for alias in node.names)]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            continue
        for name in names:
            if name.startswith("flashinfer.gemm.kernels."):
                module = root.joinpath(*name.split("."))
                for source in (module.with_suffix(".py"), module / "__init__.py"):
                    if source.is_file():
                        yield source.resolve()


@pytest.mark.cpu_only
def test_mm_fp4_source_fingerprint_covers_imported_kernel_modules():
    """A kernel helper missing from the fingerprint lets a warm cache go stale."""
    import flashinfer
    from flashinfer.gemm.gemm_mm_fp4_cute_dsl import _blockscaled_gemm_cache_key_files
    from flashinfer.gemm import kernels

    root = Path(flashinfer.__file__).resolve().parent.parent
    kernels_dir = Path(kernels.__file__).resolve().parent
    sources = {Path(f).resolve() for f in _blockscaled_gemm_cache_key_files()}
    pending = [s for s in sources if kernels_dir in s.parents]
    seen = set(pending)
    while pending:
        for dep in _imported_kernel_sources(pending.pop(), root):
            if dep not in seen:
                seen.add(dep)
                pending.append(dep)
    missing = sorted(str(p.relative_to(root)) for p in seen - sources)
    assert not missing, f"mm_fp4 source fingerprint omits {missing}"


class _ExportedKernel:
    def __init__(self, payload):
        self.payload = payload

    def export_to_c(self, path, function_name):
        Path(path).write_bytes(self.payload)


@pytest.fixture
def cute_dsl_cache(monkeypatch, tmp_path):
    from flashinfer.jit import cute_dsl_core

    monkeypatch.setattr(cute_dsl_core.jit_env, "FLASHINFER_JIT_DIR", tmp_path)
    monkeypatch.setattr(cute_dsl_core, "get_tmpdir", lambda: tmp_path)
    monkeypatch.setattr(
        cute_dsl_core.JitSpecCuteDsl,
        "_load_from_disk",
        lambda spec: spec.object_path.read_bytes(),
    )
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_80")
    monkeypatch.delenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", raising=False)
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)
    return cute_dsl_core


def _compile_in_worker(tmp_path, name, compiling):
    from flashinfer.jit import cute_dsl_core as cache

    cache.jit_env.FLASHINFER_JIT_DIR = tmp_path

    def compile_kernel():
        compiling.wait(timeout=30)
        return _ExportedKernel(b"kernel")

    spec = cache.JitSpecCuteDsl("shared", name, compile_kernel, "source")
    spec.compile_and_persist()


@pytest.mark.cpu_only
def test_different_kernels_compile_concurrently(cute_dsl_cache, tmp_path):
    cache = cute_dsl_cache
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    workers = [
        ctx.Process(target=_compile_in_worker, args=(tmp_path, name, barrier))
        for name in ("a", "b")
    ]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=90)
            assert worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.kill()
                worker.join()
    for name in ("a", "b"):
        spec = cache.JitSpecCuteDsl(
            "shared", name, lambda: pytest.fail("cache miss"), "source"
        )
        assert spec.build_and_load() == b"kernel"


@pytest.mark.cpu_only
def test_compiler_options_are_isolated_between_threads(cute_dsl_cache):
    cache = cute_dsl_cache
    entered, release, attempted = Event(), Event(), Event()
    options = []

    def compile_first():
        options.append("first")
        entered.set()
        assert release.wait(timeout=10)
        assert options.pop() == "first"
        return _ExportedKernel(b"first")

    def compile_second():
        assert options == []
        return _ExportedKernel(b"second")

    def second_build():
        attempted.set()
        return cache.build_and_load_cute_dsl_kernel("shared", "second", compile_second)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(
            cache.build_and_load_cute_dsl_kernel, "shared", "first", compile_first
        )
        try:
            assert entered.wait(timeout=10)
            second = pool.submit(second_build)
            assert attempted.wait(timeout=10)
            with pytest.raises(FuturesTimeoutError):
                second.result(timeout=0.1)
        finally:
            release.set()
        assert first.result(timeout=10) == b"first"
        assert second.result(timeout=10) == b"second"


@pytest.mark.cpu_only
def test_cache_read_discards_a_replaced_generation(cute_dsl_cache, monkeypatch):
    cache = cute_dsl_cache

    def make(key):
        return cache.JitSpecCuteDsl(
            "shared", "a", lambda: _ExportedKernel(b"kernel"), key
        )

    first, replacement = make("one"), make("two")
    first.compile_and_persist()

    def load_then_replace():
        value = first.object_path.read_bytes()
        replacement.compile_and_persist()
        return value

    monkeypatch.setattr(first, "_load_from_disk", load_then_replace)
    assert first.try_load() is None
    assert not first.is_compiled and replacement.is_compiled

    def deny_read(*args, **kwargs):
        raise PermissionError("cache read denied")

    with monkeypatch.context() as denied:
        denied.setattr(Path, "open", deny_read)
        assert not replacement.is_compiled
    monkeypatch.setattr(replacement, "_load_from_disk", deny_read)
    with pytest.raises(PermissionError, match="cache read denied"):
        replacement.load()

    rmtree = cache.shutil.rmtree

    def remove_retired_directory(path):
        assert not replacement.meta_path.exists()
        rmtree(path)

    monkeypatch.setattr(cache.shutil, "rmtree", remove_retired_directory)

    def invalidate_during_load():
        make("three").compile_and_persist()
        raise FileNotFoundError("sibling invalidated the object")

    monkeypatch.setattr(replacement, "_load_from_disk", invalidate_during_load)
    assert replacement.load() is replacement._compiled_kernel


@pytest.mark.cpu_only
@pytest.mark.parametrize("engine_less_export", [False, True])
def test_failed_export_does_not_retry_an_unloadable_object(
    cute_dsl_cache, monkeypatch, engine_less_export
):
    """A failed export returns the in-process kernel, not the old object's error."""
    cache = cute_dsl_cache
    cache.JitSpecCuteDsl(
        "shared", "a", lambda: _ExportedKernel(b"old"), "source"
    ).compile_and_persist()

    compiled = object()
    spec = cache.JitSpecCuteDsl(
        "shared",
        "a",
        lambda: compiled,
        "source",
        export_compile_fn=(
            (lambda: _ExportedKernel(b"engine-less")) if engine_less_export else None
        ),
    )

    def unloadable():
        raise RuntimeError("corrupt cached object")

    def deny_export(path):
        raise PermissionError("read-only cache")

    monkeypatch.setattr(spec, "_load_from_disk", unloadable)
    monkeypatch.setattr(spec, "_export_object", deny_export)
    assert spec.build_and_load() is compiled
    assert spec.object_path.read_bytes() == b"old"


@pytest.mark.cpu_only
def test_same_kernel_lock_is_held_until_publication(cute_dsl_cache, monkeypatch):
    cache = cute_dsl_cache
    exporting, release = Event(), Event()
    builds = []

    def compile_kernel():
        builds.append(1)
        return _ExportedKernel(b"kernel")

    def spec(kernel_name="same"):
        return cache.JitSpecCuteDsl("shared", kernel_name, compile_kernel, "source")

    first_spec = spec()
    export = first_spec._export_object

    def blocked_export(path):
        exporting.set()
        assert release.wait(timeout=5)
        export(path)

    monkeypatch.setattr(first_spec, "_export_object", blocked_export)
    missed = Event()

    class CacheFillingSpec(cache.JitSpecCuteDsl):
        @property
        def is_compiled(self):
            hit = super().is_compiled
            if not hit:
                missed.set()
            return hit

    waiter = CacheFillingSpec("shared", "same", compile_kernel, "source")
    with ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(first_spec.build_and_load)
        try:
            assert exporting.wait(timeout=5)
            with pytest.raises(Timeout), FileLock(spec().lock_path, timeout=0):
                pytest.fail("the publishing worker must still hold the kernel lock")
            second = pool.submit(spec().build_and_load)
            filling = pool.submit(waiter.compile_and_persist, force=False)
            assert missed.wait(timeout=5)
        finally:
            release.set()
        assert filling.result(timeout=10) is None
        assert first.result(timeout=10) == second.result(timeout=10) == b"kernel"
    assert len(builds) == 1
    spec().compile_and_persist()
    assert len(builds) == 2  # Explicit unconditional rebuild.

    # A read-only deployment can load a cached sibling after a miss.
    monkeypatch.setattr(
        cache, "get_tmpdir", lambda: pytest.fail("read-only cache requested a lock")
    )
    monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "1")
    missing = spec("missing")
    with pytest.raises(cache.MissingJITCacheError) as exc:
        missing.build_and_load()
    assert exc.value.spec is missing
    assert spec().is_compiled and spec().build_and_load() == b"kernel"


@pytest.fixture
def read_only_jit_dir(cute_dsl_cache, monkeypatch, tmp_path):
    """A JIT dir whose lock directory cannot be created or written."""
    if os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    from flashinfer.jit import core

    cache = cute_dsl_cache
    jit_dir = tmp_path / "cached_ops"
    jit_dir.mkdir()
    monkeypatch.setattr(cache.jit_env, "FLASHINFER_JIT_DIR", jit_dir)
    monkeypatch.setattr(cache, "get_tmpdir", core.get_tmpdir)
    monkeypatch.setattr(cache, "_cache_not_writable_logged", False)
    warnings = []
    monkeypatch.setattr(cache.logger, "warning", warnings.append)
    yield jit_dir, warnings
    for path in (jit_dir, jit_dir / "tmp"):
        if path.exists():
            path.chmod(0o755)


@pytest.mark.cpu_only
@pytest.mark.parametrize("tmp_exists", [False, True])
def test_read_only_cache_compiles_in_process(
    cute_dsl_cache, read_only_jit_dir, tmp_exists
):
    cache = cute_dsl_cache
    jit_dir, warnings = read_only_jit_dir
    if tmp_exists:
        (jit_dir / "tmp").mkdir()
        (jit_dir / "tmp").chmod(0o555)
    jit_dir.chmod(0o555)

    compiled = []

    def compile_fn(name):
        compiled.append(name)
        return name

    for name in ("a", "b"):
        kernel = cache.build_and_load_cute_dsl_kernel(
            "shared", name, lambda name=name: compile_fn(name), source_sha256="source"
        )
        assert kernel == name
    assert compiled == ["a", "b"]
    assert len(warnings) == 1 and "not writable" in warnings[0]
    assert (jit_dir / "tmp").exists() == tmp_exists


@pytest.mark.cpu_only
def test_read_only_cache_keeps_hits_and_disable_jit(
    cute_dsl_cache, read_only_jit_dir, monkeypatch
):
    cache = cute_dsl_cache
    jit_dir, warnings = read_only_jit_dir
    cache.JitSpecCuteDsl(
        "shared", "a", lambda: _ExportedKernel(b"kernel"), "source"
    ).compile_and_persist()
    (jit_dir / "tmp").chmod(0o555)
    jit_dir.chmod(0o555)

    def no_compile():
        pytest.fail("cache hit recompiled")

    assert (
        cache.build_and_load_cute_dsl_kernel(
            "shared", "a", no_compile, source_sha256="source"
        )
        == b"kernel"
    )
    monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "1")
    with pytest.raises(cache.MissingJITCacheError):
        cache.build_and_load_cute_dsl_kernel(
            "shared", "b", no_compile, source_sha256="source"
        )
    assert warnings == []


@pytest.mark.cpu_only
def test_compile_errors_propagate_on_read_only_cache(cute_dsl_cache, read_only_jit_dir):
    cache = cute_dsl_cache
    jit_dir, _ = read_only_jit_dir
    jit_dir.chmod(0o555)

    def failing_compile():
        raise ValueError("bad kernel")

    with pytest.raises(ValueError, match="bad kernel"):
        cache.build_and_load_cute_dsl_kernel(
            "shared", "a", failing_compile, source_sha256="source"
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("lock", ["kernel", "module"])
def test_unopenable_lock_file_compiles_in_process(
    cute_dsl_cache, read_only_jit_dir, lock
):
    """A write-only (0200) lock passes os.access(W_OK) but FileLock opens it O_RDWR."""
    cache = cute_dsl_cache
    _, warnings = read_only_jit_dir
    spec = cache.JitSpecCuteDsl("shared", "a", lambda: None, "source")
    lock_path = spec.lock_path if lock == "kernel" else spec.module_lock_path
    lock_path.touch()
    lock_path.chmod(0o200)

    compiled = []

    def compile_fn():
        compiled.append(_ExportedKernel(b"kernel"))
        return compiled[-1]

    kernel = cache.build_and_load_cute_dsl_kernel(
        "shared", "a", compile_fn, source_sha256="source"
    )
    assert len(compiled) == 1 and kernel is compiled[0]
    assert not spec.object_path.exists()
    assert len(warnings) == 1 and "not writable" in warnings[0]


@pytest.mark.cpu_only
@pytest.mark.parametrize("change", ["policy", "layout", "tactic"])
def test_sm12x_disk_cache_tracks_codegen_changes(
    cute_dsl_cache, monkeypatch, tmp_path, change
):
    """Policy selection may change without rebuilding an unchanged specialization."""
    from flashinfer.cute_dsl import utils as cute_dsl_utils
    from flashinfer.gemm import gemm_mm_fp4_cute_dsl as helpers
    from flashinfer.gemm.kernels.sm12x_cute import policy, runner
    from flashinfer.jit import MissingJITCacheError

    cute_dsl_core = cute_dsl_cache
    policy_file = tmp_path / "policy.py"
    layout_file = tmp_path / "layout.py"
    policy_file.write_text("PREFERRED_TILE_K = 256\n")
    layout_file.write_text("SF_LAYOUT_REVISION = 1\n")
    monkeypatch.setattr(policy, "__file__", str(policy_file))
    monkeypatch.setattr(cute_dsl_utils, "__file__", str(layout_file))
    monkeypatch.setattr(cute_dsl_utils, "get_max_active_clusters", lambda _: 48)
    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_121a")
    builds = []

    def make_compile_fn(kernel, *args):
        def compile_kernel():
            builds.append(kernel)
            return _ExportedKernel(str(len(builds)).encode())

        return compile_kernel

    monkeypatch.setattr(helpers, "_make_blockscaled_gemm_compile_fn", make_compile_fn)
    loaded = []

    def load_from_disk(spec):
        loaded.append(spec)
        return spec.object_path.read_bytes()

    monkeypatch.setattr(cute_dsl_core.JitSpecCuteDsl, "_load_from_disk", load_from_disk)
    tactic = policy.RAW_TACTICS[0]

    def load(choice):
        # Bypass the in-process cache so every call checks the persisted artifact.
        return runner._compile(128, 34816, 5120, choice, compute_capability=(12, 1))

    first = load(tactic)
    with monkeypatch.context() as patch:
        patch.setenv("FLASHINFER_DISABLE_JIT", "1")
        assert load(tactic) == first
    cached_spec = loaded[-1]
    assert len(builds) == 1
    choice = tactic
    if change == "policy":
        policy_file.write_text("PREFERRED_TILE_K = 512\n")
    elif change == "layout":
        layout_file.write_text("SF_LAYOUT_REVISION = 2\n")
    else:
        choice = policy.RAW_TACTICS[1]

    if change != "policy":
        with monkeypatch.context() as patch:
            patch.setenv("FLASHINFER_DISABLE_JIT", "1")
            with pytest.raises(MissingJITCacheError):
                load(choice)
    updated = load(choice)
    if change == "layout":
        with pytest.raises(RuntimeError, match="No valid cached"):
            cached_spec.load()
    if change == "policy":
        assert updated == first
        assert len(builds) == 1
    else:
        assert updated != first
        assert len(builds) == 2
    assert load(tactic) == (updated if change == "layout" else first)
    assert len(builds) == (1 if change == "policy" else 2)


# ---------------------------------------------------------------------------
# mm_mxfp8 SM100 cache adopter
# ---------------------------------------------------------------------------

MM_MXFP8_NAME_BASELINE = {
    "sf_vec_size": 32,
    "mma_tiler_mn": (128, 128),
    "cluster_shape_mn": (2, 1),
    "swap_ab": False,
    "use_prefetch": False,
    "enable_pdl": False,
    "out_dtype": torch.bfloat16,
    "split_k_slices": 1,
    "batch_size": 1,
    "max_active_clusters": 74,
}
MM_MXFP8_NAME_PERTURBED = {
    "sf_vec_size": 16,
    "mma_tiler_mn": (256, 64),
    "cluster_shape_mn": (1, 2),
    "swap_ab": True,
    "use_prefetch": True,
    "enable_pdl": True,
    "out_dtype": torch.float16,
    "split_k_slices": 4,
    "batch_size": 2,
    "max_active_clusters": 148,
}


def _mm_mxfp8_name(**kwargs):
    cache_key = _mm_mxfp8_cache_key(
        kwargs["sf_vec_size"],
        kwargs["mma_tiler_mn"],
        kwargs["cluster_shape_mn"],
        kwargs["swap_ab"],
        kwargs["use_prefetch"],
        kwargs["enable_pdl"],
        kwargs["out_dtype"],
        kwargs["split_k_slices"],
    )
    return _mxfp8_blockscaled_kernel_disk_name(
        cache_key, kwargs["batch_size"], kwargs["max_active_clusters"]
    )


def test_mm_mxfp8_cache_key_schema_is_fully_exercised():
    name_only_params = {"batch_size", "max_active_clusters"}
    assert set(inspect.signature(_mm_mxfp8_cache_key).parameters) == (
        set(MM_MXFP8_NAME_BASELINE) - name_only_params
    )


@pytest.mark.parametrize("param", sorted(MM_MXFP8_NAME_BASELINE))
def test_mm_mxfp8_kernel_name_varies_with_every_argument(param):
    """Every SM100 MXFP8 specialization must own a distinct artifact name."""
    baseline_name = _mm_mxfp8_name(**MM_MXFP8_NAME_BASELINE)
    kwargs = dict(MM_MXFP8_NAME_BASELINE)
    kwargs[param] = MM_MXFP8_NAME_PERTURBED[param]
    perturbed_name = _mm_mxfp8_name(**kwargs)
    assert perturbed_name != baseline_name, (
        f"_mxfp8_blockscaled_kernel_disk_name ignores argument {param!r}: "
        "two different kernel specializations would collide on one cache artifact."
    )
    for name in (baseline_name, perturbed_name):
        assert re.fullmatch(r"[0-9A-Za-z_]+", name), name


def test_mm_mxfp8_runtime_occupancy_name():
    """A runtime-occupancy kernel has its own symbol-safe name, free of the SKU."""
    dynamic = _mm_mxfp8_name(**{**MM_MXFP8_NAME_BASELINE, "max_active_clusters": None})
    assert dynamic.endswith("_macdyn")
    assert dynamic != _mm_mxfp8_name(**MM_MXFP8_NAME_BASELINE)
    assert re.fullmatch(r"[0-9A-Za-z_]+", dynamic), dynamic


def test_mm_mxfp8_source_fingerprint_covers_splitk_kernel():
    from flashinfer.gemm.kernels import dense_blockscaled_gemm_sm100_splitk

    assert (
        dense_blockscaled_gemm_sm100_splitk.__file__
        in _blockscaled_mxfp8_gemm_cache_key_files()
    )


@pytest.mark.parametrize("dynamic", [False, True])
def test_blockscaled_compile_accepts_operation_specific_disk_cache(
    monkeypatch, dynamic
):
    """MXFP8 can reuse the FP4 harness without reusing its cache schema."""
    from flashinfer.cute_dsl import utils as cute_dsl_utils
    from flashinfer.gemm import gemm_mm_fp4_cute_dsl
    from flashinfer.jit import cute_dsl_core

    cache_key = _mm_mxfp8_cache_key(
        *(
            MM_MXFP8_NAME_BASELINE[key]
            for key in (
                "sf_vec_size",
                "mma_tiler_mn",
                "cluster_shape_mn",
                "swap_ab",
                "use_prefetch",
                "enable_pdl",
                "out_dtype",
                "split_k_slices",
            )
        )
    )
    compile_kernel = object()
    extra_key_files = ("mxfp8_kernel.py",)
    calls = []

    monkeypatch.setattr(cute_dsl_utils, "get_max_active_clusters", lambda _: 17)
    compile_kwargs = []
    monkeypatch.setattr(
        gemm_mm_fp4_cute_dsl,
        "_make_blockscaled_gemm_compile_fn",
        lambda *args, **kwargs: compile_kwargs.append(kwargs) or compile_kernel,
    )

    def fake_build(module_name, kernel_name, compile_fn, *, extra_key_files):
        calls.append((module_name, kernel_name, compile_fn, extra_key_files))
        return "compiled"

    monkeypatch.setattr(cute_dsl_core, "build_and_load_cute_dsl_kernel", fake_build)

    result = _compile_block_scaled_gemm(
        {},
        cache_key,
        object,
        ab_cutlass_dtype=object(),
        sf_dtype=object(),
        c_cutlass_dtype=object(),
        ab_assumed_align=16,
        cluster_shape_mn=(2, 1),
        swap_ab=False,
        sf_m=1,
        sf_n=1,
        sf_k=1,
        batch_size=2,
        cache_module_name="mm_mxfp8",
        device_index=0,
        disk_kernel_name_fn=lambda key, batch, clusters: (
            f"mxfp8_{key[-1]}_{batch}_{clusters}"
        ),
        cache_key_files_fn=lambda: extra_key_files,
        dynamic_max_active_clusters=dynamic,
    )

    # The launch still needs the device's occupancy; only the name drops it.
    assert result == ("compiled", 17)
    name = "mxfp8_1_2_None" if dynamic else "mxfp8_1_2_17"
    assert calls == [("mm_mxfp8", name, compile_kernel, extra_key_files)]
    assert compile_kwargs[0]["dynamic_max_active_clusters"] is dynamic


def _mm_mxfp8_split_k_test_tactic(m, k):
    """Derive the wiring test tactic from the split-K kernel contract."""
    import cutlass

    from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm100_splitk import (
        Sm100BlockScaledSplitKGemmKernel,
    )

    split_k_slices = Sm100BlockScaledSplitKGemmKernel.SUPPORTED_SPLIT_K_SLICES[0]
    assert Sm100BlockScaledSplitKGemmKernel.is_valid_tactic(
        m, k, cutlass.Float8E4M3FN, split_k_slices
    )
    return (
        Sm100BlockScaledSplitKGemmKernel.mma_tiler_mn_for_m(m),
        (1, 1),
        True,
        False,
        split_k_slices,
    )


@pytest.mark.parametrize(
    "m,n,k,tactic",
    [
        pytest.param(
            64,
            128,
            256,
            ((128, 128), (1, 1), False, False, 1),
            id="persistent",
        ),
        pytest.param(
            8,
            128,
            256,
            _mm_mxfp8_split_k_test_tactic(8, 256),
            id="split-k",
        ),
    ],
)
def test_mm_mxfp8_runner_routes_to_disk_cache(monkeypatch, m, n, k, tactic):
    from flashinfer.gemm import gemm_base

    compile_calls = []

    def fake_compile(*args, **kwargs):
        compile_calls.append((args, kwargs))
        return (lambda *launch_args: None), 1

    monkeypatch.setattr(gemm_base, "_compile_block_scaled_gemm", fake_compile)
    monkeypatch.setattr(gemm_base, "_prepare_alpha_for_launch", lambda *args: None)
    monkeypatch.setattr(gemm_base, "get_device_index", lambda device: 0)

    runner = gemm_base._cute_dsl_gemm_mxfp8_runner(10, 0, False, torch.bfloat16)
    a = torch.empty((m, k))
    b = torch.empty((k, n))
    out = torch.empty((m, n))
    scale = torch.empty(1)
    runner.forward([a, b, scale, scale, torch.bfloat16, out, None], tactic=tactic)

    assert len(compile_calls) == 1
    args, kwargs = compile_calls[0]
    split_k_slices = tactic[-1]
    assert args[1][-1] == split_k_slices
    assert kwargs["cluster_shape_k"] == split_k_slices
    assert kwargs["cache_module_name"] == "mm_mxfp8"
    assert kwargs["disk_kernel_name_fn"] is _mxfp8_blockscaled_kernel_disk_name
    assert kwargs["cache_key_files_fn"] is _blockscaled_mxfp8_gemm_cache_key_files
    assert kwargs["dynamic_max_active_clusters"] is True


MM_MXFP8_SM107_NAME_BASELINE = {
    "mma_tiler_mn": (128, 128),
    "cluster_shape_mn": (1, 1),
    "swap_ab": False,
    "mma_inst_shape_m": 128,
    "out_dtype": torch.bfloat16,
    "batch_size": 1,
    "max_active_clusters": 148,
}
MM_MXFP8_SM107_NAME_PERTURBED = {
    "mma_tiler_mn": (256, 128),
    "cluster_shape_mn": (2, 1),
    "swap_ab": True,
    "mma_inst_shape_m": 64,
    "out_dtype": torch.float16,
    "batch_size": 2,
    "max_active_clusters": 74,
}


def _mm_mxfp8_sm107_name(**kwargs):
    cache_key = _mm_mxfp8_sm107_cache_key(
        kwargs["mma_tiler_mn"],
        kwargs["cluster_shape_mn"],
        kwargs["swap_ab"],
        kwargs["mma_inst_shape_m"],
        kwargs["out_dtype"],
    )
    return _mxfp8_sm107_kernel_disk_name(
        cache_key, kwargs["batch_size"], kwargs["max_active_clusters"]
    )


def test_mm_mxfp8_sm107_cache_key_schema_is_fully_exercised():
    name_only_params = {"batch_size", "max_active_clusters"}
    assert set(inspect.signature(_mm_mxfp8_sm107_cache_key).parameters) == (
        set(MM_MXFP8_SM107_NAME_BASELINE) - name_only_params
    )


@pytest.mark.parametrize("param", sorted(MM_MXFP8_SM107_NAME_BASELINE))
def test_mm_mxfp8_sm107_kernel_name_varies_with_every_argument(param):
    baseline_name = _mm_mxfp8_sm107_name(**MM_MXFP8_SM107_NAME_BASELINE)
    kwargs = dict(MM_MXFP8_SM107_NAME_BASELINE)
    kwargs[param] = MM_MXFP8_SM107_NAME_PERTURBED[param]
    perturbed_name = _mm_mxfp8_sm107_name(**kwargs)
    assert perturbed_name != baseline_name, (
        f"_mxfp8_sm107_kernel_disk_name ignores argument {param!r}: two "
        "different kernel specializations would collide on one cache artifact."
    )
    for name in (baseline_name, perturbed_name):
        assert re.fullmatch(r"[0-9A-Za-z_]+", name), name


def test_mm_mxfp8_sm107_source_fingerprint_covers_kernel():
    from flashinfer.gemm.kernels import (
        dense_blockscaled_gemm_sm100,
        dense_blockscaled_gemm_sm100_common,
        dense_blockscaled_gemm_sm107,
        epilogue_utils,
        utils as kernel_utils,
    )

    sources = _blockscaled_mxfp8_sm107_cache_key_files()
    for module in (
        dense_blockscaled_gemm_sm107,
        dense_blockscaled_gemm_sm100,
        dense_blockscaled_gemm_sm100_common,
        epilogue_utils,
        kernel_utils,
    ):
        assert module.__file__ in sources, module.__name__


MM_MXFP8_SM120_NAME_BASELINE = {
    "sf_vec_size": 32,
    "mma_tiler_mn": (128, 128),
    "cluster_shape_mn": (1, 1),
    "swap_ab": False,
    "use_prefetch": False,
    "kernel_type": "sm120",
    "use_tma_store": None,
    "enable_pdl": False,
    "out_dtype": torch.bfloat16,
    "batch_size": 1,
    "max_active_clusters": 1,
}
MM_MXFP8_SM120_NAME_PERTURBED = {
    "sf_vec_size": 16,
    "mma_tiler_mn": (128, 64),
    "cluster_shape_mn": (2, 1),
    "swap_ab": True,
    "use_prefetch": True,
    "kernel_type": "sm120x",
    "use_tma_store": True,
    "enable_pdl": True,
    "out_dtype": torch.float16,
    "batch_size": 2,
    "max_active_clusters": 2,
}


def _mm_mxfp8_sm120_name(**kwargs):
    key_params = inspect.signature(_mm_mxfp8_sm120_cache_key).parameters
    cache_key = _mm_mxfp8_sm120_cache_key(*(kwargs[p] for p in key_params))
    return _mxfp8_sm120_kernel_disk_name(
        cache_key, kwargs["batch_size"], kwargs["max_active_clusters"]
    )


def test_mm_mxfp8_sm120_cache_key_schema_is_fully_exercised():
    name_only_params = {"batch_size", "max_active_clusters"}
    assert set(inspect.signature(_mm_mxfp8_sm120_cache_key).parameters) == (
        set(MM_MXFP8_SM120_NAME_BASELINE) - name_only_params
    )


@pytest.mark.parametrize("param", sorted(MM_MXFP8_SM120_NAME_BASELINE))
def test_mm_mxfp8_sm120_kernel_name_varies_with_every_argument(param):
    baseline_name = _mm_mxfp8_sm120_name(**MM_MXFP8_SM120_NAME_BASELINE)
    kwargs = dict(MM_MXFP8_SM120_NAME_BASELINE)
    kwargs[param] = MM_MXFP8_SM120_NAME_PERTURBED[param]
    perturbed_name = _mm_mxfp8_sm120_name(**kwargs)
    assert perturbed_name != baseline_name, (
        f"_mxfp8_sm120_kernel_disk_name ignores argument {param!r}: two "
        "different kernel specializations would collide on one cache artifact."
    )
    for name in (baseline_name, perturbed_name):
        assert re.fullmatch(r"[0-9A-Za-z_]+", name), name


def test_mm_mxfp8_sm120_source_fingerprint_covers_kernel():
    from flashinfer.cute_dsl import utils as cute_dsl_utils
    from flashinfer.gemm.kernels import dense_blockscaled_gemm_sm120_b12x

    # cute_dsl.utils builds the kernel's scale-factor shared-memory layouts.
    sources = _blockscaled_mxfp8_sm120_cache_key_files()
    assert dense_blockscaled_gemm_sm120_b12x.__file__ in sources
    assert cute_dsl_utils.__file__ in sources


WARP_SPLITK_NAME_BASELINE = {
    "out_dtype": torch.bfloat16,
    "n": 4096,
    "k": 2048,
    "tactic": (32, 8, 256, 4, 1),
    "use_pdl": False,
}
WARP_SPLITK_NAME_PERTURBED = {
    "out_dtype": torch.float16,
    "n": 2048,
    "k": 4096,
    "tactic": (16, 16, 512, 3, 2),
    "use_pdl": True,
}


def _warp_splitk_name(**kwargs):
    from flashinfer.gemm.kernels.dense_mxfp8_gemm_warp_splitk import (
        MxFp8WarpSplitKTactic,
        _disk_kernel_name,
    )

    kwargs = dict(kwargs)
    kwargs["tactic"] = MxFp8WarpSplitKTactic(*kwargs["tactic"])
    return _disk_kernel_name(**kwargs)


@pytest.mark.parametrize("param", sorted(WARP_SPLITK_NAME_BASELINE))
def test_mxfp8_warp_splitk_kernel_name_varies_with_every_argument(param):
    baseline_name = _warp_splitk_name(**WARP_SPLITK_NAME_BASELINE)
    kwargs = dict(WARP_SPLITK_NAME_BASELINE)
    kwargs[param] = WARP_SPLITK_NAME_PERTURBED[param]
    perturbed_name = _warp_splitk_name(**kwargs)
    assert perturbed_name != baseline_name, param
    for name in (baseline_name, perturbed_name):
        assert re.fullmatch(r"[0-9A-Za-z_]+", name), name


def test_mxfp8_warp_splitk_tactic_fields_are_all_in_the_name():
    """A new tactic field must change the name, or tactics would collide."""
    import dataclasses

    from flashinfer.gemm.kernels.dense_mxfp8_gemm_warp_splitk import (
        MxFp8WarpSplitKTactic,
    )

    assert len(dataclasses.fields(MxFp8WarpSplitKTactic)) == len(
        WARP_SPLITK_NAME_BASELINE["tactic"]
    )


# ---------------------------------------------------------------------------
# SM107 FP8 groupwise GEMM (flashinfer/gemm/kernels/gemm_fp8_groupwise_sm107.py)
# ---------------------------------------------------------------------------

from flashinfer.gemm.kernels.gemm_fp8_groupwise_sm107 import (  # noqa: E402
    _kernel_disk_name as _sm107_fp8_groupwise_name,
)

SM107_FP8_GROUPWISE_NAME_BASELINE = {
    "use_2cta": False,
    "c_dtype_name": "bfloat16",
    "max_active_clusters": 208,
}
SM107_FP8_GROUPWISE_NAME_PERTURBED = {
    "use_2cta": True,
    "c_dtype_name": "float32",
    "max_active_clusters": 104,
}


@pytest.mark.cpu_only
@pytest.mark.parametrize("param", sorted(SM107_FP8_GROUPWISE_NAME_BASELINE))
def test_sm107_fp8_groupwise_kernel_name_varies_with_every_argument(param):
    baseline_name = _sm107_fp8_groupwise_name(**SM107_FP8_GROUPWISE_NAME_BASELINE)
    kwargs = dict(SM107_FP8_GROUPWISE_NAME_BASELINE)
    kwargs[param] = SM107_FP8_GROUPWISE_NAME_PERTURBED[param]
    perturbed_name = _sm107_fp8_groupwise_name(**kwargs)
    assert perturbed_name != baseline_name, param
    for name in (baseline_name, perturbed_name):
        assert re.fullmatch(r"[0-9A-Za-z_]+", name), name


@pytest.mark.cpu_only
def test_get_max_active_clusters_caches_per_device(monkeypatch):
    """Cluster capacity must be cached per CUDA device, not process-wide."""
    import contextlib
    from flashinfer.cute_dsl import utils as cute_dsl_utils

    caps_by_device = {0: {1: 96, 2: 48}, 1: {1: 148, 2: 74}}
    probes = []
    active_device = [0]

    class FakeHardwareInfo:
        def __init__(self, device_id=0):
            self.device_id = device_id
            probes.append(("init", device_id, active_device[0]))

        def get_max_active_clusters(self, cluster_size):
            probes.append(("query", self.device_id, active_device[0], cluster_size))
            return caps_by_device[self.device_id][cluster_size]

    @contextlib.contextmanager
    def fake_cuda_device(dev):
        prev = active_device[0]
        active_device[0] = dev.index if isinstance(dev, torch.device) else int(dev)
        try:
            yield
        finally:
            active_device[0] = prev

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: active_device[0])
    monkeypatch.setattr(torch.cuda, "device", fake_cuda_device)
    monkeypatch.setattr(cute_dsl_utils.cutlass.utils, "HardwareInfo", FakeHardwareInfo)

    cute_dsl_utils._get_hardware_info_for_device.cache_clear()
    cute_dsl_utils._get_max_active_clusters_for_device.cache_clear()
    try:
        assert cute_dsl_utils.get_max_active_clusters(2, torch.device("cuda", 0)) == 48
        assert cute_dsl_utils.get_max_active_clusters(2, torch.device("cuda", 1)) == 74
        # Implicit device follows torch.cuda.current_device() and hits cache.
        active_device[0] = 0
        assert cute_dsl_utils.get_max_active_clusters(2) == 48
        active_device[0] = 1
        assert cute_dsl_utils.get_max_active_clusters(2) == 74
        # Each device's HardwareInfo and (device, cluster_size) query ran once
        # with matching device context and device_id.
        assert probes == [
            ("init", 0, 0),
            ("query", 0, 0, 2),
            ("init", 1, 1),
            ("query", 1, 1, 2),
        ]
    finally:
        cute_dsl_utils._get_hardware_info_for_device.cache_clear()
        cute_dsl_utils._get_max_active_clusters_for_device.cache_clear()


# ---------------------------------------------------------------------------
# CuTe-DSL MoE (SM90, SM100/SM103, SM107) and W4A16 MegaMoE cache adopters
# ---------------------------------------------------------------------------


def _moe_disk_cache_specs():
    import cutlass

    from flashinfer.fused_moe.cute_dsl import (
        blockscaled_contiguous_gather_grouped_gemm_act_fusion as gather_mod,
        blockscaled_contiguous_grouped_gemm_finalize_fusion as finalize_gemm_mod,
        sm90_contiguous_gather_grouped_gemm_act_fusion as sm90_gather_mod,
        sm90_contiguous_grouped_gemm_finalize_fusion as sm90_finalize_mod,
    )
    from flashinfer.fused_moe.cute_dsl.blackwell import (
        fp8_block_scale_moe_prefill as prefill_mod,
        moe_finalize as moe_finalize_mod,
        moe_swap_ab as swap_ab_mod,
        moe_w4a16 as w4a16_mod,
    )
    from flashinfer.moe_ep.kernels.flashinfer.bf16_nvfp4 import (
        frontend as megamoe_w4a16_mod,
    )
    from flashinfer.tllm_enums import ActivationType

    return {
        "blackwell_moe_finalize": (
            moe_finalize_mod._DISK_MODULE_NAME,
            moe_finalize_mod._finalize_disk_kernel_name,
            moe_finalize_mod._finalize_cache_key_files,
            {
                "hidden_size": 4096,
                "top_k": 8,
                "topk_scales_dtype": torch.float32,
                "threads": 64,
                "vectors_per_thread": 1,
                "slot_batch": 4,
                "vector_bits": 128,
                "enable_pdl": False,
                "input_is_expanded": False,
            },
            {
                "hidden_size": 7168,
                "top_k": 10,
                "topk_scales_dtype": torch.bfloat16,
                "threads": 128,
                "vectors_per_thread": 2,
                "slot_batch": 8,
                "vector_bits": 256,
                "enable_pdl": True,
                "input_is_expanded": True,
            },
        ),
        "blackwell_moe_swap_ab": (
            swap_ab_mod._DISK_MODULE_NAME,
            swap_ab_mod._swap_ab_disk_kernel_name,
            swap_ab_mod._swap_ab_cache_key_files,
            {
                "arch_cap": (10, 0),
                "mma_tiler_mn": (128, 64),
                "cluster_shape_mn": (1, 1),
                "output_dtype": cutlass.Float4E2M1FN,
                "activation_dtype": cutlass.Float4E2M1FN,
                "weight_dtype": cutlass.Float4E2M1FN,
                "sf_dtype": cutlass.Float8E4M3FN,
                "sf_vec_size": 16,
                "native_mma_k": 64,
                "generate_sfc": True,
                "has_norm_const": True,
                "scale_dtype": cutlass.Float32,
                "channels": 4096,
                "reduction": 7168,
                "experts": 32,
                "max_active_clusters": 148,
                "top_k": 8,
                "gather_input": True,
                "scatter_output": False,
                "per_token_scale_is_routed": False,
                "k_steps": None,
                "overlap_activation_accumulators": None,
                "pdl_signal_at": "startup",
                "use_dynamic_scheduler": True,
                "num_tile_info_stages": 2,
                "publish_routing_before_signal": True,
                "activation_cache_hint": 0,
                "activation_type": ActivationType.Swiglu.value,
                "swiglu_alpha": 1.0,
                "swiglu_beta": 0.0,
                "swiglu_limit": float("inf"),
                "situ_beta": None,
                "situ_linear_beta": None,
                "use_per_token_scale": False,
                "has_token_final_scales": False,
                "has_clamped_relu2_limit": False,
                "use_fused_finalize": False,
                "enable_pdl": True,
            },
            {
                "arch_cap": (10, 3),
                "mma_tiler_mn": (256, 128),
                "cluster_shape_mn": (2, 1),
                "output_dtype": cutlass.BFloat16,
                "activation_dtype": cutlass.Float8E4M3FN,
                "weight_dtype": cutlass.Float8E4M3FN,
                "sf_dtype": cutlass.Float8E8M0FNU,
                "sf_vec_size": 32,
                "native_mma_k": 96,
                "generate_sfc": False,
                "has_norm_const": False,
                "scale_dtype": cutlass.BFloat16,
                "channels": 2048,
                "reduction": 4096,
                "experts": 64,
                "max_active_clusters": 74,
                "top_k": 4,
                "gather_input": False,
                "scatter_output": True,
                "per_token_scale_is_routed": True,
                "k_steps": 8,
                "overlap_activation_accumulators": True,
                "pdl_signal_at": "producer_exit",
                "use_dynamic_scheduler": False,
                "num_tile_info_stages": 4,
                "publish_routing_before_signal": False,
                "activation_cache_hint": 0x14F0000000000000,
                "activation_type": ActivationType.Relu2.value,
                "swiglu_alpha": 1.702,
                "swiglu_beta": 1.0,
                "swiglu_limit": 7.0,
                "situ_beta": 4.0,
                "situ_linear_beta": 2.0,
                "use_per_token_scale": True,
                "has_token_final_scales": True,
                "has_clamped_relu2_limit": True,
                "use_fused_finalize": True,
                "enable_pdl": False,
            },
        ),
        "blackwell_moe_w4a16": (
            w4a16_mod._DISK_MODULE_NAME,
            w4a16_mod._w4a16_disk_kernel_name,
            w4a16_mod._w4a16_cache_key_files,
            {
                "arch_cap": (10, 0),
                "num_local_experts": 32,
                "m": 4096,
                "k": 7168,
                "max_active_clusters": 74,
                "activation_type": ActivationType.Swiglu,
                "swiglu_alpha": 1.0,
                "swiglu_beta": 0.0,
                "swiglu_limit": float("inf"),
                "situ_beta": None,
                "situ_linear_beta": None,
                "use_fused_finalize": False,
                "top_k": 8,
                "enable_pdl": True,
                "use_dynamic_scheduler": True,
                "mma_tiler_m": 256,
                "mma_tiler_k": 256,
                "route_tile": 128,
                "cluster_shape_mn": (2, 1),
                "raster_along_m": True,
                "transform_fragment_size": 128,
                "m_cluster_aligned": True,
                "gated_weight_group_size": 64,
                "gather_input": True,
                "has_permuted_idx": True,
                "has_token_final_scales": False,
                "has_sched_counter": True,
                "effective_pdl_wait_sched_counter": False,
                "compile_options": "--ptxas-options='-maxrregcount=96'",
                "has_direct_fp4_to_bf16_cvt": True,
            },
            {
                "arch_cap": (10, 3),
                "num_local_experts": 16,
                "m": 2048,
                "k": 4096,
                "max_active_clusters": 148,
                "activation_type": None,
                "swiglu_alpha": 1.702,
                "swiglu_beta": 1.0,
                "swiglu_limit": 7.0,
                "situ_beta": 4.0,
                "situ_linear_beta": 2.0,
                "use_fused_finalize": True,
                "top_k": 4,
                "enable_pdl": False,
                "use_dynamic_scheduler": False,
                "mma_tiler_m": 128,
                "mma_tiler_k": 128,
                "route_tile": 64,
                "cluster_shape_mn": (1, 1),
                "raster_along_m": False,
                "transform_fragment_size": 64,
                "m_cluster_aligned": False,
                "gated_weight_group_size": 128,
                "gather_input": False,
                "has_permuted_idx": False,
                "has_token_final_scales": True,
                "has_sched_counter": False,
                "effective_pdl_wait_sched_counter": True,
                "compile_options": "",
                "has_direct_fp4_to_bf16_cvt": False,
            },
        ),
        "blackwell_moe_gather_act": (
            gather_mod._BLACKWELL_DISK_MODULE_NAME,
            gather_mod._blackwell_gather_disk_kernel_name,
            gather_mod._blackwell_gather_cache_key_files,
            {
                "arch_cap": (10, 0),
                "a_dtype": "float4_e2m1fn",
                "b_dtype": "float4_e2m1fn",
                "sf_dtype": "float8_e4m3fn",
                "c_dtype": "float4_e2m1fn",
                "quantize_output": True,
                "has_norm_const": True,
                "sf_vec_size": 16,
                "tile_size": 256,
                "topk": 8,
                "mma_tiler_mn": (256, 128),
                "cluster_shape_mn": (2, 1),
                "vectorized_f32": True,
                "raster_along_m": False,
                "max_active_clusters": 74,
                "enable_pdl": True,
                "activation_type": ActivationType.Swiglu.value,
                "swiglu_alpha": 1.0,
                "swiglu_beta": 0.0,
                "swiglu_limit": float("inf"),
                "situ_beta": None,
                "situ_linear_beta": None,
                "gated": True,
                "use_a_per_token_scale": False,
                "pre_fc2_routing": False,
                "has_zero_out": False,
            },
            {
                "arch_cap": (10, 3),
                "a_dtype": "float8_e4m3fn",
                "b_dtype": "float8_e4m3fn",
                "sf_dtype": "float8_e8m0fnu",
                "c_dtype": "bfloat16",
                "quantize_output": False,
                "has_norm_const": False,
                "sf_vec_size": 32,
                "tile_size": 128,
                "topk": 4,
                "mma_tiler_mn": (128, 128),
                "cluster_shape_mn": (1, 1),
                "vectorized_f32": False,
                "raster_along_m": True,
                "max_active_clusters": 148,
                "enable_pdl": False,
                "activation_type": ActivationType.Relu2.value,
                "swiglu_alpha": 1.702,
                "swiglu_beta": 1.0,
                "swiglu_limit": 7.0,
                "situ_beta": 4.0,
                "situ_linear_beta": 2.0,
                "gated": False,
                "use_a_per_token_scale": True,
                "pre_fc2_routing": True,
                "has_zero_out": True,
            },
        ),
        "rubin_moe_gather_act": (
            gather_mod._RUBIN_DISK_MODULE_NAME,
            gather_mod._rubin_gather_disk_kernel_name,
            gather_mod._rubin_gather_cache_key_files,
            {
                "arch_cap": (10, 7),
                "a_dtype": "float4_e2m1fn",
                "b_dtype": "float4_e2m1fn",
                "sf_dtype": "float8_e4m3fn",
                "c_dtype": "float4_e2m1fn",
                "quantize_output": True,
                "has_norm_const": True,
                "sf_vec_size": 16,
                "tile_size": 256,
                "topk": 8,
                "mma_tiler": (256, 256, 256),
                "mma_inst_shape": (256, 256, 64),
                "cluster_shape_mn": (2, 1),
                "vectorized_f32": True,
                "raster_along_m": False,
                "localized_half_gemm": False,
                "max_active_clusters": 104,
                "enable_pdl": True,
                "trtllm_enable_pdl": True,
                "activation_type": ActivationType.Swiglu.value,
                "swiglu_alpha": 1.0,
                "swiglu_beta": 0.0,
                "swiglu_limit": float("inf"),
                "situ_beta": None,
                "situ_linear_beta": None,
                "gated": True,
                "has_zero_out": False,
            },
            {
                "arch_cap": (10, 0),
                "a_dtype": "float8_e4m3fn",
                "b_dtype": "float8_e4m3fn",
                "sf_dtype": "float8_e8m0fnu",
                "c_dtype": "bfloat16",
                "quantize_output": False,
                "has_norm_const": False,
                "sf_vec_size": 32,
                "tile_size": 128,
                "topk": 4,
                "mma_tiler": (128, 128, 256),
                "mma_inst_shape": (128, 128, 64),
                "cluster_shape_mn": (1, 1),
                "vectorized_f32": False,
                "raster_along_m": True,
                "localized_half_gemm": True,
                "max_active_clusters": 208,
                "enable_pdl": False,
                "trtllm_enable_pdl": False,
                "activation_type": ActivationType.Relu2.value,
                "swiglu_alpha": 1.702,
                "swiglu_beta": 1.0,
                "swiglu_limit": 7.0,
                "situ_beta": 4.0,
                "situ_linear_beta": 2.0,
                "gated": False,
                "has_zero_out": True,
            },
        ),
        "blackwell_moe_finalize_gemm": (
            finalize_gemm_mod._BLACKWELL_DISK_MODULE_NAME,
            finalize_gemm_mod._blackwell_finalize_disk_kernel_name,
            finalize_gemm_mod._blackwell_finalize_cache_key_files,
            {
                "arch_cap": (10, 0),
                "sf_vec_size": 16,
                "tile_size": 256,
                "topk": 8,
                "mma_tiler_mn": (256, 128),
                "cluster_shape_mn": (2, 1),
                "raster_along_m": False,
                "a_dtype": cutlass.Float4E2M1FN,
                "b_dtype": cutlass.Float4E2M1FN,
                "sf_dtype": cutlass.Float8E4M3FN,
                "out_dtype": cutlass.BFloat16,
                "final_scale_dtype": cutlass.Float32,
                "max_active_clusters": 74,
                "enable_pdl": True,
                "use_a_per_token_scale": False,
                "use_fused_finalize": True,
                "num_c_stage": 1,
                "num_store_warps": 0,
                "swizzle_size": 1,
                "use_l2_hints": False,
                "unit_token_scales": False,
            },
            {
                "arch_cap": (10, 3),
                "sf_vec_size": 32,
                "tile_size": 128,
                "topk": 4,
                "mma_tiler_mn": (128, 128),
                "cluster_shape_mn": (1, 1),
                "raster_along_m": True,
                "a_dtype": cutlass.Float8E4M3FN,
                "b_dtype": cutlass.Float8E4M3FN,
                "sf_dtype": cutlass.Float8E8M0FNU,
                "out_dtype": cutlass.Float16,
                "final_scale_dtype": cutlass.BFloat16,
                "max_active_clusters": 148,
                "enable_pdl": False,
                "use_a_per_token_scale": True,
                "use_fused_finalize": False,
                "num_c_stage": 2,
                "num_store_warps": 2,
                "swizzle_size": 4,
                "use_l2_hints": True,
                "unit_token_scales": True,
            },
        ),
        "rubin_moe_finalize_gemm": (
            finalize_gemm_mod._RUBIN_DISK_MODULE_NAME,
            finalize_gemm_mod._rubin_finalize_disk_kernel_name,
            finalize_gemm_mod._rubin_finalize_cache_key_files,
            {
                "arch_cap": (10, 7),
                "sf_vec_size": 16,
                "tile_size": 256,
                "topk": 8,
                "mma_tiler": (256, 256, 256),
                "mma_inst_shape": (256, 256, 64),
                "cluster_shape_mn": (2, 1),
                "raster_along_m": False,
                "a_dtype": cutlass.Float4E2M1FN,
                "b_dtype": cutlass.Float4E2M1FN,
                "sf_dtype": cutlass.Float8E4M3FN,
                "out_dtype": cutlass.BFloat16,
                "final_scale_dtype": cutlass.Float32,
                "max_active_clusters": 104,
                "enable_pdl": True,
                "use_fused_finalize": True,
            },
            {
                "arch_cap": (10, 0),
                "sf_vec_size": 32,
                "tile_size": 128,
                "topk": 4,
                "mma_tiler": (128, 128, 256),
                "mma_inst_shape": (128, 128, 64),
                "cluster_shape_mn": (1, 1),
                "raster_along_m": True,
                "a_dtype": cutlass.Float8E4M3FN,
                "b_dtype": cutlass.Float8E4M3FN,
                "sf_dtype": cutlass.Float8E8M0FNU,
                "out_dtype": cutlass.Float16,
                "final_scale_dtype": cutlass.BFloat16,
                "max_active_clusters": 208,
                "enable_pdl": False,
                "use_fused_finalize": False,
            },
        ),
        "blackwell_fp8_prefill_gemm": (
            prefill_mod._GEMM_DISK_MODULE_NAME,
            prefill_mod._prefill_gemm_disk_kernel_name,
            prefill_mod._prefill_cache_key_files,
            {
                "build_name": "gemm1",
                "fuse_quant": True,
                "row_blk": 64,
                "skip_pad_store": False,
                "max_active_clusters": 74,
                "use_newer_backend_codegen": True,
                "arch_cap": (10, 3),
            },
            {
                "build_name": "gemm2_compact",
                "fuse_quant": False,
                "row_blk": 16,
                "skip_pad_store": True,
                "max_active_clusters": 148,
                "use_newer_backend_codegen": False,
                "arch_cap": (10, 0),
            },
        ),
        "sm90_moe_gather_act": (
            sm90_gather_mod._DISK_MODULE_NAME,
            sm90_gather_mod._sm90_gather_disk_kernel_name,
            sm90_gather_mod._sm90_gather_cache_key_files,
            {
                "arch_cap": (9, 0),
                "ab_dtype": cutlass.BFloat16,
                "c_dtype": cutlass.BFloat16,
                "tile_shape_mn": (128, 128),
                "cluster_shape_mn": (1, 1),
                "topk": 8,
                "swizzle_size": 1,
                "raster_along_m": False,
                "max_active_clusters": 132,
                "enable_pdl": True,
                "activation_type": ActivationType.Swiglu.value,
                "swiglu_alpha": 1.0,
                "swiglu_beta": 0.0,
                "swiglu_limit": float("inf"),
                "situ_beta": None,
                "situ_linear_beta": None,
            },
            {
                "arch_cap": (9, 1),
                "ab_dtype": cutlass.Float16,
                "c_dtype": cutlass.Float16,
                "tile_shape_mn": (64, 128),
                "cluster_shape_mn": (2, 1),
                "topk": 4,
                "swizzle_size": 4,
                "raster_along_m": True,
                "max_active_clusters": 66,
                "enable_pdl": False,
                "activation_type": ActivationType.Relu2.value,
                "swiglu_alpha": 1.702,
                "swiglu_beta": 1.0,
                "swiglu_limit": 7.0,
                "situ_beta": 4.0,
                "situ_linear_beta": 2.0,
            },
        ),
        "sm90_moe_finalize_gemm": (
            sm90_finalize_mod._DISK_MODULE_NAME,
            sm90_finalize_mod._sm90_finalize_disk_kernel_name,
            sm90_finalize_mod._sm90_finalize_cache_key_files,
            {
                "arch_cap": (9, 0),
                "ab_dtype": cutlass.BFloat16,
                "c_dtype": cutlass.BFloat16,
                "tile_shape_mn": (128, 128),
                "cluster_shape_mn": (1, 1),
                "topk": 8,
                "use_fused_finalize": True,
                "raster_along_m": False,
                "max_active_clusters": 132,
                "enable_pdl": True,
            },
            {
                "arch_cap": (9, 1),
                "ab_dtype": cutlass.Float16,
                "c_dtype": cutlass.Float16,
                "tile_shape_mn": (64, 128),
                "cluster_shape_mn": (2, 1),
                "topk": 4,
                "use_fused_finalize": False,
                "raster_along_m": True,
                "max_active_clusters": 66,
                "enable_pdl": False,
            },
        ),
        "blackwell_w4a16_megamoe": (
            megamoe_w4a16_mod._MEGAMOE_DISK_MODULE_NAME,
            megamoe_w4a16_mod._w4a16_megamoe_disk_kernel_name,
            megamoe_w4a16_mod._w4a16_megamoe_cache_key_files,
            {
                "arch_cap": (10, 0),
                "world_size": 8,
                "num_tokens_per_rank": 64,
                "num_topk": 8,
                "num_total_experts": 256,
                "hidden": 4096,
                "intermediate": 2048,
                "mma_tiler_mnk": (256, 128, 256),
                "cluster_shape_mnk": (2, 1, 1),
                "use_2cta_instrs": True,
                "load_balance_mode": "static",
                "group_hint": 74,
                "force_static_sched": True,
                "num_sched_stages": None,
                "flag_batch": 1,
                "epi_flag_batch": (1, 1),
                "in_kernel_fc2_reduce": False,
                "token_back_mode": "epi_warps",
                "gate_up_clamp": None,
                "apply_routing_weights_before_fc2": False,
                "activation": "swiglu",
                "swiglu_alpha": None,
                "swiglu_beta": None,
                "situ_beta": None,
                "situ_linear_beta": None,
                "batch_invariant": False,
                "max_active_clusters": 74,
                "has_reduced_output": True,
                "has_fc1_norm_const": False,
                "staging_spec": None,
                "fc1_weight_dtype": torch.uint8,
                "fc1_weight_sf_dtype": torch.float8_e4m3fn,
                "fc2_weight_dtype": torch.uint8,
                "fc2_weight_sf_dtype": torch.float8_e4m3fn,
                "compile_options": "--ptxas-options='-maxrregcount=96'",
                "use_ncu": False,
                "has_direct_fp4_to_bf16_cvt": True,
            },
            {
                "arch_cap": (10, 3),
                "world_size": 16,
                "num_tokens_per_rank": 128,
                "num_topk": 4,
                "num_total_experts": 128,
                "hidden": 7168,
                "intermediate": 1536,
                "mma_tiler_mnk": (128, 64, 256),
                "cluster_shape_mnk": (1, 1, 1),
                "use_2cta_instrs": False,
                "load_balance_mode": "atomic_counter",
                "group_hint": 148,
                "force_static_sched": False,
                "num_sched_stages": 2,
                "flag_batch": 4,
                "epi_flag_batch": (2, 2),
                "in_kernel_fc2_reduce": True,
                "token_back_mode": "reuse_dispatch_warps",
                "gate_up_clamp": 7.0,
                "apply_routing_weights_before_fc2": True,
                "activation": "situ",
                "swiglu_alpha": 1.702,
                "swiglu_beta": 1.0,
                "situ_beta": 4.0,
                "situ_linear_beta": 2.0,
                "batch_invariant": True,
                "max_active_clusters": 148,
                "has_reduced_output": False,
                "has_fc1_norm_const": True,
                "staging_spec": (torch.int32, True),
                "fc1_weight_dtype": torch.int8,
                "fc1_weight_sf_dtype": torch.uint8,
                "fc2_weight_dtype": torch.int8,
                "fc2_weight_sf_dtype": torch.uint8,
                "compile_options": "--ptxas-options='-maxrregcount=96' iket",
                "use_ncu": True,
                "has_direct_fp4_to_bf16_cvt": False,
            },
        ),
        "blackwell_w4a16_megamoe_reduce": (
            megamoe_w4a16_mod._REDUCE_DISK_MODULE_NAME,
            megamoe_w4a16_mod._w4a16_megamoe_reduce_disk_kernel_name,
            megamoe_w4a16_mod._w4a16_megamoe_reduce_cache_key_files,
            {
                "arch_cap": (10, 0),
                "sm_arch": "sm_100a",
                "hidden": 4096,
                "num_topk": 8,
                "num_total_experts": 256,
                "apply_routing_weights_before_fc2": False,
                "batch_invariant": False,
                "combined_dtype": torch.bfloat16,
                "output_dtype": torch.bfloat16,
                "scores_dtype": torch.float32,
                "topk_idx_dtype": None,
            },
            {
                "arch_cap": (10, 3),
                "sm_arch": "sm_103a",
                "hidden": 7168,
                "num_topk": 10,
                "num_total_experts": 128,
                "apply_routing_weights_before_fc2": True,
                "batch_invariant": True,
                "combined_dtype": torch.float16,
                "output_dtype": torch.float16,
                "scores_dtype": None,
                "topk_idx_dtype": torch.int64,
            },
        ),
    }


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "spec_name",
    [
        "blackwell_moe_finalize",
        "blackwell_moe_swap_ab",
        "blackwell_moe_w4a16",
        "blackwell_moe_gather_act",
        "rubin_moe_gather_act",
        "blackwell_moe_finalize_gemm",
        "rubin_moe_finalize_gemm",
        "blackwell_fp8_prefill_gemm",
        "sm90_moe_gather_act",
        "sm90_moe_finalize_gemm",
        "blackwell_w4a16_megamoe",
        "blackwell_w4a16_megamoe_reduce",
    ],
)
def test_moe_disk_cache_name_perturbation_and_key_files(spec_name):
    """Every CuTe-DSL MoE cache adopter encodes all codegen params safely and
    fingerprints existing local source files."""
    specs = _moe_disk_cache_specs()
    module_name, name_fn, key_files_fn, baseline, perturbed = specs[spec_name]

    assert re.fullmatch(r"[0-9A-Za-z_]+", module_name), module_name
    assert set(inspect.signature(name_fn).parameters) == set(baseline)

    baseline_name = name_fn(**baseline)
    assert re.fullmatch(r"[0-9A-Za-z_]+", baseline_name), baseline_name
    assert len(f"{module_name}_sm103a_cute_dsl.{baseline_name}.lock") <= 255

    for param, alt in perturbed.items():
        assert alt != baseline[param], (
            f"{spec_name}: perturbed value for {param!r} matches baseline"
        )
        kwargs = dict(baseline)
        kwargs[param] = alt
        alt_name = name_fn(**kwargs)
        assert alt_name != baseline_name, (
            f"{spec_name}: {name_fn.__name__} ignored parameter {param!r}"
        )
        assert re.fullmatch(r"[0-9A-Za-z_]+", alt_name), alt_name
        assert len(f"{module_name}_sm103a_cute_dsl.{alt_name}.lock") <= 255

    key_files = key_files_fn()
    assert len(key_files) >= 1
    for path_str in key_files:
        path = Path(path_str)
        assert path.is_file() and path.suffix == ".py", path_str


@pytest.mark.cpu_only
def test_moe_disk_cache_module_names_and_megamoe_config_coverage():
    """Distinct MoE modules never collide on meta.json, and every codegen field
    of MegaMoEBf16Nvfp4Config is represented in the disk cache key."""
    import dataclasses

    from flashinfer.fused_moe.cute_dsl._cache_utils import canonical_cache_digest
    from flashinfer.fused_moe.cute_dsl.blackwell import (
        fp8_block_scale_moe_prefill as prefill_mod,
    )
    from flashinfer.moe_ep.kernels.flashinfer.bf16_nvfp4 import (
        frontend as megamoe_w4a16_mod,
    )

    specs = _moe_disk_cache_specs()
    module_names = [v[0] for v in specs.values()] + [prefill_mod._AUX_DISK_MODULE_NAME]
    assert len(module_names) == len(set(module_names))

    # Every MegaMoEBf16Nvfp4Config field either appears directly in the name
    # function or is covered via a derived runtime/compile key (or is runtime-only).
    config_fields = {
        f.name for f in dataclasses.fields(megamoe_w4a16_mod.MegaMoEBf16Nvfp4Config)
    }
    name_params = set(
        inspect.signature(megamoe_w4a16_mod._w4a16_megamoe_disk_kernel_name).parameters
    )
    mapped_or_non_codegen = {
        "rank",  # runtime Int32 in SymBufferHost; all EP ranks share one .o
        "enable_in_kernel_fc2_reduce",  # tuner-only gate; kernel uses in_kernel_fc2_reduce
        "enable_iket",  # encoded in compile_options
        "use_custom_finalize",  # encoded in has_reduced_output
    }
    missing = config_fields - name_params - mapped_or_non_codegen
    assert not missing, (
        f"MegaMoEBf16Nvfp4Config fields missing from disk key: {missing}"
    )

    # Verify typed float/bool/None separation in canonical_cache_digest.
    assert canonical_cache_digest({"v": True}) != canonical_cache_digest({"v": 1})
    assert canonical_cache_digest({"v": None}) != canonical_cache_digest({"v": 0})
    assert canonical_cache_digest({"v": 0.0}) != canonical_cache_digest({"v": -0.0})
    assert canonical_cache_digest({"v": float("inf")}) != canonical_cache_digest(
        {"v": float("-inf")}
    )


@pytest.mark.cpu_only
def test_moe_cached_source_sha256(monkeypatch, tmp_path):
    """cached_source_sha256 memoizes per strict-mode setting and returns None on error."""
    from flashinfer.fused_moe.cute_dsl._cache_utils import (
        _hash_source_files_cached,
        cached_source_sha256,
    )
    from flashinfer.jit._cute_dsl_source import _hash_source_files

    _hash_source_files_cached.cache_clear()
    src = tmp_path / "dummy_kernel.py"
    src.write_text("x = 1\n")

    monkeypatch.setenv("FLASHINFER_CUTE_DSL_STRICT_CACHE_KEY", "0")
    h0 = cached_source_sha256((str(src),))
    assert h0 == _hash_source_files((str(src),))

    monkeypatch.setenv("FLASHINFER_CUTE_DSL_STRICT_CACHE_KEY", "1")
    h1 = cached_source_sha256((str(src),))
    assert h1 == _hash_source_files((str(src),))

    missing = tmp_path / "missing_kernel.py"
    assert cached_source_sha256((str(missing),)) is None
    _hash_source_files_cached.cache_clear()
