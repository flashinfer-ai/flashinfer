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
        pytest.param("sf_zero_alignment", 16, id="sf_zero_alignment"),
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
    and opt-in SF zero alignment (defaulting to full inactive-row zeroing)."""
    import cutlass

    from flashinfer.quantization.kernels.nvfp4_quantize import (
        NVFP4QuantizePerTokenKernel,
    )

    params = list(inspect.signature(_get_compiled_kernel_nvfp4_per_token).parameters)
    assert params.index("threads") < params.index("has_valid_rows")
    assert params.index("has_valid_rows") < params.index("rows_per_group")
    assert params.index("rows_per_group") < params.index("sf_rows_per_group")
    assert params.index("sf_rows_per_group") < params.index("threads_per_row")
    assert params.index("threads_per_row") < params.index("sf_zero_alignment")

    default_routed = NVFP4QuantizePerTokenKernel(
        cutlass.BFloat16, K=256, rows_per_group=64, sf_rows_per_group=128
    )
    assert default_routed.sf_zero_alignment == 0

    opt_in_routed = NVFP4QuantizePerTokenKernel(
        cutlass.BFloat16,
        K=256,
        rows_per_group=64,
        sf_rows_per_group=128,
        sf_zero_alignment=16,
    )
    assert opt_in_routed.sf_zero_alignment == 16

    plain = NVFP4QuantizePerTokenKernel(
        cutlass.BFloat16, K=256, rows_per_group=64, sf_zero_alignment=16
    )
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


@pytest.mark.cpu_only
def test_mm_fp4_runtime_occupancy_name():
    """Kernels taking the occupancy at launch get a distinct, SKU-free name."""
    dynamic = _mm_fp4_name(**{**MM_FP4_NAME_BASELINE, "max_active_clusters": None})
    assert dynamic.endswith("_macdyn")
    assert dynamic != _mm_fp4_name(**MM_FP4_NAME_BASELINE)
    assert re.fullmatch(r"[0-9A-Za-z_]+", dynamic), dynamic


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
    from cutlass.cutlass_dsl.cutlass import CuTeDSL, CuteExperimentalDSL

    from flashinfer.jit import cute_dsl_core

    monkeypatch.setattr(cute_dsl_core.jit_env, "FLASHINFER_JIT_DIR", tmp_path)
    monkeypatch.setattr(cute_dsl_core, "get_tmpdir", lambda: tmp_path)
    monkeypatch.setattr(
        cute_dsl_core.JitSpecCuteDsl,
        "_load_from_disk",
        lambda spec: spec.object_path.read_bytes(),
    )
    # Match the live environments in the parent to the inherited settings
    # that the spawned workers see when they import CuTe DSL.
    for dsl in (CuTeDSL, CuteExperimentalDSL):
        environment = dsl._get_dsl().envar
        monkeypatch.setenv(f"{environment.prefix}_ARCH", "sm_80")
        monkeypatch.setattr(environment, "arch", "sm_80")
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
def test_device_free_worker_preserves_mixed_gpu_cache_key(cute_dsl_cache, monkeypatch):
    import torch
    from cutlass.cutlass_dsl.cutlass import CuTeDSL, CuteExperimentalDSL

    from flashinfer.gemm.gemm_bf16_cute_dsl_precompile import _worker_env

    cache = cute_dsl_cache
    monkeypatch.setenv("CUTE_DSL_ARCH", "")
    monkeypatch.setenv("FLASHINFER_CUDA_ARCH_LIST", "10.0a 10.3a")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (10, 3))
    # The module targets device 1 while the standard compiler follows device 0.
    monkeypatch.setattr(CuTeDSL._get_dsl().envar, "arch", "sm_100a")
    monkeypatch.setattr(CuteExperimentalDSL._get_dsl().envar, "arch", "sm_103a")
    caller = cache.JitSpecCuteDsl("shared", "k", lambda: None, "source")
    env = _worker_env(1)

    for dsl in (CuTeDSL, CuteExperimentalDSL):
        environment = dsl._get_dsl().envar
        monkeypatch.setattr(environment, "arch", env[f"{environment.prefix}_ARCH"])
    monkeypatch.setenv(
        cache._WORKER_TARGET_ARCH_ENV, env[cache._WORKER_TARGET_ARCH_ENV]
    )
    monkeypatch.setenv("CUTE_DSL_ARCH", env["CUTE_DSL_ARCH"])
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda: pytest.fail("GPU probe")
    )
    worker = cache.JitSpecCuteDsl("shared", "k", lambda: None, "source")
    assert worker.expected_meta == caller.expected_meta
    assert worker.module_dir == caller.module_dir


@pytest.mark.cpu_only
@pytest.mark.parametrize("change_before_compile", [True, False])
def test_changed_compiler_settings_cannot_publish_under_old_key(
    cute_dsl_cache, monkeypatch, change_before_compile
):
    from cutlass.cutlass_dsl import CuTeDSL

    cache = cute_dsl_cache
    environment = CuTeDSL._get_dsl().envar
    monkeypatch.setattr(environment, "enable_assertions", False)
    compiler_called = False

    def compile_kernel():
        nonlocal compiler_called
        compiler_called = True
        monkeypatch.setattr(environment, "enable_assertions", True)
        return _ExportedKernel(b"wrong settings")

    spec = cache.JitSpecCuteDsl("shared", "kernel", compile_kernel, "source")
    if change_before_compile:
        monkeypatch.setattr(environment, "enable_assertions", True)
    with pytest.raises(RuntimeError, match="compiler settings changed"):
        spec.compile_and_persist()
    assert compiler_called is not change_before_compile
    assert not spec.object_path.exists()


@pytest.mark.cpu_only
def test_warm_lookup_proceeds_during_unrelated_compile(cute_dsl_cache, monkeypatch):
    from cutlass.cutlass_dsl import CuTeDSL

    cache = cute_dsl_cache
    environment = CuTeDSL._get_dsl().envar
    monkeypatch.setattr(environment, "enable_assertions", False)
    entered, finish = Event(), Event()

    def load_warm(compile_fn):
        return cache.JitSpecCuteDsl(
            "shared", "warm", compile_fn, "src"
        ).build_and_load()

    def compile_cold():
        with monkeypatch.context() as compile_context:
            compile_context.setattr(environment, "enable_assertions", True)
            assert load_warm(lambda: _ExportedKernel(b"assertions")) == b"assertions"
            entered.set()
            assert finish.wait(10)
        return _ExportedKernel(b"cold")

    assert load_warm(lambda: _ExportedKernel(b"warm")) == b"warm"
    cold = cache.JitSpecCuteDsl("shared", "cold", compile_cold, "src")
    with ThreadPoolExecutor(max_workers=2) as pool:
        compiling = pool.submit(cold.build_and_load)
        try:
            assert entered.wait(5)
            warm = pool.submit(load_warm, lambda: pytest.fail("warm object missed"))
            assert warm.result(timeout=5) == b"warm"
        finally:
            finish.set()
        assert compiling.result(timeout=5) == b"cold"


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
    from flashinfer.gdn_kernels.cute_dsl_cache_naming import make_kernel_name

    cache = cute_dsl_cache
    exporting, release = Event(), Event()
    builds = []
    module_name = "gdn_blackwell_prefill"
    long_name = make_kernel_name("state_pool", "x" * 256)

    def compile_kernel():
        builds.append(1)
        return _ExportedKernel(b"kernel")

    def spec(kernel_name=long_name):
        return cache.JitSpecCuteDsl(module_name, kernel_name, compile_kernel, "source")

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

    waiter = CacheFillingSpec(module_name, long_name, compile_kernel, "source")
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
    "use_clc_scheduler": False,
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
    "use_clc_scheduler": True,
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
        kwargs["use_clc_scheduler"],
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
                "use_clc_scheduler",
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
            f"mxfp8_{key[-2]}_{batch}_{clusters}"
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
    from flashinfer.cute_dsl import utils as cute_dsl_utils
    from flashinfer.gemm import gemm_base

    compile_calls = []

    def fake_compile(*args, **kwargs):
        compile_calls.append((args, kwargs))
        return (lambda *launch_args: None), 1

    monkeypatch.setattr(gemm_base, "_compile_block_scaled_gemm", fake_compile)
    monkeypatch.setattr(gemm_base, "_prepare_alpha_for_launch", lambda *args: None)
    monkeypatch.setattr(gemm_base, "get_device_index", lambda device: 0)
    monkeypatch.setattr(cute_dsl_utils, "get_max_active_clusters", lambda size: 148)

    runner = gemm_base._cute_dsl_gemm_mxfp8_runner(10, 0, False, torch.bfloat16)
    a = torch.empty((m, k))
    b = torch.empty((k, n))
    out = torch.empty((m, n))
    scale = torch.empty(1)
    runner.forward([a, b, scale, scale, torch.bfloat16, out, None], tactic=tactic)

    assert len(compile_calls) == 1
    args, kwargs = compile_calls[0]
    split_k_slices = tactic[-1]
    assert args[1][-2:] == (split_k_slices, False)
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
    from flashinfer.quantization import quantization_cute_dsl_utils

    sources = _blockscaled_mxfp8_sm107_cache_key_files()
    for module in (
        dense_blockscaled_gemm_sm107,
        dense_blockscaled_gemm_sm100,
        dense_blockscaled_gemm_sm100_common,
        epilogue_utils,
        kernel_utils,
        quantization_cute_dsl_utils,
    ):
        assert module.__file__ in sources, module.__name__


def test_mm_mxfp8_sm107_source_fingerprint_covers_epilogue_device_helpers():
    """Device helpers traced in by the epilogue must be fingerprinted.

    The import walk in
    test_mm_fp4_source_fingerprint_covers_imported_kernel_modules only
    follows flashinfer.gemm.kernels.* imports, but the MXFP8-output
    epilogue (epilogue_utils) also traced-imports device helpers from
    flashinfer.quantization (the UE8M0 scale conversions). A helper
    missing here lets a warm SM107 cache serve a stale kernel.
    """
    import flashinfer
    from flashinfer.gemm.kernels import epilogue_utils

    root = Path(flashinfer.__file__).resolve().parent.parent
    sources = {Path(f).resolve() for f in _blockscaled_mxfp8_sm107_cache_key_files()}
    helpers = set()
    for node in ast.walk(ast.parse(Path(epilogue_utils.__file__).read_text())):
        if isinstance(node, ast.ImportFrom) and node.module:
            base = importlib.util.resolve_name(
                "." * node.level + node.module, "flashinfer.gemm.kernels"
            )
            if base.startswith("flashinfer.quantization."):
                module = root.joinpath(*base.split("."))
                for source in (module.with_suffix(".py"), module / "__init__.py"):
                    if source.is_file():
                        helpers.add(source.resolve())
    assert helpers, "epilogue_utils no longer imports quantization device helpers"
    missing = sorted(str(p.relative_to(root)) for p in helpers - sources)
    assert not missing, f"SM107 mm_mxfp8 source fingerprint omits {missing}"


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
    "raster_along_m": True,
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
    "raster_along_m": False,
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


@pytest.mark.parametrize("op", ["fp4", "mxfp8"])
@pytest.mark.parametrize(
    "tactic",
    [None, ((64, 128), (1, 1), False, True, "sm120", None)],
    ids=["default", "tuned"],
)
@pytest.mark.parametrize("m,expected", [(127, True), (128, False), (129, False)])
def test_sm120_b12x_runner_raster_order(monkeypatch, op, tactic, m, expected):
    """The launch shape must agree with both the compile key and the kernel."""
    from flashinfer.gemm import gemm_base, gemm_mm_mxfp8_cute_dsl

    n, k = 128, 256
    out = torch.empty(m, n, dtype=torch.bfloat16)
    padded_m = (m + 127) // 128 * 128
    if op == "mxfp8":
        module = gemm_mm_mxfp8_cute_dsl
        monkeypatch.setattr(module, "get_device_index", lambda device: 0)
        runner = module._b12x_gemm_mxfp8_runner(12, 0, False, out.dtype)
        a = torch.empty(m, k, dtype=torch.float8_e4m3fn)
        b = torch.empty(n, k, dtype=a.dtype)
        sa = torch.empty(padded_m * k // 32, dtype=torch.uint8)
        sb = torch.empty(n * k // 32, dtype=torch.uint8)
        inputs = [a, b.T, sa, sb, out.dtype, out, None]
    else:
        module = gemm_base
        monkeypatch.setattr(module, "get_device_index", lambda device: 0)
        runner = module._b12x_gemm_fp4_runner(12, 0, False, out.dtype, True)
        a = torch.empty(m, k // 2, dtype=torch.uint8)
        b = torch.empty(n, k // 2, dtype=a.dtype)
        sa = torch.empty(padded_m, k // 16, dtype=torch.uint8)
        sb = torch.empty(n, k // 16, dtype=torch.uint8)
        inputs = [a, b.T, sa, sb.T, None, out.dtype, out, 16, True, None]

    calls = []
    launch_args = []

    def fake_compile(cache, key, make_kernel, **kwargs):
        calls.append((key, make_kernel(), kwargs))
        return (lambda *args: launch_args.append(args)), 110

    monkeypatch.setattr(module, "get_device_sm_count", lambda device: 110)
    monkeypatch.setattr(module, "_compile_block_scaled_gemm", fake_compile)
    runner.forward(inputs, tactic=tactic)

    ((key, kernel, kwargs),) = calls
    assert key[-1] is expected
    assert kernel.raster_along_m is expected
    expected_module = "mm_mxfp8_sm120_raster" if op == "mxfp8" else "mm_fp4_sm120_b12x"
    assert kwargs["cache_module_name"] == expected_module
    name = kwargs["disk_kernel_name_fn"](key, 1, 110)
    assert f"_rm{int(expected)}_" in name
    # Disk-reloaded kernels have no Python defaults; verify explicit SVDQuant None args.
    (args,) = launch_args
    assert len(args) == 12
    assert args[-3:] == (None, None, None)


def test_mm_mxfp8_sm120_source_fingerprint_covers_kernel():
    from flashinfer.cute_dsl import utils as cute_dsl_utils
    from flashinfer.gemm.kernels import dense_blockscaled_gemm_sm120_b12x

    # cute_dsl.utils builds the kernel's scale-factor shared-memory layouts.
    sources = _blockscaled_mxfp8_sm120_cache_key_files()
    assert dense_blockscaled_gemm_sm120_b12x.__file__ in sources
    assert cute_dsl_utils.__file__ in sources


def test_mm_fp4_sm120_b12x_source_fingerprint_covers_kernel():
    from flashinfer.cute_dsl import utils as cute_dsl_utils
    from flashinfer.gemm.gemm_mm_fp4_cute_dsl import (
        _blockscaled_fp4_sm120_cache_key_files,
    )
    from flashinfer.gemm.kernels import dense_blockscaled_gemm_sm120_b12x

    sources = _blockscaled_fp4_sm120_cache_key_files()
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


@pytest.mark.cpu_only
def test_sdsa_index_qk_write_source_fingerprint_covers_fp4_common(monkeypatch):
    """The NVFP4 write kernel traces fp4_common's FP4/FP8 conversions."""
    from flashinfer.cute_dsl import fp4_common
    from flashinfer.cute_dsl import launch as cute_dsl_launch
    from flashinfer.cute_dsl.availability import is_cute_dsl_experimental_available
    from flashinfer.sdsa import indexer

    if not is_cute_dsl_experimental_available():
        pytest.skip("the SDSA indexer kernels need CuTe DSL 4.7 or newer")
    from flashinfer.sdsa import indexer_sm100 as k

    launches = []

    def fake_launch(kernel, grid, threads, args, constants, *, module, key_files=()):
        launches.append((kernel.__name__, module, key_files))

    monkeypatch.setattr(cute_dsl_launch, "launch", fake_launch)
    monkeypatch.setattr(indexer, "get_compute_capability", lambda device: (10, 0))
    rows = 2
    indexer.quantize_write_index_qk_nvfp4(
        torch.zeros(rows, k.DIM, dtype=torch.bfloat16),
        torch.zeros(rows, dtype=torch.int64),
        torch.zeros(rows, k.DIM, dtype=torch.bfloat16),
        torch.zeros(rows, dtype=torch.int64),
        key_cache=torch.zeros(1, k.PAGE, k.PACKED_DIM, dtype=torch.uint8),
        key_scales=torch.zeros(1, k.PAGE, k.SCALES_PER_KEY, dtype=torch.float8_e4m3fn),
        packed_query=torch.zeros(rows, k.PACKED_DIM, dtype=torch.uint8),
        query_scales=torch.zeros(rows, k.SCALES_PER_KEY, dtype=torch.float8_e4m3fn),
    )
    [(kernel, _, key_files)] = launches
    assert kernel == "index_qk_write_kernel"
    assert fp4_common.__file__ in key_files


@pytest.mark.cpu_only
def test_sdsa_launches_sharing_a_module_share_its_key_files():
    """A module's meta.json holds one source hash: sites keying it differently wipe each other's kernels."""
    from flashinfer import sdsa
    from flashinfer.cute_dsl import launch as cute_dsl_launch

    keys: dict = {}
    for path in Path(sdsa.__file__).parent.glob("*.py"):
        for call in ast.walk(ast.parse(path.read_text())):
            if not (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id in ("launch", "compiled")
            ):
                continue
            bound = inspect.signature(getattr(cute_dsl_launch, call.func.id)).bind(
                *call.args, **{kw.arg: kw.value for kw in call.keywords}
            )
            module = ast.literal_eval(bound.arguments["module"])
            key = bound.arguments.get("key_files")
            keys.setdefault(module, set()).add(ast.dump(key) if key else "()")
    assert "sdsa_indexer" in keys
    assert all(len(key_files) == 1 for key_files in keys.values()), keys


@pytest.mark.cpu_only
def test_b12x_moe_source_fingerprint_covers_l2_policy_helper():
    """The gated dynamic kernel traces create_l2_evict_first_policy from moe_w4a16_fp4_helpers."""
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_w4a16_fp4_helpers
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_dispatch import (
        _kernel_source_files,
    )

    assert moe_w4a16_fp4_helpers.__file__ in _kernel_source_files()
