"""CUDA integration tests for max_candidates pruning, declarative tactic overrides,
and zero-redundant-JIT regression checks (flashinfer#3768).
"""

import json
import pathlib

import pytest
import torch
import torch.nn.functional as F

import flashinfer.jit.core as jit_core
import flashinfer.jit.cpp_ext as jit_cpp_ext
from flashinfer import autotune, bmm_fp8, mm_bf16
from flashinfer.autotuner import AutoTuner
from flashinfer.gemm import gemm_base
from flashinfer.jit.core import JitSpec
from flashinfer.utils import get_compute_capability

from .utils import reset_autotuner

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA device"
)


def _cc_number() -> int:
    major, minor = get_compute_capability(torch.device("cuda"))
    return major * 10 + minor


def _clean_tuner() -> AutoTuner:
    tuner = reset_autotuner()
    tuner._env_tactic_overrides = None
    tuner._logged_override_hits.clear()
    tuner._managed_cache = None
    return tuner


def _to_fp8(x: torch.Tensor, dtype: torch.dtype = torch.float8_e4m3fn):
    finfo = torch.finfo(dtype)
    amax = x.abs().amax().clamp(min=1e-12)
    scale = finfo.max / amax
    q = (x * scale).clamp(min=finfo.min, max=finfo.max).to(dtype)
    return q, scale.float().reciprocal().reshape(1)


def _make_bf16_problem(m: int = 128, n: int = 1024, k: int = 1024, seed: int = 0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16, generator=gen)
    b = torch.randn(
        (n, k), device="cuda", dtype=torch.bfloat16, generator=gen
    ).transpose(-2, -1)
    ref = a.float() @ b.float()
    return a, b, ref


def _make_fp8_problem(
    batch: int = 1, m: int = 128, n: int = 1024, k: int = 1024, seed: int = 0
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    a_bf16 = torch.randn(
        (batch, m, k), device="cuda", dtype=torch.bfloat16, generator=gen
    )
    b_bf16 = torch.randn(
        (batch, n, k), device="cuda", dtype=torch.bfloat16, generator=gen
    ).transpose(-2, -1)
    a_fp8, a_scale = _to_fp8(a_bf16)
    b_fp8, b_scale = _to_fp8(b_bf16)
    ref = (a_fp8.float() * a_scale) @ (b_fp8.float() * b_scale)
    return a_fp8, b_fp8, a_scale, b_scale, ref


def _check_accuracy(out: torch.Tensor, ref: torch.Tensor, min_cos_sim: float) -> None:
    assert out.isfinite().all()
    cos_sim = float(
        F.cosine_similarity(out.float().reshape(-1), ref.reshape(-1), dim=0).item()
    )
    assert cos_sim > min_cos_sim, f"cos_sim={cos_sim:.6f} <= {min_cos_sim}"


def _spy_profile(monkeypatch):
    profiled: list[tuple[str, object]] = []
    orig = AutoTuner._profile_single_kernel

    def wrapped(self, runner, inputs, tactic, tuning_config, *args, **kwargs):
        profiled.append((type(runner).__name__, tactic))
        return orig(self, runner, inputs, tactic, tuning_config, *args, **kwargs)

    monkeypatch.setattr(AutoTuner, "_profile_single_kernel", wrapped)
    return profiled


def _spy_jit_builds(monkeypatch) -> list[str]:
    """Spy on real JIT compilation entrypoints (JitSpec._timed_build + run_ninja)."""
    builds: list[str] = []
    orig_timed_build = JitSpec._timed_build
    orig_core_ninja = jit_core.run_ninja
    orig_ext_ninja = jit_cpp_ext.run_ninja

    def spy_timed_build(self, *args, **kwargs):
        builds.append(f"timed_build:{getattr(self, 'name', repr(self))}")
        return orig_timed_build(self, *args, **kwargs)

    def spy_core_ninja(workdir, *args, **kwargs):
        builds.append(f"ninja:{workdir}")
        return orig_core_ninja(workdir, *args, **kwargs)

    def spy_ext_ninja(workdir, *args, **kwargs):
        builds.append(f"ninja_ext:{workdir}")
        return orig_ext_ninja(workdir, *args, **kwargs)

    monkeypatch.setattr(JitSpec, "_timed_build", spy_timed_build)
    monkeypatch.setattr(jit_core, "run_ninja", spy_core_ninja)
    monkeypatch.setattr(jit_cpp_ext, "run_ninja", spy_ext_ninja)
    return builds


class _ProbeJitSpec(JitSpec):
    """Minimal JitSpec subclass used to prove _spy_jit_builds is non-vacuous."""

    toolchain = "probe"

    def __init__(self, lock_path: pathlib.Path):
        self._lock_path = lock_path
        self.name = "probe_spec"

    @property
    def lock_path(self) -> pathlib.Path:
        return self._lock_path

    @property
    def is_compiled(self) -> bool:
        return False

    def get_library_path(self) -> pathlib.Path:
        return self._lock_path

    def try_load(self):
        return None

    def build(self) -> None:
        return None

    def load(self):
        return None


@pytest.mark.parametrize(
    "op_name,backend",
    [
        ("mm_bf16", "cublaslt"),
        ("mm_bf16", "cudnn"),
        ("bmm_fp8", "cublas"),
        ("bmm_fp8", "cudnn"),
    ],
)
def test_gemm_runners_max_candidates_pruning_and_accuracy(
    monkeypatch, op_name, backend
):
    cc = _cc_number()
    op = mm_bf16 if op_name == "mm_bf16" else bmm_fp8
    if not op.is_compute_capability_supported(cc) or not op.is_backend_supported(
        backend, cc
    ):
        pytest.skip(f"{op_name}(backend={backend!r}) unsupported on sm{cc}")
    if backend == "cudnn" and not gemm_base.CUDNN_AVAILABLE:
        pytest.skip("cuDNN frontend not available")

    tuner = _clean_tuner()
    profiled = _spy_profile(monkeypatch)

    if op_name == "mm_bf16":
        a, b, ref = _make_bf16_problem(m=128, n=1024, k=1024)

        def run():
            return mm_bf16(a, b, backend=backend)

        min_cos = 0.999
    else:
        a, b, a_s, b_s, ref = _make_fp8_problem(m=128, n=1024, k=1024)

        def run():
            return bmm_fp8(a, b, a_s, b_s, torch.bfloat16, backend=backend)

        min_cos = 0.99

    try:
        # Full search (max_candidates=0)
        with autotune(True, tuning_buckets=(128,), max_candidates=0):
            out_full = run()
        full_tactics = [tac for _, tac in profiled]
        assert len(full_tactics) >= 1
        assert len(tuner.profiling_cache) >= 1
        _check_accuracy(out_full, ref, min_cos)

        # Capped search (max_candidates=2): cuDNN runners implement
        # rank_tactics_heuristic and truncate best-first, whereas
        # cuBLAS/cuBLASLt keep their small (~8-algo) heuristic list intact.
        tuner.clear_cache()
        profiled.clear()
        with autotune(True, tuning_buckets=(128,), max_candidates=2):
            out_pruned = run()
        pruned_tactics = [tac for _, tac in profiled]
        assert len(tuner.profiling_cache) >= 1
        if backend == "cudnn":
            assert 1 <= len(pruned_tactics) <= 2
            assert pruned_tactics == full_tactics[: len(pruned_tactics)]
            if len(full_tactics) > 2:
                assert len(pruned_tactics) < len(full_tactics)
        else:
            assert pruned_tactics == full_tactics
        _check_accuracy(out_pruned, ref, min_cos)
    finally:
        _clean_tuner()


@pytest.mark.parametrize("op_name", ["mm_bf16", "bmm_fp8"])
def test_declarative_tactic_override_cuda_end_to_end(monkeypatch, tmp_path, op_name):
    cc = _cc_number()
    op = mm_bf16 if op_name == "mm_bf16" else bmm_fp8
    if not op.is_compute_capability_supported(cc):
        pytest.skip(f"{op_name} unsupported on sm{cc}")
    backend = "cublaslt" if op_name == "mm_bf16" else "cublas"
    if not op.is_backend_supported(backend, cc):
        pytest.skip(f"{op_name}(backend={backend!r}) unsupported on sm{cc}")

    tuner = _clean_tuner()
    profiled = _spy_profile(monkeypatch)

    if op_name == "mm_bf16":
        a, b, ref = _make_bf16_problem(m=128, n=1024, k=1024, seed=1)
        custom_op = "bf16_gemm"
        runner_name = "CublasltBf16GemmRunner"

        def run(b_arg="auto"):
            return mm_bf16(a, b, backend=b_arg)

        min_cos = 0.999
    else:
        a, b, a_s, b_s, ref = _make_fp8_problem(m=128, n=1024, k=1024, seed=1)
        custom_op = "fp8_gemm"
        runner_name = "CublasFp8GemmRunner"

        def run(b_arg="auto"):
            return bmm_fp8(a, b, a_s, b_s, torch.bfloat16, backend=b_arg)

        min_cos = 0.99

    try:
        # 1. Tune once and save to JSON to obtain a real valid descriptor tactic.
        saved_path = str(tmp_path / f"{op_name}_saved.json")
        with autotune(True, cache=saved_path, tuning_buckets=(128,), max_candidates=4):
            out = run(backend)
        _check_accuracy(out, ref, min_cos)
        assert len(profiled) >= 1

        # 2. Clear cache and reuse saved JSON directly as tactic_overrides inside
        #    autotune(True): must skip profiling completely.
        tuner.clear_cache()
        profiled.clear()
        with autotune(True, tuning_buckets=(128,), tactic_overrides=saved_path):
            out_override = run(backend)
        assert profiled == []
        _check_accuracy(out_override, ref, min_cos)

        # 3. Declarative JSON pinning op+runner across all shapes (tactic=-1
        #    heuristic default) under backend="auto" skips profiling cleanly.
        decl_path = tmp_path / f"{op_name}_decl.json"
        decl_path.write_text(
            json.dumps(
                {"overrides": [{"op": custom_op, "runner": runner_name, "tactic": -1}]}
            )
        )
        tuner.clear_cache()
        profiled.clear()
        with autotune(True, tuning_buckets=(128,), tactic_overrides=decl_path):
            out_decl = run("auto")
        assert profiled == []
        _check_accuracy(out_decl, ref, min_cos)

        # 4. Invalid tactic in override (integer 9999 fails descriptor check)
        #    falls back safely without crashing.
        bad_override = {
            "overrides": [{"op": custom_op, "runner": runner_name, "tactic": 9999}]
        }
        tuner.clear_cache()
        profiled.clear()
        with autotune(False, tuning_buckets=(128,), tactic_overrides=bad_override):
            out_fallback = run(backend)
        assert profiled == []
        _check_accuracy(out_fallback, ref, min_cos)
    finally:
        _clean_tuner()


@pytest.mark.parametrize("op_name", ["mm_bf16", "bmm_fp8"])
def test_cudnn_declarative_override_skips_plan_portfolio_and_validates(
    monkeypatch, tmp_path, op_name
):
    cc = _cc_number()
    op = mm_bf16 if op_name == "mm_bf16" else bmm_fp8
    if not op.is_compute_capability_supported(cc) or not op.is_backend_supported(
        "cudnn", cc
    ):
        pytest.skip(f"{op_name}(backend='cudnn') unsupported on sm{cc}")
    if not gemm_base.CUDNN_AVAILABLE:
        pytest.skip("cuDNN frontend not available")
    if not gemm_base._is_cudnn_override_shape_available():
        pytest.skip("requires cuDNN override_shape support")
    import cudnn

    tuner = _clean_tuner()
    gemm_base.clear_cudnn_graph_cache()

    if op_name == "mm_bf16":
        a, b, ref = _make_bf16_problem(m=128, n=1024, k=1024, seed=3)
        custom_op = "bf16_gemm"
        runner_name = "CudnnBf16GemmRunner"

        def run():
            return mm_bf16(a, b, backend="cudnn")

        min_cos = 0.999
    else:
        a, b, a_s, b_s, ref = _make_fp8_problem(m=128, n=1024, k=1024, seed=3)
        custom_op = "fp8_gemm"
        runner_name = "CudnnFp8GemmRunner"

        def run():
            return bmm_fp8(a, b, a_s, b_s, torch.bfloat16, backend="cudnn")

        min_cos = 0.99

    try:
        saved_path = str(tmp_path / f"{op_name}_cudnn.json")
        with autotune(True, cache=saved_path, tuning_buckets=(128,), max_candidates=4):
            out = run()
        assert len(tuner.profiling_cache) >= 1
        _check_accuracy(out, ref, min_cos)

        # Clear BOTH autotuner cache and cuDNN graph cache; applying saved winner
        # via tactic_overrides must NOT call create_execution_plans or profile.
        gemm_base.clear_cudnn_graph_cache()
        tuner.clear_cache()

        def unexpected(*args, **kwargs):
            pytest.fail(
                "cuDNN tactic override rebuilt search portfolio or profiled candidates"
            )

        monkeypatch.setattr(cudnn.pygraph, "create_execution_plans", unexpected)
        monkeypatch.setattr(tuner, "_profile_single_kernel", unexpected)
        with autotune(True, tuning_buckets=(128,), tactic_overrides=saved_path):
            out_override = run()
        _check_accuracy(out_override, ref, min_cos)

        # Invalid cuDNN overrides (negative engine id, invalid knob_type, float -1.0,
        # unsorted knob pairs, duplicate knob IDs) must be rejected cleanly by
        # validate_tactic and fall back safely.
        monkeypatch.undo()
        profiled = _spy_profile(monkeypatch)
        tuner._logged_override_hits.clear()
        valid_knobs = sorted(
            {
                int(val)
                for name in dir(cudnn.knob_type)
                if not name.startswith("_")
                and isinstance(
                    (val := getattr(cudnn.knob_type, name, None)), cudnn.knob_type
                )
                and int(val) >= 0
            }
        )
        assert len(valid_knobs) >= 2
        unsorted_tactic = (0, ((valid_knobs[1], 0), (valid_knobs[0], 0)))
        dup_tactic = (0, ((valid_knobs[0], 0), (valid_knobs[0], 1)))
        for bad_tactic in [
            (-1, ()),
            (0, ((999999, 0),)),
            -1.0,
            unsorted_tactic,
            dup_tactic,
        ]:
            tuner.clear_cache()
            profiled.clear()
            bad_override = {
                "overrides": [
                    {"op": custom_op, "runner": runner_name, "tactic": bad_tactic}
                ]
            }
            with autotune(False, tuning_buckets=(128,), tactic_overrides=bad_override):
                out_fb = run()
            assert profiled == []
            _check_accuracy(out_fb, ref, min_cos)
        assert not tuner._logged_override_hits
    finally:
        gemm_base.clear_cudnn_graph_cache()
        _clean_tuner()


@pytest.mark.parametrize("op_name", ["mm_bf16", "bmm_fp8"])
def test_zero_redundant_jit_warmup_to_autotune(monkeypatch, tmp_path, op_name):
    """After warmup, re-autotuning, cache replay, and tactic overrides must
    trigger zero redundant JIT compilations (flashinfer#3768)."""
    cc = _cc_number()
    op = mm_bf16 if op_name == "mm_bf16" else bmm_fp8
    if not op.is_compute_capability_supported(cc):
        pytest.skip(f"{op_name} unsupported on sm{cc}")
    backend = "cublaslt" if op_name == "mm_bf16" else "cublas"
    if not op.is_backend_supported(backend, cc):
        pytest.skip(f"{op_name}(backend={backend!r}) unsupported on sm{cc}")

    tuner = _clean_tuner()
    cache_path = str(tmp_path / f"{op_name}_jit_cache.json")

    if op_name == "mm_bf16":
        a, b, ref = _make_bf16_problem(m=128, n=1024, k=1024, seed=2)

        def run():
            return mm_bf16(a, b, backend=backend)

        min_cos = 0.999
    else:
        a, b, a_s, b_s, ref = _make_fp8_problem(m=128, n=1024, k=1024, seed=2)

        def run():
            return bmm_fp8(a, b, a_s, b_s, torch.bfloat16, backend=backend)

        min_cos = 0.99

    try:
        # Phase 1: Warmup + autotune (allowed to JIT-compile the backend module once).
        with autotune(
            True, cache=cache_path, tuning_buckets=(64, 128), max_candidates=4
        ):
            out = run()
        _check_accuracy(out, ref, min_cos)

        # Phase 2: Spy on JitSpec._timed_build + run_ninja AND prove the full
        # build_and_load() -> FileLock -> _timed_build() -> build() chain fires.
        jit_builds = _spy_jit_builds(monkeypatch)
        monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)
        _ProbeJitSpec(tmp_path / "probe.lock").build_and_load()
        assert jit_builds == ["timed_build:probe_spec"]
        jit_builds.clear()

        monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "1")
        profiled = _spy_profile(monkeypatch)

        # (a) Warm in-memory cache inside autotune(True): 0 JIT, 0 profiling.
        with autotune(True, tuning_buckets=(64, 128), max_candidates=4):
            out_a = run()
        assert jit_builds == []
        assert profiled == []
        _check_accuracy(out_a, ref, min_cos)

        # (b) Cleared autotuner cache + re-autotune: profiling runs, 0 JIT builds.
        tuner.clear_cache()
        profiled.clear()
        with autotune(True, tuning_buckets=(64, 128), max_candidates=4):
            out_b = run()
        assert jit_builds == []
        assert len(profiled) >= 1
        _check_accuracy(out_b, ref, min_cos)

        # (c) Cleared autotuner cache + load_configs replay: 0 JIT, 0 profiling.
        tuner.clear_cache()
        profiled.clear()
        with autotune(False, cache=cache_path, tuning_buckets=(64, 128)):
            out_c = run()
        assert jit_builds == []
        assert profiled == []
        _check_accuracy(out_c, ref, min_cos)

        # (d) Cleared autotuner cache + tactic_overrides inside autotune(True):
        #     0 JIT, 0 profiling.
        tuner.clear_cache()
        profiled.clear()
        with autotune(True, tuning_buckets=(64, 128), tactic_overrides=cache_path):
            out_d = run()
        assert jit_builds == []
        assert profiled == []
        _check_accuracy(out_d, ref, min_cos)
    finally:
        _clean_tuner()
