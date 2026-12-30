"""mm_fp4 CuTe-DSL kernels take the occupancy at launch, so their precompile
and jit-cache export need no GPU and serve every SKU."""

import contextlib

import pytest
import torch

pytest.importorskip("cutlass")

from flashinfer.gemm import gemm_mm_fp4_cute_dsl as fp4
from flashinfer.jit import cute_dsl_core

pytestmark = pytest.mark.cpu_only

PERSISTENT = ((128, 128), (1, 1), False, False, "sm100", None)
DEEP_K = ((128, 16), (1, 1), True, False, "sm100", 8)
SPLITK = ((128, 8), (1, 1), True, False, fp4._SM100_SPLITK_KERNEL_TYPE, 4)
SM103 = ((128, 128), (1, 1), False, False, "sm103", True)
SM107 = ((128, 128), (1, 1), False, False, "sm107", (128, 128, 128, 256, 0))


@pytest.fixture
def cpu_cache(monkeypatch, tmp_path):
    from flashinfer.cute_dsl import utils

    monkeypatch.setenv("CUTE_DSL_ARCH", "sm_103a")
    monkeypatch.delenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", raising=False)
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)
    monkeypatch.setattr(cute_dsl_core.jit_env, "FLASHINFER_JIT_DIR", tmp_path)
    monkeypatch.setattr(fp4, "_get_mm_fp4_cute_dsl_compile_workers", lambda: 4)
    monkeypatch.setattr(torch.cuda, "device", lambda _: contextlib.nullcontext())
    monkeypatch.setattr(
        utils,
        "get_max_active_clusters",
        lambda size: pytest.fail("occupancy queried during precompile"),
    )
    return tmp_path


def test_precompile_names_are_occupancy_free(cpu_cache, monkeypatch):
    batches = []
    monkeypatch.setattr(fp4, "_run_mm_fp4_precompile_pool", batches.append)
    fp4.precompile_mm_fp4_tactics(
        [PERSISTENT, DEEP_K, SPLITK],
        8,
        4096,
        4096,
        True,
        True,
        torch.bfloat16,
        {},
        torch.device("cuda:0"),
    )
    (payloads,) = batches
    # The split-K tactic compiles in the runner on first use.
    assert len(payloads) == 2
    for payload in payloads:
        assert payload["kernel_name"].endswith("_macdyn")
        assert "max_active_clusters" not in payload


def test_precompile_starts_no_worker_without_jit(cpu_cache, monkeypatch):
    monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "1")
    monkeypatch.setattr(
        fp4,
        "_run_mm_fp4_precompile_pool",
        lambda payloads: pytest.fail("precompile pool started without JIT"),
    )
    fp4.precompile_mm_fp4_tactics(
        [PERSISTENT, DEEP_K, SM103, SM107],
        8,
        4096,
        4096,
        True,
        True,
        torch.bfloat16,
        {},
        torch.device("cuda:0"),
    )


@pytest.mark.parametrize("tactic", [PERSISTENT, DEEP_K, SPLITK])
def test_compile_fn_takes_occupancy_at_launch(monkeypatch, tactic):
    calls = []
    monkeypatch.setattr(
        fp4,
        "_make_blockscaled_gemm_compile_fn",
        lambda kernel, **kwargs: calls.append((kernel, kwargs)),
    )
    key = fp4._mm_fp4_cache_key(16, tactic, True, torch.bfloat16, None, "a_ef")
    fp4.make_mm_fp4_compile_fn(key)
    (kernel, kwargs) = calls[0]
    assert kwargs["dynamic_max_active_clusters"] is True
    assert kwargs["swap_ab"] is tactic[2]
    from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm100_splitk import (
        Sm100BlockScaledSplitKGemmKernel,
    )

    assert isinstance(kernel, Sm100BlockScaledSplitKGemmKernel) == (tactic is SPLITK)


@pytest.mark.parametrize("tactic", [SM103, SM107])
def test_kernel_factory_builds_sm103_and_sm107_kernels(tactic):
    if tactic is SM107:
        pytest.importorskip("cutlass.utils.rubin_helpers")
        from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm107 import (
            Sm107BlockScaledPersistentDenseGemmKernel as Kernel,
        )
    else:
        from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm103 import (
            Sm103BlockScaledPersistentDenseGemmKernel as Kernel,
        )
    key = fp4._mm_fp4_cache_key(16, tactic, True, torch.bfloat16)
    assert isinstance(fp4.make_mm_fp4_kernel(key), Kernel)
    # The prefetch distance tuple renders into a symbol-safe name.
    assert fp4._blockscaled_kernel_disk_name(key, 1, None).endswith("_macdyn")


def test_kernel_factory_rejects_other_kernel_types():
    key = fp4._mm_fp4_cache_key(
        16, (*PERSISTENT[:4], "sm90", None), True, torch.bfloat16
    )
    with pytest.raises(ValueError, match="not an mm_fp4 kernel type"):
        fp4.make_mm_fp4_kernel(key)


def test_source_fingerprint_covers_splitk_kernel():
    from flashinfer.gemm.kernels import dense_blockscaled_gemm_sm100_splitk

    assert (
        dense_blockscaled_gemm_sm100_splitk.__file__
        in fp4._blockscaled_gemm_cache_key_files()
    )


def test_source_fingerprint_covers_sm107_kernel():
    import os

    files = fp4._blockscaled_gemm_cache_key_files()
    sm107 = [f for f in files if f.endswith("dense_blockscaled_gemm_sm107.py")]
    assert len(sm107) == 1 and os.path.isfile(sm107[0])
