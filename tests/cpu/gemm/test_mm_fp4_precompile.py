"""mm_fp4 CuTe-DSL SM100 kernels take the occupancy at launch, so their
precompile and jit-cache export need no GPU and serve every SKU."""

import contextlib
from pathlib import Path

import pytest
import torch

pytest.importorskip("cutlass")

from flashinfer.gemm import gemm_mm_fp4_cute_dsl as fp4
from flashinfer.jit import cute_dsl_core

pytestmark = pytest.mark.cpu_only

PERSISTENT = ((128, 128), (1, 1), False, False, "sm100", None)
DEEP_K = ((128, 16), (1, 1), True, False, "sm100", 8)
SPLITK = ((128, 8), (1, 1), True, False, fp4._SM100_SPLITK_KERNEL_TYPE, 4)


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


def test_kernel_factory_rejects_other_kernel_types():
    key = fp4._mm_fp4_cache_key(
        16, (*PERSISTENT[:4], "sm103", True), True, torch.bfloat16
    )
    with pytest.raises(ValueError, match="not an SM100"):
        fp4.make_mm_fp4_sm100_kernel(key)


@pytest.mark.parametrize("kernel", ["sm100_splitk", "sm107"])
def test_source_fingerprint_covers_kernel(kernel):
    source = Path(fp4.__file__).parent / f"kernels/dense_blockscaled_gemm_{kernel}.py"
    assert source.is_file()
    assert str(source) in fp4._blockscaled_gemm_cache_key_files()
