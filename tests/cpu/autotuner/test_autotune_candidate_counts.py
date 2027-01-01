"""Guard: by default an autotuned op profiles at most ``_DEFAULT_MAX_CANDIDATES``
candidates per (shape, bucket), summed over the runners of one call.

Counts are enumerated on CPU over public shapes and the op's default bucket grid.
Ops that still search their full space are ``xfail(strict=True)``: landing a
shortlist turns them XPASS, which fails until the mark is removed. C++/vendor
enumerations (cuBLASLt, cuDNN plans, CUTLASS lists, MoE kernel configs) need a GPU
and are not covered here.
"""

import contextlib
import types

import pytest
import torch

from flashinfer.autotuner.autotuner import _DEFAULT_MAX_CANDIDATES as K
from flashinfer.fused_moe.utils import get_hybrid_num_tokens_buckets

pytestmark = pytest.mark.cpu_only


def full_search(reason):
    return pytest.mark.xfail(strict=True, reason=f"full search by default: {reason}")


@pytest.fixture
def fake_sm103(monkeypatch):
    """Device queries answer as a 148-SM SM103 part, for tactic enumeration only."""
    import flashinfer.utils as fi_utils
    from flashinfer.gemm.kernels import dense_mxfp8_gemm_warp_splitk as warp_splitk

    props = types.SimpleNamespace(
        multi_processor_count=148,
        major=10,
        minor=3,
        name="fake-sm103",
        shared_memory_per_block_optin=232448,
        total_memory=288 << 30,
        L2_cache_size=128 << 20,
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a, **k: props)
    monkeypatch.setattr(torch.cuda, "device", lambda *a: contextlib.nullcontext())
    monkeypatch.setattr(fi_utils, "get_device_properties", lambda *a, **k: props)
    monkeypatch.setattr(warp_splitk, "_current_device_sm_count", lambda *a, **k: 148)


def _mxfp8_inputs(m, n, k):
    def meta(*shape, dtype):
        return torch.empty(*shape, dtype=dtype, device="meta")

    fp8 = torch.float8_e4m3fn
    return [
        meta(m, k, dtype=fp8),
        meta(n, k, dtype=fp8).T,
        meta(m * k // 32, dtype=torch.uint8),
        meta(n * k // 32, dtype=torch.uint8),
        None,
        meta(m, n, dtype=torch.bfloat16),
        None,
    ]


# Llama-3.1-70B TP8 qkv / o / gate_up per-rank linears (public HF config).
@pytest.mark.parametrize("n,k", [(1280, 8192), (8192, 1024), (7168, 8192)])
def test_mm_mxfp8_cute_dsl(fake_sm103, n, k):
    from flashinfer.gemm import gemm_base

    runners = gemm_base._cute_dsl_mxfp8_runners(
        10, 3, False, torch.bfloat16, _mxfp8_inputs(8192, n, k)
    )
    per = {
        m: sum(len(r.get_valid_tactics(_mxfp8_inputs(m, n, k), None)) for r in runners)
        for m in get_hybrid_num_tokens_buckets(8192)
    }
    assert max(per.values()) <= K, per


@pytest.fixture
def fake_sm100(monkeypatch):
    """A 148-SM SM100 part for the dense BF16 kernel tactic lists."""
    from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as splitk

    props = types.SimpleNamespace(
        multi_processor_count=148,
        major=10,
        minor=0,
        name="fake-sm100",
        shared_memory_per_block_optin=232448,
        total_memory=180 << 30,
        L2_cache_size=128 << 20,
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a, **k: props)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 0))
    monkeypatch.setattr(torch.cuda, "device", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        splitk, "_max_active_clusters", lambda device, split_k: 148 // split_k
    )


# Llama-3.1-70B TP8 qkv / o / gate_up per-rank linears (public HF config).
@full_search("cute-dsl BF16 direct + warp split-K + cluster split-K lists, unranked")
@pytest.mark.parametrize("n,k", [(1280, 8192), (8192, 1024), (7168, 8192)])
def test_mm_bf16_cute_dsl(fake_sm100, n, k):
    from dataclasses import astuple

    from flashinfer.gemm.gemm_base import (
        _CUTE_DSL_BF16_MAX_M,
        _deepest_stage_per_config,
    )
    from flashinfer.gemm.kernels import dense_bf16_gemm_direct as direct
    from flashinfer.gemm.kernels import dense_bf16_gemm_sm100_splitk as splitk
    from flashinfer.gemm.kernels import dense_bf16_gemm_warp_splitk as warp

    # Same lists and stage pruning as the runners' get_valid_tactics, which
    # need a CUDA tensor to call.
    def count(m):
        tactics = [astuple(c) for c in warp.autotune_tactics(m, n, k) or ()]
        total = len(_deepest_stage_per_config(tactics, stage_index=3))
        if direct.is_direct_bf16_gemm_candidate_sm100(m, n):
            total += len(direct.autotune_tactics(m, n, k))
        with contextlib.suppress(ValueError):
            configs = (
                splitk.default_tactic(m, n, k),
                *splitk.autotune_tactics(m, n, k),
            )
            tactics = list(dict.fromkeys(astuple(c) for c in configs))
            total += len(_deepest_stage_per_config(tactics, stage_index=3))
        return total

    buckets = get_hybrid_num_tokens_buckets(8192)
    per = {m: count(m) for m in buckets if m <= _CUTE_DSL_BF16_MAX_M}
    assert max(per.values()) <= K, per


# (heads_per_group, num_heads) of public Mamba2-style configs.
@full_search("checkpointing_ssu tactic heuristic pending")
@pytest.mark.parametrize("heads_per_group,num_heads", [(8, 128), (64, 64)])
@pytest.mark.parametrize("num_sms", [132, 148])
def test_checkpointing_ssu(heads_per_group, num_heads, num_sms):
    from flashinfer.mamba.checkpointing_ssu import _make_tactics

    per = {
        b: len(_make_tactics(heads_per_group, b, num_heads, num_sms, (1, 2)))
        for b in get_hybrid_num_tokens_buckets(512)
    }
    assert max(per.values()) <= K, per


@full_search("cute-dsl fused MoE gemm1 x gemm2 list")
@pytest.mark.parametrize(
    "enumerator",
    [
        "get_blackwell_moe_valid_tactics",
        "get_w4a8_moe_valid_tactics",
        "get_rubin_moe_valid_tactics",
        "get_w4a16_moe_valid_tactics",
    ],
)
def test_cute_dsl_moe(enumerator):
    from flashinfer.fused_moe.cute_dsl import tuner

    assert len(getattr(tuner, enumerator)()) <= K


def test_batch_invariant_bf16_profiles_no_flashinfer_candidates():
    """cuDNN selects the batch-invariant plan even inside autotune()."""
    from unittest.mock import patch

    import flashinfer
    from flashinfer.autotuner import AutoTuner
    from flashinfer.gemm.batch_invariant import cudnn_gemm

    a = torch.empty(16, 128, dtype=torch.bfloat16, device="meta")
    b = torch.empty(128, 256, dtype=torch.bfloat16, device="meta")
    with (
        patch.object(AutoTuner, "choose_one") as choose,
        patch.object(cudnn_gemm, "bf16_gemm") as gemm,
        flashinfer.autotune(),
    ):
        flashinfer.mm_bf16(a, b, backend="auto", batch_invariant=True)
    gemm.assert_called_once()
    choose.assert_not_called()


def test_batch_invariant_top_k():
    from flashinfer.gemm.batch_invariant import tuning

    assert tuning.TOP_K <= K
