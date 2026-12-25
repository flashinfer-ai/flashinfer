# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for flashinfer.is_trtllm_fmha_supported."""

from types import SimpleNamespace

import pytest
import torch

import flashinfer
import flashinfer.decode as decode
import flashinfer.prefill as prefill
import flashinfer.trtllm_fmha as trtllm_fmha

pytestmark = pytest.mark.cpu_only


def test_public_exports():
    assert flashinfer.is_trtllm_fmha_supported is trtllm_fmha.is_trtllm_fmha_supported
    assert decode.is_trtllm_fmha_supported is trtllm_fmha.is_trtllm_fmha_supported
    assert prefill.is_trtllm_fmha_supported is trtllm_fmha.is_trtllm_fmha_supported


def test_non_cuda_or_unavailable_returns_false_without_loading_module(monkeypatch):
    def fail_load():
        raise AssertionError("fmha_gen module must not load on CPU / non-CUDA")

    monkeypatch.setattr(trtllm_fmha, "_get_trtllm_gen_fmha_module", fail_load)

    ok, info = trtllm_fmha.is_trtllm_fmha_supported(
        "decode",
        torch.bfloat16,
        torch.bfloat16,
        128,
        device="cpu",
        return_info=True,
    )
    assert ok is False
    assert "CUDA device" in info

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    ok, info = trtllm_fmha.is_trtllm_fmha_supported(
        "decode",
        torch.bfloat16,
        torch.bfloat16,
        128,
        return_info=True,
    )
    assert ok is False
    assert "not available" in info


@pytest.mark.parametrize("cc", [(8, 0), (8, 9), (9, 0), (11, 0), (12, 0), (12, 1)])
def test_non_sm10x_arch_returns_false_without_loading_module(monkeypatch, cc):
    def fail_load():
        raise AssertionError(f"fmha_gen module must not load on SM{cc[0]}{cc[1]}")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(trtllm_fmha, "get_compute_capability", lambda dev: cc)
    monkeypatch.setattr(trtllm_fmha, "_get_trtllm_gen_fmha_module", fail_load)

    ok, info = trtllm_fmha.is_trtllm_fmha_supported(
        "decode",
        torch.bfloat16,
        torch.bfloat16,
        128,
        page_size=16,
        return_info=True,
    )
    assert ok is False
    assert f"SM{cc[0]}{cc[1]}" in info


def test_invalid_arguments_raise():
    with pytest.raises(ValueError, match="phase"):
        trtllm_fmha.is_trtllm_fmha_supported(
            "prefill",
            torch.bfloat16,
            torch.bfloat16,
            128,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="layout"):
        trtllm_fmha.is_trtllm_fmha_supported(
            "decode",
            torch.bfloat16,
            torch.bfloat16,
            128,
            layout="packed",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="window_left"):
        trtllm_fmha.is_trtllm_fmha_supported(
            "decode",
            torch.bfloat16,
            torch.bfloat16,
            128,
            window_left=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="bf16q_fp8kv_transform_mode"):
        trtllm_fmha.is_trtllm_fmha_supported(
            "decode",
            torch.bfloat16,
            torch.float8_e4m3fn,
            128,
            bf16q_fp8kv_transform_mode="invalid",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="q_dtype"):
        trtllm_fmha.is_trtllm_fmha_supported(
            "decode",
            123,
            torch.bfloat16,
            128,  # type: ignore[arg-type]
        )


def test_python_prechecks_reject_unsupported_combinations_before_ffi(monkeypatch):
    def fail_load():
        raise AssertionError("invalid configuration should be rejected before FFI")

    monkeypatch.setattr(trtllm_fmha, "_get_trtllm_gen_fmha_module", fail_load)

    assert not trtllm_fmha.is_trtllm_fmha_supported(
        "decode", torch.float64, torch.bfloat16, 128
    )
    assert not trtllm_fmha.is_trtllm_fmha_supported(
        "decode", torch.bfloat16, torch.bfloat16, 128, layout="ragged"
    )
    assert not trtllm_fmha.is_trtllm_fmha_supported(
        "decode", torch.bfloat16, torch.bfloat16, 128, out_dtype="nvfp4"
    )
    assert not trtllm_fmha.is_trtllm_fmha_supported(
        "decode",
        torch.bfloat16,
        torch.bfloat16,
        128,
        num_qo_heads=15,
        num_kv_heads=4,
    )
    assert not trtllm_fmha.is_trtllm_fmha_supported(
        "context",
        torch.bfloat16,
        torch.bfloat16,
        128,
        causal=False,
        window_left=64,
        window_right=-1,
    )
    assert not trtllm_fmha.is_trtllm_fmha_supported(
        "decode",
        torch.bfloat16,
        torch.bfloat16,
        128,
        has_variable_window=True,
    )
    assert not trtllm_fmha.is_trtllm_fmha_supported(
        "decode",
        torch.bfloat16,
        torch.bfloat16,
        128,
        sparse_top_k=64,
        page_size=16,
        uses_shared_paged_kv_idx=False,
    )
    assert not trtllm_fmha.is_trtllm_fmha_supported(
        "decode",
        torch.bfloat16,
        torch.bfloat16,
        128,
        sparse_top_k=64,
        page_size=1,
        num_qo_heads=16,
        num_kv_heads=1,
        batch_size=65536,
        uses_shared_paged_kv_idx=False,
    )


def test_sm107_only_features_gated_on_sm100_and_sm103(monkeypatch):
    def fail_load():
        raise AssertionError("SM107-only feature must be rejected before FFI on SM100")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(trtllm_fmha, "get_compute_capability", lambda dev: (10, 0))
    monkeypatch.setattr(trtllm_fmha, "_get_trtllm_gen_fmha_module", fail_load)

    ok, info = trtllm_fmha.is_trtllm_fmha_supported(
        "context",
        torch.bfloat16,
        torch.bfloat16,
        128,
        use_fp16_softmax=True,
        return_info=True,
    )
    assert ok is False
    assert "SM107" in info

    ok, info = trtllm_fmha.is_trtllm_fmha_supported(
        "context",
        torch.float8_e4m3fn,
        torch.float8_e4m3fn,
        128,
        uses_spcompress=True,
        return_info=True,
    )
    assert ok is False
    assert "SM107" in info


def _install_mock_ffi(monkeypatch, cc=(10, 0), sm_count=148, return_val=(True, "ok")):
    captured = []

    def fake_probe(*args):
        captured.append(args)
        return return_val

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(trtllm_fmha, "get_compute_capability", lambda dev: cc)
    monkeypatch.setattr(trtllm_fmha, "get_device_sm_count", lambda dev: sm_count)
    monkeypatch.setattr(
        trtllm_fmha,
        "_get_trtllm_gen_fmha_module",
        lambda: SimpleNamespace(trtllm_fmha_is_supported=fake_probe),
    )
    return captured


def test_ffi_marshaling_decode_and_context(monkeypatch):
    captured = _install_mock_ffi(monkeypatch, cc=(10, 0), return_val=(True, "traits"))

    # Default paged decode: BF16 Q/KV/O, head_dim=128, page_size=16
    assert (
        trtllm_fmha.is_trtllm_fmha_supported(
            "decode", torch.bfloat16, torch.bfloat16, 128, page_size=16
        )
        is True
    )
    args = captured[-1]
    assert args[0] == 2  # device_id
    assert args[1] == 1  # phase=decode
    assert args[2:6] == ("bf16", "bf16", "bf16", "bf16")
    assert args[6:8] == (128, 128)  # head_dim_qk, head_dim_v
    assert args[8] == 2  # PagedKv
    assert args[9] == 16  # page_size
    assert args[12] == 1  # Causal
    assert args[20] == 0  # transform_mode=Full

    # BF16 Q + FP8 KV decode defaults transform_mode to SeparateKv (2)
    trtllm_fmha.is_trtllm_fmha_supported(
        "decode", torch.bfloat16, torch.float8_e4m3fn, 128, page_size=32
    )
    args = captured[-1]
    assert args[2:6] == ("bf16", "e4m3", "e4m3", "bf16")
    assert args[20] == 2  # SeparateKv

    # Explicit k_only transform mode
    trtllm_fmha.is_trtllm_fmha_supported(
        "decode",
        torch.bfloat16,
        torch.float8_e4m3fn,
        128,
        bf16q_fp8kv_transform_mode="k_only",
    )
    assert captured[-1][20] == 1  # KOnly

    # NVFP4 KV (uint8 or "nvfp4") + FP8 Q + NVFP4 output
    trtllm_fmha.is_trtllm_fmha_supported(
        "decode",
        torch.float8_e4m3fn,
        "nvfp4",
        128,
        out_dtype="nvfp4",
        layout="NHD",
        page_size=64,
    )
    args = captured[-1]
    assert args[2:6] == ("e4m3", "e2m1", "e2m1", "e2m1")
    assert args[8] == 2  # PagedKv (NHD maps to PagedKv)
    assert args[9] == 64

    # Ragged context (SeparateQkv, page_size forced to 0, non-causal -> Dense)
    ok, info = trtllm_fmha.is_trtllm_fmha_supported(
        "context",
        torch.bfloat16,
        torch.bfloat16,
        128,
        layout="ragged",
        causal=False,
        page_size=64,
        return_info=True,
    )
    assert ok is True
    assert info == "traits"
    args = captured[-1]
    assert args[1] == 0  # phase=context
    assert args[8] == 0  # SeparateQkv
    assert args[9] == 0  # page_size ignored for ragged
    assert args[12] == 0  # Dense

    # Sliding window binds automatically when max_kv_len is omitted
    trtllm_fmha.is_trtllm_fmha_supported(
        "context",
        torch.bfloat16,
        torch.bfloat16,
        128,
        window_left=2048,
    )
    args = captured[-1]
    assert args[12] == 2  # SlidingOrChunkedCausal
    assert args[14] >= 2050  # effective_max_kv_len > window_left + 1
    assert args[24:26] == (2048, 0)  # causal right bound normalized to 0

    # Variable window selects mask_type=5
    trtllm_fmha.is_trtllm_fmha_supported(
        "context",
        torch.bfloat16,
        torch.bfloat16,
        128,
        has_variable_window=True,
    )
    assert captured[-1][12] == 5  # VariableWindow


def test_ffi_marshaling_mla_and_sparse_mqa(monkeypatch):
    captured = _install_mock_ffi(monkeypatch, cc=(10, 3), return_val=(False, "missing"))

    ok, info = trtllm_fmha.is_trtllm_fmha_supported(
        "decode",
        torch.bfloat16,
        torch.bfloat16,
        head_dim_qk=576,
        head_dim_v=512,
        page_size=64,
        num_qo_heads=128,
        num_kv_heads=1,
        sparse_top_k=2048,
        dynamic_sparse_top_k=True,
        return_info=True,
    )
    assert ok is False
    assert info == "missing"
    args = captured[-1]
    assert args[6:8] == (576, 512)
    assert args[17:19] == (2, 2048)  # DynamicTokenSparse, top_k

    # Static token-sparse MQA
    trtllm_fmha.is_trtllm_fmha_supported(
        "decode",
        torch.bfloat16,
        torch.bfloat16,
        head_dim_qk=128,
        page_size=1,
        num_qo_heads=16,
        num_kv_heads=1,
        sparse_top_k=64,
        uses_shared_paged_kv_idx=False,
    )
    args = captured[-1]
    assert args[17:19] == (1, 64)  # StaticTokenSparse, top_k
    assert args[23] is False  # uses_shared_paged_kv_idx
