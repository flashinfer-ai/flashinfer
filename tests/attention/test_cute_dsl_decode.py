# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the cute-dsl GQA decode integration.

Covers both the standalone CuTe DSL wrappers
(``BatchDecodeCuteDSLWrapper``/``BatchDecodePagedCuteDSLWrapper``) and the
``backend="cute-dsl"`` path of
:class:`flashinfer.BatchDecodeWithPagedKVCacheWrapper`.

Each unique (head_dim, num_qo_heads, num_kv_heads, dtype) combination
triggers a fresh kernel compilation (a few seconds). Test matrices are kept
small so the full suite compiles a handful of kernels.
"""

import math
import warnings

import pytest
import torch

import flashinfer
from flashinfer.cute_dsl import is_cute_dsl_available
from flashinfer.utils import is_sm100a_supported


if not is_cute_dsl_available():
    pytest.skip("CuTe DSL not available", allow_module_level=True)

from flashinfer.cute_dsl.utils import is_cute_dsl_arch_supported

if torch.cuda.is_available() and not is_cute_dsl_arch_supported(
    *torch.cuda.get_device_capability(0)
):
    pytest.skip(
        "installed CuTe DSL does not support this GPU architecture",
        allow_module_level=True,
    )


from flashinfer.cute_dsl.attention import (  # noqa: E402
    BatchDecodeCuteDSLWrapper,
    BatchDecodePagedCuteDSLWrapper,
)


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm100a_supported(torch.device("cuda")),
    reason="cute-dsl GQA decode requires Blackwell (SM100a)",
)


# ---------------------------------------------------------------------------
# Reference implementations
# ---------------------------------------------------------------------------


def _decode_reference_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_page_len: torch.Tensor,
    sm_scale: float,
    o_scale: float = 1.0,
    sinks: torch.Tensor | None = None,
):
    """Single-token GQA decode reference using a paged KV cache (NHD layout)."""
    batch_size = kv_indptr.numel() - 1
    page_size = k_cache.shape[1]
    num_kv_heads = k_cache.shape[2]
    head_dim = k_cache.shape[3]
    num_qo_heads = q.shape[1]
    assert num_qo_heads % num_kv_heads == 0
    group = num_qo_heads // num_kv_heads

    out = torch.empty_like(q, dtype=torch.float32)
    k_f32 = k_cache.float()
    v_f32 = v_cache.float()
    q_f32 = q.float()
    for b in range(batch_size):
        pages_b = kv_indices[kv_indptr[b] : kv_indptr[b + 1]]
        num_pages = pages_b.numel()
        if num_pages == 0:
            out[b] = 0
            continue
        last_len = int(kv_last_page_len[b].item())
        keys = k_f32[pages_b]  # [num_pages, page_size, num_kv_heads, head_dim]
        values = v_f32[pages_b]
        keys = keys.reshape(num_pages * page_size, num_kv_heads, head_dim)
        values = values.reshape(num_pages * page_size, num_kv_heads, head_dim)
        valid_len = (num_pages - 1) * page_size + last_len
        keys = keys[:valid_len]
        values = values[:valid_len]
        # broadcast KV heads to QO heads for GQA
        keys = keys.repeat_interleave(group, dim=1)
        values = values.repeat_interleave(group, dim=1)
        # logits: [num_qo_heads, valid_len]
        logits = torch.einsum("hd,nhd->hn", q_f32[b], keys) * sm_scale
        if sinks is not None:
            logits = torch.cat([logits, sinks.float().unsqueeze(-1)], dim=-1)
        probs = torch.softmax(logits, dim=-1)
        if sinks is not None:
            probs = probs[:, :-1]
        out[b] = torch.einsum("hn,nhd->hd", probs, values)
    out *= o_scale
    return out.to(q.dtype)


def _decode_reference_paged_non_causal(
    q, k_cache, v_cache, kv_indptr, kv_indices, kv_last_page_len, sm_scale
):
    """Non-causal multi-query GQA paged reference; q is [b, q_len, h_q, d]."""
    batch_size = kv_indptr.numel() - 1
    page_size = k_cache.shape[1]
    num_kv_heads = k_cache.shape[2]
    head_dim = k_cache.shape[3]
    group = q.shape[2] // num_kv_heads
    out = torch.empty_like(q, dtype=torch.float32)
    for b in range(batch_size):
        pages_b = kv_indices[kv_indptr[b] : kv_indptr[b + 1]]
        valid_len = (pages_b.numel() - 1) * page_size + int(kv_last_page_len[b].item())
        keys = k_cache[pages_b].float().reshape(-1, num_kv_heads, head_dim)[:valid_len]
        values = (
            v_cache[pages_b].float().reshape(-1, num_kv_heads, head_dim)[:valid_len]
        )
        keys = keys.repeat_interleave(group, dim=1)
        values = values.repeat_interleave(group, dim=1)
        logits = torch.einsum("qhd,nhd->hqn", q[b].float(), keys) * sm_scale
        out[b] = torch.einsum("hqn,nhd->qhd", torch.softmax(logits, dim=-1), values)
    return out.to(q.dtype)


def _decode_reference_paged_window(
    q,
    k_cache,
    v_cache,
    kv_indptr,
    kv_indices,
    seq_lens,
    sm_scale,
    window_left,
    window_right=0,
):
    """Bottom-right aligned sliding-window reference for paged GQA decode."""
    if q.ndim == 3:
        q = q[:, None]
    batch_size, q_len, num_qo_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[2]
    group = num_qo_heads // num_kv_heads
    out = torch.empty_like(q, dtype=torch.float32)
    for b in range(batch_size):
        length = int(seq_lens[b].item())
        pages_b = kv_indices[kv_indptr[b] : kv_indptr[b + 1]]
        keys = k_cache[pages_b].float().reshape(-1, num_kv_heads, head_dim)
        values = v_cache[pages_b].float().reshape(-1, num_kv_heads, head_dim)
        keys = keys[:length].repeat_interleave(group, dim=1)
        values = values[:length].repeat_interleave(group, dim=1)
        logits = torch.einsum("qhd,nhd->hqn", q[b].float(), keys) * sm_scale
        query_positions = torch.arange(length - q_len, length, device=q.device)[:, None]
        key_positions = torch.arange(length, device=q.device)[None, :]
        keep = key_positions >= query_positions - window_left
        if window_right is not None:
            keep &= key_positions <= query_positions + window_right
        logits.masked_fill_(~keep[None], float("-inf"))
        out[b] = torch.einsum("hqn,nhd->qhd", torch.softmax(logits, dim=-1), values)
    return out.to(q.dtype)


def _decode_reference_contiguous(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: float,
    sinks: torch.Tensor | None = None,
):
    """Ragged (contiguous KV) GQA decode reference; q has shape [b, 1, h_q, d]."""
    batch_size, q_len, num_qo_heads, head_dim = q.shape
    assert q_len == 1
    num_kv_heads = k.shape[2]
    group = num_qo_heads // num_kv_heads
    keys = k.repeat_interleave(group, dim=2).float()  # [b, s, h_q, d]
    values = v.repeat_interleave(group, dim=2).float()
    q_f32 = q.float()
    logits = torch.einsum("bqhd,bnhd->bhqn", q_f32, keys) * sm_scale
    if sinks is not None:
        sink_logits = sinks.float().view(1, num_qo_heads, 1, 1)
        sink_logits = sink_logits.expand(batch_size, -1, q_len, -1)
        logits = torch.cat([logits, sink_logits], dim=-1)
    probs = torch.softmax(logits, dim=-1)
    if sinks is not None:
        probs = probs[:, :, :, :-1]
    out = torch.einsum("bhqn,bnhd->bqhd", probs, values)
    return out.to(q.dtype)


# ---------------------------------------------------------------------------
# Fixtures / common params
# ---------------------------------------------------------------------------


HEAD_DIM = 128
NUM_QO_HEADS = 32
NUM_KV_HEADS = 4
DEVICE = torch.device("cuda")


# ---------------------------------------------------------------------------
# Deprecation shims
# ---------------------------------------------------------------------------


def _capture_decode_plan_impl(monkeypatch):
    captured = {}

    def fake_plan_impl(self, *args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs

    monkeypatch.setattr(
        flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper,
        "_plan_impl",
        fake_plan_impl,
    )
    return object.__new__(
        flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper
    ), captured


def _capture_ragged_cute_plan_impl(monkeypatch):
    captured = {}

    def fake_plan_impl(self, *args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs

    monkeypatch.setattr(BatchDecodeCuteDSLWrapper, "_plan_impl", fake_plan_impl)
    return object.__new__(BatchDecodeCuteDSLWrapper), captured


def _capture_ragged_cute_run_impl(monkeypatch):
    captured = {}

    def fake_run_impl(self, *args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return "ragged-run-result"

    monkeypatch.setattr(BatchDecodeCuteDSLWrapper, "_run_impl", fake_run_impl)
    return object.__new__(BatchDecodeCuteDSLWrapper), captured


def _capture_paged_cute_plan_impl(monkeypatch):
    captured = {}

    def fake_plan_impl(self, *args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs

    monkeypatch.setattr(BatchDecodePagedCuteDSLWrapper, "_plan_impl", fake_plan_impl)
    return object.__new__(BatchDecodePagedCuteDSLWrapper), captured


def _capture_paged_cute_run_impl(monkeypatch):
    captured = {}

    def fake_run_impl(self, *args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return "paged-run-result"

    monkeypatch.setattr(BatchDecodePagedCuteDSLWrapper, "_run_impl", fake_run_impl)
    return object.__new__(BatchDecodePagedCuteDSLWrapper), captured


def test_batch_decode_plan_deprecated_positional_args_warn_and_bind(monkeypatch):
    wrapper, captured = _capture_decode_plan_impl(monkeypatch)
    legacy_tail = (
        "ALIBI",
        7,
        2.0,
        torch.float32,
        torch.float16,
        torch.bfloat16,
        torch.float16,
        0.25,
        2.0,
        10000.0,
        False,
        "block_tables",
        "seq_lens",
        8,
        True,
        3,
    )

    with pytest.warns(DeprecationWarning, match="positionally"):
        wrapper.plan("indptr", "indices", "last", 32, 4, 128, 16, *legacy_tail)

    assert captured["args"] == ("indptr", "indices", "last", 32, 4, 128, 16)
    assert captured["kwargs"]["pos_encoding_mode"] == "ALIBI"
    assert captured["kwargs"]["window_left"] == 7
    assert captured["kwargs"]["logits_soft_cap"] == 2.0
    assert captured["kwargs"]["q_data_type"] is torch.float32
    assert captured["kwargs"]["kv_data_type"] is torch.float16
    assert captured["kwargs"]["o_data_type"] is torch.bfloat16
    assert captured["kwargs"]["data_type"] is torch.float16
    assert captured["kwargs"]["sm_scale"] == 0.25
    assert captured["kwargs"]["rope_scale"] == 2.0
    assert captured["kwargs"]["rope_theta"] == 10000.0
    assert captured["kwargs"]["non_blocking"] is False
    assert captured["kwargs"]["block_tables"] == "block_tables"
    assert captured["kwargs"]["seq_lens"] == "seq_lens"
    assert captured["kwargs"]["fixed_split_size"] == 8
    assert captured["kwargs"]["disable_split_kv"] is True
    assert captured["kwargs"]["q_len_per_req"] == 3


def test_batch_decode_plan_window_right_is_keyword_only(monkeypatch):
    wrapper, captured = _capture_decode_plan_impl(monkeypatch)

    wrapper.plan("indptr", "indices", "last", 32, 4, 128, 16, window_right=4)
    assert captured["kwargs"]["window_right"] == 4

    with pytest.raises(TypeError, match="at most 16"):
        wrapper.plan("indptr", "indices", "last", 32, 4, 128, 16, *(None,) * 17)


def test_batch_decode_plan_duplicate_deprecated_positional_arg_rejected(monkeypatch):
    wrapper, _ = _capture_decode_plan_impl(monkeypatch)

    with pytest.raises(TypeError, match="multiple values.*pos_encoding_mode"):
        wrapper.plan(
            "indptr",
            "indices",
            "last",
            32,
            4,
            128,
            16,
            "ALIBI",
            pos_encoding_mode="NONE",
        )


def test_paged_cute_plan_deprecated_positional_args_warn_and_bind(monkeypatch):
    wrapper, captured = _capture_paged_cute_plan_impl(monkeypatch)
    legacy_tail = (
        torch.float16,
        torch.float16,
        torch.float32,
        0.125,
        4,
        "none",
        2,
        False,
        2048,
        False,
        True,
    )

    with warnings.catch_warnings(record=True) as warning_records:
        warnings.simplefilter("always", DeprecationWarning)
        wrapper.plan("indptr", "indices", "seq_lens", 32, 4, 128, 16, *legacy_tail)
    warning_messages = [str(record.message) for record in warning_records]
    assert any("positionally" in message for message in warning_messages)
    assert any("is_causal" in message for message in warning_messages)

    assert captured["args"] == ("indptr", "indices", "seq_lens", 32, 4, 128, 16)
    assert captured["kwargs"]["q_data_type"] is torch.float16
    assert captured["kwargs"]["kv_data_type"] is torch.float16
    assert captured["kwargs"]["o_data_type"] is torch.float32
    assert captured["kwargs"]["sm_scale"] == 0.125
    assert captured["kwargs"]["kv_splits"] == 4
    assert captured["kwargs"]["reduction"] == "none"
    assert captured["kwargs"]["q_len_per_req"] == 2
    assert captured["kwargs"]["window_left"] is None
    assert captured["kwargs"]["window_right"] is None
    assert captured["kwargs"]["max_kv_len"] == 2048
    assert captured["kwargs"]["non_blocking"] is False
    assert captured["kwargs"]["precompile_skip_softmax_kernel"] is True
    assert "is_causal" not in captured["kwargs"]


def test_paged_cute_plan_is_causal_keyword_translation(monkeypatch):
    wrapper, captured = _capture_paged_cute_plan_impl(monkeypatch)

    with pytest.warns(DeprecationWarning, match="is_causal"):
        wrapper.plan("indptr", "indices", "seq_lens", 32, 4, 128, 16, is_causal=True)
    assert captured["kwargs"]["window_left"] is None
    assert captured["kwargs"]["window_right"] == 0

    with pytest.warns(DeprecationWarning, match="is_causal"):
        wrapper.plan("indptr", "indices", "seq_lens", 32, 4, 128, 16, is_causal=False)
    assert captured["kwargs"]["window_left"] is None
    assert captured["kwargs"]["window_right"] is None


def test_paged_cute_plan_is_causal_conflicts_with_window_args(monkeypatch):
    wrapper, _ = _capture_paged_cute_plan_impl(monkeypatch)

    with pytest.raises(TypeError, match="is_causal"):
        wrapper.plan(
            "indptr",
            "indices",
            "seq_lens",
            32,
            4,
            128,
            16,
            is_causal=True,
            window_left=1,
        )


def test_paged_cute_plan_window_right_is_keyword_only(monkeypatch):
    wrapper, captured = _capture_paged_cute_plan_impl(monkeypatch)

    wrapper.plan("indptr", "indices", "seq_lens", 32, 4, 128, 16, window_right=3)
    assert captured["kwargs"]["window_right"] == 3

    with pytest.raises(TypeError, match="at most 11"):
        wrapper.plan("indptr", "indices", "seq_lens", 32, 4, 128, 16, *(None,) * 12)


def test_paged_cute_plan_duplicate_deprecated_positional_arg_rejected(monkeypatch):
    wrapper, _ = _capture_paged_cute_plan_impl(monkeypatch)

    with pytest.raises(TypeError, match="multiple values.*q_data_type"):
        wrapper.plan(
            "indptr",
            "indices",
            "seq_lens",
            32,
            4,
            128,
            16,
            torch.float16,
            q_data_type=torch.bfloat16,
        )


def test_ragged_cute_plan_deprecated_positional_args_warn_and_bind(monkeypatch):
    wrapper, captured = _capture_ragged_cute_plan_impl(monkeypatch)
    legacy_tail = (
        torch.float16,
        torch.float16,
        torch.float32,
        0.125,
        4,
        "none",
        2,
        False,
    )

    with warnings.catch_warnings(record=True) as warning_records:
        warnings.simplefilter("always", DeprecationWarning)
        wrapper.plan(8, 2048, 32, 4, 128, *legacy_tail)
    warning_messages = [str(record.message) for record in warning_records]
    assert any("positionally" in message for message in warning_messages)
    assert any("is_causal" in message for message in warning_messages)

    assert captured["args"] == (8, 2048, 32, 4, 128)
    assert captured["kwargs"]["q_data_type"] is torch.float16
    assert captured["kwargs"]["kv_data_type"] is torch.float16
    assert captured["kwargs"]["o_data_type"] is torch.float32
    assert captured["kwargs"]["sm_scale"] == 0.125
    assert captured["kwargs"]["kv_splits"] == 4
    assert captured["kwargs"]["reduction"] == "none"
    assert captured["kwargs"]["q_len_per_req"] == 2
    assert captured["kwargs"]["window_left"] is None
    assert captured["kwargs"]["window_right"] is None
    assert "is_causal" not in captured["kwargs"]


def test_ragged_cute_plan_deprecated_is_causal_keyword_translation(monkeypatch):
    wrapper, captured = _capture_ragged_cute_plan_impl(monkeypatch)

    with pytest.warns(DeprecationWarning, match="is_causal"):
        wrapper.plan(8, 2048, 32, 4, 128, is_causal=True)
    assert captured["kwargs"]["window_left"] is None
    assert captured["kwargs"]["window_right"] == 0

    with pytest.warns(DeprecationWarning, match="is_causal"):
        wrapper.plan(8, 2048, 32, 4, 128, is_causal=False)
    assert captured["kwargs"]["window_left"] is None
    assert captured["kwargs"]["window_right"] is None


def test_ragged_cute_plan_deprecated_is_causal_conflict_rejected(monkeypatch):
    wrapper, _ = _capture_ragged_cute_plan_impl(monkeypatch)

    with pytest.raises(TypeError, match="is_causal"):
        wrapper.plan(8, 2048, 32, 4, 128, is_causal=True, window_right=0)


def test_ragged_cute_plan_deprecation_window_right_is_keyword_only(monkeypatch):
    wrapper, captured = _capture_ragged_cute_plan_impl(monkeypatch)

    wrapper.plan(8, 2048, 32, 4, 128, window_right=3)
    assert captured["kwargs"]["window_right"] == 3

    with pytest.raises(TypeError, match="at most 8"):
        wrapper.plan(8, 2048, 32, 4, 128, *(None,) * 9)


def test_ragged_cute_run_deprecated_positional_args_warn_and_bind(monkeypatch):
    wrapper, captured = _capture_ragged_cute_run_impl(monkeypatch)
    legacy_tail = ("out", 0.5, 2.0, "lse", False)

    with pytest.warns(DeprecationWarning, match="positionally"):
        result = wrapper.run("q", "k", "v", *legacy_tail)

    assert result == "ragged-run-result"
    assert captured["args"] == ("q", "k", "v")
    assert captured["kwargs"]["out"] == "out"
    assert captured["kwargs"]["sm_scale"] == 0.5
    assert captured["kwargs"]["o_scale"] == 2.0
    assert captured["kwargs"]["lse"] == "lse"
    assert captured["kwargs"]["enable_pdl"] is False


def test_ragged_cute_run_deprecation_sinks_is_keyword_only(monkeypatch):
    wrapper, captured = _capture_ragged_cute_run_impl(monkeypatch)

    wrapper.run("q", "k", "v", sinks="sinks")
    assert captured["kwargs"]["sinks"] == "sinks"

    with pytest.raises(TypeError, match="at most 5"):
        wrapper.run("q", "k", "v", *(None,) * 6)


def test_ragged_cute_run_duplicate_deprecated_positional_arg_rejected(monkeypatch):
    wrapper, _ = _capture_ragged_cute_run_impl(monkeypatch)

    with pytest.raises(TypeError, match="multiple values.*out"):
        wrapper.run("q", "k", "v", "positional-out", out="keyword-out")


def test_paged_cute_run_deprecated_positional_args_warn_and_bind(monkeypatch):
    wrapper, captured = _capture_paged_cute_run_impl(monkeypatch)
    legacy_tail = ("out", 0.5, 2.0, 1e-6, "lse", False)

    with pytest.warns(DeprecationWarning, match="positionally"):
        result = wrapper.run("q", "k_cache", "v_cache", *legacy_tail)

    assert result == "paged-run-result"
    assert captured["args"] == ("q", "k_cache", "v_cache")
    assert captured["kwargs"]["out"] == "out"
    assert captured["kwargs"]["sm_scale"] == 0.5
    assert captured["kwargs"]["o_scale"] == 2.0
    assert captured["kwargs"]["skip_softmax_threshold_scale_factor"] == 1e-6
    assert captured["kwargs"]["lse"] == "lse"
    assert captured["kwargs"]["enable_pdl"] is False


def test_paged_cute_run_deprecation_sinks_is_keyword_only(monkeypatch):
    wrapper, captured = _capture_paged_cute_run_impl(monkeypatch)

    wrapper.run("q", "k_cache", "v_cache", sinks="sinks")
    assert captured["kwargs"]["sinks"] == "sinks"

    with pytest.raises(TypeError, match="at most 6"):
        wrapper.run("q", "k_cache", "v_cache", *(None,) * 7)


def test_paged_cute_run_duplicate_deprecated_positional_arg_rejected(monkeypatch):
    wrapper, _ = _capture_paged_cute_run_impl(monkeypatch)

    with pytest.raises(TypeError, match="multiple values.*out"):
        wrapper.run(
            "q",
            "k_cache",
            "v_cache",
            "positional-out",
            out="keyword-out",
        )


# ---------------------------------------------------------------------------
# 1. Standalone ragged wrapper
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch_size", [1, 4, 17])
@pytest.mark.parametrize("kv_len", [128, 1024])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_cute_dsl_decode_ragged(batch_size, kv_len, dtype):
    torch.manual_seed(0)
    q = torch.randn(batch_size, 1, NUM_QO_HEADS, HEAD_DIM, device=DEVICE, dtype=dtype)
    k = torch.randn(
        batch_size, kv_len, NUM_KV_HEADS, HEAD_DIM, device=DEVICE, dtype=dtype
    )
    v = torch.randn_like(k)

    wrapper = BatchDecodeCuteDSLWrapper(
        torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=DEVICE),
    )
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)
    wrapper.plan(
        batch_size=batch_size,
        max_kv_len=kv_len,
        num_qo_heads=NUM_QO_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        q_data_type=dtype,
        sm_scale=sm_scale,
    )
    out = wrapper.run(q, k, v)
    ref = _decode_reference_contiguous(q, k, v, sm_scale)
    torch.testing.assert_close(out, ref, rtol=5e-3, atol=5e-3)

    # out= path
    out_buf = torch.zeros_like(out)
    ret = wrapper.run(q, k, v, out=out_buf)
    assert ret.data_ptr() == out_buf.data_ptr()
    torch.testing.assert_close(out_buf, ref, rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_cute_dsl_decode_ragged_attention_sinks(dtype):
    torch.manual_seed(0)
    batch_size, kv_len = 4, 1024
    q = torch.randn(batch_size, 1, NUM_QO_HEADS, HEAD_DIM, device=DEVICE, dtype=dtype)
    k = torch.randn(
        batch_size, kv_len, NUM_KV_HEADS, HEAD_DIM, device=DEVICE, dtype=dtype
    )
    v = torch.randn_like(k)
    sinks = torch.randn(NUM_QO_HEADS, device=DEVICE, dtype=torch.float32)

    wrapper = BatchDecodeCuteDSLWrapper(
        torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=DEVICE),
    )
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)
    wrapper.plan(
        batch_size=batch_size,
        max_kv_len=kv_len,
        num_qo_heads=NUM_QO_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        q_data_type=dtype,
        sm_scale=sm_scale,
    )
    out = wrapper.run(q, k, v, sinks=sinks)
    ref = _decode_reference_contiguous(q, k, v, sm_scale, sinks=sinks)
    torch.testing.assert_close(out, ref, rtol=5e-3, atol=5e-3)


# ---------------------------------------------------------------------------
# 2. Standalone paged wrapper
# ---------------------------------------------------------------------------


def _make_paged_kv(
    batch_size: int,
    kv_len: int,
    page_size: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
):
    pages_per_seq = (kv_len + page_size - 1) // page_size
    total_pages = pages_per_seq * batch_size
    kv = torch.randn(
        total_pages, 2, page_size, num_kv_heads, head_dim, device=device, dtype=dtype
    )
    kv_indptr = (
        torch.arange(0, batch_size + 1, device=device, dtype=torch.int32)
        * pages_per_seq
    )
    kv_indices = torch.arange(0, total_pages, device=device, dtype=torch.int32)
    last = (kv_len - 1) % page_size + 1
    kv_last_page_len = torch.full((batch_size,), last, device=device, dtype=torch.int32)
    seq_lens = torch.full((batch_size,), kv_len, device=device, dtype=torch.int32)
    return kv, kv_indptr, kv_indices, kv_last_page_len, seq_lens


def _make_paged_kv_varlen(
    seq_lens: list[int],
    page_size: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
):
    """Create a paged KV cache with per-request sequence lengths."""
    assert all(seq_len > 0 for seq_len in seq_lens)
    pages_per_seq = [(seq_len + page_size - 1) // page_size for seq_len in seq_lens]
    total_pages = sum(pages_per_seq)
    kv = torch.randn(
        total_pages, 2, page_size, num_kv_heads, head_dim, device=device, dtype=dtype
    )
    indptr = [0]
    for pages in pages_per_seq:
        indptr.append(indptr[-1] + pages)
    kv_indptr = torch.tensor(indptr, device=device, dtype=torch.int32)
    kv_indices = torch.arange(0, total_pages, device=device, dtype=torch.int32)
    kv_last_page_len = torch.tensor(
        [(seq_len - 1) % page_size + 1 for seq_len in seq_lens],
        device=device,
        dtype=torch.int32,
    )
    seq_lens_tensor = torch.tensor(seq_lens, device=device, dtype=torch.int32)
    return kv, kv_indptr, kv_indices, kv_last_page_len, seq_lens_tensor


@pytest.mark.parametrize("batch_size", [1, 4, 17])
@pytest.mark.parametrize("kv_len", [129, 1024])
@pytest.mark.parametrize("page_size", [16, 32])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_cute_dsl_decode_paged_wrapper(batch_size, kv_len, page_size, dtype):
    torch.manual_seed(0)
    q = torch.randn(batch_size, NUM_QO_HEADS, HEAD_DIM, device=DEVICE, dtype=dtype)
    kv, kv_indptr, kv_indices, kv_last_page_len, seq_lens = _make_paged_kv(
        batch_size, kv_len, page_size, NUM_KV_HEADS, HEAD_DIM, dtype, DEVICE
    )
    k_cache, v_cache = kv.unbind(dim=1)
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)

    wrapper = BatchDecodePagedCuteDSLWrapper(
        torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=DEVICE),
    )
    wrapper.plan(
        kv_indptr,
        kv_indices,
        seq_lens,
        num_qo_heads=NUM_QO_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        page_size=page_size,
        q_data_type=dtype,
        sm_scale=sm_scale,
    )
    out = wrapper.run(q, k_cache, v_cache)
    ref = _decode_reference_paged(
        q, k_cache, v_cache, kv_indptr, kv_indices, kv_last_page_len, sm_scale
    )
    torch.testing.assert_close(
        out.reshape(batch_size, NUM_QO_HEADS, HEAD_DIM),
        ref,
        rtol=5e-3,
        atol=5e-3,
    )


@pytest.mark.parametrize("batch_size", [1, 4, 17])
@pytest.mark.parametrize("kv_len", [129, 1024])
@pytest.mark.parametrize("page_size", [16, 32])
@pytest.mark.parametrize("q_len_per_req", [1, 2, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_cute_dsl_decode_paged_non_causal(
    batch_size, kv_len, page_size, q_len_per_req, dtype
):
    """Non-causal paged decode (regression: seqlen-boundary masking)."""
    torch.manual_seed(0)
    q = torch.randn(
        batch_size, q_len_per_req, NUM_QO_HEADS, HEAD_DIM, device=DEVICE, dtype=dtype
    )
    kv, kv_indptr, kv_indices, kv_last_page_len, seq_lens = _make_paged_kv(
        batch_size, kv_len, page_size, NUM_KV_HEADS, HEAD_DIM, dtype, DEVICE
    )
    k_cache, v_cache = kv.unbind(dim=1)
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)

    wrapper = BatchDecodePagedCuteDSLWrapper(
        torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=DEVICE),
    )
    wrapper.plan(
        kv_indptr,
        kv_indices,
        seq_lens,
        num_qo_heads=NUM_QO_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        page_size=page_size,
        q_data_type=dtype,
        sm_scale=sm_scale,
        q_len_per_req=q_len_per_req,
        # dense non-causal mask
        window_left=None,
        window_right=None,
    )
    out = wrapper.run(
        q.reshape(batch_size * q_len_per_req, NUM_QO_HEADS, HEAD_DIM), k_cache, v_cache
    )
    ref = _decode_reference_paged_non_causal(
        q, k_cache, v_cache, kv_indptr, kv_indices, kv_last_page_len, sm_scale
    )
    torch.testing.assert_close(
        out.reshape(batch_size, q_len_per_req, NUM_QO_HEADS, HEAD_DIM),
        ref,
        rtol=5e-3,
        atol=5e-3,
    )


@pytest.mark.parametrize(
    "first,second",
    [((4, 32), (3, 100)), ((3, 100), (4, 32))],
    ids=["q4w32_then_q3w100", "q3w100_then_q4w32"],
)
def test_cute_dsl_decode_paged_shared_kernel_across_q_len_and_window(first, second):
    """q_len values with one prediction_tile and window values share one kernel."""
    batch_size, kv_len, page_size, dtype = 4, 1024, 16, torch.bfloat16
    kv, kv_indptr, kv_indices, _, seq_lens = _make_paged_kv(
        batch_size, kv_len, page_size, NUM_KV_HEADS, HEAD_DIM, dtype, DEVICE
    )
    k_cache, v_cache = kv.unbind(dim=1)
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)
    workspace = torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=DEVICE)
    kernels = []
    for q_len_per_req, window_left in (first, second):
        torch.manual_seed(q_len_per_req)
        q = torch.randn(
            batch_size,
            q_len_per_req,
            NUM_QO_HEADS,
            HEAD_DIM,
            device=DEVICE,
            dtype=dtype,
        )
        wrapper = BatchDecodePagedCuteDSLWrapper(workspace)
        wrapper.plan(
            kv_indptr,
            kv_indices,
            seq_lens,
            num_qo_heads=NUM_QO_HEADS,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            page_size=page_size,
            q_data_type=dtype,
            sm_scale=sm_scale,
            q_len_per_req=q_len_per_req,
            window_left=window_left,
            window_right=0,
        )
        kernels.append(wrapper._compiled_fmha_std)
        out = wrapper.run(
            q.reshape(batch_size * q_len_per_req, NUM_QO_HEADS, HEAD_DIM),
            k_cache,
            v_cache,
        )
        ref = _decode_reference_paged_window(
            q, k_cache, v_cache, kv_indptr, kv_indices, seq_lens, sm_scale, window_left
        )
        torch.testing.assert_close(
            out.reshape(batch_size, q_len_per_req, NUM_QO_HEADS, HEAD_DIM),
            ref,
            rtol=5e-3,
            atol=5e-3,
        )
    assert kernels[0] is kernels[1]


def test_cute_dsl_decode_paged_non_causal_split_boundary_tile():
    """Non-causal boundary mask on non-zero split and softmax phase."""
    torch.manual_seed(0)
    seq_lens_host = [16, 256, 385]
    batch_size = len(seq_lens_host)
    page_size = 16
    q_len_per_req = 4
    dtype = torch.bfloat16
    q = torch.randn(
        batch_size, q_len_per_req, NUM_QO_HEADS, HEAD_DIM, device=DEVICE, dtype=dtype
    )
    kv, kv_indptr, kv_indices, kv_last_page_len, seq_lens = _make_paged_kv_varlen(
        seq_lens_host, page_size, NUM_KV_HEADS, HEAD_DIM, dtype, DEVICE
    )
    k_cache, v_cache = kv.unbind(dim=1)
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)

    wrapper = BatchDecodePagedCuteDSLWrapper(
        torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=DEVICE),
    )
    wrapper.plan(
        kv_indptr,
        kv_indices,
        seq_lens,
        num_qo_heads=NUM_QO_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        page_size=page_size,
        q_data_type=dtype,
        sm_scale=sm_scale,
        kv_splits=2,
        reduction="kernel",
        q_len_per_req=q_len_per_req,
        # dense non-causal mask
        window_left=None,
        window_right=None,
        max_kv_len=max(seq_lens_host),
    )
    out = wrapper.run(
        q.reshape(batch_size * q_len_per_req, NUM_QO_HEADS, HEAD_DIM), k_cache, v_cache
    )
    ref = _decode_reference_paged_non_causal(
        q, k_cache, v_cache, kv_indptr, kv_indices, kv_last_page_len, sm_scale
    )
    torch.testing.assert_close(
        out.reshape(batch_size, q_len_per_req, NUM_QO_HEADS, HEAD_DIM),
        ref,
        rtol=5e-3,
        atol=5e-3,
    )


# ---------------------------------------------------------------------------
# 3. BatchDecodeWithPagedKVCacheWrapper(backend="cute-dsl")
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch_size", [1, 4, 17])
@pytest.mark.parametrize("kv_len", [129, 1024])
@pytest.mark.parametrize("page_size", [16, 32])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_batch_decode_wrapper_cute_dsl_backend(batch_size, kv_len, page_size, dtype):
    """Integration test via the standard BatchDecodeWithPagedKVCacheWrapper API."""
    torch.manual_seed(0)
    q = torch.randn(batch_size, NUM_QO_HEADS, HEAD_DIM, device=DEVICE, dtype=dtype)
    kv, kv_indptr, kv_indices, kv_last_page_len, _seq_lens = _make_paged_kv(
        batch_size, kv_len, page_size, NUM_KV_HEADS, HEAD_DIM, dtype, DEVICE
    )

    workspace = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device=DEVICE)

    cd_wrapper = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
        workspace, kv_layout="NHD", backend="cute-dsl"
    )
    cd_wrapper.plan(
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        NUM_QO_HEADS,
        NUM_KV_HEADS,
        HEAD_DIM,
        page_size,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    out = cd_wrapper.run(q, kv)

    # Reference via FA2 backend.
    ref_wrapper = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
        torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=DEVICE),
        kv_layout="NHD",
        backend="fa2",
    )
    ref_wrapper.plan(
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        NUM_QO_HEADS,
        NUM_KV_HEADS,
        HEAD_DIM,
        page_size,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    ref = ref_wrapper.run(q, kv)
    torch.testing.assert_close(out, ref, rtol=5e-3, atol=5e-3)

    # user-allocated output
    out_buf = torch.zeros_like(out)
    cd_wrapper.run(q, kv, out=out_buf)
    torch.testing.assert_close(out_buf, ref, rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_batch_decode_wrapper_cute_dsl_sliding_window(dtype):
    """Public cute-dsl decode path should honor plan(window_left=...)."""
    batch_size, page_size, kv_len = 4, 16, 256
    window_left = 63
    torch.manual_seed(0)
    q = torch.randn(batch_size, NUM_QO_HEADS, HEAD_DIM, device=DEVICE, dtype=dtype)
    kv, kv_indptr, kv_indices, kv_last_page_len, _seq_lens = _make_paged_kv(
        batch_size, kv_len, page_size, NUM_KV_HEADS, HEAD_DIM, dtype, DEVICE
    )

    cd = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
        torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device=DEVICE),
        kv_layout="NHD",
        backend="cute-dsl",
    )
    cd.plan(
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        NUM_QO_HEADS,
        NUM_KV_HEADS,
        HEAD_DIM,
        page_size,
        q_data_type=dtype,
        kv_data_type=dtype,
        window_left=window_left,
    )

    ref_wrapper = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
        torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=DEVICE),
        kv_layout="NHD",
        backend="fa2",
    )
    ref_wrapper.plan(
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        NUM_QO_HEADS,
        NUM_KV_HEADS,
        HEAD_DIM,
        page_size,
        q_data_type=dtype,
        kv_data_type=dtype,
        window_left=window_left,
    )

    out = cd.run(q, kv)
    ref = ref_wrapper.run(q, kv)
    torch.testing.assert_close(out, ref, rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("page_size", [8, 16, 32, 64])
@pytest.mark.parametrize("q_len_per_req", [1, 4])
def test_cute_dsl_decode_paged_sliding_window_skips_full_pages(
    page_size, q_len_per_req
):
    """Sliding-window page rebasing preserves ragged split-K numerics."""
    dtype = torch.bfloat16
    seq_lens_host = [257, 1025, 2051]
    window_left = 511
    batch_size = len(seq_lens_host)
    torch.manual_seed(0)
    q = torch.randn(
        batch_size,
        q_len_per_req,
        NUM_QO_HEADS,
        HEAD_DIM,
        device=DEVICE,
        dtype=dtype,
    )
    kv, kv_indptr, kv_indices, _last_page_len, seq_lens = _make_paged_kv_varlen(
        seq_lens_host, page_size, NUM_KV_HEADS, HEAD_DIM, dtype, DEVICE
    )
    k_cache, v_cache = kv.unbind(dim=1)
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)

    wrapper = BatchDecodePagedCuteDSLWrapper(
        torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=DEVICE)
    )
    wrapper.plan(
        kv_indptr,
        kv_indices,
        seq_lens,
        num_qo_heads=NUM_QO_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        page_size=page_size,
        q_data_type=dtype,
        sm_scale=sm_scale,
        kv_splits=3,
        reduction="kernel",
        q_len_per_req=q_len_per_req,
        window_left=window_left,
        window_right=0,
        max_kv_len=max(seq_lens_host),
    )
    out = wrapper.run(
        q.reshape(batch_size * q_len_per_req, NUM_QO_HEADS, HEAD_DIM),
        k_cache,
        v_cache,
    )
    ref = _decode_reference_paged_window(
        q,
        k_cache,
        v_cache,
        kv_indptr,
        kv_indices,
        seq_lens,
        sm_scale,
        window_left,
    )
    torch.testing.assert_close(out.reshape_as(ref), ref, rtol=5e-3, atol=5e-3)


def test_cute_dsl_decode_paged_sliding_window_cuda_graph_runtime_lengths():
    """Graph replay must observe changed lengths without changing page tables."""
    dtype = torch.bfloat16
    page_size, q_len_per_req, window_left = 16, 4, 511
    capacity_lens_host = [1025, 2051]
    initial_lens_host = [769, 1537]
    batch_size = len(capacity_lens_host)
    torch.manual_seed(0)
    q = torch.randn(
        batch_size,
        q_len_per_req,
        NUM_QO_HEADS,
        HEAD_DIM,
        device=DEVICE,
        dtype=dtype,
    )
    kv, kv_indptr, kv_indices, _last_page_len, seq_lens = _make_paged_kv_varlen(
        capacity_lens_host, page_size, NUM_KV_HEADS, HEAD_DIM, dtype, DEVICE
    )
    seq_lens.copy_(torch.tensor(initial_lens_host, device=DEVICE, dtype=torch.int32))
    k_cache, v_cache = kv.unbind(dim=1)
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)
    wrapper = BatchDecodePagedCuteDSLWrapper(
        torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=DEVICE),
        use_cuda_graph=True,
    )
    wrapper.plan(
        kv_indptr,
        kv_indices,
        seq_lens,
        num_qo_heads=NUM_QO_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        page_size=page_size,
        q_data_type=dtype,
        sm_scale=sm_scale,
        kv_splits=3,
        reduction="kernel",
        q_len_per_req=q_len_per_req,
        window_left=window_left,
        window_right=0,
        max_kv_len=max(capacity_lens_host),
    )
    q_flat = q.reshape(batch_size * q_len_per_req, NUM_QO_HEADS, HEAD_DIM)
    out = torch.empty_like(q_flat)
    wrapper.run(q_flat, k_cache, v_cache, out=out)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out = wrapper.run(q_flat, k_cache, v_cache, out=out)
    replay_lens = torch.tensor(capacity_lens_host, device=DEVICE, dtype=torch.int32)
    seq_lens.copy_(replay_lens)
    graph.replay()
    torch.cuda.synchronize()

    ref = _decode_reference_paged_window(
        q,
        k_cache,
        v_cache,
        kv_indptr,
        kv_indices,
        replay_lens,
        sm_scale,
        window_left,
    )
    assert graph_out.data_ptr() == out.data_ptr()
    torch.testing.assert_close(graph_out.reshape_as(ref), ref, rtol=5e-3, atol=5e-3)


def test_cute_dsl_decode_paged_sliding_window_blasst_normalization():
    """Page rebasing must not change BLASST's full-length normalization."""
    dtype = torch.bfloat16
    page_size, window_left = 16, 511
    seq_lens_host = [1025]
    q = torch.zeros(1, NUM_QO_HEADS, HEAD_DIM, device=DEVICE, dtype=dtype)
    q[..., 0] = 1
    kv, kv_indptr, kv_indices, _last_page_len, seq_lens = _make_paged_kv_varlen(
        seq_lens_host, page_size, NUM_KV_HEADS, HEAD_DIM, dtype, DEVICE
    )
    k_cache, v_cache = kv.unbind(dim=1)
    k_cache.zero_()
    v_cache.zero_()
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)

    # The BLASST specialization uses 128-token sequence tiles and always keeps
    # its first two tiles. Give the third retained tile a maximum-score drop
    # that the full-length threshold accepts but a rebased-length threshold
    # rejects, and make it the only tile with nonzero values.
    threshold_scale_factor = 1.5
    full_seqlen = seq_lens_host[0]
    first_active_token = full_seqlen - 1 - window_left
    skipped_tokens = (first_active_token // page_size) * page_size
    rebased_seqlen = full_seqlen - skipped_tokens
    score_delta_log2 = -9.0
    full_threshold_log2 = math.log2(threshold_scale_factor / full_seqlen)
    rebased_threshold_log2 = math.log2(threshold_scale_factor / rebased_seqlen)
    assert full_threshold_log2 < score_delta_log2 < rebased_threshold_log2

    blasst_tile_size = 128
    later_tile_start = skipped_tokens + 2 * blasst_tile_size
    later_tile_end = later_tile_start + blasst_tile_size
    assert later_tile_start % page_size == later_tile_end % page_size == 0
    later_page_start = later_tile_start // page_size
    later_page_end = later_tile_end // page_size
    key_component = score_delta_log2 / (sm_scale * math.log2(math.e))
    k_cache[later_page_start:later_page_end, :, :, 0] = key_component
    v_cache[later_page_start:later_page_end] = 32

    wrapper = BatchDecodePagedCuteDSLWrapper(
        torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=DEVICE)
    )
    wrapper.plan(
        kv_indptr,
        kv_indices,
        seq_lens,
        num_qo_heads=NUM_QO_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        page_size=page_size,
        q_data_type=dtype,
        sm_scale=sm_scale,
        kv_splits=1,
        reduction="kernel",
        window_left=window_left,
        window_right=0,
        max_kv_len=max(seq_lens_host),
    )
    out_std = wrapper.run(q, k_cache, v_cache)
    out_full_threshold = wrapper.run(
        q,
        k_cache,
        v_cache,
        skip_softmax_threshold_scale_factor=threshold_scale_factor,
    )
    out_rebased_threshold = wrapper.run(
        q,
        k_cache,
        v_cache,
        skip_softmax_threshold_scale_factor=(
            threshold_scale_factor * full_seqlen / rebased_seqlen
        ),
    )
    ref = _decode_reference_paged_window(
        q,
        k_cache,
        v_cache,
        kv_indptr,
        kv_indices,
        seq_lens,
        sm_scale,
        window_left,
    )[:, 0]
    torch.testing.assert_close(out_std, ref, rtol=5e-3, atol=5e-3)
    torch.testing.assert_close(out_full_threshold, out_std, rtol=5e-3, atol=5e-3)
    assert out_full_threshold.abs().min() > 1e-2
    torch.testing.assert_close(
        out_rebased_threshold,
        torch.zeros_like(out_rebased_threshold),
        rtol=0,
        atol=1e-4,
    )


@pytest.mark.parametrize("batch_size", [4])
@pytest.mark.parametrize("kv_len", [1024])
@pytest.mark.parametrize("page_size", [16])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_batch_decode_wrapper_cute_dsl_hnd(batch_size, kv_len, page_size, dtype):
    """HND layout is presented as a transposed view; output must match NHD."""
    torch.manual_seed(0)
    q = torch.randn(batch_size, NUM_QO_HEADS, HEAD_DIM, device=DEVICE, dtype=dtype)
    pages_per_seq = (kv_len + page_size - 1) // page_size
    total_pages = pages_per_seq * batch_size
    # HND-laid-out combined KV tensor.
    kv_hnd = torch.randn(
        total_pages, 2, NUM_KV_HEADS, page_size, HEAD_DIM, device=DEVICE, dtype=dtype
    )
    kv_nhd = kv_hnd.transpose(-3, -2).contiguous()  # NHD copy for the reference
    kv_indptr = (
        torch.arange(batch_size + 1, device=DEVICE, dtype=torch.int32) * pages_per_seq
    )
    kv_indices = torch.arange(total_pages, device=DEVICE, dtype=torch.int32)
    last_page_len = torch.full(
        (batch_size,), (kv_len - 1) % page_size + 1, device=DEVICE, dtype=torch.int32
    )

    workspace = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device=DEVICE)
    cd = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
        workspace, kv_layout="HND", backend="cute-dsl"
    )
    cd.plan(
        kv_indptr,
        kv_indices,
        last_page_len,
        NUM_QO_HEADS,
        NUM_KV_HEADS,
        HEAD_DIM,
        page_size,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    out_hnd = cd.run(q, kv_hnd)

    # NHD reference via fa2.
    ref_wrapper = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
        torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=DEVICE),
        kv_layout="NHD",
        backend="fa2",
    )
    ref_wrapper.plan(
        kv_indptr,
        kv_indices,
        last_page_len,
        NUM_QO_HEADS,
        NUM_KV_HEADS,
        HEAD_DIM,
        page_size,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    ref = ref_wrapper.run(q, kv_nhd)
    torch.testing.assert_close(out_hnd, ref, rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_batch_decode_wrapper_cute_dsl_attention_sinks(dtype):
    """Public cute-dsl decode path should pass attention sinks to the paged kernel."""
    batch_size, page_size, kv_len = 4, 16, 1024
    torch.manual_seed(0)
    q = torch.randn(batch_size, NUM_QO_HEADS, HEAD_DIM, device=DEVICE, dtype=dtype)
    kv, kv_indptr, kv_indices, kv_last_page_len, _seq_lens = _make_paged_kv(
        batch_size, kv_len, page_size, NUM_KV_HEADS, HEAD_DIM, dtype, DEVICE
    )
    sinks = torch.randn(NUM_QO_HEADS, device=DEVICE, dtype=torch.float32)

    workspace = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device=DEVICE)
    cd = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
        workspace, kv_layout="NHD", backend="cute-dsl"
    )
    cd.plan(
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        NUM_QO_HEADS,
        NUM_KV_HEADS,
        HEAD_DIM,
        page_size,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    out = cd.run(q, kv, sinks=sinks)

    k_cache, v_cache = kv.unbind(dim=1)
    ref = _decode_reference_paged(
        q,
        k_cache,
        v_cache,
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        1.0 / math.sqrt(HEAD_DIM),
        sinks=sinks,
    )
    torch.testing.assert_close(out, ref, rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("batch_size", [4])
@pytest.mark.parametrize("kv_len", [1024])
@pytest.mark.parametrize("page_size", [16])
@pytest.mark.parametrize("q_len_per_req", [2, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_batch_decode_wrapper_cute_dsl_speculative(
    batch_size, kv_len, page_size, q_len_per_req, dtype
):
    """Speculative decode: q_len_per_req > 1 with bottom-right causal mask."""
    torch.manual_seed(0)
    q = torch.randn(
        batch_size * q_len_per_req,
        NUM_QO_HEADS,
        HEAD_DIM,
        device=DEVICE,
        dtype=dtype,
    )
    kv, kv_indptr, kv_indices, kv_last_page_len, seq_lens = _make_paged_kv(
        batch_size, kv_len, page_size, NUM_KV_HEADS, HEAD_DIM, dtype, DEVICE
    )

    workspace = torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=DEVICE)
    cd = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
        workspace, kv_layout="NHD", backend="cute-dsl"
    )
    cd.plan(
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        NUM_QO_HEADS,
        NUM_KV_HEADS,
        HEAD_DIM,
        page_size,
        q_data_type=dtype,
        kv_data_type=dtype,
        q_len_per_req=q_len_per_req,
    )

    trt = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
        workspace, kv_layout="NHD", backend="trtllm-gen"
    )
    trt.plan(
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        NUM_QO_HEADS,
        NUM_KV_HEADS,
        HEAD_DIM,
        page_size,
        q_data_type=dtype,
        kv_data_type=dtype,
        q_len_per_req=q_len_per_req,
    )

    out = cd.run(q, kv)
    ref = trt.run(q, kv)

    assert out.shape == ref.shape
    torch.testing.assert_close(
        out,
        ref,
        rtol=5e-3,
        atol=5e-3,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_cute_dsl_decode_paged_wrapper_speculative_runtime(dtype):
    """Runtime q_len doesnt match plan time q_len"""
    batch_size, page_size = 4, 16
    kv_len = 1024
    torch.manual_seed(0)
    kv, kv_indptr, kv_indices, kv_last_page_len, seq_lens = _make_paged_kv(
        batch_size, kv_len, page_size, NUM_KV_HEADS, HEAD_DIM, dtype, DEVICE
    )
    k_cache, v_cache = kv.unbind(dim=1)
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)

    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=DEVICE)

    cd = BatchDecodePagedCuteDSLWrapper(workspace)
    cd.plan(
        kv_indptr,
        kv_indices,
        seq_lens,
        num_qo_heads=NUM_QO_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        page_size=page_size,
        q_data_type=dtype,
        sm_scale=sm_scale,
        reduction="kernel",
        q_len_per_req=2,
        max_kv_len=kv_len,
    )

    trt = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
        workspace, kv_layout="NHD", backend="trtllm-gen"
    )
    trt.plan(
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        NUM_QO_HEADS,
        NUM_KV_HEADS,
        HEAD_DIM,
        page_size,
        q_data_type=dtype,
        kv_data_type=dtype,
        sm_scale=sm_scale,
        q_len_per_req=2,
        seq_lens=seq_lens,
    )

    for q_len_per_req in (1, 2, 4):
        q = torch.randn(
            batch_size * q_len_per_req,
            NUM_QO_HEADS,
            HEAD_DIM,
            device=DEVICE,
            dtype=dtype,
        )
        out = cd.run(q, k_cache, v_cache)
        ref = trt.run(q, kv)

        assert out.shape == ref.shape
        torch.testing.assert_close(
            out,
            ref,
            rtol=5e-3,
            atol=5e-3,
        )


@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_batch_decode_wrapper_cute_dsl_v_scale(dtype):
    """v_scale is folded into the cute-dsl kernel's o_scale before output store."""
    batch_size, page_size, kv_len = 4, 16, 1024
    torch.manual_seed(0)
    q = torch.randn(batch_size, NUM_QO_HEADS, HEAD_DIM, device=DEVICE, dtype=dtype)
    kv, kv_indptr, kv_indices, kv_last_page_len, seq_lens = _make_paged_kv(
        batch_size, kv_len, page_size, NUM_KV_HEADS, HEAD_DIM, dtype, DEVICE
    )
    workspace = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device=DEVICE)
    cd = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
        workspace, kv_layout="NHD", backend="cute-dsl"
    )
    cd.plan(
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        NUM_QO_HEADS,
        NUM_KV_HEADS,
        HEAD_DIM,
        page_size,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    k = 2.5
    out_scaled = cd.run(q, kv, v_scale=k)
    ref_scaled = _decode_reference_paged(
        q,
        kv[:, 0],
        kv[:, 1],
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        1.0 / math.sqrt(HEAD_DIM),
        o_scale=k,
    )
    torch.testing.assert_close(out_scaled, ref_scaled, rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_cute_dsl_decode_paged_wrapper_o_scale(dtype):
    """Standalone BatchDecodePagedCuteDSLWrapper.run(o_scale=k) scales before store."""
    batch_size, page_size, kv_len = 4, 16, 1024
    torch.manual_seed(0)
    q = torch.randn(batch_size, NUM_QO_HEADS, HEAD_DIM, device=DEVICE, dtype=dtype)
    kv, kv_indptr, kv_indices, kv_last_page_len, seq_lens = _make_paged_kv(
        batch_size, kv_len, page_size, NUM_KV_HEADS, HEAD_DIM, dtype, DEVICE
    )
    k_cache, v_cache = kv.unbind(dim=1)
    wrapper = BatchDecodePagedCuteDSLWrapper(
        torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=DEVICE),
    )
    wrapper.plan(
        kv_indptr,
        kv_indices,
        seq_lens,
        num_qo_heads=NUM_QO_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        page_size=page_size,
        q_data_type=dtype,
    )
    k = 0.375
    out_scaled = wrapper.run(q, k_cache, v_cache, o_scale=k)
    ref_scaled = _decode_reference_paged(
        q,
        k_cache,
        v_cache,
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        1.0 / math.sqrt(HEAD_DIM),
        o_scale=k,
    )
    torch.testing.assert_close(out_scaled, ref_scaled, rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_batch_decode_wrapper_cute_dsl_skip_softmax_per_cta(dtype):
    """Per-batch threshold normalization: with a varying-seqlen batch and a
    sub-threshold scale factor (no actual skipping), the BLASST path's
    output must still match the standard kernel exactly — verifying that
    the kernel-side divide by per-CTA seqlen runs cleanly and that no
    spurious tiles get skipped."""
    page_size = 16
    # Distinct per-batch seqlens to exercise per-CTA normalization
    # (constant-seqlen batches would coincide with the old behavior).
    seqlens = [128, 512, 1024, 2048]
    batch_size = len(seqlens)
    torch.manual_seed(0)
    q = torch.randn(batch_size, NUM_QO_HEADS, HEAD_DIM, device=DEVICE, dtype=dtype)
    pages_per_seq = [(s + page_size - 1) // page_size for s in seqlens]
    kv_indptr = torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(pages_per_seq), 0).tolist()),
        device=DEVICE,
        dtype=torch.int32,
    )
    total_pages = int(kv_indptr[-1].item())
    kv = torch.randn(
        total_pages,
        2,
        page_size,
        NUM_KV_HEADS,
        HEAD_DIM,
        device=DEVICE,
        dtype=dtype,
    )
    kv_indices = torch.arange(total_pages, device=DEVICE, dtype=torch.int32)
    kv_last_page_len = torch.tensor(
        [((s - 1) % page_size + 1) for s in seqlens],
        device=DEVICE,
        dtype=torch.int32,
    )

    workspace = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device=DEVICE)
    cd = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
        workspace, kv_layout="NHD", backend="cute-dsl"
    )
    cd.plan(
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        NUM_QO_HEADS,
        NUM_KV_HEADS,
        HEAD_DIM,
        page_size,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    out_std = cd.run(q, kv)
    # Per-CTA effective threshold = 1e-6 / seqlen_i, all far below any
    # softmax probability — output must match the standard path.
    out_skip = cd.run(q, kv, skip_softmax_threshold_scale_factor=1e-6)
    torch.testing.assert_close(out_skip, out_std, rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_batch_decode_wrapper_cute_dsl_skip_softmax(dtype):
    """skip_softmax_threshold_scale_factor=0 must match the standard path."""
    batch_size, page_size, kv_len = 4, 16, 1024
    torch.manual_seed(0)
    q = torch.randn(batch_size, NUM_QO_HEADS, HEAD_DIM, device=DEVICE, dtype=dtype)
    kv, kv_indptr, kv_indices, kv_last_page_len, seq_lens = _make_paged_kv(
        batch_size, kv_len, page_size, NUM_KV_HEADS, HEAD_DIM, dtype, DEVICE
    )

    workspace = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device=DEVICE)
    cd = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
        workspace, kv_layout="NHD", backend="cute-dsl"
    )
    cd.plan(
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        NUM_QO_HEADS,
        NUM_KV_HEADS,
        HEAD_DIM,
        page_size,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    out_std = cd.run(q, kv)
    # threshold = small positive ⇒ BLASST path runs but nothing should be
    # skipped at this magnitude; output should match the standard path.
    out_skip = cd.run(q, kv, skip_softmax_threshold_scale_factor=1e-6)
    torch.testing.assert_close(out_skip, out_std, rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_batch_decode_wrapper_cute_dsl_rejects_unsupported(dtype):
    """The cute-dsl decode backend should reject features it doesn't support."""
    batch_size, page_size, kv_len = 4, 16, 256
    kv, kv_indptr, kv_indices, kv_last_page_len, seq_lens = _make_paged_kv(
        batch_size, kv_len, page_size, NUM_KV_HEADS, HEAD_DIM, dtype, DEVICE
    )
    workspace = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device=DEVICE)
    wrapper = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
        workspace, kv_layout="NHD", backend="cute-dsl"
    )
    with pytest.raises(NotImplementedError, match="logits_soft_cap"):
        wrapper.plan(
            kv_indptr,
            kv_indices,
            seq_lens,
            NUM_QO_HEADS,
            NUM_KV_HEADS,
            HEAD_DIM,
            page_size,
            q_data_type=dtype,
            kv_data_type=dtype,
            logits_soft_cap=2.0,
        )
    with pytest.raises(NotImplementedError, match="pos_encoding_mode"):
        wrapper.plan(
            kv_indptr,
            kv_indices,
            seq_lens,
            NUM_QO_HEADS,
            NUM_KV_HEADS,
            HEAD_DIM,
            page_size,
            q_data_type=dtype,
            kv_data_type=dtype,
            pos_encoding_mode="ROPE_LLAMA",
        )

    # Successful plan; verify run-time rejections.
    wrapper.plan(
        kv_indptr,
        kv_indices,
        seq_lens,
        NUM_QO_HEADS,
        NUM_KV_HEADS,
        HEAD_DIM,
        page_size,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    # (return_lse is now supported — covered by dedicated LSE tests below.)


# ---------------------------------------------------------------------------
# 4. LSE return
# ---------------------------------------------------------------------------


def _lse_reference_paged(
    q: torch.Tensor,  # [batch_size, num_qo_heads, head_dim]
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_page_len: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    """LSE reference in log2 base, shape [batch_size, num_qo_heads]."""
    batch_size = kv_indptr.numel() - 1
    page_size = k_cache.shape[1]
    num_kv_heads = k_cache.shape[2]
    head_dim = k_cache.shape[3]
    num_qo_heads = q.shape[1]
    group = num_qo_heads // num_kv_heads
    out = torch.empty(batch_size, num_qo_heads, dtype=torch.float32, device=q.device)
    for b in range(batch_size):
        pages_b = kv_indices[kv_indptr[b] : kv_indptr[b + 1]]
        num_pages = pages_b.numel()
        if num_pages == 0:
            out[b] = -float("inf")
            continue
        last = int(kv_last_page_len[b].item())
        valid_len = (num_pages - 1) * page_size + last
        keys = (
            k_cache[pages_b]
            .float()
            .reshape(num_pages * page_size, num_kv_heads, head_dim)[:valid_len]
        )
        keys = keys.repeat_interleave(group, dim=1)
        logits = torch.einsum("hd,nhd->hn", q[b].float(), keys) * sm_scale
        # natural-log logsumexp, converted to log2
        out[b] = torch.logsumexp(logits, dim=-1) * math.log2(math.e)
    return out


@pytest.mark.parametrize("batch_size", [4])
@pytest.mark.parametrize("kv_len", [129, 1024])
@pytest.mark.parametrize("page_size", [16])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_batch_decode_wrapper_cute_dsl_return_lse(batch_size, kv_len, page_size, dtype):
    """LSE values from cute-dsl backend must match the torch reference (log2-base)."""
    torch.manual_seed(0)
    q = torch.randn(batch_size, NUM_QO_HEADS, HEAD_DIM, device=DEVICE, dtype=dtype)
    kv, kv_indptr, kv_indices, kv_last_page_len, seq_lens = _make_paged_kv(
        batch_size, kv_len, page_size, NUM_KV_HEADS, HEAD_DIM, dtype, DEVICE
    )
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)

    workspace = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device=DEVICE)
    cd = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
        workspace, kv_layout="NHD", backend="cute-dsl"
    )
    cd.plan(
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        NUM_QO_HEADS,
        NUM_KV_HEADS,
        HEAD_DIM,
        page_size,
        q_data_type=dtype,
        kv_data_type=dtype,
        sm_scale=sm_scale,
    )
    out, lse = cd.run(q, kv, return_lse=True)

    k_cache, v_cache = kv.unbind(dim=1)
    lse_ref = _lse_reference_paged(
        q, k_cache, v_cache, kv_indptr, kv_indices, kv_last_page_len, sm_scale
    )
    torch.testing.assert_close(lse, lse_ref, rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_cute_dsl_decode_paged_wrapper_lse_both_reductions(dtype):
    """All three reduction modes must write the same LSE."""
    batch_size, page_size = 4, 16
    # Pick a kv_len that lands in "atomic" mode for auto by default, then
    # also force "kernel" / "none" reduction in separate plans.
    kv_len = 1024
    torch.manual_seed(0)
    q = torch.randn(batch_size, NUM_QO_HEADS, HEAD_DIM, device=DEVICE, dtype=dtype)
    kv, kv_indptr, kv_indices, kv_last_page_len, seq_lens = _make_paged_kv(
        batch_size, kv_len, page_size, NUM_KV_HEADS, HEAD_DIM, dtype, DEVICE
    )
    k_cache, v_cache = kv.unbind(dim=1)
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)
    lse_ref = _lse_reference_paged(
        q, k_cache, v_cache, kv_indptr, kv_indices, kv_last_page_len, sm_scale
    )

    for reduction in ("kernel", "atomic", "none"):
        wrapper = BatchDecodePagedCuteDSLWrapper(
            torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=DEVICE),
        )
        plan_kwargs = dict(
            num_qo_heads=NUM_QO_HEADS,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            page_size=page_size,
            q_data_type=dtype,
            sm_scale=sm_scale,
            reduction=reduction,
        )
        if reduction == "none":
            # "none" only supports kv_splits == 1.
            plan_kwargs["kv_splits"] = 1
        wrapper.plan(
            kv_indptr,
            kv_indices,
            seq_lens,
            **plan_kwargs,
        )
        lse_buf = torch.empty(
            batch_size, 1, NUM_QO_HEADS, dtype=torch.float32, device=DEVICE
        )
        wrapper.run(q, k_cache, v_cache, lse=lse_buf)
        # squeeze q_len_per_req=1 axis to compare against (batch, h_q) ref
        torch.testing.assert_close(
            lse_buf.squeeze(1),
            lse_ref,
            rtol=5e-3,
            atol=5e-3,
            msg=f"reduction={reduction}",
        )


@pytest.mark.parametrize("batch_size", [1, 4])
@pytest.mark.parametrize("kv_len", [129, 1024])
@pytest.mark.parametrize("page_size", [16])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_cute_dsl_decode_paged_wrapper_reduction_none(
    batch_size, kv_len, page_size, dtype
):
    """`reduction="none"` (no flash-decoding split-K): direct write to o_bshd,
    no reduction kernel / workspace. Output must match the standard reference."""
    torch.manual_seed(0)
    q = torch.randn(batch_size, NUM_QO_HEADS, HEAD_DIM, device=DEVICE, dtype=dtype)
    kv, kv_indptr, kv_indices, kv_last_page_len, seq_lens = _make_paged_kv(
        batch_size, kv_len, page_size, NUM_KV_HEADS, HEAD_DIM, dtype, DEVICE
    )
    k_cache, v_cache = kv.unbind(dim=1)
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)

    wrapper = BatchDecodePagedCuteDSLWrapper(
        torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=DEVICE),
    )
    wrapper.plan(
        kv_indptr,
        kv_indices,
        seq_lens,
        num_qo_heads=NUM_QO_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        page_size=page_size,
        q_data_type=dtype,
        sm_scale=sm_scale,
        reduction="none",
        kv_splits=1,
    )
    out = wrapper.run(q, k_cache, v_cache)
    ref = _decode_reference_paged(
        q, k_cache, v_cache, kv_indptr, kv_indices, kv_last_page_len, sm_scale
    )
    torch.testing.assert_close(
        out.reshape(batch_size, NUM_QO_HEADS, HEAD_DIM),
        ref,
        rtol=5e-3,
        atol=5e-3,
    )


def test_cute_dsl_decode_paged_wrapper_reduction_none_rejects_split():
    """`reduction="none"` requires `kv_splits == 1`."""
    batch_size, page_size, kv_len = 4, 16, 1024
    dtype = torch.bfloat16
    kv, kv_indptr, kv_indices, kv_last_page_len, seq_lens = _make_paged_kv(
        batch_size, kv_len, page_size, NUM_KV_HEADS, HEAD_DIM, dtype, DEVICE
    )
    wrapper = BatchDecodePagedCuteDSLWrapper(
        torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=DEVICE),
    )
    with pytest.raises(ValueError, match="kv_splits == 1"):
        wrapper.plan(
            kv_indptr,
            kv_indices,
            seq_lens,
            num_qo_heads=NUM_QO_HEADS,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            page_size=page_size,
            q_data_type=dtype,
            reduction="none",
            kv_splits=4,
        )


# ---------------------------------------------------------------------------
# 5. float_workspace_buffer reuse / sizing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_cute_dsl_decode_paged_wrapper_reuses_workspace(dtype):
    """Workspace tensors come from `float_workspace_buffer`, not fresh allocs.
    A second run() with different inputs must still produce correct output —
    confirms m_bsh is re-`-inf`-initialized each call (a missed re-init would
    corrupt the second run's softmax)."""
    batch_size, page_size, kv_len = 8, 16, 1024
    torch.manual_seed(0)
    q1 = torch.randn(batch_size, NUM_QO_HEADS, HEAD_DIM, device=DEVICE, dtype=dtype)
    q2 = torch.randn(batch_size, NUM_QO_HEADS, HEAD_DIM, device=DEVICE, dtype=dtype)
    kv, kv_indptr, kv_indices, kv_last_page_len, seq_lens = _make_paged_kv(
        batch_size, kv_len, page_size, NUM_KV_HEADS, HEAD_DIM, dtype, DEVICE
    )
    k_cache, v_cache = kv.unbind(dim=1)
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)

    wrapper = BatchDecodePagedCuteDSLWrapper(
        torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=DEVICE),
    )
    wrapper.plan(
        kv_indptr,
        kv_indices,
        seq_lens,
        num_qo_heads=NUM_QO_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        page_size=page_size,
        q_data_type=dtype,
        sm_scale=sm_scale,
        reduction="kernel",
    )
    out1 = wrapper.run(q1, k_cache, v_cache)
    out2 = wrapper.run(q2, k_cache, v_cache)

    ref1 = _decode_reference_paged(
        q1, k_cache, v_cache, kv_indptr, kv_indices, kv_last_page_len, sm_scale
    )
    ref2 = _decode_reference_paged(
        q2, k_cache, v_cache, kv_indptr, kv_indices, kv_last_page_len, sm_scale
    )
    torch.testing.assert_close(
        out1.reshape(batch_size, NUM_QO_HEADS, HEAD_DIM),
        ref1,
        rtol=5e-3,
        atol=5e-3,
    )
    torch.testing.assert_close(
        out2.reshape(batch_size, NUM_QO_HEADS, HEAD_DIM),
        ref2,
        rtol=5e-3,
        atol=5e-3,
    )


def test_cute_dsl_decode_paged_wrapper_workspace_too_small():
    """plan() with kernel-reduction must reject undersized float_workspace_buffer."""
    batch_size, page_size, kv_len = 4, 16, 2048
    dtype = torch.bfloat16
    kv, kv_indptr, kv_indices, kv_last_page_len, seq_lens = _make_paged_kv(
        batch_size, kv_len, page_size, NUM_KV_HEADS, HEAD_DIM, dtype, DEVICE
    )
    wrapper = BatchDecodePagedCuteDSLWrapper(
        torch.empty(1024, dtype=torch.uint8, device=DEVICE),  # 1 KiB — way too small
    )
    with pytest.raises(RuntimeError, match="exceeds provided workspace"):
        wrapper.plan(
            kv_indptr,
            kv_indices,
            seq_lens,
            num_qo_heads=NUM_QO_HEADS,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            page_size=page_size,
            q_data_type=dtype,
            reduction="kernel",
            kv_splits=8,
        )


def test_cute_dsl_decode_paged_wrapper_workspace_unused_for_none():
    """`reduction="none"` (and atomic) don't need workspace — a 1-byte buffer
    must be accepted."""
    batch_size, page_size, kv_len = 4, 16, 1024
    dtype = torch.bfloat16
    torch.manual_seed(0)
    q = torch.randn(batch_size, NUM_QO_HEADS, HEAD_DIM, device=DEVICE, dtype=dtype)
    kv, kv_indptr, kv_indices, kv_last_page_len, seq_lens = _make_paged_kv(
        batch_size, kv_len, page_size, NUM_KV_HEADS, HEAD_DIM, dtype, DEVICE
    )
    k_cache, v_cache = kv.unbind(dim=1)
    wrapper = BatchDecodePagedCuteDSLWrapper(
        torch.empty(1, dtype=torch.uint8, device=DEVICE),
    )
    wrapper.plan(
        kv_indptr,
        kv_indices,
        seq_lens,
        num_qo_heads=NUM_QO_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        page_size=page_size,
        q_data_type=dtype,
        reduction="none",
        kv_splits=1,
    )
    # No exception expected; just verify output runs.
    wrapper.run(q, k_cache, v_cache)


@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_cute_dsl_decode_paged_wrapper_reduction_none_sinks(dtype):
    """`reduction="none"` must apply sinks against the final colmax without LSE."""
    batch_size, page_size, kv_len = 4, 16, 1024
    torch.manual_seed(0)
    q = torch.randn(batch_size, NUM_QO_HEADS, HEAD_DIM, device=DEVICE, dtype=dtype)
    kv, kv_indptr, kv_indices, kv_last_page_len, seq_lens = _make_paged_kv(
        batch_size, kv_len, page_size, NUM_KV_HEADS, HEAD_DIM, dtype, DEVICE
    )
    k_cache, v_cache = kv.unbind(dim=1)
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)
    sinks = torch.randn(NUM_QO_HEADS, device=DEVICE, dtype=torch.float32)

    wrapper = BatchDecodePagedCuteDSLWrapper(
        torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=DEVICE),
    )
    wrapper.plan(
        kv_indptr,
        kv_indices,
        seq_lens,
        num_qo_heads=NUM_QO_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        page_size=page_size,
        q_data_type=dtype,
        sm_scale=sm_scale,
        reduction="none",
        kv_splits=1,
    )
    out = wrapper.run(q, k_cache, v_cache, sinks=sinks)
    ref = _decode_reference_paged(
        q,
        k_cache,
        v_cache,
        kv_indptr,
        kv_indices,
        kv_last_page_len,
        sm_scale,
        sinks=sinks,
    )
    torch.testing.assert_close(
        out.reshape(batch_size, NUM_QO_HEADS, HEAD_DIM), ref, rtol=5e-3, atol=5e-3
    )


@pytest.mark.parametrize("reduction", ["kernel", "none"])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_cute_dsl_decode_paged_wrapper_lse_padded_head_group(reduction, dtype):
    """6 query heads per KV head pad to an 8-row head tile; padded lanes must not
    store LSE into the next KV head's rows."""
    num_qo_heads, num_kv_heads = 24, 4
    batch_size, page_size, kv_len = 4, 16, 1024
    torch.manual_seed(0)
    q = torch.randn(batch_size, num_qo_heads, HEAD_DIM, device=DEVICE, dtype=dtype)
    kv, kv_indptr, kv_indices, kv_last_page_len, seq_lens = _make_paged_kv(
        batch_size, kv_len, page_size, num_kv_heads, HEAD_DIM, dtype, DEVICE
    )
    k_cache, v_cache = kv.unbind(dim=1)
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)
    lse_ref = _lse_reference_paged(
        q, k_cache, v_cache, kv_indptr, kv_indices, kv_last_page_len, sm_scale
    )

    wrapper = BatchDecodePagedCuteDSLWrapper(
        torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=DEVICE),
    )
    wrapper.plan(
        kv_indptr,
        kv_indices,
        seq_lens,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=HEAD_DIM,
        page_size=page_size,
        q_data_type=dtype,
        sm_scale=sm_scale,
        reduction=reduction,
        kv_splits=1,
    )
    lse = torch.empty(batch_size, 1, num_qo_heads, dtype=torch.float32, device=DEVICE)
    wrapper.run(q, k_cache, v_cache, lse=lse)
    torch.testing.assert_close(lse.squeeze(1), lse_ref, rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_cute_dsl_decode_ragged_reduction_none_sinks_lse_padded_head_group(dtype):
    """Ragged `reduction="none"`: sinks without LSE, and LSE for a padded head group."""
    num_qo_heads, num_kv_heads = 24, 4
    batch_size, kv_len = 4, 1024
    torch.manual_seed(0)
    q = torch.randn(batch_size, 1, num_qo_heads, HEAD_DIM, device=DEVICE, dtype=dtype)
    k = torch.randn(
        batch_size, kv_len, num_kv_heads, HEAD_DIM, device=DEVICE, dtype=dtype
    )
    v = torch.randn_like(k)
    sinks = torch.randn(num_qo_heads, device=DEVICE, dtype=torch.float32)
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)

    wrapper = BatchDecodeCuteDSLWrapper(
        torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=DEVICE),
    )
    wrapper.plan(
        batch_size=batch_size,
        max_kv_len=kv_len,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=HEAD_DIM,
        q_data_type=dtype,
        sm_scale=sm_scale,
        reduction="none",
        kv_splits=1,
    )
    out = wrapper.run(q, k, v, sinks=sinks)
    ref = _decode_reference_contiguous(q, k, v, sm_scale, sinks=sinks)
    torch.testing.assert_close(out, ref, rtol=5e-3, atol=5e-3)

    lse = torch.empty(batch_size, 1, num_qo_heads, dtype=torch.float32, device=DEVICE)
    wrapper.run(q, k, v, lse=lse)
    keys = k.repeat_interleave(num_qo_heads // num_kv_heads, dim=2).float()
    logits = torch.einsum("bqhd,bnhd->bqhn", q.float(), keys) * sm_scale
    lse_ref = torch.logsumexp(logits, dim=-1) * math.log2(math.e)
    torch.testing.assert_close(lse, lse_ref, rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("reduction", ["kernel", "none"])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_cute_dsl_decode_paged_wrapper_multi_token_long_context(reduction, dtype):
    """Multi-token decode with one KV split runs 16+ sequence iterations per CTA.

    The page table ring must hold every tile the V loader may still read when the
    K loader prefetches the next one; a short ring makes V of tile s read the pages
    of tile s + pt_stages. The race is intermittent, so repeat the launch.
    """
    num_qo_heads, num_kv_heads = 32, 8
    batch_size, page_size, kv_len, q_len = 128, 64, 2048, 4
    torch.manual_seed(0)
    kv, kv_indptr, kv_indices, kv_last_page_len, seq_lens = _make_paged_kv(
        batch_size, kv_len, page_size, num_kv_heads, HEAD_DIM, dtype, DEVICE
    )
    k_cache, v_cache = kv.unbind(dim=1)
    q = torch.randn(
        batch_size * q_len, num_qo_heads, HEAD_DIM, device=DEVICE, dtype=dtype
    )
    sm_scale = 1.0 / math.sqrt(HEAD_DIM)

    # Causal reference: query token t attends to the first kv_len - (q_len - 1 - t) keys.
    group = num_qo_heads // num_kv_heads
    keys = k_cache.reshape(batch_size, kv_len, num_kv_heads, HEAD_DIM)
    values = v_cache.reshape(batch_size, kv_len, num_kv_heads, HEAD_DIM)
    keys = keys.repeat_interleave(group, dim=2).float()
    values = values.repeat_interleave(group, dim=2).float()
    q_ref = q.view(batch_size, q_len, num_qo_heads, HEAD_DIM).float()
    logits = torch.einsum("bthd,bnhd->bhtn", q_ref, keys) * sm_scale
    visible = kv_len - (q_len - 1 - torch.arange(q_len, device=DEVICE))
    mask = torch.arange(kv_len, device=DEVICE)[None, :] < visible[:, None]
    logits = logits.masked_fill(~mask, float("-inf"))
    ref = torch.einsum("bhtn,bnhd->bthd", torch.softmax(logits, dim=-1), values)
    ref = ref.reshape(batch_size * q_len, num_qo_heads, HEAD_DIM).to(dtype)

    wrapper = BatchDecodePagedCuteDSLWrapper(
        torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=DEVICE),
    )
    wrapper.plan(
        kv_indptr,
        kv_indices,
        seq_lens,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=HEAD_DIM,
        page_size=page_size,
        q_data_type=dtype,
        sm_scale=sm_scale,
        reduction=reduction,
        kv_splits=1,
        q_len_per_req=q_len,
        max_kv_len=kv_len,
    )
    for _ in range(10):
        out = wrapper.run(q, k_cache, v_cache)
        torch.testing.assert_close(out, ref, rtol=5e-3, atol=5e-3)


def test_batch_invariant_cute_f32_rcp_signed_ftz_boundaries():
    """Check reciprocal FTZ semantics; requires Blackwell CUDA and CuTe DSL.

    Inherits this module's SM100a-compatible GPU and compiler guards.
    """
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from flashinfer.batch_invariant.fp_interface.cute import CuteF32

    cuda = pytest.importorskip("cuda.bindings.driver")

    @cute.kernel
    def reciprocal_kernel(source: cute.Tensor, destination: cute.Tensor):
        thread_index, _, _ = cute.arch.thread_idx()
        if thread_index < cute.size(source):
            destination[thread_index] = CuteF32.rcp(source[thread_index])

    @cute.jit
    def launch_reciprocal(
        source: cute.Tensor, destination: cute.Tensor, stream: cuda.CUstream
    ):
        reciprocal_kernel(source, destination).launch(
            grid=(1, 1, 1), block=(32, 1, 1), stream=stream
        )

    smallest_subnormal = 2.0**-149
    smallest_normal = 2.0**-126
    largest_subnormal = smallest_normal - smallest_subnormal
    source_values = torch.tensor(
        [
            0.0,
            -0.0,
            float("inf"),
            -float("inf"),
            smallest_subnormal,
            -smallest_subnormal,
            largest_subnormal,
            -largest_subnormal,
            2.0**127,
            -(2.0**127),
            smallest_normal,
            -smallest_normal,
            2.0**126,
            -(2.0**126),
            3.0,
            -3.0,
            0.5,
            -0.5,
            2.0,
            -2.0,
        ],
        dtype=torch.float32,
        device="cpu",
    )
    source_device = source_values.to(DEVICE)
    destination_device = torch.full_like(source_device, float("nan"))
    source_cute = from_dlpack(source_device, assumed_align=16)
    destination_cute = from_dlpack(destination_device, assumed_align=16)
    stream = cuda.CUstream(torch.cuda.current_stream(DEVICE).cuda_stream)
    compiled = cute.compile(
        launch_reciprocal, source_cute, destination_cute, stream
    )
    compiled(source_cute, destination_cute, stream)
    actual = destination_device.cpu()

    expected_special = torch.tensor(
        [
            float("inf"),
            -float("inf"),
            0.0,
            -0.0,
            float("inf"),
            -float("inf"),
            float("inf"),
            -float("inf"),
            0.0,
            -0.0,
        ],
        dtype=torch.float32,
        device="cpu",
    )
    assert torch.equal(
        actual[:10].view(torch.int32), expected_special.view(torch.int32)
    )
    torch.testing.assert_close(
        actual[10:], source_values[10:].reciprocal(), rtol=2.0**-22, atol=0
    )

