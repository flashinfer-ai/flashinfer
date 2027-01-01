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
"""

import contextlib
import functools
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import flashinfer
import flashinfer.prefill as prefill_mod
import flashinfer.trace_apply as ta
from flashinfer.prefill import (
    MaskMode,
    TensorLayout,
    _normalize_fa3_fp8_scale,
    get_batch_prefill_module,
)
from flashinfer.trace.templates.attention import gqa_ragged_prefill_trace

pytestmark = pytest.mark.cpu_only


def test_fa3_fp8_scale_normalization_and_boundaries(monkeypatch):
    """CPU-safe unit checks for scale normalization, FP32 range, aliasing, and boundaries."""
    cpu = torch.device("cpu")

    with pytest.raises(ValueError, match="positive head count"):
        _normalize_fa3_fp8_scale(1.0, 0, cpu, "q_scale")
    with pytest.raises(TypeError, match="not bool"):
        _normalize_fa3_fp8_scale(True, 4, cpu, "q_scale")
    with pytest.raises(TypeError, match="q_scale must not be a bool tensor"):
        _normalize_fa3_fp8_scale(torch.tensor(True), 4, cpu, "q_scale")
    with pytest.raises(TypeError, match="k_scale must not be a bool tensor"):
        _normalize_fa3_fp8_scale(torch.ones(4, dtype=torch.bool), 4, cpu, "k_scale")
    with pytest.raises(TypeError, match="None, a real number or a tensor"):
        _normalize_fa3_fp8_scale("2.5", 4, cpu, "q_scale")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite and positive"):
        _normalize_fa3_fp8_scale(0.0, 4, cpu, "q_scale")
    with pytest.raises(ValueError, match="finite and positive"):
        _normalize_fa3_fp8_scale(-1.0, 4, cpu, "q_scale")
    with pytest.raises(ValueError, match="finite and positive"):
        _normalize_fa3_fp8_scale(float("nan"), 4, cpu, "k_scale")
    with pytest.raises(ValueError, match="finite and positive"):
        _normalize_fa3_fp8_scale(1e-50, 4, cpu, "q_scale")
    with pytest.raises(ValueError, match="finite and positive"):
        _normalize_fa3_fp8_scale(1e-40, 4, cpu, "q_scale")
    with pytest.raises(ValueError, match="finite and positive"):
        _normalize_fa3_fp8_scale(1e-50, 4, cpu, "k_scale")
    with pytest.raises(ValueError, match="finite and positive"):
        _normalize_fa3_fp8_scale(1e40, 4, cpu, "q_scale")
    with pytest.raises(ValueError, match="finite and positive"):
        _normalize_fa3_fp8_scale(10**400, 4, cpu, "q_scale")
    with pytest.raises(ValueError, match="finite and positive"):
        _normalize_fa3_fp8_scale(1e40, 4, cpu, "k_scale")
    with pytest.raises(ValueError, match="must be finite"):
        _normalize_fa3_fp8_scale(float("inf"), 4, cpu, "v_scale")
    with pytest.raises(ValueError, match="must be finite"):
        _normalize_fa3_fp8_scale(1e40, 4, cpu, "v_scale")
    with pytest.raises(ValueError, match="must be finite"):
        _normalize_fa3_fp8_scale(-1e40, 4, cpu, "v_scale")
    with pytest.raises(ValueError, match="must be finite"):
        _normalize_fa3_fp8_scale(-(10**400), 4, cpu, "v_scale")
    with pytest.raises(ValueError, match="underflows to 0.0 in float32"):
        _normalize_fa3_fp8_scale(1e-50, 4, cpu, "v_scale")
    with pytest.raises(ValueError, match="underflows to 0.0 in float32"):
        _normalize_fa3_fp8_scale(1e-40, 4, cpu, "v_scale")
    with pytest.raises(ValueError, match="underflows to 0.0 in float32"):
        _normalize_fa3_fp8_scale(-1e-50, 4, cpu, "v_scale")
    with pytest.raises(ValueError, match="underflows to 0.0 in float32"):
        _normalize_fa3_fp8_scale(-1e-40, 4, cpu, "v_scale")
    with pytest.raises(TypeError, match="dense real tensor"):
        _normalize_fa3_fp8_scale(
            torch.ones(4, dtype=torch.complex64), 4, cpu, "q_scale"
        )
    sparse_scale = torch.sparse_coo_tensor(
        torch.tensor([[0]]), torch.tensor([1.5]), (4,), check_invariants=True
    )
    with pytest.raises(TypeError, match="dense real tensor"):
        _normalize_fa3_fp8_scale(sparse_scale, 4, cpu, "k_scale")
    with pytest.raises(ValueError, match="length 4"):
        _normalize_fa3_fp8_scale(torch.empty(0), 4, cpu, "q_scale")
    with pytest.raises(ValueError, match="length 4"):
        _normalize_fa3_fp8_scale(torch.ones(3), 4, cpu, "k_scale")
    with pytest.raises(ValueError, match="length 4"):
        _normalize_fa3_fp8_scale(torch.ones((2, 2)), 4, cpu, "v_scale")

    # Zero V scale preserved without truthiness drop; finite FP32 scalars accepted.
    t_zero, s_zero = _normalize_fa3_fp8_scale(0.0, 4, cpu, "v_scale")
    assert t_zero is None and s_zero == 0.0
    t_small, s_small = _normalize_fa3_fp8_scale(1e-30, 4, cpu, "q_scale")
    assert t_small is None and s_small == 1e-30
    t_neg_v, s_neg_v = _normalize_fa3_fp8_scale(-1.5, 4, cpu, "v_scale")
    assert t_neg_v is None and s_neg_v == -1.5
    t_np, s_np = _normalize_fa3_fp8_scale(np.float32(1.5), 4, cpu, "q_scale")
    assert t_np is None and type(s_np) is float and s_np == 1.5

    # Singleton expansion (0D, 2D singleton, and single-head).
    t_1elem, s_1elem = _normalize_fa3_fp8_scale(torch.tensor(1.5), 4, cpu, "v_scale")
    assert t_1elem is not None
    assert t_1elem.shape == (4,)
    assert t_1elem.dtype == torch.float32
    assert t_1elem.is_contiguous()
    torch.testing.assert_close(t_1elem, torch.full((4,), 1.5))
    assert s_1elem == 1.0

    t_2d_single, _ = _normalize_fa3_fp8_scale(torch.tensor([[2.25]]), 1, cpu, "q_scale")
    assert t_2d_single is not None and t_2d_single.shape == (1,)
    torch.testing.assert_close(t_2d_single, torch.tensor([2.25]))

    # Lazy negative view must be resolved in storage before native pointer read.
    neg_view = torch._neg_view(torch.ones(4, dtype=torch.float32))
    assert neg_view.is_neg()
    t_neg, _ = _normalize_fa3_fp8_scale(neg_view, 4, cpu, "q_scale")
    assert t_neg is not None and not t_neg.is_neg()
    torch.testing.assert_close(t_neg, torch.full((4,), -1.0))

    # Scale aliasing a writable buffer (including DLPack offset view) must be cloned.
    lse_buf = torch.full((6, 4), 1.75, dtype=torch.float32)
    aliased_scale = lse_buf[0]
    t_safe, _ = _normalize_fa3_fp8_scale(
        aliased_scale, 4, cpu, "k_scale", writes=(lse_buf,)
    )
    assert t_safe is not None
    assert t_safe.untyped_storage().data_ptr() != lse_buf.untyped_storage().data_ptr()
    torch.testing.assert_close(t_safe, torch.full((4,), 1.75))

    dlpack_alias = torch.from_dlpack(lse_buf[1])
    t_dlpack_safe, _ = _normalize_fa3_fp8_scale(
        dlpack_alias, 4, cpu, "k_scale", writes=(lse_buf,)
    )
    assert t_dlpack_safe is not None
    assert t_dlpack_safe.data_ptr() != dlpack_alias.data_ptr()
    torch.testing.assert_close(t_dlpack_safe, torch.full((4,), 1.75))

    # Wire the real get_batch_prefill_module FA3 ragged_run closure to a native FFI spy.
    ffi_calls: list[tuple] = []
    stub_native = SimpleNamespace(
        plan=lambda *a, **kw: [0],
        ragged_run=lambda *a: ffi_calls.append(a),
        paged_run=lambda *a: None,
    )
    monkeypatch.setattr(
        prefill_mod, "get_batch_prefill_uri", lambda *a, **kw: "test_fa3_fp8_unit_spy"
    )
    monkeypatch.setattr(
        prefill_mod,
        "gen_batch_prefill_module",
        lambda *a, **kw: SimpleNamespace(build_and_load=lambda: stub_native),
    )
    stub_module = get_batch_prefill_module.__wrapped__("fa3")

    wrapper = object.__new__(flashinfer.BatchPrefillWithRaggedKVCacheWrapper)
    wrapper._batch_invariant = None
    wrapper._backend = "fa3"
    wrapper._kv_layout = "NHD"
    wrapper._cached_q_data_type = torch.float8_e4m3fn
    wrapper._cached_kv_data_type = torch.float8_e4m3fn
    wrapper._cached_o_data_type = torch.bfloat16
    wrapper._qo_indptr_last = 6
    wrapper._window_left = -1
    wrapper._logits_soft_cap = None
    wrapper._sm_scale = None
    wrapper._rope_scale = None
    wrapper._rope_theta = None
    wrapper._use_token_head_sf = False
    wrapper._custom_mask_buf = None
    wrapper._mask_indptr_buf = None
    wrapper._variant_owns_mask = False
    wrapper._causal = True
    wrapper._float_workspace_buffer = torch.empty(16, dtype=torch.uint8)
    wrapper._int_workspace_buffer = torch.empty(16, dtype=torch.uint8)
    wrapper._plan_info = [0]
    wrapper._qo_indptr_buf = torch.tensor([0, 6], dtype=torch.int32)
    wrapper._kv_indptr_buf = torch.tensor([0, 10], dtype=torch.int32)
    wrapper._jit_module = None
    wrapper._prefix_len_ptr = None
    wrapper._token_pos_in_items_ptr = None
    wrapper._max_item_len_ptr = None
    wrapper._token_pos_in_items_len = 0
    wrapper.device = cpu
    wrapper._cached_module = stub_module

    num_qo_heads, num_kv_heads, head_dim = 8, 4, 128
    q = torch.zeros((6, num_qo_heads, head_dim), dtype=torch.float8_e4m3fn)
    k = torch.zeros((10, num_kv_heads, head_dim), dtype=torch.float8_e4m3fn)
    v = torch.zeros((10, num_kv_heads, head_dim), dtype=torch.float8_e4m3fn)
    k_scale = torch.linspace(0.5, 2.0, num_kv_heads, dtype=torch.float16)

    # Mixed positional placeholder + keyword scales (q_scale=1.25, v_scale=0.0, unused lse dropped).
    wrapper.run(
        q,
        k,
        v,
        None,
        k_scale,
        q_scale=1.25,
        v_scale=0.0,
        lse=torch.empty(1),
        return_lse=False,
    )
    assert len(ffi_calls) == 1
    assert len(ffi_calls[0]) == 21
    assert ffi_calls[0][9] is None
    sq_t, sk_t, sv_t, sm_s, sq_s, sk_s, sv_s = ffi_calls[0][-7:]
    assert sq_t is None and sq_s == 1.25
    assert sk_t is not None and sk_t.dtype == torch.float32 and sk_s == 1.0
    torch.testing.assert_close(sk_t, k_scale.float())
    assert sv_t is None and sv_s == 0.0
    assert math.isclose(sm_s, 1.0 / math.sqrt(head_dim), rel_tol=1e-6)

    # NumPy scalar + singleton tensor scale forwarding through wrapper.
    wrapper.run(q, k, v, q_scale=np.float32(1.5), v_scale=torch.tensor(0.75))
    assert len(ffi_calls) == 2
    assert len(ffi_calls[1]) == 21
    sq_t2, sk_t2, sv_t2, _, sq_s2, sk_s2, sv_s2 = ffi_calls[1][-7:]
    assert sq_t2 is None and type(sq_s2) is float and sq_s2 == 1.5
    assert sk_t2 is None and sk_s2 == 1.0
    assert sv_t2 is not None and sv_t2.dtype == torch.float32 and sv_s2 == 1.0
    torch.testing.assert_close(sv_t2, torch.full((num_kv_heads,), 0.75))

    # return_lse=True forwards validated lse and clones scale aliasing lse.
    valid_lse = torch.full((6, num_qo_heads), 1.25, dtype=torch.float32)
    aliased_q_scale = valid_lse[0]
    wrapper.run(q, k, v, q_scale=aliased_q_scale, lse=valid_lse, return_lse=True)
    assert len(ffi_calls) == 3
    assert ffi_calls[2][9] is valid_lse
    assert ffi_calls[2][-7] is not None
    assert (
        ffi_calls[2][-7].untyped_storage().data_ptr()
        != valid_lse.untyped_storage().data_ptr()
    )

    # Direct ragged_run with scale_q omitted and scale_k=0.5 (the core regression).
    out_direct = torch.empty((6, num_qo_heads, head_dim), dtype=torch.bfloat16)
    stub_module.ragged_run(
        wrapper._float_workspace_buffer,
        wrapper._int_workspace_buffer,
        wrapper._plan_info,
        q,
        k,
        v,
        wrapper._qo_indptr_buf,
        wrapper._kv_indptr_buf,
        out_direct,
        None,
        MaskMode.CAUSAL.value,
        TensorLayout.NHD.value,
        -1,
        False,
        None,
        None,
        None,
        None,
        None,
        None,
        0.0,
        1.0 / math.sqrt(head_dim),
        1.0,
        1e4,
        0,
        None,
        None,
        scale_k=0.5,
    )
    assert len(ffi_calls) == 4
    assert len(ffi_calls[3]) == 21
    assert ffi_calls[3][-7:-4] == (None, None, None)
    assert ffi_calls[3][-3:] == (1.0, 0.5, 1.0)

    # Positive, negative, and NaN logits_soft_cap must fail closed at direct ragged_run boundary.
    with pytest.raises(NotImplementedError, match="does not support logits_soft_cap"):
        stub_module.ragged_run(
            wrapper._float_workspace_buffer,
            wrapper._int_workspace_buffer,
            wrapper._plan_info,
            q,
            k,
            v,
            wrapper._qo_indptr_buf,
            wrapper._kv_indptr_buf,
            out_direct,
            None,
            MaskMode.CAUSAL.value,
            TensorLayout.NHD.value,
            -1,
            False,
            None,
            None,
            None,
            None,
            None,
            None,
            2.0,
            1.0 / math.sqrt(head_dim),
            1.0,
            1e4,
            0,
            None,
            None,
        )
    for bad_cap in (-2.0, float("nan")):
        with pytest.raises(ValueError, match="finite and non-negative"):
            stub_module.ragged_run(
                wrapper._float_workspace_buffer,
                wrapper._int_workspace_buffer,
                wrapper._plan_info,
                q,
                k,
                v,
                wrapper._qo_indptr_buf,
                wrapper._kv_indptr_buf,
                out_direct,
                None,
                MaskMode.CAUSAL.value,
                TensorLayout.NHD.value,
                -1,
                False,
                None,
                None,
                None,
                None,
                None,
                None,
                bad_cap,
                1.0 / math.sqrt(head_dim),
                1.0,
                1e4,
                0,
                None,
                None,
            )

    # Unsupported kv_cache_sf fails closed before scale arithmetic.
    with pytest.raises(ValueError, match="does not support kv_cache_sf"):
        wrapper.run(
            q,
            k,
            v,
            q_scale=2.0,
            k_scale=3.0,
            v_scale=4.0,
            kv_cache_sf=(torch.ones(1), torch.ones(1)),
        )

    # HND layout and invalid layout fail closed at the FA3 FP8 module boundary.
    wrapper._kv_layout = "HND"
    k_hnd = torch.zeros((num_kv_heads, 10, head_dim), dtype=torch.float8_e4m3fn)
    v_hnd = torch.zeros((num_kv_heads, 10, head_dim), dtype=torch.float8_e4m3fn)
    with pytest.raises(NotImplementedError, match="requires NHD"):
        wrapper.run(q, k_hnd, v_hnd, q_scale=1.25)

    with pytest.raises(ValueError, match="Invalid KV layout"):
        stub_module.ragged_run(
            wrapper._float_workspace_buffer,
            wrapper._int_workspace_buffer,
            wrapper._plan_info,
            q,
            k,
            v,
            wrapper._qo_indptr_buf,
            wrapper._kv_indptr_buf,
            out_direct,
            None,
            MaskMode.CAUSAL.value,
            99,
            -1,
            False,
            None,
            None,
            None,
            None,
            None,
            None,
            0.0,
            1.0 / math.sqrt(head_dim),
            1.0,
            1e4,
            0,
            None,
            None,
        )


def test_fa3_fp8_ragged_plan_rejects_logits_soft_cap(monkeypatch):
    """plan() rejects positive logits_soft_cap for FA3 full-FP8 while keeping uncapped FP8 & BF16 soft-cap."""
    module_calls: list[tuple] = []
    stub_module = SimpleNamespace(plan=lambda *a, **kw: [0])

    def dummy_event(*a, **kw):
        return SimpleNamespace(
            record=lambda *ra, **rkw: None,
            synchronize=lambda: None,
            query=lambda: True,
        )

    real_empty = torch.empty

    def cpu_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", cpu_empty)
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", dummy_event)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **kw: None)
    monkeypatch.setattr(
        prefill_mod,
        "get_batch_prefill_module",
        lambda backend, *args: (module_calls.append((backend, args)), stub_module)[1],
    )
    monkeypatch.setattr(
        prefill_mod, "determine_attention_backend", lambda *a, **kw: "fa3"
    )
    monkeypatch.setattr(prefill_mod, "get_compute_capability", lambda device: (9, 0))

    ws = torch.empty(1024, dtype=torch.uint8)
    qo_indptr = torch.tensor([0, 6], dtype=torch.int32)
    kv_indptr = torch.tensor([0, 10], dtype=torch.int32)

    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(ws, "NHD", backend="fa3")
    with pytest.raises(NotImplementedError, match="does not support logits_soft_cap"):
        wrapper.plan(
            qo_indptr,
            kv_indptr,
            num_qo_heads=8,
            num_kv_heads=4,
            head_dim_qk=128,
            causal=True,
            logits_soft_cap=2.0,
            q_data_type=torch.float8_e4m3fn,
            kv_data_type=torch.float8_e4m3fn,
            o_data_type=torch.bfloat16,
        )
    for bad_cap in (-2.0, float("nan")):
        with pytest.raises(ValueError, match="finite and non-negative"):
            wrapper.plan(
                qo_indptr,
                kv_indptr,
                num_qo_heads=8,
                num_kv_heads=4,
                head_dim_qk=128,
                causal=True,
                logits_soft_cap=bad_cap,
                q_data_type=torch.float8_e4m3fn,
                kv_data_type=torch.float8_e4m3fn,
                o_data_type=torch.bfloat16,
            )
    assert len(module_calls) == 0

    # CUDA-graph mode: a rejected soft-cap plan must not commit _max_total_num_rows.
    wrapper_graph = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        ws,
        "NHD",
        use_cuda_graph=True,
        qo_indptr_buf=torch.zeros(2, dtype=torch.int32),
        kv_indptr_buf=torch.zeros(2, dtype=torch.int32),
        backend="fa3",
    )
    assert wrapper_graph._max_total_num_rows is None
    with pytest.raises(NotImplementedError, match="does not support logits_soft_cap"):
        wrapper_graph.plan(
            qo_indptr,
            kv_indptr,
            num_qo_heads=8,
            num_kv_heads=4,
            head_dim_qk=128,
            causal=True,
            logits_soft_cap=2.0,
            q_data_type=torch.float8_e4m3fn,
            kv_data_type=torch.float8_e4m3fn,
            o_data_type=torch.bfloat16,
        )
    assert wrapper_graph._max_total_num_rows is None
    assert len(module_calls) == 0

    # Auto backend resolving to FA3 on SM90a must also reject positive logits_soft_cap for FP8.
    wrapper_auto = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        ws, "NHD", backend="auto"
    )
    with pytest.raises(NotImplementedError, match="does not support logits_soft_cap"):
        wrapper_auto.plan(
            qo_indptr,
            kv_indptr,
            num_qo_heads=8,
            num_kv_heads=4,
            head_dim_qk=128,
            causal=True,
            logits_soft_cap=2.0,
            q_data_type=torch.float8_e4m3fn,
            kv_data_type=torch.float8_e4m3fn,
            o_data_type=torch.bfloat16,
        )
    assert len(module_calls) == 0

    # Uncapped FP8 (logits_soft_cap=0.0) and BF16 FA3 with positive logits_soft_cap remain allowed.
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        num_qo_heads=8,
        num_kv_heads=4,
        head_dim_qk=128,
        causal=True,
        logits_soft_cap=0.0,
        q_data_type=torch.float8_e4m3fn,
        kv_data_type=torch.float8_e4m3fn,
        o_data_type=torch.bfloat16,
    )
    assert len(module_calls) == 1
    assert module_calls[0][0] == "fa3"
    assert module_calls[0][1][8] is False

    wrapper.plan(
        qo_indptr,
        kv_indptr,
        num_qo_heads=8,
        num_kv_heads=4,
        head_dim_qk=128,
        causal=True,
        logits_soft_cap=2.0,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        o_data_type=torch.bfloat16,
    )
    assert len(module_calls) == 2
    assert module_calls[1][0] == "fa3"
    assert module_calls[1][1][8] is True


def test_trace_apply_falls_back_for_calibrated_ragged_prefill(monkeypatch):
    """Trace Apply must fall back to original ragged prefill when Q/K/V scales are passed."""
    api = "flashinfer.prefill.BatchPrefillWithRaggedKVCacheWrapper.run"
    cls = flashinfer.BatchPrefillWithRaggedKVCacheWrapper
    calls: list[str] = []

    @functools.wraps(cls.run)
    def cpu_original(self, q, k, v, *args, **kwargs):
        calls.append("original")
        return torch.zeros((q.shape[0], q.shape[1], v.shape[2]), dtype=torch.bfloat16)

    def replacement(**kwargs):
        calls.append("solution")
        q = kwargs["q"]
        v = kwargs["v"]
        return torch.ones((q.shape[0], q.shape[1], v.shape[2]), dtype=torch.bfloat16)

    def_name = gqa_ragged_prefill_trace.definition_name(
        {"num_qo_heads": 8, "num_kv_heads": 4, "head_dim": 128}
    )

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(cls, "run", cpu_original)
    try:
        assert ta.enable_apply({def_name: replacement})
        wrapper = object.__new__(cls)
        q = torch.zeros((6, 8, 128), dtype=torch.float8_e4m3fn)
        k = torch.zeros((10, 4, 128), dtype=torch.float8_e4m3fn)
        v = torch.zeros((10, 4, 128), dtype=torch.float8_e4m3fn)

        # Uncalibrated call still hits the registered Trace Apply replacement.
        out_uncal = wrapper.run(q, k, v)
        assert out_uncal[0, 0, 0].item() == 1.0

        # Keyword-calibrated calls must fall back to the native wrapper.
        out_kw_q = wrapper.run(q, k, v, q_scale=2.0)
        out_kw_k = wrapper.run(q, k, v, k_scale=0.5)
        out_kw_v = wrapper.run(q, k, v, v_scale=1.5)
        out_kw_o = wrapper.run(q, k, v, o_scale=2.0)
        assert out_kw_q[0, 0, 0].item() == 0.0
        assert out_kw_k[0, 0, 0].item() == 0.0
        assert out_kw_v[0, 0, 0].item() == 0.0
        assert out_kw_o[0, 0, 0].item() == 0.0

        # Legacy positional scale calls (leading or placeholder-prefixed) must fall back.
        out_pos = wrapper.run(q, k, v, torch.ones(8, dtype=torch.float32))
        out_pos_k = wrapper.run(q, k, v, None, torch.ones(4, dtype=torch.float32))
        assert out_pos[0, 0, 0].item() == 0.0
        assert out_pos_k[0, 0, 0].item() == 0.0

        assert calls == [
            "solution",
            "original",
            "original",
            "original",
            "original",
            "original",
            "original",
        ]
        api_stats = ta.stats().get(api, {})
        assert api_stats.get("hit", 0) == 1
        assert api_stats.get("fallback_calibration_scales", 0) == 6
    finally:
        ta.disable_apply()


def test_trace_apply_keeps_identity_default_scales_and_falls_back_on_override(
    monkeypatch,
):
    """APIs with non-None identity scale defaults (e.g. o_scale=1.0) still hit Trace Apply on defaults."""
    import flashinfer.decode as decode_mod
    from flashinfer.trace.templates.attention import trtllm_batch_decode_trace

    api = "flashinfer.decode.trtllm_batch_decode_with_kv_cache"
    calls: list[str] = []

    def cpu_original(*args, **kwargs):
        calls.append("original")
        return torch.zeros((2, 8, 128), dtype=torch.bfloat16)

    def replacement(**kwargs):
        calls.append("solution")
        return torch.ones((2, 8, 128), dtype=torch.bfloat16)

    def_name = trtllm_batch_decode_trace.definition_name(
        {
            "num_heads": 8,
            "num_kv_heads": 4,
            "head_dim": 128,
            "page_size": 16,
        }
    )

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(decode_mod, "trtllm_batch_decode_with_kv_cache", cpu_original)
    try:
        assert ta.enable_apply({def_name: replacement})
        q = torch.zeros((2, 8, 128), dtype=torch.bfloat16)
        kv_cache = torch.zeros((4, 2, 4, 16, 128), dtype=torch.bfloat16)
        ws = torch.empty(64, dtype=torch.uint8)
        block_tables = torch.zeros((2, 2), dtype=torch.int32)
        seq_lens = torch.tensor([16, 16], dtype=torch.int32)

        # Default o_scale=1.0 must still dispatch to the registered Trace Apply solution.
        out_default = decode_mod.trtllm_batch_decode_with_kv_cache(
            q, kv_cache, ws, block_tables, seq_lens, 32
        )
        assert out_default[0, 0, 0].item() == 1.0

        # Explicit non-default o_scale=2.0 must fall back to the original API.
        out_scaled = decode_mod.trtllm_batch_decode_with_kv_cache(
            q, kv_cache, ws, block_tables, seq_lens, 32, o_scale=2.0
        )
        assert out_scaled[0, 0, 0].item() == 0.0

        assert calls == ["solution", "original"]
        api_stats = ta.stats().get(api, {})
        assert api_stats.get("hit", 0) == 1
        assert api_stats.get("fallback_calibration_scales", 0) == 1
    finally:
        ta.disable_apply()
