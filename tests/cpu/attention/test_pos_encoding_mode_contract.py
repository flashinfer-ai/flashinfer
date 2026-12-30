# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Backends without positional encoding must reject non-NONE pos_encoding_mode."""

import pytest
import torch

import flashinfer.decode as fd
import flashinfer.prefill as fp

pytestmark = pytest.mark.cpu_only


class _PlanCommitReached(Exception):
    pass


class _ObservedPagedPrefillWrapper(fp.BatchPrefillWithPagedKVCacheWrapper):
    def __setattr__(self, name, value):
        if self.__dict__.get("observe_writes", False):
            raise _PlanCommitReached(name)
        super().__setattr__(name, value)


class _ObservedRaggedPrefillWrapper(fp.BatchPrefillWithRaggedKVCacheWrapper):
    def __setattr__(self, name, value):
        if self.__dict__.get("observe_writes", False):
            raise _PlanCommitReached(name)
        super().__setattr__(name, value)


class _ObservedDecodeWrapper(fd.BatchDecodeWithPagedKVCacheWrapper):
    def __setattr__(self, name, value):
        if self.__dict__.get("observe_writes", False):
            # _keep_route_on_failure restores saved route fields via setattr on
            # exception; allow identity-preserving no-op restores while still
            # failing on any actual state mutation.
            if name in self.__dict__ and self.__dict__[name] is value:
                return
            raise _PlanCommitReached(name)
        super().__setattr__(name, value)


def _make_paged_prefill_wrapper(
    backend, selected=None, *, captured=False, jit_module=None
):
    selected = backend if selected is None else selected
    w = _ObservedPagedPrefillWrapper.__new__(_ObservedPagedPrefillWrapper)
    w.__dict__.update(
        _float_workspace_buffer=torch.empty(1024, dtype=torch.uint8),
        _int_workspace_buffer=torch.empty(1024, dtype=torch.uint8),
        _batch_invariant=None,
        _requested_backend=backend,
        _backend=selected,
        _cuda_graph_backend=selected if captured else None,
        _jit_module=jit_module,
        _jit_use_token_head_sf=False,
        _use_cuda_graph=captured,
        _custom_mask_buf=None,
        _plan_info=object() if captured else None,
        _variant_owns_mask=False,
        _kv_layout="HND",
        device=torch.device("cpu"),
        _qo_indptr_buf=torch.tensor([0, 4], dtype=torch.int32),
        _head_dim_qk=64,
        _head_dim_vo=64,
        _max_total_num_rows=None,
        observe_writes=True,
    )
    return w


def _make_ragged_prefill_wrapper(
    backend, selected=None, *, captured=False, jit_module=None
):
    selected = backend if selected is None else selected
    w = _ObservedRaggedPrefillWrapper.__new__(_ObservedRaggedPrefillWrapper)
    w.__dict__.update(
        _float_workspace_buffer=torch.empty(1024, dtype=torch.uint8),
        _int_workspace_buffer=torch.empty(1024, dtype=torch.uint8),
        _batch_invariant=None,
        _requested_backend=backend,
        _backend=selected,
        _jit_module=jit_module,
        _jit_use_token_head_sf=False,
        _use_cuda_graph=captured,
        _custom_mask_buf=None,
        _plan_info=object() if captured else None,
        _kv_layout="NHD",
        device=torch.device("cpu"),
        _qo_indptr_buf=torch.tensor([0, 4], dtype=torch.int32),
        _kv_indptr_buf=torch.tensor([0, 4], dtype=torch.int32),
        _head_dim_qk=64,
        _head_dim_vo=64,
        _max_total_num_rows=None,
        observe_writes=True,
    )
    return w


def _make_decode_wrapper(
    backend,
    selected=None,
    *,
    use_tensor_cores=True,
    captured=False,
    jit_module=None,
):
    selected = backend if selected is None else selected
    w = _ObservedDecodeWrapper.__new__(_ObservedDecodeWrapper)
    w.__dict__.update(
        _float_workspace_buffer=torch.empty(1024, dtype=torch.uint8),
        _int_workspace_buffer=torch.empty(1024, dtype=torch.uint8),
        _pin_memory_int_workspace_buffer=torch.empty(1024, dtype=torch.uint8),
        _batch_invariant=None,
        _requested_backend=backend,
        _backend=selected,
        _jit_module=jit_module,
        _use_tensor_cores=use_tensor_cores or backend == "trtllm-gen",
        _use_cuda_graph=captured,
        _cudnn_auto=False,
        _auto_route=None,
        _auto_route_frozen=None,
        _use_xqa_mtp_decode=False,
        _xqa_mtp_decode_frozen=None,
        _cuda_graph_backend=selected
        if captured and selected in ("fa2", "fa3")
        else None,
        _kv_layout="HND",
        device=torch.device("cpu"),
        _qo_indptr_buf=torch.tensor([0, 1], dtype=torch.int32),
        _paged_kv_indptr_buf=torch.tensor([0, 1], dtype=torch.int32),
        _paged_kv_indices_buf=torch.tensor([0], dtype=torch.int32),
        _paged_kv_last_page_len_buf=torch.tensor([4], dtype=torch.int32),
        _kv_lens_buffer=torch.empty(16, dtype=torch.int32),
        _block_tables=None,
        _fixed_batch_size=1 if captured else 0,
        observe_writes=True,
    )
    return w


def _plan_paged_prefill(w, pos_encoding_mode):
    w.plan(
        torch.tensor([0, 4], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        num_qo_heads=8,
        num_kv_heads=8,
        head_dim_qk=64,
        page_size=16,
        causal=True,
        pos_encoding_mode=pos_encoding_mode,
        q_data_type=torch.float16,
    )


def _plan_ragged_prefill(w, pos_encoding_mode):
    w.plan(
        torch.tensor([0, 4], dtype=torch.int32),
        torch.tensor([0, 4], dtype=torch.int32),
        num_qo_heads=8,
        num_kv_heads=8,
        head_dim_qk=64,
        causal=True,
        pos_encoding_mode=pos_encoding_mode,
        q_data_type=torch.float16,
    )


def _plan_decode(w, pos_encoding_mode):
    w._plan_impl(
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        num_qo_heads=8,
        num_kv_heads=8,
        head_dim=64,
        page_size=16,
        pos_encoding_mode=pos_encoding_mode,
        q_data_type=torch.float16,
    )


@pytest.mark.parametrize("invalid_mode", ["INVALID", "__members__", "__class__"])
def test_check_pos_encoding_mode_rejects_non_enum_members(invalid_mode):
    from flashinfer.utils import _check_pos_encoding_mode_supported

    with pytest.raises(KeyError, match=invalid_mode):
        _check_pos_encoding_mode_supported("fa3", invalid_mode, "decode", ("fa3",))


@pytest.mark.parametrize("pos_encoding_mode", ["ALIBI", "ROPE_LLAMA"])
def test_single_prefill_fa3_rejects_pos_encoding_mode(monkeypatch, pos_encoding_mode):
    called = []
    monkeypatch.setattr(
        fp, "get_single_prefill_module", lambda *a, **k: called.append(a)
    )
    q = torch.empty((4, 8, 64), dtype=torch.float16)
    k = torch.empty((4, 8, 64), dtype=torch.float16)
    v = torch.empty((4, 8, 64), dtype=torch.float16)
    with pytest.raises(NotImplementedError, match=pos_encoding_mode):
        fp.single_prefill_with_kv_cache(
            q, k, v, pos_encoding_mode=pos_encoding_mode, backend="fa3"
        )
    assert called == []


def test_single_prefill_fa3_allows_none(monkeypatch):
    class _ReachedModuleLookup(Exception):
        pass

    def _boom(*args, **kwargs):
        raise _ReachedModuleLookup()

    monkeypatch.setattr(fp, "get_single_prefill_module", _boom)
    q = torch.empty((4, 8, 64), dtype=torch.float16)
    k = torch.empty((4, 8, 64), dtype=torch.float16)
    v = torch.empty((4, 8, 64), dtype=torch.float16)
    with pytest.raises(_ReachedModuleLookup):
        fp.single_prefill_with_kv_cache(
            q, k, v, pos_encoding_mode="NONE", backend="fa3"
        )


@pytest.mark.parametrize("backend", ["trtllm-gen", "fa3"])
@pytest.mark.parametrize("pos_encoding_mode", ["ALIBI", "ROPE_LLAMA"])
@pytest.mark.parametrize("captured", [False, True])
def test_paged_prefill_plan_rejects_pos_encoding_before_state_write(
    backend, pos_encoding_mode, captured
):
    w = _make_paged_prefill_wrapper(backend, captured=captured)
    before = w.__dict__.copy()
    with pytest.raises(NotImplementedError, match=pos_encoding_mode):
        _plan_paged_prefill(w, pos_encoding_mode)
    assert w.__dict__.keys() == before.keys()
    assert all(w.__dict__[k] is v for k, v in before.items())


@pytest.mark.parametrize("backend", ["trtllm-gen", "fa3"])
def test_paged_prefill_plan_invalid_pos_encoding_raises_key_error(backend):
    w = _make_paged_prefill_wrapper(backend)
    with pytest.raises(KeyError, match="INVALID"):
        _plan_paged_prefill(w, "INVALID")


@pytest.mark.parametrize("backend", ["trtllm-gen", "fa3"])
def test_paged_prefill_plan_allows_none(backend):
    w = _make_paged_prefill_wrapper(backend)
    with pytest.raises(_PlanCommitReached):
        _plan_paged_prefill(w, "NONE")


def test_paged_prefill_auto_replan_from_fa3_allows_alibi(monkeypatch):
    w = _make_paged_prefill_wrapper("auto", selected="fa3", captured=False)
    monkeypatch.setattr(fp, "determine_attention_backend", lambda *a, **k: "fa2")
    monkeypatch.setattr(fp, "_blackwell_paged_auto_cudnn", lambda *a, **k: False)
    with pytest.raises(_PlanCommitReached):
        _plan_paged_prefill(w, "ALIBI")


def test_paged_prefill_sm100_auto_alibi_falls_back_to_fa2(monkeypatch):
    seen_backends = []

    class _FakeModule:
        workspace_size = staticmethod(lambda *args, **kwargs: (256, 128))

        def plan(self, *args, **kwargs):
            return [0]

    def _fake_get_module(backend, *args):
        seen_backends.append(backend)
        return _FakeModule()

    monkeypatch.setattr(fp, "get_compute_capability", lambda device: (10, 0))
    monkeypatch.setattr(fp, "determine_attention_backend", lambda *a, **k: "fa2")
    monkeypatch.setattr(fp, "_blackwell_paged_auto_cudnn", lambda *a, **k: False)
    monkeypatch.setattr(fp, "get_batch_prefill_module", _fake_get_module)
    w = _make_paged_prefill_wrapper("auto", selected="trtllm-gen", captured=False)
    w.__dict__["observe_writes"] = False
    size = w.workspace_size(
        torch.tensor([0, 4], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        num_qo_heads=8,
        num_kv_heads=8,
        head_dim_qk=128,
        page_size=16,
        causal=True,
        pos_encoding_mode="ALIBI",
        q_data_type=torch.bfloat16,
    )
    assert size == (256, 128)
    assert seen_backends == ["fa2"]


def test_paged_prefill_custom_jit_module_not_rejected():
    w = _make_paged_prefill_wrapper("fa3", jit_module=object())
    with pytest.raises(_PlanCommitReached):
        _plan_paged_prefill(w, "ALIBI")


@pytest.mark.parametrize("backend", ["trtllm-gen", "fa3"])
@pytest.mark.parametrize("pos_encoding_mode", ["ALIBI", "ROPE_LLAMA"])
def test_paged_prefill_workspace_size_rejects_pos_encoding(
    monkeypatch, backend, pos_encoding_mode
):
    called = []
    monkeypatch.setattr(
        fp, "get_batch_prefill_module", lambda *a, **k: called.append(a)
    )
    w = _make_paged_prefill_wrapper(backend)
    w.__dict__["observe_writes"] = False
    with pytest.raises(NotImplementedError, match=pos_encoding_mode):
        w.workspace_size(
            torch.tensor([0, 4], dtype=torch.int32),
            torch.tensor([0, 1], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([4], dtype=torch.int32),
            num_qo_heads=8,
            num_kv_heads=8,
            head_dim_qk=64,
            page_size=16,
            causal=True,
            pos_encoding_mode=pos_encoding_mode,
            q_data_type=torch.float16,
        )
    assert called == []


@pytest.mark.parametrize("backend", ["fa3", "cutlass", "fmha_v2"])
@pytest.mark.parametrize("pos_encoding_mode", ["ALIBI", "ROPE_LLAMA"])
@pytest.mark.parametrize("captured", [False, True])
def test_ragged_prefill_plan_rejects_pos_encoding_before_state_write(
    backend, pos_encoding_mode, captured
):
    w = _make_ragged_prefill_wrapper(backend, captured=captured)
    before = w.__dict__.copy()
    with pytest.raises(NotImplementedError, match=pos_encoding_mode):
        _plan_ragged_prefill(w, pos_encoding_mode)
    assert w.__dict__.keys() == before.keys()
    assert all(w.__dict__[k] is v for k, v in before.items())


@pytest.mark.parametrize("backend", ["fa3", "cutlass", "fmha_v2"])
def test_ragged_prefill_plan_invalid_pos_encoding_raises_key_error(backend):
    w = _make_ragged_prefill_wrapper(backend)
    with pytest.raises(KeyError, match="INVALID"):
        _plan_ragged_prefill(w, "INVALID")


@pytest.mark.parametrize("backend", ["fa3", "cutlass", "fmha_v2"])
def test_ragged_prefill_plan_allows_none(backend):
    w = _make_ragged_prefill_wrapper(backend)
    with pytest.raises(_PlanCommitReached):
        _plan_ragged_prefill(w, "NONE")


@pytest.mark.parametrize("prior_backend", ["fa3", "cutlass", "fmha_v2", "trtllm-gen"])
def test_ragged_prefill_auto_replan_allows_alibi(prior_backend):
    w = _make_ragged_prefill_wrapper("auto", selected=prior_backend, captured=False)
    with pytest.raises(_PlanCommitReached):
        _plan_ragged_prefill(w, "ALIBI")


@pytest.mark.parametrize("backend", ["trtllm-gen", "fa3"])
@pytest.mark.parametrize("pos_encoding_mode", ["ALIBI", "ROPE_LLAMA"])
@pytest.mark.parametrize("captured", [False, True])
def test_decode_plan_rejects_pos_encoding_before_state_write(
    backend, pos_encoding_mode, captured
):
    w = _make_decode_wrapper(backend, use_tensor_cores=True, captured=captured)
    before = w.__dict__.copy()
    with pytest.raises(NotImplementedError, match=pos_encoding_mode):
        _plan_decode(w, pos_encoding_mode)
    assert w.__dict__.keys() == before.keys()
    assert all(w.__dict__[k] is v for k, v in before.items())


@pytest.mark.parametrize("backend", ["trtllm-gen", "fa3"])
def test_decode_plan_invalid_pos_encoding_raises_key_error(backend):
    w = _make_decode_wrapper(backend, use_tensor_cores=True)
    with pytest.raises(KeyError, match="INVALID"):
        _plan_decode(w, "INVALID")


def test_decode_plan_cuda_core_fa3_not_rejected_for_alibi():
    w = _make_decode_wrapper("fa3", use_tensor_cores=False)
    with pytest.raises(_PlanCommitReached):
        _plan_decode(w, "ALIBI")


@pytest.mark.parametrize("backend", ["trtllm-gen", "fa3"])
def test_decode_plan_allows_none(backend):
    w = _make_decode_wrapper(backend, use_tensor_cores=True)
    with pytest.raises(_PlanCommitReached):
        _plan_decode(w, "NONE")


@pytest.mark.parametrize("pos_encoding_mode", ["ALIBI", "ROPE_LLAMA"])
def test_decode_auto_replan_from_fa3_resolves_to_fa2(monkeypatch, pos_encoding_mode):
    seen_backends = []

    class _FakeModule:
        def plan(self, *args, **kwargs):
            return [0]

    def _fake_get_module(backend, *args):
        seen_backends.append(backend)
        return _FakeModule()

    monkeypatch.setattr(fd, "get_compute_capability", lambda device: (9, 0))
    monkeypatch.setattr(fd, "get_batch_prefill_module", _fake_get_module)
    w = _make_decode_wrapper("auto", selected="fa3", use_tensor_cores=True)
    w.__dict__["observe_writes"] = False
    _plan_decode(w, pos_encoding_mode)
    assert seen_backends == ["fa2"]
    assert w._backend == "fa2"


@pytest.mark.parametrize("pos_encoding_mode", ["ALIBI", "ROPE_LLAMA"])
def test_decode_auto_workspace_size_from_fa3_resolves_to_fa2(
    monkeypatch, pos_encoding_mode
):
    seen_backends = []

    class _FakeModule:
        def workspace_size(self, *args, **kwargs):
            return (128, 64)

    def _fake_get_module(backend, *args):
        seen_backends.append(backend)
        return _FakeModule()

    monkeypatch.setattr(fd, "get_compute_capability", lambda device: (9, 0))
    monkeypatch.setattr(fd, "get_batch_prefill_module", _fake_get_module)
    w = _make_decode_wrapper("auto", selected="fa3", use_tensor_cores=True)
    w.__dict__["observe_writes"] = False
    size = w.workspace_size(
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        num_qo_heads=8,
        num_kv_heads=8,
        head_dim=64,
        page_size=16,
        pos_encoding_mode=pos_encoding_mode,
        q_data_type=torch.float16,
    )
    assert seen_backends == ["fa2"]
    assert size == (128, 64)


@pytest.mark.parametrize("backend", ["trtllm-gen", "fa3"])
@pytest.mark.parametrize("pos_encoding_mode", ["ALIBI", "ROPE_LLAMA"])
def test_decode_workspace_size_rejects_pos_encoding(
    monkeypatch, backend, pos_encoding_mode
):
    called = []
    monkeypatch.setattr(
        fd, "get_batch_prefill_module", lambda *a, **k: called.append(a)
    )
    w = _make_decode_wrapper(backend, use_tensor_cores=True)
    w.__dict__["observe_writes"] = False
    with pytest.raises(NotImplementedError, match=pos_encoding_mode):
        w.workspace_size(
            torch.tensor([0, 1], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([4], dtype=torch.int32),
            num_qo_heads=8,
            num_kv_heads=8,
            head_dim=64,
            page_size=16,
            pos_encoding_mode=pos_encoding_mode,
            q_data_type=torch.float16,
        )
    assert called == []


@pytest.mark.parametrize("pos_encoding_mode", ["ALIBI", "ROPE_LLAMA"])
def test_decode_sm100_auto_replan_from_trtllm_gen_resolves_to_fa2(
    monkeypatch, pos_encoding_mode
):
    seen_backends = []

    class _FakeModule:
        def workspace_size(self, *args, **kwargs):
            return (128, 64)

        def plan(self, *args, **kwargs):
            return [0]

    def _fake_get_module(backend, *args):
        seen_backends.append(backend)
        return _FakeModule()

    monkeypatch.setattr(fd, "get_compute_capability", lambda device: (10, 0))
    monkeypatch.setattr(fd, "get_batch_prefill_module", _fake_get_module)
    w = _make_decode_wrapper("auto", selected="trtllm-gen", use_tensor_cores=True)
    w.__dict__["observe_writes"] = False
    size = w.workspace_size(
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        num_qo_heads=8,
        num_kv_heads=8,
        head_dim=128,
        page_size=16,
        pos_encoding_mode=pos_encoding_mode,
        q_data_type=torch.bfloat16,
    )
    assert size == (128, 64)
    _plan_decode(w, pos_encoding_mode)
    assert seen_backends == ["fa2", "fa2"]
    assert w._backend == "fa2"


@pytest.mark.parametrize("backend", ["trtllm-gen", "fa3"])
@pytest.mark.parametrize("pos_encoding_mode", ["ALIBI", "ROPE_LLAMA"])
def test_fast_decode_plan_rejects_pos_encoding(backend, pos_encoding_mode):
    w = _make_decode_wrapper(backend, use_tensor_cores=True)
    before = w.__dict__.copy()
    with pytest.raises(NotImplementedError, match=pos_encoding_mode):
        fd.fast_decode_plan(
            w,
            torch.tensor([0, 1], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([4], dtype=torch.int32),
            num_qo_heads=8,
            num_kv_heads=8,
            head_dim=64,
            page_size=16,
            pos_encoding_mode=pos_encoding_mode,
            q_data_type=torch.float16,
        )
    assert w.__dict__.keys() == before.keys()
    assert all(w.__dict__[k] is v for k, v in before.items())


@pytest.mark.parametrize("pos_encoding_mode", ["ALIBI", "ROPE_LLAMA"])
def test_decode_cuda_graph_auto_freezes_fa3_and_rejects_replan_to_fa2(
    monkeypatch, pos_encoding_mode
):
    seen_backends = []

    class _FakeModule:
        def plan(self, *args, **kwargs):
            return [0]

    def _fake_get_module(backend, *args):
        seen_backends.append(backend)
        return _FakeModule()

    monkeypatch.setattr(fd, "get_compute_capability", lambda device: (9, 0))
    monkeypatch.setattr(fd, "determine_attention_backend", lambda *a, **k: "fa3")
    monkeypatch.setattr(fd, "get_batch_prefill_module", _fake_get_module)
    w = _make_decode_wrapper(
        "auto", selected="auto", use_tensor_cores=True, captured=True
    )
    w.__dict__["observe_writes"] = False
    w._plan_impl(
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([7], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        num_qo_heads=8,
        num_kv_heads=8,
        head_dim=64,
        page_size=16,
        pos_encoding_mode="NONE",
        q_data_type=torch.float8_e4m3fn,
        kv_data_type=torch.float8_e4m3fn,
        o_data_type=torch.float16,
    )
    assert seen_backends == ["fa3"]
    assert w._backend == "fa3"
    assert w._cuda_graph_backend == "fa3"

    # Replanning or sizing with ALIBI/ROPE_LLAMA or MTP resolves auto to fa2,
    # which must be rejected before touching captured CUDA-graph metadata buffers.
    monkeypatch.setattr(fd, "determine_attention_backend", lambda *a, **k: "fa2")
    with pytest.raises(ValueError, match="CUDA graph backend 'fa3'"):
        w.workspace_size(
            torch.tensor([0, 1], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([4], dtype=torch.int32),
            num_qo_heads=8,
            num_kv_heads=8,
            head_dim=64,
            page_size=16,
            pos_encoding_mode=pos_encoding_mode,
            q_data_type=torch.float16,
        )
    with pytest.raises(ValueError, match="CUDA graph backend 'fa3'"):
        w.workspace_size(
            torch.tensor([0, 1], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([4], dtype=torch.int32),
            num_qo_heads=8,
            num_kv_heads=8,
            head_dim=64,
            page_size=16,
            q_len_per_req=2,
            pos_encoding_mode="NONE",
            q_data_type=torch.float16,
        )
    with pytest.raises(ValueError, match="CUDA graph backend 'fa3'"):
        w._plan_impl(
            torch.tensor([0, 1], dtype=torch.int32),
            torch.tensor([99], dtype=torch.int32),
            torch.tensor([12], dtype=torch.int32),
            num_qo_heads=8,
            num_kv_heads=8,
            head_dim=64,
            page_size=16,
            pos_encoding_mode=pos_encoding_mode,
            q_data_type=torch.float16,
        )
    assert w._backend == "fa3"
    assert w._cuda_graph_backend == "fa3"
    assert w._paged_kv_indices_buf.tolist() == [7]
    assert w._paged_kv_last_page_len_buf.tolist() == [4]


def test_decode_cuda_graph_auto_frozen_route_rejects_workspace_size_switch(monkeypatch):
    monkeypatch.setattr(fd, "get_compute_capability", lambda device: (10, 0))
    w = _make_decode_wrapper(
        "auto", selected="trtllm-gen", use_tensor_cores=True, captured=True
    )
    w.__dict__["_auto_route_frozen"] = "trtllm-gen"
    w.__dict__["observe_writes"] = False
    with pytest.raises(ValueError, match="first planned on trtllm-gen"):
        w.workspace_size(
            torch.tensor([0, 1], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([4], dtype=torch.int32),
            num_qo_heads=8,
            num_kv_heads=8,
            head_dim=128,
            page_size=16,
            pos_encoding_mode="ALIBI",
            q_data_type=torch.bfloat16,
            block_tables=torch.tensor([[0]], dtype=torch.int32),
        )


def test_decode_auto_replan_from_fa3_to_fa2_updates_qo_indptr_for_mtp(monkeypatch):
    seen_backends = []

    class _FakeModule:
        def plan(self, *args, **kwargs):
            return [0]

    def _fake_get_module(backend, *args):
        seen_backends.append(backend)
        return _FakeModule()

    monkeypatch.setattr(fd, "get_compute_capability", lambda device: (9, 0))
    monkeypatch.setattr(fd, "get_batch_prefill_module", _fake_get_module)
    w = _make_decode_wrapper(
        "auto", selected="fa3", use_tensor_cores=True, captured=False
    )
    w.__dict__["observe_writes"] = False
    w._plan_impl(
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        num_qo_heads=8,
        num_kv_heads=8,
        head_dim=64,
        page_size=16,
        q_len_per_req=2,
        pos_encoding_mode="NONE",
        q_data_type=torch.float16,
    )
    assert seen_backends == ["fa2"]
    assert w._backend == "fa2"
    assert w._qo_indptr_buf.tolist() == [0, 2]


def test_decode_cuda_graph_auto_q_len_per_req_updates_qo_indptr(monkeypatch):
    seen_backends = []

    class _FakeModule:
        def plan(self, *args, **kwargs):
            return [0]

    def _fake_get_module(backend, *args):
        seen_backends.append(backend)
        return _FakeModule()

    monkeypatch.setattr(fd, "get_compute_capability", lambda device: (9, 0))
    monkeypatch.setattr(fd, "get_batch_prefill_module", _fake_get_module)
    w = _make_decode_wrapper(
        "auto", selected="fa3", use_tensor_cores=True, captured=True
    )
    w.__dict__["_cuda_graph_backend"] = None
    w.__dict__["observe_writes"] = False
    w._plan_impl(
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        num_qo_heads=8,
        num_kv_heads=8,
        head_dim=64,
        page_size=16,
        q_len_per_req=2,
        pos_encoding_mode="NONE",
        q_data_type=torch.float16,
    )
    assert seen_backends == ["fa2"]
    assert w._backend == "fa2"
    assert w._cuda_graph_backend == "fa2"
    assert w._qo_indptr_buf.tolist() == [0, 2]


@pytest.mark.parametrize("pos_encoding_mode", [0, None, "INVALID"])
def test_decode_batch_invariant_delegates_pos_encoding_mode(pos_encoding_mode):
    seen = []

    class _FakeBatchInvariant:
        def refuse(self, **kwargs):
            pass

        def plan(self, **kwargs):
            seen.append(kwargs["pos_encoding_mode"])

    w = _make_decode_wrapper("auto", use_tensor_cores=True)
    w.__dict__["_batch_invariant"] = _FakeBatchInvariant()
    w.__dict__["observe_writes"] = False
    _plan_decode(w, pos_encoding_mode)
    assert seen == [pos_encoding_mode]


def test_no_cuda_initialization():
    assert not torch.cuda.is_initialized()
