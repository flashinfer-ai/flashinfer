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

import inspect

import pytest
import torch

import flashinfer
import flashinfer.prefill as prefill_mod
from flashinfer.prefill import (
    _paged_kv_host_metadata,
    _validate_host_metadata_tensor,
)
from flashinfer.page import get_seq_lens

HOST_KWARGS = (
    "qo_indptr_host",
    "paged_kv_indptr_host",
    "paged_kv_last_page_len_host",
    "kv_lens_host",
)


def _indptr(lens):
    return torch.tensor(
        [0] + list(torch.tensor(lens).cumsum(0).tolist()), dtype=torch.int32
    )


def _strided(t: torch.Tensor) -> torch.Tensor:
    """Same values as ``t`` in a non-contiguous stride-2 view."""
    buf = torch.full((2 * t.numel(),), 12345, dtype=t.dtype, device=t.device)
    buf[::2] = t
    view = buf[::2]
    assert not view.is_contiguous() and torch.equal(view, t)
    return view


def _is_cpu_to(args, kwargs):
    target = kwargs.get("device")
    if target is not None:
        return torch.device(target).type == "cpu"
    for arg in args:
        if isinstance(arg, (str, torch.device)):
            try:
                return torch.device(arg).type == "cpu"
            except (RuntimeError, TypeError):
                continue
    return False


class _FakeEvent:
    def query(self):
        return True

    def synchronize(self):
        pass

    def record(self, stream):
        pass


def _make_cpu_graph_wrapper(batch_size=2):
    """A paged-prefill CUDA-graph wrapper whose buffers live on CPU.

    ``plan()`` is run end-to-end with the JIT module lookup stubbed out so the
    host-metadata contract can be exercised without a GPU.
    """
    wrapper = object.__new__(flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper)
    wrapper._batch_invariant = None
    wrapper._float_workspace_buffer = torch.empty(1024, dtype=torch.uint8)
    wrapper._int_workspace_buffer = torch.empty(1024, dtype=torch.uint8)
    wrapper._kv_lens_buffer = torch.empty(32768, dtype=torch.int32)
    wrapper._kv_layout = "NHD"
    wrapper.device = torch.device("cpu")
    wrapper._requested_backend = "fa2"
    wrapper._backend = "fa2"
    wrapper._jit_module = None
    wrapper._jit_use_token_head_sf = False
    wrapper._variant_owns_mask = False
    wrapper._cached_module = None
    wrapper._plan_info = None
    wrapper._use_cuda_graph = True
    wrapper._fixed_batch_size = batch_size
    wrapper._max_total_num_rows = None
    wrapper._cuda_graph_backend = None
    wrapper._qo_indptr_buf = torch.tensor([0, 4, 8], dtype=torch.int32)
    wrapper._paged_kv_indptr_buf = torch.tensor([0, 2, 4], dtype=torch.int32)
    wrapper._paged_kv_indices_buf = torch.arange(4, dtype=torch.int32)
    wrapper._paged_kv_last_page_len_buf = torch.tensor([8, 8], dtype=torch.int32)
    wrapper._custom_mask_buf = None
    wrapper._mask_indptr_buf = None
    wrapper._cudnn_q_lens_buffer = None
    wrapper._cudnn_block_tables = None
    wrapper._cudnn_paged_bounds = None
    wrapper._cudnn_plan = None
    wrapper._cudnn_qo_indptr_buffer = None
    wrapper._cudnn_class_qo_indptr = None
    wrapper._cudnn_qo_offsets = None
    wrapper._cudnn_lse_unservable = False
    wrapper._prims_backend = None
    wrapper._gqa_dec_fp8q_sm90_requested = False
    wrapper._gqa_dec_fp8q_sm90_explicit = False
    wrapper._gqa_dec_fp8q_sm90_state = None
    wrapper._gqa_dec_fp8q_sm90_plan_refusal = None
    wrapper._gqa_dec_fp8q_sm90_row_seq = None
    wrapper._eagle_verify_fp8kv_sm90_state = None
    wrapper._eagle_verify_fp8kv_sm90_workspace = None
    wrapper._verify_native = None
    wrapper._seq_lens_kv = None
    wrapper._seq_lens_q = None
    wrapper._block_tables = None
    wrapper._pin_buffer_idx = 0
    wrapper._pin_memory_copy_events = [_FakeEvent(), _FakeEvent()]
    wrapper._pin_memory_int_workspace_buffers = [
        wrapper._int_workspace_buffer,
        wrapper._int_workspace_buffer,
    ]
    wrapper._pin_memory_int_workspace_buffer = (
        wrapper._pin_memory_int_workspace_buffers[0]
    )
    return wrapper


def _cpu_plan_inputs(wrapper):
    return {
        "qo_indptr": wrapper._qo_indptr_buf,
        "paged_kv_indptr": wrapper._paged_kv_indptr_buf,
        "paged_kv_indices": wrapper._paged_kv_indices_buf,
        "paged_kv_last_page_len": wrapper._paged_kv_last_page_len_buf,
        "num_qo_heads": 8,
        "num_kv_heads": 2,
        "head_dim_qk": 128,
        "page_size": 8,
        "causal": True,
        "q_data_type": torch.bfloat16,
        "kv_data_type": torch.bfloat16,
    }


@pytest.fixture
def cpu_plan_modules(monkeypatch):
    monkeypatch.setattr(prefill_mod, "get_batch_prefill_module", lambda *a, **k: None)


# --------------------------------------------------------------------------
# Host / CPU-only tests
# --------------------------------------------------------------------------


def test_plan_exposes_keyword_only_host_metadata_arguments():
    params = inspect.signature(
        flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper.plan
    ).parameters
    for name in HOST_KWARGS:
        assert name in params
        assert params[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert params[name].default is None


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_validate_host_metadata_tensor_accepts_cpu_contiguous_and_strided(dtype):
    base = torch.tensor([0, 4, 8], dtype=dtype)
    contiguous = _validate_host_metadata_tensor("x", base, (3,), dtype)
    assert contiguous.is_contiguous()
    assert contiguous.dtype == dtype
    assert torch.equal(contiguous, base)
    if dtype == torch.int32:
        assert contiguous.data_ptr() == base.data_ptr()

    strided = _strided(base)
    normalized = _validate_host_metadata_tensor("x", strided, (3,), dtype)
    assert normalized.is_contiguous()
    assert normalized.dtype == dtype
    assert torch.equal(normalized, base)

    converted = _validate_host_metadata_tensor("x", strided, (3,), torch.int32)
    assert converted.is_contiguous()
    assert converted.dtype == torch.int32
    assert torch.equal(converted, base.to(torch.int32))


@pytest.mark.parametrize(
    "bad_tensor",
    [
        torch.tensor([0, 4, 8], dtype=torch.int32)[:2],
        torch.tensor([[0, 4, 8]], dtype=torch.int32),
        torch.tensor([0.0, 4.0, 8.0], dtype=torch.float32),
        [0, 4, 8],
    ],
)
def test_validate_host_metadata_tensor_rejects_bad_shape_dtype_or_type(bad_tensor):
    with pytest.raises(ValueError):
        _validate_host_metadata_tensor("x", bad_tensor, (3,), torch.int32)


def test_validate_host_metadata_tensor_rejects_meta_device():
    with pytest.raises(ValueError, match="CPU tensor"):
        _validate_host_metadata_tensor(
            "x", torch.empty(3, dtype=torch.int32, device="meta"), (3,), torch.int32
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_validate_host_metadata_tensor_rejects_cuda_device():
    with pytest.raises(ValueError, match="CPU tensor"):
        _validate_host_metadata_tensor(
            "x", torch.empty(3, dtype=torch.int32, device="cuda"), (3,), torch.int32
        )


def test_paged_kv_host_metadata_host_kwargs_skip_device_copies(monkeypatch):
    indptr = torch.tensor([0, 2, 4], dtype=torch.int32)
    last_page_len = torch.tensor([8, 5], dtype=torch.int32)
    seq_lens = torch.tensor([999, 999], dtype=torch.int32)
    indptr_host = _strided(indptr)
    kv_lens_host = torch.tensor([16, 13], dtype=torch.int32)

    to_calls = []
    cpu_calls = []
    orig_to = torch.Tensor.to
    orig_cpu = torch.Tensor.cpu

    def spy_to(self, *args, **kwargs):
        if _is_cpu_to(args, kwargs):
            to_calls.append((args, kwargs))
        return orig_to(self, *args, **kwargs)

    def spy_cpu(self, *args, **kwargs):
        cpu_calls.append(self)
        return orig_cpu(self, *args, **kwargs)

    with monkeypatch.context() as patcher:
        patcher.setattr(torch.Tensor, "to", spy_to)
        patcher.setattr(torch.Tensor, "cpu", spy_cpu)
        out_indptr, out_last, out_lengths = _paged_kv_host_metadata(
            indptr,
            last_page_len,
            seq_lens,
            8,
            indptr_host=indptr_host,
            kv_lens_host=kv_lens_host,
        )
    assert out_indptr is indptr_host
    assert out_last is None
    assert out_lengths is kv_lens_host
    assert to_calls == []
    assert cpu_calls == []

    to_calls = []
    cpu_calls = []
    with monkeypatch.context() as patcher:
        patcher.setattr(torch.Tensor, "to", spy_to)
        patcher.setattr(torch.Tensor, "cpu", spy_cpu)
        out_indptr, out_last, out_lengths = _paged_kv_host_metadata(
            indptr,
            last_page_len,
            None,
            8,
            indptr_host=indptr_host,
            last_page_len_host=last_page_len,
        )
    assert out_indptr is indptr_host
    assert out_last is last_page_len
    assert to_calls == []
    assert cpu_calls == []
    expected = get_seq_lens(indptr, last_page_len, 8)
    assert torch.equal(out_lengths, expected)


class _FakeModule:
    def __init__(self):
        self.calls = []

    def plan(self, *args):
        self.calls.append(args)
        return [1, 2, 3]


def test_cpu_graph_plan_with_host_metadata_skips_device_to_host_copies(
    monkeypatch,
):
    wrapper = _make_cpu_graph_wrapper()
    fake_module = _FakeModule()
    monkeypatch.setattr(
        prefill_mod, "get_batch_prefill_module", lambda *a, **k: fake_module
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: None)
    qo_indptr_host = wrapper._qo_indptr_buf
    kv_indptr_host = wrapper._paged_kv_indptr_buf
    kv_lens_host = torch.tensor([16, 16], dtype=torch.int32)
    args = _cpu_plan_inputs(wrapper)
    args.update(
        qo_indptr_host=qo_indptr_host,
        paged_kv_indptr_host=kv_indptr_host,
        kv_lens_host=kv_lens_host,
    )

    to_calls = []
    cpu_calls = []
    orig_to = torch.Tensor.to
    orig_cpu = torch.Tensor.cpu

    def spy_to(self, *args, **kwargs):
        if _is_cpu_to(args, kwargs):
            to_calls.append((args, kwargs))
        return orig_to(self, *args, **kwargs)

    def spy_cpu(self, *args, **kwargs):
        cpu_calls.append(self)
        return orig_cpu(self, *args, **kwargs)

    with monkeypatch.context() as patcher:
        patcher.setattr(torch.Tensor, "to", spy_to)
        patcher.setattr(torch.Tensor, "cpu", spy_cpu)
        wrapper.plan(**args)

    assert to_calls == []
    assert cpu_calls == []
    assert wrapper._max_kv_len == 16
    assert wrapper._backend == "fa2"
    assert len(fake_module.calls) == 1
    plan_args = fake_module.calls[0]
    assert torch.equal(plan_args[3], qo_indptr_host) and plan_args[3].is_contiguous()
    assert torch.equal(plan_args[4], kv_indptr_host) and plan_args[4].is_contiguous()
    assert torch.equal(plan_args[5], kv_lens_host) and plan_args[5].is_contiguous()


def test_cpu_graph_stage_copy_skips_self_aliased_buffers(cpu_plan_modules, monkeypatch):
    wrapper = _make_cpu_graph_wrapper()
    args = _cpu_plan_inputs(wrapper)
    args.update(
        qo_indptr_host=wrapper._qo_indptr_buf,
        paged_kv_indptr_host=wrapper._paged_kv_indptr_buf,
        paged_kv_last_page_len_host=wrapper._paged_kv_last_page_len_buf,
    )

    copy_calls = []
    orig_copy = torch.Tensor.copy_

    def spy_copy(self, *args, **kwargs):
        copy_calls.append((id(self), args[0].data_ptr() if args else None))
        return orig_copy(self, *args, **kwargs)

    with monkeypatch.context() as patcher:
        patcher.setattr(torch.Tensor, "copy_", spy_copy)
        wrapper.plan(**args)
    assert copy_calls == []

    distinct_args = _cpu_plan_inputs(wrapper)
    distinct_args.update(
        qo_indptr=wrapper._qo_indptr_buf.clone(),
        paged_kv_indptr=wrapper._paged_kv_indptr_buf.clone(),
        paged_kv_indices=wrapper._paged_kv_indices_buf.clone(),
        paged_kv_last_page_len=wrapper._paged_kv_last_page_len_buf.clone(),
        qo_indptr_host=wrapper._qo_indptr_buf,
        paged_kv_indptr_host=wrapper._paged_kv_indptr_buf,
        paged_kv_last_page_len_host=wrapper._paged_kv_last_page_len_buf,
    )
    copy_calls = []
    with monkeypatch.context() as patcher:
        patcher.setattr(torch.Tensor, "copy_", spy_copy)
        wrapper.plan(**distinct_args)
    assert len(copy_calls) == 4


@pytest.mark.parametrize("bad_kwarg", HOST_KWARGS)
def test_plan_validation_failure_precedes_state_mutation(cpu_plan_modules, bad_kwarg):
    wrapper = _make_cpu_graph_wrapper()
    args = _cpu_plan_inputs(wrapper)
    args.update(
        qo_indptr_host=wrapper._qo_indptr_buf,
        paged_kv_indptr_host=wrapper._paged_kv_indptr_buf,
        paged_kv_last_page_len_host=wrapper._paged_kv_last_page_len_buf,
    )
    wrapper.plan(**args)

    state = dict(wrapper.__dict__)
    buffers = {
        key: value.clone() if torch.is_tensor(value) else None
        for key, value in state.items()
    }
    bad_shape = (2, 2)
    bad_args = _cpu_plan_inputs(wrapper)
    bad_args[bad_kwarg] = torch.zeros(bad_shape, dtype=torch.int32)
    with pytest.raises(ValueError):
        wrapper.plan(**bad_args)

    assert wrapper.__dict__.keys() == state.keys()
    for key, value in state.items():
        assert wrapper.__dict__[key] is value
        if torch.is_tensor(value):
            assert torch.equal(wrapper.__dict__[key], buffers[key])


# --------------------------------------------------------------------------
# On-device tests (skipped without a GPU)
# --------------------------------------------------------------------------

NUM_QO_HEADS = 8
NUM_KV_HEADS = 2
HEAD_DIM = 128
PAGE_SIZE = 8


def _make_wrapper(batch_size, max_total_pages, max_total_rows=None):
    device = torch.device("cuda")
    return flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper(
        torch.empty(128 * 1024 * 1024, dtype=torch.int8, device=device),
        "NHD",
        use_cuda_graph=True,
        qo_indptr_buf=torch.empty(batch_size + 1, dtype=torch.int32, device=device),
        paged_kv_indptr_buf=torch.empty(
            batch_size + 1, dtype=torch.int32, device=device
        ),
        paged_kv_indices_buf=torch.empty(
            max_total_pages, dtype=torch.int32, device=device
        ),
        paged_kv_last_page_len_buf=torch.empty(
            batch_size, dtype=torch.int32, device=device
        ),
        max_total_num_rows=max_total_rows,
        backend="fa2",
    )


def _metadata(batch_size, kv_lens, page_size=PAGE_SIZE, device="cuda"):
    qo_len = 4
    qo_indptr = torch.arange(0, batch_size + 1, dtype=torch.int32) * qo_len
    pages = [(kv + page_size - 1) // page_size for kv in kv_lens]
    kv_indptr = _indptr(pages)
    last_page_len = torch.tensor(
        [(kv - 1) % page_size + 1 for kv in kv_lens], dtype=torch.int32
    )
    kv_lens_t = torch.tensor(kv_lens, dtype=torch.int32)
    total_pages = int(kv_indptr[-1])
    indices = torch.arange(total_pages, dtype=torch.int32)
    if device == "cuda":
        qo_indptr = qo_indptr.to(device)
        kv_indptr = kv_indptr.to(device)
        last_page_len = last_page_len.to(device)
        indices = indices.to(device)
    return qo_indptr, kv_indptr, indices, last_page_len, kv_lens_t


def _make_q_and_kv(total_pages, extra_pages=4, seed=0):
    device = torch.device("cuda")
    torch.manual_seed(seed)
    batch_size, qo_len = 2, 4
    q = torch.randn(
        batch_size * qo_len,
        NUM_QO_HEADS,
        HEAD_DIM,
        dtype=torch.bfloat16,
        device=device,
    )
    kv = torch.randn(
        total_pages + extra_pages,
        2,
        PAGE_SIZE,
        NUM_KV_HEADS,
        HEAD_DIM,
        dtype=torch.bfloat16,
        device=device,
    )
    return q, kv


def _plan_kwargs(qo_indptr, kv_indptr, indices, last_page_len, window_left):
    return {
        "qo_indptr": qo_indptr,
        "paged_kv_indptr": kv_indptr,
        "paged_kv_indices": indices,
        "paged_kv_last_page_len": last_page_len,
        "num_qo_heads": NUM_QO_HEADS,
        "num_kv_heads": NUM_KV_HEADS,
        "head_dim_qk": HEAD_DIM,
        "page_size": PAGE_SIZE,
        "causal": True,
        "window_left": window_left,
        "q_data_type": torch.bfloat16,
        "kv_data_type": torch.bfloat16,
    }


def _capture_graph(wrapper, q, kv):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        wrapper.run(q, kv)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = wrapper.run(q, kv)
    graph.replay()
    torch.cuda.synchronize()
    return graph, out


def _add_host_kwargs(base, qo_indptr_cpu, kv_indptr_cpu, last_cpu, kv_lens_cpu, mode):
    args = dict(base)
    args["qo_indptr_host"] = qo_indptr_cpu
    args["paged_kv_indptr_host"] = kv_indptr_cpu
    if mode == "kv_lens":
        args["kv_lens_host"] = kv_lens_cpu
    else:
        args["paged_kv_last_page_len_host"] = last_cpu
    return args


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("window_left", [-1, 2046])
@pytest.mark.parametrize("host_mode", ["kv_lens", "last_page_len"])
def test_sync_free_cuda_graph_replay_on_device(window_left, host_mode):
    batch_size, kv_len = 2, 2048
    page_size = PAGE_SIZE
    qo_indptr_cpu, kv_indptr_cpu, indices_cpu, last_cpu, kv_lens_cpu = _metadata(
        batch_size, [kv_len] * batch_size, page_size=page_size, device="cpu"
    )
    total_pages = int(kv_indptr_cpu[-1])
    q, kv = _make_q_and_kv(total_pages)
    qo_indptr = qo_indptr_cpu.to("cuda")
    kv_indptr = kv_indptr_cpu.to("cuda")
    indices = indices_cpu.to("cuda")
    last_page_len = last_cpu.to("cuda")

    base_args = _plan_kwargs(qo_indptr, kv_indptr, indices, last_page_len, window_left)
    host_args = _add_host_kwargs(
        base_args, qo_indptr_cpu, kv_indptr_cpu, last_cpu, kv_lens_cpu, host_mode
    )

    baseline_wrapper = _make_wrapper(batch_size, total_pages)
    baseline_wrapper.plan(**base_args)
    _, baseline_out = _capture_graph(baseline_wrapper, q, kv)
    baseline_out = baseline_out.clone()

    host_wrapper = _make_wrapper(batch_size, total_pages)
    host_wrapper.plan(**host_args)
    graph, host_out = _capture_graph(host_wrapper, q, kv)
    torch.testing.assert_close(host_out, baseline_out, rtol=0, atol=0)

    host_out.fill_(float("nan"))
    previous_debug = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        torch.cuda._sleep(10_000_000)
        host_wrapper.plan(**host_args)
        graph.replay()
    finally:
        torch.cuda.set_sync_debug_mode(previous_debug)
    torch.cuda.synchronize()
    torch.testing.assert_close(host_out, baseline_out, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("host_mode", ["kv_lens", "last_page_len"])
def test_strided_host_metadata_matches_contiguous_on_device(host_mode):
    batch_size, kv_len = 2, 2048
    qo_indptr_cpu, kv_indptr_cpu, indices_cpu, last_cpu, kv_lens_cpu = _metadata(
        batch_size, [kv_len] * batch_size, page_size=PAGE_SIZE, device="cpu"
    )
    total_pages = int(kv_indptr_cpu[-1])
    q, kv = _make_q_and_kv(total_pages)
    qo_indptr = qo_indptr_cpu.to("cuda")
    kv_indptr = kv_indptr_cpu.to("cuda")
    indices = indices_cpu.to("cuda")
    last_page_len = last_cpu.to("cuda")

    outputs = []
    for make in (lambda t: t, _strided):
        wrapper = _make_wrapper(batch_size, total_pages)
        base_args = _plan_kwargs(
            qo_indptr, kv_indptr, indices, last_page_len, window_left=2046
        )
        host_args = _add_host_kwargs(
            base_args,
            make(qo_indptr_cpu),
            make(kv_indptr_cpu),
            make(last_cpu),
            make(kv_lens_cpu),
            host_mode,
        )
        wrapper.plan(**host_args)
        outputs.append(wrapper.run(q, kv).clone())
    torch.cuda.synchronize()
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("host_mode", ["kv_lens", "last_page_len"])
def test_dynamic_kv_len_cuda_graph_replay_on_device(host_mode):
    batch_size = 2
    page_size = PAGE_SIZE
    max_kv_len = 2048
    max_pages = batch_size * ((max_kv_len + page_size - 1) // page_size)
    q, kv = _make_q_and_kv(max_pages)
    wrapper = _make_wrapper(batch_size, max_pages, max_total_rows=batch_size * 4)

    def metadata_for(kv_len):
        qo_indptr_cpu, kv_indptr_cpu, indices_cpu, last_cpu, kv_lens_cpu = _metadata(
            batch_size, [kv_len] * batch_size, page_size=page_size, device="cpu"
        )
        qo_indptr = qo_indptr_cpu.to("cuda")
        kv_indptr = kv_indptr_cpu.to("cuda")
        indices = indices_cpu.to("cuda")
        last_page_len = last_cpu.to("cuda")
        base_args = _plan_kwargs(
            qo_indptr, kv_indptr, indices, last_page_len, window_left=2046
        )
        return (
            base_args,
            _add_host_kwargs(
                base_args,
                qo_indptr_cpu,
                kv_indptr_cpu,
                last_cpu,
                kv_lens_cpu,
                host_mode,
            ),
        )

    def eager_reference(base_args):
        reference = flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper(
            torch.empty(128 * 1024 * 1024, dtype=torch.int8, device="cuda"),
            "NHD",
            backend="fa2",
        )
        reference.plan(**base_args)
        return reference.run(q, kv).clone()

    base_args_1024, host_args_1024 = metadata_for(1024)
    wrapper.plan(**host_args_1024)
    graph, out = _capture_graph(wrapper, q, kv)
    expected_1024 = eager_reference(base_args_1024)
    torch.testing.assert_close(out, expected_1024, rtol=1e-3, atol=1e-3)

    base_args_2048, host_args_2048 = metadata_for(2048)
    wrapper.plan(**host_args_2048)
    graph.replay()
    torch.cuda.synchronize()
    expected_2048 = eager_reference(base_args_2048)
    torch.testing.assert_close(out, expected_2048, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("bad_kwarg", HOST_KWARGS)
def test_cuda_value_as_host_metadata_rejected_on_device(bad_kwarg):
    batch_size, kv_len = 2, 2048
    qo_indptr_cpu, kv_indptr_cpu, indices_cpu, last_cpu, kv_lens_cpu = _metadata(
        batch_size, [kv_len] * batch_size, page_size=PAGE_SIZE, device="cpu"
    )
    total_pages = int(kv_indptr_cpu[-1])
    wrapper = _make_wrapper(batch_size, total_pages)
    qo_indptr = qo_indptr_cpu.to("cuda")
    kv_indptr = kv_indptr_cpu.to("cuda")
    indices = indices_cpu.to("cuda")
    last_page_len = last_cpu.to("cuda")
    base_args = _plan_kwargs(qo_indptr, kv_indptr, indices, last_page_len, 2046)
    wrapper.plan(**base_args)

    state = dict(wrapper.__dict__)
    buffers = {
        key: value.contiguous().view(torch.uint8).clone()
        for key, value in state.items()
        if torch.is_tensor(value) and key != "_float_workspace_buffer"
    }
    cuda_bad = {
        "qo_indptr_host": qo_indptr,
        "paged_kv_indptr_host": kv_indptr,
        "paged_kv_last_page_len_host": last_page_len,
        "kv_lens_host": kv_lens_cpu.to("cuda"),
    }[bad_kwarg]
    bad_args = dict(base_args)
    bad_args[bad_kwarg] = cuda_bad

    previous_debug = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        with pytest.raises(ValueError, match="CPU tensor"):
            wrapper.plan(**bad_args)
    finally:
        torch.cuda.set_sync_debug_mode(previous_debug)

    assert wrapper.__dict__.keys() == state.keys()
    assert all(wrapper.__dict__[key] is value for key, value in state.items())
    for key, value in buffers.items():
        assert torch.equal(wrapper.__dict__[key].contiguous().view(torch.uint8), value)
