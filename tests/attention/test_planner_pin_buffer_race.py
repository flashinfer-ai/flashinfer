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

import gc
import types

import pytest
import torch

from flashinfer._pinned_plan_buffer import _PinnedPlanBufferPool
from flashinfer.attention._core import BatchAttention
from flashinfer.mla._batch_mla._backends._fa_common import (
    _BatchMLAGeneratedFaMechanics,
)
from flashinfer.pod import (
    BatchPODWithPagedKVCacheWrapper,
    PODWithPagedKVCacheWrapper,
)
from flashinfer.sparse import (
    BlockSparseAttentionWrapper,
    VariableBlockSparseAttentionWrapper,
)


class _EventSpy:
    """Deterministic CUDA event spy for CPU unit tests."""

    def __init__(self, *, pending: bool = False) -> None:
        self.pending = pending
        self.query_calls = 0
        self.sync_calls = 0
        self.record_calls = 0

    def query(self) -> bool:
        self.query_calls += 1
        return not self.pending

    def synchronize(self) -> None:
        self.sync_calls += 1
        self.pending = False

    def record(self, _stream=None) -> None:
        self.record_calls += 1
        self.pending = True


def _install_event_spies(pool: _PinnedPlanBufferPool):
    spies = [_EventSpy(pending=False), _EventSpy(pending=False)]
    pool._events = spies
    return spies


# ---------------------------------------------------------------------------
# Deterministic CPU event-spy unit tests
# ---------------------------------------------------------------------------


def test_pool_lazy_allocation_pending_wait_reset_and_capture_safe_del(monkeypatch):
    monkeypatch.setattr(
        torch.cuda,
        "device",
        lambda _d: types.SimpleNamespace(
            __enter__=lambda self: None, __exit__=lambda self, *a: None
        ),
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: "stream")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    # Use CPU device so pool allocation never requires driver pinned alloc in CPU env,
    # and attach event spies directly to verify synchronization logic.
    pool = _PinnedPlanBufferPool(
        torch.device("cpu"), (16,), torch.uint8, lazy_events=True
    )
    assert pool._buffers[0] is not None
    assert pool._buffers[1] is None
    assert pool._events is None

    spies = _install_event_spies(pool)

    # First plan uses slot 0 and keeps slot 1 unallocated.
    slot0, buf0 = pool.acquire()
    assert slot0 == 0
    assert pool._buffers[1] is None
    pool.record(slot0)
    assert spies[0].record_calls == 1
    assert spies[0].pending is True

    # Second plan lazily allocates slot 1.
    slot1, buf1 = pool.acquire()
    assert slot1 == 1
    assert buf1 is not buf0
    assert pool._buffers[1] is not None
    pool.record(slot1)
    assert spies[1].record_calls == 1
    assert spies[1].pending is True

    # Third plan wraps to slot 0 and must synchronize pending spy 0 before reuse.
    assert spies[0].sync_calls == 0
    slot2, buf2 = pool.acquire()
    assert slot2 == 0
    assert buf2 is buf0
    assert spies[0].query_calls >= 1
    assert spies[0].sync_calls == 1
    assert spies[0].pending is False
    pool.record(slot2)

    # reset() drains pending slot 1 and releases slot 1 back to None.
    assert spies[1].pending is True
    new_buf = pool.reset((32,), torch.uint8)
    assert spies[1].sync_calls == 1
    assert pool._buffers[1] is None
    assert new_buf.shape == (32,)
    assert pool.active_buffer is new_buf

    # cleanup_for_del() skips event query/sync during CUDA graph capture.
    spies[0].pending = True
    prev_queries = spies[0].query_calls
    prev_syncs = spies[0].sync_calls
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    pool.cleanup_for_del()
    assert spies[0].query_calls == prev_queries
    assert spies[0].sync_calls == prev_syncs

    # Outside graph capture, cleanup_for_del() drains pending events.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    pool.cleanup_for_del()
    assert spies[0].sync_calls == prev_syncs + 1

    # Failed reset() leaves existing pool shape, dtype, indices, and buffers intact.
    prev_shape = pool._shape
    prev_dtype = pool._dtype
    prev_idx = pool._idx
    prev_active_slot = pool._active_slot
    prev_active_buf = pool.active_buffer
    prev_buffers = list(pool._buffers)
    monkeypatch.setattr(
        pool,
        "_alloc",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("alloc failed")),
    )
    with pytest.raises(RuntimeError, match="alloc failed"):
        pool.reset((64,), torch.int32)
    assert pool._shape == prev_shape
    assert pool._dtype == prev_dtype
    assert pool._idx == prev_idx
    assert pool._active_slot == prev_active_slot
    assert pool.active_buffer is prev_active_buf
    assert pool._buffers == prev_buffers


def test_pod_wrapper_cpu_event_spy_and_exception_cleanup(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: "stream")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    w = PODWithPagedKVCacheWrapper.__new__(PODWithPagedKVCacheWrapper)
    w._kv_layout = "NHD"
    w._float_workspace_buffer = torch.empty(128, dtype=torch.uint8)
    w.device = torch.device("cpu")
    w._int_workspace_buffer = torch.empty(64, dtype=torch.uint8)
    w._pin_plan_pool = _PinnedPlanBufferPool(
        w.device, w._int_workspace_buffer.shape, w._int_workspace_buffer.dtype
    )
    w._pin_memory_int_workspace_buffer = w._pin_plan_pool.active_buffer
    w._use_tensor_cores = True
    w._use_cuda_graph = False
    w._fixed_batch_size = 0
    spies = _install_event_spies(w._pin_plan_pool)

    seen_pin_bufs = []

    class _StubModule:
        def __init__(self, fail_once=False):
            self.fail_once = fail_once

        def plan(self, *args):
            seen_pin_bufs.append(args[2])
            if self.fail_once:
                self.fail_once = False
                raise RuntimeError("boom after async copy")
            return [0] * 16

    w._jit_module = None
    w._cached_module = _StubModule(fail_once=True)

    import flashinfer.pod as pod_mod

    monkeypatch.setattr(
        pod_mod, "get_batch_prefill_module", lambda *a: w._cached_module
    )

    indptr = torch.tensor([0, 1], dtype=torch.int32)
    indices = torch.tensor([0], dtype=torch.int32)
    last_page_len = torch.tensor([1], dtype=torch.int32)

    # Exception in native plan() still records event and rotates slot in finally.
    with pytest.raises(RuntimeError, match="boom after async copy"):
        w.plan(indptr, indices, last_page_len, 4, 2, 128, 16)
    assert spies[0].record_calls == 1
    assert spies[0].pending is True

    # Second plan uses lazy slot 1, leaving slot 0 undisturbed.
    w.plan(indptr, indices, last_page_len, 4, 2, 128, 16)
    assert seen_pin_bufs[1] is not seen_pin_bufs[0]
    assert spies[1].record_calls == 1
    assert spies[0].sync_calls == 0

    # Third plan wraps back to slot 0 and synchronizes pending spy 0.
    w.plan(indptr, indices, last_page_len, 4, 2, 128, 16)
    assert seen_pin_bufs[2] is seen_pin_bufs[0]
    assert spies[0].sync_calls == 1

    # reset_workspace_buffer drains pending spy 1 and drops slot 1.
    w.reset_workspace_buffer(
        torch.empty(128, dtype=torch.uint8), torch.empty(128, dtype=torch.uint8)
    )
    assert spies[1].sync_calls == 1
    assert w._pin_plan_pool._buffers[1] is None

    # __del__ drains pending events.
    spies[0].pending = True
    prev_sync = spies[0].sync_calls
    w.__del__()
    assert spies[0].sync_calls == prev_sync + 1


def test_batch_pod_wrapper_cpu_event_spy_and_exception_cleanup(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: "stream")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    w = BatchPODWithPagedKVCacheWrapper.__new__(BatchPODWithPagedKVCacheWrapper)
    w._kv_layout = "NHD"
    w._float_workspace_buffer_p = torch.empty(128, dtype=torch.uint8)
    w._float_workspace_buffer_d = torch.empty(128, dtype=torch.uint8)
    w.device = torch.device("cpu")
    w._int_workspace_buffer_p = torch.empty(64, dtype=torch.uint8)
    w._int_workspace_buffer_d = torch.empty(64, dtype=torch.uint8)
    w._pin_plan_pool_p = _PinnedPlanBufferPool(w.device, (64,), torch.uint8)
    w._pin_plan_pool_d = _PinnedPlanBufferPool(w.device, (64,), torch.uint8)
    w._pin_memory_int_workspace_buffer_p = w._pin_plan_pool_p.active_buffer
    w._pin_memory_int_workspace_buffer_d = w._pin_plan_pool_d.active_buffer
    w._use_tensor_cores = True
    w._use_cuda_graph = False
    spies_p = _install_event_spies(w._pin_plan_pool_p)
    spies_d = _install_event_spies(w._pin_plan_pool_d)

    class _StubBatchPodModule:
        def __init__(self):
            self.calls = 0
            self.fail_on_call = 2

        def plan(self, *args):
            self.calls += 1
            if self.calls == self.fail_on_call:
                raise RuntimeError("prefill stage failed")
            return [0] * 16

    w._jit_module = None
    w._cached_module = _StubBatchPodModule()

    import flashinfer.pod as pod_mod

    monkeypatch.setattr(
        pod_mod, "get_batch_prefill_module", lambda *a: w._cached_module
    )
    qo_indptr = torch.tensor([0, 2], dtype=torch.int32)
    kv_indptr = torch.tensor([0, 1], dtype=torch.int32)
    kv_indices = torch.tensor([0], dtype=torch.int32)
    last_page_len = torch.tensor([2], dtype=torch.int32)

    with pytest.raises(RuntimeError, match="prefill stage failed"):
        w.plan(
            qo_indptr,
            kv_indptr,
            kv_indices,
            last_page_len,
            qo_indptr,
            kv_indptr,
            kv_indices,
            last_page_len,
            4,
            2,
            128,
            16,
        )
    # Both decode and failing prefill recorded their slot 0 events.
    assert spies_d[0].record_calls == 1
    assert spies_p[0].record_calls == 1

    # Next two plans rotate both pools and sync pending slot 0 on third call.
    w._cached_module.fail_on_call = -1
    for _ in range(2):
        w.plan(
            qo_indptr,
            kv_indptr,
            kv_indices,
            last_page_len,
            qo_indptr,
            kv_indptr,
            kv_indices,
            last_page_len,
            4,
            2,
            128,
            16,
        )
    assert spies_d[0].sync_calls == 1
    assert spies_p[0].sync_calls == 1

    spies_d[1].pending = True
    spies_p[1].pending = True
    w.__del__()
    assert spies_d[1].sync_calls == 1
    assert spies_p[1].sync_calls == 1


def test_block_sparse_cake_zero_allocation_and_cpu_event_spy(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: "stream")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    # 1. Cake zero-allocation invariant in both __init__ and reset_workspace_buffer()
    ws = torch.empty((1,), dtype=torch.uint8)
    cake_bsa = BlockSparseAttentionWrapper(ws, backend="cake")
    assert cake_bsa._int_workspace_buffer.numel() == 0
    assert cake_bsa._pin_memory_int_workspace_buffer.numel() == 0
    assert not cake_bsa._pin_memory_int_workspace_buffer.is_pinned()
    assert cake_bsa._pin_plan_pool._buffers[1] is None
    assert cake_bsa._pin_plan_pool._events is None

    cake_bsa.reset_workspace_buffer(
        torch.empty((1,), dtype=torch.uint8), torch.empty((0,), dtype=torch.uint8)
    )
    assert cake_bsa._pin_memory_int_workspace_buffer.numel() == 0
    assert not cake_bsa._pin_memory_int_workspace_buffer.is_pinned()
    assert cake_bsa._pin_plan_pool._buffers[1] is None

    cake_vbsa = VariableBlockSparseAttentionWrapper(ws, backend="cake")
    assert cake_vbsa._pin_plan_pool is None
    cake_vbsa.reset_workspace_buffer(
        torch.empty((1,), dtype=torch.uint8), torch.empty((0,), dtype=torch.uint8)
    )
    assert cake_vbsa._pin_plan_pool is None

    # 2. BlockSparseAttentionWrapper CUDA-core (R=1, C=1) & tensor-core (R=16, C=16)
    import flashinfer.sparse as sparse_mod

    class _StubSparseModule:
        def __init__(self):
            self.pin_bufs = []
            self.fail_next = False

        def plan(self, *args):
            self.pin_bufs.append(args[2])
            if self.fail_next:
                self.fail_next = False
                raise RuntimeError("sparse plan error")
            return [0] * 16

    stub_mod = _StubSparseModule()
    monkeypatch.setattr(sparse_mod, "get_batch_decode_module", lambda *a: stub_mod)
    monkeypatch.setattr(sparse_mod, "get_batch_prefill_module", lambda *a: stub_mod)

    bsa = BlockSparseAttentionWrapper(
        torch.empty(128, dtype=torch.uint8), backend="fa2"
    )
    spies = _install_event_spies(bsa._pin_plan_pool)
    indptr = torch.tensor([0, 1], dtype=torch.int32)
    indices = torch.tensor([0], dtype=torch.int32)

    # CUDA-core branch: exception still records event, next call rotates, 3rd syncs
    stub_mod.fail_next = True
    with pytest.raises(RuntimeError, match="sparse plan error"):
        bsa.plan(indptr, indices, 16, 16, 1, 1, 4, 2, 128)
    assert spies[0].record_calls == 1

    # Tensor-core branch uses slot 1
    bsa.plan(indptr, indices, 16, 16, 16, 16, 4, 2, 128)
    assert stub_mod.pin_bufs[1] is not stub_mod.pin_bufs[0]
    assert spies[1].record_calls == 1

    # Third plan syncs pending slot 0
    bsa.plan(indptr, indices, 16, 16, 16, 16, 4, 2, 128)
    assert stub_mod.pin_bufs[2] is stub_mod.pin_bufs[0]
    assert spies[0].sync_calls == 1

    bsa.reset_workspace_buffer(
        torch.empty(128, dtype=torch.uint8), torch.empty(128, dtype=torch.uint8)
    )
    assert spies[0].sync_calls == 2
    assert spies[1].sync_calls == 1
    spies[0].pending = True
    bsa.__del__()
    assert spies[0].sync_calls == 3

    # 3. VariableBlockSparseAttentionWrapper
    stub_var_mod = _StubSparseModule()
    monkeypatch.setattr(sparse_mod, "get_batch_prefill_module", lambda *a: stub_var_mod)
    vbsa = VariableBlockSparseAttentionWrapper(
        torch.empty(128, dtype=torch.uint8), backend="fa2"
    )
    vspies = _install_event_spies(vbsa._pin_plan_pool)
    block_mask = torch.ones((2, 1, 1), dtype=torch.bool)
    row_sz = torch.tensor([[16], [16]], dtype=torch.int32)
    col_sz = torch.tensor([[16], [16]], dtype=torch.int32)

    stub_var_mod.fail_next = True
    with pytest.raises(RuntimeError, match="sparse plan error"):
        vbsa.plan(block_mask, row_sz, col_sz, 4, 2, 128)
    assert vspies[0].record_calls == 1

    vbsa.plan(block_mask, row_sz, col_sz, 4, 2, 128)
    vbsa.plan(block_mask, row_sz, col_sz, 4, 2, 128)
    assert stub_var_mod.pin_bufs[2] is stub_var_mod.pin_bufs[0]
    assert vspies[0].sync_calls == 1

    vbsa.reset_workspace_buffer(
        torch.empty(128, dtype=torch.uint8), torch.empty(128, dtype=torch.uint8)
    )
    assert vspies[0].sync_calls == 2
    assert vspies[1].sync_calls == 1
    vspies[0].pending = True
    vbsa.__del__()
    assert vspies[0].sync_calls == 3


def test_batch_attention_cpu_event_spy_and_exception_cleanup(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: "stream")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    import flashinfer.attention._core as core_mod

    class _StubBatchAttnModule:
        def __init__(self):
            self.pin_bufs = []
            self.fail_next = False

        def plan(self, *args):
            self.pin_bufs.append(args[2])
            if self.fail_next:
                self.fail_next = False
                raise RuntimeError("batch attn plan failed")
            return [0] * 8

    stub_mod = _StubBatchAttnModule()
    monkeypatch.setattr(core_mod, "get_holistic_attention_module", lambda *a: stub_mod)

    ba = BatchAttention(kv_layout="NHD", device="cpu")
    spies = _install_event_spies(ba._pin_plan_pool)

    qo_indptr = torch.tensor([0, 2], dtype=torch.int32)
    kv_indptr = torch.tensor([0, 1], dtype=torch.int32)
    kv_indices = torch.tensor([0], dtype=torch.int32)
    kv_len = torch.tensor([16], dtype=torch.int32)

    stub_mod.fail_next = True
    with pytest.raises(RuntimeError, match="batch attn plan failed"):
        ba.plan(qo_indptr, kv_indptr, kv_indices, kv_len, 4, 2, 128, 128, 16)
    assert spies[0].record_calls == 1
    assert ba.page_locked_int_workspace_buffer is stub_mod.pin_bufs[0]

    ba.plan(qo_indptr, kv_indptr, kv_indices, kv_len, 4, 2, 128, 128, 16)
    assert ba.page_locked_int_workspace_buffer is stub_mod.pin_bufs[1]
    assert stub_mod.pin_bufs[1] is not stub_mod.pin_bufs[0]

    ba.plan(qo_indptr, kv_indptr, kv_indices, kv_len, 4, 2, 128, 128, 16)
    assert stub_mod.pin_bufs[2] is stub_mod.pin_bufs[0]
    assert spies[0].sync_calls == 1

    spies[1].pending = True
    ba.__del__()
    assert spies[1].sync_calls == 1


def test_batch_attention_pool_binds_workspace_device(monkeypatch):
    import flashinfer.attention._core as core_mod

    seen_devices = []
    sentinel_buf = torch.empty(0, dtype=torch.uint8)

    class _FakeWorkspace:
        device = torch.device("cuda", 0)
        shape = (16,)
        dtype = torch.uint8

    monkeypatch.setattr(torch, "empty", lambda *a, **kw: _FakeWorkspace())

    class _SpyPool:
        def __init__(self, device, shape, dtype):
            seen_devices.append(device)
            self.active_buffer = sentinel_buf

        def cleanup_for_del(self):
            pass

    monkeypatch.setattr(core_mod, "_PinnedPlanBufferPool", _SpyPool)
    ba = BatchAttention(kv_layout="NHD", device="cuda")
    assert seen_devices == [torch.device("cuda", 0)]
    assert ba.page_locked_int_workspace_buffer is sentinel_buf


def test_mla_fa_mechanics_modern_no_alloc_and_legacy_event_spy(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: "stream")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    import flashinfer.mla._batch_mla._backends._fa_common as fa_common

    monkeypatch.setattr(fa_common, "_validate_generated_fa_plan", lambda **k: None)
    monkeypatch.setattr(fa_common, "_validate_fa_plan_workload", lambda *a: None)
    monkeypatch.setattr(fa_common, "get_device_sm_count", lambda _d: 1)

    def _make_mech():
        return _BatchMLAGeneratedFaMechanics(
            backend="fa2",
            float_workspace_buffer=torch.empty(128, dtype=torch.uint8),
            use_cuda_graph=False,
            qo_indptr_buf=None,
            kv_indptr_buf=None,
            kv_indices_buf=None,
            kv_len_arr_buf=None,
            int_workspace_buffer=torch.empty(64, dtype=torch.uint8),
            pin_memory_int_workspace_buffer=torch.empty(64, dtype=torch.uint8),
        )

    plan_kwargs = dict(
        qo_indptr=torch.tensor([0, 1], dtype=torch.int32),
        kv_indptr=torch.tensor([0, 1], dtype=torch.int32),
        kv_indices=torch.tensor([0], dtype=torch.int32),
        kv_len_arr=torch.tensor([1], dtype=torch.int32),
        num_heads=4,
        head_dim_ckv=64,
        page_size=1,
        causal=False,
        sm_scale=1.0,
        q_data_type=torch.float16,
        kv_data_type=torch.float16,
        use_profiler=False,
    )

    # 1. Modern plan_with_staged_workspace_bytes path leaves slot 1 and events None
    class _ModernModule:
        def plan_with_staged_workspace_bytes(self, *args):
            return [0] * 4, 8

    modern_mod = _ModernModule()
    mech_modern = _make_mech()
    for _ in range(3):
        mech_modern._plan_generated_fa(module_loader=lambda: modern_mod, **plan_kwargs)
    assert mech_modern._pin_plan_pool._buffers[1] is None
    assert mech_modern._pin_plan_pool._events is None
    mech_modern.__del__()

    # 2. Legacy plan() path rotates slots, waits on pending spy, and records in finally
    class _LegacyModule:
        def __init__(self):
            self.pin_bufs = []
            self.fail_next = False

        def plan(self, *args):
            self.pin_bufs.append(args[2])
            if self.fail_next:
                self.fail_next = False
                raise RuntimeError("legacy mla plan failure")
            return [0] * 4

    legacy_mod = _LegacyModule()
    mech_legacy = _make_mech()
    spies = _install_event_spies(mech_legacy._pin_plan_pool)

    legacy_mod.fail_next = True
    with pytest.raises(RuntimeError, match="legacy mla plan failure"):
        mech_legacy._plan_generated_fa(module_loader=lambda: legacy_mod, **plan_kwargs)
    assert spies[0].record_calls == 1

    mech_legacy._plan_generated_fa(module_loader=lambda: legacy_mod, **plan_kwargs)
    assert legacy_mod.pin_bufs[1] is not legacy_mod.pin_bufs[0]
    mech_legacy._plan_generated_fa(module_loader=lambda: legacy_mod, **plan_kwargs)
    assert legacy_mod.pin_bufs[2] is legacy_mod.pin_bufs[0]
    assert spies[0].sync_calls == 1

    spies[1].pending = True
    mech_legacy.__del__()
    assert spies[1].sync_calls == 1


# ---------------------------------------------------------------------------
# Real SM86 GPU async-H2D overlap and CUDA graph capture tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_pod_async_double_buffer_overlap_and_cuda_graph_capture():
    dev = torch.device("cuda:0")
    num_qo_heads, num_kv_heads, head_dim, page_size = 16, 8, 128, 16
    num_pages = 512
    kv_data = torch.randn(
        num_pages, 2, page_size, num_kv_heads, head_dim, dtype=torch.float16, device=dev
    )
    q_p = torch.randn(64, num_qo_heads, head_dim, dtype=torch.float16, device=dev)
    k_p = torch.randn(64, num_kv_heads, head_dim, dtype=torch.float16, device=dev)
    v_p = torch.randn(64, num_kv_heads, head_dim, dtype=torch.float16, device=dev)

    batch_a = 8
    pages_a = 32
    indptr_a = torch.arange(batch_a + 1, dtype=torch.int32) * pages_a
    indices_a = (torch.arange(batch_a * pages_a, dtype=torch.int32) % num_pages).to(dev)
    last_a = torch.full((batch_a,), page_size, dtype=torch.int32)
    q_d_a = torch.randn(
        batch_a, num_qo_heads, head_dim, dtype=torch.float16, device=dev
    )

    indptr_b = torch.tensor([0, 1], dtype=torch.int32)
    indices_b = torch.tensor([7], dtype=torch.int32, device=dev)
    last_b = torch.tensor([4], dtype=torch.int32)

    ws = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=dev)
    pod = PODWithPagedKVCacheWrapper(ws, "NHD")
    pod.plan(
        indptr_a,
        indices_a,
        last_a,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        data_type=torch.float16,
        q_data_type=torch.float16,
    )
    ref_p, ref_d = pod.run(q_p, k_p, v_p, q_d_a, kv_data, causal_p=True)
    torch.cuda.synchronize()

    for _ in range(3):
        torch.cuda._sleep(200_000_000)
        pod.plan(
            indptr_a,
            indices_a,
            last_a,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            data_type=torch.float16,
            q_data_type=torch.float16,
        )
        out_p, out_d = pod.run(q_p, k_p, v_p, q_d_a, kv_data, causal_p=True)
        slot_a = (pod._pin_plan_pool._idx - 1) % 2
        assert not pod._pin_plan_pool._events[slot_a].query()
        pod.plan(
            indptr_b,
            indices_b,
            last_b,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            data_type=torch.float16,
            q_data_type=torch.float16,
        )
        torch.cuda.synchronize()
        assert torch.allclose(out_p, ref_p, atol=1e-3, rtol=1e-3)
        assert torch.allclose(out_d, ref_d, atol=1e-3, rtol=1e-3)

    # Deleting a planned wrapper during active CUDA graph capture must not fail
    # or invalidate capture.
    captured_pod = PODWithPagedKVCacheWrapper(ws, "NHD")
    captured_pod.plan(
        indptr_a,
        indices_a,
        last_a,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        data_type=torch.float16,
        q_data_type=torch.float16,
    )
    g = torch.cuda.CUDAGraph()
    buf = torch.ones((4,), dtype=torch.float32, device=dev)
    with torch.cuda.graph(g):
        del captured_pod
        gc.collect()
        buf.add_(1.0)
    g.replay()
    torch.cuda.synchronize()
    assert torch.allclose(buf, torch.full((4,), 2.0, device=dev))

    # Full POD CUDA graph wrapper capture + replay
    indptr_g = torch.zeros(batch_a + 1, dtype=torch.int32, device=dev)
    indices_g = torch.zeros(batch_a * pages_a, dtype=torch.int32, device=dev)
    last_g = torch.ones(batch_a, dtype=torch.int32, device=dev)
    pod_g = PODWithPagedKVCacheWrapper(
        ws,
        "NHD",
        use_cuda_graph=True,
        paged_kv_indptr_buffer=indptr_g,
        paged_kv_indices_buffer=indices_g,
        paged_kv_last_page_len_buffer=last_g,
    )
    pod_g.plan(
        indptr_a.to(dev),
        indices_a,
        last_a.to(dev),
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        data_type=torch.float16,
        q_data_type=torch.float16,
    )
    g_pod = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_pod):
        out_gp, out_gd = pod_g.run(q_p, k_p, v_p, q_d_a, kv_data, causal_p=True)
    g_pod.replay()
    torch.cuda.synchronize()
    assert torch.allclose(out_gp, ref_p, atol=1e-3, rtol=1e-3)
    assert torch.allclose(out_gd, ref_d, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("block_sz", [1, 16])
def test_block_sparse_async_double_buffer_overlap(block_sz, monkeypatch):
    dev = torch.device("cuda:0")
    num_qo_heads, num_kv_heads, head_dim = 8, 4, 128
    M = 256
    N = 256
    num_rows = M // block_sz
    num_cols = N // block_sz

    # Plan A: dense first half of columns (pinned host metadata avoids GPU sync in plan())
    indptr_a = (
        torch.arange(num_rows + 1, dtype=torch.int32) * (num_cols // 2)
    ).pin_memory()
    indices_a = (
        torch.arange(num_cols // 2, dtype=torch.int32).repeat(num_rows).pin_memory()
    )

    # Plan B: single column per row (different metadata)
    indptr_b = torch.arange(num_rows + 1, dtype=torch.int32).pin_memory()
    indices_b = torch.full((num_rows,), num_cols - 1, dtype=torch.int32).pin_memory()

    q = torch.randn(M, num_qo_heads, head_dim, dtype=torch.float16, device=dev)
    k = torch.randn(N, num_kv_heads, head_dim, dtype=torch.float16, device=dev)
    v = torch.randn(N, num_kv_heads, head_dim, dtype=torch.float16, device=dev)

    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
    bsa = BlockSparseAttentionWrapper(ws, backend="auto")
    bsa.plan(
        indptr_a,
        indices_a,
        M,
        N,
        block_sz,
        block_sz,
        num_qo_heads,
        num_kv_heads,
        head_dim,
    )
    ref = bsa.run(q, k, v)
    torch.cuda.synchronize()

    for _ in range(3):
        # The tensor-core branch copies kv_lens_arr_host into the write-only
        # CUDA _kv_lens_buffer without non_blocking=True, which would drain the
        # stream before plan B writes the host slot. Redirect to a CPU tensor
        # during the overlap window so plan A's H2D copy stays pending.
        with monkeypatch.context() as m:
            m.setattr(
                bsa,
                "_kv_lens_buffer",
                torch.empty(
                    bsa._kv_lens_buffer.shape,
                    dtype=bsa._kv_lens_buffer.dtype,
                    device="cpu",
                ),
            )
            torch.cuda._sleep(200_000_000)
            bsa.plan(
                indptr_a,
                indices_a,
                M,
                N,
                block_sz,
                block_sz,
                num_qo_heads,
                num_kv_heads,
                head_dim,
            )
            out = bsa.run(q, k, v)
            slot_a = (bsa._pin_plan_pool._idx - 1) % 2
            assert not bsa._pin_plan_pool._events[slot_a].query()
            bsa.plan(
                indptr_b,
                indices_b,
                M,
                N,
                block_sz,
                block_sz,
                num_qo_heads,
                num_kv_heads,
                head_dim,
            )
        torch.cuda.synchronize()
        assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_variable_block_sparse_async_double_buffer_overlap(monkeypatch):
    dev = torch.device("cuda:0")
    num_qo_heads, num_kv_heads, head_dim = 4, 2, 128

    mask_a = torch.ones((num_kv_heads, 4, 4), dtype=torch.bool)
    row_a = torch.full((num_kv_heads, 4), 16, dtype=torch.int32)
    col_a = torch.full((num_kv_heads, 4), 16, dtype=torch.int32)

    mask_b = torch.eye(4, dtype=torch.bool).unsqueeze(0).expand(num_kv_heads, 4, 4)
    row_b = torch.full((num_kv_heads, 4), 16, dtype=torch.int32)
    col_b = torch.full((num_kv_heads, 4), 16, dtype=torch.int32)

    q = torch.randn(num_qo_heads, 64, head_dim, dtype=torch.float16, device=dev)
    k = torch.randn(num_kv_heads, 64, head_dim, dtype=torch.float16, device=dev)
    v = torch.randn(num_kv_heads, 64, head_dim, dtype=torch.float16, device=dev)

    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
    vbsa = VariableBlockSparseAttentionWrapper(ws, backend="auto")
    vbsa.plan(mask_a, row_a, col_a, num_qo_heads, num_kv_heads, head_dim)
    ref = vbsa.run(q, k, v)
    torch.cuda.synchronize()

    for _ in range(3):
        # Metadata is already on CPU, so the unconditional torch.cuda.synchronize()
        # and the synchronous copy into the write-only _kv_lens_buffer in
        # VariableBlockSparseAttentionWrapper.plan() (sparse.py:2056, 2105) can be
        # bypassed in this window so plan A's H2D copy stays pending when plan B runs.
        with monkeypatch.context() as m:
            m.setattr(torch.cuda, "synchronize", lambda *a, **kw: None)
            m.setattr(
                vbsa,
                "_kv_lens_buffer",
                torch.empty(
                    vbsa._kv_lens_buffer.shape,
                    dtype=vbsa._kv_lens_buffer.dtype,
                    device="cpu",
                ),
            )
            torch.cuda._sleep(200_000_000)
            vbsa.plan(mask_a, row_a, col_a, num_qo_heads, num_kv_heads, head_dim)
            out = vbsa.run(q, k, v)
            slot_a = (vbsa._pin_plan_pool._idx - 1) % 2
            assert not vbsa._pin_plan_pool._events[slot_a].query()
            vbsa.plan(mask_b, row_b, col_b, num_qo_heads, num_kv_heads, head_dim)
        torch.cuda.synchronize()
        assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_batch_attention_async_double_buffer_overlap_and_dealloc(monkeypatch):
    dev = torch.device("cuda:0")
    num_qo_heads, num_kv_heads, head_dim, page_size = 8, 2, 64, 16
    num_pages = 256
    kv_data = torch.randn(
        num_pages, 2, page_size, num_kv_heads, head_dim, dtype=torch.float16, device=dev
    )

    batch_a, q_len_a, kv_len_a = 8, 16, 256
    pages_per_a = kv_len_a // page_size
    qo_a = (torch.arange(batch_a + 1, dtype=torch.int32) * q_len_a).pin_memory()
    kv_a = (torch.arange(batch_a + 1, dtype=torch.int32) * pages_per_a).pin_memory()
    idx_a = (torch.arange(batch_a * pages_per_a, dtype=torch.int32) % num_pages).to(dev)
    len_a = torch.full((batch_a,), kv_len_a, dtype=torch.int32).pin_memory()
    q_a = torch.randn(
        batch_a * q_len_a, num_qo_heads, head_dim, dtype=torch.float16, device=dev
    )

    qo_b = torch.tensor([0, 1], dtype=torch.int32).pin_memory()
    kv_b = torch.tensor([0, 1], dtype=torch.int32).pin_memory()
    idx_b = torch.tensor([3], dtype=torch.int32, device=dev)
    len_b = torch.tensor([4], dtype=torch.int32).pin_memory()

    ba = BatchAttention(kv_layout="NHD", device="cuda:0")
    ba.plan(
        qo_a,
        kv_a,
        idx_a,
        len_a,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        head_dim,
        page_size,
        causal=True,
        q_data_type=torch.float16,
        kv_data_type=torch.float16,
    )
    ref, _ = ba.run(q_a, kv_data)
    torch.cuda.synchronize()

    for _ in range(3):
        # Metadata is already on CPU, so the unconditional torch.cuda.synchronize()
        # in BatchAttention.plan() can be skipped in this window to overlap plan B
        # while plan A's H2D copy is still pending.
        with monkeypatch.context() as m:
            m.setattr(torch.cuda, "synchronize", lambda *a, **kw: None)
            torch.cuda._sleep(200_000_000)
            ba.plan(
                qo_a,
                kv_a,
                idx_a,
                len_a,
                num_qo_heads,
                num_kv_heads,
                head_dim,
                head_dim,
                page_size,
                causal=True,
                q_data_type=torch.float16,
                kv_data_type=torch.float16,
            )
            out, _ = ba.run(q_a, kv_data)
            slot_a = (ba._pin_plan_pool._idx - 1) % 2
            assert not ba._pin_plan_pool._events[slot_a].query()
            ba.plan(
                qo_b,
                kv_b,
                idx_b,
                len_b,
                num_qo_heads,
                num_kv_heads,
                head_dim,
                head_dim,
                page_size,
                causal=True,
                q_data_type=torch.float16,
                kv_data_type=torch.float16,
            )
        torch.cuda.synchronize()
        assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)

    # Wrapper deallocation overlap
    ba_del = BatchAttention(kv_layout="NHD", device="cuda:0")
    with monkeypatch.context() as m:
        m.setattr(torch.cuda, "synchronize", lambda *a, **kw: None)
        torch.cuda._sleep(200_000_000)
        ba_del.plan(
            qo_a,
            kv_a,
            idx_a,
            len_a,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            head_dim,
            page_size,
            causal=True,
            q_data_type=torch.float16,
            kv_data_type=torch.float16,
        )
        out_del, _ = ba_del.run(q_a, kv_data)
        slot_del = (ba_del._pin_plan_pool._idx - 1) % 2
        assert not ba_del._pin_plan_pool._events[slot_del].query()
        del ba_del
        gc.collect()
    torch.cuda.synchronize()
    assert torch.allclose(out_del, ref, atol=1e-3, rtol=1e-3)
