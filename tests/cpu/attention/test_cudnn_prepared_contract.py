# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Host-only contracts shared by public and prepared cuDNN execution."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from flashinfer.cudnn import decode, prefill
from flashinfer.cudnn.utils import supports_ordered_cudnn_execution


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend", [92300, 92400, 92500, 92700])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("explicit_q", [False, True])
def test_paged_explicit_lengths_preserve_token_origins_on_cudnn924(
    monkeypatch, backend, dtype, bounded, explicit_q
):
    monkeypatch.setattr(prefill, "CUDNN_AVAILABLE", True)
    monkeypatch.setattr(
        prefill,
        "cudnn",
        SimpleNamespace(__version__="1.32.0", backend_version=lambda: backend),
    )
    monkeypatch.setattr(prefill, "_cudnn_supports_bounded_ragged", lambda **kw: True)
    prefill._cudnn_supports_direct_seqlens.cache_clear()
    try:
        q_offsets = torch.tensor([0, 128, 256], dtype=torch.int32)
        o_offsets = torch.tensor([1, 130, 260], dtype=torch.int32)
        stats_offsets = torch.tensor([2, 132, 264], dtype=torch.int32)
        q_lengths = torch.tensor([96, 112], dtype=torch.int32) if explicit_q else None
        kv_lengths = torch.tensor([4093, 2053], dtype=torch.int32)
        metadata = prefill._PrefillMetadata(
            128,
            4096,
            True,
            True,
            actual_seq_lens_q=q_lengths,
            actual_seq_lens_kv=kv_lengths,
            batch_offsets_q=q_offsets,
            batch_offsets_o=o_offsets,
            batch_offsets_stats=stats_offsets,
            block_tables=torch.empty((2, 256), dtype=torch.int32),
            max_total_num_rows=384,
            _bounded_paged=bounded,
        ).resolve_from_plan(dtype, 32, 8, 128, 128, token_strides=(12288, None, None))
        direct = backend >= 92500 or (backend == 92400 and explicit_q)
        assert metadata._token_offsets is direct
        assert metadata.actual_seq_lens_kv is kv_lengths
        if explicit_q:
            assert metadata.actual_seq_lens_q is q_lengths
            assert metadata.cu_seq_lens_q is None
        elif direct:
            assert metadata.cu_seq_lens_q is q_offsets
        for name, offsets, stride in (
            ("batch_offsets_q", q_offsets, 12288),
            ("batch_offsets_o", o_offsets, 4096),
            ("batch_offsets_stats", stats_offsets, 32),
        ):
            resolved = getattr(metadata, name)
            if direct:
                assert resolved is offsets
            else:
                torch.testing.assert_close(resolved, offsets * stride)
        assert metadata.max_total_num_rows == (384 if direct else None)
        # The new prepared path must not advertise generic mixed or FP8 support.
        assert prefill._cudnn_supports_direct_seqlens(dtype, mixed=True) == (
            backend >= 92500
        )
        for fp8 in (torch.float8_e4m3fn, torch.float8_e5m2):
            assert prefill._cudnn_supports_direct_seqlens(fp8) == (backend >= 92500)
    finally:
        prefill._cudnn_supports_direct_seqlens.cache_clear()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "backend,native,runtime,expected",
    [
        (92300, True, True, False),
        (92400, True, True, True),
        (92500, True, True, True),
        (92600, True, True, True),
        (92700, False, True, False),
        (92700, True, False, False),
        (92700, True, True, True),
    ],
)
def test_paged_auto_requires_qualified_runtime(
    monkeypatch, backend, native, runtime, expected
):
    monkeypatch.setattr(prefill, "CUDNN_AVAILABLE", True)
    monkeypatch.setattr(
        prefill,
        "cudnn",
        SimpleNamespace(
            __version__="1.32.0",
            backend_version=lambda: backend,
            _pybind_module=SimpleNamespace(
                _SdpaThdBinder=SimpleNamespace(supports_paged_packed_split=native)
            ),
        ),
    )
    monkeypatch.setattr(
        prefill, "cudnn_frontend_frost_runtime_available", lambda: runtime
    )
    prefill._cudnn_supports_paged_auto.cache_clear()
    try:
        assert prefill._cudnn_supports_paged_auto() is expected
    finally:
        prefill._cudnn_supports_paged_auto.cache_clear()


@pytest.mark.cpu_only
def test_attention_handle_binds_current_stream_by_device(monkeypatch):
    import concurrent.futures
    import contextlib
    import itertools
    import threading
    from flashinfer.cudnn import utils

    current = threading.local()
    handles, bound, queries, contexts, seeded = itertools.count(1), [], [], [], []

    def raw_stream(index):
        queries.append(index)
        return current.stream

    @contextlib.contextmanager
    def device_context(device):
        contexts.append(device)
        yield

    backend = SimpleNamespace(
        create_handle=lambda: next(handles),
        destroy_handle=lambda handle: None,
        set_stream=lambda handle, stream: bound.append((handle, stream)),
    )
    monkeypatch.setattr(utils, "_attention_handles", threading.local())
    monkeypatch.setattr(utils, "_get_current_raw_stream", raw_stream)
    monkeypatch.setattr(utils, "seed_cudnn_frontend_bundles", seeded.append)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", device_context)
    device = torch.device("cuda", 1)
    current.stream = 101
    first = utils.get_cudnn_attention_handle(backend, device=device)
    assert bound[-1] == (first, 101) and queries[-1] == 1
    current.stream = 202
    assert utils.get_cudnn_attention_handle(backend, device=device) == first
    assert bound[-1] == (first, 202)
    second = utils.get_cudnn_attention_handle(backend, device=torch.device("cuda", 0))
    assert second != first and queries[-1] == 0
    assert contexts == [device, torch.device("cuda", 0)]
    # Each new handle seeds the bundle for the device it was requested on.
    assert seeded == [1, 0]

    # An explicit Stream remains authoritative, independent of current state.
    explicit = SimpleNamespace(device=device, cuda_stream=303)
    assert utils.get_cudnn_attention_handle(backend, explicit) == first
    assert bound[-1] == (first, 303)

    def other_thread():
        current.stream = 404
        return utils.get_cudnn_attention_handle(backend, device=device)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        other = pool.submit(other_thread).result()
    assert other not in (first, second) and bound[-1] == (other, 404)
    assert utils.get_cudnn_attention_handle(backend, device=device) == first
    assert bound[-1] == (first, 202)
    with pytest.raises(ValueError, match="either stream or device"):
        utils.get_cudnn_attention_handle(backend, explicit, device=device)


@pytest.mark.cpu_only
@pytest.mark.parametrize("fallback", ["cold", "missing", "implicit", "default"])
def test_attention_handle_keeps_torch_stream_fallback(monkeypatch, fallback):
    import contextlib
    import threading
    from flashinfer.cudnn import utils

    calls = []
    resolved = torch.device("cuda", 1)
    requested = (
        None
        if fallback == "default"
        else torch.device("cuda")
        if fallback == "implicit"
        else resolved
    )

    def current_stream(device):
        calls.append(device)
        return SimpleNamespace(device=resolved, cuda_stream=515)

    def raw_stream(index):
        raise AssertionError("fallback must retain Torch lazy-init/device resolution")

    bound, seeded = [], []
    backend = SimpleNamespace(
        create_handle=lambda: 17,
        destroy_handle=lambda handle: None,
        set_stream=lambda handle, stream: bound.append((handle, stream)),
    )
    monkeypatch.setattr(utils, "_attention_handles", threading.local())
    monkeypatch.setattr(
        utils, "_get_current_raw_stream", None if fallback == "missing" else raw_stream
    )
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: fallback != "cold")
    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(utils, "seed_cudnn_frontend_bundles", seeded.append)
    assert utils.get_cudnn_attention_handle(backend, device=requested) == 17
    expected_index = 1 if fallback in ("cold", "missing") else None
    assert calls == [expected_index] and bound == [(17, 515)] and seeded == [1]
    assert set(utils._attention_handles.handles) == {resolved}


@pytest.mark.cpu_only
def test_ordered_execution_feature_detection():
    class Legacy:
        def execute(self, tensor_dict, workspace=None, handle=None):
            pass

    class Ordered:
        def execute(self, tensors, workspace=None, handle=None, tensor_uids=None):
            pass

    assert not supports_ordered_cudnn_execution(Legacy)
    assert supports_ordered_cudnn_execution(Ordered)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "features,mla,d128",
    [
        ({}, False, False),
        ({"supports_nonpaged_packed_split": True}, True, False),
        ({"supports_nonpaged_d128_packed_split": True}, False, True),
        (
            {
                "supports_nonpaged_packed_split": True,
                "supports_nonpaged_d128_packed_split": True,
            },
            True,
            True,
        ),
    ],
)
def test_bounded_ragged_requires_matching_native_feature(
    monkeypatch, features, mla, d128
):
    """A native MLA executor does not establish D128 packed-split support."""
    monkeypatch.setattr(prefill, "CUDNN_AVAILABLE", True)
    monkeypatch.setattr(
        prefill,
        "cudnn",
        SimpleNamespace(
            __version__="1.32.0",
            _pybind_module=SimpleNamespace(_SdpaThdBinder=SimpleNamespace(**features)),
        ),
    )
    prefill._cudnn_supports_bounded_ragged.cache_clear()
    try:
        assert prefill._cudnn_supports_bounded_ragged() is mla
        assert prefill._cudnn_supports_bounded_ragged(d128=True) is d128
        monkeypatch.setattr(
            prefill, "_cudnn_supports_direct_seqlens", lambda *a, **kw: True
        )
        indptr = torch.tensor([0, 16], dtype=torch.int32)
        for head_dim, supported in ((192, mla), (128, d128)):
            metadata = prefill._PrefillMetadata(
                16,
                2048,
                True,
                False,
                batch_offsets_q=indptr,
                batch_offsets_k=indptr,
                max_total_num_rows=64,
            ).resolve_from_plan(torch.bfloat16, 8, 8, head_dim, 128)
            assert metadata.max_total_num_rows == (64 if supported else None)
    finally:
        prefill._cudnn_supports_bounded_ragged.cache_clear()


@pytest.mark.cpu_only
def test_ordered_execution_errors_are_not_retried(monkeypatch):
    calls = []

    class Graph:
        def execute(self, buffers, **kwargs):
            calls.append((buffers, kwargs))
            raise RuntimeError("invalid binding")

    monkeypatch.setattr(
        decode, "_create_cudnn_handle", lambda stream=None, **kwargs: 17
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: None)
    tensor = torch.empty(1)
    with pytest.raises(RuntimeError, match="invalid binding"):
        decode._execute_decode(
            Graph(),
            tensor,
            tensor,
            tensor,
            tensor,
            None,
            tensor,
            actual_seq_lens_q=tensor,
            actual_seq_lens_kv=tensor,
            block_tables=tensor,
            return_lse=False,
            sinks=None,
            execution_bindings=(1, 2, 3, 1000, 100, 101, 201, 202),
        )
    assert len(calls) == 1
    assert calls[0][1]["handle"] == 17
    assert calls[0][1]["workspace"] is tensor


@pytest.mark.cpu_only
@pytest.mark.parametrize("ordered", [False, True])
def test_planned_prefill_rebinds_tensors_and_metadata(monkeypatch, ordered):
    monkeypatch.setattr(prefill, "_cudnn_supports_shape_override", lambda: False)
    monkeypatch.setattr(
        prefill, "_create_cudnn_handle", lambda stream=None, **kwargs: 23
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: None)
    calls = []

    def execute(buffers, *, tensor_uids=None, **kwargs):
        mapping = (
            dict(zip(tensor_uids, buffers, strict=True))
            if tensor_uids is not None
            else buffers
        )
        calls.append((buffers, mapping, kwargs))
        mapping[1000].copy_(mapping[1])
        mapping[1001].fill_(1)

    class Graph:
        def execute(self, buffers, *, tensor_uids=None, **kwargs):
            execute(buffers, tensor_uids=tensor_uids, **kwargs)

    graph = Graph() if ordered else SimpleNamespace(execute=execute)
    prepared = prefill.CudnnPrefillGraph(
        None, graph, override_cache=None, return_lse=True
    )
    previous = None
    sources = []
    for value in (1, 2):
        indptr = torch.tensor([0, 3], dtype=torch.int32)
        metadata = prefill._PrefillMetadata(
            3,
            3,
            False,
            True,
            cu_seq_lens_q=indptr,
            cu_seq_lens_kv=indptr,
            batch_offsets_q=indptr,
            batch_offsets_o=indptr,
            batch_offsets_k=indptr,
            batch_offsets_v=indptr,
            batch_offsets_stats=indptr,
        )
        q = torch.full((3, 4, 8), float(value))
        out, lse, workspace = torch.empty_like(q), torch.empty(3, 4), torch.empty(8)
        plan = prefill._CudnnPrefillPlan.prepare(metadata, q.dtype, q.device, previous)
        prepared.run_planned(q, q, q, out, lse, workspace, plan=plan, lse_base="ln")
        torch.testing.assert_close(out, q)
        torch.testing.assert_close(lse, torch.ones_like(lse))
        assert calls[-1][1][100].data_ptr() == indptr.data_ptr()
        assert calls[-1][1][1] is q
        assert calls[-1][1][1000] is out
        assert calls[-1][2] == dict(workspace=workspace, handle=23)
        sources.append((q, out, indptr))
        previous = plan
    assert calls[0][0] is not calls[1][0]
    assert isinstance(calls[0][0], list if ordered else dict)
    torch.testing.assert_close(sources[0][1], sources[0][0])


@pytest.fixture
def decode_inputs(monkeypatch):
    monkeypatch.setattr(decode, "CUDNN_AVAILABLE", True)
    q = torch.randn(2, 4, 8, dtype=torch.bfloat16)
    k = torch.randn(2, 2, 16, 8, dtype=q.dtype)
    return (
        q,
        k,
        k.clone(),
        dict(
            actual_seq_lens_kv=torch.full((2, 1, 1, 1), 8, dtype=torch.int32),
            block_tables=torch.tensor([[0], [1]], dtype=torch.int32),
            out=torch.empty_like(q),
            return_lse=True,
            lse=torch.empty(2, 4),
            q_len_per_req=1,
            sinks=torch.arange(4, dtype=torch.float32),
        ),
    )


@pytest.mark.cpu_only
def test_decode_public_allocation_and_copy_prepared_boundary(
    monkeypatch, decode_inputs
):
    q, k, v, kwargs = decode_inputs
    q = torch.stack((q, -q), dim=-1)[..., 0]
    assert q.stride(-1) == 2
    seen = {}

    def execute(pack, **unused):
        seen.update(pack)
        output = pack[decode.UIDs.O_UID.value]
        output.copy_(pack[decode.UIDs.Q_UID.value].view_as(output))
        pack[decode.UIDs.STATS_UID.value].fill_(1)

    monkeypatch.setattr(
        decode,
        "_build_decode_graph",
        lambda **kw: (SimpleNamespace(execute=execute), []),
        raising=False,
    )
    monkeypatch.setattr(
        decode, "_create_cudnn_handle", lambda stream=None, **kwargs: None
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: None)
    out, lse = decode.cudnn_batch_decode_with_kv_cache(
        q,
        k,
        v,
        0.5,
        torch.empty(0),
        max_sequence_kv=8,
        **dict(kwargs, out=None, lse=None),
    )
    torch.testing.assert_close(out, q)
    assert lse.shape == (2, 4)
    assert seen[decode.UIDs.Q_UID.value].stride(-1) == 1
    assert seen[decode.UIDs.SINK_UID.value].shape == (1, 4, 1, 1)
    with pytest.raises(ValueError, match="unit innermost stride"):
        decode.prepare_cudnn_batch_decode(
            q, k, v, 0.5, max_sequence_kv=8, window_left=-1, **kwargs
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "buffer,fault",
    [
        (buffer, fault)
        for buffer in ("out", "lse", "sinks")
        for fault in ("shape", "dtype", "device", "stride")
        if (buffer, fault) != ("sinks", "stride")
    ],
)
def test_decode_public_prepared_share_cold_validation(decode_inputs, buffer, fault):
    q, k, v, kwargs = decode_inputs
    value = kwargs[buffer]
    if fault == "shape":
        value = value[:-1]
    elif fault == "dtype":
        value = value.to(torch.float64)
    elif fault == "device":
        value = torch.empty_like(value, device="meta")
    else:
        value = torch.stack((value, value), dim=-1)[..., 0]
    kwargs[buffer] = value
    for prepared in (False, True):
        with pytest.raises(ValueError, match=buffer):
            if prepared:
                decode.prepare_cudnn_batch_decode(
                    q, k, v, 0.5, max_sequence_kv=8, window_left=-1, **kwargs
                )
            else:
                decode.cudnn_batch_decode_with_kv_cache(
                    q, k, v, 0.5, torch.empty(0), max_sequence_kv=8, **kwargs
                )


@pytest.mark.cpu_only
@pytest.mark.parametrize("name", ["batch_offsets_q", "batch_offsets_o"])
@pytest.mark.parametrize("fault", ["shape", "dtype", "device", "values"])
def test_decode_public_rejects_unsupported_offsets(decode_inputs, name, fault):
    q, k, v, kwargs = decode_inputs
    offsets = torch.tensor([0, 32, 64], dtype=torch.int64)
    error = ValueError
    if fault == "shape":
        offsets = offsets.view(3, 1)
    elif fault == "dtype":
        offsets = offsets.float()
    elif fault == "device":
        offsets = offsets.to("meta")
    else:
        offsets[0] = 1
        error = RuntimeError  # CPU equivalent of the CUDA asynchronous assertion.
    with pytest.raises(error, match=name):
        decode.cudnn_batch_decode_with_kv_cache(
            q, k, v, 0.5, torch.empty(0), max_sequence_kv=8, **kwargs, **{name: offsets}
        )


@pytest.mark.cpu_only
def test_decode_cubin_preserves_offsets(monkeypatch, decode_inputs):
    q, k, v, kwargs = decode_inputs
    monkeypatch.setattr(decode, "CUDNN_AVAILABLE", False)
    calls = []
    monkeypatch.setattr(
        decode,
        "get_cudnn_fmha_gen_module",
        lambda: SimpleNamespace(decode=lambda *args: calls.append(args)),
    )
    offsets_q = torch.tensor([32, 64, 96], dtype=torch.int64)
    offsets_o = torch.tensor([64, 96, 128], dtype=torch.int64)
    decode.cudnn_batch_decode_with_kv_cache(
        q,
        k,
        v,
        0.5,
        torch.empty(0),
        max_sequence_kv=8,
        **dict(kwargs, return_lse=False, lse=None, sinks=None),
        batch_offsets_q=offsets_q,
        batch_offsets_o=offsets_o,
    )
    assert len(calls) == 1
    assert calls[0][10] is offsets_q
    assert calls[0][11] is offsets_o


@pytest.mark.cpu_only
@pytest.mark.parametrize("ordered", [False, True])
def test_decode_binding_is_per_call_and_lse_is_base2(
    monkeypatch, decode_inputs, ordered
):
    q, k, v, kwargs = decode_inputs
    packs, raw_packs = [], []

    def execute(pack, tensor_uids=None, **unused):
        raw_packs.append(pack)
        if tensor_uids is not None:
            pack = dict(zip(tensor_uids, pack, strict=True))
        packs.append(pack)
        pack[decode.UIDs.O_UID.value].copy_(pack[decode.UIDs.Q_UID.value])
        pack[decode.UIDs.STATS_UID.value].fill_(torch.log(torch.tensor(2.0)))

    class OrderedGraph:
        def execute(self, buffers, tensor_uids=None, **kwargs):
            execute(buffers, tensor_uids, **kwargs)

    graph = OrderedGraph() if ordered else SimpleNamespace(execute=execute)
    monkeypatch.setattr(
        decode, "_build_decode_graph", lambda *a, **kw: (graph, []), raising=False
    )
    monkeypatch.setattr(
        decode, "_create_cudnn_handle", lambda stream=None, **kwargs: None
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: None)
    plan = decode.prepare_cudnn_batch_decode(
        q, k, v, 0.5, max_sequence_kv=8, window_left=-1, **kwargs
    )
    out0, out1 = torch.empty_like(q), torch.empty_like(q)
    lse0, lse1 = torch.empty(2, 4), torch.empty(2, 4)
    for query, output, stats in ((q, out0, lse0), (-q, out1, lse1)):
        plan.run(
            query,
            k,
            v,
            output,
            stats,
            torch.empty(0),
            actual_seq_lens_kv=kwargs["actual_seq_lens_kv"],
            block_tables=kwargs["block_tables"],
        )
        torch.testing.assert_close(output, query)
        torch.testing.assert_close(stats, torch.ones_like(stats))
    assert packs[0] is not packs[1]
    assert raw_packs[0] is not raw_packs[1]
    assert isinstance(raw_packs[0], list if ordered else dict)
    assert packs[0][decode.UIDs.O_UID.value] is out0
    assert packs[0][decode.UIDs.Q_UID.value] is q
    decode.cudnn_batch_decode_with_kv_cache(
        q, k, v, 0.5, torch.empty(0), max_sequence_kv=8, **kwargs
    )
    torch.testing.assert_close(kwargs["lse"], lse0)
    assert packs[-1][decode.UIDs.SINK_UID.value].shape == (1, 4, 1, 1)


@pytest.mark.cpu_only
def test_prefill_match_uses_complete_build_metadata(monkeypatch):
    monkeypatch.setattr(prefill, "CUDNN_AVAILABLE", True)
    q = torch.empty(3, 4, 8, dtype=torch.bfloat16)
    kv = torch.empty(7, 2, 8, dtype=q.dtype)
    actual_kv = torch.tensor([3, 4], dtype=torch.int32)
    metadata = prefill._PrefillMetadata(
        2,
        4,
        False,
        False,
        actual_seq_lens_q=torch.tensor([1, 2]),
        actual_seq_lens_kv=actual_kv,
    )

    monkeypatch.setattr(
        prefill,
        "_build_prefill_graph",
        lambda **kw: (SimpleNamespace(get_workspace_size=lambda: 0), []),
        raising=False,
    )
    prepared = prefill.prepare_cudnn_batch_prefill(
        q, kv, kv, 0.5, torch.empty(0), metadata=metadata
    )

    def matches(metadata):
        plan = prefill._CudnnPrefillPlan.prepare(metadata, q.dtype, q.device)
        return prepared.matches_plan(q, kv, kv, 0.5, plan, metadata.return_lse)

    assert matches(metadata)
    assert not matches(
        replace(metadata, actual_seq_lens_kv=torch.empty(4, dtype=torch.int32)[::2])
    )
    assert not matches(replace(metadata, return_lse=True))
    assert not matches(replace(metadata, causal=True))


@pytest.mark.cpu_only
@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("override", [False, True])
@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize("ordered", [False, True])
def test_prefill_preparation_history_rebinds_current_plan(
    monkeypatch, paged, override, return_lse, ordered
):
    """Alternating geometries reuse preparations, never previous tensor bindings."""
    monkeypatch.setattr(prefill, "CUDNN_AVAILABLE", True)
    monkeypatch.setattr(prefill, "_cudnn_supports_shape_override", lambda: override)
    monkeypatch.setattr(prefill, "_cudnn_supports_paged_auto", lambda: True)
    # CPU tensors cannot satisfy the GPU eligibility predicate. Exercise the
    # real override-key/binding path using an explicit declared graph shape.
    monkeypatch.setattr(
        prefill._PrefillMetadata,
        "override_shape_from_plan",
        lambda self, dtype, ragged: (
            (self.actual_seq_lens_q.shape[0], 2, 4) if override else None
        ),
    )
    monkeypatch.setattr(prefill, "_graph_workspace_size", lambda *args: 0)
    monkeypatch.setattr(prefill, "supports_native_cudnn_log2", lambda *args: False)
    monkeypatch.setattr(
        prefill, "supports_ordered_cudnn_execution", lambda *args: ordered
    )
    builds, packs = [], []

    def build(**kwargs):
        builds.append(kwargs)
        return SimpleNamespace(get_workspace_size=lambda: 0), []

    def execute(self, q, out, lse, workspace, bindings, kwargs, base, tensor_uids=None):
        pack = (
            dict(zip(tensor_uids, bindings, strict=True)) if tensor_uids else bindings
        )
        packs.append(pack)
        assert pack[prefill.UIDs.Q_UID.value] is q
        assert pack[prefill.UIDs.O_UID.value] is out
        if return_lse:
            assert pack[prefill.UIDs.STATS_UID.value] is lse
        return out, lse

    monkeypatch.setattr(prefill, "_build_prefill_graph", build, raising=False)
    monkeypatch.setattr(prefill.CudnnPrefillGraph, "_execute", execute)
    cache, identities = [], {}
    previous = None
    workspace = torch.empty(0, dtype=torch.uint8)
    for batch in [1, 3] * 4:
        q = torch.empty(batch * 2, 4, 8, dtype=torch.bfloat16)
        kv = torch.empty((16, 2, 4, 8) if paged else (batch * 4, 2, 8), dtype=q.dtype)
        lengths = torch.full((batch, 1, 1, 1), 2, dtype=torch.int32)
        metadata = prefill._PrefillMetadata(
            2,
            4,
            False,
            return_lse,
            actual_seq_lens_q=lengths,
            actual_seq_lens_kv=lengths.clone(),
            block_tables=torch.zeros(batch, 1, dtype=torch.int32) if paged else None,
        )
        plan = prefill._CudnnPrefillPlan.prepare(metadata, q.dtype, q.device, previous)
        assert (plan.override is not None) == override
        prepared = prefill._reuse_cudnn_prefill_preparation(
            cache, q, kv, kv, 0.5, workspace, plan=plan, return_lse=return_lse
        )
        assert (prepared.override_cache is not None) == override
        assert prepared is identities.setdefault(batch, prepared)
        # New output and metadata storage must be bound even after a cache hit.
        for _ in range(2):
            output = torch.empty_like(q)
            stats = torch.empty(q.shape[:2]) if return_lse else None
            prepared.run_planned(q, kv, kv, output, stats, workspace, plan=plan)
            pack = packs[-1]
            assert (
                pack[prefill.UIDs.ACTUAL_SEQ_LENS_Q_UID.value].data_ptr()
                == lengths.data_ptr()
            )
            assert pack[prefill.UIDs.K_UID.value] is kv
        previous = plan
    assert len(builds) == 2
    assert len({id(pack) for pack in packs}) == len(packs)
    assert all(item.__class__ is prefill.CudnnPrefillGraph for item in cache)

    # Scale changes are graph facts. History is bounded and evicts the oldest
    # preparation; it must not accidentally reuse a graph for a different scale.
    oldest = cache[-1]
    for scale in [0.25, 0.125, 0.0625, 0.03125]:
        prepared = prefill._reuse_cudnn_prefill_preparation(
            cache, q, kv, kv, scale, workspace, plan=plan, return_lse=return_lse
        )
        assert prepared.matches_plan(q, kv, kv, scale, plan, return_lse)
        assert not prepared.matches_plan(q, kv, kv, 0.5, plan, return_lse)
        assert len(cache) <= 4
    assert oldest not in cache


@pytest.mark.cpu_only
@pytest.mark.parametrize("paged", [False, True])
def test_prefill_workspace_reset_clears_preparation_history(monkeypatch, paged):
    from flashinfer.prefill import (
        BatchPrefillWithPagedKVCacheWrapper,
        BatchPrefillWithRaggedKVCacheWrapper,
    )

    cls = (
        BatchPrefillWithPagedKVCacheWrapper
        if paged
        else BatchPrefillWithRaggedKVCacheWrapper
    )
    wrapper = cls.__new__(cls)
    wrapper._batch_invariant = None  # __init__ default without batch_invariant=True
    wrapper._cudnn_prepared = object()
    wrapper._cudnn_prepared_cache = [object(), object()]
    empty = torch.empty

    def host_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", host_empty)
    wrapper.reset_workspace_buffer(
        torch.empty(1024, dtype=torch.uint8), torch.empty(1024, dtype=torch.uint8)
    )
    assert wrapper._cudnn_prepared is None
    assert wrapper._cudnn_prepared_cache == []


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "lse_base,expected", [("ln", 1.0), ("log2", 1.4426950408889634)]
)
def test_prefill_metadata_rebind_and_lse_base(monkeypatch, lse_base, expected):
    q = torch.empty(3, 4, 8)
    indptr = torch.tensor([0, 1, 3], dtype=torch.int32)
    metadata = prefill._PrefillMetadata(
        2,
        4,
        False,
        True,
        actual_seq_lens_q=torch.tensor([1, 2]),
        cu_seq_lens_q=indptr,
        batch_offsets_stats=indptr,
    )
    seen = []

    def execute(pack, **kwargs):
        seen.append(pack)
        pack[prefill.UIDs.STATS_UID.value].fill_(1)

    monkeypatch.setattr(
        prefill, "_create_cudnn_handle", lambda stream=None, **kwargs: None
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: None)
    plan = prefill.CudnnPrefillGraph(
        None, SimpleNamespace(execute=execute), override_cache=None, return_lse=True
    )
    for ptr in (indptr, indptr.clone()):
        output, stats = torch.empty_like(q), torch.empty(3, 4)
        plan.run(
            q,
            q,
            q,
            output,
            stats,
            torch.empty(0),
            metadata=replace(metadata, cu_seq_lens_q=ptr),
            lse_base=lse_base,
        )
        assert seen[-1][prefill.UIDs.ACTUAL_SEQ_LENS_Q_UID.value] is ptr
        assert seen[-1][prefill.UIDs.O_UID.value] is output
        torch.testing.assert_close(stats, torch.full_like(stats, expected))
    assert seen[0] is not seen[1]
    assert seen[0][prefill.UIDs.ACTUAL_SEQ_LENS_Q_UID.value] is indptr


@pytest.mark.cpu_only
@pytest.mark.parametrize("mode", ["error", "backend"])
def test_prefill_hn_decline_is_remembered_in_prepared_match(monkeypatch, mode):
    monkeypatch.setattr(prefill, "_CUDNN_NATIVE_HN_SUPPORTED", True)
    monkeypatch.setattr(
        prefill, "_cudnn_supports_shape_override", lambda: mode == "backend"
    )
    q = torch.empty(3, 4, 8, dtype=torch.bfloat16)
    kv = torch.empty(7, 2, 8, dtype=q.dtype)
    cuq = torch.tensor([0, 1, 3], dtype=torch.int32)
    cuk = torch.tensor([0, 3, 7], dtype=torch.int32)
    metadata = prefill._PrefillMetadata(
        2,
        4,
        False,
        True,
        cu_seq_lens_q=cuq,
        cu_seq_lens_kv=cuk,
        batch_offsets_q=cuq,
        batch_offsets_o=cuq,
        batch_offsets_stats=cuq,
        batch_offsets_k=cuk,
        batch_offsets_v=cuk,
    )
    calls = []

    def build(**kwargs):
        stride = kwargs.get("stats_head_stride", 0)
        calls.append(stride)
        if stride and mode == "error":
            raise prefill.cudnn.cudnnGraphNotSupportedError("HN declined")
        return SimpleNamespace(selected_engine=None, get_workspace_size=lambda: 0), []

    monkeypatch.setattr(prefill, "_build_prefill_graph", build)
    prepared = prefill.prepare_cudnn_batch_prefill(
        q, kv, kv, 0.5, torch.empty(0), metadata=metadata, stats_head_stride=3
    )
    plan = prefill._CudnnPrefillPlan.prepare(metadata, q.dtype, q.device)
    assert calls == [3, 0]
    assert prepared.stats_head_stride == 0
    assert prepared.matches_plan(q, kv, kv, 0.5, plan, True, 3)
    assert not prepared.matches_plan(q, kv, kv, 0.5, plan, True, 0)
    assert prepared.matches_plan(q, kv, kv, 0.5, plan, True, 4) == (mode == "backend")
    assert not prepared.matches_plan(q, kv, kv, 0.5, plan, False, 3)
    # Layout/capacity affect compiled descriptors; runtime output addresses do not.
    keys = [
        prefill._sdpa_prefill_key_fn(
            q, kv, kv, 0.5, stats_head_stride=n, **metadata.graph_kwargs(None)
        )
        for n in (0, 3, 4)
    ]
    assert len(set(keys)) == 3


@pytest.mark.cpu_only
@pytest.mark.parametrize("supported", [False, True])
def test_prefill_hn_override_key_ignores_runtime_token_count(monkeypatch, supported):
    monkeypatch.setattr(prefill, "_CUDNN_NATIVE_HN_SUPPORTED", supported)
    q = torch.empty(3, 4, 8, dtype=torch.bfloat16)
    kv = torch.empty(7, 2, 8, dtype=q.dtype)
    ptr = torch.tensor([0, 3], dtype=torch.int32)
    metadata = prefill._PrefillMetadata(
        3,
        7,
        False,
        True,
        cu_seq_lens_q=ptr,
        cu_seq_lens_kv=ptr,
        batch_offsets_q=ptr,
        batch_offsets_o=ptr,
        batch_offsets_stats=ptr,
        batch_offsets_k=ptr,
        batch_offsets_v=ptr,
    )
    for override in (None, (4096, 128, 128)):
        keys = [
            prefill._sdpa_prefill_key_fn(
                q, kv, kv, 0.5, stats_head_stride=n, **metadata.graph_kwargs(override)
            )
            for n in (0, 3, 4)
        ]
        assert keys[0] != keys[1]  # NH/HN remain different specializations.
        assert (keys[1] == keys[2]) == (supported and override is not None)


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend_lowering", [None, False, True])
def test_prefill_hn_same_plan_rebinds_current_output_stride(
    monkeypatch, backend_lowering
):
    monkeypatch.setattr(prefill, "_CUDNN_NATIVE_HN_SUPPORTED", True)
    monkeypatch.setattr(prefill, "_cudnn_supports_shape_override", lambda: True)
    monkeypatch.setattr(
        prefill, "_create_cudnn_handle", lambda stream=None, **kwargs: 23
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: None)
    q = torch.empty(3, 4, 8, dtype=torch.bfloat16)
    kv = torch.empty(7, 2, 8, dtype=q.dtype)
    cuq = torch.tensor([0, 3], dtype=torch.int32)
    cuk = torch.tensor([0, 7], dtype=torch.int32)
    metadata = prefill._PrefillMetadata(
        3,
        7,
        False,
        True,
        cu_seq_lens_q=cuq,
        cu_seq_lens_kv=cuk,
        batch_offsets_q=cuq,
        batch_offsets_o=cuq,
        batch_offsets_stats=cuq,
        batch_offsets_k=cuk,
        batch_offsets_v=cuk,
    )
    calls = []

    operand_uids = {
        getattr(prefill.UIDs, name).value
        for name in (
            "Q_UID",
            "K_UID",
            "V_UID",
            "O_UID",
            "STATS_UID",
            "ACTUAL_SEQ_LENS_Q_UID",
            "ACTUAL_SEQ_LENS_KV_UID",
        )
    }
    if backend_lowering is not False:
        operand_uids.update(
            getattr(prefill.UIDs, name).value
            for name in (
                "RAGGED_Q_UID",
                "RAGGED_O_UID",
                "RAGGED_STATS_UID",
                "RAGGED_K_UID",
                "RAGGED_V_UID",
            )
        )
    observations = []

    class Graph:
        def _variant_pack_uids(self):
            observations.append(True)
            return None if backend_lowering is None else sorted(operand_uids)

        def execute(self, buffers, *, tensor_uids=None, **kwargs):
            assert set(kwargs["override_uids"]) == operand_uids
            calls.append(kwargs)

    plan = prefill._CudnnPrefillPlan.prepare(metadata, q.dtype, q.device)
    key = prefill._sdpa_prefill_key_fn(
        q, kv, kv, 0.5, stats_head_stride=3, **metadata.graph_kwargs(plan.override)
    )
    prepared = prefill.CudnnPrefillGraph(
        key,
        Graph(),
        override_cache=plan.override,
        return_lse=True,
        stats_head_stride=3,
        requested_stats_head_stride=3,
    )
    for tokens in (3, 2, 3):
        assert prepared.matches_plan(q[:tokens], kv, kv, 0.5, plan, True, tokens)
        prepared.run_planned(
            q[:tokens],
            kv,
            kv,
            torch.empty_like(q[:tokens]),
            torch.empty(4, tokens),
            torch.empty(0),
            plan=plan,
            lse_base="ln",
        )
    for call, tokens in zip(calls, (3, 2, 3), strict=True):
        at = call["override_uids"].index(prefill.UIDs.STATS_UID.value)
        assert call["override_strides"][at] == [4 * tokens, tokens, 1, 1]
    assert calls[0]["override_strides"] is not calls[1]["override_strides"]
    assert observations == [True]  # The graph layout is observed once, before reuse.


@pytest.mark.cpu_only
@pytest.mark.parametrize("supported", [False, True])
@pytest.mark.parametrize("shape_override", [False, True])
def test_prefill_capacity_is_a_plan_descriptor(monkeypatch, supported, shape_override):
    """A larger lifetime capacity must not reuse a smaller compiled graph."""
    monkeypatch.setattr(
        prefill, "_cudnn_supports_bounded_ragged", lambda **kw: supported
    )
    monkeypatch.setattr(prefill, "_cudnn_supports_direct_seqlens", lambda *a, **k: True)
    monkeypatch.setattr(
        prefill, "_cudnn_supports_shape_override", lambda: shape_override
    )
    monkeypatch.setattr(
        prefill,
        "_build_prefill_graph",
        lambda **kw: (SimpleNamespace(get_workspace_size=lambda: 0), []),
        raising=False,
    )
    indptr = torch.tensor([0, 128, 129, 130], dtype=torch.int32)
    q = torch.empty(130, 16, 128, dtype=torch.bfloat16)
    kv = torch.empty(3 * 2048, 4, 128, dtype=q.dtype)

    def metadata(capacity):
        resolved = prefill._PrefillMetadata(
            128,
            2048,
            False,
            False,
            batch_offsets_q=indptr,
            batch_offsets_k=indptr,
            max_total_num_rows=capacity,
        ).resolve_from_plan(q.dtype, 16, 4, 128, 128)
        resolved._bounded_ragged = supported
        return resolved

    first = metadata(130)
    plan = prefill._CudnnPrefillPlan.prepare(first, q.dtype, q.device)
    prepared = prefill.prepare_cudnn_batch_prefill(
        q, kv, kv, 0.5, torch.empty(0), metadata=first
    )
    same = prefill._CudnnPrefillPlan.prepare(metadata(130), q.dtype, q.device, plan)
    larger = prefill._CudnnPrefillPlan.prepare(metadata(384), q.dtype, q.device, plan)
    assert same is plan
    assert prepared.matches_plan(q, kv, kv, 0.5, same, False)
    assert prepared.matches_plan(q, kv, kv, 0.5, larger, False) is not supported
    assert plan.execution_shape == (3, 128, 2048)
    if supported:
        assert first.max_total_num_rows == 130
        assert larger.metadata.max_total_num_rows >= 384
    else:
        assert first.max_total_num_rows is None


@pytest.mark.cpu_only
def test_bundle_builder_compiles_what_an_installed_bundle_would_serve(
    monkeypatch, tmp_path
):
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    from flashinfer.cudnn import aot_bundle
    from flashinfer.jit import env as jit_env

    installed = tmp_path / "installed"
    (installed / aot_bundle.BUNDLE_DIR_NAME).mkdir(parents=True)
    roots = []
    cache = SimpleNamespace(
        read_entry=None, seed_entry=None, add_lookup_root=roots.append
    )
    monkeypatch.setitem(
        sys.modules, "cudnn.frost", SimpleNamespace(compiled_cache=cache)
    )
    monkeypatch.setattr(jit_env, "FLASHINFER_AOT_DIRS", (installed,))
    monkeypatch.setattr(
        "flashinfer.utils._configure_cudnn_compiled_cache", lambda: None
    )

    def child(argv, env, check):
        # The warmups seed first; a registered bundle then serves the kernel in place,
        # and cuDNN-FE records it only in its own inner recording.
        monkeypatch.setattr(os, "environ", env)
        aot_bundle.seed_cudnn_frontend_bundles.cache_clear()
        aot_bundle.seed_cudnn_frontend_bundles()
        if len(argv) > 4:
            Path(argv[4]).write_text("[]")
        if roots:
            return
        entry = Path(env["CUDNN_FRONTEND_COMPILED_CACHE"]) / "v2" / "env" / "compiled"
        entry.mkdir(parents=True)
        (entry / "entry.json").write_text("{}")
        (entry.parent / "manifest.json").write_text(json.dumps({"tier": "portable"}))

    monkeypatch.setattr(subprocess, "run", child)
    try:
        assert aot_bundle.build_cudnn_frontend_bundle(tmp_path / "out", (), (), ()) == 1
        assert roots == []
    finally:
        aot_bundle.seed_cudnn_frontend_bundles.cache_clear()


def test_bundle_seeding_skips_inaccessible_roots(monkeypatch, tmp_path):
    """A bundle root whose probe or registration raises OSError is skipped; the others are registered."""
    import pathlib
    import sys

    from flashinfer import utils
    from flashinfer.cudnn import aot_bundle
    from flashinfer.jit import env

    dirs = [tmp_path / name for name in ("denied", "refused", "ok")]
    for d in dirs:
        (d / aot_bundle.BUNDLE_DIR_NAME).mkdir(parents=True)
    denied, refused, ok = (d / aot_bundle.BUNDLE_DIR_NAME for d in dirs)
    registered = []

    def add_lookup_root(root):
        if root == refused:
            raise PermissionError(13, "Permission denied", str(root))
        registered.append(root)

    fake = SimpleNamespace(
        read_entry=None, seed_entry=None, add_lookup_root=add_lookup_root
    )
    monkeypatch.setitem(sys.modules, "cudnn.frost.compiled_cache", fake)
    monkeypatch.setitem(
        sys.modules, "cudnn.frost", SimpleNamespace(compiled_cache=fake)
    )
    monkeypatch.delenv("FLASHINFER_CUDNN_BUNDLE_BUILD", raising=False)
    monkeypatch.setattr(env, "FLASHINFER_AOT_DIRS", [str(d) for d in dirs])
    monkeypatch.setattr(utils, "_configure_cudnn_compiled_cache", lambda: None)
    is_dir = pathlib.Path.is_dir

    def probe(self, *args, **kwargs):
        if self == denied:
            raise PermissionError(13, "Permission denied", str(self))
        return is_dir(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "is_dir", probe)
    assert aot_bundle.seed_cudnn_frontend_bundles() == 1
    assert registered == [ok]
