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

"""H100 / H200 admission follows the native provider boundary without readback."""

from itertools import accumulate
from types import SimpleNamespace

import pytest
import torch

import flashinfer.prefill as fp

pytestmark = pytest.mark.cpu_only


@pytest.fixture(params=[torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def dtype(request):
    return request.param


def route(
    monkeypatch,
    qs,
    ks,
    *,
    cc=(9, 0),
    sms=132,
    name="NVIDIA H100 80GB HBM3",
    available=True,
    engine=True,
    dtype=torch.bfloat16,
    **changes,
):
    monkeypatch.setattr(fp, "get_compute_capability", lambda device: cc)
    monkeypatch.setattr(fp, "get_device_sm_count", lambda device: sms)
    monkeypatch.setattr(fp, "get_device_name", lambda device: name)
    monkeypatch.setattr(fp, "_cudnn_supports_paged_auto", lambda: available)
    monkeypatch.setattr(fp, "_cudnn_has_hopper_d256_prefill_engine", lambda: engine)
    args = dict(
        device=torch.device("cpu"),
        layout="HND",
        q_dtype=dtype,
        kv_dtype=dtype,
        o_dtype=dtype,
        head_dim_qk=256,
        head_dim_vo=256,
        batch=len(qs),
        hq=32,
        hk=8,
        max_q=max(qs),
        max_kv=max(ks),
        page_size=16,
        total_q=sum(qs),
        qo_indptr_host=torch.tensor([0, *accumulate(qs)], dtype=torch.int32),
        kv_lens=torch.tensor(ks, dtype=torch.int32),
        seq_lens_q=None,
    )
    args.update(changes)
    return fp._hopper_paged_auto_cudnn(**args)


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("page_size", [16, 32, 64, 128])
def test_layout_and_page_transfer(dtype, monkeypatch, layout, page_size):
    assert route(
        monkeypatch, [65], [16379], dtype=dtype, layout=layout, page_size=page_size
    )
    assert not route(
        monkeypatch, [65], [65], dtype=dtype, layout=layout, page_size=page_size
    )


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("page_size", [16, 32, 64, 128])
def test_noncausal_keeps_its_qualified_storage_domain(
    dtype, monkeypatch, layout, page_size
):
    # The layout/page proposal was qualified with a causal mask. Merging the
    # independent noncausal feature must not admit their unmeasured product.
    assert route(
        monkeypatch,
        [65],
        [16379],
        dtype=dtype,
        layout=layout,
        page_size=page_size,
        causal=False,
    ) is (layout == "HND" and page_size == 16)


@pytest.mark.parametrize("batch", [1, 4, 32])
@pytest.mark.parametrize("group", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("hq", [16, 32, 48])
@pytest.mark.parametrize("q", [16, 31, 32, 64, 65, 129])
def test_short_batches_need_a_group_of_four(dtype, monkeypatch, batch, group, hq, q):
    qs = [q] + [1] * (batch - 1)
    assert route(
        monkeypatch, qs, [16384] * batch, hq=hq, hk=hq // group, dtype=dtype
    ) is (q > 64 or (group >= 4 and q >= 32))


@pytest.mark.parametrize(
    "qs,ks,expected",
    [
        ([257], [257], False),
        ([513] * 4, [513] * 4, True),
        ([16384], [16384], True),
        ([129, 1], [32768, 1], True),
        ([2048, 129], [65536, 4096], True),
        ([129, 1], [131072, 1], True),
    ],
)
def test_full_prefill_and_mixed_lengths_are_included(
    dtype, monkeypatch, qs, ks, expected
):
    assert route(monkeypatch, qs, ks, dtype=dtype) is expected
    assert (
        route(
            monkeypatch,
            qs,
            ks,
            seq_lens_q=torch.tensor(qs, dtype=torch.int32),
            dtype=dtype,
        )
        is expected
    )


@pytest.mark.parametrize(
    "change",
    [
        dict(layout="NDH"),
        dict(q_dtype=torch.float32),
        dict(kv_dtype=torch.float32),
        dict(o_dtype=torch.float32),
        dict(head_dim_qk=128),
        dict(head_dim_vo=128),
        dict(page_size=8),
        dict(page_size=256),
        dict(hq=4, hk=1),
        dict(hq=64, hk=8),
        dict(hk=0),
        dict(hq=32, hk=3),
        dict(hq=24, hk=8),
        dict(batch=33),
        dict(max_q=128),
        dict(max_kv=8192),
        dict(total_q=66),
        dict(seq_lens_q=torch.tensor([64], dtype=torch.int32)),
        dict(qo_indptr_host=torch.tensor([1, 66], dtype=torch.int32)),
    ],
)
def test_unqualified_inputs_do_not_change_provider(dtype, monkeypatch, change):
    assert not route(monkeypatch, [65], [16384], **change, dtype=dtype)


@pytest.mark.parametrize(
    "qs,ks",
    [([0, 65], [4096, 4096]), ([65], [64]), ([16385], [32768]), ([65], [131073])],
)
def test_actual_lengths_must_stay_within_the_domain(dtype, monkeypatch, qs, ks):
    assert not route(monkeypatch, qs, ks, dtype=dtype)


class DeviceOnly:
    device = SimpleNamespace(type="cuda")

    def flatten(self):
        raise AssertionError("admission must not read device metadata")

    def tolist(self):
        raise AssertionError("admission must not copy metadata")


@pytest.mark.parametrize("field", ["kv_lens", "seq_lens_q", "qo_indptr_host"])
def test_no_admission_readback(dtype, monkeypatch, field):
    assert not route(monkeypatch, [65], [16384], **{field: DeviceOnly()}, dtype=dtype)


@pytest.mark.parametrize(
    "hardware",
    [
        dict(cc=(10, 0)),
        dict(sms=114),
        dict(sms=78),
        dict(name="NVIDIA H20"),
        dict(name="NVIDIA H200 NVL"),
        dict(name="NVIDIA H100 PCIe"),
        dict(available=False),
        dict(engine=False),
    ],
)
def test_h100_evidence_does_not_enable_other_devices(dtype, monkeypatch, hardware):
    assert not route(monkeypatch, [65], [16384], **hardware, dtype=dtype)


@pytest.mark.parametrize("ks", [[16384], [131072]])
def test_h200_admits_the_causal_domain_only(dtype, monkeypatch, ks):
    assert route(monkeypatch, [65], ks, name="NVIDIA H200", dtype=dtype)
    assert not route(
        monkeypatch, [65], ks, name="NVIDIA H200", causal=False, dtype=dtype
    )


def test_noncausal_keeps_the_32k_key_bound(dtype, monkeypatch):
    assert route(monkeypatch, [65], [32768], causal=False, dtype=dtype)
    assert not route(monkeypatch, [65], [32769], causal=False, dtype=dtype)


class AdmissionObserved(Exception):
    pass


def planned_route(
    monkeypatch,
    *,
    q=65,
    captured=None,
    requested="auto",
    dtype=torch.bfloat16,
    native="fa3",
    **features,
):
    route(monkeypatch, [q], [16384], dtype=dtype)
    w = fp.BatchPrefillWithPagedKVCacheWrapper.__new__(
        fp.BatchPrefillWithPagedKVCacheWrapper
    )
    w.__dict__.update(
        _float_workspace_buffer=torch.empty(1024, dtype=torch.uint8),
        _int_workspace_buffer=torch.empty(1024, dtype=torch.uint8),
        _batch_invariant=None,
        _requested_backend=requested,
        _backend=captured or requested,
        _cuda_graph_backend=captured,
        _jit_module=None,
        _use_cuda_graph=captured is not None,
        _custom_mask_buf=None,
        _plan_info=object() if captured else None,
        _variant_owns_mask=False,
        _kv_layout="HND",
        device=torch.device("cpu"),
        _qo_indptr_buf=torch.tensor([0, q], dtype=torch.int32),
    )
    monkeypatch.setattr(fp, "determine_attention_backend", lambda *a, **k: native)
    result = []

    def observe(backend, *args):
        result.append(backend)
        raise AdmissionObserved

    monkeypatch.setattr(fp, "_validate_paged_query_lengths", observe)
    args = dict(
        causal=True,
        q_data_type=dtype,
        seq_lens=torch.tensor([16384], dtype=torch.int32),
        max_token_per_sequence=q,
        max_sequence_kv=16384,
    )
    args.update(features)
    with pytest.raises(AdmissionObserved):
        w.plan(
            torch.tensor([0, q], dtype=torch.int32),
            torch.tensor([0, 1024], dtype=torch.int32),
            torch.arange(1024, dtype=torch.int32),
            torch.tensor([16], dtype=torch.int32),
            32,
            8,
            256,
            16,
            **args,
        )
    return result[0]


@pytest.mark.parametrize("captured", [None, "fa2", "fa3"])
@pytest.mark.parametrize("q", [64, 65])
def test_real_planner_preserves_native_capture_schedules(
    dtype, monkeypatch, captured, q
):
    expected = captured or "cudnn"
    assert planned_route(monkeypatch, captured=captured, q=q, dtype=dtype) == expected


@pytest.mark.parametrize(
    "feature",
    [
        dict(window_left=127),
        dict(logits_soft_cap=1.0),
        dict(use_fp16_qk_reduction=True),
        dict(fixed_split_size=128),
        dict(disable_split_kv=True),
        dict(custom_mask=torch.ones(65 * 16384, dtype=torch.bool)),
        dict(pos_encoding_mode="ROPE_LLAMA"),
    ],
)
def test_real_planner_keeps_feature_guards(dtype, monkeypatch, feature):
    assert planned_route(monkeypatch, **feature, dtype=dtype) == "fa3"


@pytest.mark.parametrize("requested", ["fa2", "fa3", "cudnn"])
def test_explicit_backends_are_preserved(dtype, monkeypatch, requested):
    assert planned_route(monkeypatch, requested=requested, dtype=dtype) == requested


def test_no_cuda_initialization(
    dtype,
):
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("kv,expected", [(2048, False), (2049, True)])
def test_actual_work_crossing(dtype, monkeypatch, kv, expected):
    assert route(monkeypatch, [65], [kv], dtype=dtype) is expected


def test_actual_work_uses_paired_lengths_not_declared_maxima(dtype, monkeypatch):
    # Both graphs declare B2/Q129/KV1024, but only one has enough actual work.
    assert route(monkeypatch, [129, 129], [1024, 1024], dtype=dtype)
    assert not route(monkeypatch, [129, 1], [1024, 1], dtype=dtype)


@pytest.mark.parametrize("field", ["q_dtype", "kv_dtype", "o_dtype"])
def test_mixed_precision_is_not_admitted(dtype, monkeypatch, field):
    other = torch.float16 if dtype == torch.bfloat16 else torch.bfloat16
    assert not route(monkeypatch, [65], [16384], dtype=dtype, **{field: other})


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("captured", [None, "fa2", "fa3"])
def test_real_planner_mask_transfer_preserves_native_capture(
    dtype, monkeypatch, causal, captured
):
    assert planned_route(
        monkeypatch, causal=causal, captured=captured, dtype=dtype
    ) == (captured or "cudnn")


@pytest.mark.parametrize("kv,expected", [(2016, False), (2017, True)])
def test_noncausal_actual_work_crossing(dtype, monkeypatch, kv, expected):
    assert route(monkeypatch, [65], [kv], dtype=dtype, causal=False) is expected


def test_noncausal_actual_work_does_not_use_triangular_estimate(dtype, monkeypatch):
    assert route(monkeypatch, [65], [2017], dtype=dtype, causal=False)
    assert not route(monkeypatch, [65], [2017], dtype=dtype, causal=True)


def test_noncausal_work_uses_paired_lengths(dtype, monkeypatch):
    assert route(monkeypatch, [129, 129], [4096, 4096], dtype=dtype, causal=False)
    assert not route(monkeypatch, [129, 65], [129, 1024], dtype=dtype, causal=False)


def test_noncausal_blackwell_does_not_inherit_hopper_admission(dtype, monkeypatch):
    assert planned_route(monkeypatch, causal=False, native="fa2", dtype=dtype) == "fa2"
    # The helper also independently rejects Blackwell.
    assert not route(monkeypatch, [65], [16384], dtype=dtype, causal=False, cc=(10, 0))


@pytest.mark.parametrize("use_cuda_graph", [False, True])
def test_native_short_query_wave_occupancy_routing(monkeypatch, use_cuda_graph):
    def decide(
        qs,
        *,
        hq,
        hk,
        sms=78,
        dim=128,
        dtype=torch.bfloat16,
        capacity=None,
        jit_module=None,
    ):
        monkeypatch.setattr(fp, "determine_attention_backend", lambda *a, **k: "fa3")
        monkeypatch.setattr(fp, "get_device_sm_count", lambda device: sms)
        w = fp.BatchPrefillWithPagedKVCacheWrapper.__new__(
            fp.BatchPrefillWithPagedKVCacheWrapper
        )
        w.__dict__.update(
            device=SimpleNamespace(type="cuda"),
            _cuda_graph_backend=None,
            _use_cuda_graph=use_cuda_graph,
            _max_total_num_rows=capacity,
            _jit_module=jit_module,
        )
        qo_indptr = torch.tensor([0, *accumulate(qs)], dtype=torch.int32)
        return w._determine_auto_backend(
            qo_indptr, 0, False, False, dtype, dtype, dim, dim, hq, hk
        )

    # H20 (78 SMs): wave-occupancy CTA_Q=64 promotes 32@128 -> 64@64 tiles to FA3.
    assert decide([16] * 32, hq=8, hk=1, sms=78) == "fa3"
    assert decide([32] * 16, hq=8, hk=1, sms=78) == "fa3"
    assert decide([64] * 16, hq=8, hk=1, sms=78) == "fa3"
    assert decide([8] * 64, hq=8, hk=1, sms=78) == "fa3"
    assert decide([8] * 16, hq=64, hk=8, sms=78) == "fa3"
    assert decide([128] * 8, hq=8, hk=1, sms=78) == "fa3"
    # Small-Q decode/MTP (q <= 4) and under-occupied batches stay on FA2.
    assert decide([1], hq=8, hk=1, sms=78) == "fa2"
    assert decide([1] * 16, hq=8, hk=1, sms=78) == "fa2"
    assert decide([4] * 16, hq=8, hk=1, sms=78) == "fa2"
    assert decide([16] * 8, hq=8, hk=1, sms=78) == "fa2"
    assert decide([1] * 63 + [8], hq=8, hk=1, sms=78) == "fa2"
    # H100/H200 (132 SMs): CTA_Q=64 needs >=99 tiles (75% SM); CTA_Q=128 needs >=64.
    assert (
        decide([8] * 8, hq=64, hk=8, sms=132) == "fa2"
    )  # 64 tiles of CTA_Q=64 (48% SM)
    assert decide([8] * 12, hq=64, hk=8, sms=132) == "fa2"  # 96 tiles < 99
    assert decide([8] * 13, hq=64, hk=8, sms=132) == "fa3"  # 104 tiles >= 99
    assert decide([8] * 16, hq=64, hk=8, sms=132) == "fa3"  # 128 tiles >= 99
    assert decide([7] * 16, hq=64, hk=8, sms=132) == "fa2"  # packed_q=56 < 64
    assert decide([8] + [1] * 15, hq=64, hk=8, sms=132) == "fa2"  # <50% full
    # Exactly half full at >=99 tiles, then one fewer token with the same tile count.
    half_cap = 128 if use_cuda_graph else None
    assert (
        decide([8] * 4 + [3] * 8 + [2] * 4, hq=64, hk=8, sms=132, capacity=half_cap)
        == "fa3"
    )
    assert (
        decide([8] * 4 + [3] * 7 + [2] * 5, hq=64, hk=8, sms=132, capacity=half_cap)
        == "fa2"
    )
    # 16*1*4=64 tiles of CTA_Q=128 split into 128 tiles of CTA_Q=64 (1 wave on 132 SMs).
    assert decide([64] * 16, hq=8, hk=1, sms=132) == "fa3"
    assert decide([64] * 4, hq=32, hk=16, sms=132, dim=256) == "fa3"
    assert decide([64] * 1, hq=32, hk=8, sms=132) == "fa2"
    assert decide([64] * 2, hq=32, hk=8, sms=132) == "fa2"  # 64 tiles of CTA_Q=64 < 99
    assert (
        decide([64] * 4, hq=32, hk=8, sms=132) == "fa3"
    )  # 128 tiles of CTA_Q=64 >= 99
    # Multi-wave batches stay CTA_Q=128 (never split 5 waves -> 9 waves of CTA_Q=64).
    assert decide([64] * 8, hq=64, hk=8, sms=132) == "fa3"
    cta_q_mix, _ = fp._select_short_query_fa3_tile(
        [512, 512] + [1] * 6, 1030, 512, 64, 8, 128, 132, False, None, True
    )
    assert cta_q_mix == 128
    # Custom JIT modules do not assume PACK_GQA.
    assert decide([8] * 16, hq=64, hk=8, sms=132, jit_module=object()) == "fa2"
    # Exceeding the 4096 persistent works/head cap disables packing or CTA_Q=64.
    assert decide([32] * 2049, hq=64, hk=8, sms=132) == "fa2"
    if not use_cuda_graph:
        assert decide([32] * 2048, hq=64, hk=8, sms=132) == "fa3"
        # base_works=3400 <= 4096 stays CTA_Q=128 (<50% full -> fa2).
        assert decide([17] * 1400 + [1] * 600, hq=8, hk=1, sms=132) == "fa2"
    else:
        # Graph capacity with q_est=128, G=2 has fewer_tiles=False (unpacked CTA_Q=128).
        assert decide([32] * 8, hq=32, hk=16, sms=132, capacity=1024) == "fa2"
        assert decide([32] * 8, hq=32, hk=16, sms=132, capacity=512) == "fa3"
    assert not torch.cuda.is_initialized()


def _make_cpu_wrapper(cls, **overrides):
    w = cls.__new__(cls)
    ws = torch.empty(1024, dtype=torch.uint8)
    state = dict(
        _float_workspace_buffer=ws,
        _int_workspace_buffer=ws,
        _pin_memory_int_workspace_buffer=ws,
        _pin_memory_int_workspace_buffers=[ws, ws],
        _pin_memory_copy_events=[
            SimpleNamespace(query=lambda: True),
            SimpleNamespace(query=lambda: True),
        ],
        _pin_buffer_idx=0,
        _kv_lens_buffer=torch.empty(16, dtype=torch.int32),
        _batch_invariant=None,
        _requested_backend="fa3",
        _backend="fa3",
        _cuda_graph_backend=None,
        _cuda_graph_fa3_disable_split_kv=None,
        _jit_module=None,
        _use_cuda_graph=False,
        _custom_mask_buf=None,
        _plan_info=None,
        _variant_owns_mask=False,
        _kv_layout="NHD",
        device=torch.device("cpu"),
        _max_total_num_rows=None,
        _cudnn_mask_buffers=None,
        _cudnn_mask_buffers_flat=(),
        _cudnn_one_wave_buffers={},
        _use_tensor_cores=True,
        _cudnn_auto=False,
        _cudnn_auto_frozen=None,
    )
    state.update(overrides)
    w.__dict__.update(state)
    return w


def test_fixed_split_size_disables_fa3_split_kv_and_preserves_auto_routing(monkeypatch):
    import flashinfer.decode as fd

    monkeypatch.setattr(fp, "determine_attention_backend", lambda *a, **k: "fa3")
    monkeypatch.setattr(fp, "get_device_sm_count", lambda device: 132)

    # Short-query auto routing must not depend on float workspace size (preserving
    # workspace_size -> reset_workspace_buffer -> plan agreement) and must stay on
    # FA2 when split-KV is disallowed (e.g. positive fixed_split_size).
    qo_indptr = torch.tensor([0, 64, 128], dtype=torch.int32)
    for ws_bytes in (0, 32 << 20):
        w_auto = _make_cpu_wrapper(
            fp.BatchPrefillWithPagedKVCacheWrapper,
            device=SimpleNamespace(type="cuda"),
            _float_workspace_buffer=torch.empty(ws_bytes, dtype=torch.uint8),
        )
        for allow_split, expected_backend in [(True, "fa3"), (False, "fa2")]:
            assert (
                w_auto._determine_auto_backend(
                    qo_indptr,
                    0,
                    False,
                    False,
                    torch.float16,
                    torch.float16,
                    128,
                    128,
                    32,
                    8,
                    max_kv_len=8192,
                    allow_split_kv=allow_split,
                )
                == expected_backend
            )

    # Verify paged workspace_size() and plan() pass identical allow_split_kv under auto.
    observed_allow: list[bool] = []
    w_probe = _make_cpu_wrapper(
        fp.BatchPrefillWithPagedKVCacheWrapper,
        _requested_backend="auto",
        _backend="auto",
    )

    def _record_allow(*args, **kwargs):
        observed_allow.append(bool(kwargs["allow_split_kv"]))
        raise AdmissionObserved

    monkeypatch.setattr(w_probe, "_determine_auto_backend", _record_allow)
    kv_indptr = torch.tensor([0, 512, 1024], dtype=torch.int32)
    kv_indices = torch.arange(1024, dtype=torch.int32)
    last_page = torch.tensor([16, 16], dtype=torch.int32)
    paged_args = (qo_indptr, kv_indptr, kv_indices, last_page, 32, 8, 128, 16)
    dec_args = (kv_indptr, kv_indices, last_page, 32, 8, 128, 16)
    for fixed_split, expected_allow in [(None, True), (-1, True), (1, False)]:
        observed_allow.clear()
        for fn in (w_probe.workspace_size, w_probe.plan):
            with pytest.raises(AdmissionObserved):
                fn(
                    *paged_args,
                    causal=True,
                    q_data_type=torch.float16,
                    fixed_split_size=fixed_split,
                )
        assert observed_allow == [expected_allow, expected_allow]

    # Verify explicit FA3 forwards disable_split_kv=True when fixed_split_size > 0
    # across paged (workspace_size & plan), ragged (plan), and decode (workspace_size & plan).
    ws_flags: list[bool] = []
    plan_flags: list[bool] = []

    class _FakeFA3Module:
        def workspace_size(self, *args):
            ws_flags.append(bool(args[-1]))
            return (0, 4096)

        def plan(self, *args):
            plan_flags.append(bool(args[-1]))
            raise AdmissionObserved

    monkeypatch.setattr(
        fp, "get_batch_prefill_module", lambda *a, **k: _FakeFA3Module()
    )
    monkeypatch.setattr(
        fd, "get_batch_prefill_module", lambda *a, **k: _FakeFA3Module()
    )

    w_paged = _make_cpu_wrapper(fp.BatchPrefillWithPagedKVCacheWrapper)
    w_ragged = _make_cpu_wrapper(fp.BatchPrefillWithRaggedKVCacheWrapper)
    w_dec = _make_cpu_wrapper(fd.BatchDecodeWithPagedKVCacheWrapper)
    ragged_kv_indptr = torch.tensor([0, 8192, 16384], dtype=torch.int32)

    for fixed_split, disable_split, expected in [
        (None, False, False),
        (-1, False, False),
        (16, False, True),
        (None, True, True),
    ]:
        ws_flags.clear()
        plan_flags.clear()
        split_kw = dict(
            q_data_type=torch.bfloat16,
            fixed_split_size=fixed_split,
            disable_split_kv=disable_split,
        )
        w_paged.workspace_size(*paged_args, causal=True, **split_kw)
        with pytest.raises(AdmissionObserved):
            w_paged.plan(*paged_args, causal=True, **split_kw)
        with pytest.raises(AdmissionObserved):
            w_ragged.plan(
                qo_indptr, ragged_kv_indptr, 32, 8, 128, causal=True, **split_kw
            )
        w_dec.workspace_size(*dec_args, **split_kw)
        with pytest.raises(AdmissionObserved):
            w_dec.plan(*dec_args, **split_kw)
        assert ws_flags == [expected, expected]
        assert plan_flags == [expected, expected, expected]
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("wrapper_kind", ["paged", "ragged", "decode"])
@pytest.mark.parametrize(
    "bad_kwargs",
    [dict(disable_split_kv=True), dict(fixed_split_size=16)],
)
def test_cuda_graph_fa3_disable_split_kv_replan_preserves_state(
    wrapper_kind, bad_kwargs
):
    import flashinfer.decode as fd

    cls_map = {
        "paged": fp.BatchPrefillWithPagedKVCacheWrapper,
        "ragged": fp.BatchPrefillWithRaggedKVCacheWrapper,
        "decode": fd.BatchDecodeWithPagedKVCacheWrapper,
    }
    w = _make_cpu_wrapper(
        cls_map[wrapper_kind],
        _use_cuda_graph=True,
        _cuda_graph_backend="fa3",
        _cuda_graph_fa3_disable_split_kv=False,
        _plan_info=(1, 2, 3),
        _qo_indptr_last=64,
        _batch_size=2,
        _fixed_batch_size=2,
        _max_total_num_rows=64,
        _head_dim_qk=128,
        _head_dim_vo=128,
        _max_q_len=32,
        _max_kv_len=8192,
        _use_token_head_sf=False,
    )
    with pytest.raises(ValueError, match="disable_split_kv"):
        if wrapper_kind == "paged":
            w.plan(
                torch.tensor([0, 16, 32], dtype=torch.int32),
                torch.tensor([0, 64, 128], dtype=torch.int32),
                torch.arange(128, dtype=torch.int32),
                torch.tensor([16, 16], dtype=torch.int32),
                8,
                1,
                64,
                16,
                causal=True,
                q_data_type=torch.bfloat16,
                **bad_kwargs,
            )
        elif wrapper_kind == "ragged":
            w.plan(
                torch.tensor([0, 16, 32], dtype=torch.int32),
                torch.tensor([0, 1024, 2048], dtype=torch.int32),
                8,
                1,
                64,
                causal=True,
                q_data_type=torch.bfloat16,
                **bad_kwargs,
            )
        else:
            w.plan(
                torch.tensor([0, 64, 128], dtype=torch.int32),
                torch.arange(128, dtype=torch.int32),
                torch.tensor([16, 16], dtype=torch.int32),
                8,
                1,
                128,
                16,
                q_data_type=torch.bfloat16,
                **bad_kwargs,
            )
    assert w._qo_indptr_last == 64
    assert w._batch_size == 2
    assert w._head_dim_qk == 128
    assert w._head_dim_vo == 128
    assert w._max_q_len == 32
    assert w._max_kv_len == 8192
    assert w._use_token_head_sf is False
    assert w._plan_info == (1, 2, 3)
    assert w._cuda_graph_fa3_disable_split_kv is False
    assert not torch.cuda.is_initialized()
