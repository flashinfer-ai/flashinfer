# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU tests for ``data_type`` / ``q_data_type`` fallback in decode and POD wrappers."""

from types import SimpleNamespace

import pytest
import torch

import flashinfer
import flashinfer.decode as decode_mod
import flashinfer.pod as pod_mod
from flashinfer.attention.batch_invariant import wrappers as batch_invariant_wrappers
from flashinfer.batch_invariant import BatchInvariantUnsupportedError


class _StubPlanModule:
    def plan(self, *args, **kwargs):
        return ("plan_info",)

    def workspace_size(self, *args, **kwargs):
        return (1024, 256)


def _patch_cpu_empty(monkeypatch, module):
    orig_empty = torch.empty

    def _cpu_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(module.torch, "empty", _cpu_empty)


def _decode_inputs():
    indptr = torch.tensor([0, 2, 4], dtype=torch.int32)
    indices = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    last_page_len = torch.tensor([4, 8], dtype=torch.int32)
    ws = torch.empty(1024 * 1024, dtype=torch.uint8)
    return ws, indptr, indices, last_page_len


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, (torch.float16, torch.float16, torch.float16)),
        ({"q_data_type": None}, (torch.float16, torch.float16, torch.float16)),
        (
            {"data_type": torch.bfloat16},
            (torch.bfloat16, torch.bfloat16, torch.bfloat16),
        ),
        ({"data_type": "bfloat16"}, (torch.bfloat16, torch.bfloat16, torch.bfloat16)),
        (
            {"data_type": torch.bfloat16, "kv_data_type": torch.float8_e4m3fn},
            (torch.bfloat16, torch.float8_e4m3fn, torch.bfloat16),
        ),
        (
            {"q_data_type": torch.float16, "data_type": torch.float8_e4m3fn},
            (torch.float16, torch.float8_e4m3fn, torch.float16),
        ),
        (
            {"q_data_type": None, "kv_data_type": torch.float8_e4m3fn},
            (torch.float16, torch.float8_e4m3fn, torch.float16),
        ),
        (
            {
                "q_data_type": torch.bfloat16,
                "kv_data_type": torch.float8_e4m3fn,
                "data_type": torch.float16,
            },
            (torch.bfloat16, torch.float8_e4m3fn, torch.bfloat16),
        ),
        (
            {"data_type": torch.bfloat16, "o_data_type": torch.float16},
            (torch.bfloat16, torch.bfloat16, torch.float16),
        ),
    ],
)
def test_batch_decode_plan_and_workspace_size_data_type_resolution(
    monkeypatch, kwargs, expected
):
    _patch_cpu_empty(monkeypatch, decode_mod)
    monkeypatch.setattr(decode_mod, "get_compute_capability", lambda _dev: (9, 0))
    seen = []

    def fake_get_decode_module(q_dt, kv_dt, o_dt, *rest):
        seen.append((q_dt, kv_dt, o_dt))
        return _StubPlanModule()

    monkeypatch.setattr(decode_mod, "get_batch_decode_module", fake_get_decode_module)

    ws, indptr, indices, last_page_len = _decode_inputs()
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD", backend="fa2")

    wrapper.workspace_size(indptr, indices, last_page_len, 8, 8, 128, 16, **kwargs)
    assert seen[-1] == expected

    wrapper.plan(indptr, indices, last_page_len, 8, 8, 128, 16, **kwargs)
    assert seen[-1] == expected
    assert (
        wrapper._cached_q_data_type,
        wrapper._cached_kv_data_type,
        wrapper._cached_o_data_type,
    ) == expected


@pytest.mark.cpu_only
def test_shared_prefix_decode_begin_forward_propagates_data_type(monkeypatch):
    _patch_cpu_empty(monkeypatch, decode_mod)
    monkeypatch.setattr(decode_mod, "get_compute_capability", lambda _dev: (9, 0))
    seen = []

    def fake_get_decode_module(q_dt, kv_dt, o_dt, *rest):
        seen.append((q_dt, kv_dt, o_dt))
        return _StubPlanModule()

    monkeypatch.setattr(decode_mod, "get_batch_decode_module", fake_get_decode_module)

    ws, indptr, indices, last_page_len = _decode_inputs()
    wrapper = flashinfer.BatchDecodeWithSharedPrefixPagedKVCacheWrapper(ws, "NHD")
    wrapper.begin_forward(
        indptr, indices, last_page_len, 8, 8, 128, 16, data_type=torch.bfloat16
    )

    inner = wrapper._batch_decode_wrapper
    assert seen[-1] == (torch.bfloat16, torch.bfloat16, torch.bfloat16)
    assert inner._cached_q_data_type == torch.bfloat16
    assert inner._cached_kv_data_type == torch.bfloat16
    assert inner._cached_o_data_type == torch.bfloat16


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("kwargs", "expected_q", "expected_kv"),
    [
        ({"data_type": torch.bfloat16}, torch.bfloat16, torch.bfloat16),
        ({"data_type": "bfloat16"}, "bfloat16", "bfloat16"),
        (
            {"q_data_type": torch.bfloat16, "data_type": torch.float8_e4m3fn},
            torch.bfloat16,
            torch.float8_e4m3fn,
        ),
        ({}, "float16", None),
    ],
)
def test_batch_decode_plan_batch_invariant_resolves_data_type(
    monkeypatch, kwargs, expected_q, expected_kv
):
    _patch_cpu_empty(monkeypatch, decode_mod)
    captured = {}

    class _StubBatchInvariant:
        def refuse(self, **_kw):
            pass

        def plan(self, **kw):
            captured["q_data_type"] = kw["q_data_type"]
            captured["kv_data_type"] = kw["kv_data_type"]

    ws, indptr, indices, last_page_len = _decode_inputs()
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD", backend="fa2")
    wrapper._batch_invariant = _StubBatchInvariant()

    wrapper.plan(indptr, indices, last_page_len, 8, 8, 128, 16, **kwargs)
    assert captured == {"q_data_type": expected_q, "kv_data_type": expected_kv}
    assert wrapper._cached_q_data_type == expected_q
    assert wrapper._cached_kv_data_type == expected_kv


@pytest.mark.cpu_only
def test_batch_invariant_decode_rejects_default_float16_at_plan(monkeypatch):
    _patch_cpu_empty(monkeypatch, decode_mod)
    monkeypatch.setattr(batch_invariant_wrappers, "check_device", lambda *_: None)

    ws, indptr, indices, last_page_len = _decode_inputs()
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        ws, "NHD", batch_invariant=True
    )
    monkeypatch.setattr(
        batch_invariant_wrappers.engine,
        "plan_attention",
        lambda *args, **kwargs: pytest.fail("dtype validation did not reject the plan"),
    )

    with pytest.raises(
        BatchInvariantUnsupportedError, match=r"q_data_type torch\.float16"
    ):
        wrapper.plan(indptr, indices, last_page_len, 8, 8, 128, 16)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, (torch.float16, torch.float16)),
        ({"q_data_type": None}, (torch.float16, torch.float16)),
        ({"data_type": torch.bfloat16}, (torch.bfloat16, torch.bfloat16)),
        ({"data_type": "bfloat16"}, (torch.bfloat16, torch.bfloat16)),
        (
            {"q_data_type": torch.float16, "data_type": torch.float8_e4m3fn},
            (torch.float16, torch.float8_e4m3fn),
        ),
        (
            {"data_type": torch.bfloat16, "kv_data_type": torch.float8_e4m3fn},
            (torch.bfloat16, torch.float8_e4m3fn),
        ),
    ],
)
def test_pod_and_batch_pod_plan_data_type_resolution(monkeypatch, kwargs, expected):
    _patch_cpu_empty(monkeypatch, pod_mod)
    monkeypatch.setattr(
        pod_mod.torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(multi_processor_count=80),
    )
    seen = []

    def fake_get_prefill_module(backend, q_dt, kv_dt, o_dt, *rest):
        seen.append((q_dt, kv_dt, o_dt))
        return _StubPlanModule()

    monkeypatch.setattr(pod_mod, "get_batch_prefill_module", fake_get_prefill_module)

    ws, indptr, indices, last_page_len = _decode_inputs()
    qo_indptr = torch.tensor([0, 2, 4], dtype=torch.int32)

    pod = flashinfer.PODWithPagedKVCacheWrapper(ws, "NHD")
    pod.plan(indptr, indices, last_page_len, 8, 8, 128, 16, **kwargs)
    assert (pod._cached_q_data_type, pod._cached_kv_data_type) == expected
    assert seen[-1] == (expected[0], expected[1], expected[0])

    batch_pod = flashinfer.BatchPODWithPagedKVCacheWrapper(ws, "NHD")
    batch_pod.plan(
        qo_indptr,
        indptr,
        indices,
        last_page_len,
        qo_indptr,
        indptr,
        indices,
        last_page_len,
        8,
        8,
        128,
        16,
        **kwargs,
    )
    assert (batch_pod._cached_q_data_type, batch_pod._cached_kv_data_type) == expected
    assert seen[-1] == (expected[0], expected[1], expected[0])
