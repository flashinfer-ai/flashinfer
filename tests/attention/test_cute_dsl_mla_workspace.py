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

"""Tests for the CuTe DSL MLA decode workspace sizing API."""

import dataclasses
from types import SimpleNamespace

import pytest
import torch

import flashinfer.mla as mla

_SM100_FAMILY = ((10, 0), (10, 3), (10, 7))


def _supported() -> bool:
    if not torch.cuda.is_available():
        return False
    cc = torch.cuda.get_device_capability(0)
    if cc not in _SM100_FAMILY:
        return False
    from flashinfer.cute_dsl import is_cute_dsl_arch_supported

    # Same check as the cute-dsl decode backend: the installed CuTe DSL must
    # target this architecture natively or through its family fallback.
    return is_cute_dsl_arch_supported(*cc)


pytestmark = pytest.mark.skipif(
    not _supported(),
    reason="CuTe DSL MLA decode requires SM100/SM103/SM107 and a CuTe DSL "
    "that targets it",
)

MIB = 1 << 20
KV_LORA_RANK = 512
ROPE_DIM = 64
D_QK = KV_LORA_RANK + ROPE_DIM
EXPORTS = (
    "CuteDslMLADecodeWorkspaceRequirement",
    "get_cute_dsl_mla_decode_workspace_requirement",
    "get_cute_dsl_mla_decode_workspace_size_bytes",
)


def _emulate_sms(monkeypatch, num_sms: int) -> None:
    import flashinfer.cute_dsl.utils as cute_dsl_utils

    monkeypatch.setattr(cute_dsl_utils, "get_num_sm", lambda device: num_sms)


def _monolithic_exhaustive(batch_size, q_len, num_heads, num_sms, variable_q):
    """Largest monolithic requirement over every launch the bound must cover."""
    from flashinfer.cute_dsl.attention.monolithic.mla_decode import (
        _get_split_kv_and_workspace_size as size_of,
    )
    from flashinfer.cute_dsl.attention.monolithic.mla_helpers import (
        compute_q_tile_layout,
    )

    best = 0
    for b in range(1, batch_size + 1):
        for q in range(1, q_len + 1):
            rect = b * compute_q_tile_layout(num_heads, q)[1]
            # Variable Q: occupancy = min(total_q, rect) with b <= total_q <= b * q.
            occupancies = range(b, rect + 1) if variable_q else (rect,)
            for occupancy in occupancies:
                for max_seq_len in (None, 4096, 1 << 20):
                    best = max(
                        best,
                        size_of(
                            b,
                            q,
                            num_heads,
                            KV_LORA_RANK,
                            num_sms,
                            max_seq_len,
                            occupancy_q_tiles=occupancy,
                        )[1],
                    )
    return best


def _modular_exhaustive(batch_size, q_len, num_heads, num_sms):
    from flashinfer.cute_dsl.attention.wrappers.batch_mla import (
        _get_split_kv_and_workspace_size as size_of,
    )

    return max(
        size_of(b, q, num_heads, KV_LORA_RANK, num_sms)[1]
        for b in range(1, batch_size + 1)
        for q in range(1, q_len + 1)
    )


def test_cute_dsl_mla_workspace_exports():
    from flashinfer.mla import _cute_dsl_workspace

    for name in EXPORTS:
        assert name in dir(mla)
        assert getattr(mla, name) is getattr(_cute_dsl_workspace, name)

    requirement = mla.get_cute_dsl_mla_decode_workspace_requirement(1, 1, 128)
    assert isinstance(requirement, mla.CuteDslMLADecodeWorkspaceRequirement)
    assert requirement.alignment == 32
    with pytest.raises(dataclasses.FrozenInstanceError):
        requirement.size_bytes = 0
    assert (
        mla.get_cute_dsl_mla_decode_workspace_size_bytes(1, 1, 128)
        == requirement.size_bytes
    )


@pytest.mark.parametrize(
    "args, kwargs, error, match",
    [
        ((0, 1, 128), {}, ValueError, "batch_size"),
        ((1, 0, 128), {}, ValueError, "q_len"),
        ((1, 1, 129), {}, ValueError, "num_heads"),
        ((1, 1, 128, 0), {}, ValueError, "kv_lora_rank"),
        ((1, 1, 128), {"variable_q": 1}, TypeError, "variable_q"),
        ((2, 8, 96), {"total_q": 2}, ValueError, "capture_range=False"),
        ((2, 8, 96), {"max_seq_len": 64}, ValueError, "capture_range=False"),
        ((2, 8, 96), {"total_q": 2, "capture_range": False}, ValueError, "total_q"),
        (
            (2, 8, 96),
            {"variable_q": True, "total_q": 17, "capture_range": False},
            ValueError,
            "total_q",
        ),
        ((1, 1, 128), {"cute_dsl_impl": "fastest"}, ValueError, "cute_dsl_impl"),
        ((1, 1, 128), {"has_sinks": True, "enable_dcp": True}, ValueError, "DCP"),
        (
            (1, 8, 128),
            {"variable_q": True, "cute_dsl_impl": "modular"},
            ValueError,
            "modular",
        ),
        (
            (1, 1, 128),
            {"cute_dsl_impl": "modular", "num_kv_splits": 4},
            ValueError,
            "num_kv_splits",
        ),
        ((1, 1, 128), {"num_kv_splits": 49}, ValueError, "num_kv_splits"),
        ((1, 1, 128), {"num_kv_splits": -1.0}, ValueError, "num_kv_splits"),
        ((1, 1, 128), {"num_kv_splits": True}, ValueError, "num_kv_splits"),
        ((1, 1, 128), {"device": "cpu"}, ValueError, "CUDA device"),
    ],
)
def test_cute_dsl_mla_workspace_validation(args, kwargs, error, match):
    with pytest.raises(error, match=match):
        mla.get_cute_dsl_mla_decode_workspace_requirement(*args, **kwargs)


@pytest.mark.parametrize("num_sms", [132, 148, 160, 212, 264])
@pytest.mark.parametrize("num_heads, q_len", [(16, 8), (96, 8), (128, 1), (128, 4)])
@pytest.mark.parametrize("variable_q", [False, True], ids=["fixed_q", "variable_q"])
def test_cute_dsl_mla_workspace_capture_range_is_tight_bound(
    monkeypatch, num_sms, num_heads, q_len, variable_q
):
    """The capture-range result equals the largest requirement of any covered launch."""
    _emulate_sms(monkeypatch, num_sms)
    batch_size = 16
    bound = mla.get_cute_dsl_mla_decode_workspace_size_bytes(
        batch_size, q_len, num_heads, variable_q=variable_q
    )
    assert bound == _monolithic_exhaustive(
        batch_size, q_len, num_heads, num_sms, variable_q
    )
    if variable_q:
        fixed = mla.get_cute_dsl_mla_decode_workspace_size_bytes(
            batch_size, q_len, num_heads
        )
        assert bound >= fixed


@pytest.mark.parametrize("num_sms", [148, 212])
def test_cute_dsl_mla_workspace_capture_range_modular(monkeypatch, num_sms):
    _emulate_sms(monkeypatch, num_sms)
    for kwargs in ({"cute_dsl_impl": "modular"}, {"has_sinks": True}):
        bound = mla.get_cute_dsl_mla_decode_workspace_size_bytes(16, 4, 128, **kwargs)
        assert bound == _modular_exhaustive(16, 4, 128, num_sms)


@pytest.mark.parametrize("num_sms, expected", [(148, 116_619_264), (212, 167_049_216)])
def test_cute_dsl_mla_workspace_kimi_k3_spec_decode(monkeypatch, num_sms, expected):
    """96 heads with 8-token variable-Q decode (Kimi-K3 with 7 draft tokens).

    vLLM's fixed 128 MiB buffer covers this on 148-SM GPUs but not on 212-SM
    GPUs, where three one-token requests already need 165,473,280 bytes.
    """
    _emulate_sms(monkeypatch, num_sms)
    bound = mla.get_cute_dsl_mla_decode_workspace_size_bytes(64, 8, 96, variable_q=True)
    assert bound == expected
    assert (bound > 128 * MIB) == (num_sms == 212)
    if num_sms == 212:
        exact = mla.get_cute_dsl_mla_decode_workspace_size_bytes(
            3, 8, 96, variable_q=True, total_q=3, capture_range=False
        )
        assert exact == 165_473_280


def test_cute_dsl_mla_workspace_exact_follows_launch_inputs(monkeypatch):
    _emulate_sms(monkeypatch, 148)
    size = mla.get_cute_dsl_mla_decode_workspace_size_bytes
    one_token = size(4, 8, 96, variable_q=True, total_q=4, capture_range=False)
    full = size(4, 8, 96, variable_q=True, total_q=32, capture_range=False)
    # More active query tiles leave fewer KV splits per tile.
    assert full < one_token
    # A short context bounds the split count; the default covers any length.
    short = size(1, 1, 128, max_seq_len=256, capture_range=False)
    assert short < size(1, 1, 128, capture_range=False)
    # An explicit single split needs no workspace.
    assert size(1, 1, 128, num_kv_splits=1, capture_range=False) == 0
    assert size(1, 1, 128, num_kv_splits=-1, capture_range=False) == size(
        1, 1, 128, capture_range=False
    )
    # Large batches run unsplit.
    assert size(1024, 1, 128, capture_range=False) == 0


def test_cute_dsl_mla_workspace_num_kv_splits_checked_before_cache():
    """A cached result for an integer split budget does not admit True or 1.0."""
    size = mla.get_cute_dsl_mla_decode_workspace_size_bytes
    assert size(1, 1, 128, num_kv_splits=1) == 0
    for value in (True, 1.0):
        with pytest.raises(ValueError, match="num_kv_splits"):
            size(1, 1, 128, num_kv_splits=value)


def test_cute_dsl_mla_workspace_queries_leave_launch_caches_alone():
    """Sizing scans bypass the kernels' launch caches and keep few results."""
    from flashinfer.cute_dsl.attention.monolithic.mla_decode import (
        _get_split_kv_and_workspace_size as monolithic_size,
    )
    from flashinfer.cute_dsl.attention.wrappers.batch_mla import (
        _get_split_kv_and_workspace_size as modular_size,
    )
    from flashinfer.mla import _cute_dsl_workspace

    def launch_cache_sizes():
        return (
            monolithic_size.cache_info().currsize,
            modular_size.cache_info().currsize,
        )

    before = launch_cache_sizes()
    size = mla.get_cute_dsl_mla_decode_workspace_size_bytes
    size(1024, 8, 96, variable_q=True)
    size(1024, 4, 128, has_sinks=True)
    size(64, 8, 96, variable_q=True, total_q=5, max_seq_len=4096, capture_range=False)
    assert launch_cache_sizes() == before
    assert _cute_dsl_workspace._capture_range_size_bytes.cache_info().maxsize == 64


def _make_inputs(q_lens, num_heads, seq_len, fixed_q_len=None, page_size=64):
    """Fixed Q when ``fixed_q_len`` is set, else compact variable Q from ``q_lens``."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    batch_size = len(q_lens)
    pages = (seq_len + page_size - 1) // page_size
    kv_cache = torch.randn(
        batch_size * pages, page_size, D_QK, dtype=torch.bfloat16, device=device
    )
    block_tables = torch.arange(
        batch_size * pages, dtype=torch.int32, device=device
    ).view(batch_size, pages)
    seq_lens = torch.full((batch_size,), seq_len, dtype=torch.int32, device=device)
    if fixed_q_len is not None:
        query = torch.randn(
            batch_size,
            fixed_q_len,
            num_heads,
            D_QK,
            dtype=torch.bfloat16,
            device=device,
        )
        cum_q, max_q_len = None, None
    else:
        query = torch.randn(
            sum(q_lens), num_heads, D_QK, dtype=torch.bfloat16, device=device
        )
        cum_q = torch.tensor(
            [0, *torch.tensor(q_lens).cumsum(0).tolist()],
            dtype=torch.int32,
            device=device,
        )
        max_q_len = 8
    return SimpleNamespace(
        query=query,
        kv_cache=kv_cache,
        block_tables=block_tables,
        seq_lens=seq_lens,
        max_seq_len=seq_len,
        cum_q=cum_q,
        max_q_len=max_q_len,
    )


def _decode(inputs, workspace, cute_dsl_impl):
    return mla.trtllm_batch_decode_with_kv_cache_mla(
        query=inputs.query,
        kv_cache=inputs.kv_cache,
        workspace_buffer=workspace,
        qk_nope_head_dim=128,
        kv_lora_rank=KV_LORA_RANK,
        qk_rope_head_dim=ROPE_DIM,
        block_tables=inputs.block_tables,
        seq_lens=inputs.seq_lens,
        max_seq_len=inputs.max_seq_len,
        bmm1_scale=1.0 / (D_QK**0.5),
        bmm2_scale=1.0,
        backend="cute-dsl",
        cute_dsl_impl=cute_dsl_impl,
        cum_seq_lens_q=inputs.cum_q,
        max_q_len=inputs.max_q_len,
    )


@pytest.mark.parametrize(
    "case",
    [
        # Kimi-K3-like spec decode: 96 heads, one token in each of 3 requests.
        dict(q_lens=[1, 1, 1], num_heads=96, impl="monolithic", fixed_q_len=None),
        dict(q_lens=[1, 1], num_heads=128, impl="monolithic", fixed_q_len=2),
        dict(q_lens=[1, 1], num_heads=128, impl="modular", fixed_q_len=1),
    ],
    ids=["monolithic_variable_q_h96", "monolithic_fixed_q", "modular_fixed_q"],
)
def test_cute_dsl_mla_workspace_exact_size_launches(case):
    """A buffer of exactly the reported size runs; one byte less is rejected."""
    seq_len = 4096
    fixed_q_len = case["fixed_q_len"]
    inputs = _make_inputs(case["q_lens"], case["num_heads"], seq_len, fixed_q_len)
    variable_q = fixed_q_len is None
    size = mla.get_cute_dsl_mla_decode_workspace_size_bytes(
        len(case["q_lens"]),
        8 if variable_q else fixed_q_len,
        case["num_heads"],
        variable_q=variable_q,
        total_q=sum(case["q_lens"]) if variable_q else None,
        max_seq_len=seq_len,
        cute_dsl_impl=case["impl"],
        capture_range=False,
    )
    assert size > 0, "case must exercise split-KV"

    roomy = torch.zeros(512 * MIB, dtype=torch.int8, device="cuda")
    reference = _decode(inputs, roomy, case["impl"])
    exact = torch.zeros(size, dtype=torch.int8, device="cuda")
    out = _decode(inputs, exact, case["impl"])
    torch.cuda.synchronize()
    torch.testing.assert_close(out, reference, rtol=0, atol=0)

    too_small = torch.zeros(size - 1, dtype=torch.int8, device="cuda")
    with pytest.raises(ValueError, match="workspace_buffer too small"):
        _decode(inputs, too_small, case["impl"])


def test_cute_dsl_mla_workspace_capture_range_serves_cuda_graphs():
    """One capture-range buffer serves variable-Q CUDA graphs of every batch size."""
    max_batch, num_heads, seq_len = 4, 96, 4096
    size = mla.get_cute_dsl_mla_decode_workspace_size_bytes(
        max_batch, 8, num_heads, variable_q=True
    )
    workspace = torch.zeros(size, dtype=torch.int8, device="cuda")
    roomy = torch.zeros(512 * MIB, dtype=torch.int8, device="cuda")
    for batch_size in range(1, max_batch + 1):
        inputs = _make_inputs([1] * batch_size, num_heads, seq_len)
        reference = _decode(inputs, roomy, "monolithic")
        _decode(inputs, workspace, "monolithic")  # warm up and compile eagerly
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = _decode(inputs, workspace, "monolithic")
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, reference, rtol=0, atol=0)
