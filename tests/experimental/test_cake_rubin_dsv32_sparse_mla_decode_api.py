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

Tests of the ``backend="cake"`` route of
``flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla`` with
``sparse_mla_top_k`` on SM107, the Cake DeepSeek-V3.2 static sparse MLA decode
(``test_cake_rubin_dsv32_sparse_mla_decode.py`` tests the package itself).

The correctness cases are the 128-head cases of
``tests/attention/test_trtllm_gen_mla.py::test_trtllm_batch_decode_mla_sparse``
through its driver (its inputs, reference and tolerances) with
``backend="cake"``, and the driver at four speculative tokens.
"""

import warnings

import pytest
import torch

import flashinfer
from flashinfer.api_logging import ExperimentalWarning
from tests.attention.test_trtllm_gen_mla import trtllm_batch_decode_mla_sparse
from tests.experimental.test_cake_rubin_dsv32_sparse_mla_decode import (
    WORKSPACE_BYTES,
    _device_or_skip,
)


@pytest.mark.parametrize("batch_size", [1, 2, 4, 16, 32, 64, 128])
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
@pytest.mark.parametrize("q_len_per_request", [1, 2])
@pytest.mark.parametrize("topk", [128, 2048])
@pytest.mark.parametrize("is_varlen", [False, True])
@pytest.mark.parametrize("enable_pdl", [True, False, None])
@pytest.mark.parametrize("qk_nope_head_dim", [128, 192])
def test_sparse_decode(
    batch_size, dtype, q_len_per_request, topk, is_varlen, enable_pdl, qk_nope_head_dim
) -> None:
    # The driver allocates on cuda:0 and reads the current device: guard cuda:0
    # and make it current.
    device = _device_or_skip(0)
    with torch.cuda.device(device), warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        trtllm_batch_decode_mla_sparse(
            batch_size,
            1.0,
            dtype,
            q_len_per_request,
            topk,
            is_varlen,
            enable_pdl,
            "cake",
            qk_nope_head_dim,
            128,
        )


@pytest.mark.parametrize("batch_size", [2, 8, 32])
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_sparse_decode_four_speculative_tokens(batch_size, dtype) -> None:
    device = _device_or_skip(0)  # as test_sparse_decode
    with torch.cuda.device(device), warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        trtllm_batch_decode_mla_sparse(
            batch_size, 1.0, dtype, 4, 2048, False, False, "cake", 128, 128
        )


def _inputs(device, dtype, batch=4, q_len=2, top_k=256, page=32, seq_len=1024):
    g = torch.Generator(device="cpu").manual_seed(7)
    pages = batch * seq_len // page
    query = torch.randn(batch, q_len, 128, 576, generator=g).clamp(-1, 1)
    kv = torch.randn(pages, 1, page, 576, generator=g).clamp(-1, 1)
    # Each token's list: request b's rows b * seq_len .. in a random order.
    idx = torch.stack(
        [
            torch.stack(
                [
                    torch.randperm(seq_len, generator=g)[:top_k] + b * seq_len
                    for _ in range(q_len)
                ]
            )
            for b in range(batch)
        ]
    ).int()
    return dict(
        query=query.to(dtype).to(device),
        kv_cache=kv.to(dtype).to(device),
        block_tables=idx.to(device),
        seq_lens=torch.full((batch,), seq_len, dtype=torch.int32, device=device),
        max_seq_len=seq_len,
        sparse_mla_top_k=top_k,
    )


def _call(workspace, **kw):
    args = dict(
        workspace_buffer=workspace,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        bmm1_scale=576**-0.5,
        bmm2_scale=1.0,
        backend="cake",
    )
    args.update(kw)
    return flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla(**args)


def test_experimental_warning() -> None:
    from flashinfer.api_logging import _WARNED_EXPERIMENTAL_BACKENDS

    device = _device_or_skip()
    workspace = torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device=device)
    _WARNED_EXPERIMENTAL_BACKENDS.discard(
        ("trtllm_batch_decode_with_kv_cache_mla", "cake")
    )
    with pytest.warns(ExperimentalWarning, match="cake"):
        _call(workspace, **_inputs(device, torch.float8_e4m3fn))


def _refusals(device):
    e4m3 = _inputs(device, torch.float8_e4m3fn)
    heads64 = dict(e4m3, query=e4m3["query"][:, :, :64].contiguous())
    fp16 = _inputs(device, torch.float16)
    top_k_254 = dict(
        e4m3,
        sparse_mla_top_k=254,
        block_tables=e4m3["block_tables"][..., :254].contiguous(),
    )
    return [
        (heads64, "128 query heads"),
        (fp16, "bfloat16"),
        (top_k_254, "multiple of 4"),
        (dict(e4m3, bmm2_scale=0.5), "bmm2_scale"),
        (dict(e4m3, return_lse=True), "lse"),
        (dict(e4m3, use_fp16_softmax=True), "use_fp16_softmax"),
        (
            dict(
                e4m3,
                multi_ctas_kv_counter_buffer=torch.zeros(
                    4096, dtype=torch.int32, device=device
                ),
            ),
            "multi_ctas_kv_counter_buffer",
        ),
        (dict(e4m3, query=torch.cat([e4m3["query"]] * 2, -1)[..., :576]), "contiguous"),
    ]


def test_refusals() -> None:
    device = _device_or_skip()
    workspace = torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device=device)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        for args, words in _refusals(device):
            with pytest.raises(ValueError, match=words):
                _call(workspace, **args)


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_a_call_with_out_allocates_nothing(dtype) -> None:
    """The backend allocates no device memory: a call given ``out`` allocates
    nothing, and one without it allocates only the output it returns."""
    device = _device_or_skip()
    workspace = torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device=device)
    kw = _inputs(device, dtype)
    out = torch.empty(4, 2, 128, 512, dtype=torch.bfloat16, device=device)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        _call(workspace, out=out, **kw)  # loads the programs
        torch.cuda.synchronize(device)
        before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        for _ in range(4):
            assert _call(workspace, out=out, **kw) is out
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == before
        fresh = _call(workspace, **kw)
        assert fresh is not out and torch.equal(fresh, out)


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_graph_replay_reads_new_inputs(dtype) -> None:
    device = _device_or_skip()
    workspace = torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device=device)
    kw = _inputs(device, dtype)
    first = _inputs(device, dtype)
    out = torch.empty(4, 2, 128, 512, dtype=torch.bfloat16, device=device)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        _call(workspace, out=out, **kw)  # loads the programs outside capture
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _call(workspace, out=out, **kw)
        g = torch.Generator(device="cpu").manual_seed(11)
        kw["query"].copy_(
            torch.randn(kw["query"].shape, generator=g).clamp(-1, 1).to(dtype)
        )
        graph.replay()
        replayed = out.clone()
        eager = _call(workspace, **kw)
        assert torch.equal(replayed, eager)
        assert not torch.equal(replayed, _call(workspace, **first))
