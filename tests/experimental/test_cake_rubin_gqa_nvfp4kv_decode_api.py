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

Public-route suite of the Cake NVFP4-KV paged GQA decode on Rubin:
``flashinfer.decode.trtllm_batch_decode_with_kv_cache(..., backend="cake")``
on SM107 over a cache from ``nvfp4_quantize_paged_kv_cache``, held to the
NVFP4-KV criteria of ``tests/attention/test_trtllm_gen_attention_decode.py``
(element tolerance 0.5 / 0.5 with 10% mismatches, cosine similarity above
0.86) against a BF16 reference over the unquantized cache, at that file's
served one-token shapes, with NHD and HND layouts, a strided query, BF16
output and a counter buffer; a split launch against the backend's own call;
and the refusals of the route.
"""

import math

import pytest
import torch

import flashinfer
from flashinfer.experimental.cake_rubin_gqa_nvfp4kv_decode import (
    cake_backend,
    cake_jit,
)
from flashinfer.quantization.fp4_quantization import nvfp4_quantize_paged_kv_cache

D = 128


def _device_or_skip() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    index = torch.cuda.current_device()
    capability = tuple(torch.cuda.get_device_capability(index))
    if cake_jit.arch_for_capability(capability) is None:
        pytest.skip(f"compute capability {capability} is not SM107")
    return torch.device("cuda", index)


def _case(batch, heads_q, heads_kv, lens, page, layout, device, seed=0):
    torch.manual_seed(seed)
    width = -(-max(lens) // page)
    pages = batch * width
    shape = (
        (pages, heads_kv, page, D) if layout == "HND" else (pages, page, heads_kv, D)
    )
    k = torch.randn(shape, dtype=torch.bfloat16, device=device)
    v = torch.randn(shape, dtype=torch.bfloat16, device=device)
    # Outlier channels stress the per-block scales (as the trtllm-gen tests do).
    k[..., 32:48] *= 30.0
    v[..., 32:48] *= 2.0
    kv, kv_sf, k_scale, v_scale = nvfp4_quantize_paged_kv_cache(k, v, kv_layout=layout)
    q = torch.randn(batch, heads_q, D, dtype=torch.bfloat16, device=device)
    q_scale = q.abs().amax().float().item() / 448.0 * 10
    q8 = (q.float() / q_scale).to(torch.float8_e4m3fn)
    table = torch.randperm(pages, device=device).int().view(batch, width)
    seq = torch.tensor(lens, dtype=torch.int32, device=device)
    return dict(
        q8=q8,
        q_ref=q8.float() * q_scale,
        k=k,
        v=v,
        kv=kv,
        kv_sf=kv_sf,
        table=table,
        seq=seq,
        lens=lens,
        layout=layout,
        page=page,
        bmm1=q_scale * k_scale / math.sqrt(D),
        bmm2=v_scale,
    )


def _reference(c):
    k, v = c["k"].float(), c["v"].float()
    if c["layout"] == "NHD":
        k, v = k.transpose(1, 2), v.transpose(1, 2)
    batch, heads_q, _ = c["q8"].shape
    heads_kv = k.shape[1]
    out = torch.zeros(batch, heads_q, D, device=k.device)
    for b, n in enumerate(c["lens"]):
        ids = c["table"][b, : -(-n // c["page"])].long()
        kb = k[ids].transpose(0, 1).reshape(heads_kv, -1, D)[:, :n]
        vb = v[ids].transpose(0, 1).reshape(heads_kv, -1, D)[:, :n]
        q = c["q_ref"][b].view(heads_kv, -1, D)
        p = torch.softmax(q @ kb.transpose(1, 2) / math.sqrt(D), dim=-1)
        out[b] = (p @ vb).reshape(heads_q, D)
    return out


def _decode(c, workspace, **kw):
    return flashinfer.decode.trtllm_batch_decode_with_kv_cache(
        kw.pop("query", c["q8"]),
        c["kv"],
        workspace,
        c["table"],
        c["seq"],
        max(c["lens"]),
        bmm1_scale=c["bmm1"],
        bmm2_scale=c["bmm2"],
        kv_cache_sf=c["kv_sf"],
        kv_layout=c["layout"],
        backend="cake",
        **kw,
    )


def _check(out, ref):
    out = out.float()
    bad = ~torch.isclose(out, ref, rtol=0.5, atol=0.5)
    assert bad.sum().item() <= int(0.10 * out.numel())
    cos = torch.nn.functional.cosine_similarity(out.reshape(-1), ref.reshape(-1), dim=0)
    assert cos.item() > 0.86


# The one-token NVFP4-KV shapes of test_trtllm_gen_attention_decode.py the route
# serves (batch, query heads, KV heads, KV lengths of its seed-0 draw, page).
SERVED = [
    (4, 2, 2, [96, 37, 57, 111], 16),
    (4, 10, 2, [96, 37, 57, 111], 32),
    (128, 10, 2, None, 64),
    (256, 32, 4, None, 64),
]


def _lens(batch):
    torch.manual_seed(0)
    lens = torch.randint(0, 111, (batch,), dtype=torch.int)
    lens[-1] = 110
    return [int(n) + 1 for n in lens]


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize(
    "shape", SERVED, ids=lambda s: f"b{s[0]}h{s[1]}kv{s[2]}p{s[4]}"
)
def test_route_matches_reference(layout, shape):
    device = _device_or_skip()
    batch, hq, hkv, lens, page = shape
    lens = lens or _lens(batch)
    c = _case(batch, hq, hkv, lens, page, layout, device)
    workspace = torch.empty(128 << 20, dtype=torch.uint8, device=device)
    out = _decode(c, workspace, out_dtype=torch.float8_e4m3fn)
    assert out.dtype == torch.float8_e4m3fn
    _check(out, _reference(c))


def test_bf16_output_strided_query_counters_and_window():
    device = _device_or_skip()
    c = _case(2, 64, 8, [111, 57], 16, "HND", device, seed=1)
    workspace = torch.empty(128 << 20, dtype=torch.uint8, device=device)
    counters = torch.zeros(1 << 16, dtype=torch.uint8, device=device)
    wide = torch.zeros(2, 64, 2 * D, dtype=torch.float8_e4m3fn, device=device)
    wide[..., :D] = c["q8"]
    out = torch.empty(2, 64, D, dtype=torch.bfloat16, device=device)
    got = _decode(
        c,
        workspace,
        query=wide[..., :D],
        out=out,
        multi_ctas_kv_counter_buffer=counters,
        window_left=127,
        enable_pdl=True,
    )
    assert got.data_ptr() == out.data_ptr()
    _check(out, _reference(c))
    again = _decode(c, workspace, out_dtype=torch.bfloat16)
    assert torch.equal(again.view(torch.uint8), out.view(torch.uint8))


@pytest.mark.parametrize("counters", [False, True])
def test_split_launch_is_the_backend_call(counters):
    """A long request splits its blocks; the route launches what the backend's
    own call launches, with the caller's counter buffer or a fresh one."""
    device = _device_or_skip()
    c = _case(2, 64, 8, [4000, 1500], 16, "HND", device, seed=1)
    workspace = torch.empty(128 << 20, dtype=torch.uint8, device=device)
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    assert cake_backend.plan(2, 8, 4000, sm_count, 8)[0] > 1
    buffer = torch.zeros(1 << 16, dtype=torch.uint8, device=device)
    kw = {"multi_ctas_kv_counter_buffer": buffer} if counters else {}
    got = _decode(c, workspace, out_dtype=torch.bfloat16, **kw)
    assert torch.count_nonzero(buffer).item() == 0
    want = torch.empty_like(got)
    cake_backend.paged_decode(
        c["q8"],
        c["kv"][0],
        c["kv"][1],
        c["kv_sf"][0],
        c["kv_sf"][1],
        c["table"],
        c["seq"],
        4000,
        bmm1_scale=c["bmm1"],
        bmm2_scale=c["bmm2"],
        out=want,
        workspace=workspace,
        counters=torch.zeros(1 << 16, dtype=torch.uint8, device=device),
    )
    assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"q_len_per_req": 2}, "one query token"),
        ({"window_left": 16}, "sliding window"),
        ({"sinks": "sinks"}, "sinks"),
        ({"bmm1_scale": "tensor"}, "host float"),
        ({"return_lse": True}, "LSE"),
    ],
)
def test_route_refusals(kw, match):
    device = _device_or_skip()
    c = _case(1, 8, 1, [200], 16, "HND", device)
    if kw.get("q_len_per_req") == 2:
        kw["query"] = c["q8"].repeat(2, 1, 1)
    workspace = torch.empty(128 << 20, dtype=torch.uint8, device=device)
    if kw.get("sinks") == "sinks":
        kw["sinks"] = torch.zeros(8, dtype=torch.float32, device=device)
    if kw.get("bmm1_scale") == "tensor":
        c["bmm1"] = torch.tensor(c["bmm1"], dtype=torch.float32, device=device)
        kw.pop("bmm1_scale")
    with pytest.raises(ValueError, match=match):
        _decode(c, workspace, out_dtype=torch.float8_e4m3fn, **kw)
