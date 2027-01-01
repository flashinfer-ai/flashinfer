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

"""flashinfer.sdsa.core_attention_fp8 (compute capability 9.0) against an FP32
reference, and against core_attention_nvfp4: over the FP8 bytes the stock NVFP4
conversion writes, the FP8 kernels give the NVFP4 kernels' bits."""

import pytest
import torch

import flashinfer.cake_sdsa_nvfp4 as cake
from flashinfer.sdsa import core_attention as core
from flashinfer.sdsa import core_attention_fp8

from .test_core_attention_nvfp4 import (
    BMM1,
    BMM2,
    DECODE_CASES,
    HEAD_DIM,
    HEADS,
    K_SCALES,
    PAGE,
    PAGE_BYTES,
    PREFILL_CASES,
    TOP_K,
    V_DATA,
    V_SCALES,
    _case_id,
    _dequantize,
    _workspace,
    decode,
    make_inputs,
    prefill,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="SDSA FP8 core attention runs on compute capability 9.0",
)

# Compare relative RMS error against FP32 with unrounded probabilities.
MAX_REL_RMS, MAX_ROW_REL_RMS, MIN_COSINE = 0.03, 0.06, 0.999

# Shapes for each row grouping of small_fp8 (warp-specialized): G = 1, 2 (2
# rows from 32 requests) and 4 (3 or 4 rows from 32 requests).
FP8_DECODE_CASES = DECODE_CASES + [decode(40, 2, 20000), decode(200, 1, 3000)]


def make_fp8_inputs(case, heads=HEADS, seed=0, width=None):
    """make_inputs with an FP8 cache [pages, 64, 512] of N(0, 1) values in E4M3;
    page 0 (never a request's) holds NaN."""
    a = make_inputs(case, heads=heads, seed=seed, width=width)
    pages = a["kv_cache"].shape[0]
    gen = torch.Generator().manual_seed(seed + 1)
    cache = torch.randn(pages, PAGE, 2 * HEAD_DIM, generator=gen).to(
        torch.float8_e4m3fn
    )
    cache.view(torch.uint8)[0] = 0x7F
    a["kv_cache"] = cache.cuda()
    return a


def reference(a, live_requests):
    """FP32 output of the requests in ``live_requests``: {request: [rows, heads, 256]}."""
    query, positions, table = a["query"], a["positions"], a["block_table"]
    rows = query.shape[0] // table.shape[0]
    result = {}
    for b in live_requests:
        selected = positions[b * rows : (b + 1) * rows]
        length = int(selected.max()) + 1
        tokens = a["kv_cache"][table[b, : -(-length // PAGE)].long()].float()
        tokens = tokens.reshape(-1, 2 * HEAD_DIM)
        keys, values = tokens[:, :HEAD_DIM], tokens[:, HEAD_DIM:]
        out = []
        for start in range(0, rows, 256):
            chunk = selected[start : start + 256].long()
            q = query[b * rows + start : b * rows + start + len(chunk)].float()
            scores = torch.einsum("nhd,nkd->nhk", q, keys[chunk.clamp(min=0)]) * BMM1
            scores = scores.masked_fill((chunk < 0)[:, None, :], float("-inf"))
            p = torch.softmax(scores, dim=-1)
            out.append(
                torch.einsum("nhk,nkd->nhd", p, values[chunk.clamp(min=0)]) * BMM2
            )
        result[b] = torch.cat(out)
    return result


def assert_close(case, a, out):
    _, batch, rows, _, _, empty = case
    live = batch - empty
    picks = (
        list(range(live))
        if live <= 6
        else sorted({round(i * (live - 1) / 5) for i in range(6)})
    )
    ref = reference(a, picks)
    want = torch.cat([ref[b] for b in picks]).double()
    got = torch.cat([out[b * rows : (b + 1) * rows] for b in picks]).double()
    assert torch.isfinite(out[: live * rows].float()).all()
    rel_rms = float((got - want).norm() / want.norm())
    row_rel_rms = float(
        ((got - want).norm(dim=-1) / want.norm(dim=-1).clamp(min=1e-6)).max()
    )
    cosine = float(
        torch.nn.functional.cosine_similarity(got.flatten(), want.flatten(), dim=0)
    )
    assert (
        rel_rms <= MAX_REL_RMS
        and row_rel_rms <= MAX_ROW_REL_RMS
        and cosine >= MIN_COSINE
    ), f"rel RMS {rel_rms:.4f}, worst row {row_rel_rms:.4f}, cosine {cosine:.5f}"


def _module():
    if cake.module("sm90") is None:
        pytest.fail("the sm90 Cake SDSA kernels failed to build")


def _call(a, workspace=None, out=None):
    return core_attention_fp8(
        a["query"],
        a["kv_cache"],
        a["positions"],
        a["block_table"],
        _workspace(torch.cuda.current_device()) if workspace is None else workspace,
        bmm1_scale=BMM1,
        bmm2_scale=BMM2,
        out=out,
    )


@pytest.mark.parametrize("heads", [0, 1])
def test_fp8_empty_call_heads(heads, monkeypatch):
    monkeypatch.setattr(cake, "module", lambda target: object())
    inputs = dict(
        query=torch.empty(0, heads, HEAD_DIM, device="cuda", dtype=torch.float8_e4m3fn),
        kv_cache=torch.empty(
            1, PAGE, 2 * HEAD_DIM, device="cuda", dtype=torch.float8_e4m3fn
        ),
        positions=torch.empty(0, TOP_K, device="cuda", dtype=torch.int32),
        block_table=torch.zeros(1, 1, device="cuda", dtype=torch.int32),
    )
    out = torch.empty_like(inputs["query"], dtype=torch.bfloat16)
    if heads == 0:
        with pytest.raises(ValueError, match="1 to 32 heads"):
            _call(inputs, out=out)
    else:
        assert _call(inputs, out=out) is out


def test_fp8_sliced_positions():
    _module()
    inputs = make_fp8_inputs(decode(32, 2, 512), heads=8)
    expected = _call(inputs)
    positions = inputs["positions"]
    sliced = positions.new_empty(positions.numel() + 1)[1:].view_as(positions)
    assert sliced.is_contiguous() and sliced.data_ptr() % 16 == positions.element_size()
    inputs["positions"] = sliced.copy_(positions)
    torch.testing.assert_close(_call(inputs), expected, rtol=0, atol=0)


def test_fp8_padded_prefill_keeps_short_tail(monkeypatch):
    _module()
    rows = core._PAD_BYTES // (TOP_K * 4) + 1
    positions = torch.full((rows, 4), -1, device="cuda", dtype=torch.int32)
    positions[:, 0] = 0
    inputs = dict(
        query=torch.zeros(rows, 1, HEAD_DIM, device="cuda").to(torch.float8_e4m3fn),
        kv_cache=torch.ones(1, PAGE, 2 * HEAD_DIM, device="cuda").to(
            torch.float8_e4m3fn
        ),
        positions=positions,
        block_table=torch.zeros(1, 1, device="cuda", dtype=torch.int32),
    )
    run = cake.run
    launches = []

    def record(target, kernel, query, *args):
        launches.append((kernel, query.shape[0]))
        run(target, kernel, query, *args)

    monkeypatch.setattr(cake, "run", record)
    out = _call(inputs)
    assert launches == [(cake.PREFILL_FP8, rows - 1), (cake.PREFILL_FP8, 1)]
    torch.testing.assert_close(out, torch.full_like(out, BMM2), rtol=0, atol=0)


@pytest.mark.parametrize("heads", [32, 8])
@pytest.mark.parametrize("case", FP8_DECODE_CASES + PREFILL_CASES, ids=_case_id)
def test_fp8_routed(case, heads):
    """The routed call (small_fp8 for decode rows, prefill_fp8 for chunks) is
    correct, does not store past the real heads and leaves the workspace head
    zero."""
    _module()
    a = make_fp8_inputs(case, heads=heads)
    rows = a["query"].shape[0]
    # a guard row past the end of out: a store past the real heads lands in it
    buffer = torch.full(
        (rows + 1, heads, HEAD_DIM), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    workspace = _workspace(torch.cuda.current_device())
    _call(a, out=buffer[:rows])
    torch.cuda.synchronize()
    assert buffer[rows].isnan().all()
    assert_close(case, a, buffer[:rows])
    assert not workspace[: core.ZEROED_WORKSPACE_BYTES].any()


@pytest.mark.parametrize("heads", [16, 1])
@pytest.mark.parametrize(
    "case", [decode(48, 3, 40000), prefill(2, 1000, 32768, omega=0.0)], ids=_case_id
)
def test_fp8_heads(case, heads):
    """Tensor parallel shards (16 heads) and one head."""
    _module()
    a = make_fp8_inputs(case, heads=heads)
    assert_close(case, a, _call(a))


@pytest.mark.parametrize(
    "case", [decode(5, 4, 3000), prefill(1, 700, 4000)], ids=_case_id
)
def test_fp8_small_top_k(case):
    """top_k below 2048 runs padded with -1 to 2048 positions."""
    _module()
    a = make_fp8_inputs(case)
    full = a["positions"]
    # keep each row's first 1024 selections (the valid ones come first)
    a["positions"] = full[:, :1024].contiguous()
    out = _call(a)
    assert_close(case, a, out)


def _stock_fp8_cache(kv_cache):
    """The FP8 cache [pages, 64, 512] of the stock NVFP4 conversion's bytes:
    RN_E4M3(fl(e2m1 x scale) x fl(1/6)), K then V per token."""
    flat = kv_cache.view(-1, PAGE_BYTES)
    sixth = torch.tensor(1 / 6, dtype=torch.float32)
    sides = [
        (_dequantize(flat, 0, K_SCALES, False) * sixth).to(torch.float8_e4m3fn),
        (_dequantize(flat, V_DATA, V_SCALES, True) * sixth).to(torch.float8_e4m3fn),
    ]
    return torch.cat(sides, dim=-1).contiguous()


def _nvfp4_small_warp_specialized(case):
    """small takes the warp-specialized kernel (small/main.cu WarpSpecialized),
    the one small_fp8 always takes."""
    _, batch, rows, _, _, _ = case
    return 16 < batch <= 128 if rows == 1 else batch * rows > 8


@pytest.mark.parametrize(
    "nvfp4_kernel, case",
    [("small", c) for c in FP8_DECODE_CASES if _nvfp4_small_warp_specialized(c)]
    + [("prefill", c) for c in PREFILL_CASES],
    ids=lambda x: x if isinstance(x, str) else _case_id(x),
)
def test_fp8_same_bits_as_nvfp4(nvfp4_kernel, case):
    """The FP8 kernels share the NVFP4 kernels' arithmetic: over the bytes the
    NVFP4 conversion gives (and the 6 of its scale in the BMM scales) they
    write the same bits as small and prefill over the NVFP4 cache."""
    _module()
    a = make_inputs(case, heads=8)
    rows = a["query"].shape[0]
    scratch = _workspace(torch.cuda.current_device())[core.ZEROED_WORKSPACE_BYTES :]
    args = (a["positions"], a["block_table"], scratch)
    nvfp4_out = torch.empty_like(a["query"], dtype=torch.bfloat16)
    cake.run(
        "sm90", nvfp4_kernel, a["query"], a["kv_cache"], *args, BMM1, BMM2, nvfp4_out
    )
    fp8_cache = _stock_fp8_cache(a["kv_cache"])
    fp8_out = torch.empty_like(nvfp4_out)
    cake.run(
        "sm90",
        nvfp4_kernel + "_fp8",
        a["query"],
        fp8_cache,
        *args,
        BMM1 * 6,
        BMM2 * 6,
        fp8_out,
    )
    torch.cuda.synchronize()
    live = (case[1] - case[5]) * case[2]
    assert torch.isfinite(fp8_out[:live].float()).all()
    torch.testing.assert_close(fp8_out[:live], nvfp4_out[:live], rtol=0, atol=0)
    assert rows >= live


def test_fp8_cuda_graph():
    """A captured call replays to the eager result, with new inputs in place."""
    _module()
    case = decode(16, 4, 65536)
    a = make_fp8_inputs(case, seed=1)
    out = torch.empty(a["query"].shape, dtype=torch.bfloat16, device="cuda")
    workspace = _workspace(torch.cuda.current_device())
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _call(a, workspace, out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _call(a, workspace, out)
    b = make_fp8_inputs(case, seed=2)
    for name in ("query", "kv_cache", "positions", "block_table"):
        a[name].copy_(b[name])
    graph.replay()
    torch.cuda.synchronize()
    replayed = out.clone()
    _call(a, workspace, out)
    torch.cuda.synchronize()
    torch.testing.assert_close(replayed, out, rtol=0, atol=0)
    assert_close(case, b, replayed)


def test_fp8_rejects_nvfp4_cache():
    _module()
    a = make_inputs(decode(1, 1, 100))
    with pytest.raises(ValueError, match="kv_cache"):
        _call(a)


def test_fp8_routing():
    assert cake.select_fp8_kernel(1) == cake.SMALL_FP8
    assert cake.select_fp8_kernel(cake.MAX_DECODE_ROWS) == cake.SMALL_FP8
    assert cake.select_fp8_kernel(cake.MAX_DECODE_ROWS + 1) == cake.PREFILL_FP8
    _module()
    for kernel in (cake.SMALL_FP8, cake.PREFILL_FP8):
        need = cake.module("sm90").workspace_bytes(cake.KERNEL_IDS[kernel])
        assert 0 <= need <= core.MIN_WORKSPACE_BYTES - core.ZEROED_WORKSPACE_BYTES
