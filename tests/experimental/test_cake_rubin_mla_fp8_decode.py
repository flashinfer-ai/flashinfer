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

Backend suite of the Cake FP8 MLA paged decode on Rubin
(``flashinfer.experimental.cake_rubin_mla_fp8_decode``): an FP32 reference
over the E4M3 operands (read in place from ``[.., latent + 64]`` rows) at the
shapes of ``tests/attention/test_trtllm_gen_mla.py``, E4M3 output and output
scale, the page-128 program through the prepared runner, requests shorter
than ``max_seq_len`` or than the query, CUDA-graph replay with changed
lengths, repeated launches bit for bit, a large call on its dealt program and the
refusals (GPU, SM107); the registry, ``build.json``, the program choice, the plan
and the workspace layout (CPU).

The suite imports only the package; the public route's tests are in
``test_cake_rubin_mla_fp8_decode_api.py``.
"""

import json
import math
from pathlib import Path

import pytest
import torch

from flashinfer.experimental.cake_rubin_mla_fp8_decode import cake_backend, cake_jit

PACKAGE_DIR = Path(cake_jit.__file__).resolve().parent
ROPE = 64
# Tolerances of the decode (P is E4M3 and the softmax runs in FP16): O 0.1 / 0.1,
# the base-2 LSE 0.05 + 0.01 |lse|.
O_ATOL = O_RTOL = 0.1
LSE_ATOL, LSE_RTOL = 0.05, 0.01
WORKSPACE_BYTES = 128 << 20


def _device_or_skip() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    index = torch.cuda.current_device()
    capability = tuple(torch.cuda.get_device_capability(index))
    if cake_jit.arch_for_capability(capability) is None:
        pytest.skip(
            f"compute capability {capability} is not an exported target {cake_jit.ARCHES}"
        )
    if not (PACKAGE_DIR / "build.json").exists():
        pytest.skip("the package has no build.json yet (not exported)")
    return torch.device("cuda", index)


_WORKSPACE: dict = {}


def _workspace(device: torch.device) -> torch.Tensor:
    # Zero on first use and kept for this decode alone (the merge flags).
    if device not in _WORKSPACE:
        _WORKSPACE[device] = torch.zeros(
            WORKSPACE_BYTES, dtype=torch.uint8, device=device
        )
    return _WORKSPACE[device]


def _fi_lengths(batch: int, max_len: int) -> list[int]:
    """The KV lengths ``tests/attention/test_trtllm_gen_mla.py`` draws."""
    torch.manual_seed(42)
    lens = [int(torch.randint(1, max_len, (1,)).item()) for _ in range(batch)]
    lens[-1] = max_len
    return lens


def _case(heads, latent, q_len, lens, page, device, *, codes=True, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    batch = len(lens)
    width = -(-max(lens) // page)
    pages = batch * width
    dim = latent + ROPE

    def draw(*shape):
        if codes:  # integers in [-2, 2], exact in E4M3
            x = torch.randint(-2, 3, shape, device=device, generator=g).float()
        else:
            x = torch.randn(shape, device=device, generator=g)
        return x.to(torch.float8_e4m3fn)

    query = draw(batch, q_len, heads, dim)
    kv = draw(pages, page, dim)
    table = (
        torch.randperm(pages, device=device, generator=g)
        .to(torch.int32)
        .view(batch, width)
    )
    seq = torch.tensor(lens, device=device, dtype=torch.int32)
    return query, kv, table, seq


def _reference(query, kv, table, lens, sm_scale, o_scale=1.0):
    """FP32 reference: token s of q_len sees the first n - (q_len - 1) + s keys;
    the LSE is base 2 of the scaled logits."""
    batch, q_len, heads, dim = query.shape
    latent = dim - ROPE
    page = kv.shape[1]
    q = query.float()
    flat = kv.float()
    out = torch.empty(batch, q_len, heads, latent, device=query.device)
    lse = torch.empty(batch, q_len, heads, device=query.device)
    for b, n in enumerate(lens):
        pages = table[b, : -(-n // page)].long()
        keys = flat[pages].reshape(-1, dim)[:n]
        s = torch.einsum("shd,kd->shk", q[b], keys) * (sm_scale * math.log2(math.e))
        visible = n - (q_len - 1) + torch.arange(q_len, device=query.device)
        live = torch.arange(n, device=query.device)[None, :] < visible[:, None]
        s = s.masked_fill(~live[:, None, :], -math.inf)
        top = s.amax(-1, keepdim=True)
        p = torch.exp2(s - top)
        total = p.sum(-1, keepdim=True)
        out[b] = (p @ keys[:, :latent]) / total * o_scale
        lse[b] = (top + torch.log2(total)).squeeze(-1)
    return out, lse


def _check(out, lse, ref_out, ref_lse):
    want = ref_out
    if out.dtype == torch.float8_e4m3fn:
        want = ref_out.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    torch.testing.assert_close(out.float(), want, atol=O_ATOL, rtol=O_RTOL)
    if lse is not None:
        torch.testing.assert_close(lse, ref_lse, atol=LSE_ATOL, rtol=LSE_RTOL)


def _decode(query, kv, table, seq, max_len, *, out=None, lse=None, **scales):
    """The package's call (the route's), into fresh BF16 ``out`` and FP32
    ``lse`` unless given."""
    batch, q_len, heads, dim = query.shape
    if out is None:
        out = torch.empty(
            batch, q_len, heads, dim - ROPE, dtype=torch.bfloat16, device=query.device
        )
    if lse is None:
        lse = torch.empty(batch, q_len, heads, device=query.device)
    cake_backend.rubin_mla_fp8_paged_decode(
        query,
        kv,
        table,
        seq,
        max_len,
        out,
        _workspace(query.device),
        bmm1_scale=scales.get("bmm1_scale", 0.0416),
        bmm2_scale=scales.get("bmm2_scale", 1.0),
        lse=lse,
    )
    return out, lse


# --------------------------------------------------------------------------- GPU


# The layer dimensions, batch sizes, page sizes and query tokens of
# test_trtllm_batch_decode_mla that the decode serves (kv_lora_rank 256 at
# page 64 only), KV lengths drawn as there (maximum 1024).
@pytest.mark.parametrize(
    "heads,latent,page",
    [(128, 512, 32), (128, 512, 64), (64, 512, 32), (64, 512, 64), (32, 256, 64)],
)
@pytest.mark.parametrize("batch", [1, 16, 128])
@pytest.mark.parametrize("q_len", [1, 2])
@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_decode_matches_reference(heads, latent, page, batch, q_len, scale):
    device = _device_or_skip()
    lens = _fi_lengths(batch, 1024)
    lens = [max(n, q_len) for n in lens]
    query, kv, table, seq = _case(heads, latent, q_len, lens, page, device)
    sm_scale = scale / math.sqrt(128 + 64)
    out, lse = _decode(query, kv, table, seq, 1024, bmm1_scale=sm_scale)
    _check(out, lse, *_reference(query, kv, table, lens, sm_scale))


# The grouped-head shapes of test_trtllm_batch_decode_grouped_mla (batch 1,
# page 32, maximum 1024): 128 / heads query tokens fold into one item.
@pytest.mark.parametrize("heads", [8, 16, 32])
@pytest.mark.parametrize("q_len", [2, 3, 8, 16, 32])
def test_grouped_heads_and_tokens(heads, q_len):
    device = _device_or_skip()
    lens = [1024]
    query, kv, table, seq = _case(heads, 512, q_len, lens, 32, device, seed=q_len)
    out, lse = _decode(query, kv, table, seq, 1024)
    _check(out, lse, *_reference(query, kv, table, lens, 0.0416))


@pytest.mark.parametrize("page", [32, 64])
@pytest.mark.parametrize(
    "heads,q_len,lens",
    [(128, 2, [8192] * 8), (64, 1, [3000, 129, 4100, 1]), (16, 8, [4096] * 4)],
)
def test_e4m3_output_and_output_scale(page, heads, q_len, lens):
    device = _device_or_skip()
    lens = [max(n, q_len) for n in lens]
    query, kv, table, seq = _case(heads, 512, q_len, lens, page, device)
    out = torch.empty(
        len(lens), q_len, heads, 512, dtype=torch.float8_e4m3fn, device=device
    )
    lse = torch.empty(len(lens), q_len, heads, device=device)
    _decode(
        query,
        kv,
        table,
        seq,
        max(lens),
        out=out,
        lse=lse,
        bmm1_scale=0.0416,
        bmm2_scale=2.0,
    )
    _check(out, lse, *_reference(query, kv, table, lens, 0.0416, o_scale=2.0))


def test_gaussian_inputs_and_ragged_long_rows():
    device = _device_or_skip()
    lens = [16400, 1000, 4500, 70] * 6
    query, kv, table, seq = _case(128, 512, 2, lens, 64, device, codes=False)
    sm_scale = 1.0 / math.sqrt(192)
    out, lse = _decode(query, kv, table, seq, max(lens), bmm1_scale=sm_scale)
    _check(out, lse, *_reference(query, kv, table, lens, sm_scale))


def test_page128_through_the_prepared_runner():
    device = _device_or_skip()
    lens = [1695, 1850, 1703, 1526]
    query, kv, table, seq = _case(128, 512, 1, lens, 128, device)
    out = torch.empty(4, 1, 128, 512, dtype=torch.float8_e4m3fn, device=device)
    lse = torch.empty(4, 1, 128, device=device)
    with pytest.raises(ValueError, match="seq_lens_host"):
        _decode(query, kv, table, seq, 1850, out=out)
    runner = cake_backend.prepare_rubin_mla_fp8_paged_decode(
        query,
        kv,
        table,
        seq,
        1850,
        out,
        _workspace(device),
        bmm1_scale=0.0416,
        bmm2_scale=1.0,
        lse=lse,
        seq_lens_host=lens,
    )
    runner.launch()
    _check(out, lse, *_reference(query, kv, table, lens, 0.0416))


@pytest.mark.parametrize(
    "heads,q_len,lens",
    [(128, 4, [0, 1, 2, 3, 4, 700]), (16, 8, [3, 0, 5000, 1]), (64, 2, [1, 1])],
)
def test_requests_shorter_than_the_query(heads, q_len, lens):
    """Every request is planned at ``max_seq_len`` and each part stops at its
    request's length: a token that sees no key (an empty request included)
    writes zeros and an LSE of -inf; the other tokens match the reference."""
    device = _device_or_skip()
    query, kv, table, seq = _case(
        heads, 512, q_len, [max(n, 1) for n in lens], 64, device
    )
    seq.copy_(torch.tensor(lens, dtype=torch.int32))
    out, lse = _decode(query, kv, table, seq, max(max(lens), q_len))
    visible = torch.tensor(lens, device=device)[:, None] - (q_len - 1)
    visible = visible + torch.arange(q_len, device=device)[None, :]
    live = visible >= 1
    ref_out, ref_lse = _reference_live(query, kv, table, lens, 0.0416)
    _check(out[live], lse[live], ref_out[live], ref_lse[live])
    assert (out[~live].float() == 0).all()
    assert (lse[~live] == -math.inf).all()


def _reference_live(query, kv, table, lens, sm_scale):
    """:func:`_reference` over the requests' tokens that see at least one key
    (the others are left NaN)."""
    batch, q_len, heads, dim = query.shape
    out = torch.full((batch, q_len, heads, dim - ROPE), math.nan, device=query.device)
    lse = torch.full((batch, q_len, heads), math.nan, device=query.device)
    for b, n in enumerate(lens):
        first = max(q_len - n, 0)  # the first token that sees a key
        if first >= q_len:
            continue
        # Tokens first.. of q_len: token s sees n - (q_len - 1) + s keys either way.
        o, l = _reference(query[b : b + 1, first:], kv, table[b : b + 1], [n], sm_scale)
        out[b, first:], lse[b, first:] = o[0], l[0]
    return out, lse


def test_cuda_graph_replay_reads_current_lengths_and_table():
    device = _device_or_skip()
    lens = [4096, 300, 2500, 4096]
    query, kv, table, seq = _case(64, 512, 2, lens, 64, device)
    out = torch.empty(4, 2, 64, 512, dtype=torch.bfloat16, device=device)
    lse = torch.empty(4, 2, 64, device=device)

    def call():
        _decode(query, kv, table, seq, 4096, out=out, lse=lse)

    call()  # the bucket's plan is uploaded outside capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    new_lens = [1000, 4000, 17, 2049]
    seq.copy_(torch.tensor(new_lens, dtype=torch.int32))
    table.copy_(table.flip(0))
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    _check(out, lse, *_reference(query, kv, table, new_lens, 0.0416))
    # Uniform, then short: each replay stops every part at the lengths it reads.
    for again in ([4096] * 4, [2, 3, 4096, 300]):
        seq.copy_(torch.tensor(again, dtype=torch.int32))
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        _check(out, lse, *_reference(query, kv, table, again, 0.0416))


def test_repeated_launches_are_bitwise_equal():
    device = _device_or_skip()
    lens = [9000, 512] * 8
    query, kv, table, seq = _case(128, 512, 4, lens, 32, device)
    first, lse1 = _decode(query, kv, table, seq, 9000)
    for _ in range(3):
        again, lse2 = _decode(query, kv, table, seq, 9000)
        assert torch.equal(first.view(torch.int16), again.view(torch.int16))
        assert torch.equal(lse1, lse2)


def test_a_large_call_runs_its_dealt_program():
    """At least DEAL_ITEMS_PER_CLUSTER work items per cluster run the dealt
    program: every item whole, taken from the workspace's ticket counter. The
    rows match the reference, a CUDA graph replays it over changed lengths (the
    launch leaves the counter zero) and two launches agree bit for bit."""
    device = _device_or_skip()
    clusters = cake_backend.device_clusters(device.index)
    q_len, heads = 16, 128
    batch = -(-cake_backend.DEAL_ITEMS_PER_CLUSTER * clusters // q_len)
    static, _ = cake_backend.program_for(torch.bfloat16, 64, 512, heads, q_len)
    dealt = cake_backend.dealt_record(static, batch, q_len, heads, clusters)
    assert cake_jit.MODULES[dealt]["build"].get("deal") is True
    lens = [max(n, q_len) for n in _fi_lengths(batch, 1024)]
    query, kv, table, seq = _case(heads, 512, q_len, lens, 64, device)
    out = torch.empty(batch, q_len, heads, 512, dtype=torch.bfloat16, device=device)
    lse = torch.empty(batch, q_len, heads, device=device)

    def call():
        _decode(query, kv, table, seq, 1024, out=out, lse=lse)

    call()
    torch.cuda.synchronize()
    _check(out, lse, *_reference(query, kv, table, lens, 0.0416))
    first = out.clone()
    call()
    torch.cuda.synchronize()
    assert torch.equal(first.view(torch.int16), out.view(torch.int16))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    for again in ([1024] * batch, lens[::-1]):
        seq.copy_(torch.tensor(again, dtype=torch.int32))
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        _check(out, lse, *_reference(query, kv, table, again, 0.0416))


@pytest.mark.parametrize(
    "heads,latent,page,match",
    [
        (24, 512, 64, "power of two"),
        (32, 256, 32, "no program"),
        (128, 512, 128, "seq_lens_host"),
    ],
)
def test_refusals_name_the_reason(heads, latent, page, match):
    device = _device_or_skip()
    query, kv, table, seq = _case(heads, latent, 1, [256, 256], page, device)
    out_dtype = torch.float8_e4m3fn if page == 128 else torch.bfloat16
    out = torch.empty(2, 1, heads, latent, dtype=out_dtype, device=device)
    with pytest.raises(ValueError, match=match):
        _decode(query, kv, table, seq, 256, out=out)


# --------------------------------------------------------------------------- CPU


def test_registry_and_build_manifest():
    manifest = json.loads((PACKAGE_DIR / "build.json").read_text())
    libraries = {entry["name"]: entry for entry in manifest["libraries"]}
    variants = set()
    for name, record in cake_jit.MODULES.items():
        assert record["arches"] == ["sm_107a"]
        entry = libraries[cake_jit.library_name(name, "sm_107a")]
        assert entry["arch"] == "sm_107a"
        assert record["kernel"] == record["library"] == name
        assert record["stage"] == "decode" and record["ffi_entry"] == "run"
        assert record["grid_rule"] == {"cluster": 2, "kind": "plan_clusters"}
        launch = record["launch"]
        assert tuple(launch["cluster"]) == (2, 1, 1)
        assert launch["cooperative"] is True and launch["use_pdl"] is False
        plan = record["arg_plan"]
        assert [key for kind, key in plan if kind == "grid"] == [
            "grid_x",
            "grid_y",
            "grid_z",
        ]
        assert {key for kind, key in plan if kind != "grid"} == set(record["logical"])
        variants.add((record["variant"], tuple(sorted(record["build"].items()))))
    assert len(variants) == len(cake_jit.MODULES) == 8


@pytest.mark.parametrize(
    "out_dtype,page,latent,heads,q_len,served",
    [
        (torch.bfloat16, 64, 512, 128, 1, True),
        (torch.float8_e4m3fn, 32, 512, 16, 8, True),
        (torch.bfloat16, 64, 256, 64, 2, True),
        (torch.bfloat16, 32, 256, 32, 1, False),
        (torch.float8_e4m3fn, 64, 256, 128, 1, False),
        (torch.float8_e4m3fn, 128, 512, 128, 1, True),
        (torch.bfloat16, 128, 512, 128, 1, False),
        (torch.float8_e4m3fn, 128, 512, 64, 1, False),
        (torch.bfloat16, 64, 512, 48, 1, False),
        (torch.float16, 64, 512, 128, 1, False),
    ],
)
def test_program_choice(out_dtype, page, latent, heads, q_len, served):
    record, reason = cake_backend.program_for(out_dtype, page, latent, heads, q_len)
    assert (record is not None) == served
    assert (reason is None) == served


def test_large_calls_take_the_dealt_program():
    static, _ = cake_backend.program_for(torch.bfloat16, 64, 512, 128, 16)
    assert not cake_jit.MODULES[static]["build"].get("deal")
    need = cake_backend.DEAL_ITEMS_PER_CLUSTER * 106
    big = cake_backend.dealt_record(static, -(-need // 16), 16, 128, 106)
    build = dict(cake_jit.MODULES[static]["build"], deal=True)
    assert cake_jit.MODULES[big]["build"] == build
    assert cake_backend.dealt_record(static, need // 16 - 1, 16, 128, 106) == static
    e4m3, _ = cake_backend.program_for(torch.float8_e4m3fn, 64, 512, 128, 16)
    assert cake_backend.dealt_record(e4m3, 4096, 16, 128, 106) == e4m3


@pytest.mark.parametrize(
    "lens,q_len,heads",
    [((4096,) * 128, 16, 128), ((300, 7, 4096) * 30, 4, 128), ((2000,) * 64, 2, 64)],
)
def test_dealt_plan_holds_every_item_whole(lens, q_len, heads):
    p = cake_backend.plan(lens, 106, seq_q=q_len, heads=heads, latent=512, deal=True)
    work = cake_backend.items(lens, q_len, heads)
    assert p.clusters == 106 and p.slots == 0 and p.index == (0, len(work))
    rows = [p.segments[8 * i : 8 * i + 8] for i in range(len(work))]
    assert [(r[0], r[1]) for r in rows] == [(b, g) for b, g, _ in work]
    assert all(
        r[2] == 0 and r[3] == n and r[4] == 1
        for r, (_, _, n) in zip(rows, work, strict=True)
    )


@pytest.mark.parametrize(
    "lens,q_len,heads,latent,clusters",
    [
        ((1024,) * 128, 1, 128, 512, 106),
        ((8192,) * 32, 2, 128, 512, 106),
        ((4096, 129, 1500, 8) * 4, 8, 16, 512, 106),
        ((3000, 128, 3) * 6, 3, 32, 512, 50),
        ((8192,) * 32, 1, 128, 256, 106),
        ((16400, 1000, 4500) * 20, 4, 128, 512, 106),
        ((5,), 1, 128, 512, 106),
    ],
)
def test_plan_covers_every_tile_once(lens, q_len, heads, latent, clusters):
    p = cake_backend.plan(lens, clusters, seq_q=q_len, heads=heads, latent=latent)
    assert 1 <= p.clusters <= clusters
    assert len(p.index) == p.clusters + 1 and p.index[0] == 0
    assert p.slots <= cake_backend.MAX_SLOTS
    work = cake_backend.items(lens, q_len, heads)
    covered = {i: [] for i in range(len(work))}
    groups = len(work) // len(lens)
    for i in range(p.index[-1]):
        request, group, first, tiles = p.segments[8 * i : 8 * i + 4]
        covered[request * groups + group].append((first, first + tiles))
    for i, (_, _, tiles) in enumerate(work):
        spans = sorted(covered[i])
        assert spans[0][0] == 0 and spans[-1][1] == tiles
        assert all(a[1] == b[0] for a, b in zip(spans, spans[1:], strict=False))


def test_flag_region_is_fixed_whatever_the_plan():
    small = cake_backend.workspace_layout(1, 128)
    large = cake_backend.workspace_layout(200, 1 << 20)
    assert small[0] == large[0]
    assert small[0].name == "part_flag" and small[0].offset == 0
    assert all(r.offset % cake_backend.ALIGN == 0 for r in large)
