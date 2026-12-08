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
lengths, repeated launches bit for bit, a large call on its dealt program,
the route's kept calls (the arguments of the checked path, and every refusal
after one) and the refusals (GPU, SM107); the loader's programs, the program
choice, the plan and the workspace layout (CPU).

The suite imports only the package and its generated loader; the public
route's tests are in ``test_cake_rubin_mla_fp8_decode_api.py``.
"""

import math

import pytest
import torch

from flashinfer.experimental.cake_rubin_mla_fp8_decode import cake_backend
from flashinfer.jit import cake_rubin_mla_fp8_decode as programs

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
    if cake_backend.PAGE128.target_for(capability) is None:
        pytest.skip(
            f"compute capability {capability} is not a target "
            f"{cake_backend.PAGE128.targets}"
        )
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
    """Every request is planned at ``max(max_seq_len, q_len)`` (``max_seq_len``
    the longest request, below q_len in the last case) and each part stops at
    its request's length: a token that sees no key (an empty request included)
    writes zeros and an LSE of -inf; the other tokens match the reference."""
    device = _device_or_skip()
    query, kv, table, seq = _case(
        heads, 512, q_len, [max(n, 1) for n in lens], 64, device
    )
    seq.copy_(torch.tensor(lens, dtype=torch.int32))
    out, lse = _decode(query, kv, table, seq, max(lens))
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
    dealt = cake_backend.dealt_program(static, batch, q_len, heads, clusters)
    assert dealt is cake_backend.DEALT[static]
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


def test_the_prepared_runner_takes_host_lengths_below_the_query():
    device = _device_or_skip()
    lens, q_len = [1, 3, 0, 700], 4
    query, kv, table, seq = _case(64, 512, q_len, [max(n, 1) for n in lens], 64, device)
    seq.copy_(torch.tensor(lens, dtype=torch.int32))
    out = torch.empty(4, q_len, 64, 512, dtype=torch.bfloat16, device=device)
    lse = torch.empty(4, q_len, 64, device=device)
    cake_backend.prepare_rubin_mla_fp8_paged_decode(
        query,
        kv,
        table,
        seq,
        max(lens),
        out,
        _workspace(device),
        bmm1_scale=0.0416,
        bmm2_scale=1.0,
        lse=lse,
        seq_lens_host=lens,
    ).launch()
    visible = torch.tensor(lens, device=device)[:, None] - (q_len - 1)
    live = visible + torch.arange(q_len, device=device)[None, :] >= 1
    ref_out, ref_lse = _reference_live(query, kv, table, lens, 0.0416)
    _check(out[live], lse[live], ref_out[live], ref_lse[live])
    assert (out[~live].float() == 0).all()
    assert (lse[~live] == -math.inf).all()


def _constant_case(batch, heads, latent, page, n, q_value, k_value, device):
    """Query latent ``q_value``, cache latent ``k_value``, zero rope: every raw
    score is ``latent * q_value * k_value`` and every output ``k_value``."""
    width = -(-n // page)
    query = torch.zeros(batch, 1, heads, latent + ROPE, device=device)
    query[..., :latent] = q_value
    kv = torch.zeros(batch * width, page, latent + ROPE, device=device)
    kv[..., :latent] = k_value
    table = torch.arange(batch * width, dtype=torch.int32, device=device)
    seq = torch.full((batch,), n, dtype=torch.int32, device=device)
    return (
        query.to(torch.float8_e4m3fn),
        kv.to(torch.float8_e4m3fn),
        table.view(batch, width),
        seq,
    )


# (out dtype, page, latent, how): the five grouped programs through the route,
# the two dealt ones (on one cluster) and the page-128 one through the
# prepared runner.
PROGRAM_CALLS = [
    (torch.bfloat16, 64, 512, "route"),
    (torch.bfloat16, 32, 512, "route"),
    (torch.bfloat16, 64, 256, "route"),
    (torch.float8_e4m3fn, 64, 512, "route"),
    (torch.float8_e4m3fn, 32, 512, "route"),
    (torch.bfloat16, 64, 512, "dealt"),
    (torch.bfloat16, 32, 512, "dealt"),
    (torch.float8_e4m3fn, 128, 512, "prepared"),
]


def _call_program(how, query, kv, table, seq, n, out, lse, sm_scale):
    """One call of the program that ``how`` names (a PROGRAM_CALLS row)."""
    if how == "route":
        _decode(query, kv, table, seq, n, out=out, lse=lse, bmm1_scale=sm_scale)
        return
    runner = cake_backend.CakeRubinMlaFp8Decode(
        query,
        kv,
        table,
        seq,
        n,
        out,
        _workspace(query.device),
        bmm1_scale=sm_scale,
        bmm2_scale=1.0,
        lse=lse,
        seq_lens_host=[n] * query.shape[0],
        clusters=1 if how == "dealt" else None,
    )
    if how == "dealt":
        assert runner.program in set(cake_backend.DEALT.values())
    runner.launch()


@pytest.mark.parametrize("out_dtype,page,latent,how", PROGRAM_CALLS)
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("step", [0, 1, 2])
def test_scores_past_fp16_match(out_dtype, page, latent, how, sign, step):
    """Constant raw scores of 61952, 73728 and 524288 (57600, 65536 and 262144
    at latent 256), past FP16's 65504 but the first, with a masked tail: every
    output is the key value and the LSE matches."""
    device = _device_or_skip()
    c = (11, 12, 32)[step] if latent == 512 else (15, 16, 32)[step]
    batch, n, sm_scale = (12 if how == "dealt" else 2), 200, 1.0 / 4096
    query, kv, table, seq = _constant_case(
        batch, 128, latent, page, n, c, sign * c, device
    )
    out = torch.empty(batch, 1, 128, latent, dtype=out_dtype, device=device)
    lse = torch.empty(batch, 1, 128, device=device)
    _call_program(how, query, kv, table, seq, n, out, lse, sm_scale)
    assert (out.float() == sign * c).all()
    _check(out, lse, *_reference(query, kv, table, [n] * batch, sm_scale))


@pytest.mark.parametrize("out_dtype,page,latent,how", PROGRAM_CALLS)
def test_distinct_scores_past_fp16_match(out_dtype, page, latent, how):
    """Raw scores of 262144 +- 2048 (131072 +- 2048 at latent 256), past FP16,
    whose weights differ by 2^1.44: the second half of the latent, +-32 by key
    parity, averages to about 14.8."""
    device = _device_or_skip()
    batch, n, sm_scale = (12 if how == "dealt" else 2), 200, 1.0 / 4096
    query, kv, table, seq = _constant_case(batch, 128, latent, page, n, 0, 0, device)
    half = latent // 2
    q = torch.zeros(batch, 1, 128, latent + ROPE, device=device)
    q[..., :half] = 32
    q[..., latent:] = 16
    parity = (torch.arange(page, device=device) % 2) * 2 - 1.0
    k = torch.zeros(kv.shape, device=device)
    k[..., :half] = 32
    k[..., half:latent] = 32 * parity[:, None]
    k[..., latent:] = 2 * parity[:, None]
    query = q.to(torch.float8_e4m3fn)
    kv = k.to(torch.float8_e4m3fn)
    out = torch.empty(batch, 1, 128, latent, dtype=out_dtype, device=device)
    lse = torch.empty(batch, 1, 128, device=device)
    _call_program(how, query, kv, table, seq, n, out, lse, sm_scale)
    assert out.float().isfinite().all() and lse.isfinite().all()
    assert (out.float()[..., half:] > 13).all()
    _check(out, lse, *_reference(query, kv, table, [n] * batch, sm_scale))


@pytest.mark.parametrize(
    "bmm1_scale,bmm2_scale,match",
    [
        (2.0**-15 / cake_backend.LOG2E, 1.0, "normal FP16"),
        (65520.0 / cake_backend.LOG2E, 1.0, "normal FP16"),
        (1e-12, 1.0, "normal FP16"),
        (-0.0416, 1.0, "normal FP16"),
        (math.nan, 1.0, "normal FP16"),
        (0.0416, math.inf, "finite"),
        (0.0416, math.nan, "finite"),
        (0.0416, math.nextafter(cake_backend.BMM2_SCALE_MAX, math.inf), "finite FP32"),
        (0.0416, -1e39, "finite FP32"),
    ],
)
def test_scales_outside_the_kernels_range_are_refused(bmm1_scale, bmm2_scale, match):
    device = _device_or_skip()
    query, kv, table, seq = _case(128, 512, 1, [256, 256], 64, device)
    with pytest.raises(ValueError, match=match):
        _decode(
            query, kv, table, seq, 256, bmm1_scale=bmm1_scale, bmm2_scale=bmm2_scale
        )


@pytest.mark.parametrize("end", ["low", "high"])
def test_both_ends_of_the_bmm1_range_match(end):
    """``bmm1_scale * log2(e)`` at 2^-14 and at 65504, over 100 keys (a masked
    tail) whose logits stay inside FP16: query 0.5 in one lane, keys -0.5, 0
    or 0.5 there."""
    device = _device_or_skip()
    low = cake_backend.SCALE_LOG2_MIN / cake_backend.LOG2E
    high = cake_backend.SCALE_LOG2_MAX / cake_backend.LOG2E
    sm_scale = (
        math.nextafter(low, math.inf) if end == "low" else math.nextafter(high, 0)
    )
    assert (
        cake_backend.SCALE_LOG2_MIN
        <= sm_scale * cake_backend.LOG2E
        <= cake_backend.SCALE_LOG2_MAX
    )
    lens = [100, 100]
    query, kv, table, seq = _case(128, 512, 1, lens, 64, device)
    query.zero_()
    query[..., 0] = 0.5
    g = torch.Generator(device=device).manual_seed(3)
    lane = torch.randint(-1, 2, kv.shape[:2], device=device, generator=g) * 0.5
    kv[..., 0] = lane.to(torch.float8_e4m3fn)
    kv[..., 512:] = 0
    out, lse = _decode(query, kv, table, seq, 100, bmm1_scale=sm_scale)
    _check(out, lse, *_reference(query, kv, table, lens, sm_scale))


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("bmm2_scale", [146.0, 147.0, -1024.0])
def test_a_large_bmm2_scale_keeps_split_parts_finite(out_dtype, bmm2_scale):
    """One request of 8192 keys (one item at 128 heads, split on the device's
    clusters at a small scale), zero query, values v: the output is v *
    bmm2_scale.  A call past SPLIT_OUTPUT_SCALE_MAX, BF16 (v 448) or E4M3 (v 2,
    saturating at -1024), plans every item whole and matches."""
    device = _device_or_skip()
    value = 448.0 if out_dtype == torch.bfloat16 else 2.0
    query, kv, table, seq = _constant_case(1, 128, 512, 64, 8192, 0.0, value, device)
    out = torch.empty(1, 1, 128, 512, dtype=out_dtype, device=device)
    lse = torch.empty(1, 1, 128, device=device)
    runner = cake_backend.prepare_rubin_mla_fp8_paged_decode(
        query,
        kv,
        table,
        seq,
        8192,
        out,
        _workspace(device),
        bmm1_scale=0.0416,
        bmm2_scale=bmm2_scale,
        lse=lse,
    )
    assert runner.plan.slots == 0
    runner.launch()
    ref = _reference(query, kv, table, [8192], 0.0416, o_scale=bmm2_scale)
    _check(out, lse, *ref)
    out.fill_(math.nan)
    _decode(query, kv, table, seq, 8192, out=out, lse=lse, bmm2_scale=bmm2_scale)
    _check(out, lse, *ref)


# (out dtype, page, how): the E4M3 programs, which split, and a BF16 one.
CANCEL_CALLS = [
    (torch.float8_e4m3fn, 64, "route"),
    (torch.float8_e4m3fn, 32, "route"),
    (torch.float8_e4m3fn, 128, "prepared"),
    (torch.bfloat16, 64, "route"),
]


@pytest.mark.parametrize("out_dtype,page,how", CANCEL_CALLS)
@pytest.mark.parametrize("value,bmm2_scale", [(448.0, 147.0), (16.0, 8192.0)])
def test_split_parts_of_opposite_signs_keep_their_zero(
    out_dtype, page, how, value, bmm2_scale
):
    """One request of 8192 keys, zero query, values +v on its first half and
    -v on its second: the output is 0 at any bmm2_scale.  A split plan's parts
    (v * bmm2_scale) would pass FP16 and merge to NaN; past
    SPLIT_OUTPUT_SCALE_MAX every program plans the item whole."""
    device = _device_or_skip()
    query, kv, table, seq = _constant_case(1, 128, 512, page, 8192, 0.0, value, device)
    kv[kv.shape[0] // 2 :, :, :512] = torch.tensor(-value).to(torch.float8_e4m3fn)
    ref = _reference(query, kv, table, [8192], 0.0416, o_scale=bmm2_scale)
    out = torch.full((1, 1, 128, 512), math.nan, device=device).to(out_dtype)
    lse = torch.empty(1, 1, 128, device=device)
    runner = cake_backend.prepare_rubin_mla_fp8_paged_decode(
        query,
        kv,
        table,
        seq,
        8192,
        out,
        _workspace(device),
        bmm1_scale=0.0416,
        bmm2_scale=bmm2_scale,
        lse=lse,
        seq_lens_host=[8192],
    )
    assert runner.plan.slots == 0
    runner.launch()
    _check(out, lse, *ref)
    if how == "route":
        out.fill_(math.nan)
        _decode(query, kv, table, seq, 8192, out=out, lse=lse, bmm2_scale=bmm2_scale)
        _check(out, lse, *ref)


@pytest.mark.parametrize("latent,page", [(512, 64), (512, 32), (256, 64)])
@pytest.mark.parametrize("how", ["route", "prepared"])
def test_bmm2_scale_up_to_the_fp32_maximum(latent, page, how):
    """The kernel takes bmm2_scale as an FP32 value: at the largest finite one
    a BF16 output of one key, value 2^-9, is 2^-9 * bmm2_scale (6.6e35); the
    next double is refused, where the narrowed scale would be infinite."""
    device = _device_or_skip()
    query, kv, table, seq = _constant_case(
        1, 128, latent, page, 1, 0.0, 2.0**-9, device
    )
    top = cake_backend.BMM2_SCALE_MAX
    for scale in (top, -top):
        out = torch.empty(1, 1, 128, latent, dtype=torch.bfloat16, device=device)
        if how == "route":
            _decode(query, kv, table, seq, 1, out=out, bmm2_scale=scale)
        else:
            cake_backend.prepare_rubin_mla_fp8_paged_decode(
                query,
                kv,
                table,
                seq,
                1,
                out,
                _workspace(device),
                bmm1_scale=0.0416,
                bmm2_scale=scale,
            ).launch()
        torch.cuda.synchronize()
        assert bool(out.isfinite().all())
        want = torch.full_like(out, 2.0**-9 * scale)
        torch.testing.assert_close(out, want, atol=0, rtol=0)
    with pytest.raises(ValueError, match="finite FP32"):
        _decode(query, kv, table, seq, 1, bmm2_scale=math.nextafter(top, math.inf))


@pytest.mark.parametrize("out_dtype,page,latent,how", PROGRAM_CALLS)
def test_a_table_of_no_column_is_refused(out_dtype, page, latent, how):
    """Every request of length 0 and max_seq_len 0: a request still reads its
    first page, so a block_tables of no column (an empty tensor) is refused
    before the launch, and one column gives zeros and an LSE of -inf."""
    device = _device_or_skip()
    batch = 12 if how == "dealt" else 2
    query = torch.zeros(batch, 1, 128, latent + ROPE, device=device)
    query = query.to(torch.float8_e4m3fn)
    kv = torch.ones(2, page, latent + ROPE, device=device).to(torch.float8_e4m3fn)
    seq = torch.zeros(batch, dtype=torch.int32, device=device)
    for columns in (0, 1):
        table = torch.zeros(batch, columns, dtype=torch.int32, device=device)
        out = torch.full((batch, 1, 128, latent), 7.0, device=device).to(out_dtype)
        lse = torch.full((batch, 1, 128), 7.0, device=device)
        if how == "route":
            call = lambda: _decode(query, kv, table, seq, 0, out=out, lse=lse)  # noqa: E731
        else:
            call = lambda: cake_backend.CakeRubinMlaFp8Decode(  # noqa: E731
                query,
                kv,
                table,
                seq,
                0,
                out,
                _workspace(device),
                bmm1_scale=0.0416,
                bmm2_scale=1.0,
                lse=lse,
                seq_lens_host=[0] * batch,
                clusters=1 if how == "dealt" else None,
            ).launch()
        if columns == 0:
            with pytest.raises(ValueError, match="at least one page"):
                call()
            continue
        if how == "prepared":  # the page-128 program plans lengths of q_len up
            with pytest.raises(ValueError, match="at least q_len keys"):
                call()
            continue
        call()
        torch.cuda.synchronize()
        assert bool((out.float() == 0).all()) and bool((lse == -math.inf).all())


def _binding_case(variant, device):
    """A served call (2 requests of 256 keys, 128 heads, BF16 out) with one
    argument the binding would refuse: ``(arguments, what the refusal names)``;
    ``"served"`` changes none."""
    query, kv, table, seq = _case(128, 512, 1, [256, 256], 64, device)
    out = torch.empty(2, 1, 128, 512, dtype=torch.bfloat16, device=device)
    workspace = _workspace(device)
    other = torch.device("cuda", (device.index + 1) % max(torch.cuda.device_count(), 1))
    max_len = 256
    if variant == "served":
        match = None
    elif variant == "cpu_table":
        table, match = table.cpu(), "block_tables must be contiguous on"
    elif variant == "cpu_seq_lens":
        seq, match = seq.cpu(), "seq_lens must be contiguous on"
    elif variant == "strided_table":
        wide = torch.zeros(2, 2 * table.shape[1], dtype=torch.int32, device=device)
        wide[:, ::2] = table
        table, match = wide[:, ::2], "block_tables must be contiguous on"
    elif variant == "strided_seq_lens":
        wide = torch.zeros(4, dtype=torch.int32, device=device)
        wide[::2] = seq
        seq, match = wide[::2], "seq_lens must be contiguous on"
    elif variant == "strided_out":
        out = torch.empty(2, 1, 128, 1024, dtype=torch.bfloat16, device=device)
        out, match = out[..., :512], "out must be contiguous on"
    elif variant == "cpu_workspace":
        workspace, match = workspace.cpu(), "workspace_buffer must be"
    elif variant in ("query_row_stride", "cache_row_stride"):
        src = query if variant == "query_row_stride" else kv
        wide = torch.zeros(*src.shape[:-1], 584, device=device)
        wide = wide.to(torch.float8_e4m3fn)
        wide[..., :576] = src
        match = "query must start" if src is query else "kv_cache must start"
        if src is query:
            query = wide[..., :576]
        else:
            kv = wide[..., :576]
    elif variant in ("query_address", "cache_address"):
        src = query if variant == "query_address" else kv
        flat = torch.zeros(src.numel() + 8, device=device).to(torch.float8_e4m3fn)
        moved = flat[8:].view(src.shape)
        moved.copy_(src)
        match = "query must start" if src is query else "kv_cache must start"
        if src is query:
            query = moved
        else:
            kv = moved
    elif variant == "out_address":
        flat = torch.empty(out.numel() + 8, dtype=torch.bfloat16, device=device)
        out, match = flat[8:].view(out.shape), "32-byte aligned"
    elif variant == "workspace_address":
        flat = torch.zeros(workspace.numel() + 128, dtype=torch.uint8, device=device)
        workspace, match = flat[128:], "256-byte aligned"
    elif variant == "max_seq_len_past_the_table":
        max_len, match = 257, "fewer than 257"
    elif variant == "table_on_another_gpu":
        table, match = table.to(other), "block_tables must be contiguous on"
    elif variant == "seq_lens_on_another_gpu":
        seq, match = seq.to(other), "seq_lens must be contiguous on"
    elif variant == "cache_on_another_gpu":
        kv, match = kv.to(other), "query and kv_cache must be on one device"
    elif variant == "out_on_another_gpu":
        out, match = out.to(other), "out must be contiguous on"
    elif variant == "workspace_on_another_gpu":
        workspace, match = workspace.to(other), "workspace_buffer must be"
    else:
        raise ValueError(variant)
    return (query, kv, table, seq, max_len, out, workspace), match


@pytest.mark.parametrize(
    "variant",
    [
        "cpu_table",
        "cpu_seq_lens",
        "strided_table",
        "strided_seq_lens",
        "strided_out",
        "cpu_workspace",
        "query_row_stride",
        "cache_row_stride",
        "query_address",
        "cache_address",
        "out_address",
        "workspace_address",
        "max_seq_len_past_the_table",
        "table_on_another_gpu",
        "seq_lens_on_another_gpu",
        "cache_on_another_gpu",
        "out_on_another_gpu",
        "workspace_on_another_gpu",
    ],
)
def test_every_check_of_the_binding_comes_before_the_launch(variant):
    """Each tensor check the binding makes (device, contiguity, TMA alignment)
    is made by the host first: the call is refused by name before
    ``before_launch`` runs, and the prepared runner refuses it too.  A served
    call of the same shapes runs first, so the route has kept its key: what
    the key leaves out (the addresses, ``max_seq_len``) is checked per call."""
    device = _device_or_skip()
    if "another_gpu" in variant and torch.cuda.device_count() < 2:
        pytest.skip("needs two CUDA devices")
    served, _ = _binding_case("served", device)
    for _ in range(2):
        cake_backend.rubin_mla_fp8_paged_decode(
            *served, bmm1_scale=0.0416, bmm2_scale=1.0
        )
    args, match = _binding_case(variant, device)
    hooked = []
    with pytest.raises(ValueError, match=match):
        cake_backend.rubin_mla_fp8_paged_decode(
            *args,
            bmm1_scale=0.0416,
            bmm2_scale=1.0,
            before_launch=lambda: hooked.append(True),
        )
    assert not hooked
    with pytest.raises(ValueError, match=match):
        cake_backend.prepare_rubin_mla_fp8_paged_decode(
            *args, bmm1_scale=0.0416, bmm2_scale=1.0
        )
    if variant.startswith(("query", "cache")):
        reason = cake_backend.unsupported_reason(args[0], args[1], torch.bfloat16)
        assert reason is not None and match in reason


def test_a_split_plan_holds_bf16_outputs_at_the_whole_limit():
    """At bmm2_scale 64 a BF16 call still splits, and its parts (448 * 64)
    stay inside FP16."""
    device = _device_or_skip()
    query, kv, table, seq = _constant_case(1, 128, 512, 64, 8192, 0.0, 448.0, device)
    out = torch.empty(1, 1, 128, 512, dtype=torch.bfloat16, device=device)
    lse = torch.empty(1, 1, 128, device=device)
    runner = cake_backend.prepare_rubin_mla_fp8_paged_decode(
        query,
        kv,
        table,
        seq,
        8192,
        out,
        _workspace(device),
        bmm1_scale=0.0416,
        bmm2_scale=64.0,
        lse=lse,
    )
    assert runner.plan.slots > 0
    runner.launch()
    _check(out, lse, *_reference(query, kv, table, [8192], 0.0416, o_scale=64.0))


@pytest.mark.parametrize(
    "out_dtype,offset",
    [(torch.bfloat16, 16), (torch.float8_e4m3fn, 1), (torch.bfloat16, 32)],
)
def test_out_must_be_32_byte_aligned(out_dtype, offset):
    device = _device_or_skip()
    lens = [300, 300]
    query, kv, table, seq = _case(128, 512, 1, lens, 64, device)
    size = out_dtype.itemsize
    base = torch.empty(2 * 128 * 512 + 64, dtype=out_dtype, device=device)
    out = base[offset // size : offset // size + 2 * 128 * 512].view(2, 1, 128, 512)
    lse = torch.empty(2, 1, 128, device=device)
    if out.data_ptr() % 32:
        with pytest.raises(ValueError, match="32-byte aligned"):
            _decode(query, kv, table, seq, 300, out=out, lse=lse)
        return
    _decode(query, kv, table, seq, 300, out=out, lse=lse)
    _check(out, lse, *_reference(query, kv, table, lens, 0.0416))


@pytest.mark.parametrize("batch", [16384, 16385])
def test_out_past_2_31_bytes_is_refused(batch):
    """The decode's output offsets are 32-bit: a BF16 ``out`` of exactly 2^31
    bytes (16384 requests at 128 heads) is written whole, one request more is
    refused."""
    device = _device_or_skip()
    need = batch * 128 * (2 * 512 + 576 + 4) + (1 << 30)
    if torch.cuda.mem_get_info(device)[0] < need:
        pytest.skip(f"needs {need} free bytes")
    query = torch.zeros(batch, 1, 128, 576, device=device, dtype=torch.uint8)
    query = query.view(torch.float8_e4m3fn)
    kv = torch.zeros(1, 64, 576, device=device)
    kv[..., :512] = 1.0
    kv = kv.to(torch.float8_e4m3fn)
    table = torch.zeros(batch, 1, dtype=torch.int32, device=device)
    seq = torch.full((batch,), 64, dtype=torch.int32, device=device)
    out = torch.zeros(batch, 1, 128, 512, dtype=torch.bfloat16, device=device)
    if out.numel() * out.element_size() > 1 << 31:
        with pytest.raises(ValueError, match="2\\^31"):
            _decode(query, kv, table, seq, 64, out=out)
        return
    _decode(query, kv, table, seq, 64, out=out)
    torch.cuda.synchronize()
    assert bool((out == 1).all())


def test_concurrent_first_calls_publish_one_plan(monkeypatch):
    """Two threads make the first call of one shape together (the planner
    slowed to overlap them): one plan is published and kept, so a graph
    captured on it keeps its tensors."""
    import threading
    import time

    device = _device_or_skip()
    published = []

    class Watch(dict):
        def __setitem__(self, key, value):
            published.append(key in self)
            super().__setitem__(key, value)

    real_plan = cake_backend.plan

    def slow_plan(*args, **kwargs):
        time.sleep(0.05)
        return real_plan(*args, **kwargs)

    monkeypatch.setattr(cake_backend, "_UNIFORM_PLANS", Watch())
    monkeypatch.setattr(cake_backend, "_CALLS", {})
    monkeypatch.setattr(cake_backend, "plan", slow_plan)
    lens = [777] * 3
    query, kv, table, seq = _case(32, 512, 1, lens, 64, device)
    # Bounded, and broken by a worker that fails: a setup error is reported
    # instead of leaving the other worker and the joins waiting.
    start = threading.Barrier(2, timeout=60)
    errors = []

    def call():
        try:
            torch.cuda.set_device(device)
            out = torch.empty(3, 1, 32, 512, dtype=torch.bfloat16, device=device)
            start.wait()
            cake_backend.rubin_mla_fp8_paged_decode(
                query,
                kv,
                table,
                seq,
                777,
                out,
                torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=device),
                bmm1_scale=0.0416,
                bmm2_scale=1.0,
            )
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            errors.append(e)
            start.abort()

    threads = [threading.Thread(target=call) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=300)
    assert not any(t.is_alive() for t in threads), "a worker did not finish"
    assert not errors
    assert published == [False]


# (heads, latent, page, q_len, lens, max_seq_len of the checked call and of the
# kept one, out dtype, lse, 4-D cache, int8 workspace): one request, the
# grouped programs with and without lse, a 256-dim latent, a dealt program.
KEPT_CALLS = [
    (128, 512, 32, 1, [1000], (1000, 1020), torch.bfloat16, False, False, False),
    (128, 512, 64, 2, [1000] * 8, (1000, 1010), torch.bfloat16, True, False, False),
    (
        64,
        512,
        64,
        4,
        [700, 300, 650],
        (700, 704),
        torch.float8_e4m3fn,
        True,
        True,
        True,
    ),
    (32, 256, 64, 1, [900] * 4, (900, 959), torch.bfloat16, False, True, False),
    (128, 512, 64, 16, "dealt", (1024, 1024), torch.bfloat16, True, False, False),
]


@pytest.mark.parametrize(
    "heads,latent,page,q_len,lens,max_lens,out_dtype,with_lse,four_d,int8_ws",
    KEPT_CALLS,
)
def test_a_kept_call_launches_the_checked_calls_arguments(
    monkeypatch,
    heads,
    latent,
    page,
    q_len,
    lens,
    max_lens,
    out_dtype,
    with_lse,
    four_d,
    int8_ws,
):
    """The route keeps what a checked call found.  A call of new tensors of
    the same shapes, at another ``max_seq_len`` of the same class, skips the
    checked path.  It launches the program and arguments the checked path
    gives those tensors (the same addresses, shapes, strides and values),
    and the same output bits.  The route keeps no tensor of the caller's."""
    device = _device_or_skip()
    if lens == "dealt":
        clusters = cake_backend.device_clusters(device.index)
        batch = -(-cake_backend.DEAL_ITEMS_PER_CLUSTER * clusters // q_len)
        lens = [max(n, q_len) for n in _fi_lengths(batch, 1024)]
    monkeypatch.setattr(cake_backend, "_CALLS", {})
    launched = []
    launch = cake_backend._launch

    def spy(program, args, device_index):
        launched.append((program, args))
        launch(program, args, device_index)

    checked = []
    checked_decode = cake_backend._checked_decode

    def counted(*args, **kwargs):
        checked.append(True)
        return checked_decode(*args, **kwargs)

    monkeypatch.setattr(cake_backend, "_launch", spy)
    monkeypatch.setattr(cake_backend, "_checked_decode", counted)
    batch = len(lens)

    def tensors(seed):
        query, kv, table, seq = _case(
            heads, latent, q_len, lens, page, device, seed=seed
        )
        if four_d:
            kv = kv.unsqueeze(1)
        out = torch.empty(batch, q_len, heads, latent, dtype=out_dtype, device=device)
        lse = torch.empty(batch, q_len, heads, device=device) if with_lse else None
        workspace = torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=device)
        if int8_ws:
            workspace = workspace.view(torch.int8)
        return query, kv, table, seq, out, lse, workspace

    def call(t, max_len, route=cake_backend.rubin_mla_fp8_paged_decode, *key):
        query, kv, table, seq, out, lse, workspace = t
        route(
            *key,
            query,
            kv,
            table,
            seq,
            max_len,
            out,
            workspace,
            bmm1_scale=0.0416,
            bmm2_scale=1.0,
            lse=lse,
            before_launch=None,
        )
        torch.cuda.synchronize()
        return launched[-1], out.view(torch.uint8).clone()

    first = tensors(1)
    call(first, max_lens[0])
    assert len(checked) == 1 and len(cake_backend._CALLS) == 1
    second = tensors(2)
    (program, args), bits = call(second, max_lens[1])
    assert len(checked) == 1, "the kept call took the checked path"
    (want_program, want), want_bits = call(second, max_lens[1], checked_decode, None)
    assert program is want_program
    assert len(args) == len(want)
    for got, expect in zip(args, want, strict=True):
        if isinstance(expect, torch.Tensor):
            assert isinstance(got, torch.Tensor)
            assert (got.data_ptr(), got.shape, got.stride(), got.dtype) == (
                expect.data_ptr(),
                expect.shape,
                expect.stride(),
                expect.dtype,
            )
            assert got.device == expect.device
        else:
            assert type(got) is type(expect) and got == expect
    assert torch.equal(bits, want_bits)
    kept = [t for entry in cake_backend._UNIFORM_PLANS.values() for t in entry[1:]]
    for kept_call in cake_backend._CALLS.values():
        for kept_launch in kept_call.launches.values():
            for value in kept_launch.constants:
                if isinstance(value, torch.Tensor):
                    assert any(value is t for t in kept)


# --------------------------------------------------------------------------- CPU


def test_loader_programs():
    names = {program.name for program in programs.PROGRAMS}
    assert len(names) == len(programs.PROGRAMS) == 8
    bindings = set()
    for program in programs.PROGRAMS:
        assert program.targets == ("sm_107a",)
        assert program.kernel == f"kernel_{program.name}"
        assert program.sources[0] == f"{program.name}_kernel.cu"
        bindings.add(program.sources[1])
        assert program.options_for("sm_107a")[0] == "--fmad=true"
        assert program.cluster == (2, 1, 1)
        assert program.cooperative is True and program.use_pdl is False
        assert program.args[-3:] == ("grid_x", "grid_y", "grid_z")
        assert set(program.tensors) <= set(program.args)
    # One binding per page size of the grouped decode, and the page-128 one.
    assert len(bindings) == 3
    grouped = set(cake_backend.GROUPED.values()) | set(cake_backend.DEALT.values())
    assert grouped | {cake_backend.PAGE128} == set(programs.PROGRAMS)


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
    program, reason = cake_backend.program_for(out_dtype, page, latent, heads, q_len)
    assert (program is not None) == served
    assert (reason is None) == served


def test_large_calls_take_the_dealt_program():
    static, _ = cake_backend.program_for(torch.bfloat16, 64, 512, 128, 16)
    assert static is programs.BF16_P64
    need = cake_backend.DEAL_ITEMS_PER_CLUSTER * 106
    big = cake_backend.dealt_program(static, -(-need // 16), 16, 128, 106)
    assert big is programs.BF16_P64_DEAL
    assert cake_backend.dealt_program(static, need // 16 - 1, 16, 128, 106) is static
    e4m3, _ = cake_backend.program_for(torch.float8_e4m3fn, 64, 512, 128, 16)
    assert cake_backend.dealt_program(e4m3, 4096, 16, 128, 106) is e4m3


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


@pytest.mark.parametrize(
    "query_shape,query_dtype,cache_shape",
    [
        ((1, 1, 128, 576), torch.bfloat16, (4, 64, 576)),
        ((1, 1, 128, 576), torch.float8_e4m3fn, (2, 2, 64, 576)),
        ((1, 1, 128, 576), torch.float8_e4m3fn, (4, 64, 512)),
        ((1, 128, 576), torch.float8_e4m3fn, (4, 64, 576)),
        ((1, 1, 24, 576), torch.float8_e4m3fn, (4, 64, 576)),
    ],
)
def test_unsupported_reason_is_the_calls_refusal(query_shape, query_dtype, cache_shape):
    query = torch.empty(query_shape, dtype=query_dtype)
    kv = torch.empty(cache_shape, dtype=torch.float8_e4m3fn)
    reason = cake_backend.unsupported_reason(query, kv, torch.bfloat16)
    assert reason is not None
    out = torch.empty(*query_shape[:-1], 512, dtype=torch.bfloat16)
    with pytest.raises(ValueError) as refused:
        cake_backend._problem(query, kv, out)
    assert str(refused.value) == reason


def test_unsupported_reason_accepts_a_served_call():
    query = torch.empty(2, 1, 128, 576, dtype=torch.float8_e4m3fn)
    kv = torch.empty(4, 64, 576, dtype=torch.float8_e4m3fn)
    assert cake_backend.unsupported_reason(query, kv, torch.bfloat16) is None
