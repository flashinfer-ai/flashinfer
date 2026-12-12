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

"""flashinfer.sdsa.core_attention_nvfp4 against an FP32 reference: each Cake
kernel of the device's target on the shapes serving produces, the routed call,
its trtllm-gen path split into groups and launches, other head counts (on
trtllm-gen), CUDA-graph capture and the workspace contract."""

import functools

import pytest
import torch

import flashinfer.cake_sdsa_nvfp4 as cake
from flashinfer.sdsa import core_attention as core
from flashinfer.sdsa import core_attention_nvfp4

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] not in (9, 10),
    reason="SDSA NVFP4 core attention is tested on compute capability 9.0 and 10.x",
)


def _needs_trtllm_gen():
    if torch.cuda.get_device_capability()[0] == 9:
        pytest.skip("compute capability 9.0 has no trtllm-gen")


PAGE, TOP_K, HEAD_DIM, HEADS = 64, 2048, 256, 32
PAGE_BYTES = 2 * PAGE * 144
K_SCALES, V_DATA, V_SCALES = 8192, 9216, 17408
E2M1 = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
BMM1, BMM2 = 1 / 16, 1.0
# FP8 rounding of K, V and the probabilities gives about 3% relative RMS error
# against FP32 with these inputs (attention is not sharply peaked).
MAX_REL_RMS, MAX_ROW_REL_RMS, MIN_COSINE = 0.05, 0.15, 0.998


def decode(batch, rows, context, omega=0.5, empty=0):
    """``batch`` requests of ``rows`` rows (1 + MTP) at ``context`` tokens each."""
    return ("decode", batch, rows, context, omega, empty)


def prefill(batch, rows, prefix, omega=0.5):
    """``batch`` requests prefilling ``rows`` tokens after ``prefix`` cached ones."""
    return ("prefill", batch, rows, prefix, omega, 0)


# Decode shapes for the decode kernels (mtp0, small, large). Each kernel sizes
# its grid (key splits, cluster) from the call's query rows R, so the rows here
# reach every grid variant of each target: R = 1, 12, 24, 48, 144, 300 and 520.
# Long and short contexts (-1 padding), 1, 3, 4 and 6 rows per request (partial
# groups of 4 rows), padded graph rows that select nothing (empty).
DECODE_CASES = [
    decode(1, 1, 131072),
    decode(3, 4, 1500),
    decode(6, 4, 100, empty=2),
    decode(8, 6, 50000),
    decode(48, 3, 40000),  # sm103 large on clusters of 2
    decode(130, 4, 16384, omega=0.0),
    decode(300, 1, 8192),
]
# Prefill chunks for the sm103 prefill kernel: odd lengths, short and long
# prefixes, several requests.
PREFILL_CASES = [
    prefill(1, 127, 0),
    prefill(2, 1000, 32768, omega=0.0),
    prefill(1, 4095, 131072, omega=1.0),
]


def _case_id(case):
    mode, batch, rows, context, omega, empty = case
    return f"{mode}-b{batch}-r{rows}-ctx{context}-w{omega}" + (
        f"-empty{empty}" if empty else ""
    )


def _lengths(case):
    mode, batch, rows, context, _, _ = case
    return [context if mode == "decode" else context + rows] * batch


def _selections(case, gen):
    """Key positions [rows, 2048], -1 padded. Row i of a request sees its first
    length - (rows - 1 - i) keys; a fraction ``omega`` of each row's keys is
    shared by the request's rows."""
    mode, batch, rows, _, omega, _ = case
    out = torch.full((batch * rows, TOP_K), -1, dtype=torch.int32)
    for b, length in enumerate(_lengths(case)):
        first_visible = length - (rows - 1)
        shared = torch.randperm(first_visible, generator=gen)[:TOP_K]
        for i in range(rows):
            visible = length - (rows - 1 - i)
            k = min(TOP_K, visible)
            take = shared[: round(omega * min(k, len(shared)))]
            used = torch.zeros(visible, dtype=torch.bool)
            used[take] = True
            rest = torch.randperm(visible, generator=gen)
            rest = rest[~used[rest]][: k - len(take)]
            row = torch.cat([take, rest])
            out[b * rows + i, :k] = row[torch.randperm(k, generator=gen)].int()
    return out


def make_inputs(case, heads=HEADS, seed=0, width=None):
    """Inputs on the GPU, with each request's pages scattered through the cache
    (``width``: the block table's, by default 3 pages more than needed). Page 0
    is never a request's and holds NaN scales: a padding key that reads it must
    not reach the output."""
    _, batch, rows, _, _, empty = case
    gen = torch.Generator().manual_seed(seed)
    pages = [-(-n // PAGE) for n in _lengths(case)]
    width = max(pages) + 3 if width is None else width
    total = sum(pages) + 1
    order = torch.randperm(total - 1, generator=gen) + 1
    table = torch.zeros(batch, width, dtype=torch.int32)
    start = 0
    for b, n in enumerate(pages):
        table[b, :n] = order[start : start + n].int()
        start += n
    cache = torch.randint(
        0, 256, (total, 2, PAGE, 144), dtype=torch.uint8, generator=gen
    )
    flat = cache.view(total, PAGE_BYTES)
    for offset in (K_SCALES, V_SCALES):  # block scales uniform in [1/16, 1/2]
        scales = torch.empty(total, 1024).uniform_(1 / 16, 1 / 2, generator=gen)
        flat[:, offset : offset + 1024] = scales.to(torch.float8_e4m3fn).view(
            torch.uint8
        )
    flat[0] = 0xFF  # E4M3 NaN scales (and finite E2M1 data)
    positions = _selections(case, gen)
    if empty:  # padded graph rows: the last requests select nothing
        positions[(batch - empty) * rows :] = -1
        table[batch - empty :] = 0
    query = torch.randn(batch * rows, heads, HEAD_DIM, generator=gen).to(
        torch.float8_e4m3fn
    )
    return dict(
        query=query.cuda(),
        kv_cache=cache.cuda(),
        positions=positions.cuda(),
        block_table=table.cuda(),
    )


def _dequantize(pages, data_offset, scale_offset, swizzled):
    """[n, 64, 256] FP32 values of one side of ``pages`` ([n, 18432] uint8)."""
    data = pages[:, data_offset : data_offset + 8192].view(-1, PAGE, 128).long()
    codes = torch.stack([data & 0xF, data >> 4], dim=-1).reshape(-1, PAGE, HEAD_DIM)
    values = torch.tensor(E2M1, device=pages.device)[codes]
    t = torch.arange(PAGE, device=pages.device)[:, None]
    g = torch.arange(16, device=pages.device)
    index = (
        ((t // 4) * 4 + g // 4) * 16 + (g % 4) * 4 + t % 4 if swizzled else t * 16 + g
    )
    scales = pages[:, scale_offset : scale_offset + 1024][:, index.flatten()]
    scales = scales.view(torch.float8_e4m3fn).float().view(-1, PAGE, 16)
    return values * scales.repeat_interleave(16, dim=-1)


def reference(a, live_requests):
    """FP32 output of the requests in ``live_requests``: {request: [rows, heads, 256]}."""
    query, positions, table = a["query"], a["positions"], a["block_table"]
    rows = query.shape[0] // table.shape[0]
    flat = a["kv_cache"].view(-1, PAGE_BYTES)
    result = {}
    for b in live_requests:
        selected = positions[b * rows : (b + 1) * rows]
        length = int(selected.max()) + 1
        pages = flat[table[b, : -(-length // PAGE)].long()]
        keys = _dequantize(pages, 0, K_SCALES, False).reshape(-1, HEAD_DIM)
        values = _dequantize(pages, V_DATA, V_SCALES, True).reshape(-1, HEAD_DIM)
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


@functools.cache
def _workspace(device_index):
    return torch.zeros(
        core.DEFAULT_WORKSPACE_BYTES, dtype=torch.uint8, device=f"cuda:{device_index}"
    )


def _target_module():
    target = cake.target_of(torch.device("cuda"))
    if target is None:
        pytest.skip("no Cake SDSA NVFP4 kernels for this device")
    if cake.module(target) is None:
        required = cake.REQUIRED_CUDA_TOOLKIT.get(target)
        if required is None:
            pytest.fail(f"the Cake SDSA NVFP4 kernels for {target} failed to build")
        pytest.skip(f"the Cake SDSA NVFP4 kernels need CUDA {required}")
    return target


def _kernel_workspace_bytes(target, kernel):
    """The scratch bytes a kernel of the target's module needs, -1 when the
    module has no such kernel."""
    return cake.module(target).workspace_bytes(cake.KERNEL_IDS[kernel])


def _run(a):
    return core_attention_nvfp4(
        a["query"],
        a["kv_cache"],
        a["positions"],
        a["block_table"],
        _workspace(torch.cuda.current_device()),
        bmm1_scale=BMM1,
        bmm2_scale=BMM2,
    )


def _run_trtllm_gen(a, workspace=None):
    """The call on its trtllm-gen path, whatever the routing."""
    out = torch.empty(*a["query"].shape, dtype=torch.bfloat16, device="cuda")
    core._run_trtllm_gen(
        a["query"],
        a["kv_cache"],
        a["positions"],
        a["block_table"],
        _workspace(torch.cuda.current_device()) if workspace is None else workspace,
        BMM1,
        BMM2,
        out,
    )
    return out


def _zeroed_head_is_zero(workspace):
    torch.cuda.synchronize()
    return not workspace[: core.ZEROED_WORKSPACE_BYTES].any()


@pytest.mark.parametrize(
    "case",
    [decode(130, 4, 16384, omega=0.0), prefill(2, 1000, 32768, omega=0.0)],
    ids=_case_id,
)
def test_cake_routed(case):
    """The routed call (a kernel, or trtllm-gen for GB200 prefill chunks) is
    correct and leaves the workspace head zero."""
    _target_module()
    a = make_inputs(case)
    assert_close(case, a, _run(a))
    assert _zeroed_head_is_zero(_workspace(torch.cuda.current_device()))


@pytest.mark.parametrize(
    "kernel, case",
    [(k, c) for k in ("mtp0", "small", "large") for c in DECODE_CASES]
    + [("prefill", c) for c in PREFILL_CASES],
    ids=lambda x: f"kernel_{x}" if isinstance(x, str) else _case_id(x),
)
def test_cake_kernel(kernel, case):
    """Each kernel of the target on the shapes of its kind, routed there or not."""
    target = _target_module()
    if _kernel_workspace_bytes(target, kernel) < 0:
        pytest.skip(f"{target} has no {kernel} kernel")
    a = make_inputs(case)
    out = torch.full_like(a["query"], float("nan"), dtype=torch.bfloat16)
    scratch = _workspace(torch.cuda.current_device())[core.ZEROED_WORKSPACE_BYTES :]
    cake.run(
        target,
        kernel,
        a["query"],
        a["kv_cache"],
        a["positions"],
        a["block_table"],
        scratch,
        BMM1,
        BMM2,
        out,
    )
    assert_close(case, a, out)


def _sm103_prefill():
    target = _target_module()
    if target != "sm103":
        pytest.skip("the sm103 prefill kernel's workspace layout is tested on sm103")
    return target


@pytest.mark.parametrize(
    "case, width",
    [
        # 4 requests of 132K tokens: one request per pass of the kernel's
        # smallest workspace (4 passes), all in one pass of a larger one
        (prefill(4, 1000, 131072), None),
        # a block table of more than 256K tokens: the previous union kernel in
        # the smallest workspace, the pass kernel in a larger one
        (prefill(1, 1000, 32768, omega=0.0), 4097),
    ],
    ids=["passes", "wide-table"],
)
def test_kernel_prefill_sm103_workspace(case, width):
    """The prefill kernel in its smallest workspace, eager and in a replayed
    CUDA graph, and in a larger one (the same bits when both take passes)."""
    target = _sm103_prefill()
    a = make_inputs(case, width=width)
    args = (a["query"], a["kv_cache"], a["positions"], a["block_table"])
    scratch = _workspace(torch.cuda.current_device())[core.ZEROED_WORKSPACE_BYTES :]
    minimum = _kernel_workspace_bytes(target, "prefill")
    assert scratch.numel() >= 4 * minimum

    def run(size):
        out = torch.full_like(a["query"], float("nan"), dtype=torch.bfloat16)
        cake.run(target, "prefill", *args, scratch[:size], BMM1, BMM2, out)
        return out

    small = run(minimum)
    torch.cuda.synchronize()
    assert_close(case, a, small)
    # A replayed CUDA graph of the call gives the same bits (the previous union
    # kernel, for wide tables, sums in an order that varies from run to run).
    again = torch.full_like(small, float("nan"))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cake.run(target, "prefill", *args, scratch[:minimum], BMM1, BMM2, again)
    graph.replay()
    torch.cuda.synchronize()
    if width is None:
        torch.testing.assert_close(again, small, rtol=0, atol=0)
    else:
        assert_close(case, a, again)
    large = run(scratch.numel())
    torch.cuda.synchronize()
    assert_close(case, a, large)
    if width is None:
        torch.testing.assert_close(large, small, rtol=0, atol=0)


def test_kernel_prefill_sm103_dequant_bit_exact():
    """The prefill kernel's FP8 K/V rows (its workspace, by position) equal the
    stock conversion's for every E2M1 code byte with every E4M3 scale byte."""
    from flashinfer.sdsa.token_sparse import gather_nvfp4_kv_cache_by_position

    target = _sm103_prefill()
    # 512 tokens x 16 blocks: block i has scale byte i % 256 (V: (i + 37) % 256)
    # and code bytes 8 (i // 256) + 0..7, so every pair occurs on both sides.
    tokens, pages = 512, 512 // PAGE
    i = torch.arange(tokens * 16)
    codes = ((i // 256)[:, None] * 8 + torch.arange(8)).to(torch.uint8)
    codes = codes.view(pages, PAGE, 128)
    k_scales = (i % 256).to(torch.uint8).view(pages, PAGE, 16)
    v_scales = ((i + 37) % 256).to(torch.uint8).view(pages, PAGE, 16)
    t = torch.arange(PAGE)[:, None]
    g = torch.arange(16)
    swizzle = (((t // 4) * 4 + g // 4) * 16 + (g % 4) * 4 + t % 4).flatten()
    flat = torch.zeros(pages, PAGE_BYTES, dtype=torch.uint8)
    flat[:, :K_SCALES] = codes.reshape(pages, -1)
    flat[:, K_SCALES:V_DATA] = k_scales.reshape(pages, -1)
    flat[:, V_DATA:V_SCALES] = codes.flip(0).reshape(pages, -1)
    v_page = torch.zeros(pages, 1024, dtype=torch.uint8)
    v_page[:, swizzle] = v_scales.reshape(pages, -1)
    flat[:, V_SCALES:] = v_page
    kv_cache = flat.view(pages, 2, PAGE, 144).cuda()
    block_table = torch.arange(pages, dtype=torch.int32)[None].cuda()
    positions = torch.full((1, TOP_K), -1, dtype=torch.int32)
    positions[0, :tokens] = torch.arange(tokens)
    positions = positions.cuda()
    query = torch.randn(1, HEADS, HEAD_DIM).to(torch.float8_e4m3fn).cuda()
    out = torch.empty(1, HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    workspace = torch.zeros(
        core.DEFAULT_WORKSPACE_BYTES, dtype=torch.uint8, device="cuda"
    )
    scratch = workspace[core.ZEROED_WORKSPACE_BYTES :]
    args = (query, kv_cache, positions, block_table, scratch)
    cake.run(target, "prefill", *args, BMM1, BMM2, out)

    data, scales = core._cache_views(kv_cache)
    stock = torch.empty(
        tokens, 1, 1, 2 * HEAD_DIM, dtype=torch.float8_e4m3fn, device="cuda"
    )
    gather_nvfp4_kv_cache_by_position(
        data,
        scales,
        positions[:, :tokens].contiguous(),
        torch.zeros(1, dtype=torch.int32, device="cuda"),
        block_table,
        out=stock,
        block_tables=torch.empty(1, 2, tokens, dtype=torch.int32, device="cuda"),
        seq_lens=torch.empty(1, dtype=torch.int32, device="cuda"),
    )
    torch.cuda.synchronize()
    ours = scratch[: tokens * 2 * HEAD_DIM].view(tokens, 2 * HEAD_DIM).cpu()
    stock = stock.view(torch.uint8).view(tokens, 2 * HEAD_DIM).cpu()
    # NaN scale bytes (0x7F, 0xFF) give NaN in the stock conversion and are not real.
    nan = torch.cat([k_scales, v_scales], dim=-1).view(tokens, 32) & 0x7F == 0x7F
    live = ~nan.repeat_interleave(16, dim=-1)
    mismatches = int((ours != stock)[live].sum())
    assert mismatches == 0, f"{mismatches} of {int(live.sum())} FP8 bytes differ"


@pytest.mark.parametrize(
    "case",
    [
        # dense groups (the rows select more keys than the request holds) and
        # padded rows that select nothing
        decode(6, 4, 100, empty=2),
        # several requests per launch, 7 launches
        decode(300, 1, 8192),
        # one request split into groups of 46 rows (the last of 1), 90 launches
        prefill(1, 4095, 131072),
    ],
    ids=_case_id,
)
def test_trtllm_gen(case):
    """The trtllm-gen path in the smallest workspace, which splits these calls
    into groups and launches; it leaves the workspace head zero."""
    _needs_trtllm_gen()
    a = make_inputs(case)
    workspace = _workspace(torch.cuda.current_device())[: core.MIN_WORKSPACE_BYTES]
    assert_close(case, a, _run_trtllm_gen(a, workspace))
    assert _zeroed_head_is_zero(workspace)


def test_trtllm_gen_sliced_cache():
    """A cache that is a view into a larger allocation (as each layer's cache is
    in vLLM) gives the same bits as a fresh one, on the trtllm-gen path and the
    routed call."""
    a = make_inputs(decode(5, 4, 30000))
    cache = a["kv_cache"]
    backing = torch.randint(
        0, 256, (cache.shape[0] + 3, *cache.shape[1:]), dtype=torch.uint8, device="cuda"
    )
    backing[3:].copy_(cache)
    sliced = dict(a, kv_cache=backing[3:])
    runs = (
        (_run,)
        if torch.cuda.get_device_capability()[0] == 9
        else (_run_trtllm_gen, _run)
    )
    for run in runs:
        expected = run(a).clone()
        torch.testing.assert_close(run(sliced), expected, rtol=0, atol=0)


@pytest.mark.parametrize("heads", [8, 16])
def test_other_heads_same_as_trtllm(heads):
    """Calls of other than 32 heads run on trtllm-gen: the same bits as its
    path."""
    _needs_trtllm_gen()
    case = decode(5, 4, 30000)
    a = make_inputs(case, heads=heads)
    routed = _run(a).clone()
    trtllm_out = _run_trtllm_gen(a)
    torch.cuda.synchronize()
    torch.testing.assert_close(routed, trtllm_out, rtol=0, atol=0)
    assert_close(case, a, routed)


@pytest.mark.parametrize(
    "heads, warm_on_capture_stream",
    [(HEADS, True), (16, True), (16, False)],
    ids=["cake", "trtllm-gen-reused-indices", "trtllm-gen-captured-indices"],
)
def test_cuda_graph(heads, warm_on_capture_stream):
    """A captured call replays to the eager result, with new inputs in place.
    On trtllm-gen, a capture reuses the index tensors of an eager call on its
    stream, and builds its own after an eager call on another stream."""
    _target_module()
    if heads != HEADS:
        _needs_trtllm_gen()
    # No graph of an earlier test is alive: start from empty index caches.
    core._RECENT_INDICES.clear()
    core._CAPTURED_INDICES.clear()
    case = decode(16, 4, 65536)
    a = make_inputs(case, heads=heads, seed=1)
    out = torch.empty(a["query"].shape, dtype=torch.bfloat16, device="cuda")
    workspace = _workspace(torch.cuda.current_device())

    def call():
        core_attention_nvfp4(
            a["query"],
            a["kv_cache"],
            a["positions"],
            a["block_table"],
            workspace,
            bmm1_scale=BMM1,
            bmm2_scale=BMM2,
            out=out,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream if warm_on_capture_stream else None):
        call()
    torch.cuda.synchronize()
    captured = len(core._CAPTURED_INDICES)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        call()
    if heads != HEADS:
        reused = len(core._CAPTURED_INDICES) > captured
        assert reused == warm_on_capture_stream
    b = make_inputs(case, heads=heads, seed=2)
    for name in ("query", "kv_cache", "positions", "block_table"):
        a[name].copy_(b[name])
    graph.replay()
    torch.cuda.synchronize()
    replayed = out.clone()
    call()
    torch.cuda.synchronize()
    torch.testing.assert_close(replayed, out, rtol=0, atol=0)
    assert_close(case, b, replayed)


def test_routed_kernels_fit_min_workspace():
    """Every kernel the target's routing picks is in its module, and its scratch
    fits the smallest workspace after the zeroed head."""
    target = _target_module()
    routing = cake.ROUTING[target]
    for tiers in (*routing.decode.values(), routing.chunk):
        for _, kernel in tiers:
            if kernel == cake.TRTLLM_GEN:
                continue
            need = _kernel_workspace_bytes(target, kernel)
            assert need >= 0, kernel
            assert core.ZEROED_WORKSPACE_BYTES + need <= core.MIN_WORKSPACE_BYTES


def _sm90():
    target = _target_module()
    if target != "sm90":
        pytest.skip("the sm90 kernels are tested on compute capability 9.0")
    return target


@pytest.mark.parametrize(
    "kernel, heads, case",
    [(k, h, c) for k in ("small", "large") for h in (1, 4, 8) for c in DECODE_CASES],
    ids=lambda x: _case_id(x) if isinstance(x, tuple) else str(x),
)
def test_sm90_native_heads(kernel, heads, case):
    """The sm90 decode kernels take fewer than 32 heads unpadded: correct, no
    store past the real heads, and (small) the same bits as the call padded to 32
    heads with zeros. large picks other kernels for up to 16 heads (more rows
    share keys), so its bits follow the head count."""
    target = _sm90()
    a = make_inputs(case, heads=heads)
    rows = a["query"].shape[0]
    scratch = _workspace(torch.cuda.current_device())[core.ZEROED_WORKSPACE_BYTES :]
    args = (a["kv_cache"], a["positions"], a["block_table"], scratch, BMM1, BMM2)
    # a guard row past the end of out: a store past the real heads lands in it
    buffer = torch.full(
        (rows + 1, heads, HEAD_DIM), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    out = buffer[:rows]
    cake.run(target, kernel, a["query"], *args, out)
    torch.cuda.synchronize()
    assert buffer[rows].isnan().all()
    assert_close(case, a, out)
    if kernel == "small":
        padded_query = torch.zeros(
            rows, HEADS, HEAD_DIM, dtype=torch.float8_e4m3fn, device="cuda"
        )
        padded_query[:, :heads] = a["query"]
        padded = torch.empty(rows, HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
        cake.run(target, kernel, padded_query, *args, padded)
        live = (case[1] - case[5]) * case[2]
        torch.testing.assert_close(out[:live], padded[:live, :heads], rtol=0, atol=0)


@pytest.mark.parametrize(
    "heads, case",
    [(h, c) for h in (1, 4, 8, 12, 16, 24, 32) for c in PREFILL_CASES]
    # 8 and 16 heads on the 16-head kernels (63 quads of 16 rows fill too few SMs)
    + [(h, prefill(1, 1001, 5000, omega=1.0)) for h in (8, 16)],
    ids=lambda x: _case_id(x) if isinstance(x, tuple) else str(x),
)
def test_sm90_prefill_heads(heads, case):
    """The sm90 prefill kernels take 1-32 heads unpadded, on the kernels of 8, 16
    or 32 heads (16, 8 or 4 rows per quad; more heads for calls of few quads):
    correct, no store past the real heads, and the same bits as the call padded
    with zero heads to 8, 16 or 32 (the same kernels)."""
    target = _sm90()
    a = make_inputs(case, heads=heads)
    rows = a["query"].shape[0]
    scratch = _workspace(torch.cuda.current_device())[core.ZEROED_WORKSPACE_BYTES :]
    args = (a["kv_cache"], a["positions"], a["block_table"], scratch, BMM1, BMM2)
    # a guard row past the end of out: a store past the real heads lands in it
    buffer = torch.full(
        (rows + 1, heads, HEAD_DIM), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    out = buffer[:rows]
    cake.run(target, "prefill", a["query"], *args, out)
    torch.cuda.synchronize()
    assert buffer[rows].isnan().all()
    assert_close(case, a, out)
    kernel_heads = next(h for h in (8, 16, HEADS) if heads <= h)
    if heads < kernel_heads:
        padded_query = torch.zeros(
            rows, kernel_heads, HEAD_DIM, dtype=torch.float8_e4m3fn, device="cuda"
        )
        padded_query[:, :heads] = a["query"]
        padded = torch.empty(
            rows, kernel_heads, HEAD_DIM, dtype=torch.bfloat16, device="cuda"
        )
        cake.run(target, "prefill", padded_query, *args, padded)
        torch.testing.assert_close(out, padded[:, :heads], rtol=0, atol=0)


@pytest.mark.parametrize(
    "heads, top_k, case",
    [
        (4, TOP_K, decode(3, 2, 30000)),
        (8, 1024, prefill(1, 600, 8192)),
        (16, 1024, decode(4, 1, 1000)),
        # more rows than one padded piece: 2048-row pieces, then a 4-row one
        # on a decode kernel
        (16, 1024, prefill(1, 4100, 0)),
    ],
)
def test_sm90_padded(heads, top_k, case):
    """Compute capability 9.0 has no trtllm-gen: calls of fewer heads run on its
    kernels as they are, calls of fewer keys padded to 32 heads and 2048 keys;
    more heads raise."""
    _sm90()
    a = make_inputs(case, heads=heads)
    a["positions"] = a["positions"][:, :top_k].contiguous()
    assert_close(case, a, _run(a))
    with pytest.raises(ValueError, match="compute capability 9.0"):
        _run(make_inputs(decode(1, 1, 1000), heads=40))


@pytest.mark.parametrize("heads", [HEADS, 8])
@pytest.mark.parametrize(
    "case, requests_per_pass",
    [
        # 3 requests of 132K tokens: one or two per pass (the kernel's smallest
        # workspace holds one request of 128K tokens)
        (prefill(3, 1000, 131072), 1),
        (prefill(3, 1000, 131072), 2),
        # requests whose quads do not all fit: their rows run in chunks
        (prefill(2, 4095, 131072, omega=1.0), 0),
    ],
    ids=["one-per-pass", "two-per-pass", "row-chunks"],
)
def test_kernel_prefill_sm90_workspace(case, requests_per_pass, heads):
    """The sm90 prefill kernel in a workspace that splits the call into passes
    (or its requests' rows into chunks), with -1 block-table padding, gives the
    same bits as in a large one, eager and in a replayed CUDA graph."""
    target = _sm90()
    a = make_inputs(case, heads=heads)
    # block-table padding of -1 (page 0 is no request's): converted, never read
    a["block_table"][a["block_table"] == 0] = -1
    args = (a["query"], a["kv_cache"], a["positions"], a["block_table"])
    scratch = _workspace(torch.cuda.current_device())[core.ZEROED_WORKSPACE_BYTES :]
    request = a["block_table"].shape[1] * PAGE * 512
    # a quad of 128 / heads rows: its tile stream (keys, row masks) and tile count
    quad_rows = 128 // heads
    quad = (quad_rows * TOP_K // PAGE + 2) * PAGE * (5 if quad_rows < 16 else 6) + 4
    quads = -(-case[2] // quad_rows)
    if requests_per_pass:
        size = requests_per_pass * (request + quads * quad) + 4096
    else:  # one request's pages and a quarter of its quads
        size = request + quads // 4 * quad + 4096

    def run(size):
        out = torch.full_like(a["query"], float("nan"), dtype=torch.bfloat16)
        cake.run(target, "prefill", *args, scratch[:size], BMM1, BMM2, out)
        return out

    large = run(scratch.numel())
    small = run(size)
    torch.cuda.synchronize()
    assert_close(case, a, large)
    torch.testing.assert_close(small, large, rtol=0, atol=0)
    again = torch.full_like(small, float("nan"))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cake.run(target, "prefill", *args, scratch[:size], BMM1, BMM2, again)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(again, large, rtol=0, atol=0)


@pytest.mark.parametrize("batch,rows", [(8, 4), (36, 4), (16, 3), (32, 5)])
def test_sm90_decode_live_tiles(batch, rows):
    """Replay the small, two-CTA and plain paths with changing padding."""
    _sm90()
    case = decode(batch, rows, TOP_K + rows)
    inputs = make_inputs(case, width=(1 << 20) // PAGE)
    output = torch.empty_like(inputs["query"], dtype=torch.bfloat16)
    workspace = _workspace(torch.cuda.current_device())

    def call():
        core_attention_nvfp4(
            inputs["query"],
            inputs["kv_cache"],
            inputs["positions"],
            inputs["block_table"],
            workspace,
            bmm1_scale=BMM1,
            bmm2_scale=BMM2,
            out=output,
        )

    call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    positions = inputs["positions"]
    full = positions.clone()
    for length in (65, 1025, TOP_K):
        positions.copy_(full)
        for row in range(rows):
            positions[row::rows, length - (rows - 1 - row) :] = -1
        positions[-rows:] = -1
        graph.replay()
        assert_close(decode(batch, rows, TOP_K + rows, empty=1), inputs, output)

    # Move the same selections to the end of a 1M context without changing KV.
    live = (batch - 1) * rows
    expected = output[:live].clone()
    table = inputs["block_table"]
    shift = table.shape[1] - (TOP_K + rows + PAGE - 1) // PAGE
    table.copy_(table.roll(shift, dims=1))
    positions.add_((positions >= 0).int() * (shift * PAGE))
    graph.replay()
    torch.testing.assert_close(output[:live], expected, rtol=0, atol=0)


@pytest.mark.parametrize("rows", [2, 4, 6, 8])
def test_sm90_wide_pair_collisions(rows):
    """Force primary hash collisions and high tags without a full 1M cache."""
    _sm90()
    case = decode(128, rows, 4096, omega=0.9)
    compact = make_inputs(case, width=4096 // PAGE)
    positions = compact["positions"]
    # One empty partner and one partially padded partner.
    positions[0].fill_(-1)
    positions[2 * rows + 1, 65:] = -1
    # Disjoint rows fill all 4096 union slots, including the last possible tag.
    positions[2 * rows - 2 : 2 * rows] = torch.arange(
        2 * TOP_K, device=positions.device
    ).view(2, TOP_K)
    width = (1 << 20) // PAGE
    stride = 8192 // PAGE
    first = width - 1 - (compact["block_table"].size(1) - 1) * stride
    table = positions.new_zeros((128, width))
    table[:, first::stride] = compact["block_table"]
    remapped = (first + (positions // PAGE) * stride) * PAGE + positions % PAGE
    wide = dict(
        compact,
        block_table=table,
        positions=torch.where(positions >= 0, remapped, -1),
    )
    _run(wide)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _run(wide)
    graph.replay()
    first_output = out.clone()
    graph.replay()
    torch.testing.assert_close(out[1:], first_output[1:], rtol=0, atol=0)
    # Only the empty row's output is unspecified.
    partner = dict(
        compact,
        query=compact["query"][1:rows],
        positions=positions[1:rows],
        block_table=compact["block_table"][:1],
    )
    assert_close(decode(1, rows - 1, 4096), partner, out[1:rows])
    live = dict(
        compact,
        query=compact["query"][rows:],
        positions=positions[rows:],
        block_table=compact["block_table"][1:],
    )
    assert_close(decode(127, rows, 4096), live, out[rows:])

    # The same graph must handle a mostly padded batch and switch back.
    saved = wide["positions"].clone()
    wide["positions"][16 * rows :] = -1
    graph.replay()
    assert_close(decode(127, rows, 4096, empty=112), live, out[rows:])
    wide["positions"].copy_(saved)
    graph.replay()
    torch.testing.assert_close(out[1:], first_output[1:], rtol=0, atol=0)


def test_sm90_padded_cuda_graph():
    """A call of 8 heads after calls of other head counts and top_k on one
    workspace, captured and replayed with new inputs, gives the eager bits."""
    _sm90()
    for heads, top_k in ((16, TOP_K), (HEADS, TOP_K), (4, 512)):
        a = make_inputs(decode(4, 2, 400), heads=heads)
        a["positions"] = a["positions"][:, :top_k].contiguous()
        _run(a)
    case = decode(6, 2, 20000)
    a = make_inputs(case, heads=8, seed=1)
    out = torch.empty(a["query"].shape, dtype=torch.bfloat16, device="cuda")
    workspace = _workspace(torch.cuda.current_device())

    def call():
        core_attention_nvfp4(
            a["query"],
            a["kv_cache"],
            a["positions"],
            a["block_table"],
            workspace,
            bmm1_scale=BMM1,
            bmm2_scale=BMM2,
            out=out,
        )

    call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    b = make_inputs(case, heads=8, seed=2)
    for name in ("query", "kv_cache", "positions", "block_table"):
        a[name].copy_(b[name])
    graph.replay()
    torch.cuda.synchronize()
    replayed = out.clone()
    call()
    torch.cuda.synchronize()
    torch.testing.assert_close(replayed, out, rtol=0, atol=0)
    assert_close(case, b, replayed)
